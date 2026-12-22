//! Static monomorphization pass for generic `type Name[T]` and `fn name[T](...)`.
//!
//! Instantiates concrete specializations (e.g. `Pair__i64`, `max_val__f64`) at compile time
//! so all downstream verification (`checker`, `smt`), SROA struct scalarization, and zero-LLVM
//! backends (ARM64, x86_64, RISC-V, Wasm32, Metal, PTX, SPIR-V, WGSL) see concrete types.

use crate::ast::*;
use std::collections::{BTreeMap, BTreeSet};

fn has_type_generics(f: &FnDecl) -> bool {
    f.generics.iter().any(|(g, _)| !g.starts_with('!'))
}

fn is_multimethod(f: &FnDecl) -> bool {
    f.attrs.iter().any(|a| a.name == "multimethod")
}

fn mangle_type_expr_mm(te: &TypeExpr) -> String {
    if te.args.is_empty() {
        te.name.clone()
    } else {
        let sub: Vec<String> = te.args.iter().map(mangle_type_arg).collect();
        format!("{}__{}", te.name, sub.join("_"))
    }
}

pub fn monomorphize_module(module: &Module) -> Module {
    let mut generic_types: BTreeMap<String, Item> = BTreeMap::new();
    let mut generic_fns: BTreeMap<String, FnDecl> = BTreeMap::new();
    let mut has_mm = false;

    for item in &module.items {
        match item {
            Item::TypeDecl { name, generics, .. } if !generics.is_empty() => {
                generic_types.insert(name.clone(), item.clone());
            }
            Item::FnDecl(f) if has_type_generics(f) => {
                generic_fns.insert(f.name.clone(), f.clone());
            }
            Item::FnDecl(f) if is_multimethod(f) => {
                has_mm = true;
            }
            _ => {}
        }
    }

    if generic_types.is_empty() && generic_fns.is_empty() && !has_mm {
        return module.clone();
    }

    let mut struct_fields: BTreeMap<(String, String), String> = BTreeMap::new();
    let mut const_types: BTreeMap<String, String> = BTreeMap::new();
    let mut fn_ret_types: BTreeMap<String, String> = BTreeMap::new();
    let mut multimethods: BTreeMap<(String, Vec<String>), String> = BTreeMap::new();

    for item in &module.items {
        match item {
            Item::TypeDecl {
                name,
                generics,
                body: TypeDefBody::Struct(fields),
                ..
            } if generics.is_empty() => {
                for fd in fields {
                    struct_fields
                        .insert((name.clone(), fd.name.clone()), mangle_type_expr_mm(&fd.ty));
                }
            }
            Item::ConstDecl { name, ty, .. } => {
                const_types.insert(name.clone(), mangle_type_expr_mm(ty));
            }
            Item::FnDecl(f) if !has_type_generics(f) => {
                let ret_name = f.ret_ty.as_ref().map(mangle_type_expr_mm);
                if is_multimethod(f) {
                    let ptys: Vec<String> = f
                        .params
                        .iter()
                        .map(|p| mangle_type_expr_mm(&p.ty))
                        .collect();
                    let mangled = if ptys.is_empty() {
                        format!("{}__mm__unit", f.name)
                    } else {
                        format!("{}__mm__{}", f.name, ptys.join("__"))
                    };
                    multimethods.insert((f.name.clone(), ptys), mangled.clone());
                    if let Some(rt) = ret_name {
                        fn_ret_types.insert(mangled, rt);
                    }
                } else if let Some(rt) = ret_name {
                    fn_ret_types.insert(f.name.clone(), rt);
                }
            }
            _ => {}
        }
    }

    let mut mono = Monomorphizer {
        generic_types,
        generic_fns,
        instantiated_types: BTreeSet::new(),
        instantiated_fns: BTreeSet::new(),
        used_generic_types: BTreeSet::new(),
        used_generic_fns: BTreeSet::new(),
        new_items: Vec::new(),
        multimethods,
        struct_fields,
        const_types,
        fn_ret_types,
        local_types: BTreeMap::new(),
    };

    let mut out_items = Vec::new();
    for item in &module.items {
        match item {
            Item::TypeDecl { generics, .. } if !generics.is_empty() => {}
            Item::FnDecl(f) if has_type_generics(f) => {}
            Item::FnDecl(f) if is_multimethod(f) => {
                let mut cloned = f.clone();
                let ptys: Vec<String> = cloned
                    .params
                    .iter()
                    .map(|p| mangle_type_expr_mm(&p.ty))
                    .collect();
                cloned.name = if ptys.is_empty() {
                    format!("{}__mm__unit", cloned.name)
                } else {
                    format!("{}__mm__{}", cloned.name, ptys.join("__"))
                };
                mono.rewrite_fn(&mut cloned);
                out_items.push(Item::FnDecl(cloned));
            }
            other => {
                let mut cloned = other.clone();
                mono.rewrite_item(&mut cloned);
                out_items.push(cloned);
            }
        }
    }

    // Drain worklist of newly instantiated concrete items (handles transitive generics)
    let mut idx = 0;
    while idx < mono.new_items.len() {
        let mut item = mono.new_items[idx].clone();
        mono.rewrite_item(&mut item);
        mono.new_items[idx] = item;
        idx += 1;
    }

    // Keep any uninstantiated generic declarations (e.g. symbolic tensor-shape functions
    // `fn f[B, M, K](...)`) so the type checker still verifies them directly.
    for item in &module.items {
        match item {
            Item::TypeDecl { name, generics, .. }
                if !generics.is_empty() && !mono.used_generic_types.contains(name) =>
            {
                out_items.push(item.clone());
            }
            Item::FnDecl(f) if has_type_generics(f) && !mono.used_generic_fns.contains(&f.name) => {
                out_items.push(item.clone());
            }
            _ => {}
        }
    }

    // Emit concrete type decls before functions that reference them
    let mut final_items = Vec::with_capacity(out_items.len() + mono.new_items.len());
    for it in &mono.new_items {
        if matches!(it, Item::TypeDecl { .. }) {
            final_items.push(it.clone());
        }
    }
    final_items.extend(out_items);
    for it in mono.new_items {
        if !matches!(it, Item::TypeDecl { .. }) {
            final_items.push(it);
        }
    }

    Module {
        attrs: module.attrs.clone(),
        items: final_items,
    }
}

struct Monomorphizer {
    generic_types: BTreeMap<String, Item>,
    generic_fns: BTreeMap<String, FnDecl>,
    instantiated_types: BTreeSet<String>,
    instantiated_fns: BTreeSet<String>,
    used_generic_types: BTreeSet<String>,
    used_generic_fns: BTreeSet<String>,
    new_items: Vec<Item>,
    multimethods: BTreeMap<(String, Vec<String>), String>,
    struct_fields: BTreeMap<(String, String), String>,
    const_types: BTreeMap<String, String>,
    fn_ret_types: BTreeMap<String, String>,
    local_types: BTreeMap<String, String>,
}

fn mangle_type_arg(arg: &TypeArg) -> String {
    match arg {
        TypeArg::Type(t) => {
            if t.args.is_empty() {
                t.name.clone()
            } else {
                let sub: Vec<String> = t.args.iter().map(mangle_type_arg).collect();
                format!("{}__{}", t.name, sub.join("_"))
            }
        }
        TypeArg::ConstInt(n) => format!("c{n}"),
        _ => "T".to_string(),
    }
}

impl Monomorphizer {
    fn instantiate_type(&mut self, name: &str, type_args: &[TypeArg]) -> Option<String> {
        let tmpl = self.generic_types.get(name)?.clone();
        let Item::TypeDecl {
            attrs,
            is_distinct,
            is_linear,
            generics,
            body,
            invariants,
            span,
            ..
        } = tmpl
        else {
            return None;
        };
        if generics.len() != type_args.len() {
            return None;
        }
        let suffix = type_args
            .iter()
            .map(mangle_type_arg)
            .collect::<Vec<_>>()
            .join("_");
        let mangled = format!("{name}__{suffix}");
        self.used_generic_types.insert(name.to_string());
        if self.instantiated_types.insert(mangled.clone()) {
            let mut subst = BTreeMap::new();
            for (g, a) in generics.iter().zip(type_args.iter()) {
                if let TypeArg::Type(te) = a {
                    subst.insert(g.clone(), (**te).clone());
                }
            }
            let new_body = match body {
                TypeDefBody::Struct(fields) => {
                    let concrete_fields: Vec<FieldDecl> = fields
                        .into_iter()
                        .map(|mut f| {
                            subst_type_expr(&mut f.ty, &subst);
                            f
                        })
                        .collect();
                    for fd in &concrete_fields {
                        self.struct_fields.insert(
                            (mangled.clone(), fd.name.clone()),
                            mangle_type_expr_mm(&fd.ty),
                        );
                    }
                    TypeDefBody::Struct(concrete_fields)
                }
                TypeDefBody::Alias(mut inner) => {
                    subst_type_expr(&mut inner, &subst);
                    TypeDefBody::Alias(inner)
                }
            };
            self.new_items.push(Item::TypeDecl {
                attrs,
                is_distinct,
                is_linear,
                name: mangled.clone(),
                generics: Vec::new(),
                body: new_body,
                invariants,
                span,
            });
        }
        Some(mangled)
    }

    fn instantiate_fn(&mut self, name: &str, type_args: &[TypeArg]) -> Option<String> {
        let tmpl = self.generic_fns.get(name)?.clone();
        let type_generics: Vec<&(String, Option<String>)> = tmpl
            .generics
            .iter()
            .filter(|(g, _)| !g.starts_with('!'))
            .collect();
        if type_generics.len() != type_args.len() {
            return None;
        }
        let suffix = type_args
            .iter()
            .map(mangle_type_arg)
            .collect::<Vec<_>>()
            .join("_");
        let mangled = format!("{name}__{suffix}");
        self.used_generic_fns.insert(name.to_string());
        if self.instantiated_fns.insert(mangled.clone()) {
            let mut subst = BTreeMap::new();
            for ((g, _), a) in type_generics.iter().zip(type_args.iter()) {
                if let TypeArg::Type(te) = a {
                    subst.insert(g.clone(), (**te).clone());
                }
            }
            let mut f = tmpl;
            f.name = mangled.clone();
            // Retain Koka `!E` effect-variable generics so the checker preserves effect polymorphism.
            f.generics.retain(|(g, _)| g.starts_with('!'));
            for p in &mut f.params {
                subst_type_expr(&mut p.ty, &subst);
            }
            if let Some(rt) = &mut f.ret_ty {
                subst_type_expr(rt, &subst);
            }
            for s in &mut f.body {
                subst_stmt(s, &subst);
            }
            self.new_items.push(Item::FnDecl(f));
        }
        Some(mangled)
    }

    fn rewrite_item(&mut self, item: &mut Item) {
        match item {
            Item::ConstDecl { ty, value, .. } => {
                self.rewrite_type(ty);
                self.rewrite_expr(value);
            }
            Item::TypeDecl { body, .. } => match body {
                TypeDefBody::Struct(fields) => {
                    for f in fields {
                        self.rewrite_type(&mut f.ty);
                    }
                }
                TypeDefBody::Alias(inner) => self.rewrite_type(inner),
            },
            Item::ImplDecl {
                target_ty, methods, ..
            } => {
                self.rewrite_type(target_ty);
                for m in methods {
                    self.rewrite_fn(m);
                }
            }
            Item::FnDecl(f) => self.rewrite_fn(f),
            _ => {}
        }
    }

    fn rewrite_fn(&mut self, f: &mut FnDecl) {
        let saved_locals = std::mem::take(&mut self.local_types);
        for p in &mut f.params {
            self.rewrite_type(&mut p.ty);
            self.local_types
                .insert(p.name.clone(), mangle_type_expr_mm(&p.ty));
        }
        if let Some(rt) = &mut f.ret_ty {
            self.rewrite_type(rt);
            self.fn_ret_types
                .insert(f.name.clone(), mangle_type_expr_mm(rt));
        }
        for s in &mut f.body {
            self.rewrite_stmt(s);
        }
        self.local_types = saved_locals;
    }

    fn infer_mm_expr_type(&self, expr: &Expr) -> Option<String> {
        match expr {
            Expr::IntLit { .. } => Some("i64".to_string()),
            Expr::FloatLit { .. } => Some("f64".to_string()),
            Expr::BoolLit { .. } => Some("bool".to_string()),
            Expr::CharLit { .. } => Some("char".to_string()),
            Expr::StringLit { .. } => Some("str".to_string()),
            Expr::Path { segments, .. } => {
                if segments.len() == 1 {
                    self.local_types
                        .get(&segments[0])
                        .or_else(|| self.const_types.get(&segments[0]))
                        .cloned()
                } else if segments.len() == 2 {
                    Some(segments[0].clone())
                } else {
                    None
                }
            }
            Expr::StructInit { path, .. } => path.last().cloned(),
            Expr::FieldAccess {
                receiver, field, ..
            } => {
                let rty = self.infer_mm_expr_type(receiver)?;
                self.struct_fields.get(&(rty, field.clone())).cloned()
            }
            Expr::Call { callee, .. } => {
                if let Expr::Path { segments, .. } = callee.as_ref() {
                    if segments.len() == 1 {
                        if let Some(rt) = self.fn_ret_types.get(&segments[0]) {
                            return Some(rt.clone());
                        }
                        if crate::checker::parse_arb_int_type(&segments[0]).is_some()
                            || matches!(segments[0].as_str(), "f16" | "bf16" | "f32" | "f64")
                        {
                            return Some(segments[0].clone());
                        }
                    }
                }
                None
            }
            Expr::UnaryNeg { inner, .. } => self.infer_mm_expr_type(inner),
            Expr::UnaryNot { .. } => Some("bool".to_string()),
            Expr::Binary { op, lhs, .. } => match op {
                BinOp::Eq
                | BinOp::NotEq
                | BinOp::Lt
                | BinOp::LtEq
                | BinOp::Gt
                | BinOp::GtEq
                | BinOp::And
                | BinOp::Or
                | BinOp::In => Some("bool".to_string()),
                _ => self.infer_mm_expr_type(lhs),
            },
            Expr::IfExpr { then_expr, .. } => self.infer_mm_expr_type(then_expr),
            _ => None,
        }
    }

    fn rewrite_type(&mut self, te: &mut TypeExpr) {
        for a in &mut te.args {
            match a {
                TypeArg::Type(inner) => self.rewrite_type(inner),
                TypeArg::Expr(e) => self.rewrite_expr(e),
                _ => {}
            }
        }
        if !te.args.is_empty() && self.generic_types.contains_key(&te.name) {
            if let Some(mangled) = self.instantiate_type(&te.name, &te.args) {
                te.name = mangled;
                te.args.clear();
            }
        }
    }

    fn rewrite_stmt(&mut self, stmt: &mut Stmt) {
        match stmt {
            Stmt::Let { name, ty, init, .. } => {
                if let Some(t) = ty {
                    self.rewrite_type(t);
                }
                self.rewrite_expr(init);
                let inferred = ty
                    .as_ref()
                    .map(|t| mangle_type_expr_mm(t))
                    .or_else(|| self.infer_mm_expr_type(init));
                if let Some(tn) = inferred {
                    self.local_types.insert(name.clone(), tn);
                }
            }
            Stmt::TupleLet { init, .. }
            | Stmt::ArrayLet { init, .. }
            | Stmt::BitLet { init, .. } => {
                self.rewrite_expr(init);
            }
            Stmt::Calc {
                start_expr, steps, ..
            } => {
                self.rewrite_expr(start_expr);
                for (_, e, _) in steps {
                    self.rewrite_expr(e);
                }
            }
            Stmt::Assign { value, .. } => self.rewrite_expr(value),
            Stmt::IndexAssign { index, value, .. } => {
                self.rewrite_expr(index);
                self.rewrite_expr(value);
            }
            Stmt::MultiIndexAssign { indices, value, .. } => {
                for idx in indices {
                    self.rewrite_expr(idx);
                }
                self.rewrite_expr(value);
            }
            Stmt::DynamicFieldAssign { value, .. } => {
                self.rewrite_expr(value);
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
                ..
            } => {
                self.rewrite_expr(cond);
                for s in then_body {
                    self.rewrite_stmt(s);
                }
                for s in else_body {
                    self.rewrite_stmt(s);
                }
            }
            Stmt::Guard {
                cond, else_body, ..
            } => {
                self.rewrite_expr(cond);
                for s in else_body {
                    self.rewrite_stmt(s);
                }
            }
            Stmt::ErrDefer { expr, .. } | Stmt::OkDefer { expr, .. } => {
                self.rewrite_expr(expr);
            }
            Stmt::StaticIf {
                cond,
                then_body,
                else_body,
                ..
            } => {
                self.rewrite_expr(cond);
                for s in then_body {
                    self.rewrite_stmt(s);
                }
                for s in else_body {
                    self.rewrite_stmt(s);
                }
            }
            Stmt::StaticFor {
                start, end, body, ..
            } => {
                self.rewrite_expr(start);
                self.rewrite_expr(end);
                for s in body {
                    self.rewrite_stmt(s);
                }
            }
            Stmt::While {
                cond,
                invariant,
                decreases,
                body,
                ..
            } => {
                self.rewrite_expr(cond);
                if let Some(inv) = invariant {
                    self.rewrite_expr(inv);
                }
                if let Some(d) = decreases {
                    self.rewrite_expr(d);
                }
                for s in body {
                    self.rewrite_stmt(s);
                }
            }
            Stmt::ForRange {
                start, end, body, ..
            } => {
                self.rewrite_expr(start);
                self.rewrite_expr(end);
                for s in body {
                    self.rewrite_stmt(s);
                }
            }
            Stmt::ForIn { iter, body, .. } => {
                self.rewrite_expr(iter);
                for s in body {
                    self.rewrite_stmt(s);
                }
            }
            Stmt::Match {
                scrutinee, arms, ..
            } => {
                self.rewrite_expr(scrutinee);
                for arm in arms {
                    if let Some(g) = &mut arm.guard {
                        self.rewrite_expr(g);
                    }
                    for s in &mut arm.body {
                        self.rewrite_stmt(s);
                    }
                }
            }
            Stmt::GhostBlock { body, .. } => {
                for s in body {
                    self.rewrite_stmt(s);
                }
            }
            Stmt::Return { expr, .. } => {
                if let Some(e) = expr {
                    self.rewrite_expr(e);
                }
            }
            Stmt::Defer { expr, .. } | Stmt::Expr { expr, .. } => self.rewrite_expr(expr),
            Stmt::Break { .. } | Stmt::Continue { .. } => {}
        }
    }

    fn rewrite_expr(&mut self, expr: &mut Expr) {
        match expr {
            Expr::Call {
                callee,
                type_args,
                args,
                ..
            } => {
                for a in type_args.iter_mut() {
                    if let TypeArg::Type(t) = a {
                        self.rewrite_type(t);
                    }
                }
                for a in args.iter_mut() {
                    self.rewrite_expr(&mut a.expr);
                }
                if !type_args.is_empty() {
                    if let Expr::Path { segments, .. } = callee.as_mut() {
                        if segments.len() == 1 && self.generic_fns.contains_key(&segments[0]) {
                            if let Some(mangled) = self.instantiate_fn(&segments[0], type_args) {
                                segments[0] = mangled;
                                type_args.clear();
                            }
                        } else if segments.len() == 1 && !self.multimethods.is_empty() {
                            let ptys: Vec<String> = type_args.iter().map(mangle_type_arg).collect();
                            if let Some(mangled) =
                                self.multimethods.get(&(segments[0].clone(), ptys)).cloned()
                            {
                                segments[0] = mangled;
                                type_args.clear();
                            }
                        }
                    }
                } else if !self.multimethods.is_empty() {
                    if let Expr::Path { segments, .. } = callee.as_mut() {
                        if segments.len() == 1 {
                            let inferred: Option<Vec<String>> = args
                                .iter()
                                .map(|a| self.infer_mm_expr_type(&a.expr))
                                .collect();
                            if let Some(ptys) = inferred {
                                if let Some(mangled) =
                                    self.multimethods.get(&(segments[0].clone(), ptys)).cloned()
                                {
                                    segments[0] = mangled;
                                }
                            }
                        }
                    }
                }
            }
            Expr::StructInit {
                path,
                type_args,
                fields,
                base,
                ..
            } => {
                for a in type_args.iter_mut() {
                    if let TypeArg::Type(t) = a {
                        self.rewrite_type(t);
                    }
                }
                for (_, fe) in fields.iter_mut() {
                    self.rewrite_expr(fe);
                }
                if let Some(b) = base.as_mut() {
                    self.rewrite_expr(b);
                }
                if !type_args.is_empty()
                    && path.len() == 1
                    && self.generic_types.contains_key(&path[0])
                {
                    if let Some(mangled) = self.instantiate_type(&path[0], type_args) {
                        path[0] = mangled;
                        type_args.clear();
                    }
                }
            }
            Expr::MethodCall { receiver, args, .. } => {
                self.rewrite_expr(receiver);
                for a in args {
                    self.rewrite_expr(&mut a.expr);
                }
            }
            Expr::FieldAccess { receiver, .. } | Expr::DynamicField { receiver, .. } => {
                self.rewrite_expr(receiver)
            }
            Expr::Index {
                receiver, index, ..
            } => {
                self.rewrite_expr(receiver);
                self.rewrite_expr(index);
            }
            Expr::MultiIndex {
                receiver, indices, ..
            } => {
                self.rewrite_expr(receiver);
                for idx in indices {
                    self.rewrite_expr(idx);
                }
            }
            Expr::Slice {
                receiver,
                start,
                end,
                ..
            } => {
                self.rewrite_expr(receiver);
                self.rewrite_expr(start);
                self.rewrite_expr(end);
            }
            Expr::Binary { lhs, rhs, .. } => {
                self.rewrite_expr(lhs);
                self.rewrite_expr(rhs);
            }
            Expr::UnaryNeg { inner, .. }
            | Expr::UnaryNot { inner, .. }
            | Expr::Try { inner, .. } => self.rewrite_expr(inner),
            Expr::OrElse { expr, fallback, .. } => {
                self.rewrite_expr(expr);
                for s in fallback {
                    self.rewrite_stmt(s);
                }
            }
            Expr::IfExpr {
                cond,
                then_expr,
                else_expr,
                ..
            } => {
                self.rewrite_expr(cond);
                self.rewrite_expr(then_expr);
                self.rewrite_expr(else_expr);
            }
            Expr::MatchExpr {
                scrutinee, arms, ..
            } => {
                self.rewrite_expr(scrutinee);
                for arm in arms {
                    if let Some(g) = &mut arm.guard {
                        self.rewrite_expr(g);
                    }
                    for st in &mut arm.body {
                        self.rewrite_stmt(st);
                    }
                }
            }
            Expr::ArrayLit { elements, .. } | Expr::Tuple { elements, .. } => {
                for el in elements {
                    self.rewrite_expr(el);
                }
            }
            Expr::EnumArrayLit { entries, .. } => {
                for (_, el, _) in entries {
                    self.rewrite_expr(el);
                }
            }
            Expr::BitPack { segments, .. } => {
                for (el, _, _) in segments {
                    self.rewrite_expr(el);
                }
            }
            Expr::Closure { body, .. } => self.rewrite_expr(body),
            Expr::Handle {
                expr,
                arms,
                handler,
                ..
            } => {
                self.rewrite_expr(expr);
                for arm in arms {
                    self.rewrite_expr(&mut arm.body);
                }
                if let Some(h) = handler {
                    self.rewrite_expr(h);
                }
            }
            _ => {}
        }
    }
}

fn subst_type_expr(te: &mut TypeExpr, subst: &BTreeMap<String, TypeExpr>) {
    if te.args.is_empty() {
        if let Some(repl) = subst.get(&te.name) {
            let span = te.span;
            *te = repl.clone();
            te.span = span;
            return;
        }
    }
    for a in &mut te.args {
        match a {
            TypeArg::Type(inner) => subst_type_expr(inner, subst),
            TypeArg::Expr(e) => subst_expr(e, subst),
            _ => {}
        }
    }
}

fn subst_stmt(stmt: &mut Stmt, subst: &BTreeMap<String, TypeExpr>) {
    match stmt {
        Stmt::Let { ty, init, .. } => {
            if let Some(t) = ty {
                subst_type_expr(t, subst);
            }
            subst_expr(init, subst);
        }
        Stmt::TupleLet { init, .. } | Stmt::ArrayLet { init, .. } | Stmt::BitLet { init, .. } => {
            subst_expr(init, subst);
        }
        Stmt::Calc {
            start_expr, steps, ..
        } => {
            subst_expr(start_expr, subst);
            for (_, e, _) in steps {
                subst_expr(e, subst);
            }
        }
        Stmt::Assign { value, .. } => subst_expr(value, subst),
        Stmt::IndexAssign { index, value, .. } => {
            subst_expr(index, subst);
            subst_expr(value, subst);
        }
        Stmt::MultiIndexAssign { indices, value, .. } => {
            for idx in indices {
                subst_expr(idx, subst);
            }
            subst_expr(value, subst);
        }
        Stmt::DynamicFieldAssign { value, .. } => {
            subst_expr(value, subst);
        }
        Stmt::If {
            cond,
            then_body,
            else_body,
            ..
        } => {
            subst_expr(cond, subst);
            for s in then_body {
                subst_stmt(s, subst);
            }
            for s in else_body {
                subst_stmt(s, subst);
            }
        }
        Stmt::Guard {
            cond, else_body, ..
        } => {
            subst_expr(cond, subst);
            for s in else_body {
                subst_stmt(s, subst);
            }
        }
        Stmt::ErrDefer { expr, .. } | Stmt::OkDefer { expr, .. } => subst_expr(expr, subst),
        Stmt::StaticIf {
            cond,
            then_body,
            else_body,
            ..
        } => {
            subst_expr(cond, subst);
            for s in then_body {
                subst_stmt(s, subst);
            }
            for s in else_body {
                subst_stmt(s, subst);
            }
        }
        Stmt::StaticFor {
            start, end, body, ..
        } => {
            subst_expr(start, subst);
            subst_expr(end, subst);
            for s in body {
                subst_stmt(s, subst);
            }
        }
        Stmt::While {
            cond,
            invariant,
            decreases,
            body,
            ..
        } => {
            subst_expr(cond, subst);
            if let Some(inv) = invariant {
                subst_expr(inv, subst);
            }
            if let Some(d) = decreases {
                subst_expr(d, subst);
            }
            for s in body {
                subst_stmt(s, subst);
            }
        }
        Stmt::ForRange {
            start, end, body, ..
        } => {
            subst_expr(start, subst);
            subst_expr(end, subst);
            for s in body {
                subst_stmt(s, subst);
            }
        }
        Stmt::ForIn { iter, body, .. } => {
            subst_expr(iter, subst);
            for s in body {
                subst_stmt(s, subst);
            }
        }
        Stmt::Match {
            scrutinee, arms, ..
        } => {
            subst_expr(scrutinee, subst);
            for arm in arms {
                if let Some(g) = &mut arm.guard {
                    subst_expr(g, subst);
                }
                for s in &mut arm.body {
                    subst_stmt(s, subst);
                }
            }
        }
        Stmt::GhostBlock { body, .. } => {
            for s in body {
                subst_stmt(s, subst);
            }
        }
        Stmt::Return { expr, .. } => {
            if let Some(e) = expr {
                subst_expr(e, subst);
            }
        }
        Stmt::Defer { expr, .. } | Stmt::Expr { expr, .. } => subst_expr(expr, subst),
        Stmt::Break { .. } | Stmt::Continue { .. } => {}
    }
}

fn subst_expr(expr: &mut Expr, subst: &BTreeMap<String, TypeExpr>) {
    match expr {
        Expr::Call {
            type_args, args, ..
        } => {
            for a in type_args {
                if let TypeArg::Type(t) = a {
                    subst_type_expr(t, subst);
                }
            }
            for a in args {
                subst_expr(&mut a.expr, subst);
            }
        }
        Expr::StructInit {
            type_args,
            fields,
            base,
            ..
        } => {
            for a in type_args {
                if let TypeArg::Type(t) = a {
                    subst_type_expr(t, subst);
                }
            }
            for (_, fe) in fields {
                subst_expr(fe, subst);
            }
            if let Some(b) = base {
                subst_expr(b, subst);
            }
        }
        Expr::EnumArrayLit { entries, .. } => {
            for (_, fe, _) in entries {
                subst_expr(fe, subst);
            }
        }
        Expr::BitPack { segments, .. } => {
            for (fe, _, _) in segments {
                subst_expr(fe, subst);
            }
        }
        Expr::MethodCall { receiver, args, .. } => {
            subst_expr(receiver, subst);
            for a in args {
                subst_expr(&mut a.expr, subst);
            }
        }
        Expr::FieldAccess { receiver, .. } | Expr::DynamicField { receiver, .. } => {
            subst_expr(receiver, subst)
        }
        Expr::Index {
            receiver, index, ..
        } => {
            subst_expr(receiver, subst);
            subst_expr(index, subst);
        }
        Expr::MultiIndex {
            receiver, indices, ..
        } => {
            subst_expr(receiver, subst);
            for idx in indices {
                subst_expr(idx, subst);
            }
        }
        Expr::Slice {
            receiver,
            start,
            end,
            ..
        } => {
            subst_expr(receiver, subst);
            subst_expr(start, subst);
            subst_expr(end, subst);
        }
        Expr::Binary { lhs, rhs, .. } => {
            subst_expr(lhs, subst);
            subst_expr(rhs, subst);
        }
        Expr::UnaryNeg { inner, .. } | Expr::UnaryNot { inner, .. } | Expr::Try { inner, .. } => {
            subst_expr(inner, subst)
        }
        Expr::OrElse { expr, fallback, .. } => {
            subst_expr(expr, subst);
            for s in fallback {
                subst_stmt(s, subst);
            }
        }
        Expr::IfExpr {
            cond,
            then_expr,
            else_expr,
            ..
        } => {
            subst_expr(cond, subst);
            subst_expr(then_expr, subst);
            subst_expr(else_expr, subst);
        }
        Expr::MatchExpr {
            scrutinee, arms, ..
        } => {
            subst_expr(scrutinee, subst);
            for arm in arms {
                if let Some(g) = &mut arm.guard {
                    subst_expr(g, subst);
                }
                for st in &mut arm.body {
                    subst_stmt(st, subst);
                }
            }
        }
        Expr::ArrayLit { elements, .. } | Expr::Tuple { elements, .. } => {
            for el in elements {
                subst_expr(el, subst);
            }
        }
        Expr::Closure { body, .. } => subst_expr(body, subst),
        _ => {}
    }
}
