//! Native zero-dependency Tier-2 SMT & Counterexample Engine (`apsis-smt`).
//!
//! Combines:
//! 1. Difference-logic / affine relational transitive closure (`a > b && b > c => a > c`) for
//!    unbounded symbolic contract verification without sampling limits, and
//! 2. Multi-dimensional refinement/boundary counterexample search (`E0501`) + `@rewrite`
//!    algebraic soundness equivalence verification (`E0502`).

use crate::ast::*;
use crate::diag::{Diagnostic, Span};
use std::collections::BTreeMap;

/// Module-wide refinement subtype metadata collected from `type Alias = T in lo..=hi`
/// and function parameter / return refinement bounds.
#[derive(Debug, Clone, Default)]
pub struct RefinementCtx {
    pub alias_ranges: BTreeMap<String, (f64, f64)>,
    pub alias_base_types: BTreeMap<String, String>,
    pub fn_param_ranges: BTreeMap<String, Vec<Option<(f64, f64)>>>,
    pub fn_ret_ranges: BTreeMap<String, (f64, f64)>,
    pub const_vals: BTreeMap<String, f64>,
    pub type_invariants: BTreeMap<String, Vec<Expr>>,
    pub struct_field_names: BTreeMap<String, Vec<String>>,
    pub struct_field_types: BTreeMap<String, Vec<(String, TypeExpr)>>,
    pub unit_enums: BTreeMap<String, Vec<String>>,
    pub fn_requires: BTreeMap<String, (Vec<String>, Vec<Expr>)>,
    pub fn_lemmas: BTreeMap<String, (Vec<String>, Vec<Expr>)>,
    pub inout_first_methods: std::collections::BTreeSet<String>,
    pub total_fns: std::collections::BTreeSet<String>,
}

impl RefinementCtx {
    pub fn from_module(module: &Module) -> Self {
        let mut ctx = Self::default();
        for item in &module.items {
            match item {
                Item::EnumDecl { name, variants, .. } => {
                    if variants.iter().all(|v| v.fields.is_empty()) {
                        ctx.unit_enums.insert(
                            name.clone(),
                            variants.iter().map(|v| v.name.clone()).collect(),
                        );
                    }
                }
                Item::TypeDecl {
                    name,
                    body,
                    invariants,
                    ..
                } => {
                    match body {
                        TypeDefBody::Alias(inner) => {
                            ctx.alias_base_types
                                .insert(name.clone(), inner.name.clone());
                            if let Some((lo_e, hi_e)) = inner.refinement.as_deref() {
                                if let (Some(lo), Some(hi)) =
                                    (eval_const_f64(lo_e), eval_const_f64(hi_e))
                                {
                                    ctx.alias_ranges.insert(name.clone(), (lo, hi));
                                }
                            }
                        }
                        TypeDefBody::Struct(fields) => {
                            ctx.struct_field_names.insert(
                                name.clone(),
                                fields.iter().map(|f| f.name.clone()).collect(),
                            );
                            ctx.struct_field_types.insert(
                                name.clone(),
                                fields
                                    .iter()
                                    .map(|f| (f.name.clone(), f.ty.clone()))
                                    .collect(),
                            );
                        }
                    }
                    if !invariants.is_empty() {
                        ctx.type_invariants.insert(name.clone(), invariants.clone());
                    }
                }
                _ => {}
            }
        }
        for item in &module.items {
            if let Item::ConstDecl { name, value, .. } = item {
                let const_env: BTreeMap<String, Interval> = ctx
                    .const_vals
                    .iter()
                    .map(|(k, &v)| (k.clone(), Interval::point(v)))
                    .collect();
                if let Some(iv) = eval_expr_interval(value, &const_env) {
                    if (iv.lo - iv.hi).abs() < 1e-12 && iv.lo.is_finite() {
                        ctx.const_vals.insert(name.clone(), iv.lo);
                    }
                }
            }
        }
        for item in &module.items {
            match item {
                Item::FnDecl(f) => ctx.register_fn(f),
                Item::ImplDecl { methods, .. } => {
                    for m in methods {
                        ctx.register_fn(m);
                    }
                }
                _ => {}
            }
        }
        ctx
    }

    fn register_fn(&mut self, f: &FnDecl) {
        if f.attrs.iter().any(|a| a.name == "total") {
            self.total_fns.insert(f.name.clone());
        }
        if f.params.first().is_some_and(|p| p.mode == ParamMode::Inout) {
            self.inout_first_methods.insert(f.name.clone());
        }
        let pranges: Vec<Option<(f64, f64)>> = f
            .params
            .iter()
            .map(|p| self.resolve_type_range(&p.ty))
            .collect();
        self.fn_param_ranges.insert(f.name.clone(), pranges);

        let mut ret_iv = Interval::top();
        if let Some(rt) = &f.ret_ty {
            if let Some((lo, hi)) = self.resolve_type_range(rt) {
                ret_iv = ret_iv.meet(Interval { lo, hi });
            }
        }
        // Inter-procedural SPARK `ensures` postcondition bound extraction:
        // extract static bounds on the return value (e.g. `ensures |r| r >= 1 && r <= 100`)
        // so callers automatically inherit proved callee postconditions.
        for ens in &f.ensures {
            let (res_name, body) = match ens {
                Expr::Closure { params, body, .. } => (
                    params.first().map(String::as_str).unwrap_or("result"),
                    body.as_ref(),
                ),
                other => ("result", other),
            };
            let mut r_env: BTreeMap<String, Interval> = self
                .const_vals
                .iter()
                .map(|(k, &v)| (k.clone(), Interval::point(v)))
                .collect();
            r_env.insert(res_name.to_string(), ret_iv);
            refine_interval_env(body, true, &mut r_env);
            if let Some(&refined) = r_env.get(res_name) {
                if !refined.is_empty() {
                    ret_iv = ret_iv.meet(refined);
                }
            }
        }
        if !ret_iv.is_empty() && (ret_iv.lo.is_finite() || ret_iv.hi.is_finite()) {
            self.fn_ret_ranges
                .insert(f.name.clone(), (ret_iv.lo, ret_iv.hi));
        }

        if !f.requires.is_empty() {
            let pnames: Vec<String> = f.params.iter().map(|p| p.name.clone()).collect();
            self.fn_requires
                .insert(f.name.clone(), (pnames, f.requires.clone()));
        }

        if f.attrs.iter().any(|a| a.name == "lemma") && !f.ensures.is_empty() {
            let pnames: Vec<String> = f.params.iter().map(|p| p.name.clone()).collect();
            self.fn_lemmas
                .insert(f.name.clone(), (pnames, f.ensures.clone()));
        }
    }

    pub fn eval_type_arg_const(&self, arg: &TypeArg) -> Option<i64> {
        match arg {
            TypeArg::ConstInt(v) => Some(*v),
            TypeArg::Type(t) if t.args.is_empty() => {
                self.const_vals.get(&t.name).map(|v| *v as i64)
            }
            TypeArg::Expr(e) => eval_expr(e, &self.const_vals).map(|v| v as i64),
            _ => None,
        }
    }

    pub fn extract_bvec_cap(&self, ty: &TypeExpr) -> Option<usize> {
        if ty.name == "BoundedVec" && ty.args.len() == 2 {
            let c = self.eval_type_arg_const(&ty.args[1])?;
            if c >= 1 {
                return Some(c as usize);
            }
        }
        None
    }

    pub fn extract_grid_dims(&self, ty: &TypeExpr) -> Option<(usize, usize)> {
        if matches!(ty.name.as_str(), "Grid" | "Matrix") && ty.args.len() == 3 {
            let r = self.eval_type_arg_const(&ty.args[1])?;
            let c = self.eval_type_arg_const(&ty.args[2])?;
            if r >= 1 && c >= 1 {
                return Some((r as usize, c as usize));
            }
        }
        None
    }

    pub fn resolve_type_range(&self, ty: &TypeExpr) -> Option<(f64, f64)> {
        if let Some((lo_e, hi_e)) = ty.refinement.as_deref() {
            if let (Some(lo), Some(hi)) = (
                eval_expr(lo_e, &self.const_vals),
                eval_expr(hi_e, &self.const_vals),
            ) {
                return Some((lo, hi));
            }
        }
        if ty.name == "Fin" && ty.args.len() == 1 {
            if let Some(n) = self.eval_type_arg_const(&ty.args[0]) {
                if n >= 1 {
                    return Some((0.0, (n - 1) as f64));
                }
            }
        }
        if ty.name == "char" {
            return Some((0.0, 0x10FFFF as f64));
        }
        if let Some((_, bits)) = crate::checker::parse_arb_int_type(&ty.name) {
            if bits <= 52 {
                if let Some((lo, hi)) = crate::checker::bounded_int_min_max_i64(&ty.name) {
                    return Some((lo as f64, hi as f64));
                }
            }
        }
        if let Some(vs) = self.unit_enums.get(&ty.name) {
            if !vs.is_empty() {
                return Some((0.0, (vs.len() - 1) as f64));
            }
        }
        self.alias_ranges.get(&ty.name).copied()
    }

    fn resolve_int_type_info(&self, ty_name: &str) -> Option<IntTypeInfo> {
        if let Some(info) = int_type_info(ty_name) {
            return Some(info);
        }
        let mut cur = ty_name;
        for _ in 0..8 {
            let Some(next) = self.alias_base_types.get(cur) else {
                break;
            };
            if let Some(info) = int_type_info(next) {
                return Some(info);
            }
            cur = next;
        }
        None
    }
}

pub fn verify_fn_contracts(f: &FnDecl, diagnostics: &mut Vec<Diagnostic>) {
    verify_fn_contracts_with_ctx(f, &RefinementCtx::default(), diagnostics);
}

pub fn verify_fn_contracts_with_ctx(
    f: &FnDecl,
    ctx: &RefinementCtx,
    diagnostics: &mut Vec<Diagnostic>,
) {
    // Verify `@rewrite(lhs: ..., rhs: ...)` soundness obligations on annotated functions
    for attr in &f.attrs {
        if attr.name == "rewrite" && attr.args.len() == 2 {
            verify_rewrite_equivalence(
                &f.name,
                &f.params,
                &attr.args[0].1,
                &attr.args[1].1,
                attr.span,
                diagnostics,
            );
        }
    }

    // Verify static refinement subtypes (`T in lo..=hi` and refinement type aliases, `E0503`)
    verify_refinement_subtypes(f, ctx, diagnostics);

    // Verify `while ... invariant <expr>` loop invariants (`E0506`)
    verify_loop_invariants(f, diagnostics);

    // Verify inter-procedural `requires` preconditions (`E0507`), static array bounds (`E0508`),
    // and SPARK AoRTE divide-by-zero (`E0509`)
    verify_callsite_preconditions_and_bounds(f, ctx, diagnostics);

    // Verify SPARK `@depends(...)` information-flow contracts (`E0510`)
    verify_depends_contracts(f, diagnostics);

    // Inspect any AnTT-style `proof_hole()` sites (`E0518`) and Dafny/Lean-4 `calc` proof chains (`E0519`)
    inspect_proof_holes(f, ctx, diagnostics);
    verify_calc_proof_chains(f, ctx, diagnostics);

    // Verify D-style struct `type invariant { ... }` preservation across `inout` mutations (`E0504`)
    verify_inout_type_invariants(f, ctx, diagnostics);

    if f.ensures.is_empty() {
        return;
    }

    // Fast path 1: Rattle/AnTT-class automated `omega` (weighted difference logic) +
    // `grind` (path-sensitive branch case-splitting) + `cc` (congruence closure) + `@lemma` import
    if discharge_omega_grind_cc(f, ctx) {
        return;
    }

    // Fast path 2: sound interval abstract interpretation across `requires`, `let`, `if/else`,
    // and arithmetic (`+ - * / abs clamp min max`) over unbounded domains.
    match check_interval_contracts(f, ctx) {
        IntervalVerdict::Proved => return,
        IntervalVerdict::Disproved(msg, span) => {
            diagnostics.push(Diagnostic::error("E0501", msg, span));
            return;
        }
        IntervalVerdict::Unknown => {
            // Optional Tier-2 Z3 bridge (opt-in via `APSIS_Z3=1` for nonlinear SMT-LIB2 `QF_NRA` proofs)
            if std::env::var_os("APSIS_Z3").is_some() {
                let query = export_fn_contract_smtlib2(f);
                match verify_smtlib2_with_z3(&query) {
                    Some(true) => return,
                    Some(false) => {
                        diagnostics.push(Diagnostic::error(
                            "E0501",
                            format!(
                                "SMT-LIB2/Z3 refuted postcondition `ensures` on `{}` (sat counterexample exists)",
                                f.name
                            ),
                            f.span,
                        ));
                        return;
                    }
                    None => {}
                }
            }
            if f.attrs.iter().any(|a| a.name == "total") {
                let span = f.ensures.first().map(|e| e.span()).unwrap_or(f.span);
                diagnostics.push(Diagnostic::error(
                    "E0501",
                    format!(
                        "`@total` function `{}` requires a constructive proof of all `ensures` postconditions (could not be discharged by `omega`/`grind`/`cc` or interval analysis)",
                        f.name
                    ),
                    span,
                ));
                return;
            }
        }
    }

    if f.params.len() > 3 {
        return;
    }

    let mut domains: Vec<(String, Vec<f64>)> = Vec::new();
    for p in &f.params {
        if let Some(samples) = sample_domain(&p.ty) {
            domains.push((p.name.clone(), samples));
        } else {
            return;
        }
    }

    let mut env = BTreeMap::new();
    search_counterexample(f, &domains, 0, &mut env, diagnostics);
}

fn sample_domain(ty: &TypeExpr) -> Option<Vec<f64>> {
    let is_num = matches!(
        ty.name.as_str(),
        "i8" | "i16" | "i32" | "i64" | "u8" | "u16" | "u32" | "u64" | "usize" | "f32" | "f64"
    );
    if !is_num {
        return None;
    }

    if let Some(bounds) = &ty.refinement {
        let lo = eval_const_f64(&bounds.0)?;
        let hi = eval_const_f64(&bounds.1)?;
        // Counterexamples must belong to the parameter domain. For example,
        // the midpoint of 0..=65535 is not a possible i64 input.
        let integral = !ty.name.starts_with('f');
        let mut pts = vec![lo, hi];
        for step in 1..16 {
            let t = (step as f64) / 16.0;
            let x = lo + (hi - lo) * t;
            let sample = if integral { x.round() } else { x };
            if sample > lo && sample < hi && pts.last() != Some(&sample) {
                pts.push(sample);
            }
        }
        return Some(pts);
    }

    if ty.name.starts_with('u') {
        Some(vec![0.0, 1.0, 2.0, 10.0, 50.0, 100.0, 1000.0])
    } else if ty.name.starts_with('i') {
        Some(vec![
            -1000.0, -100.0, -50.0, -10.0, -1.0, 0.0, 1.0, 10.0, 50.0, 100.0, 500.0, 1000.0,
        ])
    } else {
        Some(vec![
            -1000.0, -100.0, -50.0, -10.0, -1.0, 0.0, 1.0, 10.0, 10.001, 50.0, 100.0, 500.0, 1000.0,
        ])
    }
}

fn search_counterexample(
    f: &FnDecl,
    domains: &[(String, Vec<f64>)],
    idx: usize,
    env: &mut BTreeMap<String, f64>,
    diagnostics: &mut Vec<Diagnostic>,
) -> bool {
    if idx == domains.len() {
        // Check `requires` preconditions; skip inputs outside domain contract
        for req in &f.requires {
            match eval_expr(req, env) {
                Some(v) if v > 0.5 => {}
                Some(_) => return false,
                None => return false,
            }
        }

        // Evaluate pure function body to obtain return value (and post-state of `inout` params)
        let mut body_env = env.clone();
        let ret_val = match eval_stmts(&f.body, &mut body_env) {
            Some(v) => v,
            None if f.ret_ty.is_none() => 0.0,
            None => return false,
        };

        for ens in &f.ensures {
            let mut ens_env = body_env.clone();
            for (k, &v) in env.iter() {
                ens_env.insert(format!("__old__{k}"), v);
            }
            let ok = match ens {
                Expr::Closure { params, body, .. } => {
                    if let Some(res_name) = params.first() {
                        ens_env.insert(res_name.clone(), ret_val);
                    }
                    eval_expr(body, &ens_env)
                }
                other => {
                    ens_env.insert("result".to_string(), ret_val);
                    eval_expr(other, &ens_env)
                }
            };

            if let Some(v) = ok {
                if v < 0.5 {
                    let witness = env
                        .iter()
                        .map(|(k, val)| format!("{k} = {val}"))
                        .collect::<Vec<_>>()
                        .join(", ");
                    diagnostics.push(Diagnostic::error(
                        "E0501",
                        format!(
                            "contract `ensures` violated on `{}` — counterexample: ({witness}) produced result `{ret_val}`",
                            f.name
                        ),
                        ens.span(),
                    ));
                    return true;
                }
            }
        }
        return false;
    }

    let (ref name, ref samples) = domains[idx];
    for &val in samples {
        env.insert(name.clone(), val);
        if search_counterexample(f, domains, idx + 1, env, diagnostics) {
            return true;
        }
    }
    env.remove(name);
    false
}

fn eval_stmts(stmts: &[Stmt], env: &mut BTreeMap<String, f64>) -> Option<f64> {
    for stmt in stmts {
        match stmt {
            Stmt::Let { name, init, .. } => {
                let v = eval_expr(init, env)?;
                env.insert(name.clone(), v);
            }
            Stmt::Assign {
                target, op, value, ..
            } => {
                let rhs = eval_expr(value, env)?;
                let cur = *env.get(target)?;
                let next = match op {
                    AssignOp::Assign => rhs,
                    AssignOp::AddAssign => cur + rhs,
                    AssignOp::SubAssign => cur - rhs,
                    AssignOp::MulAssign => cur * rhs,
                    AssignOp::DivAssign => cur / rhs,
                    AssignOp::BitAndAssign => ((cur as i64) & (rhs as i64)) as f64,
                    AssignOp::BitOrAssign => ((cur as i64) | (rhs as i64)) as f64,
                    AssignOp::BitXorAssign => ((cur as i64) ^ (rhs as i64)) as f64,
                    AssignOp::ShlAssign => ((cur as i64).wrapping_shl((rhs as u32) & 63)) as f64,
                    AssignOp::ShrAssign => {
                        (((cur as u64).wrapping_shr((rhs as u32) & 63)) as i64) as f64
                    }
                };
                env.insert(target.clone(), next);
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
                ..
            } => {
                let c = eval_expr(cond, env)?;
                let branch = if c > 0.5 { then_body } else { else_body };
                if let Some(ret) = eval_stmts(branch, env) {
                    return Some(ret);
                }
            }
            Stmt::Guard {
                cond, else_body, ..
            } => {
                let c = eval_expr(cond, env)?;
                if c <= 0.5 {
                    if let Some(ret) = eval_stmts(else_body, env) {
                        return Some(ret);
                    }
                }
            }
            Stmt::Return { expr, .. } => {
                return match expr {
                    Some(e) => eval_expr(e, env),
                    None => Some(0.0),
                };
            }
            Stmt::Expr { expr, .. } => {
                let _ = eval_expr(expr, env)?;
            }
            Stmt::Defer { .. }
            | Stmt::ErrDefer { .. }
            | Stmt::OkDefer { .. }
            | Stmt::StaticIf { .. }
            | Stmt::StaticFor { .. }
            | Stmt::Break { .. }
            | Stmt::Continue { .. }
            | Stmt::GhostBlock { .. }
            | Stmt::Calc { .. } => {}
            Stmt::While { .. }
            | Stmt::ForRange { .. }
            | Stmt::ForIn { .. }
            | Stmt::TupleLet { .. }
            | Stmt::ArrayLet { .. }
            | Stmt::BitLet { .. }
            | Stmt::IndexAssign { .. }
            | Stmt::MultiIndexAssign { .. }
            | Stmt::DynamicFieldAssign { .. }
            | Stmt::Match { .. } => return None,
        }
    }
    None
}

#[allow(dead_code)]
fn eval_const_f64(expr: &Expr) -> Option<f64> {
    eval_expr(expr, &BTreeMap::new())
}

fn eval_expr(expr: &Expr, env: &BTreeMap<String, f64>) -> Option<f64> {
    match expr {
        Expr::IntLit { value, .. } => Some(*value as f64),
        Expr::CharLit { value, .. } => Some(*value as f64),
        Expr::FloatLit { value, .. } => Some(*value),
        Expr::BoolLit { value, .. } => Some(if *value { 1.0 } else { 0.0 }),
        Expr::Path { segments, .. } if segments.len() == 1 => env.get(&segments[0]).copied(),
        Expr::Path { segments, .. } if segments.len() == 2 => env
            .get(&format!("{}.{}", segments[0], segments[1]))
            .copied(),
        Expr::FieldAccess {
            receiver, field, ..
        } => {
            if let Expr::Path { segments, .. } = receiver.as_ref() {
                if segments.len() == 1 {
                    return env.get(&format!("{}.{field}", segments[0])).copied();
                }
            }
            None
        }
        Expr::UnaryNeg { inner, .. } => Some(-eval_expr(inner, env)?),
        Expr::UnaryNot { inner, .. } => {
            let v = eval_expr(inner, env)?;
            Some(if v < 0.5 { 1.0 } else { 0.0 })
        }
        Expr::IfExpr {
            cond,
            then_expr,
            else_expr,
            ..
        } => {
            if eval_expr(cond, env)? > 0.5 {
                eval_expr(then_expr, env)
            } else {
                eval_expr(else_expr, env)
            }
        }
        Expr::MatchExpr {
            scrutinee, arms, ..
        } => {
            let sv = eval_expr(scrutinee, env)?;
            for arm in arms {
                fn pat_matches(pat: &Pattern, sv: f64) -> bool {
                    match pat {
                        Pattern::Wildcard(_) | Pattern::Ident(_, _) => true,
                        Pattern::IntLit(v, _) => (sv - (*v as f64)).abs() < 1e-9,
                        Pattern::Range {
                            start,
                            end,
                            inclusive,
                            ..
                        } => {
                            let lo = *start as f64;
                            let hi = *end as f64;
                            if *inclusive {
                                sv >= lo - 1e-9 && sv <= hi + 1e-9
                            } else {
                                sv >= lo - 1e-9 && sv < hi - 1e-9
                            }
                        }
                        Pattern::Or(alts, _) => alts.iter().any(|a| pat_matches(a, sv)),
                        Pattern::Variant { .. } | Pattern::BitString { .. } => false,
                    }
                }
                let matched = pat_matches(&arm.pattern, sv);
                if matched {
                    let mut arm_env = env.clone();
                    if let Pattern::Ident(name, _) = &arm.pattern {
                        arm_env.insert(name.clone(), sv);
                    }
                    if let Some(guard) = &arm.guard {
                        if eval_expr(guard, &arm_env)? <= 0.5 {
                            continue;
                        }
                    }
                    if let Some((last, init_stmts)) = arm.body.split_last() {
                        if let Some(r) = eval_stmts(init_stmts, &mut arm_env) {
                            return Some(r);
                        }
                        if let Stmt::Expr { expr, .. } = last {
                            return eval_expr(expr, &arm_env);
                        }
                    }
                    return None;
                }
            }
            None
        }
        Expr::Call { callee, args, .. } => {
            if let Expr::Path { segments, .. } = callee.as_ref() {
                let name = segments.join(".");
                if name == "Fin" && args.len() == 1 {
                    return eval_expr(&args[0].expr, env);
                }
                if name == "old" && args.len() == 1 {
                    let mut old_env = env.clone();
                    for (k, &v) in env {
                        if let Some(orig) = k.strip_prefix("__old__") {
                            old_env.insert(orig.to_string(), v);
                        }
                    }
                    return eval_expr(&args[0].expr, &old_env);
                }
                if name == "clamp" && args.len() == 3 {
                    let x = eval_expr(&args[0].expr, env)?;
                    let lo = eval_expr(&args[1].expr, env)?;
                    let hi = eval_expr(&args[2].expr, env)?;
                    return Some(x.clamp(lo, hi));
                }
                if name == "abs" && args.len() == 1 {
                    return Some(eval_expr(&args[0].expr, env)?.abs());
                }
                if name == "ord" && args.len() == 1 {
                    return eval_expr(&args[0].expr, env);
                }
                if name == "succ" && args.len() == 1 {
                    return Some(eval_expr(&args[0].expr, env)? + 1.0);
                }
                if name == "pred" && args.len() == 1 {
                    return Some(eval_expr(&args[0].expr, env)? - 1.0);
                }
                if name == "min" && args.len() == 2 {
                    return Some(
                        eval_expr(&args[0].expr, env)?.min(eval_expr(&args[1].expr, env)?),
                    );
                }
                if name == "max" && args.len() == 2 {
                    return Some(
                        eval_expr(&args[0].expr, env)?.max(eval_expr(&args[1].expr, env)?),
                    );
                }
                if matches!(name.as_str(), "forall" | "exists") && args.len() == 3 {
                    let lo = eval_expr(&args[0].expr, env)? as i64;
                    let hi = eval_expr(&args[1].expr, env)? as i64;
                    if hi - lo > 256 {
                        return None;
                    }
                    if let Expr::Closure { params, body, .. } = &args[2].expr {
                        if let Some(var) = params.first() {
                            let is_all = name == "forall";
                            let mut sub_env = env.clone();
                            for i in lo..hi {
                                sub_env.insert(var.clone(), i as f64);
                                let ok = eval_expr(body, &sub_env)? > 0.5;
                                if is_all && !ok {
                                    return Some(0.0);
                                }
                                if !is_all && ok {
                                    return Some(1.0);
                                }
                            }
                            return Some(if is_all { 1.0 } else { 0.0 });
                        }
                    }
                }
            }
            None
        }
        Expr::Binary { op, lhs, rhs, .. } => {
            let l = eval_expr(lhs, env)?;
            let r = eval_expr(rhs, env)?;
            let res = match op {
                BinOp::Add | BinOp::DotAdd => l + r,
                BinOp::Sub | BinOp::DotSub => l - r,
                BinOp::Mul | BinOp::DotMul => l * r,
                BinOp::WrapAdd => (l as i64).wrapping_add(r as i64) as f64,
                BinOp::WrapSub => (l as i64).wrapping_sub(r as i64) as f64,
                BinOp::WrapMul => (l as i64).wrapping_mul(r as i64) as f64,
                BinOp::SatAdd => (l as i64).saturating_add(r as i64) as f64,
                BinOp::SatSub => (l as i64).saturating_sub(r as i64) as f64,
                BinOp::SatMul => (l as i64).saturating_mul(r as i64) as f64,
                BinOp::Div | BinOp::DotDiv => {
                    if r.abs() < 1e-15 {
                        return None;
                    }
                    l / r
                }
                BinOp::Rem => l % r,
                BinOp::Eq => {
                    if (l - r).abs() < 1e-9 {
                        1.0
                    } else {
                        0.0
                    }
                }
                BinOp::NotEq => {
                    if (l - r).abs() >= 1e-9 {
                        1.0
                    } else {
                        0.0
                    }
                }
                BinOp::Lt => {
                    if l < r {
                        1.0
                    } else {
                        0.0
                    }
                }
                BinOp::LtEq => {
                    if l <= r {
                        1.0
                    } else {
                        0.0
                    }
                }
                BinOp::Gt => {
                    if l > r {
                        1.0
                    } else {
                        0.0
                    }
                }
                BinOp::GtEq => {
                    if l >= r {
                        1.0
                    } else {
                        0.0
                    }
                }
                BinOp::And => {
                    if l > 0.5 && r > 0.5 {
                        1.0
                    } else {
                        0.0
                    }
                }
                BinOp::Or => {
                    if l > 0.5 || r > 0.5 {
                        1.0
                    } else {
                        0.0
                    }
                }
                BinOp::BitAnd => (((l as i64 as u64) & (r as i64 as u64)) as i64) as f64,
                BinOp::BitOr => (((l as i64 as u64) | (r as i64 as u64)) as i64) as f64,
                BinOp::BitXor => (((l as i64 as u64) ^ (r as i64 as u64)) as i64) as f64,
                BinOp::Shl => (((l as i64 as u64) << ((r as i64 as u64) & 63)) as i64) as f64,
                BinOp::Shr => (((l as i64 as u64) >> ((r as i64 as u64) & 63)) as i64) as f64,
                BinOp::In => {
                    let bit = ((r as i64 as u64) >> ((l as i64 as u64) & 63)) & 1;
                    if bit != 0 {
                        1.0
                    } else {
                        0.0
                    }
                }
                BinOp::Pipe => return None,
            };
            Some(res)
        }
        _ => None,
    }
}

/// Automated `omega` (weighted difference-logic `u - v >= c`), `grind` (path-sensitive
/// branch case-splitting across `if/else` & `guard`), `cc` (congruence closure `a == b => g(a) == g(b)`),
/// and modular `@lemma` proof-import engine.
fn discharge_omega_grind_cc(f: &FnDecl, ctx: &RefinementCtx) -> bool {
    const ZERO_VAR: &str = "$0";
    let mut vars: Vec<String> = vec![ZERO_VAR.to_string()];
    for p in &f.params {
        if !vars.contains(&p.name) {
            vars.push(p.name.clone());
        }
    }
    let mut base_edges: Vec<(usize, usize, i64)> = Vec::new();
    let mut call_terms: Vec<(String, Vec<usize>, usize)> = Vec::new();

    for p in &f.params {
        if let Some((lo, hi)) = ctx.resolve_type_range(&p.ty) {
            let u = omega_var_idx(&p.name, &mut vars);
            let z = 0usize;
            if lo.is_finite() {
                base_edges.push((u, z, lo.ceil() as i64));
            }
            if hi.is_finite() {
                base_edges.push((z, u, -(hi.floor() as i64)));
            }
        } else if let Some(info) = int_type_info(&p.ty.name) {
            let u = omega_var_idx(&p.name, &mut vars);
            if info.min == 0 {
                base_edges.push((u, 0, 0));
            }
            if info.bits < 63 {
                base_edges.push((u, 0, info.min as i64));
                base_edges.push((0, u, -(info.max as i64)));
            }
        }
        if p.ty.name == "Array" && p.ty.args.len() >= 2 {
            if let Some(n) = ctx.eval_type_arg_const(&p.ty.args[1]) {
                if n >= 0 {
                    let pv = omega_var_idx(&p.name, &mut vars);
                    let len_key = format!("$cc:len({pv})");
                    let lv = omega_var_idx(&len_key, &mut vars);
                    call_terms.push(("len".to_string(), vec![pv], lv));
                    base_edges.push((lv, 0, n));
                    base_edges.push((0, lv, -n));
                }
            }
        }
        if let Some(sfields) = ctx.struct_field_types.get(&p.ty.name) {
            for (fname, fty) in sfields {
                let fpath = format!("{}.{fname}", p.name);
                if let Some((lo, hi)) = ctx.resolve_type_range(fty) {
                    let fu = omega_var_idx(&fpath, &mut vars);
                    if lo.is_finite() {
                        base_edges.push((fu, 0, lo.ceil() as i64));
                    }
                    if hi.is_finite() {
                        base_edges.push((0, fu, -(hi.floor() as i64)));
                    }
                } else if let Some(info) = int_type_info(&fty.name) {
                    let fu = omega_var_idx(&fpath, &mut vars);
                    if info.min == 0 {
                        base_edges.push((fu, 0, 0));
                    }
                    if info.bits < 63 {
                        base_edges.push((fu, 0, info.min as i64));
                        base_edges.push((0, fu, -(info.max as i64)));
                    }
                }
                if fty.name == "Array" && fty.args.len() >= 2 {
                    if let Some(n) = ctx.eval_type_arg_const(&fty.args[1]) {
                        if n >= 0 {
                            let fv = omega_var_idx(&fpath, &mut vars);
                            let len_key = format!("$cc:len({fv})");
                            let lv = omega_var_idx(&len_key, &mut vars);
                            call_terms.push(("len".to_string(), vec![fv], lv));
                            base_edges.push((lv, 0, n));
                            base_edges.push((0, lv, -n));
                        }
                    }
                }
            }
        }
    }
    for req in &f.requires {
        collect_omega_fact(req, true, &mut vars, &mut base_edges, &mut call_terms);
    }

    let mut saw_return = false;
    let ok = grind_verify_stmts(
        &f.body,
        &f.ensures,
        ctx,
        &mut vars,
        &mut base_edges,
        &mut call_terms,
        &mut saw_return,
    );
    ok && saw_return
}

fn omega_var_idx(name: &str, vars: &mut Vec<String>) -> usize {
    if let Some(p) = vars.iter().position(|v| v == name) {
        p
    } else {
        vars.push(name.to_string());
        vars.len() - 1
    }
}

/// Parses an expression as `(var_idx, constant_offset)` representing `var + offset`,
/// or registers a pure function call term `fn_name(arg0, ...)` for Congruence Closure (`cc`).
fn omega_term_offset(
    expr: &Expr,
    vars: &mut Vec<String>,
    call_terms: &mut Vec<(String, Vec<usize>, usize)>,
) -> Option<(usize, i64)> {
    match expr {
        Expr::IntLit { value, .. } => Some((0, *value)),
        Expr::UnaryNeg { inner, .. } => {
            if let Expr::IntLit { value, .. } = inner.as_ref() {
                Some((0, -(*value)))
            } else {
                None
            }
        }
        Expr::Path { segments, .. } if segments.len() == 1 => {
            Some((omega_var_idx(&segments[0], vars), 0))
        }
        Expr::Path { segments, .. } if segments.len() == 2 => Some((
            omega_var_idx(&format!("{}.{}", segments[0], segments[1]), vars),
            0,
        )),
        Expr::FieldAccess {
            receiver, field, ..
        } => {
            if let Expr::Path { segments, .. } = receiver.as_ref() {
                if segments.len() == 1 {
                    return Some((omega_var_idx(&format!("{}.{field}", segments[0]), vars), 0));
                }
            }
            None
        }
        Expr::Index {
            receiver, index, ..
        } => {
            let (rv, roff) = omega_term_offset(receiver, vars, call_terms)?;
            if roff != 0 {
                return None;
            }
            let (iv_base, ioff) = omega_term_offset(index, vars, call_terms)?;
            let iv = if ioff == 0 && iv_base != 0 {
                iv_base
            } else {
                omega_var_idx(&format!("$idx_off:{iv_base}+{ioff}"), vars)
            };
            let key = format!("$cc:__idx({rv},{iv})");
            let term_idx = omega_var_idx(&key, vars);
            if !call_terms.iter().any(|(_, _, ti)| *ti == term_idx) {
                call_terms.push(("__idx".to_string(), vec![rv, iv], term_idx));
            }
            Some((term_idx, 0))
        }
        Expr::MethodCall {
            receiver,
            method,
            args,
            ..
        } => {
            if method == "len" && args.is_empty() {
                let (rv, roff) = omega_term_offset(receiver, vars, call_terms)?;
                if roff != 0 {
                    return None;
                }
                let key = format!("$cc:len({rv})");
                let term_idx = omega_var_idx(&key, vars);
                if !call_terms.iter().any(|(_, _, ti)| *ti == term_idx) {
                    call_terms.push(("len".to_string(), vec![rv], term_idx));
                }
                return Some((term_idx, 0));
            }
            if method == "at" && args.len() == 1 {
                let (rv, roff) = omega_term_offset(receiver, vars, call_terms)?;
                if roff != 0 {
                    return None;
                }
                let (iv_base, ioff) = omega_term_offset(&args[0].expr, vars, call_terms)?;
                let iv = if ioff == 0 && iv_base != 0 {
                    iv_base
                } else {
                    omega_var_idx(&format!("$idx_off:{iv_base}+{ioff}"), vars)
                };
                let key = format!("$cc:__idx({rv},{iv})");
                let term_idx = omega_var_idx(&key, vars);
                if !call_terms.iter().any(|(_, _, ti)| *ti == term_idx) {
                    call_terms.push(("__idx".to_string(), vec![rv, iv], term_idx));
                }
                return Some((term_idx, 0));
            }
            None
        }
        Expr::Call { callee, args, .. } => {
            if let Expr::Path { segments, .. } = callee.as_ref() {
                if segments.len() == 1 {
                    if matches!(segments[0].as_str(), "old" | "ord") && args.len() == 1 {
                        return omega_term_offset(&args[0].expr, vars, call_terms);
                    }
                    if segments[0] == "succ" && args.len() == 1 {
                        let (u, c) = omega_term_offset(&args[0].expr, vars, call_terms)?;
                        return Some((u, c.saturating_add(1)));
                    }
                    if segments[0] == "pred" && args.len() == 1 {
                        let (u, c) = omega_term_offset(&args[0].expr, vars, call_terms)?;
                        return Some((u, c.saturating_sub(1)));
                    }
                    let mut arg_vars = Vec::with_capacity(args.len());
                    for a in args {
                        let (vi, off) = omega_term_offset(&a.expr, vars, call_terms)?;
                        if off != 0 {
                            return None;
                        }
                        arg_vars.push(vi);
                    }
                    let key = format!(
                        "$cc:{}({})",
                        segments[0],
                        arg_vars
                            .iter()
                            .map(usize::to_string)
                            .collect::<Vec<_>>()
                            .join(",")
                    );
                    let term_idx = omega_var_idx(&key, vars);
                    if !call_terms.iter().any(|(_, _, ti)| *ti == term_idx) {
                        call_terms.push((segments[0].clone(), arg_vars, term_idx));
                    }
                    return Some((term_idx, 0));
                }
            }
            None
        }
        Expr::Binary { op, lhs, rhs, .. } => match op {
            BinOp::Add => {
                let l = omega_term_offset(lhs, vars, call_terms);
                let r = omega_term_offset(rhs, vars, call_terms);
                match (l, r) {
                    (Some((u, c1)), Some((0, c2))) | (Some((0, c1)), Some((u, c2))) => {
                        Some((u, c1.saturating_add(c2)))
                    }
                    (Some((u1, c1)), Some((u2, c2))) => {
                        let (lo_u, hi_u) = if u1 <= u2 { (u1, u2) } else { (u2, u1) };
                        let key = format!("$cc:__add({lo_u},{hi_u})");
                        let term_idx = omega_var_idx(&key, vars);
                        if !call_terms
                            .iter()
                            .any(|(f, a, ti)| *ti == term_idx && f == "__add" && *a == vec![u1, u2])
                        {
                            call_terms.push(("__add".to_string(), vec![u1, u2], term_idx));
                        }
                        if u1 != u2
                            && !call_terms.iter().any(|(f, a, ti)| {
                                *ti == term_idx && f == "__add" && *a == vec![u2, u1]
                            })
                        {
                            call_terms.push(("__add".to_string(), vec![u2, u1], term_idx));
                        }
                        Some((term_idx, c1.saturating_add(c2)))
                    }
                    _ => None,
                }
            }
            BinOp::Sub => {
                if let (Some((u, c1)), Some((0, c2))) = (
                    omega_term_offset(lhs, vars, call_terms),
                    omega_term_offset(rhs, vars, call_terms),
                ) {
                    Some((u, c1.saturating_sub(c2)))
                } else {
                    None
                }
            }
            _ => None,
        },
        _ => None,
    }
}

/// Also recognizes `u - v` on one side against a constant `k` on the other (e.g. `a - b >= 0` or `hash(a) - hash(b) == 0`).
fn omega_diff_vs_const(
    expr: &Expr,
    vars: &mut Vec<String>,
    call_terms: &mut Vec<(String, Vec<usize>, usize)>,
) -> Option<(usize, usize, i64)> {
    if let Expr::Binary {
        op: BinOp::Sub,
        lhs,
        rhs,
        ..
    } = expr
    {
        let (u, c1) = omega_term_offset(lhs, vars, call_terms)?;
        let (v, c2) = omega_term_offset(rhs, vars, call_terms)?;
        return Some((u, v, c1.saturating_sub(c2)));
    }
    let (u, c) = omega_term_offset(expr, vars, call_terms)?;
    Some((u, 0, c))
}

fn collect_omega_fact(
    expr: &Expr,
    truth: bool,
    vars: &mut Vec<String>,
    edges: &mut Vec<(usize, usize, i64)>,
    call_terms: &mut Vec<(String, Vec<usize>, usize)>,
) {
    if let Expr::UnaryNot { inner, .. } = expr {
        collect_omega_fact(inner, !truth, vars, edges, call_terms);
        return;
    }
    let Expr::Binary { op, lhs, rhs, .. } = expr else {
        return;
    };
    if *op == BinOp::And && truth {
        collect_omega_fact(lhs, true, vars, edges, call_terms);
        collect_omega_fact(rhs, true, vars, edges, call_terms);
        return;
    }
    if *op == BinOp::Or && !truth {
        collect_omega_fact(lhs, false, vars, edges, call_terms);
        collect_omega_fact(rhs, false, vars, edges, call_terms);
        return;
    }
    let eff_op = if truth {
        *op
    } else {
        match op {
            BinOp::Gt => BinOp::LtEq,
            BinOp::GtEq => BinOp::Lt,
            BinOp::Lt => BinOp::GtEq,
            BinOp::LtEq => BinOp::Gt,
            BinOp::Eq => BinOp::NotEq,
            BinOp::NotEq => BinOp::Eq,
            _ => return,
        }
    };

    // Case A: `(u - v + off) <op> k`
    if let (Some((u, v, off)), Some((0, k))) = (
        omega_diff_vs_const(lhs, vars, call_terms),
        omega_term_offset(rhs, vars, call_terms),
    ) {
        let c = k.saturating_sub(off);
        match eff_op {
            BinOp::GtEq => edges.push((u, v, c)),
            BinOp::Gt => edges.push((u, v, c.saturating_add(1))),
            BinOp::LtEq => edges.push((v, u, -c)),
            BinOp::Lt => edges.push((v, u, (-c).saturating_add(1))),
            BinOp::Eq => {
                edges.push((u, v, c));
                edges.push((v, u, -c));
            }
            _ => {}
        }
        return;
    }

    // Case B: `(u + c1) <op> (v + c2)` => `u - v <op> c2 - c1`
    if let (Some((u, c1)), Some((v, c2))) = (
        omega_term_offset(lhs, vars, call_terms),
        omega_term_offset(rhs, vars, call_terms),
    ) {
        let c = c2.saturating_sub(c1);
        match eff_op {
            BinOp::GtEq => edges.push((u, v, c)),
            BinOp::Gt => edges.push((u, v, c.saturating_add(1))),
            BinOp::LtEq => edges.push((v, u, -c)),
            BinOp::Lt => edges.push((v, u, (-c).saturating_add(1))),
            BinOp::Eq => {
                edges.push((u, v, c));
                edges.push((v, u, -c));
            }
            _ => {}
        }
    }
}

fn subst_lemma_expr(expr: &Expr, subst: &BTreeMap<String, Expr>) -> Expr {
    match expr {
        Expr::Path { segments, .. } if segments.len() == 1 => {
            if let Some(rep) = subst.get(&segments[0]) {
                return rep.clone();
            }
            expr.clone()
        }
        Expr::Binary { op, lhs, rhs, span } => Expr::Binary {
            op: *op,
            lhs: Box::new(subst_lemma_expr(lhs, subst)),
            rhs: Box::new(subst_lemma_expr(rhs, subst)),
            span: *span,
        },
        Expr::UnaryNeg { inner, span } => Expr::UnaryNeg {
            inner: Box::new(subst_lemma_expr(inner, subst)),
            span: *span,
        },
        Expr::UnaryNot { inner, span } => Expr::UnaryNot {
            inner: Box::new(subst_lemma_expr(inner, subst)),
            span: *span,
        },
        Expr::Call {
            callee,
            type_args,
            args,
            span,
        } => Expr::Call {
            callee: Box::new(subst_lemma_expr(callee, subst)),
            type_args: type_args.clone(),
            args: args
                .iter()
                .map(|a| CallArg {
                    label: a.label.clone(),
                    mode: a.mode,
                    expr: subst_lemma_expr(&a.expr, subst),
                    span: a.span,
                })
                .collect(),
            span: *span,
        },
        Expr::Closure { body, .. } => subst_lemma_expr(body, subst),
        _ => expr.clone(),
    }
}

fn import_lemma_facts_from_expr(
    expr: &Expr,
    ctx: &RefinementCtx,
    vars: &mut Vec<String>,
    edges: &mut Vec<(usize, usize, i64)>,
    call_terms: &mut Vec<(String, Vec<usize>, usize)>,
) {
    if let Expr::Call { callee, args, .. } = expr {
        if let Expr::Path { segments, .. } = callee.as_ref() {
            if segments.len() == 1 {
                if segments[0] == "assert" || segments[0] == "ghost_assert" {
                    if let Some(a0) = args.first() {
                        collect_omega_fact(&a0.expr, true, vars, edges, call_terms);
                    }
                    return;
                }
                if let Some((pnames, lensures)) = ctx.fn_lemmas.get(&segments[0]) {
                    if pnames.len() == args.len() {
                        let mut subst = BTreeMap::new();
                        for (pn, ca) in pnames.iter().zip(args.iter()) {
                            subst.insert(pn.clone(), ca.expr.clone());
                        }
                        for ens in lensures {
                            let inst = subst_lemma_expr(ens, &subst);
                            collect_omega_fact(&inst, true, vars, edges, call_terms);
                        }
                    }
                }
            }
        }
    }
}

fn grind_verify_stmts(
    stmts: &[Stmt],
    ensures: &[Expr],
    ctx: &RefinementCtx,
    vars: &mut Vec<String>,
    edges: &mut Vec<(usize, usize, i64)>,
    call_terms: &mut Vec<(String, Vec<usize>, usize)>,
    saw_return: &mut bool,
) -> bool {
    for (idx, st) in stmts.iter().enumerate() {
        match st {
            Stmt::Let {
                is_mut, name, init, ..
            } => {
                import_lemma_facts_from_expr(init, ctx, vars, edges, call_terms);
                if !*is_mut {
                    if let Some((u, v, off)) = omega_diff_vs_const(init, vars, call_terms) {
                        if v == 0 {
                            let lhs_i = omega_var_idx(name, vars);
                            edges.push((lhs_i, u, off));
                            edges.push((u, lhs_i, -off));
                        }
                    }
                }
            }
            Stmt::Expr { expr, .. } => {
                import_lemma_facts_from_expr(expr, ctx, vars, edges, call_terms);
            }
            Stmt::Calc {
                start_expr,
                steps,
                span,
            } => {
                export_calc_theorem(start_expr, steps, *span, vars, edges, call_terms);
            }
            Stmt::GhostBlock { body, .. } => {
                for gs in body {
                    match gs {
                        Stmt::Expr { expr, .. } | Stmt::Let { init: expr, .. } => {
                            import_lemma_facts_from_expr(expr, ctx, vars, edges, call_terms);
                        }
                        Stmt::Calc {
                            start_expr,
                            steps,
                            span,
                        } => {
                            export_calc_theorem(start_expr, steps, *span, vars, edges, call_terms);
                        }
                        _ => {}
                    }
                }
            }
            Stmt::Guard {
                cond, else_body, ..
            } => {
                let mut else_vars = vars.clone();
                let mut else_edges = edges.clone();
                let mut else_calls = call_terms.clone();
                collect_omega_fact(
                    cond,
                    false,
                    &mut else_vars,
                    &mut else_edges,
                    &mut else_calls,
                );
                if !grind_verify_stmts(
                    else_body,
                    ensures,
                    ctx,
                    &mut else_vars,
                    &mut else_edges,
                    &mut else_calls,
                    saw_return,
                ) {
                    return false;
                }
                collect_omega_fact(cond, true, vars, edges, call_terms);
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
                ..
            } => {
                let rest = &stmts[idx + 1..];
                let mut then_seq = then_body.clone();
                then_seq.extend_from_slice(rest);
                let mut else_seq = else_body.clone();
                else_seq.extend_from_slice(rest);

                let mut tv = vars.clone();
                let mut te = edges.clone();
                let mut tc = call_terms.clone();
                collect_omega_fact(cond, true, &mut tv, &mut te, &mut tc);
                if !grind_verify_stmts(
                    &then_seq, ensures, ctx, &mut tv, &mut te, &mut tc, saw_return,
                ) {
                    return false;
                }

                let mut ev = vars.clone();
                let mut ee = edges.clone();
                let mut ec = call_terms.clone();
                collect_omega_fact(cond, false, &mut ev, &mut ee, &mut ec);
                return grind_verify_stmts(
                    &else_seq, ensures, ctx, &mut ev, &mut ee, &mut ec, saw_return,
                );
            }
            Stmt::Return {
                expr: Some(ret_expr),
                ..
            } => {
                *saw_return = true;
                return check_omega_cc_entails_ensures(ret_expr, ensures, vars, edges, call_terms);
            }
            Stmt::Defer { .. }
            | Stmt::ErrDefer { .. }
            | Stmt::OkDefer { .. }
            | Stmt::StaticIf { .. }
            | Stmt::StaticFor { .. } => {}
            _ => return false,
        }
    }
    true
}

fn check_omega_cc_entails_ensures(
    ret_expr: &Expr,
    ensures: &[Expr],
    base_vars: &[String],
    base_edges: &[(usize, usize, i64)],
    base_calls: &[(String, Vec<usize>, usize)],
) -> bool {
    let mut vars = base_vars.to_vec();
    let mut edges = base_edges.to_vec();
    let mut call_terms = base_calls.to_vec();

    let res_idx = omega_var_idx("$res", &mut vars);
    // Bind `$res` to `ret_expr` (`u + off` or `u - v + off`)
    let ret_diff = omega_diff_vs_const(ret_expr, &mut vars, &mut call_terms);
    if let Some((u, 0, off)) = ret_diff {
        edges.push((res_idx, u, off));
        edges.push((u, res_idx, -off));
    }

    // Pre-register any call terms appearing inside `ensures` so Congruence Closure (`cc`) sees them!
    let mut goal_clauses: Vec<Expr> = Vec::new();
    for ens in ensures {
        let (alias, body) = match ens {
            Expr::Closure { params, body, .. } => (
                params.first().map(String::as_str).unwrap_or("result"),
                body.as_ref(),
            ),
            other => ("result", other),
        };
        let mut subst = BTreeMap::new();
        subst.insert(
            alias.to_string(),
            Expr::Path {
                segments: vec!["$res".to_string()],
                span: body.span(),
            },
        );
        let norm = subst_lemma_expr(body, &subst);
        let _ = omega_diff_vs_const(&norm, &mut vars, &mut call_terms);
        flatten_conjuncts(&norm, &mut goal_clauses);
    }
    for gc in &goal_clauses {
        if let Expr::Binary { lhs, rhs, .. } = gc {
            let _ = omega_diff_vs_const(lhs, &mut vars, &mut call_terms);
            let _ = omega_diff_vs_const(rhs, &mut vars, &mut call_terms);
        }
    }

    let (reach, infeasible) = build_omega_cc_closure(vars.len(), &edges, &call_terms);
    if infeasible {
        return true;
    }

    // Now check each goal conjunct
    for gc in &goal_clauses {
        if !omega_goal_holds(gc, ret_diff, res_idx, &mut vars, &mut call_terms, &reach) {
            return false;
        }
    }
    true
}

fn build_omega_cc_closure(
    n: usize,
    edges: &[(usize, usize, i64)],
    call_terms: &[(String, Vec<usize>, usize)],
) -> (Vec<Vec<Option<i64>>>, bool) {
    let mut reach = vec![vec![None::<i64>; n]; n];
    for (i, row) in reach.iter_mut().enumerate() {
        row[i] = Some(0);
    }
    for &(u, v, c) in edges {
        if u < n && v < n {
            reach[u][v] = Some(reach[u][v].map_or(c, |old| old.max(c)));
        }
    }

    for _round in 0..2 {
        for k in 0..n {
            for i in 0..n {
                for j in 0..n {
                    if let (Some(c1), Some(c2)) = (reach[i][k], reach[k][j]) {
                        let sum = c1.saturating_add(c2);
                        reach[i][j] = Some(reach[i][j].map_or(sum, |old| old.max(sum)));
                    }
                }
            }
        }
        for (i, row) in reach.iter().enumerate() {
            if row[i].is_some_and(|c| c > 0) {
                return (reach, true);
            }
        }
        let mut added_cc = false;
        for idx1 in 0..call_terms.len() {
            for idx2 in (idx1 + 1)..call_terms.len() {
                let (fn1, args1, t1) = &call_terms[idx1];
                let (fn2, args2, t2) = &call_terms[idx2];
                if fn1 == fn2 && args1.len() == args2.len() {
                    let all_eq = args1.iter().zip(args2.iter()).all(|(&a, &b)| {
                        reach[a][b].is_some_and(|c| c >= 0) && reach[b][a].is_some_and(|c| c >= 0)
                    });
                    if all_eq && !(reach[*t1][*t2] == Some(0) && reach[*t2][*t1] == Some(0)) {
                        reach[*t1][*t2] = Some(reach[*t1][*t2].map_or(0, |o| o.max(0)));
                        reach[*t2][*t1] = Some(reach[*t2][*t1].map_or(0, |o| o.max(0)));
                        added_cc = true;
                    }
                }
            }
        }
        if !added_cc {
            break;
        }
    }
    (reach, false)
}

fn calc_combined_rel(steps: &[(BinOp, Expr, Span)]) -> Result<Option<BinOp>, &'static str> {
    if steps.is_empty() {
        return Ok(None);
    }
    let mut saw_ge = false;
    let mut saw_gt = false;
    let mut saw_le = false;
    let mut saw_lt = false;
    for (rel, _, _) in steps {
        match rel {
            BinOp::Eq => {}
            BinOp::GtEq => saw_ge = true,
            BinOp::Gt => saw_gt = true,
            BinOp::LtEq => saw_le = true,
            BinOp::Lt => saw_lt = true,
            _ => return Err("unsupported relational operator in `calc` proof chain"),
        }
    }
    if (saw_ge || saw_gt) && (saw_le || saw_lt) {
        return Err("incompatible relation directions in `calc` proof chain (cannot mix `>=`/`>` with `<=`/`<`)");
    }
    if saw_gt {
        Ok(Some(BinOp::Gt))
    } else if saw_ge {
        Ok(Some(BinOp::GtEq))
    } else if saw_lt {
        Ok(Some(BinOp::Lt))
    } else if saw_le {
        Ok(Some(BinOp::LtEq))
    } else {
        Ok(Some(BinOp::Eq))
    }
}

fn export_calc_theorem(
    start_expr: &Expr,
    steps: &[(BinOp, Expr, Span)],
    span: Span,
    vars: &mut Vec<String>,
    edges: &mut Vec<(usize, usize, i64)>,
    call_terms: &mut Vec<(String, Vec<usize>, usize)>,
) {
    if let Ok(Some(rel)) = calc_combined_rel(steps) {
        if let Some((_, last_e, _)) = steps.last() {
            let thm = Expr::Binary {
                op: rel,
                lhs: Box::new(start_expr.clone()),
                rhs: Box::new(last_e.clone()),
                span,
            };
            collect_omega_fact(&thm, true, vars, edges, call_terms);
        }
    }
}

#[derive(Debug, Clone, Default)]
struct CalcLinearForm {
    const_c: i128,
    coeffs: BTreeMap<usize, i128>,
}

impl CalcLinearForm {
    fn add_scaled(&mut self, other: &Self, scale: i128) {
        self.const_c = self
            .const_c
            .saturating_add(other.const_c.saturating_mul(scale));
        for (&v, &c) in &other.coeffs {
            let entry = self.coeffs.entry(v).or_insert(0);
            *entry = entry.saturating_add(c.saturating_mul(scale));
            if *entry == 0 {
                self.coeffs.remove(&v);
            }
        }
    }

    fn from_expr(
        e: &Expr,
        vars: &mut Vec<String>,
        call_terms: &mut Vec<(String, Vec<usize>, usize)>,
    ) -> Option<Self> {
        match e {
            Expr::IntLit { value, .. } => Some(Self {
                const_c: *value as i128,
                coeffs: BTreeMap::new(),
            }),
            Expr::Path { segments, .. } if segments.len() == 1 => {
                let idx = omega_var_idx(&segments[0], vars);
                let mut coeffs = BTreeMap::new();
                coeffs.insert(idx, 1);
                Some(Self { const_c: 0, coeffs })
            }
            Expr::UnaryNeg { inner, .. } => {
                let sub = Self::from_expr(inner, vars, call_terms)?;
                let mut out = Self::default();
                out.add_scaled(&sub, -1);
                Some(out)
            }
            Expr::Binary { op, lhs, rhs, .. } => match op {
                BinOp::Add => {
                    let mut l = Self::from_expr(lhs, vars, call_terms)?;
                    let r = Self::from_expr(rhs, vars, call_terms)?;
                    l.add_scaled(&r, 1);
                    Some(l)
                }
                BinOp::Sub => {
                    let mut l = Self::from_expr(lhs, vars, call_terms)?;
                    let r = Self::from_expr(rhs, vars, call_terms)?;
                    l.add_scaled(&r, -1);
                    Some(l)
                }
                BinOp::Mul => {
                    let l = Self::from_expr(lhs, vars, call_terms)?;
                    let r = Self::from_expr(rhs, vars, call_terms)?;
                    if l.coeffs.is_empty() {
                        let mut out = Self::default();
                        out.add_scaled(&r, l.const_c);
                        Some(out)
                    } else if r.coeffs.is_empty() {
                        let mut out = Self::default();
                        out.add_scaled(&l, r.const_c);
                        Some(out)
                    } else {
                        None
                    }
                }
                _ => None,
            },
            Expr::Call { .. } => {
                let (idx, off) = omega_term_offset(e, vars, call_terms)?;
                let mut coeffs = BTreeMap::new();
                if idx != 0 {
                    coeffs.insert(idx, 1);
                }
                Some(Self {
                    const_c: off as i128,
                    coeffs,
                })
            }
            _ => None,
        }
    }

    fn min_lower_bound(&self, reach: &[Vec<Option<i64>>]) -> Option<i128> {
        let mut rem = self.coeffs.clone();
        let mut lb = self.const_c;
        let n = reach.len();

        loop {
            let pos_var = rem.iter().find(|(_, &c)| c > 0).map(|(&v, &c)| (v, c));
            let neg_var = rem.iter().find(|(_, &c)| c < 0).map(|(&v, &c)| (v, -c));
            match (pos_var, neg_var) {
                (None, None) => return Some(lb),
                (Some((u, cp)), Some((v, cn))) => {
                    if u < n && v < n {
                        if let Some(d) = reach[u][v] {
                            let pair_k = cp.min(cn);
                            lb = lb.saturating_add((d as i128).saturating_mul(pair_k));
                            let nu = cp - pair_k;
                            let nv = cn - pair_k;
                            if nu == 0 {
                                rem.remove(&u);
                            } else {
                                rem.insert(u, nu);
                            }
                            if nv == 0 {
                                rem.remove(&v);
                            } else {
                                rem.insert(v, -nv);
                            }
                            continue;
                        }
                    }
                    if u < n && v < n {
                        if let (Some(du0), Some(d0v)) = (reach[u][0], reach[0][v]) {
                            lb = lb
                                .saturating_add((du0 as i128).saturating_mul(cp))
                                .saturating_add((d0v as i128).saturating_mul(cn));
                            rem.remove(&u);
                            rem.remove(&v);
                            continue;
                        }
                    }
                    return None;
                }
                (Some((u, cp)), None) => {
                    let du0 = (u < n).then(|| reach[u][0]).flatten()?;
                    lb = lb.saturating_add((du0 as i128).saturating_mul(cp));
                    rem.remove(&u);
                }
                (None, Some((v, cn))) => {
                    let d0v = (v < n).then(|| reach[0][v]).flatten()?;
                    lb = lb.saturating_add((d0v as i128).saturating_mul(cn));
                    rem.remove(&v);
                }
            }
        }
    }
}

fn verify_calc_step_holds(
    lhs: &Expr,
    rel: BinOp,
    rhs: &Expr,
    vars: &mut Vec<String>,
    edges: &[(usize, usize, i64)],
    call_terms: &mut Vec<(String, Vec<usize>, usize)>,
) -> bool {
    let Some(l_form) = CalcLinearForm::from_expr(lhs, vars, call_terms) else {
        return false;
    };
    let Some(r_form) = CalcLinearForm::from_expr(rhs, vars, call_terms) else {
        return false;
    };
    let (reach, infeasible) = build_omega_cc_closure(vars.len(), edges, call_terms);
    if infeasible {
        return true;
    }

    let mut diff_lr = l_form.clone();
    diff_lr.add_scaled(&r_form, -1);
    let mut diff_rl = r_form;
    diff_rl.add_scaled(&l_form, -1);

    match rel {
        BinOp::Eq => {
            diff_lr.min_lower_bound(&reach).is_some_and(|b| b >= 0)
                && diff_rl.min_lower_bound(&reach).is_some_and(|b| b >= 0)
        }
        BinOp::GtEq => diff_lr.min_lower_bound(&reach).is_some_and(|b| b >= 0),
        BinOp::Gt => diff_lr.min_lower_bound(&reach).is_some_and(|b| b >= 1),
        BinOp::LtEq => diff_rl.min_lower_bound(&reach).is_some_and(|b| b >= 0),
        BinOp::Lt => diff_rl.min_lower_bound(&reach).is_some_and(|b| b >= 1),
        _ => false,
    }
}

fn verify_calc_proof_chains(f: &FnDecl, ctx: &RefinementCtx, diagnostics: &mut Vec<Diagnostic>) {
    let mut vars: Vec<String> = vec!["0".to_string()];
    let mut edges: Vec<(usize, usize, i64)> = Vec::new();
    let mut call_terms: Vec<(String, Vec<usize>, usize)> = Vec::new();

    for p in &f.params {
        let pi = omega_var_idx(&p.name, &mut vars);
        if let Some((lo, hi)) = ctx.resolve_type_range(&p.ty) {
            if lo.is_finite() && (lo.fract()).abs() < 1e-9 {
                edges.push((pi, 0, lo as i64));
            }
            if hi.is_finite() && (hi.fract()).abs() < 1e-9 {
                edges.push((0, pi, -(hi as i64)));
            }
        }
    }
    for req in &f.requires {
        collect_omega_fact(req, true, &mut vars, &mut edges, &mut call_terms);
    }

    fn walk_calc_stmts(
        stmts: &[Stmt],
        ctx: &RefinementCtx,
        vars: &mut Vec<String>,
        edges: &mut Vec<(usize, usize, i64)>,
        call_terms: &mut Vec<(String, Vec<usize>, usize)>,
        diagnostics: &mut Vec<Diagnostic>,
    ) {
        for st in stmts {
            match st {
                Stmt::Let {
                    is_mut, name, init, ..
                } => {
                    import_lemma_facts_from_expr(init, ctx, vars, edges, call_terms);
                    if !*is_mut {
                        if let Some((u, v, off)) = omega_diff_vs_const(init, vars, call_terms) {
                            if v == 0 {
                                if let Some(neg_off) = off.checked_neg() {
                                    let lhs_i = omega_var_idx(name, vars);
                                    edges.push((lhs_i, u, off));
                                    edges.push((u, lhs_i, neg_off));
                                }
                            }
                        }
                    }
                }
                Stmt::Expr { expr, .. } => {
                    import_lemma_facts_from_expr(expr, ctx, vars, edges, call_terms);
                }
                Stmt::GhostBlock { body, .. } => {
                    walk_calc_stmts(body, ctx, vars, edges, call_terms, diagnostics);
                }
                Stmt::Guard {
                    cond, else_body, ..
                } => {
                    let mut ev = vars.clone();
                    let mut ee = edges.clone();
                    let mut ec = call_terms.clone();
                    collect_omega_fact(cond, false, &mut ev, &mut ee, &mut ec);
                    walk_calc_stmts(else_body, ctx, &mut ev, &mut ee, &mut ec, diagnostics);
                    collect_omega_fact(cond, true, vars, edges, call_terms);
                }
                Stmt::If {
                    cond,
                    then_body,
                    else_body,
                    ..
                } => {
                    let mut ev = vars.clone();
                    let mut ee = edges.clone();
                    let mut ec = call_terms.clone();
                    let mut cur_cond: &Expr = cond;
                    let mut cur_then: &[Stmt] = then_body;
                    let mut cur_else: &[Stmt] = else_body;
                    loop {
                        {
                            let mut tv = ev.clone();
                            let mut te = ee.clone();
                            let mut tc = ec.clone();
                            collect_omega_fact(cur_cond, true, &mut tv, &mut te, &mut tc);
                            walk_calc_stmts(cur_then, ctx, &mut tv, &mut te, &mut tc, diagnostics);
                        }
                        collect_omega_fact(cur_cond, false, &mut ev, &mut ee, &mut ec);
                        if cur_else.len() == 1 {
                            if let Stmt::If {
                                cond: nc,
                                then_body: nt,
                                else_body: ne,
                                ..
                            } = &cur_else[0]
                            {
                                cur_cond = nc;
                                cur_then = nt;
                                cur_else = ne;
                                continue;
                            }
                        }
                        walk_calc_stmts(cur_else, ctx, &mut ev, &mut ee, &mut ec, diagnostics);
                        break;
                    }
                }
                Stmt::Calc {
                    start_expr,
                    steps,
                    span,
                } => {
                    if let Err(msg) = calc_combined_rel(steps) {
                        diagnostics.push(Diagnostic::error("E0519", msg, *span));
                        continue;
                    }
                    let mut prev = start_expr.as_ref();
                    let mut all_ok = true;
                    for (rel, rhs, step_span) in steps {
                        if !verify_calc_step_holds(prev, *rel, rhs, vars, edges, call_terms) {
                            let sym = match rel {
                                BinOp::Eq => "==",
                                BinOp::GtEq => ">=",
                                BinOp::Gt => ">",
                                BinOp::LtEq => "<=",
                                BinOp::Lt => "<",
                                _ => "?",
                            };
                            diagnostics.push(Diagnostic::error(
                                "E0519",
                                format!(
                                    "`calc` proof step could not be proved: `{} {sym} {}`",
                                    fmt_hole_expr(prev),
                                    fmt_hole_expr(rhs)
                                ),
                                *step_span,
                            ));
                            all_ok = false;
                        }
                        prev = rhs;
                    }
                    if all_ok {
                        export_calc_theorem(start_expr, steps, *span, vars, edges, call_terms);
                    }
                }
                _ => {}
            }
        }
    }

    walk_calc_stmts(
        &f.body,
        ctx,
        &mut vars,
        &mut edges,
        &mut call_terms,
        diagnostics,
    );
}

fn flatten_conjuncts(e: &Expr, out: &mut Vec<Expr>) {
    if let Expr::Binary {
        op: BinOp::And,
        lhs,
        rhs,
        ..
    } = e
    {
        flatten_conjuncts(lhs, out);
        flatten_conjuncts(rhs, out);
    } else {
        out.push(e.clone());
    }
}

fn omega_goal_holds(
    gc: &Expr,
    ret_diff: Option<(usize, usize, i64)>,
    res_idx: usize,
    vars: &mut Vec<String>,
    call_terms: &mut Vec<(String, Vec<usize>, usize)>,
    reach: &[Vec<Option<i64>>],
) -> bool {
    let Expr::Binary { op, lhs, rhs, .. } = gc else {
        return false;
    };
    let n = reach.len();

    // Special case: `$res` is `u - v + off`, and goal compares `$res <op> k`
    if let (Some((lu, 0, loff)), Some((0, k))) = (
        omega_diff_vs_const(lhs, vars, call_terms),
        omega_term_offset(rhs, vars, call_terms),
    ) {
        if lu == res_idx {
            if let Some((ru, rv, roff)) = ret_diff {
                if ru < n && rv < n {
                    let needed = k.saturating_sub(loff).saturating_sub(roff);
                    return match op {
                        BinOp::GtEq => reach[ru][rv].is_some_and(|c| c >= needed),
                        BinOp::Gt => reach[ru][rv].is_some_and(|c| c >= needed.saturating_add(1)),
                        BinOp::LtEq => reach[rv][ru].is_some_and(|c| c >= -needed),
                        BinOp::Lt => {
                            reach[rv][ru].is_some_and(|c| c >= (-needed).saturating_add(1))
                        }
                        BinOp::Eq => {
                            reach[ru][rv].is_some_and(|c| c >= needed)
                                && reach[rv][ru].is_some_and(|c| c >= -needed)
                        }
                        _ => false,
                    };
                }
            }
        }
    }

    if let (Some((u, c1)), Some((v, c2))) = (
        omega_term_offset(lhs, vars, call_terms),
        omega_term_offset(rhs, vars, call_terms),
    ) {
        if u < n && v < n {
            let needed = c2.saturating_sub(c1);
            return match op {
                BinOp::GtEq => reach[u][v].is_some_and(|c| c >= needed),
                BinOp::Gt => reach[u][v].is_some_and(|c| c >= needed.saturating_add(1)),
                BinOp::LtEq => reach[v][u].is_some_and(|c| c >= -needed),
                BinOp::Lt => reach[v][u].is_some_and(|c| c >= (-needed).saturating_add(1)),
                BinOp::Eq => {
                    reach[u][v].is_some_and(|c| c >= needed)
                        && reach[v][u].is_some_and(|c| c >= -needed)
                }
                _ => false,
            };
        }
    }
    false
}

/// Emits AnTT-style `E0518` proof-context & goal inspection whenever `proof_hole()` is encountered.
fn inspect_proof_holes(f: &FnDecl, ctx: &RefinementCtx, diagnostics: &mut Vec<Diagnostic>) {
    let mut env: BTreeMap<String, Interval> = ctx
        .const_vals
        .iter()
        .map(|(k, &v)| (k.clone(), Interval::point(v)))
        .collect();
    for p in &f.params {
        let iv = ctx
            .resolve_type_range(&p.ty)
            .map(|(lo, hi)| Interval { lo, hi })
            .unwrap_or_else(Interval::top);
        env.insert(p.name.clone(), iv);
    }
    for req in &f.requires {
        refine_interval_env(req, true, &mut env);
    }
    let mut facts: Vec<String> = f.requires.iter().map(fmt_hole_expr).collect();
    let goals: Vec<String> = f.ensures.iter().map(fmt_hole_expr).collect();
    walk_stmts_for_proof_holes(&f.body, &mut env, &mut facts, &goals, &f.name, diagnostics);
}

fn fmt_hole_expr(e: &Expr) -> String {
    match e {
        Expr::IntLit { value, .. } => value.to_string(),
        Expr::FloatLit { value, .. } => format!("{value}"),
        Expr::BoolLit { value, .. } => value.to_string(),
        Expr::Path { segments, .. } => segments.join("."),
        Expr::UnaryNeg { inner, .. } => format!("-{}", fmt_hole_expr(inner)),
        Expr::UnaryNot { inner, .. } => format!("!{}", fmt_hole_expr(inner)),
        Expr::Binary { op, lhs, rhs, .. } => {
            let sym = match op {
                BinOp::Add => "+",
                BinOp::Sub => "-",
                BinOp::Mul => "*",
                BinOp::Div => "/",
                BinOp::Rem => "%",
                BinOp::Eq => "==",
                BinOp::NotEq => "!=",
                BinOp::Lt => "<",
                BinOp::LtEq => "<=",
                BinOp::Gt => ">",
                BinOp::GtEq => ">=",
                BinOp::And => "&&",
                BinOp::Or => "||",
                _ => "?",
            };
            format!("({} {sym} {})", fmt_hole_expr(lhs), fmt_hole_expr(rhs))
        }
        Expr::Closure { params, body, .. } => {
            format!("|{}| {}", params.join(", "), fmt_hole_expr(body))
        }
        Expr::Call { callee, args, .. } => {
            let a = args
                .iter()
                .map(|x| fmt_hole_expr(&x.expr))
                .collect::<Vec<_>>()
                .join(", ");
            format!("{}({a})", fmt_hole_expr(callee))
        }
        _ => "<expr>".to_string(),
    }
}

fn walk_stmts_for_proof_holes(
    stmts: &[Stmt],
    env: &mut BTreeMap<String, Interval>,
    facts: &mut Vec<String>,
    goals: &[String],
    fn_name: &str,
    diagnostics: &mut Vec<Diagnostic>,
) {
    for st in stmts {
        match st {
            Stmt::Let { name, init, .. } => {
                if let Some(iv) = eval_expr_interval(init, env) {
                    env.insert(name.clone(), iv);
                }
                facts.push(format!("{name} == {}", fmt_hole_expr(init)));
            }
            Stmt::Guard {
                cond, else_body, ..
            } => {
                let mut eenv = env.clone();
                let mut efacts = facts.clone();
                refine_interval_env(cond, false, &mut eenv);
                efacts.push(format!("!{}", fmt_hole_expr(cond)));
                walk_stmts_for_proof_holes(
                    else_body,
                    &mut eenv,
                    &mut efacts,
                    goals,
                    fn_name,
                    diagnostics,
                );
                refine_interval_env(cond, true, env);
                facts.push(fmt_hole_expr(cond));
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
                ..
            } => {
                let mut tenv = env.clone();
                let mut tfacts = facts.clone();
                refine_interval_env(cond, true, &mut tenv);
                tfacts.push(fmt_hole_expr(cond));
                walk_stmts_for_proof_holes(
                    then_body,
                    &mut tenv,
                    &mut tfacts,
                    goals,
                    fn_name,
                    diagnostics,
                );

                let mut eenv = env.clone();
                let mut efacts = facts.clone();
                refine_interval_env(cond, false, &mut eenv);
                efacts.push(format!("!{}", fmt_hole_expr(cond)));
                walk_stmts_for_proof_holes(
                    else_body,
                    &mut eenv,
                    &mut efacts,
                    goals,
                    fn_name,
                    diagnostics,
                );
            }
            Stmt::GhostBlock { body, .. } => {
                walk_stmts_for_proof_holes(body, env, facts, goals, fn_name, diagnostics);
            }
            Stmt::Expr { expr, span } => {
                if let Expr::Call { callee, args, .. } = expr.as_ref() {
                    if let Expr::Path { segments, .. } = callee.as_ref() {
                        if segments.len() == 1 && segments[0] == "proof_hole" && args.is_empty() {
                            let iv_summary = env
                                .iter()
                                .filter(|(k, _)| !k.starts_with("__"))
                                .map(|(k, iv)| format!("{k} in [{}, {}]", iv.lo, iv.hi))
                                .collect::<Vec<_>>()
                                .join(", ");
                            let fact_str = if facts.is_empty() {
                                "true".to_string()
                            } else {
                                facts.join(" && ")
                            };
                            let goal_str = if goals.is_empty() {
                                "(no ensures clause)".to_string()
                            } else {
                                goals.join(" && ")
                            };
                            diagnostics.push(Diagnostic::error(
                                "E0518",
                                format!(
                                    "proof hole `?` in `{fn_name}` — context intervals: {{{iv_summary}}} | facts: [{fact_str}] | goal: {goal_str}"
                                ),
                                *span,
                            ));
                        }
                    }
                }
            }
            _ => {}
        }
    }
}

fn verify_rewrite_equivalence(
    fn_name: &str,
    params: &[Param],
    lhs: &Expr,
    rhs: &Expr,
    span: crate::diag::Span,
    diagnostics: &mut Vec<Diagnostic>,
) {
    let test_vals = [-7.5, -2.0, -1.0, 0.0, 0.5, 1.0, 2.0, 9.25];
    let mut env = BTreeMap::new();
    for (idx, &v) in test_vals.iter().enumerate() {
        for (pi, p) in params.iter().enumerate() {
            env.insert(
                p.name.clone(),
                test_vals[(idx + pi * 3) % test_vals.len()] + v * 0.1,
            );
        }
        if let (Some(lv), Some(rv)) = (eval_expr(lhs, &env), eval_expr(rhs, &env)) {
            if (lv - rv).abs() > 1e-8 {
                diagnostics.push(Diagnostic::error(
                    "E0502",
                    format!(
                        "`@rewrite` rule on `{fn_name}` is unsound: LHS evaluated to `{lv}` != RHS `{rv}` under `{env:?}`"
                    ),
                    span,
                ));
                return;
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Interval {
    lo: f64,
    hi: f64,
}

impl Interval {
    fn top() -> Self {
        Self {
            lo: f64::NEG_INFINITY,
            hi: f64::INFINITY,
        }
    }

    fn point(v: f64) -> Self {
        Self { lo: v, hi: v }
    }

    fn is_empty(self) -> bool {
        self.lo > self.hi
    }

    fn join(self, other: Self) -> Self {
        Self {
            lo: self.lo.min(other.lo),
            hi: self.hi.max(other.hi),
        }
    }

    fn meet(self, other: Self) -> Self {
        Self {
            lo: self.lo.max(other.lo),
            hi: self.hi.min(other.hi),
        }
    }

    fn add(self, other: Self) -> Self {
        let lo = self.lo + other.lo;
        let hi = self.hi + other.hi;
        if lo.is_nan() || hi.is_nan() {
            Self::top()
        } else {
            Self { lo, hi }
        }
    }

    fn sub(self, other: Self) -> Self {
        self.add(Self {
            lo: -other.hi,
            hi: -other.lo,
        })
    }

    fn mul(self, other: Self) -> Self {
        let prods = [
            self.lo * other.lo,
            self.lo * other.hi,
            self.hi * other.lo,
            self.hi * other.hi,
        ];
        if prods.iter().any(|p| p.is_nan()) {
            return Self::top();
        }
        let lo = prods.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = prods.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        Self { lo, hi }
    }

    fn div(self, other: Self) -> Self {
        if other.lo <= 0.0 && other.hi >= 0.0 {
            return Self::top();
        }
        let inv = Self {
            lo: 1.0 / other.hi,
            hi: 1.0 / other.lo,
        };
        self.mul(inv)
    }

    fn abs(self) -> Self {
        if self.lo >= 0.0 {
            self
        } else if self.hi <= 0.0 {
            Self {
                lo: -self.hi,
                hi: -self.lo,
            }
        } else {
            Self {
                lo: 0.0,
                hi: (-self.lo).max(self.hi),
            }
        }
    }
}

enum IntervalVerdict {
    Proved,
    Disproved(String, crate::diag::Span),
    Unknown,
}

fn check_interval_contracts(f: &FnDecl, ctx: &RefinementCtx) -> IntervalVerdict {
    let mut env: BTreeMap<String, Interval> = BTreeMap::new();
    for (cname, &cval) in &ctx.const_vals {
        env.insert(cname.clone(), Interval::point(cval));
    }
    for p in &f.params {
        let mut iv = if p.ty.name.starts_with('u') {
            Interval {
                lo: 0.0,
                hi: f64::INFINITY,
            }
        } else {
            Interval::top()
        };
        if let Some((lo, hi)) = ctx.resolve_type_range(&p.ty) {
            iv = iv.meet(Interval { lo, hi });
        }
        env.insert(p.name.clone(), iv);
    }

    for req in &f.requires {
        refine_interval_env(req, true, &mut env);
    }

    let pre_env = env.clone();
    let ret_iv = match eval_stmts_interval(&f.body, &mut env, Some(ctx)) {
        Some(iv) => iv,
        None if f.ret_ty.is_none() => Interval::point(0.0),
        None => return IntervalVerdict::Unknown,
    };
    if ret_iv.is_empty() {
        return IntervalVerdict::Unknown;
    }

    let mut all_proved = true;
    for ens in &f.ensures {
        let (res_name, body) = match ens {
            Expr::Closure { params, body, .. } => (
                params.first().map(String::as_str).unwrap_or("result"),
                body.as_ref(),
            ),
            other => ("result", other),
        };
        let mut check_env = env.clone();
        for (k, &v) in &pre_env {
            check_env.insert(format!("__old__{k}"), v);
        }
        check_env.insert(res_name.to_string(), ret_iv);
        match check_interval_predicate(body, &check_env) {
            Some(true) => {}
            Some(false) => {
                return IntervalVerdict::Disproved(
                    format!(
                        "contract `ensures` on `{}` is provably violated: return interval `[{}, {}]` cannot satisfy postcondition",
                        f.name, ret_iv.lo, ret_iv.hi
                    ),
                    ens.span(),
                );
            }
            None => all_proved = false,
        }
    }

    if all_proved {
        IntervalVerdict::Proved
    } else {
        IntervalVerdict::Unknown
    }
}

fn insert_rel_diff_bound(env: &mut BTreeMap<String, Interval>, u: &str, v: &str, min_diff: i64) {
    let key = format!("__rel__{u}__{v}");
    let d = min_diff as f64;
    let next = match env.get(&key).copied() {
        Some(prev) => Interval {
            lo: prev.lo.max(d),
            hi: f64::INFINITY,
        },
        None => Interval {
            lo: d,
            hi: f64::INFINITY,
        },
    };
    env.insert(key, next);
}

fn clear_rel_bounds_for(env: &mut BTreeMap<String, Interval>, var: &str) {
    let p1 = format!("__rel__{var}__");
    let s1 = format!("__{var}");
    env.retain(|k, _| {
        if !k.starts_with("__rel__") {
            return true;
        }
        !(k.starts_with(&p1) || k.ends_with(&s1))
    });
}

fn extract_rel_var_key(expr: &Expr) -> Option<String> {
    match expr {
        Expr::Path { segments, .. } if !segments.is_empty() && segments.len() <= 2 => {
            Some(segments.join("."))
        }
        Expr::Call { callee, args, .. } if args.len() == 1 => {
            if let Expr::Path { segments, .. } = callee.as_ref() {
                if segments.len() == 1 && segments[0] == "len" {
                    if let Expr::Path { segments: aseg, .. } = &args[0].expr {
                        if !aseg.is_empty() && aseg.len() <= 2 {
                            return Some(format!("$len:{}", aseg.join(".")));
                        }
                    }
                }
            }
            None
        }
        Expr::MethodCall {
            receiver,
            method,
            args,
            ..
        } if method == "len" && args.is_empty() => {
            if let Expr::Path { segments: aseg, .. } = receiver.as_ref() {
                if !aseg.is_empty() && aseg.len() <= 2 {
                    return Some(format!("$len:{}", aseg.join(".")));
                }
            }
            None
        }
        _ => None,
    }
}

fn refine_interval_env(expr: &Expr, truth: bool, env: &mut BTreeMap<String, Interval>) {
    if let Expr::UnaryNot { inner, .. } = expr {
        refine_interval_env(inner, !truth, env);
        return;
    }
    let Expr::Binary { op, lhs, rhs, .. } = expr else {
        return;
    };
    if *op == BinOp::And && truth {
        refine_interval_env(lhs, true, env);
        refine_interval_env(rhs, true, env);
        return;
    }
    if *op == BinOp::Or && !truth {
        refine_interval_env(lhs, false, env);
        refine_interval_env(rhs, false, env);
        return;
    }
    let eff_op = if truth {
        *op
    } else {
        match op {
            BinOp::Lt => BinOp::GtEq,
            BinOp::LtEq => BinOp::Gt,
            BinOp::Gt => BinOp::LtEq,
            BinOp::GtEq => BinOp::Lt,
            BinOp::Eq => BinOp::NotEq,
            BinOp::NotEq => BinOp::Eq,
            _ => return,
        }
    };

    if let (Some(lk), Some(rk)) = (extract_rel_var_key(lhs), extract_rel_var_key(rhs)) {
        match eff_op {
            BinOp::GtEq => insert_rel_diff_bound(env, &lk, &rk, 0),
            BinOp::Gt => insert_rel_diff_bound(env, &lk, &rk, 1),
            BinOp::LtEq => insert_rel_diff_bound(env, &rk, &lk, 0),
            BinOp::Lt => insert_rel_diff_bound(env, &rk, &lk, 1),
            BinOp::Eq => {
                insert_rel_diff_bound(env, &lk, &rk, 0);
                insert_rel_diff_bound(env, &rk, &lk, 0);
            }
            _ => {}
        }
    }

    if let (Expr::Path { segments, .. }, Some(c)) = (lhs.as_ref(), eval_const_f64(rhs)) {
        if !segments.is_empty() && segments.len() <= 2 {
            let key = segments.join(".");
            let cur = env.get(&key).copied().unwrap_or_else(Interval::top);
            let next = match eff_op {
                BinOp::GtEq | BinOp::Gt => cur.meet(Interval {
                    lo: c,
                    hi: f64::INFINITY,
                }),
                BinOp::LtEq | BinOp::Lt => cur.meet(Interval {
                    lo: f64::NEG_INFINITY,
                    hi: c,
                }),
                BinOp::Eq => cur.meet(Interval::point(c)),
                _ => cur,
            };
            env.insert(key, next);
        }
    } else if let (Some(c), Expr::Path { segments, .. }) = (eval_const_f64(lhs), rhs.as_ref()) {
        if !segments.is_empty() && segments.len() <= 2 {
            let key = segments.join(".");
            let cur = env.get(&key).copied().unwrap_or_else(Interval::top);
            let next = match eff_op {
                BinOp::LtEq | BinOp::Lt => cur.meet(Interval {
                    lo: c,
                    hi: f64::INFINITY,
                }),
                BinOp::GtEq | BinOp::Gt => cur.meet(Interval {
                    lo: f64::NEG_INFINITY,
                    hi: c,
                }),
                BinOp::Eq => cur.meet(Interval::point(c)),
                _ => cur,
            };
            env.insert(key, next);
        }
    } else if let Expr::Path { segments, .. } = lhs.as_ref() {
        if !segments.is_empty() && segments.len() <= 2 {
            if let Some(riv) = eval_expr_interval(rhs, env) {
                let key = segments.join(".");
                let is_int = env.contains_key(&format!("__int_var__{key}"));
                let cur = env.get(&key).copied().unwrap_or_else(Interval::top);
                let next = match eff_op {
                    BinOp::GtEq if riv.lo.is_finite() => cur.meet(Interval {
                        lo: riv.lo,
                        hi: f64::INFINITY,
                    }),
                    BinOp::Gt if riv.lo.is_finite() => cur.meet(Interval {
                        lo: if is_int { riv.lo + 1.0 } else { riv.lo },
                        hi: f64::INFINITY,
                    }),
                    BinOp::LtEq if riv.hi.is_finite() => cur.meet(Interval {
                        lo: f64::NEG_INFINITY,
                        hi: riv.hi,
                    }),
                    BinOp::Lt if riv.hi.is_finite() => cur.meet(Interval {
                        lo: f64::NEG_INFINITY,
                        hi: if is_int { riv.hi - 1.0 } else { riv.hi },
                    }),
                    BinOp::Eq => cur.meet(riv),
                    _ => cur,
                };
                env.insert(key, next);
            }
        }
    } else if let Expr::Path { segments, .. } = rhs.as_ref() {
        if !segments.is_empty() && segments.len() <= 2 {
            if let Some(liv) = eval_expr_interval(lhs, env) {
                let key = segments.join(".");
                let is_int = env.contains_key(&format!("__int_var__{key}"));
                let cur = env.get(&key).copied().unwrap_or_else(Interval::top);
                let next = match eff_op {
                    BinOp::LtEq if liv.lo.is_finite() => cur.meet(Interval {
                        lo: liv.lo,
                        hi: f64::INFINITY,
                    }),
                    BinOp::Lt if liv.lo.is_finite() => cur.meet(Interval {
                        lo: if is_int { liv.lo + 1.0 } else { liv.lo },
                        hi: f64::INFINITY,
                    }),
                    BinOp::GtEq if liv.hi.is_finite() => cur.meet(Interval {
                        lo: f64::NEG_INFINITY,
                        hi: liv.hi,
                    }),
                    BinOp::Gt if liv.hi.is_finite() => cur.meet(Interval {
                        lo: f64::NEG_INFINITY,
                        hi: if is_int { liv.hi - 1.0 } else { liv.hi },
                    }),
                    BinOp::Eq => cur.meet(liv),
                    _ => cur,
                };
                env.insert(key, next);
            }
        }
    }
}

fn eval_stmts_interval(
    stmts: &[Stmt],
    env: &mut BTreeMap<String, Interval>,
    ctx: Option<&RefinementCtx>,
) -> Option<Interval> {
    let mut joined_ret: Option<Interval> = None;
    for stmt in stmts {
        match stmt {
            Stmt::Let { name, init, .. } => {
                let iv = eval_expr_interval_inner(init, env, ctx)?;
                env.insert(name.clone(), iv);
            }
            Stmt::Assign {
                target, op, value, ..
            } => {
                let rhs = eval_expr_interval_inner(value, env, ctx)?;
                let cur = env.get(target).copied().unwrap_or_else(Interval::top);
                clear_rel_bounds_for(env, target);
                let next = match op {
                    AssignOp::Assign => rhs,
                    AssignOp::AddAssign => cur.add(rhs),
                    AssignOp::SubAssign => cur.sub(rhs),
                    AssignOp::MulAssign => cur.mul(rhs),
                    AssignOp::DivAssign => cur.div(rhs),
                    _ => Interval::top(),
                };
                env.insert(target.clone(), next);
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
                ..
            } => {
                let mut then_env = env.clone();
                refine_interval_env(cond, true, &mut then_env);
                let then_ret = eval_stmts_interval(then_body, &mut then_env, ctx);

                let mut else_env = env.clone();
                refine_interval_env(cond, false, &mut else_env);
                let else_ret = eval_stmts_interval(else_body, &mut else_env, ctx);

                for (k, v_then) in &then_env {
                    let merged = match else_env.get(k) {
                        Some(v_else) => v_then.join(*v_else),
                        None => *v_then,
                    };
                    env.insert(k.clone(), merged);
                }
                match (then_ret, else_ret) {
                    (Some(a), Some(b)) => {
                        let r = a.join(b);
                        return Some(match joined_ret {
                            Some(prev) => prev.join(r),
                            None => r,
                        });
                    }
                    (Some(a), None) | (None, Some(a)) => {
                        joined_ret = Some(match joined_ret {
                            Some(prev) => prev.join(a),
                            None => a,
                        });
                    }
                    (None, None) => {}
                }
            }
            Stmt::Guard {
                cond, else_body, ..
            } => {
                let mut else_env = env.clone();
                refine_interval_env(cond, false, &mut else_env);
                if let Some(a) = eval_stmts_interval(else_body, &mut else_env, ctx) {
                    joined_ret = Some(match joined_ret {
                        Some(prev) => prev.join(a),
                        None => a,
                    });
                }
                refine_interval_env(cond, true, env);
            }
            Stmt::ErrDefer { .. }
            | Stmt::OkDefer { .. }
            | Stmt::StaticIf { .. }
            | Stmt::StaticFor { .. } => {}
            Stmt::Return { expr, .. } => {
                let r = match expr {
                    Some(e) => eval_expr_interval_inner(e, env, ctx)?,
                    None => Interval::point(0.0),
                };
                return Some(match joined_ret {
                    Some(prev) => prev.join(r),
                    None => r,
                });
            }
            Stmt::Expr { expr, .. } => {
                if let Expr::Call { callee, args, .. } = expr.as_ref() {
                    if let Expr::Path { segments, .. } = callee.as_ref() {
                        if segments.len() == 1 && segments[0] == "assert" && args.len() == 1 {
                            refine_interval_env(&args[0].expr, true, env);
                        }
                    }
                }
            }
            Stmt::Defer { .. }
            | Stmt::Break { .. }
            | Stmt::Continue { .. }
            | Stmt::GhostBlock { .. } => {}
            Stmt::While {
                cond,
                invariant: Some(inv),
                body,
                ..
            } => {
                widen_loop_mutated(body, env);
                refine_interval_env(inv, true, env);
                refine_interval_env(cond, false, env);
            }
            Stmt::Match {
                scrutinee, arms, ..
            } => {
                if arms.is_empty() {
                    return None;
                }
                let siv =
                    eval_expr_interval_inner(scrutinee, env, ctx).unwrap_or_else(Interval::top);
                let mut arm_rets: Option<Interval> = None;
                let mut all_arms_returned = true;
                let mut merged_env: Option<BTreeMap<String, Interval>> = None;
                for arm in arms {
                    let mut arm_env = env.clone();
                    match &arm.pattern {
                        Pattern::Ident(name, _) => {
                            arm_env.insert(name.clone(), siv);
                        }
                        Pattern::IntLit(v, _) => {
                            if let Expr::Path { segments, .. } = scrutinee.as_ref() {
                                if segments.len() == 1 {
                                    arm_env.insert(segments[0].clone(), Interval::point(*v as f64));
                                }
                            }
                        }
                        Pattern::Range {
                            start,
                            end,
                            inclusive,
                            ..
                        } => {
                            if let Expr::Path { segments, .. } = scrutinee.as_ref() {
                                if segments.len() == 1 {
                                    let hi = if *inclusive {
                                        *end as f64
                                    } else {
                                        (*end - 1) as f64
                                    };
                                    let cur = arm_env
                                        .get(&segments[0])
                                        .copied()
                                        .unwrap_or_else(Interval::top);
                                    arm_env.insert(
                                        segments[0].clone(),
                                        cur.meet(Interval {
                                            lo: *start as f64,
                                            hi,
                                        }),
                                    );
                                }
                            }
                        }
                        _ => {}
                    }
                    if let Some(g) = &arm.guard {
                        refine_interval_env(g, true, &mut arm_env);
                    }
                    match eval_stmts_interval(&arm.body, &mut arm_env, ctx) {
                        Some(riv) => {
                            arm_rets = Some(match arm_rets {
                                Some(prev) => prev.join(riv),
                                None => riv,
                            });
                        }
                        None => {
                            all_arms_returned = false;
                        }
                    }
                    merged_env = Some(match merged_env {
                        None => arm_env,
                        Some(mut acc) => {
                            for (k, v) in &arm_env {
                                let m = acc.get(k).map(|p| p.join(*v)).unwrap_or(*v);
                                acc.insert(k.clone(), m);
                            }
                            acc
                        }
                    });
                }
                if let Some(me) = merged_env {
                    *env = me;
                }
                if all_arms_returned {
                    if let Some(r) = arm_rets {
                        return Some(match joined_ret {
                            Some(prev) => prev.join(r),
                            None => r,
                        });
                    }
                } else if let Some(r) = arm_rets {
                    joined_ret = Some(match joined_ret {
                        Some(prev) => prev.join(r),
                        None => r,
                    });
                }
            }
            Stmt::While { .. }
            | Stmt::ForRange { .. }
            | Stmt::ForIn { .. }
            | Stmt::TupleLet { .. }
            | Stmt::ArrayLet { .. }
            | Stmt::BitLet { .. }
            | Stmt::IndexAssign { .. }
            | Stmt::MultiIndexAssign { .. }
            | Stmt::DynamicFieldAssign { .. } => return None,
            Stmt::Calc { .. } => {}
        }
    }
    joined_ret
}

fn eval_expr_interval(expr: &Expr, env: &BTreeMap<String, Interval>) -> Option<Interval> {
    eval_expr_interval_inner(expr, env, None)
}

fn eval_expr_interval_inner(
    expr: &Expr,
    env: &BTreeMap<String, Interval>,
    ctx: Option<&RefinementCtx>,
) -> Option<Interval> {
    match expr {
        Expr::IntLit { value, .. } => Some(Interval::point(*value as f64)),
        Expr::CharLit { value, .. } => Some(Interval::point(*value as f64)),
        Expr::FloatLit { value, .. } => Some(Interval::point(*value)),
        Expr::Path { segments, .. } if segments.len() == 1 => env.get(&segments[0]).copied(),
        Expr::Path { segments, .. } if segments.len() == 2 => {
            let key = format!("{}.{}", segments[0], segments[1]);
            if let Some(iv) = env.get(&key).copied() {
                return Some(iv);
            }
            ctx.and_then(|c| c.unit_enums.get(&segments[0]))
                .and_then(|vs| vs.iter().position(|v| v == &segments[1]))
                .map(|idx| Interval::point(idx as f64))
        }
        Expr::FieldAccess {
            receiver, field, ..
        } => {
            if let Expr::Path { segments, .. } = receiver.as_ref() {
                if segments.len() == 1 {
                    return env.get(&format!("{}.{field}", segments[0])).copied();
                }
            }
            None
        }
        Expr::MethodCall {
            receiver,
            method,
            args,
            ..
        } => {
            if args.is_empty() {
                if let Expr::Path { segments, .. } = receiver.as_ref() {
                    if !segments.is_empty() && segments.len() <= 2 {
                        let rname = segments.join(".");
                        match method.as_str() {
                            "len" => {
                                if let Some(iv) = env.get(&format!("__bvec_len__{rname}")).copied()
                                {
                                    return Some(iv);
                                }
                                if let Some(iv) = env.get(&format!("__arr_len__{rname}")).copied() {
                                    return Some(iv);
                                }
                            }
                            "capacity" => {
                                if let Some(iv) = env.get(&format!("__bvec_cap__{rname}")).copied()
                                {
                                    return Some(iv);
                                }
                            }
                            "rows" => {
                                if let Some(iv) = env.get(&format!("__grid_r__{rname}")).copied() {
                                    return Some(iv);
                                }
                            }
                            "cols" => {
                                if let Some(iv) = env.get(&format!("__grid_c__{rname}")).copied() {
                                    return Some(iv);
                                }
                            }
                            "to_u32" => {
                                return eval_expr_interval_inner(receiver, env, ctx);
                            }
                            _ => {}
                        }
                    }
                }
            }
            ctx.and_then(|c| c.fn_ret_ranges.get(method))
                .map(|&(lo, hi)| Interval { lo, hi })
        }
        Expr::UnaryNeg { inner, .. } => {
            let iv = eval_expr_interval_inner(inner, env, ctx)?;
            Some(Interval {
                lo: -iv.hi,
                hi: -iv.lo,
            })
        }
        Expr::IfExpr {
            cond,
            then_expr,
            else_expr,
            ..
        } => {
            let mut te = env.clone();
            refine_interval_env(cond, true, &mut te);
            let mut ee = env.clone();
            refine_interval_env(cond, false, &mut ee);
            Some(
                eval_expr_interval_inner(then_expr, &te, ctx)?
                    .join(eval_expr_interval_inner(else_expr, &ee, ctx)?),
            )
        }
        Expr::MatchExpr {
            scrutinee, arms, ..
        } => {
            let siv = eval_expr_interval_inner(scrutinee, env, ctx).unwrap_or_else(Interval::top);
            let mut joined: Option<Interval> = None;
            for arm in arms {
                let mut arm_env = env.clone();
                if let Pattern::Ident(name, _) = &arm.pattern {
                    arm_env.insert(name.clone(), siv);
                }
                if let Some(guard) = &arm.guard {
                    refine_interval_env(guard, true, &mut arm_env);
                }
                if let Some((last, init_stmts)) = arm.body.split_last() {
                    let _ = eval_stmts_interval(init_stmts, &mut arm_env, ctx);
                    let aiv = match last {
                        Stmt::Expr { expr, .. } => eval_expr_interval_inner(expr, &arm_env, ctx)?,
                        Stmt::Return { expr: Some(e), .. } => {
                            eval_expr_interval_inner(e, &arm_env, ctx)?
                        }
                        _ => return None,
                    };
                    joined = Some(match joined {
                        Some(prev) => prev.join(aiv),
                        None => aiv,
                    });
                }
            }
            joined
        }
        Expr::Call {
            callee,
            type_args,
            args,
            ..
        } => {
            if let Expr::Path { segments, .. } = callee.as_ref() {
                let name = segments.join(".");
                if name == "Fin" && type_args.len() == 1 && args.len() == 1 {
                    let bound = match &type_args[0] {
                        TypeArg::ConstInt(v) => Some(*v),
                        other => ctx.and_then(|c| c.eval_type_arg_const(other)),
                    };
                    if let Some(n) = bound {
                        if n >= 1 {
                            let cap = Interval {
                                lo: 0.0,
                                hi: (n - 1) as f64,
                            };
                            return Some(
                                eval_expr_interval_inner(&args[0].expr, env, ctx)
                                    .map(|iv| iv.meet(cap))
                                    .unwrap_or(cap),
                            );
                        }
                    }
                }
                if name == "Fin.of_mod" && type_args.len() == 1 && args.len() == 1 {
                    let bound = match &type_args[0] {
                        TypeArg::ConstInt(v) => Some(*v),
                        other => ctx.and_then(|c| c.eval_type_arg_const(other)),
                    };
                    if let Some(n) = bound {
                        if n >= 1 {
                            if let Some(aiv) = eval_expr_interval_inner(&args[0].expr, env, ctx) {
                                if (aiv.lo - aiv.hi).abs() < 1e-9 && aiv.lo.is_finite() {
                                    let m = (aiv.lo as i64).rem_euclid(n);
                                    return Some(Interval::point(m as f64));
                                }
                            }
                            return Some(Interval {
                                lo: 0.0,
                                hi: (n - 1) as f64,
                            });
                        }
                    }
                }
                if name == "__dim_len" && args.len() == 2 {
                    if let (Expr::Path { segments: rseg, .. }, Some(axis_iv)) = (
                        &args[0].expr,
                        eval_expr_interval_inner(&args[1].expr, env, ctx),
                    ) {
                        if rseg.len() == 1 && (axis_iv.lo - axis_iv.hi).abs() < 1e-9 {
                            let key = if (axis_iv.lo - 0.0).abs() < 1e-9 {
                                format!("__grid_r__{}", rseg[0])
                            } else {
                                format!("__grid_c__{}", rseg[0])
                            };
                            if let Some(iv) = env.get(&key).copied() {
                                return Some(iv);
                            }
                        }
                    }
                }
                if name == "old" && args.len() == 1 {
                    let mut old_env = env.clone();
                    for (k, &v) in env {
                        if let Some(orig) = k.strip_prefix("__old__") {
                            old_env.insert(orig.to_string(), v);
                        }
                    }
                    return eval_expr_interval_inner(&args[0].expr, &old_env, ctx);
                }
                if matches!(name.as_str(), "abs" | "abs_i64" | "abs_f64") && args.len() == 1 {
                    return Some(eval_expr_interval_inner(&args[0].expr, env, ctx)?.abs());
                }
                if name == "ord" && args.len() == 1 {
                    return eval_expr_interval_inner(&args[0].expr, env, ctx);
                }
                if name == "succ" && args.len() == 1 {
                    return Some(
                        eval_expr_interval_inner(&args[0].expr, env, ctx)?
                            .add(Interval::point(1.0)),
                    );
                }
                if name == "pred" && args.len() == 1 {
                    return Some(
                        eval_expr_interval_inner(&args[0].expr, env, ctx)?
                            .sub(Interval::point(1.0)),
                    );
                }
                if matches!(name.as_str(), "low" | "high")
                    && type_args.len() == 1
                    && args.is_empty()
                {
                    let is_low = name == "low";
                    if let TypeArg::Type(te) = &type_args[0] {
                        if let Some(c) = ctx {
                            if let Some((lo, hi)) = c.resolve_type_range(te) {
                                return Some(Interval::point(if is_low { lo } else { hi }));
                            }
                        }
                    }
                }
                if matches!(name.as_str(), "low" | "high") && args.len() == 1 {
                    let is_low = name == "low";
                    match &args[0].expr {
                        Expr::Index {
                            receiver: irecv,
                            index: iidx,
                            ..
                        } if matches!(
                            irecv.as_ref(),
                            Expr::Path { segments, .. } if segments.len() == 1 && segments[0] == "Fin"
                        ) =>
                        {
                            if let Some(niv) = eval_expr_interval_inner(iidx, env, ctx) {
                                if (niv.lo - niv.hi).abs() < 1e-9 && niv.lo >= 1.0 {
                                    return Some(Interval::point(if is_low {
                                        0.0
                                    } else {
                                        niv.hi - 1.0
                                    }));
                                }
                            }
                        }
                        Expr::Path { segments: tseg, .. } if tseg.len() == 1 => {
                            let tname = &tseg[0];
                            if tname == "char" {
                                return Some(Interval::point(if is_low {
                                    0.0
                                } else {
                                    0x10FFFF as f64
                                }));
                            }
                            if let Some(c) = ctx {
                                if let Some(vs) = c.unit_enums.get(tname) {
                                    if !vs.is_empty() {
                                        return Some(Interval::point(if is_low {
                                            0.0
                                        } else {
                                            (vs.len() - 1) as f64
                                        }));
                                    }
                                }
                                if let Some(&(lo, hi)) = c.alias_ranges.get(tname) {
                                    return Some(Interval::point(if is_low { lo } else { hi }));
                                }
                            }
                            if let Some((lo, hi)) = crate::checker::bounded_int_min_max_i64(tname) {
                                return Some(Interval::point(if is_low {
                                    lo as f64
                                } else {
                                    hi as f64
                                }));
                            }
                            if let Some(len_iv) = env.get(&format!("__arr_len__{tname}")).copied() {
                                if len_iv.lo == len_iv.hi && len_iv.lo >= 1.0 {
                                    return Some(Interval::point(if is_low {
                                        0.0
                                    } else {
                                        len_iv.hi - 1.0
                                    }));
                                }
                            }
                        }
                        Expr::ArrayLit { elements, .. } if !elements.is_empty() => {
                            return Some(Interval::point(if is_low {
                                0.0
                            } else {
                                (elements.len() - 1) as f64
                            }));
                        }
                        Expr::EnumArrayLit { entries, .. } if !entries.is_empty() => {
                            return Some(Interval::point(if is_low {
                                0.0
                            } else {
                                (entries.len() - 1) as f64
                            }));
                        }
                        _ => {}
                    }
                }
                if matches!(name.as_str(), "len" | "__index_len") && args.len() == 1 {
                    match &args[0].expr {
                        Expr::ArrayLit { elements, .. } => {
                            return Some(Interval::point(elements.len() as f64));
                        }
                        Expr::EnumArrayLit { entries, .. } => {
                            return Some(Interval::point(entries.len() as f64));
                        }
                        Expr::StringLit { value, .. } => {
                            return Some(Interval::point(value.len() as f64));
                        }
                        Expr::Path { segments: aseg, .. }
                            if !aseg.is_empty() && aseg.len() <= 2 =>
                        {
                            let key = aseg.join(".");
                            if let Some(iv) = env.get(&format!("__bvec_len__{key}")).copied() {
                                return Some(iv);
                            }
                            if let Some(iv) = env.get(&format!("__arr_len__{key}")).copied() {
                                return Some(iv);
                            }
                        }
                        Expr::Slice {
                            start,
                            end,
                            inclusive,
                            ..
                        } => {
                            let s_iv = eval_expr_interval_inner(start, env, ctx)?;
                            let e_iv = eval_expr_interval_inner(end, env, ctx)?;
                            let e_eff = if *inclusive {
                                e_iv.add(Interval::point(1.0))
                            } else {
                                e_iv
                            };
                            return Some(e_eff.sub(s_iv));
                        }
                        _ => {}
                    }
                }
                if matches!(name.as_str(), "clamp" | "clamp_i64" | "clamp_f64") && args.len() == 3 {
                    let x = eval_expr_interval_inner(&args[0].expr, env, ctx)?;
                    let lo = eval_expr_interval_inner(&args[1].expr, env, ctx)?;
                    let hi = eval_expr_interval_inner(&args[2].expr, env, ctx)?;
                    return Some(Interval {
                        lo: x.lo.clamp(lo.lo, hi.hi),
                        hi: x.hi.clamp(lo.lo, hi.hi),
                    });
                }
                if matches!(name.as_str(), "min" | "min_i64" | "min_f64") && args.len() == 2 {
                    let a = eval_expr_interval_inner(&args[0].expr, env, ctx)?;
                    let b = eval_expr_interval_inner(&args[1].expr, env, ctx)?;
                    return Some(Interval {
                        lo: a.lo.min(b.lo),
                        hi: a.hi.min(b.hi),
                    });
                }
                if matches!(name.as_str(), "max" | "max_i64" | "max_f64") && args.len() == 2 {
                    let a = eval_expr_interval_inner(&args[0].expr, env, ctx)?;
                    let b = eval_expr_interval_inner(&args[1].expr, env, ctx)?;
                    return Some(Interval {
                        lo: a.lo.max(b.lo),
                        hi: a.hi.max(b.hi),
                    });
                }
                if let Some(c) = ctx {
                    if let Some(&(lo, hi)) = c.fn_ret_ranges.get(&name) {
                        return Some(Interval { lo, hi });
                    }
                }
            }
            None
        }
        Expr::Binary { op, lhs, rhs, .. } => {
            let l = eval_expr_interval_inner(lhs, env, ctx)?;
            let r = eval_expr_interval_inner(rhs, env, ctx)?;
            match op {
                BinOp::Add => Some(l.add(r)),
                BinOp::Sub => Some(l.sub(r)),
                BinOp::Mul => {
                    let same_var = matches!(
                        (lhs.as_ref(), rhs.as_ref()),
                        (Expr::Path { segments: a, .. }, Expr::Path { segments: b, .. }) if a == b
                    );
                    if same_var {
                        let lo = if l.lo <= 0.0 && l.hi >= 0.0 {
                            0.0
                        } else {
                            (l.lo * l.lo).min(l.hi * l.hi)
                        };
                        let hi = (l.lo * l.lo).max(l.hi * l.hi);
                        Some(Interval { lo, hi })
                    } else {
                        Some(l.mul(r))
                    }
                }
                BinOp::Div => Some(l.div(r)),
                BinOp::Rem => {
                    if l.lo >= 0.0 && r.lo >= 1.0 && r.hi.is_finite() {
                        Some(Interval {
                            lo: 0.0,
                            hi: (r.hi - 1.0).max(0.0),
                        })
                    } else {
                        None
                    }
                }
                BinOp::BitAnd => {
                    if r.lo >= 0.0 && r.hi.is_finite() {
                        let hi = if l.lo >= 0.0 { l.hi.min(r.hi) } else { r.hi };
                        Some(Interval { lo: 0.0, hi })
                    } else if l.lo >= 0.0 && l.hi.is_finite() {
                        Some(Interval { lo: 0.0, hi: l.hi })
                    } else {
                        None
                    }
                }
                BinOp::Shr => {
                    if l.lo >= 0.0 && r.lo >= 0.0 && r.hi <= 62.0 && r.hi.is_finite() {
                        let lo = (l.lo / 2f64.powf(r.hi)).floor();
                        let hi = if l.hi.is_finite() {
                            (l.hi / 2f64.powf(r.lo)).floor()
                        } else {
                            f64::INFINITY
                        };
                        Some(Interval { lo, hi })
                    } else {
                        None
                    }
                }
                _ => None,
            }
        }
        _ => None,
    }
}

fn omega_proves_from_rel_env(expr: &Expr, env: &BTreeMap<String, Interval>) -> bool {
    if !env.keys().any(|k| k.starts_with("__rel__")) {
        return false;
    }
    let mut vars: Vec<String> = vec!["$0".to_string()];
    let mut edges: Vec<(usize, usize, i64)> = Vec::new();
    let mut call_terms: Vec<(String, Vec<usize>, usize)> = Vec::new();

    let map_rel_name = |raw: &str,
                        vars: &mut Vec<String>,
                        call_terms: &mut Vec<(String, Vec<usize>, usize)>|
     -> usize {
        if let Some(target) = raw.strip_prefix("$len:") {
            let tv = omega_var_idx(target, vars);
            let lkey = format!("$cc:len({tv})");
            let lv = omega_var_idx(&lkey, vars);
            if !call_terms.iter().any(|(_, _, ti)| *ti == lv) {
                call_terms.push(("len".to_string(), vec![tv], lv));
            }
            lv
        } else {
            omega_var_idx(raw, vars)
        }
    };

    fn collect_expr_idents(e: &Expr, out: &mut std::collections::BTreeSet<String>) {
        match e {
            Expr::Path { segments, .. } => {
                out.insert(segments.join("."));
                if let Some(first) = segments.first() {
                    out.insert(first.clone());
                }
            }
            Expr::FieldAccess {
                receiver, field, ..
            } => {
                if let Expr::Path { segments, .. } = receiver.as_ref() {
                    let mut p = segments.join(".");
                    p.push('.');
                    p.push_str(field);
                    out.insert(p);
                }
                collect_expr_idents(receiver, out);
            }
            Expr::UnaryNeg { inner, .. } | Expr::UnaryNot { inner, .. } => {
                collect_expr_idents(inner, out);
            }
            Expr::Binary { lhs, rhs, .. } => {
                collect_expr_idents(lhs, out);
                collect_expr_idents(rhs, out);
            }
            Expr::Call { callee, args, .. } => {
                collect_expr_idents(callee, out);
                for a in args {
                    collect_expr_idents(&a.expr, out);
                }
            }
            Expr::MethodCall { receiver, args, .. } => {
                collect_expr_idents(receiver, out);
                for a in args {
                    collect_expr_idents(&a.expr, out);
                }
            }
            Expr::Index {
                receiver, index, ..
            } => {
                collect_expr_idents(receiver, out);
                collect_expr_idents(index, out);
            }
            _ => {}
        }
    }

    let mut relevant = std::collections::BTreeSet::new();
    collect_expr_idents(expr, &mut relevant);

    for (k, iv) in env {
        if !k.starts_with("__") && iv.lo > iv.hi {
            return true; // Infeasible interval state vacuously proves any obligation
        }
        if let Some(rest) = k.strip_prefix("__rel__") {
            if let Some((u_s, v_s)) = rest.split_once("__") {
                if iv.lo.is_finite() {
                    relevant.insert(u_s.to_string());
                    relevant.insert(v_s.to_string());
                    let u = map_rel_name(u_s, &mut vars, &mut call_terms);
                    let v = map_rel_name(v_s, &mut vars, &mut call_terms);
                    edges.push((u, v, iv.lo.round() as i64));
                }
            }
        } else if let Some(arr_s) = k
            .strip_prefix("__arr_len__")
            .or_else(|| k.strip_prefix("__bvec_len__"))
        {
            relevant.insert(arr_s.to_string());
            let lv = map_rel_name(&format!("$len:{arr_s}"), &mut vars, &mut call_terms);
            if iv.lo.is_finite() {
                edges.push((lv, 0, iv.lo.ceil() as i64));
            }
            if iv.hi.is_finite() {
                edges.push((0, lv, -(iv.hi.floor() as i64)));
            }
        }
    }

    for k in &relevant {
        if let Some(iv) = env.get(k) {
            let u = omega_var_idx(k, &mut vars);
            if iv.lo.is_finite() {
                edges.push((u, 0, iv.lo.ceil() as i64));
            }
            if iv.hi.is_finite() {
                edges.push((0, u, -(iv.hi.floor() as i64)));
            }
        }
    }

    let dummy = Expr::IntLit {
        value: 0,
        unit: None,
        span: expr.span(),
    };
    check_omega_cc_entails_ensures(
        &dummy,
        std::slice::from_ref(expr),
        &vars,
        &edges,
        &call_terms,
    )
}

/// Returns `Some(true)` if provably always true, `Some(false)` if provably always false,
/// or `None` if inconclusive.
fn check_interval_predicate(expr: &Expr, env: &BTreeMap<String, Interval>) -> Option<bool> {
    let res = check_interval_predicate_raw(expr, env);
    if res.is_some() {
        return res;
    }
    if omega_proves_from_rel_env(expr, env) {
        return Some(true);
    }
    None
}

fn check_interval_predicate_raw(expr: &Expr, env: &BTreeMap<String, Interval>) -> Option<bool> {
    let Expr::Binary { op, lhs, rhs, .. } = expr else {
        return None;
    };
    if *op == BinOp::And {
        let a = check_interval_predicate(lhs, env);
        let b = check_interval_predicate(rhs, env);
        return match (a, b) {
            (Some(true), Some(true)) => Some(true),
            (Some(false), _) | (_, Some(false)) => Some(false),
            _ => None,
        };
    }
    if *op == BinOp::Or {
        let a = check_interval_predicate(lhs, env);
        let b = check_interval_predicate(rhs, env);
        return match (a, b) {
            (Some(true), _) | (_, Some(true)) => Some(true),
            (Some(false), Some(false)) => Some(false),
            _ => None,
        };
    }
    let l = eval_expr_interval(lhs, env)?;
    let r = eval_expr_interval(rhs, env)?;
    match op {
        BinOp::GtEq => {
            if l.lo >= r.hi {
                Some(true)
            } else if l.hi < r.lo {
                Some(false)
            } else {
                None
            }
        }
        BinOp::Gt => {
            if l.lo > r.hi {
                Some(true)
            } else if l.hi <= r.lo {
                Some(false)
            } else {
                None
            }
        }
        BinOp::LtEq => {
            if l.hi <= r.lo {
                Some(true)
            } else if l.lo > r.hi {
                Some(false)
            } else {
                None
            }
        }
        BinOp::Lt => {
            if l.hi < r.lo {
                Some(true)
            } else if l.lo >= r.hi {
                Some(false)
            } else {
                None
            }
        }
        BinOp::Eq => {
            if l.lo == l.hi && r.lo == r.hi && (l.lo - r.lo).abs() < 1e-12 {
                Some(true)
            } else if l.hi < r.lo || r.hi < l.lo {
                Some(false)
            } else {
                None
            }
        }
        BinOp::NotEq => {
            if l.hi < r.lo || r.hi < l.lo {
                Some(true)
            } else if l.lo == l.hi && r.lo == r.hi && (l.lo - r.lo).abs() < 1e-12 {
                Some(false)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn eval_expr_interval_ctx(
    expr: &Expr,
    env: &BTreeMap<String, Interval>,
    ctx: &RefinementCtx,
) -> Option<Interval> {
    eval_expr_interval_inner(expr, env, Some(ctx))
}

fn verify_refinement_subtypes(f: &FnDecl, ctx: &RefinementCtx, diagnostics: &mut Vec<Diagnostic>) {
    let mut env: BTreeMap<String, Interval> = BTreeMap::new();
    for (cname, &cval) in &ctx.const_vals {
        env.insert(cname.clone(), Interval::point(cval));
    }
    for (ename, variants) in &ctx.unit_enums {
        for (idx, vname) in variants.iter().enumerate() {
            env.insert(format!("{ename}.{vname}"), Interval::point(idx as f64));
        }
    }
    let empty_ints: BTreeMap<String, IntTypeInfo> = BTreeMap::new();
    let mut local_ranges: BTreeMap<String, (f64, f64)> = BTreeMap::new();
    for p in &f.params {
        let mut iv = if p.ty.name.starts_with('u') {
            Interval {
                lo: 0.0,
                hi: f64::INFINITY,
            }
        } else {
            Interval::top()
        };
        if ctx.resolve_int_type_info(&p.ty.name).is_some() {
            env.insert(format!("__int_var__{}", p.name), Interval::point(1.0));
        }
        if let Some(vs) = ctx.unit_enums.get(&p.ty.name) {
            if !vs.is_empty() {
                env.insert(
                    format!("__enum_max__{}", p.name),
                    Interval::point((vs.len() - 1) as f64),
                );
            }
        }
        if let Some((lo, hi)) = ctx.resolve_type_range(&p.ty) {
            iv = iv.meet(Interval { lo, hi });
            local_ranges.insert(p.name.clone(), (lo, hi));
        }
        env.insert(p.name.clone(), iv);
    }
    for req in &f.requires {
        refine_interval_env(req, true, &mut env);
        refine_discrete_ordinal_env(req, true, &mut env, &empty_ints, ctx);
    }
    let ret_range = f.ret_ty.as_ref().and_then(|rt| ctx.resolve_type_range(rt));
    let _ = verify_refinement_stmts(
        &f.body,
        &mut env,
        &mut local_ranges,
        ret_range,
        ctx,
        &f.name,
        diagnostics,
    );
}

fn check_expr_call_refinements(
    expr: &Expr,
    env: &BTreeMap<String, Interval>,
    ctx: &RefinementCtx,
    diagnostics: &mut Vec<Diagnostic>,
) {
    match expr {
        Expr::Call {
            callee,
            type_args,
            args,
            ..
        } => {
            if let Expr::Path { segments, .. } = callee.as_ref() {
                let callee_name = segments.join(".");
                if callee_name == "Fin" && type_args.len() == 1 && args.len() == 1 {
                    if let Some(n) = ctx.eval_type_arg_const(&type_args[0]) {
                        if n >= 1 {
                            let hi = (n - 1) as f64;
                            let arg_iv = eval_expr_interval_ctx(&args[0].expr, env, ctx)
                                .unwrap_or_else(Interval::top);
                            if arg_iv.lo < 0.0 || arg_iv.hi > hi {
                                diagnostics.push(Diagnostic::error(
                                    "E0503",
                                    format!(
                                        "dependent `Fin[{n}]` bounds violation: value interval `[{}, {}]` is not statically proven within `0..={hi}`",
                                        arg_iv.lo, arg_iv.hi
                                    ),
                                    args[0].span,
                                ));
                            }
                        }
                    }
                }
                if let Some(pranges) = ctx.fn_param_ranges.get(&callee_name) {
                    for (idx, a) in args.iter().enumerate() {
                        if let Some(Some((lo, hi))) = pranges.get(idx) {
                            if let Some(arg_iv) = eval_expr_interval_ctx(&a.expr, env, ctx) {
                                if arg_iv.lo < *lo || arg_iv.hi > *hi {
                                    diagnostics.push(Diagnostic::error(
                                        "E0503",
                                        format!(
                                            "refinement subtype violation in call to `{callee_name}`: argument interval `[{}, {}]` is not guaranteed within `{lo}..={hi}`",
                                            arg_iv.lo, arg_iv.hi
                                        ),
                                        a.span,
                                    ));
                                }
                            }
                        }
                    }
                }
            }
            for a in args {
                check_expr_call_refinements(&a.expr, env, ctx, diagnostics);
            }
        }
        Expr::MethodCall { receiver, args, .. } => {
            check_expr_call_refinements(receiver, env, ctx, diagnostics);
            for a in args {
                check_expr_call_refinements(&a.expr, env, ctx, diagnostics);
            }
        }
        Expr::Binary { lhs, rhs, .. } => {
            check_expr_call_refinements(lhs, env, ctx, diagnostics);
            check_expr_call_refinements(rhs, env, ctx, diagnostics);
        }
        Expr::UnaryNeg { inner, .. } | Expr::UnaryNot { inner, .. } | Expr::Try { inner, .. } => {
            check_expr_call_refinements(inner, env, ctx, diagnostics);
        }
        Expr::OrElse { expr, .. } => {
            check_expr_call_refinements(expr, env, ctx, diagnostics);
        }
        Expr::IfExpr {
            cond,
            then_expr,
            else_expr,
            ..
        } => {
            let empty_ints: BTreeMap<String, IntTypeInfo> = BTreeMap::new();
            check_expr_call_refinements(cond, env, ctx, diagnostics);
            let mut te = env.clone();
            refine_interval_env(cond, true, &mut te);
            refine_discrete_ordinal_env(cond, true, &mut te, &empty_ints, ctx);
            check_expr_call_refinements(then_expr, &te, ctx, diagnostics);
            let mut ee = env.clone();
            refine_interval_env(cond, false, &mut ee);
            refine_discrete_ordinal_env(cond, false, &mut ee, &empty_ints, ctx);
            check_expr_call_refinements(else_expr, &ee, ctx, diagnostics);
        }
        Expr::StructInit {
            path, fields, span, ..
        } => {
            if path.len() == 1 {
                if let Some(invs) = ctx.type_invariants.get(&path[0]) {
                    let mut field_env = env.clone();
                    for (fname, fexpr) in fields {
                        if let Some(iv) = eval_expr_interval_ctx(fexpr, env, ctx) {
                            field_env.insert(fname.clone(), iv);
                            field_env.insert(format!("self.{fname}"), iv);
                        }
                    }
                    for inv in invs {
                        if check_interval_predicate(inv, &field_env) == Some(false) {
                            diagnostics.push(Diagnostic::error(
                                "E0504",
                                format!(
                                    "type invariant violation on `{}`: field values provably violate `invariant` clause",
                                    path[0]
                                ),
                                *span,
                            ));
                        }
                    }
                }
            }
            for (_, fexpr) in fields {
                check_expr_call_refinements(fexpr, env, ctx, diagnostics);
            }
        }
        Expr::Slice {
            receiver,
            start,
            end,
            ..
        } => {
            check_expr_call_refinements(receiver, env, ctx, diagnostics);
            check_expr_call_refinements(start, env, ctx, diagnostics);
            check_expr_call_refinements(end, env, ctx, diagnostics);
        }
        Expr::MultiIndex {
            receiver, indices, ..
        } => {
            check_expr_call_refinements(receiver, env, ctx, diagnostics);
            for idx in indices {
                check_expr_call_refinements(idx, env, ctx, diagnostics);
            }
        }
        Expr::DynamicField { receiver, .. } => {
            check_expr_call_refinements(receiver, env, ctx, diagnostics);
        }
        _ => {}
    }
}

/// Returns `true` if the statement block definitely terminates (e.g. via `return`).
fn verify_refinement_stmts(
    stmts: &[Stmt],
    env: &mut BTreeMap<String, Interval>,
    local_ranges: &mut BTreeMap<String, (f64, f64)>,
    ret_range: Option<(f64, f64)>,
    ctx: &RefinementCtx,
    fn_name: &str,
    diagnostics: &mut Vec<Diagnostic>,
) -> bool {
    for stmt in stmts {
        match stmt {
            Stmt::Let {
                name,
                ty,
                init,
                span,
                ..
            } => {
                check_expr_call_refinements(init, env, ctx, diagnostics);
                if let Some(t) = ty.as_deref() {
                    if ctx.resolve_int_type_info(&t.name).is_some() {
                        env.insert(format!("__int_var__{name}"), Interval::point(1.0));
                    }
                    if let Some(vs) = ctx.unit_enums.get(&t.name) {
                        if !vs.is_empty() {
                            env.insert(
                                format!("__enum_max__{name}"),
                                Interval::point((vs.len() - 1) as f64),
                            );
                        }
                    }
                } else if let Some(emax) = infer_expr_unit_enum_max(init, env, ctx) {
                    env.insert(format!("__enum_max__{name}"), Interval::point(emax));
                }
                let val_iv = eval_expr_interval_ctx(init, env, ctx);
                if let Some((lo, hi)) = ty.as_deref().and_then(|t| ctx.resolve_type_range(t)) {
                    local_ranges.insert(name.clone(), (lo, hi));
                    if let Some(iv) = val_iv {
                        if iv.lo < lo || iv.hi > hi {
                            diagnostics.push(Diagnostic::error(
                                "E0503",
                                format!(
                                    "refinement subtype violation on `{name}`: value interval `[{}, {}]` is not guaranteed within `{lo}..={hi}`",
                                    iv.lo, iv.hi
                                ),
                                *span,
                            ));
                        }
                        env.insert(name.clone(), iv.meet(Interval { lo, hi }));
                    } else {
                        env.insert(name.clone(), Interval { lo, hi });
                    }
                } else if let Some(iv) = val_iv {
                    env.insert(name.clone(), iv);
                }
            }
            Stmt::Guard {
                cond, else_body, ..
            } => {
                let empty_ints: BTreeMap<String, IntTypeInfo> = BTreeMap::new();
                check_expr_call_refinements(cond, env, ctx, diagnostics);
                let mut else_env = env.clone();
                refine_interval_env(cond, false, &mut else_env);
                refine_discrete_ordinal_env(cond, false, &mut else_env, &empty_ints, ctx);
                verify_refinement_stmts(
                    else_body,
                    &mut else_env,
                    local_ranges,
                    ret_range,
                    ctx,
                    fn_name,
                    diagnostics,
                );
                refine_interval_env(cond, true, env);
                refine_discrete_ordinal_env(cond, true, env, &empty_ints, ctx);
            }
            Stmt::ErrDefer { expr, .. } | Stmt::OkDefer { expr, .. } => {
                check_expr_call_refinements(expr, env, ctx, diagnostics);
            }
            Stmt::StaticIf { .. } | Stmt::StaticFor { .. } => {}
            Stmt::Assign {
                target,
                op,
                value,
                span,
            } => {
                check_expr_call_refinements(value, env, ctx, diagnostics);
                let rhs_iv = eval_expr_interval_ctx(value, env, ctx);
                clear_rel_bounds_for(env, target);
                let new_iv = match (op, env.get(target).copied(), rhs_iv) {
                    (AssignOp::Assign, _, Some(r)) => Some(r),
                    (AssignOp::AddAssign, Some(l), Some(r)) => Some(l.add(r)),
                    (AssignOp::SubAssign, Some(l), Some(r)) => Some(l.sub(r)),
                    (AssignOp::MulAssign, Some(l), Some(r)) => Some(l.mul(r)),
                    (AssignOp::DivAssign, Some(l), Some(r)) => Some(l.div(r)),
                    _ => None,
                };
                if let Some(&(lo, hi)) = local_ranges.get(target) {
                    if let Some(iv) = new_iv {
                        if iv.lo < lo || iv.hi > hi {
                            diagnostics.push(Diagnostic::error(
                                "E0503",
                                format!(
                                    "refinement subtype violation on `{target}`: assigned interval `[{}, {}]` is not guaranteed within `{lo}..={hi}`",
                                    iv.lo, iv.hi
                                ),
                                *span,
                            ));
                        }
                        env.insert(target.clone(), iv.meet(Interval { lo, hi }));
                    }
                } else if let Some(iv) = new_iv {
                    env.insert(target.clone(), iv);
                }
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
                ..
            } => {
                let empty_ints: BTreeMap<String, IntTypeInfo> = BTreeMap::new();
                check_expr_call_refinements(cond, env, ctx, diagnostics);
                let mut te = env.clone();
                refine_interval_env(cond, true, &mut te);
                refine_discrete_ordinal_env(cond, true, &mut te, &empty_ints, ctx);
                let mut tr = local_ranges.clone();
                let then_term = verify_refinement_stmts(
                    then_body,
                    &mut te,
                    &mut tr,
                    ret_range,
                    ctx,
                    fn_name,
                    diagnostics,
                );

                let mut ee = env.clone();
                refine_interval_env(cond, false, &mut ee);
                refine_discrete_ordinal_env(cond, false, &mut ee, &empty_ints, ctx);
                let mut er = local_ranges.clone();
                let else_term = verify_refinement_stmts(
                    else_body,
                    &mut ee,
                    &mut er,
                    ret_range,
                    ctx,
                    fn_name,
                    diagnostics,
                );

                match (then_term, else_term) {
                    (true, true) => return true,
                    (true, false) => *env = ee,
                    (false, true) => *env = te,
                    (false, false) => {
                        for (k, v) in te {
                            if let Some(ev) = ee.get(&k) {
                                env.insert(k, v.join(*ev));
                            }
                        }
                    }
                }
            }
            Stmt::ForRange {
                var,
                start,
                end,
                inclusive,
                body,
                ..
            } => {
                check_expr_call_refinements(start, env, ctx, diagnostics);
                check_expr_call_refinements(end, env, ctx, diagnostics);
                let mut body_env = env.clone();
                if let (Some(siv), Some(eiv)) = (
                    eval_expr_interval_ctx(start, env, ctx),
                    eval_expr_interval_ctx(end, env, ctx),
                ) {
                    let hi = if *inclusive { eiv.hi } else { eiv.hi - 1.0 };
                    body_env.insert(var.clone(), Interval { lo: siv.lo, hi });
                } else {
                    body_env.insert(var.clone(), Interval::top());
                }
                let mut br = local_ranges.clone();
                let _ = verify_refinement_stmts(
                    body,
                    &mut body_env,
                    &mut br,
                    ret_range,
                    ctx,
                    fn_name,
                    diagnostics,
                );
            }
            Stmt::ForIn {
                var, iter, body, ..
            } => {
                check_expr_call_refinements(iter, env, ctx, diagnostics);
                let mut body_env = env.clone();
                body_env.insert(var.clone(), Interval::top());
                let mut br = local_ranges.clone();
                let _ = verify_refinement_stmts(
                    body,
                    &mut body_env,
                    &mut br,
                    ret_range,
                    ctx,
                    fn_name,
                    diagnostics,
                );
            }
            Stmt::IndexAssign { index, value, .. } => {
                check_expr_call_refinements(index, env, ctx, diagnostics);
                check_expr_call_refinements(value, env, ctx, diagnostics);
            }
            Stmt::MultiIndexAssign { indices, value, .. } => {
                for idx in indices {
                    check_expr_call_refinements(idx, env, ctx, diagnostics);
                }
                check_expr_call_refinements(value, env, ctx, diagnostics);
            }
            Stmt::DynamicFieldAssign { value, .. } => {
                check_expr_call_refinements(value, env, ctx, diagnostics);
            }
            Stmt::While { cond, body, .. } => {
                check_expr_call_refinements(cond, env, ctx, diagnostics);
                let mut body_env = env.clone();
                refine_interval_env(cond, true, &mut body_env);
                let mut br = local_ranges.clone();
                let _ = verify_refinement_stmts(
                    body,
                    &mut body_env,
                    &mut br,
                    ret_range,
                    ctx,
                    fn_name,
                    diagnostics,
                );
            }
            Stmt::Return { expr, span } => {
                if let Some(e) = expr {
                    check_expr_call_refinements(e, env, ctx, diagnostics);
                    if let Some((lo, hi)) = ret_range {
                        if let Some(iv) = eval_expr_interval_ctx(e, env, ctx) {
                            if iv.lo < lo || iv.hi > hi {
                                diagnostics.push(Diagnostic::error(
                                    "E0503",
                                    format!(
                                        "refinement subtype violation on return of `{fn_name}`: return interval `[{}, {}]` is not guaranteed within `{lo}..={hi}`",
                                        iv.lo, iv.hi
                                    ),
                                    *span,
                                ));
                            }
                        }
                    }
                }
                return true;
            }
            Stmt::Defer { expr, .. } | Stmt::Expr { expr, .. } => {
                check_expr_call_refinements(expr, env, ctx, diagnostics);
            }
            Stmt::TupleLet { init, .. }
            | Stmt::ArrayLet { init, .. }
            | Stmt::BitLet { init, .. } => {
                check_expr_call_refinements(init, env, ctx, diagnostics);
            }
            Stmt::Break { .. }
            | Stmt::Continue { .. }
            | Stmt::GhostBlock { .. }
            | Stmt::Calc { .. } => {}
            Stmt::Match {
                scrutinee, arms, ..
            } => {
                check_expr_call_refinements(scrutinee, env, ctx, diagnostics);
                for arm in arms {
                    let mut ae = env.clone();
                    let mut ar = local_ranges.clone();
                    let _ = verify_refinement_stmts(
                        &arm.body,
                        &mut ae,
                        &mut ar,
                        ret_range,
                        ctx,
                        fn_name,
                        diagnostics,
                    );
                }
            }
        }
    }
    false
}

fn has_loop_contract(stmts: &[Stmt]) -> bool {
    for s in stmts {
        match s {
            Stmt::While {
                invariant: Some(_), ..
            }
            | Stmt::While {
                decreases: Some(_), ..
            } => return true,
            Stmt::While { body, .. } | Stmt::ForRange { body, .. } | Stmt::ForIn { body, .. } => {
                if has_loop_contract(body) {
                    return true;
                }
            }
            Stmt::If {
                then_body,
                else_body,
                ..
            } => {
                if has_loop_contract(then_body) || has_loop_contract(else_body) {
                    return true;
                }
            }
            Stmt::Match { arms, .. } if arms.iter().any(|a| has_loop_contract(&a.body)) => {
                return true;
            }
            Stmt::Expr { expr, .. } => {
                if let Expr::Call { callee, args, .. } = expr.as_ref() {
                    if let Expr::Path { segments, .. } = callee.as_ref() {
                        if segments.len() == 1
                            && matches!(segments[0].as_str(), "assert" | "ghost_assert")
                            && args.len() == 1
                        {
                            return true;
                        }
                    }
                }
            }
            _ => {}
        }
    }
    false
}

/// Verifies `while cond invariant inv decreases dec { ... }` base-case (entry) and inductive-step
/// (per-iteration preservation) invariants (`E0506`), SPARK `decreases` termination variants
/// (`E0512`: non-negative while condition holds, strictly decreasing on every iteration), and
/// static `assert(...)` / `ghost_assert(...)` checks (`E0513`) across sampled inputs satisfying `requires`.
fn verify_loop_invariants(f: &FnDecl, diagnostics: &mut Vec<Diagnostic>) {
    if !has_loop_contract(&f.body) || f.params.len() > 3 {
        return;
    }
    let mut domains: Vec<(String, Vec<f64>)> = Vec::new();
    for p in &f.params {
        if let Some(samples) = sample_domain(&p.ty) {
            domains.push((p.name.clone(), samples));
        } else {
            return;
        }
    }
    let mut env = BTreeMap::new();
    let _ = search_loop_invariant_counterexample(f, &domains, 0, &mut env, diagnostics);
}

fn search_loop_invariant_counterexample(
    f: &FnDecl,
    domains: &[(String, Vec<f64>)],
    idx: usize,
    env: &mut BTreeMap<String, f64>,
    diagnostics: &mut Vec<Diagnostic>,
) -> bool {
    if idx == domains.len() {
        for req in &f.requires {
            match eval_expr(req, env) {
                Some(v) if v > 0.5 => {}
                _ => return false,
            }
        }
        let mut run_env = env.clone();
        return check_stmts_loop_invariants(&f.name, &f.body, &mut run_env, diagnostics);
    }
    let (name, values) = &domains[idx];
    for &v in values {
        env.insert(name.clone(), v);
        if search_loop_invariant_counterexample(f, domains, idx + 1, env, diagnostics) {
            return true;
        }
    }
    false
}

fn check_stmts_loop_invariants(
    fn_name: &str,
    stmts: &[Stmt],
    env: &mut BTreeMap<String, f64>,
    diagnostics: &mut Vec<Diagnostic>,
) -> bool {
    for stmt in stmts {
        match stmt {
            Stmt::Let { name, init, .. } => {
                if let Some(v) = eval_expr(init, env) {
                    env.insert(name.clone(), v);
                } else {
                    return false;
                }
            }
            Stmt::Assign {
                target, op, value, ..
            } => {
                if let Some(v) = eval_expr(value, env) {
                    let cur = env.get(target).copied().unwrap_or(0.0);
                    let next = match op {
                        AssignOp::Assign => v,
                        AssignOp::AddAssign => cur + v,
                        AssignOp::SubAssign => cur - v,
                        AssignOp::MulAssign => cur * v,
                        AssignOp::DivAssign => {
                            if v.abs() > 1e-12 {
                                cur / v
                            } else {
                                return false;
                            }
                        }
                        AssignOp::BitAndAssign => ((cur as i64) & (v as i64)) as f64,
                        AssignOp::BitOrAssign => ((cur as i64) | (v as i64)) as f64,
                        AssignOp::BitXorAssign => ((cur as i64) ^ (v as i64)) as f64,
                        AssignOp::ShlAssign => ((cur as i64).wrapping_shl((v as u32) & 63)) as f64,
                        AssignOp::ShrAssign => {
                            (((cur as u64).wrapping_shr((v as u32) & 63)) as i64) as f64
                        }
                    };
                    env.insert(target.clone(), next);
                } else {
                    return false;
                }
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
                ..
            } => {
                if let Some(cv) = eval_expr(cond, env) {
                    let branch = if cv > 0.5 { then_body } else { else_body };
                    if check_stmts_loop_invariants(fn_name, branch, env, diagnostics) {
                        return true;
                    }
                } else {
                    return false;
                }
            }
            Stmt::Guard {
                cond, else_body, ..
            } => {
                if let Some(cv) = eval_expr(cond, env) {
                    if cv <= 0.5
                        && check_stmts_loop_invariants(fn_name, else_body, env, diagnostics)
                    {
                        return true;
                    }
                } else {
                    return false;
                }
            }
            Stmt::ErrDefer { .. }
            | Stmt::OkDefer { .. }
            | Stmt::StaticIf { .. }
            | Stmt::StaticFor { .. } => {}
            Stmt::While {
                cond,
                invariant,
                decreases,
                body,
                span,
                ..
            } => {
                if let Some(inv) = invariant {
                    match eval_expr(inv, env) {
                        Some(v) if v <= 0.5 => {
                            diagnostics.push(Diagnostic::error(
                                "E0506",
                                format!(
                                    "loop `invariant` in `{fn_name}` violated on entry under state `{env:?}`"
                                ),
                                inv.span(),
                            ));
                            return true;
                        }
                        None => return false,
                        _ => {}
                    }
                }
                let mut iter = 0usize;
                while iter < 512 {
                    match eval_expr(cond, env) {
                        Some(v) if v > 0.5 => {}
                        _ => break,
                    }
                    let dec_before = if let Some(dec) = decreases {
                        match eval_expr(dec, env) {
                            Some(v) if v < 0.0 => {
                                diagnostics.push(Diagnostic::error(
                                    "E0512",
                                    format!(
                                        "SPARK loop termination violation: `decreases` variant in `{fn_name}` is negative (`{v}`) while loop condition holds under state `{env:?}`"
                                    ),
                                    dec.span(),
                                ));
                                return true;
                            }
                            other => other,
                        }
                    } else {
                        None
                    };
                    if check_stmts_loop_invariants(fn_name, body, env, diagnostics) {
                        return true;
                    }
                    iter += 1;
                    if let (Some(dec), Some(before)) = (decreases, dec_before) {
                        if let Some(after) = eval_expr(dec, env) {
                            if after >= before {
                                diagnostics.push(Diagnostic::error(
                                    "E0512",
                                    format!(
                                        "SPARK loop termination violation: `decreases` variant in `{fn_name}` failed to strictly decrease on iteration {iter} (before: `{before}`, after: `{after}`) under state `{env:?}`"
                                    ),
                                    dec.span(),
                                ));
                                return true;
                            }
                        }
                    }
                    if let Some(inv) = invariant {
                        match eval_expr(inv, env) {
                            Some(v) if v <= 0.5 => {
                                diagnostics.push(Diagnostic::error(
                                    "E0506",
                                    format!(
                                        "loop `invariant` in `{fn_name}` violated after iteration {iter} under state `{env:?}`"
                                    ),
                                    *span,
                                ));
                                return true;
                            }
                            None => return false,
                            _ => {}
                        }
                    }
                }
            }
            Stmt::Return { .. } | Stmt::Break { .. } | Stmt::Continue { .. } => return false,
            Stmt::Expr { expr, span } => {
                if let Expr::Call { callee, args, .. } = expr.as_ref() {
                    for a in args {
                        if a.mode == ArgMode::Inout {
                            if let Expr::Path { segments, .. } = &a.expr {
                                if !segments.is_empty() {
                                    env.remove(&segments[0]);
                                }
                            }
                        }
                    }
                    if let Expr::Path { segments, .. } = callee.as_ref() {
                        if segments.len() == 1
                            && matches!(segments[0].as_str(), "assert" | "ghost_assert")
                            && args.len() == 1
                        {
                            if let Some(v) = eval_expr(&args[0].expr, env) {
                                if v <= 0.5 {
                                    diagnostics.push(Diagnostic::error(
                                        "E0513",
                                        format!(
                                            "SPARK static assertion violation: `assert(...)` in `{fn_name}` failed under state `{env:?}`"
                                        ),
                                        *span,
                                    ));
                                    return true;
                                }
                            }
                        }
                    }
                } else if let Expr::MethodCall { receiver, args, .. } = expr.as_ref() {
                    if let Expr::Path { segments, .. } = receiver.as_ref() {
                        if !segments.is_empty() {
                            env.remove(&segments[0]);
                        }
                    }
                    for a in args {
                        if a.mode == ArgMode::Inout {
                            if let Expr::Path { segments, .. } = &a.expr {
                                if !segments.is_empty() {
                                    env.remove(&segments[0]);
                                }
                            }
                        }
                    }
                }
            }
            Stmt::Defer { .. } | Stmt::GhostBlock { .. } | Stmt::Calc { .. } => {}
            Stmt::ForRange { .. }
            | Stmt::ForIn { .. }
            | Stmt::TupleLet { .. }
            | Stmt::ArrayLet { .. }
            | Stmt::BitLet { .. }
            | Stmt::IndexAssign { .. }
            | Stmt::MultiIndexAssign { .. }
            | Stmt::DynamicFieldAssign { .. }
            | Stmt::Match { .. } => return false,
        }
    }
    false
}

/// Integer type bit-width and exact signed/unsigned bounds for SPARK AoRTE overflow checks (`E0511`).
#[derive(Debug, Clone, Copy)]
struct IntTypeInfo {
    bits: u32,
    signed: bool,
    is_char: bool,
    min: i128,
    max: i128,
}

impl IntTypeInfo {
    fn display_name(self) -> String {
        if self.is_char {
            "char".to_string()
        } else if self.signed {
            format!("i{}", self.bits)
        } else {
            format!("u{}", self.bits)
        }
    }
}

fn int_type_info(name: &str) -> Option<IntTypeInfo> {
    if name == "char" {
        return Some(IntTypeInfo {
            bits: 21,
            signed: false,
            is_char: true,
            min: 0,
            max: 0x10FFFF,
        });
    }
    let (signed, bits) = crate::checker::parse_arb_int_type(name)?;
    let (min, max) = match (signed, bits) {
        (false, 128) => (0, i128::MAX),
        (true, 128) => (i128::MIN, i128::MAX),
        (false, 64) => (0, u64::MAX as i128),
        (true, 64) => (i64::MIN as i128, i64::MAX as i128),
        (false, b) => (0, ((1u128 << b) - 1) as i128),
        (true, b) => (-(1i128 << (b - 1)), (1i128 << (b - 1)) - 1),
    };
    Some(IntTypeInfo {
        bits,
        signed,
        is_char: false,
        min,
        max,
    })
}

fn infer_int_type(expr: &Expr, int_types: &BTreeMap<String, IntTypeInfo>) -> Option<IntTypeInfo> {
    match expr {
        Expr::Path { segments, .. } if segments.len() == 1 => int_types.get(&segments[0]).copied(),
        Expr::CharLit { .. } => int_type_info("char"),
        Expr::UnaryNeg { inner, .. } => infer_int_type(inner, int_types),
        Expr::Binary { lhs, rhs, .. } => {
            infer_int_type(lhs, int_types).or_else(|| infer_int_type(rhs, int_types))
        }
        _ => None,
    }
}

/// Evaluates constant integer expressions in exact 128-bit arithmetic to detect `i64`/`u64`
/// overflows beyond `f64`'s 53-bit significand precision.
fn eval_const_i128(expr: &Expr) -> Option<i128> {
    match expr {
        Expr::IntLit { value, .. } => Some(*value as i128),
        Expr::CharLit { value, .. } => Some(*value as i128),
        Expr::UnaryNeg { inner, .. } => eval_const_i128(inner)?.checked_neg(),
        Expr::Binary { op, lhs, rhs, .. } => {
            let l = eval_const_i128(lhs)?;
            let r = eval_const_i128(rhs)?;
            match op {
                BinOp::Add => l.checked_add(r),
                BinOp::Sub => l.checked_sub(r),
                BinOp::Mul => l.checked_mul(r),
                BinOp::Div if r != 0 => l.checked_div(r),
                BinOp::Rem if r != 0 => l.checked_rem(r),
                _ => None,
            }
        }
        _ => None,
    }
}

fn check_int_interval_overflow(
    iv: Option<Interval>,
    exact: Option<i128>,
    info: IntTypeInfo,
    context: &str,
    span: Span,
    diagnostics: &mut Vec<Diagnostic>,
) {
    if let Some(val) = exact {
        if val < info.min || val > info.max {
            diagnostics.push(Diagnostic::error(
                "E0511",
                format!(
                    "SPARK AoRTE integer overflow: {context} evaluates to `{val}`, outside `{}` range [{}, {}]",
                    info.display_name(),
                    info.min,
                    info.max
                ),
                span,
            ));
            return;
        }
    }
    if let Some(iv) = iv {
        // Only flag provable overflow/underflow (entire interval outside [min, max]).
        // For 64-bit types, use exact `i128` check above for boundary values and avoid `f64` rounding
        // false positives at `2^63`.
        let min_f = info.min as f64;
        let max_f = info.max as f64;
        let provably_below = if info.bits < 64 {
            iv.hi < min_f
        } else {
            iv.hi < min_f && (min_f - iv.hi) > 1024.0
        };
        let provably_above = if info.bits < 64 {
            iv.lo > max_f
        } else {
            iv.lo > max_f && (iv.lo - max_f) > 1024.0
        };
        if provably_below || provably_above {
            diagnostics.push(Diagnostic::error(
                "E0511",
                format!(
                    "SPARK AoRTE integer overflow: {context} has interval [{}, {}], outside `{}` range [{}, {}]",
                    iv.lo,
                    iv.hi,
                    info.display_name(),
                    info.min,
                    info.max
                ),
                span,
            ));
        }
    }
}

/// Inter-procedural `requires` precondition verification (`E0507`), static array bounds
/// out-of-bounds detection (`E0508`), SPARK AoRTE divide-by-zero (`E0509`), and
/// SPARK AoRTE integer/shift overflow (`E0511`) via sound interval abstract interpretation.
fn verify_callsite_preconditions_and_bounds(
    f: &FnDecl,
    ctx: &RefinementCtx,
    diagnostics: &mut Vec<Diagnostic>,
) {
    let mut env: BTreeMap<String, Interval> = BTreeMap::new();
    for (k, &v) in &ctx.const_vals {
        env.insert(k.clone(), Interval::point(v));
    }
    for (ename, variants) in &ctx.unit_enums {
        for (idx, vname) in variants.iter().enumerate() {
            env.insert(format!("{ename}.{vname}"), Interval::point(idx as f64));
        }
    }
    let mut float_vars: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    let mut int_types: BTreeMap<String, IntTypeInfo> = BTreeMap::new();
    let mut array_lens: BTreeMap<String, usize> = BTreeMap::new();
    for p in &f.params {
        if matches!(p.ty.name.as_str(), "f64" | "f32") {
            float_vars.insert(p.name.clone());
        }
        if let Some(info) = ctx.resolve_int_type_info(&p.ty.name) {
            int_types.insert(p.name.clone(), info);
        }
        if let Some(vs) = ctx.unit_enums.get(&p.ty.name) {
            if !vs.is_empty() {
                env.insert(
                    format!("__enum_max__{}", p.name),
                    Interval::point((vs.len() - 1) as f64),
                );
            }
        }
        if p.ty.name == "Array" && p.ty.args.len() >= 2 {
            if let Some(n) = ctx.eval_type_arg_const(&p.ty.args[1]) {
                if n >= 0 {
                    array_lens.insert(p.name.clone(), n as usize);
                    env.insert(format!("__arr_len__{}", p.name), Interval::point(n as f64));
                }
            }
        }
        if p.ty.name == "EnumArray" {
            if let Some(TypeArg::Type(k)) = p.ty.args.first() {
                if let Some(vs) = ctx.unit_enums.get(&k.name) {
                    array_lens.insert(p.name.clone(), vs.len());
                    env.insert(
                        format!("__arr_len__{}", p.name),
                        Interval::point(vs.len() as f64),
                    );
                }
            }
        }
        if p.ty.name == "Fin" && p.ty.args.len() == 1 {
            if let Some(n) = ctx.eval_type_arg_const(&p.ty.args[0]) {
                if n >= 1 {
                    env.insert(
                        format!("__enum_max__{}", p.name),
                        Interval::point((n - 1) as f64),
                    );
                }
            }
        }
        if let Some(cap) = ctx.extract_bvec_cap(&p.ty) {
            env.insert(
                format!("__bvec_cap__{}", p.name),
                Interval::point(cap as f64),
            );
            env.insert(
                format!("__bvec_len__{}", p.name),
                Interval {
                    lo: 0.0,
                    hi: cap as f64,
                },
            );
        }
        if p.ty.name == "Slice" {
            env.insert(
                format!("__arr_len__{}", p.name),
                Interval { lo: 0.0, hi: 1e18 },
            );
        }
        if let Some((rows, cols)) = ctx.extract_grid_dims(&p.ty) {
            env.insert(
                format!("__grid_r__{}", p.name),
                Interval::point(rows as f64),
            );
            env.insert(
                format!("__grid_c__{}", p.name),
                Interval::point(cols as f64),
            );
            env.insert(
                format!("__arr_len__{}", p.name),
                Interval::point((rows * cols) as f64),
            );
        }
        if let Some(sfields) = ctx.struct_field_types.get(&p.ty.name) {
            for (fname, fty) in sfields {
                let fpath = format!("{}.{fname}", p.name);
                if let Some((lo, hi)) = ctx.resolve_type_range(fty) {
                    env.insert(fpath.clone(), Interval { lo, hi });
                } else if let Some(info) = int_type_info(&fty.name) {
                    env.insert(
                        fpath.clone(),
                        Interval {
                            lo: info.min as f64,
                            hi: info.max as f64,
                        },
                    );
                }
                if fty.name == "Array" && fty.args.len() >= 2 {
                    if let Some(n) = ctx.eval_type_arg_const(&fty.args[1]) {
                        if n >= 0 {
                            array_lens.insert(fpath.clone(), n as usize);
                            env.insert(format!("__arr_len__{fpath}"), Interval::point(n as f64));
                        }
                    }
                }
            }
        }
        if let Some((lo, hi)) = ctx.resolve_type_range(&p.ty) {
            env.insert(p.name.clone(), Interval { lo, hi });
        } else if let Some(info) = int_type_info(&p.ty.name) {
            env.insert(
                p.name.clone(),
                Interval {
                    lo: info.min as f64,
                    hi: info.max as f64,
                },
            );
        } else {
            env.insert(
                p.name.clone(),
                Interval {
                    lo: f64::NEG_INFINITY,
                    hi: f64::INFINITY,
                },
            );
        }
    }
    for req in &f.requires {
        refine_interval_env(req, true, &mut env);
        refine_discrete_ordinal_env(req, true, &mut env, &int_types, ctx);
    }
    // SPARK vacuous-contract check (`E0514`): detect contradictory `requires` preconditions
    // that leave no feasible input state (e.g. `requires x > 10 && x < 5` or `u < 0` on `u8`).
    if !f.requires.is_empty() {
        let empty_param = f
            .params
            .iter()
            .find(|p| env.get(&p.name).is_some_and(|iv| iv.is_empty()));
        let refuted_req = f
            .requires
            .iter()
            .find(|req| check_interval_predicate(req, &env) == Some(false));
        if empty_param.is_some() || refuted_req.is_some() {
            let span = refuted_req.map(|r| r.span()).unwrap_or(f.span);
            diagnostics.push(Diagnostic::error(
                "E0514",
                format!(
                    "SPARK vacuous contract: contradictory `requires` precondition on `{}` leaves no feasible input",
                    f.name
                ),
                span,
            ));
        }
    }
    let is_total = f.attrs.iter().any(|a| a.name == "total");
    if is_total {
        env.insert("__in_total_fn".to_string(), Interval::point(1.0));
    }
    let strict_profile = is_total
        || f.attrs.iter().any(|a| {
            a.name == "profile"
                && a.args.iter().any(|(_, e)| {
                    matches!(
                        e,
                        Expr::Path { segments, .. }
                            if matches!(
                                segments.last().map(String::as_str),
                                Some(
                                    "do178c_a"
                                        | "nasa_class_a"
                                        | "ecss_cat_b"
                                        | "iso26262_d"
                                        | "iec62304_c"
                                        | "en50128_sil4"
                                        | "iec61508_sil4"
                                )
                            )
                    )
                })
        });
    check_stmts_precond_bounds(
        &f.body,
        &mut env,
        &mut array_lens,
        &mut float_vars,
        &mut int_types,
        strict_profile,
        ctx,
        diagnostics,
    );
}

#[allow(clippy::too_many_arguments)]
fn check_stmts_precond_bounds(
    stmts: &[Stmt],
    env: &mut BTreeMap<String, Interval>,
    array_lens: &mut BTreeMap<String, usize>,
    float_vars: &mut std::collections::BTreeSet<String>,
    int_types: &mut BTreeMap<String, IntTypeInfo>,
    strict_profile: bool,
    ctx: &RefinementCtx,
    diagnostics: &mut Vec<Diagnostic>,
) {
    for stmt in stmts {
        match stmt {
            Stmt::Let {
                name,
                ty,
                init,
                span,
                ..
            } => {
                check_expr_precond_bounds(
                    init,
                    env,
                    array_lens,
                    float_vars,
                    int_types,
                    ctx,
                    diagnostics,
                );
                if matches!(init.as_ref(), Expr::FloatLit { .. })
                    || ty
                        .as_deref()
                        .is_some_and(|t| matches!(t.name.as_str(), "f64" | "f32"))
                {
                    float_vars.insert(name.clone());
                }
                if let Some(info) = ty
                    .as_deref()
                    .and_then(|t| int_type_info(&t.name))
                    .or_else(|| infer_int_type(init, int_types))
                {
                    int_types.insert(name.clone(), info);
                    if ty.as_deref().and_then(|t| int_type_info(&t.name)).is_some()
                        && !is_float_expr(init, float_vars)
                    {
                        check_int_interval_overflow(
                            eval_expr_interval_ctx(init, env, ctx),
                            eval_const_i128(init),
                            info,
                            &format!("initializer for `{name}`"),
                            *span,
                            diagnostics,
                        );
                    }
                }
                if let Expr::StructInit { fields, .. } = init.as_ref() {
                    for (fname, fexpr) in fields {
                        let fkey = format!("{name}.{fname}");
                        if let Some(fiv) = eval_expr_interval_ctx(fexpr, env, ctx) {
                            env.insert(fkey.clone(), fiv);
                        }
                        if let Expr::ArrayLit { elements, .. } = fexpr {
                            array_lens.insert(fkey.clone(), elements.len());
                            env.insert(
                                format!("__arr_len__{fkey}"),
                                Interval::point(elements.len() as f64),
                            );
                        }
                    }
                }
                if let Expr::ArrayLit { elements, .. } = init.as_ref() {
                    array_lens.insert(name.clone(), elements.len());
                    env.insert(
                        format!("__arr_len__{name}"),
                        Interval::point(elements.len() as f64),
                    );
                    if let Some(Expr::ArrayLit {
                        elements: inner_cols,
                        ..
                    }) = elements.first()
                    {
                        if !elements.is_empty() && !inner_cols.is_empty() {
                            env.insert(
                                format!("__grid_r__{name}"),
                                Interval::point(elements.len() as f64),
                            );
                            env.insert(
                                format!("__grid_c__{name}"),
                                Interval::point(inner_cols.len() as f64),
                            );
                        }
                    }
                } else if let Expr::EnumArrayLit { entries, .. } = init.as_ref() {
                    array_lens.insert(name.clone(), entries.len());
                    env.insert(
                        format!("__arr_len__{name}"),
                        Interval::point(entries.len() as f64),
                    );
                } else if let Expr::StringLit { value, .. } = init.as_ref() {
                    env.insert(
                        format!("__arr_len__{name}"),
                        Interval::point(value.len() as f64),
                    );
                } else if let Expr::Slice {
                    start,
                    end,
                    inclusive,
                    ..
                } = init.as_ref()
                {
                    if let (Some(s_iv), Some(e_iv)) = (
                        eval_expr_interval_ctx(start, env, ctx),
                        eval_expr_interval_ctx(end, env, ctx),
                    ) {
                        let e_eff = if *inclusive {
                            e_iv.add(Interval::point(1.0))
                        } else {
                            e_iv
                        };
                        let len_iv = e_eff.sub(s_iv);
                        env.insert(format!("__arr_len__{name}"), len_iv);
                        if (len_iv.lo - len_iv.hi).abs() < 1e-9 && len_iv.lo >= 0.0 {
                            array_lens.insert(name.clone(), len_iv.lo.round() as usize);
                        }
                    }
                } else if let Some(iv) = eval_expr_interval_ctx(init, env, ctx) {
                    env.insert(name.clone(), iv);
                }
                // Track `BoundedVec[T, Cap]` capacity & exact length, and `Grid[T, Rows, Cols]` dimensions
                let mut bvec_cap_init: Option<(usize, usize)> = None;
                if let Expr::Call {
                    callee,
                    type_args,
                    args,
                    ..
                } = init.as_ref()
                {
                    if let Expr::Path { segments, .. } = callee.as_ref() {
                        if segments.len() == 1
                            && segments[0] == "BoundedVec"
                            && type_args.len() == 2
                        {
                            if let Some(c) = ctx.eval_type_arg_const(&type_args[1]) {
                                if c >= 1 {
                                    let ilen = match args.first().map(|a| &a.expr) {
                                        Some(Expr::ArrayLit { elements, .. }) => elements.len(),
                                        _ => 0,
                                    };
                                    bvec_cap_init = Some((c as usize, ilen));
                                }
                            }
                        } else if segments.len() == 1
                            && matches!(segments[0].as_str(), "Grid" | "Matrix")
                            && type_args.len() == 3
                        {
                            if let (Some(r), Some(c)) = (
                                ctx.eval_type_arg_const(&type_args[1]),
                                ctx.eval_type_arg_const(&type_args[2]),
                            ) {
                                if r >= 1 && c >= 1 {
                                    env.insert(
                                        format!("__grid_r__{name}"),
                                        Interval::point(r as f64),
                                    );
                                    env.insert(
                                        format!("__grid_c__{name}"),
                                        Interval::point(c as f64),
                                    );
                                    env.insert(
                                        format!("__arr_len__{name}"),
                                        Interval::point((r * c) as f64),
                                    );
                                }
                            }
                        }
                    }
                }
                if bvec_cap_init.is_none() {
                    if let Some(t) = ty.as_deref() {
                        if let Some(c) = ctx.extract_bvec_cap(t) {
                            bvec_cap_init = Some((c, 0));
                        }
                        if let Some((r, c)) = ctx.extract_grid_dims(t) {
                            env.insert(format!("__grid_r__{name}"), Interval::point(r as f64));
                            env.insert(format!("__grid_c__{name}"), Interval::point(c as f64));
                            env.insert(
                                format!("__arr_len__{name}"),
                                Interval::point((r * c) as f64),
                            );
                        }
                    }
                }
                if let Some((cap, ilen)) = bvec_cap_init {
                    env.insert(format!("__bvec_cap__{name}"), Interval::point(cap as f64));
                    env.insert(format!("__bvec_len__{name}"), Interval::point(ilen as f64));
                }
                // Decrement BoundedVec length on `let x := v.pop()`
                if let Expr::MethodCall {
                    receiver,
                    method,
                    args,
                    ..
                } = init.as_ref()
                {
                    if method == "pop" && args.is_empty() {
                        if let Expr::Path { segments, .. } = receiver.as_ref() {
                            if segments.len() == 1 {
                                let lkey = format!("__bvec_len__{}", segments[0]);
                                if let Some(cur) = env.get(&lkey).copied() {
                                    env.insert(
                                        lkey,
                                        Interval {
                                            lo: (cur.lo - 1.0).max(0.0),
                                            hi: (cur.hi - 1.0).max(0.0),
                                        },
                                    );
                                }
                            }
                        }
                    }
                }
                if let Some(emax) = ty
                    .as_deref()
                    .and_then(|t| {
                        if t.name == "Fin" && t.args.len() == 1 {
                            ctx.eval_type_arg_const(&t.args[0])
                                .filter(|&n| n >= 1)
                                .map(|n| (n - 1) as f64)
                        } else {
                            ctx.unit_enums
                                .get(&t.name)
                                .filter(|vs| !vs.is_empty())
                                .map(|vs| (vs.len() - 1) as f64)
                        }
                    })
                    .or_else(|| infer_expr_unit_enum_max(init, env, ctx))
                {
                    env.insert(format!("__enum_max__{name}"), Interval::point(emax));
                }
                widen_expr_inout_mutations(init, env, ctx);
            }
            Stmt::Assign {
                target,
                op,
                value,
                span,
                ..
            } => {
                check_expr_precond_bounds(
                    value,
                    env,
                    array_lens,
                    float_vars,
                    int_types,
                    ctx,
                    diagnostics,
                );
                let is_flt = float_vars.contains(target) || is_float_expr(value, float_vars);
                clear_rel_bounds_for(env, target);
                let rhs_iv = eval_expr_interval_ctx(value, env, ctx);
                if *op == AssignOp::DivAssign && !is_flt {
                    if let Some(iv) = rhs_iv {
                        if iv.lo == 0.0 && iv.hi == 0.0 {
                            diagnostics.push(Diagnostic::error(
                                "E0509",
                                "SPARK AoRTE violation: integer division by zero in `/=` is statically guaranteed (divisor interval [0, 0])",
                                *span,
                            ));
                        }
                    }
                }
                if matches!(op, AssignOp::ShlAssign | AssignOp::ShrAssign) && !is_flt {
                    let bits = int_types.get(target).map(|i| i.bits).unwrap_or(64);
                    if let Some(iv) = rhs_iv {
                        if iv.hi < 0.0 || iv.lo >= (bits as f64) {
                            diagnostics.push(Diagnostic::error(
                                "E0511",
                                format!(
                                    "SPARK AoRTE shift overflow: shift count interval [{}, {}] is outside valid range [0, {bits}) for {bits}-bit integer",
                                    iv.lo, iv.hi
                                ),
                                *span,
                            ));
                        }
                    }
                }
                if let Some(rhs) = rhs_iv {
                    let cur = env.get(target).copied().unwrap_or_else(Interval::top);
                    let next = match op {
                        AssignOp::Assign => rhs,
                        AssignOp::AddAssign => cur.add(rhs),
                        AssignOp::SubAssign => cur.sub(rhs),
                        AssignOp::MulAssign => cur.mul(rhs),
                        AssignOp::DivAssign => cur.div(rhs),
                        _ => Interval::top(),
                    };
                    if !is_flt {
                        if let Some(&info) = int_types.get(target) {
                            let exact = if *op == AssignOp::Assign {
                                eval_const_i128(value)
                            } else {
                                None
                            };
                            check_int_interval_overflow(
                                Some(next),
                                exact,
                                info,
                                &format!("assignment to `{target}`"),
                                *span,
                                diagnostics,
                            );
                        }
                    }
                    env.insert(target.clone(), next);
                }
            }
            Stmt::IndexAssign {
                target,
                index,
                value,
                span,
                ..
            } => {
                check_expr_precond_bounds(
                    index,
                    env,
                    array_lens,
                    float_vars,
                    int_types,
                    ctx,
                    diagnostics,
                );
                check_expr_precond_bounds(
                    value,
                    env,
                    array_lens,
                    float_vars,
                    int_types,
                    ctx,
                    diagnostics,
                );
                check_array_bounds(target, index, *span, env, array_lens, ctx, diagnostics);
            }
            Stmt::MultiIndexAssign {
                target,
                indices,
                value,
                span,
                ..
            } => {
                for idx in indices {
                    check_expr_precond_bounds(
                        idx,
                        env,
                        array_lens,
                        float_vars,
                        int_types,
                        ctx,
                        diagnostics,
                    );
                }
                check_expr_precond_bounds(
                    value,
                    env,
                    array_lens,
                    float_vars,
                    int_types,
                    ctx,
                    diagnostics,
                );
                check_grid_bounds(target, indices, *span, env, ctx, diagnostics);
            }
            Stmt::DynamicFieldAssign { value, .. } => {
                check_expr_precond_bounds(
                    value,
                    env,
                    array_lens,
                    float_vars,
                    int_types,
                    ctx,
                    diagnostics,
                );
            }
            Stmt::Expr { expr: v, span } => {
                check_expr_precond_bounds(
                    v,
                    env,
                    array_lens,
                    float_vars,
                    int_types,
                    ctx,
                    diagnostics,
                );
                if let Expr::MethodCall {
                    receiver,
                    method,
                    args,
                    ..
                } = v.as_ref()
                {
                    if let Expr::Path { segments, .. } = receiver.as_ref() {
                        if segments.len() == 1 {
                            let bname = &segments[0];
                            let ckey = format!("__bvec_cap__{bname}");
                            let lkey = format!("__bvec_len__{bname}");
                            if let Some(cap_iv) = env.get(&ckey).copied() {
                                let cur = env.get(&lkey).copied().unwrap_or(Interval {
                                    lo: 0.0,
                                    hi: cap_iv.hi,
                                });
                                if method == "push" && args.len() == 1 {
                                    if cur.hi >= cap_iv.hi {
                                        diagnostics.push(Diagnostic::error(
                                            "E0522",
                                            format!(
                                                "static `BoundedVec` capacity overflow: `{bname}.push(...)` on capacity `{}` with length interval [{}, {}]",
                                                cap_iv.hi as usize, cur.lo, cur.hi
                                            ),
                                            *span,
                                        ));
                                    }
                                    env.insert(
                                        lkey,
                                        Interval {
                                            lo: (cur.lo + 1.0).min(cap_iv.hi),
                                            hi: (cur.hi + 1.0).min(cap_iv.hi),
                                        },
                                    );
                                } else if method == "pop" && args.is_empty() {
                                    env.insert(
                                        lkey,
                                        Interval {
                                            lo: (cur.lo - 1.0).max(0.0),
                                            hi: (cur.hi - 1.0).max(0.0),
                                        },
                                    );
                                } else if method == "clear" && args.is_empty() {
                                    env.insert(lkey, Interval::point(0.0));
                                }
                            }
                        }
                    }
                }
                widen_expr_inout_mutations(v, env, ctx);
                if let Expr::Call { callee, args, .. } = v.as_ref() {
                    if let Expr::Path { segments, .. } = callee.as_ref() {
                        if segments.len() == 1
                            && matches!(segments[0].as_str(), "assert" | "ghost_assert")
                            && args.len() == 1
                        {
                            if check_interval_predicate(&args[0].expr, env) == Some(false) {
                                diagnostics.push(Diagnostic::error(
                                    "E0513",
                                    "SPARK static assertion violation: `assert(...)` is provably false under current interval state",
                                    *span,
                                ));
                            } else {
                                refine_interval_env(&args[0].expr, true, env);
                                refine_discrete_ordinal_env(
                                    &args[0].expr,
                                    true,
                                    env,
                                    int_types,
                                    ctx,
                                );
                            }
                        } else if segments.len() == 1
                            && segments[0] == "unreachable"
                            && args.is_empty()
                        {
                            let proven_impossible = env.values().any(|iv| iv.lo > iv.hi);
                            if !proven_impossible {
                                diagnostics.push(Diagnostic::error(
                                    "E0517",
                                    "proven `unreachable()` failed: SMT prover could not prove this path impossible under current interval state",
                                    *span,
                                ));
                            }
                        }
                    }
                }
            }
            Stmt::Return { expr: Some(v), .. }
            | Stmt::Defer { expr: v, .. }
            | Stmt::ErrDefer { expr: v, .. }
            | Stmt::OkDefer { expr: v, .. } => {
                check_expr_precond_bounds(
                    v,
                    env,
                    array_lens,
                    float_vars,
                    int_types,
                    ctx,
                    diagnostics,
                );
            }
            Stmt::Guard {
                cond, else_body, ..
            } => {
                check_expr_precond_bounds(
                    cond,
                    env,
                    array_lens,
                    float_vars,
                    int_types,
                    ctx,
                    diagnostics,
                );
                let mut else_env = env.clone();
                refine_interval_env(cond, false, &mut else_env);
                refine_discrete_ordinal_env(cond, false, &mut else_env, int_types, ctx);
                check_stmts_precond_bounds(
                    else_body,
                    &mut else_env,
                    array_lens,
                    float_vars,
                    int_types,
                    strict_profile,
                    ctx,
                    diagnostics,
                );
                refine_interval_env(cond, true, env);
                refine_discrete_ordinal_env(cond, true, env, int_types, ctx);
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
                span,
                ..
            } => {
                let mut cur_env = env.clone();
                let mut cur_cond: &Expr = cond;
                let mut cur_then: &[Stmt] = then_body;
                let mut cur_else: &[Stmt] = else_body;
                let mut cur_span: Span = *span;
                loop {
                    check_expr_precond_bounds(
                        cur_cond,
                        &cur_env,
                        array_lens,
                        float_vars,
                        int_types,
                        ctx,
                        diagnostics,
                    );
                    let cond_pred = check_interval_predicate(cur_cond, &cur_env);
                    if strict_profile {
                        match cond_pred {
                            Some(true) if !cur_else.is_empty() => {
                                diagnostics.push(Diagnostic::error(
                                    "E0514",
                                    "SPARK certification dead-code violation: `else` branch is statically unreachable (condition is provably always true)",
                                    cur_span,
                                ));
                            }
                            Some(false) if !cur_then.is_empty() => {
                                diagnostics.push(Diagnostic::error(
                                    "E0514",
                                    "SPARK certification dead-code violation: `then` branch is statically unreachable (condition is provably always false)",
                                    cur_span,
                                ));
                            }
                            _ => {}
                        }
                    }
                    {
                        let mut tenv = cur_env.clone();
                        refine_interval_env(cur_cond, true, &mut tenv);
                        refine_discrete_ordinal_env(cur_cond, true, &mut tenv, int_types, ctx);
                        if cond_pred == Some(false) {
                            tenv.insert("__unreachable".to_string(), Interval { lo: 1.0, hi: 0.0 });
                        }
                        let mut tarr = array_lens.clone();
                        let mut tflt = float_vars.clone();
                        let mut tint = int_types.clone();
                        check_stmts_precond_bounds(
                            cur_then,
                            &mut tenv,
                            &mut tarr,
                            &mut tflt,
                            &mut tint,
                            strict_profile,
                            ctx,
                            diagnostics,
                        );
                    }
                    if cur_else.is_empty() {
                        break;
                    }
                    refine_interval_env(cur_cond, false, &mut cur_env);
                    refine_discrete_ordinal_env(cur_cond, false, &mut cur_env, int_types, ctx);
                    if cond_pred == Some(true) {
                        cur_env.insert("__unreachable".to_string(), Interval { lo: 1.0, hi: 0.0 });
                    }
                    if cur_else.len() == 1 {
                        if let Stmt::If {
                            cond: ec,
                            then_body: et,
                            else_body: ee,
                            span: es,
                        } = &cur_else[0]
                        {
                            cur_cond = ec;
                            cur_then = et;
                            cur_else = ee;
                            cur_span = *es;
                            continue;
                        }
                    }
                    let mut earr = array_lens.clone();
                    let mut eflt = float_vars.clone();
                    let mut eint = int_types.clone();
                    check_stmts_precond_bounds(
                        cur_else,
                        &mut cur_env,
                        &mut earr,
                        &mut eflt,
                        &mut eint,
                        strict_profile,
                        ctx,
                        diagnostics,
                    );
                    break;
                }
            }
            Stmt::While {
                cond,
                invariant,
                body,
                ..
            } => {
                let mut wenv = env.clone();
                widen_loop_mutated(body, &mut wenv);
                if let Some(inv) = invariant {
                    refine_interval_env(inv, true, &mut wenv);
                }
                check_expr_precond_bounds(
                    cond,
                    &wenv,
                    array_lens,
                    float_vars,
                    int_types,
                    ctx,
                    diagnostics,
                );
                refine_interval_env(cond, true, &mut wenv);
                let mut warr = array_lens.clone();
                let mut wflt = float_vars.clone();
                let mut wint = int_types.clone();
                check_stmts_precond_bounds(
                    body,
                    &mut wenv,
                    &mut warr,
                    &mut wflt,
                    &mut wint,
                    strict_profile,
                    ctx,
                    diagnostics,
                );
                widen_loop_mutated(body, env);
                if let Some(inv) = invariant {
                    refine_interval_env(inv, true, env);
                }
                refine_interval_env(cond, false, env);
            }
            Stmt::ForRange {
                var,
                start,
                end,
                inclusive,
                body,
                ..
            } => {
                check_expr_precond_bounds(
                    start,
                    env,
                    array_lens,
                    float_vars,
                    int_types,
                    ctx,
                    diagnostics,
                );
                check_expr_precond_bounds(
                    end,
                    env,
                    array_lens,
                    float_vars,
                    int_types,
                    ctx,
                    diagnostics,
                );
                let mut fenv = env.clone();
                widen_loop_mutated(body, &mut fenv);
                if let (Some(s_iv), Some(e_iv)) = (
                    eval_expr_interval_ctx(start, env, ctx),
                    eval_expr_interval_ctx(end, env, ctx),
                ) {
                    let hi = if *inclusive { e_iv.hi } else { e_iv.hi - 1.0 };
                    if s_iv.lo <= hi {
                        fenv.insert(var.clone(), Interval { lo: s_iv.lo, hi });
                    }
                }
                let mut farr = array_lens.clone();
                let mut fflt = float_vars.clone();
                let mut fint = int_types.clone();
                check_stmts_precond_bounds(
                    body,
                    &mut fenv,
                    &mut farr,
                    &mut fflt,
                    &mut fint,
                    strict_profile,
                    ctx,
                    diagnostics,
                );
                widen_loop_mutated(body, env);
            }
            Stmt::ForIn { iter, body, .. } => {
                check_expr_precond_bounds(
                    iter,
                    env,
                    array_lens,
                    float_vars,
                    int_types,
                    ctx,
                    diagnostics,
                );
                let mut fenv = env.clone();
                widen_loop_mutated(body, &mut fenv);
                let mut farr = array_lens.clone();
                let mut fflt = float_vars.clone();
                let mut fint = int_types.clone();
                check_stmts_precond_bounds(
                    body,
                    &mut fenv,
                    &mut farr,
                    &mut fflt,
                    &mut fint,
                    strict_profile,
                    ctx,
                    diagnostics,
                );
                widen_loop_mutated(body, env);
            }
            Stmt::Match {
                scrutinee, arms, ..
            } => {
                check_expr_precond_bounds(
                    scrutinee,
                    env,
                    array_lens,
                    float_vars,
                    int_types,
                    ctx,
                    diagnostics,
                );
                for arm in arms {
                    let mut aenv = env.clone();
                    let mut aarr = array_lens.clone();
                    let mut aflt = float_vars.clone();
                    let mut aint = int_types.clone();
                    check_stmts_precond_bounds(
                        &arm.body,
                        &mut aenv,
                        &mut aarr,
                        &mut aflt,
                        &mut aint,
                        strict_profile,
                        ctx,
                        diagnostics,
                    );
                }
            }
            _ => {}
        }
    }
}

fn widen_expr_inout_mutations(
    expr: &Expr,
    env: &mut BTreeMap<String, Interval>,
    ctx: &RefinementCtx,
) {
    match expr {
        Expr::Call { args, .. } => {
            for a in args {
                widen_expr_inout_mutations(&a.expr, env, ctx);
                if a.mode == ArgMode::Inout {
                    if let Expr::Path { segments, .. } = &a.expr {
                        if !segments.is_empty() {
                            env.insert(segments[0].clone(), Interval::top());
                        }
                    }
                }
            }
        }
        Expr::MethodCall {
            receiver,
            method,
            args,
            ..
        } => {
            widen_expr_inout_mutations(receiver, env, ctx);
            if ctx.inout_first_methods.contains(method)
                || matches!(method.as_str(), "arena_push" | "arena_set" | "arena_reset")
            {
                if let Expr::Path { segments, .. } = receiver.as_ref() {
                    if !segments.is_empty() {
                        env.insert(segments[0].clone(), Interval::top());
                    }
                }
            }
            for a in args {
                widen_expr_inout_mutations(&a.expr, env, ctx);
                if a.mode == ArgMode::Inout {
                    if let Expr::Path { segments, .. } = &a.expr {
                        if !segments.is_empty() {
                            env.insert(segments[0].clone(), Interval::top());
                        }
                    }
                }
            }
        }
        Expr::Binary { lhs, rhs, .. } => {
            widen_expr_inout_mutations(lhs, env, ctx);
            widen_expr_inout_mutations(rhs, env, ctx);
        }
        Expr::UnaryNeg { inner, .. } | Expr::UnaryNot { inner, .. } | Expr::Try { inner, .. } => {
            widen_expr_inout_mutations(inner, env, ctx)
        }
        Expr::IfExpr {
            cond,
            then_expr,
            else_expr,
            ..
        } => {
            widen_expr_inout_mutations(cond, env, ctx);
            widen_expr_inout_mutations(then_expr, env, ctx);
            widen_expr_inout_mutations(else_expr, env, ctx);
        }
        Expr::Slice {
            receiver,
            start,
            end,
            ..
        } => {
            widen_expr_inout_mutations(receiver, env, ctx);
            widen_expr_inout_mutations(start, env, ctx);
            widen_expr_inout_mutations(end, env, ctx);
        }
        Expr::MultiIndex {
            receiver, indices, ..
        } => {
            widen_expr_inout_mutations(receiver, env, ctx);
            for idx in indices {
                widen_expr_inout_mutations(idx, env, ctx);
            }
        }
        Expr::DynamicField { receiver, .. } => {
            widen_expr_inout_mutations(receiver, env, ctx);
        }
        _ => {}
    }
}

fn widen_loop_mutated(stmts: &[Stmt], env: &mut BTreeMap<String, Interval>) {
    let top = Interval {
        lo: f64::NEG_INFINITY,
        hi: f64::INFINITY,
    };
    for s in stmts {
        match s {
            Stmt::Assign { target, .. } => {
                clear_rel_bounds_for(env, target);
                env.insert(target.clone(), top);
            }
            Stmt::Expr { expr, .. } => match expr.as_ref() {
                Expr::Call { args, .. } => {
                    for a in args {
                        if a.mode == ArgMode::Inout {
                            if let Expr::Path { segments, .. } = &a.expr {
                                if !segments.is_empty() {
                                    env.insert(segments[0].clone(), top);
                                }
                            }
                        }
                    }
                }
                Expr::MethodCall {
                    receiver,
                    method,
                    args,
                    ..
                } => {
                    if let Expr::Path { segments, .. } = receiver.as_ref() {
                        if !segments.is_empty() {
                            env.insert(segments[0].clone(), top);
                            if matches!(method.as_str(), "push" | "pop" | "clear") {
                                if let Some(cap_iv) =
                                    env.get(&format!("__bvec_cap__{}", segments[0])).copied()
                                {
                                    env.insert(
                                        format!("__bvec_len__{}", segments[0]),
                                        Interval {
                                            lo: 0.0,
                                            hi: cap_iv.hi,
                                        },
                                    );
                                }
                            }
                        }
                    }
                    for a in args {
                        if a.mode == ArgMode::Inout {
                            if let Expr::Path { segments, .. } = &a.expr {
                                if !segments.is_empty() {
                                    env.insert(segments[0].clone(), top);
                                }
                            }
                        }
                    }
                }
                _ => {}
            },
            Stmt::If {
                then_body,
                else_body,
                ..
            } => {
                widen_loop_mutated(then_body, env);
                widen_loop_mutated(else_body, env);
            }
            Stmt::While { body, .. } | Stmt::ForRange { body, .. } | Stmt::ForIn { body, .. } => {
                widen_loop_mutated(body, env);
            }
            Stmt::Match { arms, .. } => {
                for a in arms {
                    widen_loop_mutated(&a.body, env);
                }
            }
            _ => {}
        }
    }
}

fn check_array_bounds(
    arr_name: &str,
    index: &Expr,
    span: Span,
    env: &BTreeMap<String, Interval>,
    array_lens: &BTreeMap<String, usize>,
    ctx: &RefinementCtx,
    diagnostics: &mut Vec<Diagnostic>,
) {
    let strict_total = env.contains_key("__in_total_fn");
    let Some(iv) = eval_expr_interval_ctx(index, env, ctx) else {
        return;
    };
    if let Some(&len) = array_lens.get(arr_name) {
        let len_f = len as f64;
        if iv.hi < 0.0 || iv.lo >= len_f {
            diagnostics.push(Diagnostic::error(
                "E0508",
                format!(
                    "static array bounds violation: `{arr_name}` has length {len}, but index interval [{}, {}] is out of bounds",
                    iv.lo, iv.hi
                ),
                span,
            ));
        } else if strict_total && (iv.lo < 0.0 || iv.hi >= len_f) {
            let sp = index.span();
            let goal = Expr::Binary {
                op: BinOp::And,
                lhs: Box::new(Expr::Binary {
                    op: BinOp::GtEq,
                    lhs: Box::new(index.clone()),
                    rhs: Box::new(Expr::IntLit {
                        value: 0,
                        unit: None,
                        span: sp,
                    }),
                    span: sp,
                }),
                rhs: Box::new(Expr::Binary {
                    op: BinOp::Lt,
                    lhs: Box::new(index.clone()),
                    rhs: Box::new(Expr::IntLit {
                        value: len as i64,
                        unit: None,
                        span: sp,
                    }),
                    span: sp,
                }),
                span: sp,
            };
            if !omega_proves_from_rel_env(&goal, env) {
                diagnostics.push(Diagnostic::error(
                    "E0508",
                    format!(
                        "`@total` bounds proof required: `{arr_name}` has length {len}, but index interval [{}, {}] is not statically proven within `0..{len}`",
                        iv.lo, iv.hi
                    ),
                    span,
                ));
            }
        }
        return;
    }
    if let Some(len_iv) = env
        .get(&format!("__bvec_len__{arr_name}"))
        .or_else(|| env.get(&format!("__arr_len__{arr_name}")))
        .copied()
    {
        if len_iv.hi.is_finite() && (iv.hi < 0.0 || iv.lo >= len_iv.hi) {
            diagnostics.push(Diagnostic::error(
                "E0508",
                format!(
                    "static bounds violation: `{arr_name}` has length interval [{}, {}], but index interval [{}, {}] is out of bounds",
                    len_iv.lo, len_iv.hi, iv.lo, iv.hi
                ),
                span,
            ));
        } else if strict_total && (!len_iv.lo.is_finite() || iv.lo < 0.0 || iv.hi >= len_iv.lo) {
            let sp = index.span();
            let arr_segs: Vec<String> = arr_name.split('.').map(str::to_string).collect();
            let goal = Expr::Binary {
                op: BinOp::And,
                lhs: Box::new(Expr::Binary {
                    op: BinOp::GtEq,
                    lhs: Box::new(index.clone()),
                    rhs: Box::new(Expr::IntLit {
                        value: 0,
                        unit: None,
                        span: sp,
                    }),
                    span: sp,
                }),
                rhs: Box::new(Expr::Binary {
                    op: BinOp::Lt,
                    lhs: Box::new(index.clone()),
                    rhs: Box::new(Expr::Call {
                        callee: Box::new(Expr::Path {
                            segments: vec!["len".to_string()],
                            span: sp,
                        }),
                        type_args: Vec::new(),
                        args: vec![CallArg {
                            label: None,
                            mode: ArgMode::Let,
                            expr: Expr::Path {
                                segments: arr_segs,
                                span: sp,
                            },
                            span: sp,
                        }],
                        span: sp,
                    }),
                    span: sp,
                }),
                span: sp,
            };
            if !omega_proves_from_rel_env(&goal, env) {
                diagnostics.push(Diagnostic::error(
                    "E0508",
                    format!(
                        "`@total` bounds proof required: `{arr_name}` has length interval [{}, {}], and index interval [{}, {}] is not statically proven in bounds",
                        len_iv.lo, len_iv.hi, iv.lo, iv.hi
                    ),
                    span,
                ));
            }
        }
    }
}

fn check_grid_bounds(
    grid_name: &str,
    indices: &[Expr],
    span: Span,
    env: &BTreeMap<String, Interval>,
    ctx: &RefinementCtx,
    diagnostics: &mut Vec<Diagnostic>,
) {
    if indices.len() != 2 {
        return;
    }
    let (Some(r_lim), Some(c_lim)) = (
        env.get(&format!("__grid_r__{grid_name}")).copied(),
        env.get(&format!("__grid_c__{grid_name}")).copied(),
    ) else {
        return;
    };
    if let Some(r_iv) = eval_expr_interval_ctx(&indices[0], env, ctx) {
        if r_lim.hi.is_finite() && (r_iv.hi < 0.0 || r_iv.lo >= r_lim.hi) {
            diagnostics.push(Diagnostic::error(
                "E0508",
                format!(
                    "static 2D grid row bounds violation: `{grid_name}` has {} rows, but row index interval [{}, {}] is out of bounds",
                    r_lim.hi as usize, r_iv.lo, r_iv.hi
                ),
                span,
            ));
            return;
        }
    }
    if let Some(c_iv) = eval_expr_interval_ctx(&indices[1], env, ctx) {
        if c_lim.hi.is_finite() && (c_iv.hi < 0.0 || c_iv.lo >= c_lim.hi) {
            diagnostics.push(Diagnostic::error(
                "E0508",
                format!(
                    "static 2D grid column bounds violation: `{grid_name}` has {} cols, but column index interval [{}, {}] is out of bounds",
                    c_lim.hi as usize, c_iv.lo, c_iv.hi
                ),
                span,
            ));
        }
    }
}

fn is_float_expr(expr: &Expr, float_vars: &std::collections::BTreeSet<String>) -> bool {
    match expr {
        Expr::FloatLit { .. } => true,
        Expr::Path { segments, .. } => segments.len() == 1 && float_vars.contains(&segments[0]),
        _ => false,
    }
}

fn check_expr_precond_bounds(
    expr: &Expr,
    env: &BTreeMap<String, Interval>,
    array_lens: &BTreeMap<String, usize>,
    float_vars: &std::collections::BTreeSet<String>,
    int_types: &BTreeMap<String, IntTypeInfo>,
    ctx: &RefinementCtx,
    diagnostics: &mut Vec<Diagnostic>,
) {
    match expr {
        Expr::Call {
            callee, args, span, ..
        } => {
            for a in args {
                check_expr_precond_bounds(
                    &a.expr,
                    env,
                    array_lens,
                    float_vars,
                    int_types,
                    ctx,
                    diagnostics,
                );
            }
            if let Expr::Path { segments, .. } = callee.as_ref() {
                if segments.len() == 1 {
                    let fname = &segments[0];
                    if matches!(fname.as_str(), "succ" | "pred") && args.len() == 1 {
                        check_ordinal_succ_pred_bounds(
                            fname,
                            &args[0].expr,
                            *span,
                            env,
                            int_types,
                            ctx,
                            diagnostics,
                        );
                    }
                    if let Some((pnames, reqs)) = ctx.fn_requires.get(fname) {
                        let mut cenv: BTreeMap<String, Interval> = BTreeMap::new();
                        for (k, &v) in &ctx.const_vals {
                            cenv.insert(k.clone(), Interval::point(v));
                        }
                        for (ek, &ev) in env.iter() {
                            if ek.starts_with("__rel__")
                                || ek.starts_with("__arr_len__")
                                || ek.starts_with("__bvec_len__")
                                || !ek.starts_with("__")
                            {
                                cenv.insert(ek.clone(), ev);
                            }
                        }
                        let mut bound_any = false;
                        for (i, a) in args.iter().enumerate() {
                            let target_name = if let Some(lbl) = &a.label {
                                Some(lbl.as_str())
                            } else {
                                pnames.get(i).map(|s| s.as_str())
                            };
                            if let Some(pname) = target_name {
                                if let Some(iv) = eval_expr_interval_ctx(&a.expr, env, ctx) {
                                    cenv.insert(pname.to_string(), iv);
                                    bound_any = true;
                                }
                                if let Expr::Slice {
                                    start,
                                    end,
                                    inclusive,
                                    ..
                                } = &a.expr
                                {
                                    if let (Some(s_iv), Some(e_iv)) = (
                                        eval_expr_interval_ctx(start, env, ctx),
                                        eval_expr_interval_ctx(end, env, ctx),
                                    ) {
                                        let e_eff = if *inclusive {
                                            e_iv.add(Interval::point(1.0))
                                        } else {
                                            e_iv
                                        };
                                        cenv.insert(format!("__arr_len__{pname}"), e_eff.sub(s_iv));
                                        bound_any = true;
                                    }
                                }
                                if let Some(ak) = extract_rel_var_key(&a.expr) {
                                    insert_rel_diff_bound(&mut cenv, pname, &ak, 0);
                                    insert_rel_diff_bound(&mut cenv, &ak, pname, 0);
                                    insert_rel_diff_bound(
                                        &mut cenv,
                                        &format!("$len:{pname}"),
                                        &format!("$len:{ak}"),
                                        0,
                                    );
                                    insert_rel_diff_bound(
                                        &mut cenv,
                                        &format!("$len:{ak}"),
                                        &format!("$len:{pname}"),
                                        0,
                                    );
                                    let prefix = format!("{ak}.");
                                    for (ek, &ev) in env.iter() {
                                        if let Some(field_rest) = ek.strip_prefix(&prefix) {
                                            let pf = format!("{pname}.{field_rest}");
                                            cenv.insert(pf.clone(), ev);
                                            insert_rel_diff_bound(&mut cenv, &pf, ek, 0);
                                            insert_rel_diff_bound(&mut cenv, ek, &pf, 0);
                                        }
                                    }
                                    if let Some(&alen) = array_lens.get(&ak) {
                                        cenv.insert(
                                            format!("__arr_len__{pname}"),
                                            Interval::point(alen as f64),
                                        );
                                    }
                                    for meta in ["__arr_len__", "__bvec_len__", "__bvec_cap__"] {
                                        let mprefix = format!("{meta}{ak}");
                                        for (ek, &ev) in env.iter() {
                                            if ek == &mprefix {
                                                cenv.insert(format!("{meta}{pname}"), ev);
                                            } else if let Some(frest) =
                                                ek.strip_prefix(&format!("{mprefix}."))
                                            {
                                                cenv.insert(format!("{meta}{pname}.{frest}"), ev);
                                            }
                                        }
                                    }
                                    bound_any = true;
                                }
                            }
                        }
                        let callee_is_total = ctx.total_fns.contains(fname);
                        if bound_any || callee_is_total {
                            for req in reqs {
                                let verdict = check_interval_predicate(req, &cenv);
                                if verdict == Some(false) {
                                    diagnostics.push(Diagnostic::error(
                                        "E0507",
                                        format!(
                                            "inter-procedural precondition violation: call to `{fname}` statically violates its `requires` contract"
                                        ),
                                        *span,
                                    ));
                                } else if callee_is_total && verdict != Some(true) {
                                    diagnostics.push(Diagnostic::error(
                                        "E0507",
                                        format!(
                                            "call to `@total` function `{fname}` does not statically prove its `requires` contract"
                                        ),
                                        *span,
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }
        Expr::MethodCall {
            receiver,
            method,
            args,
            span,
        } => {
            check_expr_precond_bounds(
                receiver,
                env,
                array_lens,
                float_vars,
                int_types,
                ctx,
                diagnostics,
            );
            for a in args {
                check_expr_precond_bounds(
                    &a.expr,
                    env,
                    array_lens,
                    float_vars,
                    int_types,
                    ctx,
                    diagnostics,
                );
            }
            if method == "pop" && args.is_empty() {
                if let Expr::Path { segments, .. } = receiver.as_ref() {
                    if segments.len() == 1 {
                        let bname = &segments[0];
                        if env.contains_key(&format!("__bvec_cap__{bname}")) {
                            let cur = env
                                .get(&format!("__bvec_len__{bname}"))
                                .copied()
                                .unwrap_or(Interval::point(0.0));
                            if cur.lo < 1.0 {
                                diagnostics.push(Diagnostic::error(
                                    "E0522",
                                    format!(
                                        "static `BoundedVec` underflow: `{bname}.pop()` is not statically proven non-empty (length interval [{}, {}])",
                                        cur.lo, cur.hi
                                    ),
                                    *span,
                                ));
                            }
                        }
                    }
                }
            }
            let mut handled_builtin_at = false;
            if method == "at" {
                if let Expr::Path { segments, .. } = receiver.as_ref() {
                    if !segments.is_empty() && segments.len() <= 2 {
                        let key = segments.join(".");
                        let is_builtin_seq = array_lens.contains_key(&key)
                            || env.contains_key(&format!("__arr_len__{key}"))
                            || env.contains_key(&format!("__bvec_cap__{key}"))
                            || env.contains_key(&format!("__grid_r__{key}"));
                        if is_builtin_seq {
                            handled_builtin_at = true;
                            if args.len() == 1 {
                                let mut strict_env = env.clone();
                                strict_env
                                    .insert("__in_total_fn".to_string(), Interval::point(1.0));
                                check_array_bounds(
                                    &key,
                                    &args[0].expr,
                                    *span,
                                    &strict_env,
                                    array_lens,
                                    ctx,
                                    diagnostics,
                                );
                            } else if args.len() == 2 {
                                let idx_exprs = vec![args[0].expr.clone(), args[1].expr.clone()];
                                check_grid_bounds(&key, &idx_exprs, *span, env, ctx, diagnostics);
                            }
                        }
                    }
                } else if matches!(
                    receiver.as_ref(),
                    Expr::Slice { .. } | Expr::ArrayLit { .. }
                ) {
                    handled_builtin_at = true;
                }
            }
            if !handled_builtin_at {
                if let Some((pnames, reqs)) = ctx.fn_requires.get(method) {
                    let mut cenv: BTreeMap<String, Interval> = BTreeMap::new();
                    for (k, &v) in &ctx.const_vals {
                        cenv.insert(k.clone(), Interval::point(v));
                    }
                    for (ek, &ev) in env.iter() {
                        if ek.starts_with("__rel__")
                            || ek.starts_with("__arr_len__")
                            || ek.starts_with("__bvec_len__")
                            || !ek.starts_with("__")
                        {
                            cenv.insert(ek.clone(), ev);
                        }
                    }
                    for (ename, variants) in &ctx.unit_enums {
                        for (idx, vname) in variants.iter().enumerate() {
                            cenv.insert(format!("{ename}.{vname}"), Interval::point(idx as f64));
                        }
                    }
                    let mut bound_any = false;
                    if let Some(self_name) = pnames.first() {
                        if let Some(iv) = eval_expr_interval_ctx(receiver, env, ctx) {
                            cenv.insert(self_name.clone(), iv);
                            bound_any = true;
                        }
                        if let Expr::Path { segments, .. } = receiver.as_ref() {
                            if !segments.is_empty() && segments.len() <= 2 {
                                let rkey = segments.join(".");
                                insert_rel_diff_bound(&mut cenv, self_name, &rkey, 0);
                                insert_rel_diff_bound(&mut cenv, &rkey, self_name, 0);
                                insert_rel_diff_bound(
                                    &mut cenv,
                                    &format!("$len:{self_name}"),
                                    &format!("$len:{rkey}"),
                                    0,
                                );
                                insert_rel_diff_bound(
                                    &mut cenv,
                                    &format!("$len:{rkey}"),
                                    &format!("$len:{self_name}"),
                                    0,
                                );
                                let prefix = format!("{rkey}.");
                                for (ek, &ev) in env.iter() {
                                    if let Some(field_rest) = ek.strip_prefix(&prefix) {
                                        let sf = format!("{self_name}.{field_rest}");
                                        cenv.insert(sf.clone(), ev);
                                        insert_rel_diff_bound(&mut cenv, &sf, ek, 0);
                                        insert_rel_diff_bound(&mut cenv, ek, &sf, 0);
                                        bound_any = true;
                                    }
                                }
                                if let Some(&alen) = array_lens.get(&rkey) {
                                    cenv.insert(
                                        format!("__arr_len__{self_name}"),
                                        Interval::point(alen as f64),
                                    );
                                    bound_any = true;
                                }
                                for meta in ["__arr_len__", "__bvec_len__", "__bvec_cap__"] {
                                    let mprefix = format!("{meta}{rkey}");
                                    for (ek, &ev) in env.iter() {
                                        if ek == &mprefix {
                                            cenv.insert(format!("{meta}{self_name}"), ev);
                                            bound_any = true;
                                        } else if let Some(frest) =
                                            ek.strip_prefix(&format!("{mprefix}."))
                                        {
                                            cenv.insert(format!("{meta}{self_name}.{frest}"), ev);
                                            bound_any = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    for (i, a) in args.iter().enumerate() {
                        let target_name = if let Some(lbl) = &a.label {
                            Some(lbl.as_str())
                        } else {
                            pnames.get(i + 1).map(|s| s.as_str())
                        };
                        if let Some(pname) = target_name {
                            if let Some(iv) = eval_expr_interval_ctx(&a.expr, env, ctx) {
                                cenv.insert(pname.to_string(), iv);
                                bound_any = true;
                            }
                            if let Some(ak) = extract_rel_var_key(&a.expr) {
                                insert_rel_diff_bound(&mut cenv, pname, &ak, 0);
                                insert_rel_diff_bound(&mut cenv, &ak, pname, 0);
                                bound_any = true;
                            }
                        }
                    }
                    let callee_is_total = ctx.total_fns.contains(method);
                    if bound_any || callee_is_total {
                        for req in reqs {
                            let verdict = check_interval_predicate(req, &cenv);
                            if verdict == Some(false) {
                                diagnostics.push(Diagnostic::error(
                                "E0507",
                                format!(
                                    "inter-procedural precondition violation: call to `{method}` statically violates its `requires` contract"
                                ),
                                *span,
                            ));
                            } else if callee_is_total && verdict != Some(true) {
                                diagnostics.push(Diagnostic::error(
                                "E0507",
                                format!(
                                    "call to `@total` method `{method}` does not statically prove its `requires` contract"
                                ),
                                *span,
                            ));
                            }
                        }
                    }
                }
            }
        }
        Expr::Index {
            receiver,
            index,
            span,
        } => {
            check_expr_precond_bounds(
                receiver,
                env,
                array_lens,
                float_vars,
                int_types,
                ctx,
                diagnostics,
            );
            check_expr_precond_bounds(
                index,
                env,
                array_lens,
                float_vars,
                int_types,
                ctx,
                diagnostics,
            );
            if let Expr::Path { segments, .. } = receiver.as_ref() {
                if !segments.is_empty() && segments.len() <= 2 {
                    check_array_bounds(
                        &segments.join("."),
                        index,
                        *span,
                        env,
                        array_lens,
                        ctx,
                        diagnostics,
                    );
                }
            }
        }
        Expr::Binary { op, lhs, rhs, span } => {
            check_expr_precond_bounds(
                lhs,
                env,
                array_lens,
                float_vars,
                int_types,
                ctx,
                diagnostics,
            );
            check_expr_precond_bounds(
                rhs,
                env,
                array_lens,
                float_vars,
                int_types,
                ctx,
                diagnostics,
            );
            let is_int = !is_float_expr(lhs, float_vars) && !is_float_expr(rhs, float_vars);
            if is_int {
                match op {
                    BinOp::Div | BinOp::Rem => {
                        if let Some(iv) = eval_expr_interval_ctx(rhs, env, ctx) {
                            if iv.lo == 0.0 && iv.hi == 0.0 {
                                diagnostics.push(Diagnostic::error(
                                    "E0509",
                                    "SPARK AoRTE violation: integer division/modulo by zero is statically guaranteed (divisor interval [0, 0])",
                                    *span,
                                ));
                            } else if iv.lo == -1.0 && iv.hi == -1.0 {
                                let info = infer_int_type(lhs, int_types)
                                    .or_else(|| infer_int_type(rhs, int_types))
                                    .or_else(|| int_type_info("i64"));
                                if let Some(info) = info {
                                    if info.min < 0 {
                                        let is_min_exact = eval_const_i128(lhs) == Some(info.min);
                                        let is_min_iv = info.bits < 64
                                            && eval_expr_interval_ctx(lhs, env, ctx).is_some_and(
                                                |l| {
                                                    l.lo == info.min as f64
                                                        && l.hi == info.min as f64
                                                },
                                            );
                                        if is_min_exact || is_min_iv {
                                            diagnostics.push(Diagnostic::error(
                                                "E0511",
                                                format!(
                                                    "SPARK AoRTE integer overflow: signed `{}` division `MIN / -1` overflows",
                                                    info.display_name()
                                                ),
                                                *span,
                                            ));
                                        }
                                    }
                                }
                            }
                        }
                    }
                    BinOp::Shl | BinOp::Shr => {
                        let bits = infer_int_type(lhs, int_types).map(|i| i.bits).unwrap_or(64);
                        if let Some(iv) = eval_expr_interval_ctx(rhs, env, ctx) {
                            if iv.hi < 0.0 || iv.lo >= (bits as f64) {
                                diagnostics.push(Diagnostic::error(
                                    "E0511",
                                    format!(
                                        "SPARK AoRTE shift overflow: shift count interval [{}, {}] is outside valid range [0, {bits}) for {bits}-bit integer",
                                        iv.lo, iv.hi
                                    ),
                                    *span,
                                ));
                            }
                        }
                    }
                    BinOp::Add | BinOp::Sub | BinOp::Mul => {
                        if let Some(info) = infer_int_type(lhs, int_types)
                            .or_else(|| infer_int_type(rhs, int_types))
                            .or_else(|| {
                                if eval_const_i128(lhs).is_some() && eval_const_i128(rhs).is_some()
                                {
                                    int_type_info("i64")
                                } else {
                                    None
                                }
                            })
                        {
                            let iv = eval_expr_interval_ctx(expr, env, ctx);
                            let exact = eval_const_i128(expr);
                            check_int_interval_overflow(
                                iv,
                                exact,
                                info,
                                "integer arithmetic expression",
                                *span,
                                diagnostics,
                            );
                        }
                    }
                    _ => {}
                }
            }
        }
        Expr::UnaryNeg { inner: e, span } => {
            check_expr_precond_bounds(e, env, array_lens, float_vars, int_types, ctx, diagnostics);
            if !is_float_expr(e, float_vars) {
                if let Some(info) = infer_int_type(e, int_types) {
                    if info.min < 0 {
                        let is_min_exact = eval_const_i128(e) == Some(info.min);
                        let is_min_iv = info.bits < 64
                            && eval_expr_interval_ctx(e, env, ctx).is_some_and(|l| {
                                l.lo == info.min as f64 && l.hi == info.min as f64
                            });
                        if is_min_exact || is_min_iv {
                            diagnostics.push(Diagnostic::error(
                                "E0511",
                                format!(
                                    "SPARK AoRTE integer overflow: negation of `{}` minimum value `{}` overflows",
                                    info.display_name(),
                                    info.min
                                ),
                                *span,
                            ));
                        }
                    } else if let Some(iv) = eval_expr_interval_ctx(e, env, ctx) {
                        if iv.lo > 0.0 {
                            diagnostics.push(Diagnostic::error(
                                "E0511",
                                format!(
                                    "SPARK AoRTE integer underflow: negation of positive unsigned `{}` value (interval [{}, {}])",
                                    info.display_name(),
                                    iv.lo,
                                    iv.hi
                                ),
                                *span,
                            ));
                        }
                    }
                }
            }
        }
        Expr::UnaryNot { inner: e, .. } => {
            check_expr_precond_bounds(e, env, array_lens, float_vars, int_types, ctx, diagnostics);
        }
        Expr::IfExpr {
            cond,
            then_expr,
            else_expr,
            ..
        } => {
            check_expr_precond_bounds(
                cond,
                env,
                array_lens,
                float_vars,
                int_types,
                ctx,
                diagnostics,
            );
            let mut tenv = env.clone();
            refine_interval_env(cond, true, &mut tenv);
            check_expr_precond_bounds(
                then_expr,
                &tenv,
                array_lens,
                float_vars,
                int_types,
                ctx,
                diagnostics,
            );
            let mut eenv = env.clone();
            refine_interval_env(cond, false, &mut eenv);
            check_expr_precond_bounds(
                else_expr,
                &eenv,
                array_lens,
                float_vars,
                int_types,
                ctx,
                diagnostics,
            );
        }
        Expr::ArrayLit { elements, .. } | Expr::Tuple { elements, .. } => {
            for e in elements {
                check_expr_precond_bounds(
                    e,
                    env,
                    array_lens,
                    float_vars,
                    int_types,
                    ctx,
                    diagnostics,
                );
            }
        }
        Expr::Slice {
            receiver,
            start,
            end,
            inclusive,
            span,
        } => {
            check_expr_precond_bounds(
                receiver,
                env,
                array_lens,
                float_vars,
                int_types,
                ctx,
                diagnostics,
            );
            check_expr_precond_bounds(
                start,
                env,
                array_lens,
                float_vars,
                int_types,
                ctx,
                diagnostics,
            );
            check_expr_precond_bounds(
                end,
                env,
                array_lens,
                float_vars,
                int_types,
                ctx,
                diagnostics,
            );
            let recv_len_hi = match receiver.as_ref() {
                Expr::ArrayLit { elements, .. } => Some(elements.len() as f64),
                Expr::EnumArrayLit { entries, .. } => Some(entries.len() as f64),
                Expr::Path { segments, .. } if segments.len() == 1 => array_lens
                    .get(&segments[0])
                    .map(|&n| n as f64)
                    .or_else(|| {
                        env.get(&format!("__bvec_len__{}", segments[0]))
                            .map(|iv| iv.hi)
                    })
                    .or_else(|| {
                        env.get(&format!("__arr_len__{}", segments[0]))
                            .map(|iv| iv.hi)
                    }),
                _ => None,
            };
            let s_iv = eval_expr_interval_ctx(start, env, ctx);
            let e_iv = eval_expr_interval_ctx(end, env, ctx).map(|iv| {
                if *inclusive {
                    iv.add(Interval::point(1.0))
                } else {
                    iv
                }
            });
            if let Some(s) = s_iv {
                if s.hi < 0.0 {
                    diagnostics.push(Diagnostic::error(
                        "E0508",
                        format!(
                            "static slice bounds violation: start index interval [{}, {}] is negative",
                            s.lo, s.hi
                        ),
                        *span,
                    ));
                    return;
                }
            }
            if let (Some(s), Some(e)) = (s_iv, e_iv) {
                if s.lo > e.hi {
                    diagnostics.push(Diagnostic::error(
                        "E0508",
                        format!(
                            "static slice bounds violation: inverted slice range start [{}, {}] > end [{}, {}]",
                            s.lo, s.hi, e.lo, e.hi
                        ),
                        *span,
                    ));
                    return;
                }
            }
            if let (Some(e), Some(rlen)) = (e_iv, recv_len_hi) {
                if rlen.is_finite() && e.lo > rlen {
                    diagnostics.push(Diagnostic::error(
                        "E0508",
                        format!(
                            "static slice bounds violation: slice end interval [{}, {}] exceeds receiver length `{}`",
                            e.lo, e.hi, rlen as usize
                        ),
                        *span,
                    ));
                }
            }
        }
        Expr::MultiIndex {
            receiver,
            indices,
            span,
        } => {
            check_expr_precond_bounds(
                receiver,
                env,
                array_lens,
                float_vars,
                int_types,
                ctx,
                diagnostics,
            );
            for idx in indices {
                check_expr_precond_bounds(
                    idx,
                    env,
                    array_lens,
                    float_vars,
                    int_types,
                    ctx,
                    diagnostics,
                );
            }
            if let Expr::Path { segments, .. } = receiver.as_ref() {
                if segments.len() == 1 {
                    check_grid_bounds(&segments[0], indices, *span, env, ctx, diagnostics);
                }
            }
        }
        Expr::DynamicField { receiver, .. } => {
            check_expr_precond_bounds(
                receiver,
                env,
                array_lens,
                float_vars,
                int_types,
                ctx,
                diagnostics,
            );
        }
        _ => {}
    }
}

/// SPARK-style `@depends(p1, p2, ...)` information-flow verification (`E0510`).
/// Proves that the return value of `f` only depends (directly or transitively through locals)
/// on parameters explicitly allowed by `@depends(...)`.
fn verify_depends_contracts(f: &FnDecl, diagnostics: &mut Vec<Diagnostic>) {
    let mut allowed: Option<(std::collections::BTreeSet<String>, Span)> = None;
    for attr in &f.attrs {
        if attr.name == "depends" {
            let mut set = std::collections::BTreeSet::new();
            for (k, v) in &attr.args {
                if let Some(lbl) = k {
                    set.insert(lbl.clone());
                }
                if let Expr::Path { segments, .. } = v {
                    if let Some(last) = segments.last() {
                        set.insert(last.clone());
                    }
                }
            }
            allowed = Some((set, attr.span));
        }
    }
    let Some((allowed_params, attr_span)) = allowed else {
        return;
    };
    let param_set: std::collections::BTreeSet<String> =
        f.params.iter().map(|p| p.name.clone()).collect();
    let mut var_deps: BTreeMap<String, std::collections::BTreeSet<String>> = BTreeMap::new();
    for p in &param_set {
        let mut s = std::collections::BTreeSet::new();
        s.insert(p.clone());
        var_deps.insert(p.clone(), s);
    }
    let mut ret_deps = std::collections::BTreeSet::new();
    let empty_pc = std::collections::BTreeSet::new();
    collect_stmt_flow(&f.body, &mut var_deps, &empty_pc, &mut ret_deps);
    for dep in ret_deps {
        if param_set.contains(&dep) && !allowed_params.contains(&dep) {
            diagnostics.push(Diagnostic::error(
                "E0510",
                format!(
                    "SPARK information-flow violation: return value of `{}` depends on undeclared parameter `{dep}` (not in `@depends`)",
                    f.name
                ),
                attr_span,
            ));
        }
    }
}

fn collect_expr_flow(
    expr: &Expr,
    var_deps: &BTreeMap<String, std::collections::BTreeSet<String>>,
    out: &mut std::collections::BTreeSet<String>,
) {
    match expr {
        Expr::Path { segments, .. } => {
            if let Some(first) = segments.first() {
                if let Some(ds) = var_deps.get(first) {
                    out.extend(ds.iter().cloned());
                }
            }
        }
        Expr::Binary { lhs, rhs, .. } => {
            collect_expr_flow(lhs, var_deps, out);
            collect_expr_flow(rhs, var_deps, out);
        }
        Expr::UnaryNeg { inner, .. } | Expr::UnaryNot { inner, .. } => {
            collect_expr_flow(inner, var_deps, out);
        }
        Expr::Call { args, .. } => {
            for a in args {
                collect_expr_flow(&a.expr, var_deps, out);
            }
        }
        Expr::IfExpr {
            cond,
            then_expr,
            else_expr,
            ..
        } => {
            collect_expr_flow(cond, var_deps, out);
            collect_expr_flow(then_expr, var_deps, out);
            collect_expr_flow(else_expr, var_deps, out);
        }
        Expr::MatchExpr {
            scrutinee, arms, ..
        } => {
            collect_expr_flow(scrutinee, var_deps, out);
            for arm in arms {
                if let Some(g) = &arm.guard {
                    collect_expr_flow(g, var_deps, out);
                }
                let mut arm_vars = var_deps.clone();
                let mut arm_pc = std::collections::BTreeSet::new();
                collect_expr_flow(scrutinee, var_deps, &mut arm_pc);
                if let Pattern::Ident(name, _) = &arm.pattern {
                    arm_vars.insert(name.clone(), arm_pc.clone());
                }
                for st in &arm.body {
                    match st {
                        Stmt::Expr { expr: e, .. } | Stmt::Return { expr: Some(e), .. } => {
                            collect_expr_flow(e, &arm_vars, out);
                        }
                        Stmt::Let { name, init, .. } => {
                            let mut d = arm_pc.clone();
                            collect_expr_flow(init, &arm_vars, &mut d);
                            arm_vars.insert(name.clone(), d);
                        }
                        _ => {}
                    }
                }
            }
        }
        Expr::MethodCall { receiver, args, .. } => {
            collect_expr_flow(receiver, var_deps, out);
            for a in args {
                collect_expr_flow(&a.expr, var_deps, out);
            }
        }
        Expr::Index {
            receiver, index, ..
        } => {
            collect_expr_flow(receiver, var_deps, out);
            collect_expr_flow(index, var_deps, out);
        }
        Expr::FieldAccess { receiver, .. } => {
            collect_expr_flow(receiver, var_deps, out);
        }
        Expr::ArrayLit { elements, .. } | Expr::Tuple { elements, .. } => {
            for e in elements {
                collect_expr_flow(e, var_deps, out);
            }
        }
        Expr::Slice {
            receiver,
            start,
            end,
            ..
        } => {
            collect_expr_flow(receiver, var_deps, out);
            collect_expr_flow(start, var_deps, out);
            collect_expr_flow(end, var_deps, out);
        }
        Expr::MultiIndex {
            receiver, indices, ..
        } => {
            collect_expr_flow(receiver, var_deps, out);
            for idx in indices {
                collect_expr_flow(idx, var_deps, out);
            }
        }
        Expr::DynamicField { receiver, .. } => {
            collect_expr_flow(receiver, var_deps, out);
        }
        _ => {}
    }
}

fn collect_stmt_flow(
    stmts: &[Stmt],
    var_deps: &mut BTreeMap<String, std::collections::BTreeSet<String>>,
    pc_deps: &std::collections::BTreeSet<String>,
    ret_deps: &mut std::collections::BTreeSet<String>,
) {
    for s in stmts {
        match s {
            Stmt::Let { name, init, .. } => {
                let mut d = pc_deps.clone();
                collect_expr_flow(init, var_deps, &mut d);
                var_deps.insert(name.clone(), d);
            }
            Stmt::TupleLet { names, init, .. } | Stmt::ArrayLet { names, init, .. } => {
                let mut d = pc_deps.clone();
                collect_expr_flow(init, var_deps, &mut d);
                for n in names {
                    var_deps.insert(n.clone(), d.clone());
                }
            }
            Stmt::BitLet { segments, init, .. } => {
                let mut d = pc_deps.clone();
                collect_expr_flow(init, var_deps, &mut d);
                for (n, _, _) in segments {
                    var_deps.insert(n.clone(), d.clone());
                }
            }
            Stmt::Calc { .. } => {}
            Stmt::Assign { target, value, .. } => {
                let mut d = pc_deps.clone();
                collect_expr_flow(value, var_deps, &mut d);
                var_deps.entry(target.clone()).or_default().extend(d);
            }
            Stmt::IndexAssign {
                target,
                index,
                value,
                ..
            } => {
                let mut d = pc_deps.clone();
                collect_expr_flow(index, var_deps, &mut d);
                collect_expr_flow(value, var_deps, &mut d);
                var_deps.entry(target.clone()).or_default().extend(d);
            }
            Stmt::MultiIndexAssign {
                target,
                indices,
                value,
                ..
            } => {
                let mut d = pc_deps.clone();
                for idx in indices {
                    collect_expr_flow(idx, var_deps, &mut d);
                }
                collect_expr_flow(value, var_deps, &mut d);
                var_deps.entry(target.clone()).or_default().extend(d);
            }
            Stmt::DynamicFieldAssign { target, value, .. } => {
                let mut d = pc_deps.clone();
                collect_expr_flow(value, var_deps, &mut d);
                var_deps.entry(target.clone()).or_default().extend(d);
            }
            Stmt::Return { expr: Some(e), .. } => {
                ret_deps.extend(pc_deps.iter().cloned());
                collect_expr_flow(e, var_deps, ret_deps);
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
                ..
            } => {
                let mut next_pc = pc_deps.clone();
                collect_expr_flow(cond, var_deps, &mut next_pc);
                collect_stmt_flow(then_body, var_deps, &next_pc, ret_deps);
                collect_stmt_flow(else_body, var_deps, &next_pc, ret_deps);
            }
            Stmt::While { cond, body, .. } => {
                let mut next_pc = pc_deps.clone();
                collect_expr_flow(cond, var_deps, &mut next_pc);
                collect_stmt_flow(body, var_deps, &next_pc, ret_deps);
            }
            Stmt::ForRange {
                var,
                start,
                end,
                body,
                ..
            } => {
                let mut next_pc = pc_deps.clone();
                collect_expr_flow(start, var_deps, &mut next_pc);
                collect_expr_flow(end, var_deps, &mut next_pc);
                var_deps.insert(var.clone(), next_pc.clone());
                collect_stmt_flow(body, var_deps, &next_pc, ret_deps);
            }
            Stmt::ForIn {
                var, iter, body, ..
            } => {
                let mut next_pc = pc_deps.clone();
                collect_expr_flow(iter, var_deps, &mut next_pc);
                var_deps.insert(var.clone(), next_pc.clone());
                collect_stmt_flow(body, var_deps, &next_pc, ret_deps);
            }
            Stmt::Match {
                scrutinee, arms, ..
            } => {
                let mut next_pc = pc_deps.clone();
                collect_expr_flow(scrutinee, var_deps, &mut next_pc);
                for arm in arms {
                    let mut arm_pc = next_pc.clone();
                    if let Some(g) = &arm.guard {
                        collect_expr_flow(g, var_deps, &mut arm_pc);
                    }
                    if let Pattern::Ident(name, _) = &arm.pattern {
                        var_deps.insert(name.clone(), arm_pc.clone());
                    }
                    collect_stmt_flow(&arm.body, var_deps, &arm_pc, ret_deps);
                }
            }
            _ => {}
        }
    }
}

/// Emits a standard SMT-LIB2 (`QF_NRA`) verification query for a function's `requires`
/// preconditions and negated `ensures` postconditions. `unsat` proves the contract holds
/// for all inputs; `sat` yields a counterexample model.
pub fn export_fn_contract_smtlib2(f: &FnDecl) -> String {
    let mut out = String::from(
        "; Generated by Apsis Tier-2 SMT Engine (`apsis-smt`)\n\
         (set-logic QF_NRA)\n",
    );
    for p in &f.params {
        out.push_str(&format!("(declare-const {} Real)\n", p.name));
    }
    let mut ret_var = "result".to_string();
    for ens in &f.ensures {
        if let Expr::Closure { params, .. } = ens {
            if let Some(first) = params.first() {
                ret_var = first.clone();
            }
        }
    }
    out.push_str(&format!("(declare-const {ret_var} Real)\n"));

    for st in &f.body {
        if let Stmt::Return {
            expr: Some(val), ..
        } = st
        {
            if let Some(sexp) = expr_to_smtlib2(val) {
                out.push_str(&format!("(assert (= {ret_var} {sexp}))\n"));
            }
        }
    }

    for req in &f.requires {
        if let Some(sexp) = expr_to_smtlib2(req) {
            out.push_str(&format!("(assert {sexp})\n"));
        }
    }
    if !f.ensures.is_empty() {
        let mut ens_sexps = Vec::new();
        for ens in &f.ensures {
            let body = match ens {
                Expr::Closure { body, .. } => body.as_ref(),
                other => other,
            };
            if let Some(sexp) = expr_to_smtlib2(body) {
                ens_sexps.push(sexp);
            }
        }
        if !ens_sexps.is_empty() {
            let conj = if ens_sexps.len() == 1 {
                ens_sexps[0].clone()
            } else {
                format!("(and {})", ens_sexps.join(" "))
            };
            out.push_str(&format!("(assert (not {conj}))\n"));
        }
    }
    out.push_str("(check-sat)\n");
    out
}

fn expr_to_smtlib2(e: &Expr) -> Option<String> {
    match e {
        Expr::IntLit { value, .. } => Some(format!("{value}.0")),
        Expr::CharLit { value, .. } => Some(format!("{value}.0")),
        Expr::FloatLit { value, .. } => Some(format!("{value}")),
        Expr::BoolLit { value, .. } => Some(if *value { "true" } else { "false" }.to_string()),
        Expr::Path { segments, .. } if segments.len() == 1 => Some(segments[0].clone()),
        Expr::UnaryNeg { inner, .. } => Some(format!("(- {})", expr_to_smtlib2(inner)?)),
        Expr::UnaryNot { inner, .. } => Some(format!("(not {})", expr_to_smtlib2(inner)?)),
        Expr::Binary { op, lhs, rhs, .. } => {
            let l = expr_to_smtlib2(lhs)?;
            let r = expr_to_smtlib2(rhs)?;
            let sym = match op {
                BinOp::Add => "+",
                BinOp::Sub => "-",
                BinOp::Mul => "*",
                BinOp::Div => "/",
                BinOp::Eq => "=",
                BinOp::NotEq => return Some(format!("(not (= {l} {r}))")),
                BinOp::Lt => "<",
                BinOp::LtEq => "<=",
                BinOp::Gt => ">",
                BinOp::GtEq => ">=",
                BinOp::And => "and",
                BinOp::Or => "or",
                _ => return None,
            };
            Some(format!("({sym} {l} {r})"))
        }
        _ => None,
    }
}

/// Optional Z3 subprocess bridge: invokes `z3 -in` if available on `PATH`.
/// Returns `Some(true)` on `unsat` (proven valid), `Some(false)` on `sat` (counterexample),
/// or `None` if `z3` is not installed or inconclusive (graceful zero-dependency fallback).
pub fn verify_smtlib2_with_z3(query: &str) -> Option<bool> {
    use std::io::Write;
    use std::process::{Command, Stdio};
    let mut child = Command::new("z3")
        .arg("-in")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(query.as_bytes());
    }
    let out = child.wait_with_output().ok()?;
    let stdout = String::from_utf8_lossy(&out.stdout);
    let first = stdout.lines().next()?.trim();
    match first {
        "unsat" => Some(true),
        "sat" => Some(false),
        _ => None,
    }
}

fn infer_expr_unit_enum_max(
    expr: &Expr,
    env: &BTreeMap<String, Interval>,
    ctx: &RefinementCtx,
) -> Option<f64> {
    match expr {
        Expr::Path { segments, .. } if segments.len() == 1 => env
            .get(&format!("__enum_max__{}", segments[0]))
            .map(|iv| iv.hi),
        Expr::Path { segments, .. } if segments.len() == 2 => ctx
            .unit_enums
            .get(&segments[0])
            .filter(|vs| !vs.is_empty())
            .map(|vs| (vs.len() - 1) as f64),
        Expr::Call {
            callee,
            type_args,
            args,
            ..
        } if args.len() == 1 => {
            let Expr::Path { segments, .. } = callee.as_ref() else {
                return None;
            };
            if segments.len() == 2 && segments[0] == "Fin" && segments[1] == "of_mod" {
                if let Some(ta) = type_args.first() {
                    if let Some(n) = ctx.eval_type_arg_const(ta) {
                        if n >= 1 {
                            return Some((n - 1) as f64);
                        }
                    }
                }
            }
            if segments.len() != 1 {
                return None;
            }
            match segments[0].as_str() {
                "Fin" => type_args
                    .first()
                    .and_then(|ta| ctx.eval_type_arg_const(ta))
                    .filter(|&n| n >= 1)
                    .map(|n| (n - 1) as f64),
                "succ" | "pred" => infer_expr_unit_enum_max(&args[0].expr, env, ctx),
                "low" | "high" => match &args[0].expr {
                    Expr::Index {
                        receiver: irecv,
                        index: iidx,
                        ..
                    } if matches!(
                        irecv.as_ref(),
                        Expr::Path { segments, .. } if segments.len() == 1 && segments[0] == "Fin"
                    ) =>
                    {
                        eval_expr_interval_ctx(iidx, env, ctx)
                            .filter(|iv| (iv.lo - iv.hi).abs() < 1e-9 && iv.lo >= 1.0)
                            .map(|iv| iv.hi - 1.0)
                    }
                    Expr::Path { segments: tseg, .. } if tseg.len() == 1 => {
                        if tseg[0] == "char" {
                            Some(0x10FFFF as f64)
                        } else {
                            ctx.unit_enums
                                .get(&tseg[0])
                                .filter(|vs| !vs.is_empty())
                                .map(|vs| (vs.len() - 1) as f64)
                        }
                    }
                    _ => None,
                },
                _ => None,
            }
        }
        _ => None,
    }
}

fn refine_discrete_ordinal_env(
    expr: &Expr,
    truth: bool,
    env: &mut BTreeMap<String, Interval>,
    int_types: &BTreeMap<String, IntTypeInfo>,
    ctx: &RefinementCtx,
) {
    if let Expr::UnaryNot { inner, .. } = expr {
        refine_discrete_ordinal_env(inner, !truth, env, int_types, ctx);
        return;
    }
    let Expr::Binary { op, lhs, rhs, .. } = expr else {
        return;
    };
    if *op == BinOp::And && truth {
        refine_discrete_ordinal_env(lhs, true, env, int_types, ctx);
        refine_discrete_ordinal_env(rhs, true, env, int_types, ctx);
        return;
    }
    if *op == BinOp::Or && !truth {
        refine_discrete_ordinal_env(lhs, false, env, int_types, ctx);
        refine_discrete_ordinal_env(rhs, false, env, int_types, ctx);
        return;
    }
    let eff_op = if truth {
        *op
    } else {
        match op {
            BinOp::Lt => BinOp::GtEq,
            BinOp::LtEq => BinOp::Gt,
            BinOp::Gt => BinOp::LtEq,
            BinOp::GtEq => BinOp::Lt,
            BinOp::Eq => BinOp::NotEq,
            BinOp::NotEq => BinOp::Eq,
            _ => return,
        }
    };

    let eval_point_int = |e: &Expr, env: &BTreeMap<String, Interval>| -> Option<f64> {
        let iv = eval_expr_interval_ctx(e, env, ctx)?;
        if (iv.lo - iv.hi).abs() < 1e-9 && iv.lo.is_finite() && (iv.lo.fract()).abs() < 1e-9 {
            Some(iv.lo.round())
        } else {
            None
        }
    };
    let extract_var = |e: &Expr| -> Option<String> {
        match e {
            Expr::Path { segments, .. } if segments.len() == 1 => Some(segments[0].clone()),
            Expr::Call { callee, args, .. }
                if args.len() == 1
                    && matches!(
                        callee.as_ref(),
                        Expr::Path { segments, .. } if segments.len() == 1 && segments[0] == "ord"
                    ) =>
            {
                match &args[0].expr {
                    Expr::Path { segments, .. } if segments.len() == 1 => Some(segments[0].clone()),
                    _ => None,
                }
            }
            _ => None,
        }
    };

    let apply = |vname: String, op: BinOp, c: f64, env: &mut BTreeMap<String, Interval>| {
        let is_discrete = int_types.contains_key(&vname)
            || env.contains_key(&format!("__enum_max__{vname}"))
            || env.contains_key(&format!("__int_var__{vname}"));
        if !is_discrete {
            return;
        }
        let cur = env.get(&vname).copied().unwrap_or_else(Interval::top);
        let next = match op {
            BinOp::Lt => cur.meet(Interval {
                lo: f64::NEG_INFINITY,
                hi: c - 1.0,
            }),
            BinOp::LtEq => cur.meet(Interval {
                lo: f64::NEG_INFINITY,
                hi: c,
            }),
            BinOp::Gt => cur.meet(Interval {
                lo: c + 1.0,
                hi: f64::INFINITY,
            }),
            BinOp::GtEq => cur.meet(Interval {
                lo: c,
                hi: f64::INFINITY,
            }),
            BinOp::Eq => cur.meet(Interval::point(c)),
            BinOp::NotEq => {
                let mut adj = cur;
                if (adj.hi - c).abs() < 1e-9 {
                    adj.hi = c - 1.0;
                }
                if (adj.lo - c).abs() < 1e-9 {
                    adj.lo = c + 1.0;
                }
                adj
            }
            _ => cur,
        };
        env.insert(vname, next);
    };

    if let (Some(v), Some(c)) = (extract_var(lhs), eval_point_int(rhs, env)) {
        apply(v, eff_op, c, env);
    } else if let (Some(c), Some(v)) = (eval_point_int(lhs, env), extract_var(rhs)) {
        let flipped = match eff_op {
            BinOp::Lt => BinOp::Gt,
            BinOp::LtEq => BinOp::GtEq,
            BinOp::Gt => BinOp::Lt,
            BinOp::GtEq => BinOp::LtEq,
            other => other,
        };
        apply(v, flipped, c, env);
    }
}

fn check_ordinal_succ_pred_bounds(
    fname: &str,
    arg: &Expr,
    span: Span,
    env: &BTreeMap<String, Interval>,
    int_types: &BTreeMap<String, IntTypeInfo>,
    ctx: &RefinementCtx,
    diagnostics: &mut Vec<Diagnostic>,
) {
    let iv = eval_expr_interval_ctx(arg, env, ctx);
    if let Some(emax) = infer_expr_unit_enum_max(arg, env, ctx) {
        if fname == "succ" {
            let safe = iv.is_some_and(|v| v.hi <= emax - 1.0);
            if !safe {
                diagnostics.push(Diagnostic::error(
                    "E0521",
                    format!(
                        "ordinal AoRTE overflow: `succ(...)` is not statically proven `< high` (ordinal interval {:?}, max ordinal `{emax}`)",
                        iv.map(|v| (v.lo, v.hi))
                    ),
                    span,
                ));
            }
        } else {
            let safe = iv.is_some_and(|v| v.lo >= 1.0);
            if !safe {
                diagnostics.push(Diagnostic::error(
                    "E0521",
                    format!(
                        "ordinal AoRTE underflow: `pred(...)` is not statically proven `> low` (ordinal interval {:?}, min ordinal `0`)",
                        iv.map(|v| (v.lo, v.hi))
                    ),
                    span,
                ));
            }
        }
        return;
    }

    if let Some(info) = infer_int_type(arg, int_types) {
        let exact = eval_const_i128(arg);
        if fname == "succ" {
            let bad = exact.is_some_and(|c| c >= info.max)
                || (info.bits < 64 && iv.is_some_and(|v| v.hi > (info.max - 1) as f64));
            if bad {
                diagnostics.push(Diagnostic::error(
                    "E0521",
                    format!(
                        "ordinal AoRTE overflow: `succ(...)` on `{}` is not proven `< {}` (interval {:?})",
                        info.display_name(),
                        info.max,
                        iv.map(|v| (v.lo, v.hi))
                    ),
                    span,
                ));
            }
        } else {
            let bad = exact.is_some_and(|c| c <= info.min)
                || (info.bits < 64 && iv.is_some_and(|v| v.lo < (info.min + 1) as f64));
            if bad {
                diagnostics.push(Diagnostic::error(
                    "E0521",
                    format!(
                        "ordinal AoRTE underflow: `pred(...)` on `{}` is not proven `> {}` (interval {:?})",
                        info.display_name(),
                        info.min,
                        iv.map(|v| (v.lo, v.hi))
                    ),
                    span,
                ));
            }
        }
    }
}

fn qualify_type_inv_for_param(expr: &Expr, pname: &str, fields: &[String]) -> Expr {
    let rec = |e: &Expr| qualify_type_inv_for_param(e, pname, fields);
    match expr {
        Expr::Path { segments, span } if segments.len() == 1 => {
            if fields.contains(&segments[0]) {
                Expr::Path {
                    segments: vec![pname.to_string(), segments[0].clone()],
                    span: *span,
                }
            } else {
                expr.clone()
            }
        }
        Expr::Path { segments, span } if segments.len() == 2 && segments[0] == "self" => {
            Expr::Path {
                segments: vec![pname.to_string(), segments[1].clone()],
                span: *span,
            }
        }
        Expr::FieldAccess {
            receiver,
            field,
            span,
        } => {
            if matches!(
                receiver.as_ref(),
                Expr::Path { segments, .. } if segments.len() == 1 && segments[0] == "self"
            ) {
                Expr::Path {
                    segments: vec![pname.to_string(), field.clone()],
                    span: *span,
                }
            } else {
                Expr::FieldAccess {
                    receiver: Box::new(rec(receiver)),
                    field: field.clone(),
                    span: *span,
                }
            }
        }
        Expr::Binary { op, lhs, rhs, span } => Expr::Binary {
            op: *op,
            lhs: Box::new(rec(lhs)),
            rhs: Box::new(rec(rhs)),
            span: *span,
        },
        Expr::UnaryNeg { inner, span } => Expr::UnaryNeg {
            inner: Box::new(rec(inner)),
            span: *span,
        },
        Expr::UnaryNot { inner, span } => Expr::UnaryNot {
            inner: Box::new(rec(inner)),
            span: *span,
        },
        Expr::Call {
            callee,
            type_args,
            args,
            span,
        } => Expr::Call {
            callee: Box::new(rec(callee)),
            type_args: type_args.clone(),
            args: args
                .iter()
                .map(|a| CallArg {
                    label: a.label.clone(),
                    mode: a.mode,
                    expr: rec(&a.expr),
                    span: a.span,
                })
                .collect(),
            span: *span,
        },
        Expr::MethodCall {
            receiver,
            method,
            args,
            span,
        } => Expr::MethodCall {
            receiver: Box::new(rec(receiver)),
            method: method.clone(),
            args: args
                .iter()
                .map(|a| CallArg {
                    label: a.label.clone(),
                    mode: a.mode,
                    expr: rec(&a.expr),
                    span: a.span,
                })
                .collect(),
            span: *span,
        },
        _ => expr.clone(),
    }
}

#[derive(Clone)]
struct InoutInvState {
    vars: Vec<String>,
    edges: Vec<(usize, usize, i64)>,
    call_terms: Vec<(String, Vec<usize>, usize)>,
    linear_env: BTreeMap<String, CalcLinearForm>,
    assumed_nonneg: Vec<CalcLinearForm>,
    iv_env: BTreeMap<String, Interval>,
    fresh_counter: usize,
}

impl InoutInvState {
    fn var_form(&mut self, key: &str) -> CalcLinearForm {
        if let Some(f) = self.linear_env.get(key) {
            return f.clone();
        }
        let idx = omega_var_idx(key, &mut self.vars);
        let mut coeffs = BTreeMap::new();
        coeffs.insert(idx, 1);
        let f = CalcLinearForm { const_c: 0, coeffs };
        self.linear_env.insert(key.to_string(), f.clone());
        f
    }

    fn havoc_var(&mut self, key: &str) -> usize {
        self.fresh_counter += 1;
        let sym = format!("{key}#{}", self.fresh_counter);
        let idx = omega_var_idx(&sym, &mut self.vars);
        let mut coeffs = BTreeMap::new();
        coeffs.insert(idx, 1);
        self.linear_env
            .insert(key.to_string(), CalcLinearForm { const_c: 0, coeffs });
        clear_rel_bounds_for(&mut self.iv_env, key);
        self.iv_env.insert(key.to_string(), Interval::top());
        idx
    }

    fn eval_linear_expr(&mut self, expr: &Expr) -> Option<CalcLinearForm> {
        match expr {
            Expr::IntLit { value, .. } => Some(CalcLinearForm {
                const_c: *value as i128,
                coeffs: BTreeMap::new(),
            }),
            Expr::Path { segments, .. } if segments.len() == 1 => {
                if let Some(&cv) = self
                    .iv_env
                    .get(&segments[0])
                    .filter(|iv| iv.lo == iv.hi && iv.lo.is_finite() && iv.lo.fract().abs() < 1e-9)
                {
                    if !self.linear_env.contains_key(&segments[0]) {
                        return Some(CalcLinearForm {
                            const_c: cv.lo.round() as i128,
                            coeffs: BTreeMap::new(),
                        });
                    }
                }
                Some(self.var_form(&segments[0]))
            }
            Expr::Path { segments, .. } if segments.len() == 2 => {
                Some(self.var_form(&format!("{}.{}", segments[0], segments[1])))
            }
            Expr::FieldAccess {
                receiver, field, ..
            } => {
                if let Expr::Path { segments, .. } = receiver.as_ref() {
                    if segments.len() == 1 {
                        return Some(self.var_form(&format!("{}.{field}", segments[0])));
                    }
                }
                None
            }
            Expr::UnaryNeg { inner, .. } => {
                let sub = self.eval_linear_expr(inner)?;
                let mut out = CalcLinearForm::default();
                out.add_scaled(&sub, -1);
                Some(out)
            }
            Expr::Call { callee, args, .. } if args.len() == 1 => {
                let Expr::Path { segments, .. } = callee.as_ref() else {
                    return None;
                };
                if segments.len() != 1 {
                    return None;
                }
                match segments[0].as_str() {
                    "ord" => self.eval_linear_expr(&args[0].expr),
                    "succ" => {
                        let mut f = self.eval_linear_expr(&args[0].expr)?;
                        f.const_c = f.const_c.saturating_add(1);
                        Some(f)
                    }
                    "pred" => {
                        let mut f = self.eval_linear_expr(&args[0].expr)?;
                        f.const_c = f.const_c.saturating_sub(1);
                        Some(f)
                    }
                    _ => None,
                }
            }
            Expr::Binary { op, lhs, rhs, .. } => match op {
                BinOp::Add => {
                    let mut l = self.eval_linear_expr(lhs)?;
                    let r = self.eval_linear_expr(rhs)?;
                    l.add_scaled(&r, 1);
                    Some(l)
                }
                BinOp::Sub => {
                    let mut l = self.eval_linear_expr(lhs)?;
                    let r = self.eval_linear_expr(rhs)?;
                    l.add_scaled(&r, -1);
                    Some(l)
                }
                BinOp::Mul => {
                    let l = self.eval_linear_expr(lhs)?;
                    let r = self.eval_linear_expr(rhs)?;
                    if l.coeffs.is_empty() {
                        let mut out = CalcLinearForm::default();
                        out.add_scaled(&r, l.const_c);
                        Some(out)
                    } else if r.coeffs.is_empty() {
                        let mut out = CalcLinearForm::default();
                        out.add_scaled(&l, r.const_c);
                        Some(out)
                    } else {
                        None
                    }
                }
                _ => None,
            },
            _ => None,
        }
    }

    fn assume_fact(&mut self, expr: &Expr, truth: bool) {
        if let Expr::UnaryNot { inner, .. } = expr {
            self.assume_fact(inner, !truth);
            return;
        }
        refine_interval_env(expr, truth, &mut self.iv_env);
        let Expr::Binary { op, lhs, rhs, .. } = expr else {
            return;
        };
        if *op == BinOp::And && truth {
            self.assume_fact(lhs, true);
            self.assume_fact(rhs, true);
            return;
        }
        if *op == BinOp::Or && !truth {
            self.assume_fact(lhs, false);
            self.assume_fact(rhs, false);
            return;
        }
        let eff_op = if truth {
            *op
        } else {
            match op {
                BinOp::Gt => BinOp::LtEq,
                BinOp::GtEq => BinOp::Lt,
                BinOp::Lt => BinOp::GtEq,
                BinOp::LtEq => BinOp::Gt,
                BinOp::Eq => BinOp::NotEq,
                BinOp::NotEq => BinOp::Eq,
                _ => return,
            }
        };

        let (Some(lf), Some(rf)) = (self.eval_linear_expr(lhs), self.eval_linear_expr(rhs)) else {
            collect_omega_fact(
                expr,
                truth,
                &mut self.vars,
                &mut self.edges,
                &mut self.call_terms,
            );
            return;
        };
        // Encode `nonneg >= 0` linear form AND add direct 1/2-variable difference edges when applicable!
        let push_nonneg = |mut f: CalcLinearForm, st: &mut Self| {
            // Check if `f` is `u - v + c >= 0` (`u - v >= -c`) or `u + c >= 0` (`u - 0 >= -c`) or `-v + c >= 0` (`0 - v >= -c`)
            let pos: Vec<(usize, i128)> = f
                .coeffs
                .iter()
                .filter(|(_, &k)| k > 0)
                .map(|(&v, &k)| (v, k))
                .collect();
            let neg: Vec<(usize, i128)> = f
                .coeffs
                .iter()
                .filter(|(_, &k)| k < 0)
                .map(|(&v, &k)| (v, -k))
                .collect();
            if pos.len() <= 1
                && neg.len() <= 1
                && pos.first().is_none_or(|(_, k)| *k == 1)
                && neg.first().is_none_or(|(_, k)| *k == 1)
            {
                let u = pos.first().map_or(0, |(v, _)| *v);
                let v = neg.first().map_or(0, |(v, _)| *v);
                let rhs_lb = (-f.const_c).clamp(i64::MIN as i128, i64::MAX as i128) as i64;
                st.edges.push((u, v, rhs_lb));
            }
            st.assumed_nonneg.push(std::mem::take(&mut f));
        };

        match eff_op {
            BinOp::GtEq => {
                let mut f = lf;
                f.add_scaled(&rf, -1);
                push_nonneg(f, self);
            }
            BinOp::Gt => {
                let mut f = lf;
                f.add_scaled(&rf, -1);
                f.const_c = f.const_c.saturating_sub(1);
                push_nonneg(f, self);
            }
            BinOp::LtEq => {
                let mut f = rf;
                f.add_scaled(&lf, -1);
                push_nonneg(f, self);
            }
            BinOp::Lt => {
                let mut f = rf;
                f.add_scaled(&lf, -1);
                f.const_c = f.const_c.saturating_sub(1);
                push_nonneg(f, self);
            }
            BinOp::Eq => {
                let mut f1 = lf.clone();
                f1.add_scaled(&rf, -1);
                let mut f2 = rf;
                f2.add_scaled(&lf, -1);
                push_nonneg(f1, self);
                push_nonneg(f2, self);
            }
            _ => {}
        }
    }

    fn proves_predicate(&mut self, pred: &Expr) -> bool {
        let mut conjuncts = Vec::new();
        flatten_conjuncts(pred, &mut conjuncts);
        let (reach, infeasible) =
            build_omega_cc_closure(self.vars.len(), &self.edges, &self.call_terms);
        if infeasible {
            return true;
        }
        // Also check infeasible interval state (dead branch)
        if self
            .iv_env
            .iter()
            .any(|(k, iv)| !k.starts_with("__") && iv.is_empty())
        {
            return true;
        }

        'conj: for gc in &conjuncts {
            if check_interval_predicate(gc, &self.iv_env) == Some(true) {
                continue;
            }
            if let Expr::Binary { op, lhs, rhs, .. } = gc {
                if *op == BinOp::Or && (self.proves_predicate(lhs) || self.proves_predicate(rhs)) {
                    continue;
                }
                if let (Some(lf), Some(rf)) =
                    (self.eval_linear_expr(lhs), self.eval_linear_expr(rhs))
                {
                    let form_ge =
                        |diff: &CalcLinearForm, req_lb: i128, assumed: &[CalcLinearForm]| {
                            if diff.min_lower_bound(&reach).is_some_and(|b| b >= req_lb) {
                                return true;
                            }
                            for f in assumed {
                                let mut rem = diff.clone();
                                rem.add_scaled(f, -1);
                                if rem.min_lower_bound(&reach).is_some_and(|b| b >= req_lb) {
                                    return true;
                                }
                            }
                            false
                        };

                    let mut diff_lr = lf.clone();
                    diff_lr.add_scaled(&rf, -1);
                    let mut diff_rl = rf;
                    diff_rl.add_scaled(&lf, -1);

                    let ok = match op {
                        BinOp::GtEq => form_ge(&diff_lr, 0, &self.assumed_nonneg),
                        BinOp::Gt => form_ge(&diff_lr, 1, &self.assumed_nonneg),
                        BinOp::LtEq => form_ge(&diff_rl, 0, &self.assumed_nonneg),
                        BinOp::Lt => form_ge(&diff_rl, 1, &self.assumed_nonneg),
                        BinOp::Eq => {
                            form_ge(&diff_lr, 0, &self.assumed_nonneg)
                                && form_ge(&diff_rl, 0, &self.assumed_nonneg)
                        }
                        _ => false,
                    };
                    if ok {
                        continue 'conj;
                    }
                }
            }
            return false;
        }
        true
    }
}

/// D-inspired struct `type invariant { ... }` preservation proof (`E0504`) across functions and
/// `impl` methods accepting `inout self: T` or `inout p: T`.
/// Assumes `T`'s invariants on entry (alongside `f.requires`), tracks field mutations across
/// straight-line code, `if/else`, and `guard`, and emits `E0504` if any exit path fails to
/// re-establish `T`'s invariants.
fn verify_inout_type_invariants(
    f: &FnDecl,
    ctx: &RefinementCtx,
    diagnostics: &mut Vec<Diagnostic>,
) {
    if f.is_ghost {
        return;
    }
    // Collect `(param_name, struct_type_name, qualified_invariant_goals)`
    let mut tracked: Vec<(String, String, Vec<Expr>)> = Vec::new();
    let mut any_body_mutates_param = BTreeMap::<String, bool>::new();
    fn body_touches_root(stmts: &[Stmt], root: &str) -> bool {
        fn expr_touches_inout_root(e: &Expr, root: &str) -> bool {
            match e {
                Expr::Call { args, .. } => args.iter().any(|a| {
                    (a.mode == ArgMode::Inout
                        && matches!(&a.expr, Expr::Path { segments, .. } if segments.first().is_some_and(|s| s == root)))
                        || expr_touches_inout_root(&a.expr, root)
                }),
                Expr::MethodCall { receiver, args, .. } => {
                    matches!(receiver.as_ref(), Expr::Path { segments, .. } if segments.first().is_some_and(|s| s == root))
                        || expr_touches_inout_root(receiver, root)
                        || args.iter().any(|a| expr_touches_inout_root(&a.expr, root))
                }
                Expr::Binary { lhs, rhs, .. } => {
                    expr_touches_inout_root(lhs, root) || expr_touches_inout_root(rhs, root)
                }
                _ => false,
            }
        }
        stmts.iter().any(|st| match st {
            Stmt::Assign { target, .. } => {
                target == root || target.split_once('.').is_some_and(|(r, _)| r == root)
            }
            Stmt::Expr { expr, .. } => expr_touches_inout_root(expr, root),
            Stmt::If {
                then_body,
                else_body,
                ..
            } => body_touches_root(then_body, root) || body_touches_root(else_body, root),
            Stmt::Guard { else_body, .. } => body_touches_root(else_body, root),
            Stmt::While { body, .. } | Stmt::ForRange { body, .. } | Stmt::ForIn { body, .. } => {
                body_touches_root(body, root)
            }
            Stmt::Match { arms, .. } => arms.iter().any(|a| body_touches_root(&a.body, root)),
            _ => false,
        })
    }

    for p in &f.params {
        if p.mode == ParamMode::Inout {
            if let Some(invs) = ctx.type_invariants.get(&p.ty.name) {
                let fields = ctx
                    .struct_field_names
                    .get(&p.ty.name)
                    .cloned()
                    .unwrap_or_default();
                let goals: Vec<Expr> = invs
                    .iter()
                    .map(|inv| qualify_type_inv_for_param(inv, &p.name, &fields))
                    .collect();
                any_body_mutates_param.insert(p.name.clone(), body_touches_root(&f.body, &p.name));
                tracked.push((p.name.clone(), p.ty.name.clone(), goals));
            }
        }
    }
    if tracked.is_empty() || !any_body_mutates_param.values().any(|&b| b) {
        return;
    }

    let mut init_state = InoutInvState {
        vars: vec!["$0".to_string()],
        edges: Vec::new(),
        call_terms: Vec::new(),
        linear_env: BTreeMap::new(),
        assumed_nonneg: Vec::new(),
        iv_env: BTreeMap::new(),
        fresh_counter: 0,
    };
    for (k, &v) in &ctx.const_vals {
        init_state.iv_env.insert(k.clone(), Interval::point(v));
    }
    for p in &f.params {
        let _ = init_state.var_form(&p.name);
        if let Some((lo, hi)) = ctx.resolve_type_range(&p.ty) {
            init_state
                .iv_env
                .insert(p.name.clone(), Interval { lo, hi });
            let u = omega_var_idx(&p.name, &mut init_state.vars);
            if lo.is_finite() {
                init_state.edges.push((u, 0, lo.ceil() as i64));
            }
            if hi.is_finite() {
                init_state.edges.push((0, u, -(hi.floor() as i64)));
            }
        }
        if let Some(fields) = ctx.struct_field_names.get(&p.ty.name) {
            for fld in fields {
                let _ = init_state.var_form(&format!("{}.{fld}", p.name));
            }
        }
    }
    // Seed pre-state type invariants of all `inout` invariant parameters AND `f.requires`!
    for (_, _, goals) in &tracked {
        for g in goals {
            init_state.assume_fact(g, true);
        }
    }
    for req in &f.requires {
        init_state.assume_fact(req, true);
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_inout_inv_stmts(
        stmts: &[Stmt],
        state: &mut InoutInvState,
        tracked: &[(String, String, Vec<Expr>)],
        ctx: &RefinementCtx,
        fn_name: &str,
        fn_span: Span,
        reported: &mut std::collections::BTreeSet<(String, usize, usize)>,
        diagnostics: &mut Vec<Diagnostic>,
    ) -> bool {
        let check_exit = |st_state: &mut InoutInvState,
                          exit_span: Span,
                          reported: &mut std::collections::BTreeSet<(String, usize, usize)>,
                          diagnostics: &mut Vec<Diagnostic>| {
            for (pname, tname, goals) in tracked {
                for g in goals {
                    if !st_state.proves_predicate(g)
                        && reported.insert((tname.clone(), exit_span.line, exit_span.col))
                    {
                        diagnostics.push(Diagnostic::error(
                            "E0504",
                            format!(
                                "type invariant violation on `{tname}` in `{fn_name}`: mutation of `inout {pname}` is not proven to preserve `invariant` clause"
                            ),
                            exit_span,
                        ));
                    }
                }
            }
        };

        for st in stmts {
            match st {
                Stmt::Let { name, init, .. } => {
                    if let Some(lf) = state.eval_linear_expr(init) {
                        state.linear_env.insert(name.clone(), lf);
                    } else {
                        let _ = state.havoc_var(name);
                    }
                    if let Some(iv) = eval_expr_interval_ctx(init, &state.iv_env, ctx) {
                        state.iv_env.insert(name.clone(), iv);
                    }
                }
                Stmt::Assign {
                    target, op, value, ..
                } => {
                    let rhs_lf = state.eval_linear_expr(value);
                    let rhs_iv = eval_expr_interval_ctx(value, &state.iv_env, ctx);
                    clear_rel_bounds_for(&mut state.iv_env, target);
                    match op {
                        AssignOp::Assign => {
                            if let Some(lf) = rhs_lf {
                                state.linear_env.insert(target.clone(), lf);
                            } else {
                                let _ = state.havoc_var(target);
                            }
                            if let Some(iv) = rhs_iv {
                                state.iv_env.insert(target.clone(), iv);
                            } else {
                                state.iv_env.insert(target.clone(), Interval::top());
                            }
                        }
                        AssignOp::AddAssign => {
                            if let Some(rf) = rhs_lf {
                                let mut cur = state.var_form(target);
                                cur.add_scaled(&rf, 1);
                                state.linear_env.insert(target.clone(), cur);
                            } else {
                                let _ = state.havoc_var(target);
                            }
                            let cur_iv = state
                                .iv_env
                                .get(target)
                                .copied()
                                .unwrap_or_else(Interval::top);
                            state.iv_env.insert(
                                target.clone(),
                                rhs_iv.map_or_else(Interval::top, |r| cur_iv.add(r)),
                            );
                        }
                        AssignOp::SubAssign => {
                            if let Some(rf) = rhs_lf {
                                let mut cur = state.var_form(target);
                                cur.add_scaled(&rf, -1);
                                state.linear_env.insert(target.clone(), cur);
                            } else {
                                let _ = state.havoc_var(target);
                            }
                            let cur_iv = state
                                .iv_env
                                .get(target)
                                .copied()
                                .unwrap_or_else(Interval::top);
                            state.iv_env.insert(
                                target.clone(),
                                rhs_iv.map_or_else(Interval::top, |r| cur_iv.sub(r)),
                            );
                        }
                        AssignOp::MulAssign => {
                            if let Some(rf) = rhs_lf.filter(|f| f.coeffs.is_empty()) {
                                let cur = state.var_form(target);
                                let mut next = CalcLinearForm::default();
                                next.add_scaled(&cur, rf.const_c);
                                state.linear_env.insert(target.clone(), next);
                            } else {
                                let _ = state.havoc_var(target);
                            }
                            let cur_iv = state
                                .iv_env
                                .get(target)
                                .copied()
                                .unwrap_or_else(Interval::top);
                            state.iv_env.insert(
                                target.clone(),
                                rhs_iv.map_or_else(Interval::top, |r| cur_iv.mul(r)),
                            );
                        }
                        _ => {
                            let _ = state.havoc_var(target);
                        }
                    }
                }
                Stmt::Expr { expr, .. } => match expr.as_ref() {
                    Expr::Call { callee, args, .. } => {
                        if let Expr::Path { segments, .. } = callee.as_ref() {
                            if segments.len() == 1
                                && matches!(segments[0].as_str(), "assert" | "ghost_assert")
                                && args.len() == 1
                            {
                                state.assume_fact(&args[0].expr, true);
                                continue;
                            }
                        }
                        for a in args {
                            if a.mode == ArgMode::Inout {
                                if let Expr::Path { segments, .. } = &a.expr {
                                    if segments.len() == 1 {
                                        if let Some((pname, tname, goals)) =
                                            tracked.iter().find(|(p, _, _)| p == &segments[0])
                                        {
                                            if let Some(fields) = ctx.struct_field_names.get(tname)
                                            {
                                                for fld in fields {
                                                    let _ =
                                                        state.havoc_var(&format!("{pname}.{fld}"));
                                                }
                                            }
                                            for g in goals {
                                                state.assume_fact(g, true);
                                            }
                                        }
                                    } else if segments.len() == 2 {
                                        let _ = state
                                            .havoc_var(&format!("{}.{}", segments[0], segments[1]));
                                    }
                                }
                            }
                        }
                    }
                    Expr::MethodCall {
                        receiver, method, ..
                    } if ctx.inout_first_methods.contains(method) => {
                        if let Expr::Path { segments, .. } = receiver.as_ref() {
                            if segments.len() == 1 {
                                if let Some((pname, tname, goals)) =
                                    tracked.iter().find(|(p, _, _)| p == &segments[0])
                                {
                                    if let Some(fields) = ctx.struct_field_names.get(tname) {
                                        for fld in fields {
                                            let _ = state.havoc_var(&format!("{pname}.{fld}"));
                                        }
                                    }
                                    for g in goals {
                                        state.assume_fact(g, true);
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                },
                Stmt::Guard {
                    cond, else_body, ..
                } => {
                    let mut else_state = state.clone();
                    else_state.assume_fact(cond, false);
                    let _ = walk_inout_inv_stmts(
                        else_body,
                        &mut else_state,
                        tracked,
                        ctx,
                        fn_name,
                        fn_span,
                        reported,
                        diagnostics,
                    );
                    state.assume_fact(cond, true);
                }
                Stmt::If {
                    cond,
                    then_body,
                    else_body,
                    ..
                } => {
                    let rest_idx = stmts
                        .iter()
                        .position(|x| std::ptr::eq(x, st))
                        .map_or(stmts.len(), |i| i + 1);
                    let rest = &stmts[rest_idx..];

                    let mut then_seq = then_body.clone();
                    then_seq.extend_from_slice(rest);
                    let mut then_state = state.clone();
                    then_state.assume_fact(cond, true);
                    let t_ret = walk_inout_inv_stmts(
                        &then_seq,
                        &mut then_state,
                        tracked,
                        ctx,
                        fn_name,
                        fn_span,
                        reported,
                        diagnostics,
                    );
                    if !t_ret {
                        check_exit(&mut then_state, fn_span, reported, diagnostics);
                    }

                    let mut else_seq = else_body.clone();
                    else_seq.extend_from_slice(rest);
                    let mut else_state = state.clone();
                    else_state.assume_fact(cond, false);
                    let e_ret = walk_inout_inv_stmts(
                        &else_seq,
                        &mut else_state,
                        tracked,
                        ctx,
                        fn_name,
                        fn_span,
                        reported,
                        diagnostics,
                    );
                    if !e_ret {
                        check_exit(&mut else_state, fn_span, reported, diagnostics);
                    }
                    return true;
                }
                Stmt::Return { span, .. } => {
                    check_exit(state, *span, reported, diagnostics);
                    return true;
                }
                Stmt::While { body, .. }
                | Stmt::ForRange { body, .. }
                | Stmt::ForIn { body, .. } => {
                    for (pname, tname, _) in tracked {
                        if body_touches_root(body, pname) {
                            if let Some(fields) = ctx.struct_field_names.get(tname) {
                                for fld in fields {
                                    let _ = state.havoc_var(&format!("{pname}.{fld}"));
                                }
                            }
                        }
                    }
                    if let Stmt::While {
                        cond,
                        invariant: Some(inv),
                        ..
                    } = st
                    {
                        state.assume_fact(inv, true);
                        state.assume_fact(cond, false);
                    }
                }
                _ => {}
            }
        }
        false
    }

    let mut reported = std::collections::BTreeSet::new();
    let returned = walk_inout_inv_stmts(
        &f.body,
        &mut init_state,
        &tracked,
        ctx,
        &f.name,
        f.span,
        &mut reported,
        diagnostics,
    );
    if !returned {
        for (pname, tname, goals) in &tracked {
            for g in goals {
                if !init_state.proves_predicate(g)
                    && reported.insert((tname.clone(), f.span.line, f.span.col))
                {
                    diagnostics.push(Diagnostic::error(
                        "E0504",
                        format!(
                            "type invariant violation on `{tname}` in `{}`: mutation of `inout {pname}` is not proven to preserve `invariant` clause",
                            f.name
                        ),
                        f.span,
                    ));
                }
            }
        }
    }
}
