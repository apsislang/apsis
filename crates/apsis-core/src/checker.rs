use std::collections::{BTreeMap, BTreeSet};
use crate::ast::*;
use crate::diag::{Diagnostic, Span};

#[derive(Debug, Clone, Default)]
pub struct CheckSummary {
    pub units: usize,
    pub spaces: usize,
    pub types: usize,
    pub functions: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Ty {
    Scalar {
        base: String,
        unit: UnitMap,
    },
    Pose {
        from: String,
        to: String,
        unit: UnitMap,
    },
    SpatialVec {
        kind: String, // Point3 | Vec3
        space: String,
        unit: UnitMap,
    },
    Tensor {
        dtype: String,
        shape: Vec<String>,
    },
    Claim(Box<Ty>),
    Untrusted(Box<Ty>),
    Result(Box<Ty>, Box<Ty>),
    Linear {
        name: String,
    },
    Named {
        name: String,
    },
    UnitVoid,
    Unknown,
}

impl Ty {
    pub fn is_linear(&self) -> bool {
        matches!(self, Ty::Linear { .. })
    }

    pub fn is_epistemically_unverified(&self) -> bool {
        matches!(self, Ty::Claim(_) | Ty::Untrusted(_))
    }
}

#[derive(Debug, Clone)]
struct FnSigInfo {
    params: Vec<(ParamMode, Ty)>,
    ret: Ty,
    effects: BTreeSet<String>,
}

#[derive(Debug, Clone)]
struct VarBinding {
    ty: Ty,
    owned_linear: bool,
    consumed_at: Option<Span>,
    decl_span: Span,
}

pub struct Checker {
    pub units: BTreeSet<String>,
    pub spaces: BTreeSet<String>,
    pub types: BTreeSet<String>,
    fns: BTreeMap<String, FnSigInfo>,
    pub diagnostics: Vec<Diagnostic>,
}

impl Default for Checker {
    fn default() -> Self {
        Self::new()
    }
}

impl Checker {
    pub fn new() -> Self {
        Self {
            units: BTreeSet::new(),
            spaces: BTreeSet::new(),
            types: BTreeSet::new(),
            fns: BTreeMap::new(),
            diagnostics: Vec::new(),
        }
    }

    pub fn check_module(&mut self, module: &Module) -> Result<CheckSummary, Vec<Diagnostic>> {
        // Pass 1: Register declarations (units, spaces, types, enums, fn signatures)
        for item in &module.items {
            match item {
                Item::UnitDecl { name, .. } => {
                    self.units.insert(name.clone());
                }
                Item::SpaceDecl { name, .. } => {
                    self.spaces.insert(name.clone());
                }
                Item::TypeDecl {
                    attrs,
                    name,
                    body,
                    span,
                    ..
                } => {
                    self.types.insert(name.clone());
                    if let TypeDefBody::Struct(fields) = body {
                        self.check_layout_attrs(attrs, fields, *span);
                    }
                }
                Item::EnumDecl { name, .. } => {
                    self.types.insert(name.clone());
                }
                Item::FnDecl(_) => {}
            }
        }

        let mut fn_count = 0usize;
        for item in &module.items {
            if let Item::FnDecl(f) = item {
                fn_count += 1;
                let params = f
                    .params
                    .iter()
                    .map(|p| (p.mode, self.lower_type(&p.ty)))
                    .collect();
                let ret = f
                    .ret_ty
                    .as_ref()
                    .map(|t| self.lower_type(t))
                    .unwrap_or(Ty::UnitVoid);
                let effects = f.effects.iter().cloned().collect();
                self.fns.insert(
                    f.name.clone(),
                    FnSigInfo {
                        params,
                        ret,
                        effects,
                    },
                );
            }
        }

        // Pass 2: Check function bodies (MVS, linearity, units, frames, shapes, epistemic gates)
        for item in &module.items {
            if let Item::FnDecl(f) = item {
                self.check_fn(f);
            }
        }

        let summary = CheckSummary {
            units: self.units.len(),
            spaces: self.spaces.len(),
            types: self.types.len(),
            functions: fn_count,
        };
        if self.diagnostics.is_empty() {
            Ok(summary)
        } else {
            Err(std::mem::take(&mut self.diagnostics))
        }
    }

    fn check_layout_attrs(&mut self, attrs: &[Attribute], fields: &[FieldDecl], span: Span) {
        let mut total_bits: Option<i64> = None;
        for attr in attrs {
            if attr.name == "layout" {
                for (k, v) in &attr.args {
                    if k.as_deref() == Some("bits") {
                        if let Expr::IntLit { value, .. } = v {
                            total_bits = Some(*value);
                        }
                    }
                }
            }
        }
        let Some(limit) = total_bits else {
            return;
        };

        let mut occupied: Vec<(i64, i64, String)> = Vec::new();
        for field in fields {
            if let Some((lo, hi)) = field.bit_range {
                if lo < 0 || hi <= lo || hi > limit {
                    self.diagnostics.push(Diagnostic::error(
                        "E0101",
                        format!(
                            "`@layout` field `{}` bit range `{}..{}` exceeds `{limit}`-bit register",
                            field.name, lo, hi
                        ),
                        field.span,
                    ));
                }
                for (prev_lo, prev_hi, prev_name) in &occupied {
                    if lo < *prev_hi && hi > *prev_lo {
                        self.diagnostics.push(Diagnostic::error(
                            "E0102",
                            format!(
                                "`@layout` field `{}` (`{}..{}`) overlaps field `{}` (`{}..{}`)",
                                field.name, lo, hi, prev_name, prev_lo, prev_hi
                            ),
                            field.span,
                        ));
                    }
                }
                occupied.push((lo, hi, field.name.clone()));
            } else {
                self.diagnostics.push(Diagnostic::error(
                    "E0103",
                    format!("`@layout` struct field `{}` must specify `@ lo..hi` bit offset", field.name),
                    span,
                ));
            }
        }
    }

    fn lower_type(&mut self, te: &TypeExpr) -> Ty {
        if te.is_linear {
            return Ty::Linear {
                name: te.name.clone(),
            };
        }

        match te.name.as_str() {
            "f32" | "f64" | "bf16" | "f16" | "i32" | "i64" | "u8" | "u16" | "u32" | "u64"
            | "usize" => {
                let unit = if let Some(first) = te.args.first() {
                    self.extract_unit_arg(first, te.span)
                } else {
                    UnitMap::new()
                };
                Ty::Scalar {
                    base: te.name.clone(),
                    unit,
                }
            }
            "Pose" => {
                let mut from = String::from("Unknown");
                let mut to = String::from("Unknown");
                let mut unit = UnitMap::new();
                if let Some(TypeArg::FrameTransform { from: f, to: t }) = te.args.first() {
                    from = f.clone();
                    to = t.clone();
                }
                if let Some(second) = te.args.get(1) {
                    unit = self.extract_unit_arg(second, te.span);
                }
                Ty::Pose { from, to, unit }
            }
            "Point3" | "Vec3" => {
                let space = match te.args.first() {
                    Some(TypeArg::Type(inner)) => inner.name.clone(),
                    _ => String::from("Unknown"),
                };
                let unit = te
                    .args
                    .get(1)
                    .map(|a| self.extract_unit_arg(a, te.span))
                    .unwrap_or_default();
                Ty::SpatialVec {
                    kind: te.name.clone(),
                    space,
                    unit,
                }
            }
            "Tensor" => {
                let dtype = match te.args.first() {
                    Some(TypeArg::Type(inner)) => inner.name.clone(),
                    _ => String::from("f32"),
                };
                let shape = match te.args.get(1) {
                    Some(TypeArg::Shape(dims)) => dims.clone(),
                    _ => Vec::new(),
                };
                Ty::Tensor { dtype, shape }
            }
            "Claim" => {
                let inner = match te.args.first() {
                    Some(TypeArg::Type(t)) => self.lower_type(t),
                    _ => Ty::Unknown,
                };
                Ty::Claim(Box::new(inner))
            }
            "Untrusted" => {
                let inner = match te.args.first() {
                    Some(TypeArg::Type(t)) => self.lower_type(t),
                    _ => Ty::Unknown,
                };
                Ty::Untrusted(Box::new(inner))
            }
            "Result" => {
                let ok = match te.args.first() {
                    Some(TypeArg::Type(t)) => self.lower_type(t),
                    _ => Ty::Unknown,
                };
                let err = match te.args.get(1) {
                    Some(TypeArg::Type(t)) => self.lower_type(t),
                    _ => Ty::Unknown,
                };
                Ty::Result(Box::new(ok), Box::new(err))
            }
            _ => Ty::Named {
                name: te.name.clone(),
            },
        }
    }

    fn extract_unit_arg(&mut self, arg: &TypeArg, span: Span) -> UnitMap {
        match arg {
            TypeArg::Unit(m) => m.clone(),
            TypeArg::Type(t) if t.args.is_empty() => {
                let mut m = UnitMap::new();
                m.insert(t.name.clone(), 1);
                m
            }
            _ => {
                self.diagnostics.push(Diagnostic::error(
                    "E0201",
                    "invalid dimensional unit parameter",
                    span,
                ));
                UnitMap::new()
            }
        }
    }

    fn check_fn(&mut self, f: &FnDecl) {
        let mut scope: BTreeMap<String, VarBinding> = BTreeMap::new();
        let caller_effects: BTreeSet<String> = f.effects.iter().cloned().collect();
        let expected_ret = f
            .ret_ty
            .as_ref()
            .map(|t| self.lower_type(t))
            .unwrap_or(Ty::UnitVoid);

        for p in &f.params {
            let ty = self.lower_type(&p.ty);
            // `inout ~Budget` or `inout ~Qubit` is borrowed from caller, whereas `take ~Qubit` is owned by callee
            let owned_linear = ty.is_linear() && p.mode != ParamMode::Inout;
            scope.insert(
                p.name.clone(),
                VarBinding {
                    ty,
                    owned_linear,
                    consumed_at: None,
                    decl_span: p.span,
                },
            );
        }

        for stmt in &f.body {
            match stmt {
                Stmt::Let {
                    name,
                    ty,
                    init,
                    span,
                    ..
                } => {
                    // Reject direct copy of an unconsumed linear variable (`q2 := q1`)
                    if let Expr::Path { segments, span: pspan } = init.as_ref() {
                        if segments.len() == 1 {
                            if let Some(b) = scope.get(&segments[0]) {
                                if b.ty.is_linear() {
                                    self.diagnostics.push(Diagnostic::error(
                                        "E0301",
                                        format!(
                                            "cannot duplicate linear value `{}` (`~{}` violates No-Cloning / linearity; use `take`)",
                                            segments[0],
                                            match &b.ty {
                                                Ty::Linear { name } => name.as_str(),
                                                _ => "Linear",
                                            }
                                        ),
                                        *pspan,
                                    ));
                                }
                            }
                        }
                    }

                    let inferred = self.check_expr(init, &mut scope, &caller_effects);
                    let final_ty = if let Some(ann) = ty {
                        let declared = self.lower_type(ann);
                        self.verify_assignable(&declared, &inferred, *span);
                        declared
                    } else {
                        inferred
                    };

                    let owned_linear = final_ty.is_linear();
                    scope.insert(
                        name.clone(),
                        VarBinding {
                            ty: final_ty,
                            owned_linear,
                            consumed_at: None,
                            decl_span: *span,
                        },
                    );
                }
                Stmt::Return { expr, span } => {
                    let actual = expr
                        .as_ref()
                        .map(|e| self.check_expr(e, &mut scope, &caller_effects))
                        .unwrap_or(Ty::UnitVoid);
                    self.verify_assignable(&expected_ret, &actual, *span);
                }
                Stmt::Expr { expr, .. } => {
                    self.check_expr(expr, &mut scope, &caller_effects);
                }
            }
        }

        // Verify all locally-owned linear values (`~Qubit`, `~Budget`) were linearly consumed before exit
        for (name, binding) in &scope {
            if binding.owned_linear && binding.consumed_at.is_none() {
                self.diagnostics.push(Diagnostic::error(
                    "E0302",
                    format!(
                        "linear resource `{name}` is dropped at end of `{}` without being consumed via `take`",
                        f.name
                    ),
                    binding.decl_span,
                ));
            }
        }
    }

    fn verify_assignable(&mut self, expected: &Ty, actual: &Ty, span: Span) {
        if matches!(expected, Ty::Unknown) || matches!(actual, Ty::Unknown) {
            return;
        }
        match (expected, actual) {
            (
                Ty::Scalar { unit: u_exp, .. },
                Ty::Scalar { unit: u_act, .. },
            ) if u_exp != u_act => {
                self.diagnostics.push(Diagnostic::error(
                    "E0204",
                    format!(
                        "SI unit mismatch: expected `{:?}`, found `{:?}`",
                        u_exp, u_act
                    ),
                    span,
                ));
            }
            (
                Ty::Pose {
                    from: f1,
                    to: t1,
                    unit: u1,
                },
                Ty::Pose {
                    from: f2,
                    to: t2,
                    unit: u2,
                },
            ) if f1 != f2 || t1 != t2 || u1 != u2 => {
                self.diagnostics.push(Diagnostic::error(
                    "E0205",
                    format!(
                        "coordinate frame mismatch: expected `Pose[{f1} -> {t1}]`, found `Pose[{f2} -> {t2}]`"
                    ),
                    span,
                ));
            }
            (
                Ty::SpatialVec {
                    kind: k1,
                    space: s1,
                    unit: u1,
                },
                Ty::SpatialVec {
                    kind: k2,
                    space: s2,
                    unit: u2,
                },
            ) if k1 != k2 || s1 != s2 || u1 != u2 => {
                self.diagnostics.push(Diagnostic::error(
                    "E0205",
                    format!("spatial frame mismatch: expected `{k1}[{s1}]`, found `{k2}[{s2}]`"),
                    span,
                ));
            }
            _ => {}
        }
    }

    fn check_expr(
        &mut self,
        expr: &Expr,
        scope: &mut BTreeMap<String, VarBinding>,
        caller_effects: &BTreeSet<String>,
    ) -> Ty {
        match expr {
            Expr::IntLit { unit, .. } => {
                let mut u = UnitMap::new();
                if let Some(u_name) = unit {
                    u.insert(u_name.clone(), 1);
                }
                Ty::Scalar {
                    base: "i64".to_string(),
                    unit: u,
                }
            }
            Expr::FloatLit { unit, .. } => {
                let mut u = UnitMap::new();
                if let Some(u_name) = unit {
                    u.insert(u_name.clone(), 1);
                }
                Ty::Scalar {
                    base: "f64".to_string(),
                    unit: u,
                }
            }
            Expr::StringLit { .. } => Ty::Named {
                name: "Str".to_string(),
            },
            Expr::BoolLit { .. } => Ty::Named {
                name: "bool".to_string(),
            },
            Expr::Path { segments, span } => {
                if segments.len() == 1 {
                    if let Some(b) = scope.get(&segments[0]) {
                        if b.consumed_at.is_some() {
                            self.diagnostics.push(Diagnostic::error(
                                "E0303",
                                format!("use of moved/consumed value `{}`", segments[0]),
                                *span,
                            ));
                        }
                        return b.ty.clone();
                    }
                }
                Ty::Unknown
            }
            Expr::StructInit { path, fields, .. } => {
                for (_, fe) in fields {
                    self.check_expr(fe, scope, caller_effects);
                }
                Ty::Named {
                    name: path.first().cloned().unwrap_or_default(),
                }
            }
            Expr::FieldAccess { receiver, .. } => {
                self.check_expr(receiver, scope, caller_effects);
                Ty::Unknown
            }
            Expr::Try { inner, .. } => {
                let inner_ty = self.check_expr(inner, scope, caller_effects);
                match inner_ty {
                    Ty::Result(ok, _) => *ok,
                    _ => Ty::Unknown,
                }
            }
            Expr::UnaryNeg { inner, .. } => self.check_expr(inner, scope, caller_effects),
            Expr::Closure { body, .. } => {
                let mut child_scope = scope.clone();
                for v in child_scope.values_mut() {
                    v.owned_linear = false;
                }
                self.check_expr(body, &mut child_scope, caller_effects)
            }
            Expr::MethodCall {
                receiver,
                method,
                args,
                ..
            } => {
                let recv_ty = self.check_expr(receiver, scope, caller_effects);
                let mut arg_tys = Vec::new();
                for a in args {
                    arg_tys.push(self.check_call_arg(a, scope, caller_effects));
                }

                // Epistemic Gate methods on `Claim[T]`
                if let Ty::Claim(inner) = recv_ty {
                    if method == "verify_or" {
                        return *inner;
                    }
                    if method == "verify" {
                        return Ty::Result(
                            inner,
                            Box::new(Ty::Named {
                                name: "VerifyError".to_string(),
                            }),
                        );
                    }
                }
                let _ = arg_tys;
                Ty::Unknown
            }
            Expr::Call { callee, args, span } => {
                // MVS Exclusivity Check: forbid overlapping `inout` bindings in one call
                let mut inout_seen = BTreeSet::new();
                for a in args {
                    if a.mode == ArgMode::Inout {
                        if let Expr::Path { segments, .. } = &a.expr {
                            if segments.len() == 1 && !inout_seen.insert(segments[0].clone()) {
                                self.diagnostics.push(Diagnostic::error(
                                    "E0304",
                                    format!(
                                        "overlapping `inout` access to `{}` violates Mutable Value Semantics exclusivity",
                                        segments[0]
                                    ),
                                    a.span,
                                ));
                            }
                        }
                    }
                }

                let mut arg_tys = Vec::new();
                for a in args {
                    arg_tys.push((a.span, self.check_call_arg(a, scope, caller_effects)));
                }

                let callee_name = match callee.as_ref() {
                    Expr::Path { segments, .. } => segments.join("."),
                    _ => String::new(),
                };

                // Built-in Tensor shape algebra (`matmul`, `elem_mul`)
                if callee_name == "matmul" && arg_tys.len() == 2 {
                    if let (
                        Ty::Tensor {
                            dtype: dt1,
                            shape: s1,
                        },
                        Ty::Tensor {
                            dtype: dt2,
                            shape: s2,
                        },
                    ) = (&arg_tys[0].1, &arg_tys[1].1)
                    {
                        if s1.len() == 2 && s2.len() == 2 {
                            if dt1 != dt2 || s1[1] != s2[0] {
                                self.diagnostics.push(Diagnostic::error(
                                    "E0211",
                                    format!(
                                        "`matmul` shape/dtype mismatch: `Tensor[{dt1}, [{}, {}]]` vs `Tensor[{dt2}, [{}, {}]]`",
                                        s1[0], s1[1], s2[0], s2[1]
                                    ),
                                    *span,
                                ));
                            }
                            return Ty::Tensor {
                                dtype: dt1.clone(),
                                shape: vec![s1[0].clone(), s2[1].clone()],
                            };
                        }
                    }
                }
                if callee_name == "elem_mul" && arg_tys.len() == 2 {
                    if let Ty::Tensor { dtype, shape } = &arg_tys[0].1 {
                        return Ty::Tensor {
                            dtype: dtype.clone(),
                            shape: shape.clone(),
                        };
                    }
                }

                // Check calls against known module functions (effects + Epistemic Gate Law!)
                if let Some(sig) = self.fns.get(&callee_name).cloned() {
                    for eff in &sig.effects {
                        if !caller_effects.contains(eff) {
                            self.diagnostics.push(Diagnostic::error(
                                "E0401",
                                format!(
                                    "calling `{callee_name}` requires `with !{eff}` capability on enclosing function"
                                ),
                                *span,
                            ));
                        }
                    }

                    let touches_world = sig.effects.iter().any(|e| {
                        matches!(e.as_str(), "Actuator" | "DB" | "Net" | "MMIO")
                    });

                    for (idx, (aspan, aty)) in arg_tys.iter().enumerate() {
                        let param_expects_claim = sig
                            .params
                            .get(idx)
                            .map(|(_, pty)| pty.is_epistemically_unverified())
                            .unwrap_or(false);

                        if touches_world && aty.is_epistemically_unverified() && !param_expects_claim
                        {
                            self.diagnostics.push(Diagnostic::error(
                                "E0403",
                                format!(
                                    "Epistemic Gate violation: cannot pass unverified `Claim`/`Untrusted` value to side-effecting function `{callee_name}`; unwrap with `.verify(...)` first"
                                ),
                                *aspan,
                            ));
                        }
                    }

                    return sig.ret;
                }

                Ty::Unknown
            }
            Expr::Binary { op, lhs, rhs, span } => {
                let lt = self.check_expr(lhs, scope, caller_effects);
                let rt = self.check_expr(rhs, scope, caller_effects);
                self.check_binary(*op, lt, rt, *span)
            }
        }
    }

    fn check_call_arg(
        &mut self,
        arg: &CallArg,
        scope: &mut BTreeMap<String, VarBinding>,
        caller_effects: &BTreeSet<String>,
    ) -> Ty {
        let ty = self.check_expr(&arg.expr, scope, caller_effects);
        if arg.mode == ArgMode::Take {
            if let Expr::Path { segments, .. } = &arg.expr {
                if segments.len() == 1 {
                    if let Some(b) = scope.get_mut(&segments[0]) {
                        b.consumed_at = Some(arg.span);
                    }
                }
            }
        }
        ty
    }

    fn check_binary(&mut self, op: BinOp, lt: Ty, rt: Ty, span: Span) -> Ty {
        match op {
            BinOp::Add | BinOp::Sub => {
                if let (
                    Ty::Scalar { base, unit: u1 },
                    Ty::Scalar { unit: u2, .. },
                ) = (&lt, &rt)
                {
                    if u1 != u2 {
                        self.diagnostics.push(Diagnostic::error(
                            "E0204",
                            format!(
                                "cannot add/subtract scalars with incompatible units `{:?}` and `{:?}`",
                                u1, u2
                            ),
                            span,
                        ));
                    }
                    return Ty::Scalar {
                        base: base.clone(),
                        unit: u1.clone(),
                    };
                }
                lt
            }
            BinOp::Mul => match (&lt, &rt) {
                // Scalar SI unit multiplication: add exponent maps
                (
                    Ty::Scalar { base, unit: u1 },
                    Ty::Scalar { unit: u2, .. },
                ) => Ty::Scalar {
                    base: base.clone(),
                    unit: combine_units(u1, u2, 1),
                },
                // Pose[B -> C] * Pose[A -> B] => Pose[A -> C]
                (
                    Ty::Pose {
                        from: lhs_from,
                        to: lhs_to,
                        unit: u1,
                    },
                    Ty::Pose {
                        from: rhs_from,
                        to: rhs_to,
                        unit: u2,
                    },
                ) => {
                    if lhs_from != rhs_to || u1 != u2 {
                        self.diagnostics.push(Diagnostic::error(
                            "E0205",
                            format!(
                                "invalid rigid-body transform chain: `Pose[{lhs_from} -> {lhs_to}] * Pose[{rhs_from} -> {rhs_to}]` (`{lhs_from}` != `{rhs_to}`)"
                            ),
                            span,
                        ));
                    }
                    Ty::Pose {
                        from: rhs_from.clone(),
                        to: lhs_to.clone(),
                        unit: u1.clone(),
                    }
                }
                // Pose[A -> B] * Point3[A] => Point3[B]
                (
                    Ty::Pose {
                        from,
                        to,
                        unit: u1,
                    },
                    Ty::SpatialVec {
                        kind,
                        space,
                        unit: u2,
                    },
                ) => {
                    if from != space || u1 != u2 {
                        self.diagnostics.push(Diagnostic::error(
                            "E0205",
                            format!(
                                "cannot transform `{kind}[{space}]` by `Pose[{from} -> {to}]` (`{from}` != `{space}`)"
                            ),
                            span,
                        ));
                    }
                    Ty::SpatialVec {
                        kind: kind.clone(),
                        space: to.clone(),
                        unit: u1.clone(),
                    }
                }
                _ => Ty::Unknown,
            },
            BinOp::Div => {
                if let (
                    Ty::Scalar { base, unit: u1 },
                    Ty::Scalar { unit: u2, .. },
                ) = (&lt, &rt)
                {
                    return Ty::Scalar {
                        base: base.clone(),
                        unit: combine_units(u1, u2, -1),
                    };
                }
                Ty::Unknown
            }
            BinOp::Eq
            | BinOp::NotEq
            | BinOp::Lt
            | BinOp::LtEq
            | BinOp::Gt
            | BinOp::GtEq
            | BinOp::And
            | BinOp::Or => Ty::Named {
                name: "bool".to_string(),
            },
            BinOp::Pipe => rt,
        }
    }
}

fn combine_units(lhs: &UnitMap, rhs: &UnitMap, rhs_sign: i32) -> UnitMap {
    let mut out = lhs.clone();
    for (u, exp) in rhs {
        let entry = out.entry(u.clone()).or_insert(0);
        *entry += rhs_sign * (*exp);
    }
    out.retain(|_, v| *v != 0);
    out
}
