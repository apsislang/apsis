//! Native zero-dependency Tier-2 SMT & Counterexample Engine (`apsis-smt`).
//!
//! Combines:
//! 1. Difference-logic / affine relational transitive closure (`a > b && b > c => a > c`) for
//!    unbounded symbolic contract verification without sampling limits, and
//! 2. Multi-dimensional refinement/boundary counterexample search (`E0501`) + `@rewrite`
//!    algebraic soundness equivalence verification (`E0502`).

use std::collections::BTreeMap;
use crate::ast::*;
use crate::diag::{Diagnostic, Span};

/// Module-wide refinement subtype metadata collected from `type Alias = T in lo..=hi`
/// and function parameter / return refinement bounds.
#[derive(Debug, Clone, Default)]
pub struct RefinementCtx {
    pub alias_ranges: BTreeMap<String, (f64, f64)>,
    pub fn_param_ranges: BTreeMap<String, Vec<Option<(f64, f64)>>>,
    pub fn_ret_ranges: BTreeMap<String, (f64, f64)>,
    pub const_vals: BTreeMap<String, f64>,
    pub type_invariants: BTreeMap<String, Vec<Expr>>,
    pub fn_requires: BTreeMap<String, (Vec<String>, Vec<Expr>)>,
}

impl RefinementCtx {
    pub fn from_module(module: &Module) -> Self {
        let mut ctx = Self::default();
        for item in &module.items {
            if let Item::TypeDecl {
                name,
                body,
                invariants,
                ..
            } = item
            {
                if let TypeDefBody::Alias(inner) = body {
                    if let Some((lo_e, hi_e)) = inner.refinement.as_deref() {
                        if let (Some(lo), Some(hi)) = (eval_const_f64(lo_e), eval_const_f64(hi_e)) {
                            ctx.alias_ranges.insert(name.clone(), (lo, hi));
                        }
                    }
                }
                if !invariants.is_empty() {
                    ctx.type_invariants.insert(name.clone(), invariants.clone());
                }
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
        let pranges: Vec<Option<(f64, f64)>> = f
            .params
            .iter()
            .map(|p| self.resolve_type_range(&p.ty))
            .collect();
        self.fn_param_ranges.insert(f.name.clone(), pranges);
        if let Some(rt) = &f.ret_ty {
            if let Some(r) = self.resolve_type_range(rt) {
                self.fn_ret_ranges.insert(f.name.clone(), r);
            }
        }
        if !f.requires.is_empty() {
            let pnames: Vec<String> = f.params.iter().map(|p| p.name.clone()).collect();
            self.fn_requires
                .insert(f.name.clone(), (pnames, f.requires.clone()));
        }
    }

    pub fn resolve_type_range(&self, ty: &TypeExpr) -> Option<(f64, f64)> {
        if let Some((lo_e, hi_e)) = ty.refinement.as_deref() {
            if let (Some(lo), Some(hi)) = (eval_const_f64(lo_e), eval_const_f64(hi_e)) {
                return Some((lo, hi));
            }
        }
        self.alias_ranges.get(&ty.name).copied()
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
            verify_rewrite_equivalence(&f.name, &f.params, &attr.args[0].1, &attr.args[1].1, attr.span, diagnostics);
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

    if f.ensures.is_empty() {
        return;
    }

    // Fast path 1: discharge pure symbolic difference-logic obligations (`x > y && y > z |- x > z`)
    if discharge_symbolic_difference_logic(f) {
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
        IntervalVerdict::Unknown => {}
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
        let mut pts = vec![lo, hi, (lo + hi) * 0.5];
        for step in 1..16 {
            let t = (step as f64) / 16.0;
            pts.push(lo + (hi - lo) * t);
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
            -1000.0, -100.0, -50.0, -10.0, -1.0, 0.0, 1.0, 10.0, 10.001, 50.0, 100.0, 500.0,
            1000.0,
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

        // Evaluate pure function body to obtain return value
        let mut body_env = env.clone();
        let Some(ret_val) = eval_stmts(&f.body, &mut body_env) else {
            return false;
        };

        for ens in &f.ensures {
            let ok = match ens {
                Expr::Closure { params, body, .. } => {
                    let mut ens_env = env.clone();
                    if let Some(res_name) = params.first() {
                        ens_env.insert(res_name.clone(), ret_val);
                    }
                    eval_expr(body, &ens_env)
                }
                other => {
                    let mut ens_env = env.clone();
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
                    AssignOp::ShrAssign => (((cur as u64).wrapping_shr((rhs as u32) & 63)) as i64) as f64,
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
            | Stmt::Break { .. }
            | Stmt::Continue { .. }
            | Stmt::GhostBlock { .. } => {}
            Stmt::While { .. }
            | Stmt::ForRange { .. }
            | Stmt::ForIn { .. }
            | Stmt::TupleLet { .. }
            | Stmt::IndexAssign { .. }
            | Stmt::Match { .. } => return None,
        }
    }
    None
}

fn eval_const_f64(expr: &Expr) -> Option<f64> {
    eval_expr(expr, &BTreeMap::new())
}

fn eval_expr(expr: &Expr, env: &BTreeMap<String, f64>) -> Option<f64> {
    match expr {
        Expr::IntLit { value, .. } => Some(*value as f64),
        Expr::FloatLit { value, .. } => Some(*value),
        Expr::BoolLit { value, .. } => Some(if *value { 1.0 } else { 0.0 }),
        Expr::Path { segments, .. } if segments.len() == 1 => env.get(&segments[0]).copied(),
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
                        Pattern::Variant { .. } => false,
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
                if name == "old" && args.len() == 1 {
                    return eval_expr(&args[0].expr, env);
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
                if name == "min" && args.len() == 2 {
                    return Some(eval_expr(&args[0].expr, env)?.min(eval_expr(&args[1].expr, env)?));
                }
                if name == "max" && args.len() == 2 {
                    return Some(eval_expr(&args[0].expr, env)?.max(eval_expr(&args[1].expr, env)?));
                }
            }
            None
        }
        Expr::Binary { op, lhs, rhs, .. } => {
            let l = eval_expr(lhs, env)?;
            let r = eval_expr(rhs, env)?;
            let res = match op {
                BinOp::Add => l + r,
                BinOp::Sub => l - r,
                BinOp::Mul => l * r,
                BinOp::Div => {
                    if r.abs() < 1e-15 {
                        return None;
                    }
                    l / r
                }
                BinOp::Rem => l % r,
                BinOp::Eq => if (l - r).abs() < 1e-9 { 1.0 } else { 0.0 },
                BinOp::NotEq => if (l - r).abs() >= 1e-9 { 1.0 } else { 0.0 },
                BinOp::Lt => if l < r { 1.0 } else { 0.0 },
                BinOp::LtEq => if l <= r { 1.0 } else { 0.0 },
                BinOp::Gt => if l > r { 1.0 } else { 0.0 },
                BinOp::GtEq => if l >= r { 1.0 } else { 0.0 },
                BinOp::And => if l > 0.5 && r > 0.5 { 1.0 } else { 0.0 },
                BinOp::Or => if l > 0.5 || r > 0.5 { 1.0 } else { 0.0 },
                BinOp::BitAnd => (((l as i64 as u64) & (r as i64 as u64)) as i64) as f64,
                BinOp::BitOr => (((l as i64 as u64) | (r as i64 as u64)) as i64) as f64,
                BinOp::BitXor => (((l as i64 as u64) ^ (r as i64 as u64)) as i64) as f64,
                BinOp::Shl => (((l as i64 as u64) << ((r as i64 as u64) & 63)) as i64) as f64,
                BinOp::Shr => (((l as i64 as u64) >> ((r as i64 as u64) & 63)) as i64) as f64,
                BinOp::Pipe => return None,
            };
            Some(res)
        }
        _ => None,
    }
}

/// Difference-logic Bellman-Ford / Floyd-Warshall transitive closure over `x - y >= c` facts
/// extracted from `requires` clauses (`a > b && b >= c` proves `a > c` symbolically over all reals/ints).
fn discharge_symbolic_difference_logic(f: &FnDecl) -> bool {
    // Only apply when function directly returns a parameter or simple expression `return x`
    let Some(Stmt::Return {
        expr: Some(ret_expr),
        ..
    }) = f.body.last()
    else {
        return false;
    };
    let Expr::Path { segments, .. } = ret_expr.as_ref() else {
        return false;
    };
    if segments.len() != 1 {
        return false;
    }
    let ret_var = &segments[0];

    // Collect `lhs >= rhs + strict` edges (`strict = 1` for `>`, `0` for `>=`)
    let mut vars: Vec<String> = f.params.iter().map(|p| p.name.clone()).collect();
    let mut edges: Vec<(usize, usize, i32)> = Vec::new();
    let mut get_idx = |name: &str, vars: &mut Vec<String>| -> usize {
        if let Some(p) = vars.iter().position(|v| v == name) {
            p
        } else {
            vars.push(name.to_string());
            vars.len() - 1
        }
    };

    for req in &f.requires {
        collect_diff_edges(req, &mut vars, &mut edges, &mut get_idx);
    }
    if edges.is_empty() {
        return false;
    }

    let n = vars.len();
    // `reach[u][v] = Some(strictness)` means `u >= v` (`1` => `u > v`, `0` => `u >= v`)
    let mut reach = vec![vec![None::<i32>; n]; n];
    for (i, row) in reach.iter_mut().enumerate() {
        row[i] = Some(0);
    }
    for &(u, v, s) in &edges {
        reach[u][v] = Some(reach[u][v].map_or(s, |old| old.max(s)));
    }
    for k in 0..n {
        for i in 0..n {
            for j in 0..n {
                if let (Some(s1), Some(s2)) = (reach[i][k], reach[k][j]) {
                    let combined = (s1 + s2).min(1);
                    reach[i][j] = Some(reach[i][j].map_or(combined, |old| old.max(combined)));
                }
            }
        }
    }

    // Check if every `ensures` clause is entailed by transitive closure
    for ens in &f.ensures {
        let body = match ens {
            Expr::Closure { params, body, .. } => {
                if let Some(res_alias) = params.first() {
                    let ri = get_idx(ret_var, &mut vars);
                    let ai = get_idx(res_alias, &mut vars);
                    if ai < reach.len() && ri < reach.len() {
                        reach[ai] = reach[ri].clone();
                    }
                }
                body.as_ref()
            }
            other => other,
        };
        let Expr::Binary { op, lhs, rhs, .. } = body else {
            return false;
        };
        let (Expr::Path { segments: ls, .. }, Expr::Path { segments: rs, .. }) =
            (lhs.as_ref(), rhs.as_ref())
        else {
            return false;
        };
        if ls.len() != 1 || rs.len() != 1 {
            return false;
        }
        let l_name = if ls[0] == "res" || ls[0] == "out" { ret_var } else { &ls[0] };
        let Some(li) = vars.iter().position(|v| v == l_name) else {
            return false;
        };
        let Some(ri) = vars.iter().position(|v| v == &rs[0]) else {
            return false;
        };
        let proved = match op {
            BinOp::Gt => reach[li][ri] == Some(1),
            BinOp::GtEq => reach[li][ri].is_some(),
            BinOp::Lt => reach[ri][li] == Some(1),
            BinOp::LtEq => reach[ri][li].is_some(),
            _ => false,
        };
        if !proved {
            return false;
        }
    }
    true
}

fn collect_diff_edges(
    expr: &Expr,
    vars: &mut Vec<String>,
    edges: &mut Vec<(usize, usize, i32)>,
    get_idx: &mut impl FnMut(&str, &mut Vec<String>) -> usize,
) {
    if let Expr::Binary { op, lhs, rhs, .. } = expr {
        if *op == BinOp::And {
            collect_diff_edges(lhs, vars, edges, get_idx);
            collect_diff_edges(rhs, vars, edges, get_idx);
            return;
        }
        if let (Expr::Path { segments: ls, .. }, Expr::Path { segments: rs, .. }) =
            (lhs.as_ref(), rhs.as_ref())
        {
            if ls.len() == 1 && rs.len() == 1 {
                let u = get_idx(&ls[0], vars);
                let v = get_idx(&rs[0], vars);
                match op {
                    BinOp::Gt => edges.push((u, v, 1)),
                    BinOp::GtEq => edges.push((u, v, 0)),
                    BinOp::Lt => edges.push((v, u, 1)),
                    BinOp::LtEq => edges.push((v, u, 0)),
                    _ => {}
                }
            }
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
            env.insert(p.name.clone(), test_vals[(idx + pi * 3) % test_vals.len()] + v * 0.1);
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

    let Some(ret_iv) = eval_stmts_interval(&f.body, &mut env) else {
        return IntervalVerdict::Unknown;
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

fn refine_interval_env(expr: &Expr, truth: bool, env: &mut BTreeMap<String, Interval>) {
    let Expr::Binary { op, lhs, rhs, .. } = expr else {
        return;
    };
    if *op == BinOp::And && truth {
        refine_interval_env(lhs, true, env);
        refine_interval_env(rhs, true, env);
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

    if let (Expr::Path { segments, .. }, Some(c)) = (lhs.as_ref(), eval_const_f64(rhs)) {
        if segments.len() == 1 {
            let cur = env.get(&segments[0]).copied().unwrap_or_else(Interval::top);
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
            env.insert(segments[0].clone(), next);
        }
    } else if let (Some(c), Expr::Path { segments, .. }) = (eval_const_f64(lhs), rhs.as_ref()) {
        if segments.len() == 1 {
            let cur = env.get(&segments[0]).copied().unwrap_or_else(Interval::top);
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
            env.insert(segments[0].clone(), next);
        }
    }
}

fn eval_stmts_interval(stmts: &[Stmt], env: &mut BTreeMap<String, Interval>) -> Option<Interval> {
    let mut joined_ret: Option<Interval> = None;
    for stmt in stmts {
        match stmt {
            Stmt::Let { name, init, .. } => {
                let iv = eval_expr_interval(init, env)?;
                env.insert(name.clone(), iv);
            }
            Stmt::Assign {
                target, op, value, ..
            } => {
                let rhs = eval_expr_interval(value, env)?;
                let cur = env.get(target).copied().unwrap_or_else(Interval::top);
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
                let then_ret = eval_stmts_interval(then_body, &mut then_env);

                let mut else_env = env.clone();
                refine_interval_env(cond, false, &mut else_env);
                let else_ret = eval_stmts_interval(else_body, &mut else_env);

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
            Stmt::Return { expr, .. } => {
                let r = match expr {
                    Some(e) => eval_expr_interval(e, env)?,
                    None => Interval::point(0.0),
                };
                return Some(match joined_ret {
                    Some(prev) => prev.join(r),
                    None => r,
                });
            }
            Stmt::Expr { .. }
            | Stmt::Defer { .. }
            | Stmt::Break { .. }
            | Stmt::Continue { .. }
            | Stmt::GhostBlock { .. } => {}
            Stmt::While { .. }
            | Stmt::ForRange { .. }
            | Stmt::ForIn { .. }
            | Stmt::TupleLet { .. }
            | Stmt::IndexAssign { .. }
            | Stmt::Match { .. } => return None,
        }
    }
    joined_ret
}

fn eval_expr_interval(expr: &Expr, env: &BTreeMap<String, Interval>) -> Option<Interval> {
    match expr {
        Expr::IntLit { value, .. } => Some(Interval::point(*value as f64)),
        Expr::FloatLit { value, .. } => Some(Interval::point(*value)),
        Expr::Path { segments, .. } if segments.len() == 1 => env.get(&segments[0]).copied(),
        Expr::UnaryNeg { inner, .. } => {
            let iv = eval_expr_interval(inner, env)?;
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
            Some(eval_expr_interval(then_expr, &te)?.join(eval_expr_interval(else_expr, &ee)?))
        }
        Expr::MatchExpr {
            scrutinee, arms, ..
        } => {
            let siv = eval_expr_interval(scrutinee, env).unwrap_or_else(Interval::top);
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
                    let _ = eval_stmts_interval(init_stmts, &mut arm_env);
                    let aiv = match last {
                        Stmt::Expr { expr, .. } => eval_expr_interval(expr, &arm_env)?,
                        Stmt::Return { expr: Some(e), .. } => eval_expr_interval(e, &arm_env)?,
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
        Expr::Call { callee, args, .. } => {
            if let Expr::Path { segments, .. } = callee.as_ref() {
                let name = segments.join(".");
                if name == "old" && args.len() == 1 {
                    return eval_expr_interval(&args[0].expr, env);
                }
                if matches!(name.as_str(), "abs" | "abs_i64" | "abs_f64") && args.len() == 1 {
                    return Some(eval_expr_interval(&args[0].expr, env)?.abs());
                }
                if matches!(name.as_str(), "clamp" | "clamp_i64" | "clamp_f64") && args.len() == 3 {
                    let x = eval_expr_interval(&args[0].expr, env)?;
                    let lo = eval_expr_interval(&args[1].expr, env)?;
                    let hi = eval_expr_interval(&args[2].expr, env)?;
                    return Some(Interval {
                        lo: x.lo.clamp(lo.lo, hi.hi),
                        hi: x.hi.clamp(lo.lo, hi.hi),
                    });
                }
                if matches!(name.as_str(), "min" | "min_i64" | "min_f64") && args.len() == 2 {
                    let a = eval_expr_interval(&args[0].expr, env)?;
                    let b = eval_expr_interval(&args[1].expr, env)?;
                    return Some(Interval {
                        lo: a.lo.min(b.lo),
                        hi: a.hi.min(b.hi),
                    });
                }
                if matches!(name.as_str(), "max" | "max_i64" | "max_f64") && args.len() == 2 {
                    let a = eval_expr_interval(&args[0].expr, env)?;
                    let b = eval_expr_interval(&args[1].expr, env)?;
                    return Some(Interval {
                        lo: a.lo.max(b.lo),
                        hi: a.hi.max(b.hi),
                    });
                }
            }
            None
        }
        Expr::Binary { op, lhs, rhs, .. } => {
            let l = eval_expr_interval(lhs, env)?;
            let r = eval_expr_interval(rhs, env)?;
            match op {
                BinOp::Add => Some(l.add(r)),
                BinOp::Sub => Some(l.sub(r)),
                BinOp::Mul => Some(l.mul(r)),
                BinOp::Div => Some(l.div(r)),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Returns `Some(true)` if provably always true, `Some(false)` if provably always false,
/// or `None` if inconclusive.
fn check_interval_predicate(expr: &Expr, env: &BTreeMap<String, Interval>) -> Option<bool> {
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
        _ => None,
    }
}

fn eval_expr_interval_ctx(
    expr: &Expr,
    env: &BTreeMap<String, Interval>,
    ctx: &RefinementCtx,
) -> Option<Interval> {
    if let Expr::Call { callee, .. } = expr {
        if let Expr::Path { segments, .. } = callee.as_ref() {
            let name = segments.join(".");
            if let Some(&(lo, hi)) = ctx.fn_ret_ranges.get(&name) {
                return Some(Interval { lo, hi });
            }
        }
    }
    eval_expr_interval(expr, env)
}

fn verify_refinement_subtypes(
    f: &FnDecl,
    ctx: &RefinementCtx,
    diagnostics: &mut Vec<Diagnostic>,
) {
    let mut env: BTreeMap<String, Interval> = BTreeMap::new();
    for (cname, &cval) in &ctx.const_vals {
        env.insert(cname.clone(), Interval::point(cval));
    }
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
        if let Some((lo, hi)) = ctx.resolve_type_range(&p.ty) {
            iv = iv.meet(Interval { lo, hi });
            local_ranges.insert(p.name.clone(), (lo, hi));
        }
        env.insert(p.name.clone(), iv);
    }
    for req in &f.requires {
        refine_interval_env(req, true, &mut env);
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
        Expr::Call { callee, args, .. } => {
            if let Expr::Path { segments, .. } = callee.as_ref() {
                let callee_name = segments.join(".");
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
        Expr::IfExpr {
            cond,
            then_expr,
            else_expr,
            ..
        } => {
            check_expr_call_refinements(cond, env, ctx, diagnostics);
            let mut te = env.clone();
            refine_interval_env(cond, true, &mut te);
            check_expr_call_refinements(then_expr, &te, ctx, diagnostics);
            let mut ee = env.clone();
            refine_interval_env(cond, false, &mut ee);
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
            Stmt::Assign {
                target,
                op,
                value,
                span,
            } => {
                check_expr_call_refinements(value, env, ctx, diagnostics);
                let rhs_iv = eval_expr_interval_ctx(value, env, ctx);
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
                check_expr_call_refinements(cond, env, ctx, diagnostics);
                let mut te = env.clone();
                refine_interval_env(cond, true, &mut te);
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
            Stmt::TupleLet { init, .. } => {
                check_expr_call_refinements(init, env, ctx, diagnostics);
            }
            Stmt::Break { .. } | Stmt::Continue { .. } | Stmt::GhostBlock { .. } => {}
            Stmt::Match { scrutinee, arms, .. } => {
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

fn has_loop_invariant(stmts: &[Stmt]) -> bool {
    for s in stmts {
        match s {
            Stmt::While {
                invariant: Some(_), ..
            } => return true,
            Stmt::While { body, .. } | Stmt::ForRange { body, .. } | Stmt::ForIn { body, .. } => {
                if has_loop_invariant(body) {
                    return true;
                }
            }
            Stmt::If {
                then_body,
                else_body,
                ..
            } => {
                if has_loop_invariant(then_body) || has_loop_invariant(else_body) {
                    return true;
                }
            }
            Stmt::Match { arms, .. } if arms.iter().any(|a| has_loop_invariant(&a.body)) => {
                return true;
            }
            _ => {}
        }
    }
    false
}

/// Verifies `while cond invariant inv { ... }` base-case (entry) and inductive-step
/// (per-iteration preservation) invariants across sampled inputs satisfying `requires` (`E0506`).
fn verify_loop_invariants(f: &FnDecl, diagnostics: &mut Vec<Diagnostic>) {
    if !has_loop_invariant(&f.body) || f.params.len() > 3 {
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
                        AssignOp::ShrAssign => (((cur as u64).wrapping_shr((v as u32) & 63)) as i64) as f64,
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
            Stmt::While {
                cond,
                invariant,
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
                    if check_stmts_loop_invariants(fn_name, body, env, diagnostics) {
                        return true;
                    }
                    iter += 1;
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
            Stmt::Defer { .. } | Stmt::Expr { .. } | Stmt::GhostBlock { .. } => {}
            Stmt::ForRange { .. }
            | Stmt::ForIn { .. }
            | Stmt::TupleLet { .. }
            | Stmt::IndexAssign { .. }
            | Stmt::Match { .. } => return false,
        }
    }
    false
}

/// Inter-procedural `requires` precondition verification (`E0507`) and static array bounds
/// out-of-bounds detection (`E0508`) via sound interval abstract interpretation.
fn verify_callsite_preconditions_and_bounds(
    f: &FnDecl,
    ctx: &RefinementCtx,
    diagnostics: &mut Vec<Diagnostic>,
) {
    let mut env: BTreeMap<String, Interval> = BTreeMap::new();
    for (k, &v) in &ctx.const_vals {
        env.insert(k.clone(), Interval::point(v));
    }
    let mut float_vars: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    for p in &f.params {
        if matches!(p.ty.name.as_str(), "f64" | "f32") {
            float_vars.insert(p.name.clone());
        }
        if let Some((lo, hi)) = ctx.resolve_type_range(&p.ty) {
            env.insert(p.name.clone(), Interval { lo, hi });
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
    }
    let mut array_lens: BTreeMap<String, usize> = BTreeMap::new();
    check_stmts_precond_bounds(&f.body, &mut env, &mut array_lens, &mut float_vars, ctx, diagnostics);
}

fn check_stmts_precond_bounds(
    stmts: &[Stmt],
    env: &mut BTreeMap<String, Interval>,
    array_lens: &mut BTreeMap<String, usize>,
    float_vars: &mut std::collections::BTreeSet<String>,
    ctx: &RefinementCtx,
    diagnostics: &mut Vec<Diagnostic>,
) {
    for stmt in stmts {
        match stmt {
            Stmt::Let { name, ty, init, .. } => {
                check_expr_precond_bounds(init, env, array_lens, float_vars, ctx, diagnostics);
                if matches!(init.as_ref(), Expr::FloatLit { .. })
                    || ty.as_deref().is_some_and(|t| matches!(t.name.as_str(), "f64" | "f32"))
                {
                    float_vars.insert(name.clone());
                }
                if let Expr::ArrayLit { elements, .. } = init.as_ref() {
                    array_lens.insert(name.clone(), elements.len());
                } else if let Some(iv) = eval_expr_interval_ctx(init, env, ctx) {
                    env.insert(name.clone(), iv);
                }
            }
            Stmt::Assign { target, value, .. } => {
                check_expr_precond_bounds(value, env, array_lens, float_vars, ctx, diagnostics);
                if let Some(iv) = eval_expr_interval_ctx(value, env, ctx) {
                    env.insert(target.clone(), iv);
                }
            }
            Stmt::IndexAssign {
                target,
                index,
                value,
                span,
                ..
            } => {
                check_expr_precond_bounds(index, env, array_lens, float_vars, ctx, diagnostics);
                check_expr_precond_bounds(value, env, array_lens, float_vars, ctx, diagnostics);
                check_array_bounds(target, index, *span, env, array_lens, ctx, diagnostics);
            }
            Stmt::Return { expr: Some(v), .. }
            | Stmt::Expr { expr: v, .. }
            | Stmt::Defer { expr: v, .. } => {
                check_expr_precond_bounds(v, env, array_lens, float_vars, ctx, diagnostics);
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
                ..
            } => {
                check_expr_precond_bounds(cond, env, array_lens, float_vars, ctx, diagnostics);
                let mut tenv = env.clone();
                refine_interval_env(cond, true, &mut tenv);
                let mut tarr = array_lens.clone();
                let mut tflt = float_vars.clone();
                check_stmts_precond_bounds(then_body, &mut tenv, &mut tarr, &mut tflt, ctx, diagnostics);
                if !else_body.is_empty() {
                    let mut eenv = env.clone();
                    refine_interval_env(cond, false, &mut eenv);
                    let mut earr = array_lens.clone();
                    let mut eflt = float_vars.clone();
                    check_stmts_precond_bounds(else_body, &mut eenv, &mut earr, &mut eflt, ctx, diagnostics);
                }
            }
            Stmt::While { cond, body, .. } => {
                let mut wenv = env.clone();
                widen_loop_mutated(body, &mut wenv);
                check_expr_precond_bounds(cond, &wenv, array_lens, float_vars, ctx, diagnostics);
                refine_interval_env(cond, true, &mut wenv);
                let mut warr = array_lens.clone();
                let mut wflt = float_vars.clone();
                check_stmts_precond_bounds(body, &mut wenv, &mut warr, &mut wflt, ctx, diagnostics);
                widen_loop_mutated(body, env);
            }
            Stmt::ForRange {
                var,
                start,
                end,
                inclusive,
                body,
                ..
            } => {
                check_expr_precond_bounds(start, env, array_lens, float_vars, ctx, diagnostics);
                check_expr_precond_bounds(end, env, array_lens, float_vars, ctx, diagnostics);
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
                check_stmts_precond_bounds(body, &mut fenv, &mut farr, &mut fflt, ctx, diagnostics);
                widen_loop_mutated(body, env);
            }
            Stmt::ForIn {
                iter, body, ..
            } => {
                check_expr_precond_bounds(iter, env, array_lens, float_vars, ctx, diagnostics);
                let mut fenv = env.clone();
                widen_loop_mutated(body, &mut fenv);
                let mut farr = array_lens.clone();
                let mut fflt = float_vars.clone();
                check_stmts_precond_bounds(body, &mut fenv, &mut farr, &mut fflt, ctx, diagnostics);
                widen_loop_mutated(body, env);
            }
            Stmt::Match {
                scrutinee, arms, ..
            } => {
                check_expr_precond_bounds(scrutinee, env, array_lens, float_vars, ctx, diagnostics);
                for arm in arms {
                    let mut aenv = env.clone();
                    let mut aarr = array_lens.clone();
                    let mut aflt = float_vars.clone();
                    check_stmts_precond_bounds(&arm.body, &mut aenv, &mut aarr, &mut aflt, ctx, diagnostics);
                }
            }
            _ => {}
        }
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
                env.insert(target.clone(), top);
            }
            Stmt::If {
                then_body,
                else_body,
                ..
            } => {
                widen_loop_mutated(then_body, env);
                widen_loop_mutated(else_body, env);
            }
            Stmt::While { body, .. }
            | Stmt::ForRange { body, .. }
            | Stmt::ForIn { body, .. } => {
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
    let Some(&len) = array_lens.get(arr_name) else {
        return;
    };
    let Some(iv) = eval_expr_interval_ctx(index, env, ctx) else {
        return;
    };
    if iv.hi < 0.0 || iv.lo >= (len as f64) {
        diagnostics.push(Diagnostic::error(
            "E0508",
            format!(
                "static array bounds violation: `{arr_name}` has length {len}, but index interval [{}, {}] is out of bounds",
                iv.lo, iv.hi
            ),
            span,
        ));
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
    ctx: &RefinementCtx,
    diagnostics: &mut Vec<Diagnostic>,
) {
    match expr {
        Expr::Call {
            callee, args, span, ..
        } => {
            for a in args {
                check_expr_precond_bounds(&a.expr, env, array_lens, float_vars, ctx, diagnostics);
            }
            if let Expr::Path { segments, .. } = callee.as_ref() {
                if segments.len() == 1 {
                    let fname = &segments[0];
                    if let Some((pnames, reqs)) = ctx.fn_requires.get(fname) {
                        let mut cenv: BTreeMap<String, Interval> = BTreeMap::new();
                        for (k, &v) in &ctx.const_vals {
                            cenv.insert(k.clone(), Interval::point(v));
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
                            }
                        }
                        if bound_any {
                            for req in reqs {
                                if check_interval_predicate(req, &cenv) == Some(false) {
                                    diagnostics.push(Diagnostic::error(
                                        "E0507",
                                        format!(
                                            "inter-procedural precondition violation: call to `{fname}` statically violates its `requires` contract"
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
        Expr::Index {
            receiver,
            index,
            span,
        } => {
            check_expr_precond_bounds(receiver, env, array_lens, float_vars, ctx, diagnostics);
            check_expr_precond_bounds(index, env, array_lens, float_vars, ctx, diagnostics);
            if let Expr::Path { segments, .. } = receiver.as_ref() {
                if segments.len() == 1 {
                    check_array_bounds(&segments[0], index, *span, env, array_lens, ctx, diagnostics);
                }
            }
        }
        Expr::Binary {
            op, lhs, rhs, span,
        } => {
            check_expr_precond_bounds(lhs, env, array_lens, float_vars, ctx, diagnostics);
            check_expr_precond_bounds(rhs, env, array_lens, float_vars, ctx, diagnostics);
            if matches!(op, BinOp::Div | BinOp::Rem)
                && !is_float_expr(lhs, float_vars)
                && !is_float_expr(rhs, float_vars)
            {
                if let Some(iv) = eval_expr_interval_ctx(rhs, env, ctx) {
                    if iv.lo == 0.0 && iv.hi == 0.0 {
                        diagnostics.push(Diagnostic::error(
                            "E0509",
                            "SPARK AoRTE violation: integer division/modulo by zero is statically guaranteed (divisor interval [0, 0])",
                            *span,
                        ));
                    }
                }
            }
        }
        Expr::UnaryNeg { inner: e, .. } | Expr::UnaryNot { inner: e, .. } => {
            check_expr_precond_bounds(e, env, array_lens, float_vars, ctx, diagnostics);
        }
        Expr::IfExpr {
            cond,
            then_expr,
            else_expr,
            ..
        } => {
            check_expr_precond_bounds(cond, env, array_lens, float_vars, ctx, diagnostics);
            let mut tenv = env.clone();
            refine_interval_env(cond, true, &mut tenv);
            check_expr_precond_bounds(then_expr, &tenv, array_lens, float_vars, ctx, diagnostics);
            let mut eenv = env.clone();
            refine_interval_env(cond, false, &mut eenv);
            check_expr_precond_bounds(else_expr, &eenv, array_lens, float_vars, ctx, diagnostics);
        }
        Expr::ArrayLit { elements, .. } | Expr::Tuple { elements, .. } => {
            for e in elements {
                check_expr_precond_bounds(e, env, array_lens, float_vars, ctx, diagnostics);
            }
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
    collect_stmt_flow(&f.body, &mut var_deps, &mut ret_deps);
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
        Expr::Index { receiver, index, .. } => {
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
        _ => {}
    }
}

fn collect_stmt_flow(
    stmts: &[Stmt],
    var_deps: &mut BTreeMap<String, std::collections::BTreeSet<String>>,
    ret_deps: &mut std::collections::BTreeSet<String>,
) {
    for s in stmts {
        match s {
            Stmt::Let { name, init, .. } => {
                let mut d = std::collections::BTreeSet::new();
                collect_expr_flow(init, var_deps, &mut d);
                var_deps.insert(name.clone(), d);
            }
            Stmt::Assign { target, value, .. } => {
                let mut d = std::collections::BTreeSet::new();
                collect_expr_flow(value, var_deps, &mut d);
                var_deps.entry(target.clone()).or_default().extend(d);
            }
            Stmt::Return { expr: Some(e), .. } => {
                collect_expr_flow(e, var_deps, ret_deps);
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
                ..
            } => {
                let mut cond_d = std::collections::BTreeSet::new();
                collect_expr_flow(cond, var_deps, &mut cond_d);
                let mut branch_ret = std::collections::BTreeSet::new();
                collect_stmt_flow(then_body, var_deps, &mut branch_ret);
                collect_stmt_flow(else_body, var_deps, &mut branch_ret);
                if !branch_ret.is_empty() {
                    ret_deps.extend(cond_d);
                    ret_deps.extend(branch_ret);
                }
            }
            Stmt::While { body, .. }
            | Stmt::ForRange { body, .. }
            | Stmt::ForIn { body, .. } => {
                collect_stmt_flow(body, var_deps, ret_deps);
            }
            _ => {}
        }
    }
}
