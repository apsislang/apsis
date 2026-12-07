//! Native zero-dependency Tier-2 SMT & Counterexample Engine (`apsis-smt`).
//!
//! Combines:
//! 1. Difference-logic / affine relational transitive closure (`a > b && b > c => a > c`) for
//!    unbounded symbolic contract verification without sampling limits, and
//! 2. Multi-dimensional refinement/boundary counterexample search (`E0501`) + `@rewrite`
//!    algebraic soundness equivalence verification (`E0502`).

use std::collections::BTreeMap;
use crate::ast::*;
use crate::diag::Diagnostic;

pub fn verify_fn_contracts(f: &FnDecl, diagnostics: &mut Vec<Diagnostic>) {
    // Verify `@rewrite(lhs: ..., rhs: ...)` soundness obligations on annotated functions
    for attr in &f.attrs {
        if attr.name == "rewrite" && attr.args.len() == 2 {
            verify_rewrite_equivalence(&f.name, &f.params, &attr.args[0].1, &attr.args[1].1, attr.span, diagnostics);
        }
    }

    if f.ensures.is_empty() {
        return;
    }

    // Fast path: discharge pure symbolic difference-logic obligations (`x > y && y > z |- x > z`)
    if discharge_symbolic_difference_logic(f) {
        return;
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
        let Some(ret_val) = eval_stmts(&f.body, env.clone()) else {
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

fn eval_stmts(stmts: &[Stmt], mut env: BTreeMap<String, f64>) -> Option<f64> {
    for stmt in stmts {
        match stmt {
            Stmt::Let { name, init, .. } => {
                let v = eval_expr(init, &env)?;
                env.insert(name.clone(), v);
            }
            Stmt::Assign {
                target, op, value, ..
            } => {
                let rhs = eval_expr(value, &env)?;
                let cur = *env.get(target)?;
                let next = match op {
                    AssignOp::Assign => rhs,
                    AssignOp::AddAssign => cur + rhs,
                    AssignOp::SubAssign => cur - rhs,
                    AssignOp::MulAssign => cur * rhs,
                    AssignOp::DivAssign => cur / rhs,
                };
                env.insert(target.clone(), next);
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
                ..
            } => {
                let c = eval_expr(cond, &env)?;
                let branch = if c > 0.5 { then_body } else { else_body };
                if let Some(ret) = eval_stmts(branch, env.clone()) {
                    return Some(ret);
                }
            }
            Stmt::Return { expr, .. } => {
                return match expr {
                    Some(e) => eval_expr(e, &env),
                    None => Some(0.0),
                };
            }
            Stmt::Expr { expr, .. } => {
                let _ = eval_expr(expr, &env)?;
            }
            Stmt::While { .. } | Stmt::Match { .. } => return None,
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
        Expr::Call { callee, args, .. } => {
            if let Expr::Path { segments, .. } = callee.as_ref() {
                let name = segments.join(".");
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
