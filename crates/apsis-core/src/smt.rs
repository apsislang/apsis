//! Native zero-dependency Tier-2 Contract & Counterexample Engine (`apsis-smt` seed).
//!
//! Evaluates pure `requires` / `ensures` contracts symbolically and across boundary/grid
//! domain samples derived from refinement intervals (`in lo..=hi`) and preconditions,
//! emitting concrete counterexamples (`E0501`) when a postcondition is falsifiable.

use std::collections::BTreeMap;
use crate::ast::*;
use crate::diag::Diagnostic;

pub fn verify_fn_contracts(f: &FnDecl, diagnostics: &mut Vec<Diagnostic>) {
    if f.ensures.is_empty() {
        return;
    }

    // Only attempt counterexample search when parameters are numeric scalars (<= 3 params)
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
                BinOp::Pipe => return None,
            };
            Some(res)
        }
        _ => None,
    }
}
