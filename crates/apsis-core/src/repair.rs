//! Counterexample-Guided Contract Repair & Auditable `@synthesize` (`apsis repair`).
//!
//! Analyzes functions that fail `ensures` contract verification (`E0501`) or carry
//! `@synthesize`, extracts symbolic postcondition bounds, synthesizes minimal
//! readable `.apsis` patches (`clamp(...)` / lower/upper guards), and **re-verifies**
//! the patched source through the full `Checker` + `apsis-smt` engine before
//! proposing any change.

use crate::ast::*;
use crate::{check_source, parse_source};

#[derive(Debug, Clone)]
pub struct RepairPatch {
    pub fn_name: String,
    pub reason: String,
    pub before: String,
    pub after: String,
}

#[derive(Debug, Clone)]
pub struct RepairResult {
    pub patched_source: String,
    pub patches: Vec<RepairPatch>,
    pub verified: bool,
}

#[derive(Debug, Clone, Default)]
struct RetBounds {
    lo: Option<f64>,
    hi: Option<f64>,
}

fn extract_num(e: &Expr) -> Option<f64> {
    match e {
        Expr::IntLit { value, .. } => Some(*value as f64),
        Expr::FloatLit { value, .. } => Some(*value),
        Expr::UnaryNeg { inner, .. } => extract_num(inner).map(|v| -v),
        _ => None,
    }
}

fn is_ident(e: &Expr, name: &str) -> bool {
    match e {
        Expr::Path { segments, .. } => {
            (segments.len() == 1 && segments[0] == name)
                || (segments.len() == 2 && segments[0] == name && segments[1] == "now")
        }
        Expr::FieldAccess {
            receiver, field, ..
        } if field == "now" => {
            matches!(receiver.as_ref(), Expr::Path { segments, .. } if segments.len() == 1 && segments[0] == name)
        }
        _ => false,
    }
}

fn collect_bounds(e: &Expr, ret_var: &str, out: &mut RetBounds) {
    match e {
        Expr::Closure { params, body, .. } => {
            let rv = params.first().map(String::as_str).unwrap_or(ret_var);
            collect_bounds(body, rv, out);
        }
        Expr::Binary {
            op: BinOp::And,
            lhs,
            rhs,
            ..
        } => {
            collect_bounds(lhs, ret_var, out);
            collect_bounds(rhs, ret_var, out);
        }
        Expr::Binary { op, lhs, rhs, .. } => {
            if is_ident(lhs, ret_var) {
                if let Some(v) = extract_num(rhs) {
                    match op {
                        BinOp::GtEq => out.lo = Some(out.lo.map_or(v, |prev| prev.max(v))),
                        BinOp::Gt => {
                            out.lo = Some(out.lo.map_or(v + 1.0, |prev| prev.max(v + 1.0)))
                        }
                        BinOp::LtEq => out.hi = Some(out.hi.map_or(v, |prev| prev.min(v))),
                        BinOp::Lt => {
                            out.hi = Some(out.hi.map_or(v - 1.0, |prev| prev.min(v - 1.0)))
                        }
                        _ => {}
                    }
                }
            } else if is_ident(rhs, ret_var) {
                if let Some(v) = extract_num(lhs) {
                    match op {
                        BinOp::LtEq => out.lo = Some(out.lo.map_or(v, |prev| prev.max(v))),
                        BinOp::Lt => {
                            out.lo = Some(out.lo.map_or(v + 1.0, |prev| prev.max(v + 1.0)))
                        }
                        BinOp::GtEq => out.hi = Some(out.hi.map_or(v, |prev| prev.min(v))),
                        BinOp::Gt => {
                            out.hi = Some(out.hi.map_or(v - 1.0, |prev| prev.min(v - 1.0)))
                        }
                        _ => {}
                    }
                }
            }
        }
        _ => {}
    }
}

fn fmt_bound(val: f64, is_float: bool) -> String {
    if is_float {
        let s = val.to_string();
        if s.contains('.') || s.contains('e') || s.contains('E') {
            s
        } else {
            format!("{s}.0")
        }
    } else {
        (val.round() as i64).to_string()
    }
}

fn is_float_ret(ret_ty: &Option<TypeExpr>) -> bool {
    ret_ty
        .as_ref()
        .is_some_and(|t| matches!(t.name.as_str(), "f32" | "f64" | "f16" | "bf16"))
}

fn find_last_return_expr(stmts: &[Stmt]) -> Option<&Expr> {
    for st in stmts.iter().rev() {
        if let Stmt::Return { expr: Some(e), .. } = st {
            return Some(e.as_ref());
        }
    }
    None
}

/// Analyzes `source`, synthesizes auditable repairs (up to 3 fixed-point passes:
/// missing `std.*` imports -> missing `inout`/`take` call-site modes -> failing `ensures` bounds),
/// and verifies the resulting `.apsis` code with `check_source`.
pub fn repair_source(source: &str) -> Result<RepairResult, String> {
    let mut current = source.to_string();
    let mut all_patches = Vec::new();
    for _pass in 0..3 {
        let step = repair_single_pass(&current)?;
        if step.patches.is_empty() {
            return Ok(RepairResult {
                verified: check_source(&current).is_ok(),
                patched_source: current,
                patches: all_patches,
            });
        }
        current = step.patched_source;
        all_patches.extend(step.patches);
        if step.verified {
            return Ok(RepairResult {
                patched_source: current,
                patches: all_patches,
                verified: true,
            });
        }
    }
    let verified = check_source(&current).is_ok();
    Ok(RepairResult {
        patched_source: current,
        patches: all_patches,
        verified,
    })
}

fn repair_single_pass(source: &str) -> Result<RepairResult, String> {
    let module = parse_source(source).map_err(|d| format!("parse error: {}", d.message))?;
    let failing_diags = match check_source(source) {
        Ok(_) => Vec::new(),
        Err(diags) => diags,
    };

    // Collect byte-range replacements `(start, end, replacement, RepairPatch)`
    let mut edits: Vec<(usize, usize, String, RepairPatch)> = Vec::new();

    for item in &module.items {
        let Item::FnDecl(f) = item else {
            continue;
        };
        if f.ensures.is_empty() {
            continue;
        }
        let is_synth = f.attrs.iter().any(|a| a.name == "synthesize");
        let has_contract_failure = failing_diags.iter().any(|d| {
            d.kind == "E0501"
                && (d.message.contains(&format!("`{}`", f.name))
                    || (d.span.start >= f.span.start && d.span.end <= f.span.end))
        });

        if !is_synth && !has_contract_failure {
            continue;
        }

        let mut bounds = RetBounds::default();
        for ens in &f.ensures {
            collect_bounds(ens, "result", &mut bounds);
        }
        if bounds.lo.is_none() && bounds.hi.is_none() {
            continue;
        }

        let flt = is_float_ret(&f.ret_ty);
        let clamp_fn = if flt { "clamp_f64" } else { "clamp_i64" };

        if let Some(ret_expr) = find_last_return_expr(&f.body) {
            let sp = ret_expr.span();
            if sp.start < sp.end && sp.end <= source.len() {
                let orig = &source[sp.start..sp.end];
                let replacement = match (bounds.lo, bounds.hi) {
                    (Some(lo), Some(hi)) => {
                        format!(
                            "{clamp_fn}({orig}, {}, {})",
                            fmt_bound(lo, flt),
                            fmt_bound(hi, flt)
                        )
                    }
                    (Some(lo), None) => {
                        let lo_s = fmt_bound(lo, flt);
                        format!("if ({orig}) < {lo_s} {{ {lo_s} }} else {{ {orig} }}")
                    }
                    (None, Some(hi)) => {
                        let hi_s = fmt_bound(hi, flt);
                        format!("if ({orig}) > {hi_s} {{ {hi_s} }} else {{ {orig} }}")
                    }
                    (None, None) => continue,
                };
                if replacement != orig {
                    let reason = if is_synth {
                        format!("@synthesize bounded return in `{}`", f.name)
                    } else {
                        format!("enforce `ensures` postcondition bounds on `{}`", f.name)
                    };
                    edits.push((
                        sp.start,
                        sp.end,
                        replacement.clone(),
                        RepairPatch {
                            fn_name: f.name.clone(),
                            reason,
                            before: orig.to_string(),
                            after: replacement,
                        },
                    ));
                }
            }
        }
    }

    // Agent self-healing repairs: missing `inout` / `take` call-site argument prefixes (`E0305` / `E0303`)
    for d in &failing_diags {
        if d.kind == "E0305"
            && d.message.contains("requires `inout` at call site")
            && d.span.start < d.span.end
            && d.span.end <= source.len()
        {
            let orig = &source[d.span.start..d.span.end];
            if !orig.trim_start().starts_with("inout ")
                && !edits
                    .iter()
                    .any(|(s, e, _, _)| *s <= d.span.end && d.span.start <= *e)
            {
                let repl = format!("inout {orig}");
                edits.push((
                    d.span.start,
                    d.span.end,
                    repl.clone(),
                    RepairPatch {
                        fn_name: "<call-site>".to_string(),
                        reason: d.message.clone(),
                        before: orig.to_string(),
                        after: repl,
                    },
                ));
            }
        } else if d.kind == "E0303"
            && d.message
                .contains("requires `take` ownership transfer at call site")
            && d.span.start < d.span.end
            && d.span.end <= source.len()
        {
            let orig = &source[d.span.start..d.span.end];
            if !orig.trim_start().starts_with("take ")
                && !edits
                    .iter()
                    .any(|(s, e, _, _)| *s <= d.span.end && d.span.start <= *e)
            {
                let repl = format!("take {orig}");
                edits.push((
                    d.span.start,
                    d.span.end,
                    repl.clone(),
                    RepairPatch {
                        fn_name: "<call-site>".to_string(),
                        reason: d.message.clone(),
                        before: orig.to_string(),
                        after: repl,
                    },
                ));
            }
        }
    }

    // Apply edits from back to front so byte offsets stay valid
    edits.sort_by_key(|b| std::cmp::Reverse(b.0));
    let mut patched = source.to_string();
    let mut patches = Vec::new();
    for (start, end, repl, patch) in edits {
        patched.replace_range(start..end, &repl);
        patches.push(patch);
    }
    patches.reverse();

    // Agent self-healing imports: insert missing `import std.<mod>` lines for `E0215`
    let mut missing_std_mods = std::collections::BTreeSet::new();
    for d in &failing_diags {
        if d.kind == "E0215" {
            if let Some(after) = d.message.split("is defined in `").nth(1) {
                if let Some(mod_name) = after.split('`').next() {
                    if mod_name.starts_with("std.") {
                        missing_std_mods.insert(mod_name.to_string());
                    }
                }
            }
        }
    }
    if !missing_std_mods.is_empty() {
        let mut import_block = String::new();
        for m in &missing_std_mods {
            let line = format!("import {m}");
            if !patched.lines().any(|l| l.trim() == line) {
                import_block.push_str(&line);
                import_block.push('\n');
                patches.insert(
                    0,
                    RepairPatch {
                        fn_name: "<module>".to_string(),
                        reason: format!("auto-import `{m}` for unresolved standard library symbol"),
                        before: String::new(),
                        after: line,
                    },
                );
            }
        }
        if !import_block.is_empty() {
            // Keep `#!` shebang on line 1 if present
            if patched.starts_with("#!") {
                if let Some(nl) = patched.find('\n') {
                    patched.insert_str(nl + 1, &import_block);
                } else {
                    patched.push('\n');
                    patched.push_str(&import_block);
                }
            } else {
                patched = format!("{import_block}{patched}");
            }
        }
    }

    let verified = check_source(&patched).is_ok();
    Ok(RepairResult {
        patched_source: patched,
        patches,
        verified,
    })
}
