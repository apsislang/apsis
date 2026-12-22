//! Exhaustive Bounded Concurrent Protocol, In-Flight Retry & Interleaving Explorer (`apsis model`).
//!
//! Sequential Hoare contracts (`requires`/`ensures`) prove what happens when one call executes
//! in isolation, but cannot catch bugs where **Service B retries a payment (or a lease expires,
//! or a message is duplicated) while Attempt #1 is still running mid-flight**.
//!
//! `apsis model` bridges TLA+-style state-space model checking directly onto executable `.apsis`
//! source code — zero separate specification language to drift out of sync:
//!
//! * **Shared State:** A struct type `S` (annotated `@protocol_state`, or automatically inferred
//!   from the first `inout s: S` parameter of `@step` functions), initialized via `@protocol_init`
//!   or zero/default field values.
//! * **Multi-Phase Concurrent Actors & Retries:** Functions annotated `@step(phase: 1)`,
//!   `@step(phase: 2)`, ... model an in-flight multi-step workflow (e.g., `1: acquire_lease` ->
//!   *yield across network/gateway* -> `2: gateway_charge` -> *yield* -> `3: commit_ledger`).
//!   `N` concurrent actors (original request + concurrent service retries) interleave arbitrarily
//!   between phases, carrying per-actor local token state (`actor_id`, `token` returned by the
//!   previous phase).
//! * **Environment / Fault Transitions:** `@fault` (or `@step` without `phase`) functions model
//!   asynchronous environment events such as lease timeouts, GC pauses, or network reorderings
//!   (bounded by `max_faults` so exploration terminates cleanly).
//! * **Safety Properties:** Checks `assert(...)` inside steps, `type S invariant { ... }`,
//!   `@protocol_invariant fn inv(s: S) -> bool` at *every* interleaved state, and
//!   `@quiescent_invariant fn qinv(s: S) -> bool` at every terminal state where all actors
//!   have finished.
//! * **Shortest Counterexample Trace:** Breadth-first search over canonical states guarantees
//!   that any violation produces a **minimal-length concurrent interleaving schedule**.

use crate::ast::*;
use crate::diag::Span;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MVal {
    Int(i64),
    Bool(bool),
    Arr(Vec<MVal>),
    Struct(String, BTreeMap<String, MVal>),
    Tuple(Vec<MVal>),
    Unit,
}

impl MVal {
    pub fn display(&self) -> String {
        match self {
            MVal::Int(n) => n.to_string(),
            MVal::Bool(b) => b.to_string(),
            MVal::Arr(xs) => {
                let parts: Vec<String> = xs.iter().map(MVal::display).collect();
                format!("[{}]", parts.join(", "))
            }
            MVal::Struct(_, fields) => {
                let parts: Vec<String> = fields
                    .iter()
                    .map(|(k, v)| format!("{k}: {}", v.display()))
                    .collect();
                format!("{{ {} }}", parts.join(", "))
            }
            MVal::Tuple(xs) => {
                let parts: Vec<String> = xs.iter().map(MVal::display).collect();
                format!("({})", parts.join(", "))
            }
            MVal::Unit => "()".to_string(),
        }
    }

    fn as_int(&self) -> Option<i64> {
        match self {
            MVal::Int(v) => Some(*v),
            MVal::Bool(b) => Some(i64::from(*b)),
            _ => None,
        }
    }

    fn as_bool(&self) -> Option<bool> {
        match self {
            MVal::Bool(b) => Some(*b),
            MVal::Int(v) => Some(*v != 0),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ModelOptions {
    /// Number of concurrent callers / retry attempts (`>= 2` tests concurrent in-flight retries).
    pub actors: usize,
    /// Maximum number of asynchronous `@fault` / `@replay` transitions (e.g. link timeout, handover, packet replay) per run.
    pub max_faults: usize,
    /// Maximum distinct reachable states to explore.
    pub max_states: usize,
    /// Maximum schedule depth.
    pub max_depth: usize,
    /// Optional filter restricting verification to a single `@protocol_state` struct name.
    pub state_filter: Option<String>,
}

impl Default for ModelOptions {
    fn default() -> Self {
        Self {
            actors: 2,
            max_faults: 2,
            max_states: 25_000,
            max_depth: 32,
            state_filter: None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct TraceStep {
    pub action: String,
    pub actor: Option<usize>,
    pub phase: Option<i64>,
    pub token_out: Option<i64>,
    pub state_summary: String,
    pub concurrent_inflight: bool,
}

#[derive(Clone, Debug)]
pub struct ModelViolation {
    pub property: String,
    pub kind: &'static str,
    pub span: Span,
    pub final_state: String,
    pub trace: Vec<TraceStep>,
}

#[derive(Clone, Debug, Default)]
pub struct ModelReport {
    pub state_type: String,
    pub actors: usize,
    pub max_faults: usize,
    pub phases: Vec<String>,
    pub fault_actions: Vec<String>,
    pub invariants_checked: Vec<String>,
    pub explored_states: usize,
    pub explored_transitions: usize,
    pub quiescent_states: usize,
    pub max_depth_reached: usize,
    pub state_space_hash: String,
    pub exhausted: bool,
    pub violation: Option<ModelViolation>,
}

impl ModelReport {
    pub fn passed(&self) -> bool {
        self.violation.is_none() && !self.state_type.is_empty() && self.explored_states > 0
    }

    pub fn to_json(&self, file: &str) -> String {
        let esc = super::json_esc;
        let viol = match &self.violation {
            None => "null".to_string(),
            Some(v) => {
                let steps: Vec<String> = v
                    .trace
                    .iter()
                    .map(|t| {
                        let act = t
                            .actor
                            .map(|a| a.to_string())
                            .unwrap_or_else(|| "null".into());
                        let ph = t
                            .phase
                            .map(|p| p.to_string())
                            .unwrap_or_else(|| "null".into());
                        let tok = t
                            .token_out
                            .map(|x| x.to_string())
                            .unwrap_or_else(|| "null".into());
                        format!(
                            "{{\"action\":\"{}\",\"actor\":{act},\"phase\":{ph},\"token_out\":{tok},\"concurrent_inflight\":{},\"state\":\"{}\"}}",
                            esc(&t.action),
                            t.concurrent_inflight,
                            esc(&t.state_summary)
                        )
                    })
                    .collect();
                format!(
                    "{{\"property\":\"{}\",\"kind\":\"{}\",\"line\":{},\"final_state\":\"{}\",\"trace\":[{}]}}",
                    esc(&v.property),
                    esc(v.kind),
                    v.span.line,
                    esc(&v.final_state),
                    steps.join(",")
                )
            }
        };
        let phases_j: Vec<String> = self
            .phases
            .iter()
            .map(|p| format!("\"{}\"", esc(p)))
            .collect();
        let faults_j: Vec<String> = self
            .fault_actions
            .iter()
            .map(|p| format!("\"{}\"", esc(p)))
            .collect();
        let invs_j: Vec<String> = self
            .invariants_checked
            .iter()
            .map(|p| format!("\"{}\"", esc(p)))
            .collect();
        format!(
            "{{\"file\":\"{}\",\"passed\":{},\"exhausted\":{},\"state_type\":\"{}\",\"actors\":{},\"max_faults\":{},\"explored_states\":{},\"explored_transitions\":{},\"quiescent_states\":{},\"max_depth_reached\":{},\"state_space_hash\":\"{}\",\"phases\":[{}],\"fault_actions\":[{}],\"invariants\":[{}],\"violation\":{viol}}}",
            esc(file),
            self.passed(),
            self.exhausted,
            esc(&self.state_type),
            self.actors,
            self.max_faults,
            self.explored_states,
            self.explored_transitions,
            self.quiescent_states,
            self.max_depth_reached,
            esc(&self.state_space_hash),
            phases_j.join(","),
            faults_j.join(","),
            invs_j.join(",")
        )
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct ActorSlot {
    /// Index into sorted workflow phases (`0..phases.len()`), or `phases.len()` when completed.
    pc: usize,
    /// Per-actor local register carrying the token/receipt returned by the previous phase.
    token: i64,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct SysState {
    shared: MVal,
    actors: Vec<ActorSlot>,
    faults_used: usize,
}

struct EvalEnv<'a> {
    fns: &'a HashMap<String, &'a FnDecl>,
    structs: &'a HashMap<String, Vec<FieldDecl>>,
    consts: &'a HashMap<String, MVal>,
    enums: &'a HashMap<String, Vec<String>>,
}

enum Flow {
    Next,
    Return(MVal),
    Break,
    Continue,
    AssertFailed(String, Span),
}

impl<'a> EvalEnv<'a> {
    fn default_val(&self, ty: &TypeExpr) -> MVal {
        match ty.name.as_str() {
            "bool" => MVal::Bool(false),
            "Array" => {
                let elem = match ty.args.first() {
                    Some(TypeArg::Type(t)) => self.default_val(t),
                    _ => MVal::Int(0),
                };
                let len = match ty.args.get(1) {
                    Some(TypeArg::ConstInt(n)) => (*n).max(0) as usize,
                    _ => 0,
                };
                MVal::Arr(vec![elem; len])
            }
            name => {
                if let Some(fields) = self.structs.get(name) {
                    let mut m = BTreeMap::new();
                    for fd in fields {
                        let v = match &fd.default {
                            Some(e) => self
                                .eval_expr(e, &mut BTreeMap::new())
                                .unwrap_or(MVal::Int(0)),
                            None => self.default_val(&fd.ty),
                        };
                        m.insert(fd.name.clone(), v);
                    }
                    MVal::Struct(name.to_string(), m)
                } else {
                    MVal::Int(0)
                }
            }
        }
    }

    fn call_fn(
        &self,
        f: &FnDecl,
        args: Vec<MVal>,
        inout_slots: &mut [Option<MVal>],
        fuel: usize,
    ) -> Result<MVal, (String, Span)> {
        if fuel == 0 {
            return Ok(MVal::Int(0));
        }
        let mut locals: BTreeMap<String, MVal> = BTreeMap::new();
        for (k, v) in self.consts {
            locals.insert(k.clone(), v.clone());
        }
        for (i, p) in f.params.iter().enumerate() {
            let v = args
                .get(i)
                .cloned()
                .unwrap_or_else(|| self.default_val(&p.ty));
            locals.insert(p.name.clone(), v);
        }
        let ret = match self.exec_stmts(&f.body, &mut locals, fuel - 1) {
            Flow::Return(v) => v,
            Flow::AssertFailed(msg, sp) => return Err((msg, sp)),
            _ => MVal::Unit,
        };
        for (i, p) in f.params.iter().enumerate() {
            if p.mode == ParamMode::Inout {
                if let Some(slot) = inout_slots.get_mut(i) {
                    *slot = locals.get(&p.name).cloned();
                }
            }
        }
        Ok(ret)
    }

    fn exec_stmts(&self, stmts: &[Stmt], env: &mut BTreeMap<String, MVal>, _fuel: usize) -> Flow {
        for s in stmts {
            match s {
                Stmt::Let { name, init, .. } => match self.eval_expr(init, env) {
                    Ok(v) => {
                        env.insert(name.clone(), v);
                    }
                    Err((m, sp)) => return Flow::AssertFailed(m, sp),
                },
                Stmt::TupleLet { names, init, .. } => match self.eval_expr(init, env) {
                    Ok(MVal::Tuple(vs)) => {
                        for (n, v) in names.iter().zip(vs) {
                            env.insert(n.clone(), v);
                        }
                    }
                    Err((m, sp)) => return Flow::AssertFailed(m, sp),
                    _ => {}
                },
                Stmt::Assign {
                    target, op, value, ..
                } => {
                    let rhs = match self.eval_expr(value, env) {
                        Ok(v) => v,
                        Err((m, sp)) => return Flow::AssertFailed(m, sp),
                    };
                    let parts: Vec<&str> = target.split('.').collect();
                    let cur = read_env_path(env, &parts).unwrap_or(MVal::Int(0));
                    let nv = apply_assign_op(*op, cur, rhs);
                    write_env_path(env, &parts, nv);
                }
                Stmt::IndexAssign {
                    target,
                    index,
                    op,
                    value,
                    span,
                } => {
                    let idx = match self.eval_expr(index, env).ok().and_then(|v| v.as_int()) {
                        Some(i) => i,
                        None => continue,
                    };
                    let rhs = match self.eval_expr(value, env) {
                        Ok(v) => v,
                        Err((m, sp)) => return Flow::AssertFailed(m, sp),
                    };
                    let parts: Vec<&str> = target.split('.').collect();
                    if let Some(MVal::Arr(mut xs)) = read_env_path(env, &parts) {
                        if idx < 0 || (idx as usize) >= xs.len() {
                            return Flow::AssertFailed(
                                format!("index {idx} out of bounds (len {})", xs.len()),
                                *span,
                            );
                        }
                        let cur = xs[idx as usize].clone();
                        xs[idx as usize] = apply_assign_op(*op, cur, rhs);
                        write_env_path(env, &parts, MVal::Arr(xs));
                    }
                }
                Stmt::If {
                    cond,
                    then_body,
                    else_body,
                    ..
                } => {
                    let c = match self.eval_expr(cond, env) {
                        Ok(v) => v.as_bool().unwrap_or(false),
                        Err((m, sp)) => return Flow::AssertFailed(m, sp),
                    };
                    let branch = if c { then_body } else { else_body };
                    let fl = self.exec_stmts(branch, env, _fuel);
                    if !matches!(fl, Flow::Next) {
                        return fl;
                    }
                }
                Stmt::Guard {
                    cond, else_body, ..
                } => {
                    let c = match self.eval_expr(cond, env) {
                        Ok(v) => v.as_bool().unwrap_or(false),
                        Err((m, sp)) => return Flow::AssertFailed(m, sp),
                    };
                    if !c {
                        let fl = self.exec_stmts(else_body, env, _fuel);
                        if !matches!(fl, Flow::Next) {
                            return fl;
                        }
                    }
                }
                Stmt::While { cond, body, .. } => {
                    for _ in 0..256 {
                        let c = match self.eval_expr(cond, env) {
                            Ok(v) => v.as_bool().unwrap_or(false),
                            Err((m, sp)) => return Flow::AssertFailed(m, sp),
                        };
                        if !c {
                            break;
                        }
                        match self.exec_stmts(body, env, _fuel) {
                            Flow::Next | Flow::Continue => {}
                            Flow::Break => break,
                            other => return other,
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
                    let lo = self
                        .eval_expr(start, env)
                        .ok()
                        .and_then(|v| v.as_int())
                        .unwrap_or(0);
                    let hi0 = self
                        .eval_expr(end, env)
                        .ok()
                        .and_then(|v| v.as_int())
                        .unwrap_or(0);
                    let hi = if *inclusive { hi0 + 1 } else { hi0 };
                    let mut i = lo;
                    let mut steps = 0usize;
                    while i < hi && steps < 256 {
                        env.insert(var.clone(), MVal::Int(i));
                        match self.exec_stmts(body, env, _fuel) {
                            Flow::Next | Flow::Continue => {}
                            Flow::Break => break,
                            other => return other,
                        }
                        i += 1;
                        steps += 1;
                    }
                }
                Stmt::Match {
                    scrutinee, arms, ..
                } => {
                    let sv = match self.eval_expr(scrutinee, env) {
                        Ok(v) => v,
                        Err((m, sp)) => return Flow::AssertFailed(m, sp),
                    };
                    for arm in arms {
                        let mut arm_env = env.clone();
                        if self.match_pat(&arm.pattern, &sv, &mut arm_env) {
                            let guard_ok = match &arm.guard {
                                Some(g) => match self.eval_expr(g, &mut arm_env) {
                                    Ok(v) => v.as_bool().unwrap_or(false),
                                    Err((m, sp)) => return Flow::AssertFailed(m, sp),
                                },
                                None => true,
                            };
                            if guard_ok {
                                *env = arm_env;
                                let fl = self.exec_stmts(&arm.body, env, _fuel);
                                if !matches!(fl, Flow::Next) {
                                    return fl;
                                }
                                break;
                            }
                        }
                    }
                }
                Stmt::Return { expr, .. } => {
                    let v = match expr {
                        Some(e) => match self.eval_expr(e, env) {
                            Ok(v) => v,
                            Err((m, sp)) => return Flow::AssertFailed(m, sp),
                        },
                        None => MVal::Unit,
                    };
                    return Flow::Return(v);
                }
                Stmt::Break { .. } => return Flow::Break,
                Stmt::Continue { .. } => return Flow::Continue,
                Stmt::Expr { expr, .. } => {
                    if let Err((m, sp)) = self.eval_expr(expr, env) {
                        return Flow::AssertFailed(m, sp);
                    }
                }
                Stmt::GhostBlock { body, .. } => {
                    let fl = self.exec_stmts(body, env, _fuel);
                    if let Flow::AssertFailed(m, sp) = fl {
                        return Flow::AssertFailed(m, sp);
                    }
                }
                _ => {}
            }
        }
        Flow::Next
    }

    fn match_pat(&self, pat: &Pattern, sv: &MVal, env: &mut BTreeMap<String, MVal>) -> bool {
        match pat {
            Pattern::Wildcard(_) => true,
            Pattern::IntLit(n, _) => sv.as_int() == Some(*n),
            Pattern::Range {
                start,
                end,
                inclusive,
                ..
            } => sv.as_int().is_some_and(|x| {
                if *inclusive {
                    x >= *start && x <= *end
                } else {
                    x >= *start && x < *end
                }
            }),
            Pattern::Or(ps, _) => ps.iter().any(|p| self.match_pat(p, sv, env)),
            Pattern::Ident(name, _) => {
                if let Some(c) = self.consts.get(name) {
                    return c == sv;
                }
                if let Some(ord) = self.enum_ord(std::slice::from_ref(name)) {
                    return sv.as_int() == Some(ord);
                }
                env.insert(name.clone(), sv.clone());
                true
            }
            Pattern::Variant { path, .. } => self
                .enum_ord(path)
                .is_some_and(|ord| sv.as_int() == Some(ord)),
            Pattern::BitString { .. } => false,
        }
    }

    fn enum_ord(&self, path: &[String]) -> Option<i64> {
        let var = path.last()?;
        if path.len() >= 2 {
            let en = &path[path.len() - 2];
            let vs = self.enums.get(en)?;
            return vs.iter().position(|x| x == var).map(|i| i as i64);
        }
        for vs in self.enums.values() {
            if let Some(i) = vs.iter().position(|x| x == var) {
                return Some(i as i64);
            }
        }
        None
    }

    fn eval_expr(
        &self,
        e: &Expr,
        env: &mut BTreeMap<String, MVal>,
    ) -> Result<MVal, (String, Span)> {
        match e {
            Expr::IntLit { value, .. } => Ok(MVal::Int(*value)),
            Expr::CharLit { value, .. } => Ok(MVal::Int(*value as i64)),
            Expr::BoolLit { value, .. } => Ok(MVal::Bool(*value)),
            Expr::ArrayLit { elements, .. } => {
                let mut out = Vec::with_capacity(elements.len());
                for x in elements {
                    out.push(self.eval_expr(x, env)?);
                }
                Ok(MVal::Arr(out))
            }
            Expr::Tuple { elements, .. } => {
                let mut out = Vec::with_capacity(elements.len());
                for x in elements {
                    out.push(self.eval_expr(x, env)?);
                }
                Ok(MVal::Tuple(out))
            }
            Expr::Path { segments, .. } => {
                let refs: Vec<&str> = segments.iter().map(String::as_str).collect();
                if let Some(v) = read_env_path(env, &refs) {
                    return Ok(v);
                }
                if segments.len() == 1 {
                    if let Some(c) = self.consts.get(&segments[0]) {
                        return Ok(c.clone());
                    }
                }
                if let Some(ord) = self.enum_ord(segments) {
                    return Ok(MVal::Int(ord));
                }
                Ok(MVal::Int(0))
            }
            Expr::FieldAccess {
                receiver, field, ..
            } => {
                if field == "now" || field == "old" {
                    return self.eval_expr(receiver, env);
                }
                let r = self.eval_expr(receiver, env)?;
                match r {
                    MVal::Struct(_, m) => Ok(m.get(field).cloned().unwrap_or(MVal::Int(0))),
                    MVal::Arr(xs) if field == "len" || field == "length" => {
                        Ok(MVal::Int(xs.len() as i64))
                    }
                    MVal::Tuple(xs) => Ok(field
                        .parse::<usize>()
                        .ok()
                        .and_then(|i| xs.get(i).cloned())
                        .unwrap_or(MVal::Int(0))),
                    _ => Ok(MVal::Int(0)),
                }
            }
            Expr::StructInit {
                path, fields, base, ..
            } => {
                let sname = path.last().cloned().unwrap_or_default();
                let mut m = BTreeMap::new();
                if let Some(b) = base {
                    if let MVal::Struct(_, bm) = self.eval_expr(b, env)? {
                        m = bm;
                    }
                } else if let Some(decls) = self.structs.get(&sname) {
                    for fd in decls {
                        m.insert(fd.name.clone(), self.default_val(&fd.ty));
                    }
                }
                for (k, fe) in fields {
                    m.insert(k.clone(), self.eval_expr(fe, env)?);
                }
                Ok(MVal::Struct(sname, m))
            }
            Expr::Index {
                receiver,
                index,
                span,
            } => {
                let r = self.eval_expr(receiver, env)?;
                let i = self.eval_expr(index, env)?.as_int().unwrap_or(0);
                match r {
                    MVal::Arr(xs) => {
                        if i < 0 || (i as usize) >= xs.len() {
                            Err((
                                format!("array index {i} out of bounds (len {})", xs.len()),
                                *span,
                            ))
                        } else {
                            Ok(xs[i as usize].clone())
                        }
                    }
                    _ => Ok(MVal::Int(0)),
                }
            }
            Expr::UnaryNeg { inner, .. } => {
                let x = self.eval_expr(inner, env)?.as_int().unwrap_or(0);
                Ok(MVal::Int(x.wrapping_neg()))
            }
            Expr::UnaryNot { inner, .. } => match self.eval_expr(inner, env)? {
                MVal::Bool(b) => Ok(MVal::Bool(!b)),
                MVal::Int(x) => Ok(MVal::Int(!x)),
                other => Ok(other),
            },
            Expr::IfExpr {
                cond,
                then_expr,
                else_expr,
                ..
            } => {
                if self.eval_expr(cond, env)?.as_bool().unwrap_or(false) {
                    self.eval_expr(then_expr, env)
                } else {
                    self.eval_expr(else_expr, env)
                }
            }
            Expr::Block { stmts, .. } => {
                if let Some((Stmt::Expr { expr, .. }, init)) = stmts.split_last() {
                    if let Flow::AssertFailed(m, sp) = self.exec_stmts(init, env, 32) {
                        return Err((m, sp));
                    }
                    self.eval_expr(expr, env)
                } else {
                    match self.exec_stmts(stmts, env, 32) {
                        Flow::Return(v) => Ok(v),
                        Flow::AssertFailed(m, sp) => Err((m, sp)),
                        _ => Ok(MVal::Unit),
                    }
                }
            }
            Expr::Binary { op, lhs, rhs, span } => {
                if *op == BinOp::And {
                    let l = self.eval_expr(lhs, env)?.as_bool().unwrap_or(false);
                    return if !l {
                        Ok(MVal::Bool(false))
                    } else {
                        Ok(MVal::Bool(
                            self.eval_expr(rhs, env)?.as_bool().unwrap_or(false),
                        ))
                    };
                }
                if *op == BinOp::Or {
                    let l = self.eval_expr(lhs, env)?.as_bool().unwrap_or(false);
                    return if l {
                        Ok(MVal::Bool(true))
                    } else {
                        Ok(MVal::Bool(
                            self.eval_expr(rhs, env)?.as_bool().unwrap_or(false),
                        ))
                    };
                }
                let l = self.eval_expr(lhs, env)?;
                let r = self.eval_expr(rhs, env)?;
                match op {
                    BinOp::Eq => return Ok(MVal::Bool(l == r)),
                    BinOp::NotEq => return Ok(MVal::Bool(l != r)),
                    _ => {}
                }
                let a = l.as_int().unwrap_or(0);
                let b = r.as_int().unwrap_or(0);
                Ok(match op {
                    BinOp::Add | BinOp::WrapAdd | BinOp::DotAdd => MVal::Int(a.wrapping_add(b)),
                    BinOp::Sub | BinOp::WrapSub | BinOp::DotSub => MVal::Int(a.wrapping_sub(b)),
                    BinOp::Mul | BinOp::WrapMul | BinOp::DotMul => MVal::Int(a.wrapping_mul(b)),
                    BinOp::SatAdd => MVal::Int(a.saturating_add(b)),
                    BinOp::SatSub => MVal::Int(a.saturating_sub(b)),
                    BinOp::SatMul => MVal::Int(a.saturating_mul(b)),
                    BinOp::Div | BinOp::DotDiv => {
                        if b == 0 {
                            return Err(("division by zero".into(), *span));
                        }
                        MVal::Int(a.wrapping_div(b))
                    }
                    BinOp::Rem => {
                        if b == 0 {
                            return Err(("remainder by zero".into(), *span));
                        }
                        MVal::Int(a.wrapping_rem(b))
                    }
                    BinOp::Lt => MVal::Bool(a < b),
                    BinOp::LtEq => MVal::Bool(a <= b),
                    BinOp::Gt => MVal::Bool(a > b),
                    BinOp::GtEq => MVal::Bool(a >= b),
                    BinOp::BitAnd => MVal::Int(a & b),
                    BinOp::BitOr => MVal::Int(a | b),
                    BinOp::BitXor => MVal::Int(a ^ b),
                    BinOp::Shl => MVal::Int(a.wrapping_shl(b as u32)),
                    BinOp::Shr => MVal::Int(a.wrapping_shr(b as u32)),
                    _ => MVal::Int(0),
                })
            }
            Expr::Call {
                callee, args, span, ..
            } => {
                let name = match callee.as_ref() {
                    Expr::Path { segments, .. } => segments.last().cloned().unwrap_or_default(),
                    _ => String::new(),
                };
                if matches!(name.as_str(), "assert" | "ghost_assert") && args.len() == 1 {
                    let ok = self
                        .eval_expr(&args[0].expr, env)?
                        .as_bool()
                        .unwrap_or(false);
                    if !ok {
                        return Err(("assertion failed in concurrent schedule".into(), *span));
                    }
                    return Ok(MVal::Unit);
                }
                if name == "unreachable" {
                    return Err((
                        "reached `unreachable()` in concurrent schedule".into(),
                        *span,
                    ));
                }
                let mut arg_vals = Vec::with_capacity(args.len());
                let mut targets: Vec<Option<Vec<String>>> = Vec::with_capacity(args.len());
                for a in args {
                    arg_vals.push(self.eval_expr(&a.expr, env)?);
                    if a.mode == ArgMode::Inout {
                        if let Expr::Path { segments, .. } = &a.expr {
                            targets.push(Some(segments.clone()));
                        } else {
                            targets.push(None);
                        }
                    } else {
                        targets.push(None);
                    }
                }
                match (name.as_str(), arg_vals.len()) {
                    ("min" | "min_i64", 2) => {
                        return Ok(MVal::Int(
                            arg_vals[0]
                                .as_int()
                                .unwrap_or(0)
                                .min(arg_vals[1].as_int().unwrap_or(0)),
                        ))
                    }
                    ("max" | "max_i64", 2) => {
                        return Ok(MVal::Int(
                            arg_vals[0]
                                .as_int()
                                .unwrap_or(0)
                                .max(arg_vals[1].as_int().unwrap_or(0)),
                        ))
                    }
                    ("abs" | "abs_i64", 1) => {
                        return Ok(MVal::Int(arg_vals[0].as_int().unwrap_or(0).wrapping_abs()))
                    }
                    ("clamp" | "clamp_i64", 3) => {
                        let x = arg_vals[0].as_int().unwrap_or(0);
                        let lo = arg_vals[1].as_int().unwrap_or(0);
                        let hi = arg_vals[2].as_int().unwrap_or(0);
                        return Ok(MVal::Int(x.max(lo).min(hi)));
                    }
                    _ => {}
                }
                if let Some(t) = super::vcgen::int_ty(&name) {
                    if arg_vals.len() == 1 {
                        let x = arg_vals[0].as_int().unwrap_or(0) as i128;
                        if x < t.min || x > t.max {
                            return Err((
                                format!("narrowing conversion `{name}({x})` out of range"),
                                *span,
                            ));
                        }
                        return Ok(MVal::Int(x as i64));
                    }
                }
                if let Some(callee_fn) = self.fns.get(&name) {
                    let mut inout_out = vec![None; arg_vals.len()];
                    let res = self.call_fn(callee_fn, arg_vals, &mut inout_out, 32)?;
                    for (t_opt, v_opt) in targets.into_iter().zip(inout_out) {
                        if let (Some(segs), Some(nv)) = (t_opt, v_opt) {
                            let refs: Vec<&str> = segs.iter().map(String::as_str).collect();
                            write_env_path(env, &refs, nv);
                        }
                    }
                    return Ok(res);
                }
                Ok(MVal::Int(0))
            }
            _ => Ok(MVal::Int(0)),
        }
    }
}

fn read_env_path(env: &BTreeMap<String, MVal>, path: &[&str]) -> Option<MVal> {
    let mut cur = env.get(path[0])?.clone();
    for seg in &path[1..] {
        cur = match cur {
            MVal::Struct(_, m) => m.get(*seg)?.clone(),
            MVal::Tuple(xs) => xs.get(seg.parse::<usize>().ok()?)?.clone(),
            _ => return None,
        };
    }
    Some(cur)
}

fn write_env_path(env: &mut BTreeMap<String, MVal>, path: &[&str], val: MVal) {
    if path.len() == 1 {
        env.insert(path[0].to_string(), val);
        return;
    }
    fn set_in(cur: &mut MVal, rest: &[&str], val: MVal) {
        if rest.is_empty() {
            *cur = val;
            return;
        }
        if let MVal::Struct(_, m) = cur {
            if let Some(f) = m.get_mut(rest[0]) {
                set_in(f, &rest[1..], val);
            }
        }
    }
    if let Some(root) = env.get_mut(path[0]) {
        set_in(root, &path[1..], val);
    }
}

fn apply_assign_op(op: AssignOp, cur: MVal, rhs: MVal) -> MVal {
    if op == AssignOp::Assign {
        return rhs;
    }
    let a = cur.as_int().unwrap_or(0);
    let b = rhs.as_int().unwrap_or(0);
    MVal::Int(match op {
        AssignOp::AddAssign => a.wrapping_add(b),
        AssignOp::SubAssign => a.wrapping_sub(b),
        AssignOp::MulAssign => a.wrapping_mul(b),
        AssignOp::DivAssign => {
            if b == 0 {
                0
            } else {
                a.wrapping_div(b)
            }
        }
        AssignOp::BitAndAssign => a & b,
        AssignOp::BitOrAssign => a | b,
        AssignOp::BitXorAssign => a ^ b,
        AssignOp::ShlAssign => a.wrapping_shl(b as u32),
        AssignOp::ShrAssign => a.wrapping_shr(b as u32),
        AssignOp::Assign => b,
    })
}

fn attr_int(a: &Attribute, key: &str) -> Option<i64> {
    for (lbl, e) in &a.args {
        if lbl.as_deref() == Some(key) || (lbl.is_none() && key == "phase") {
            if let Expr::IntLit { value, .. } = e {
                return Some(*value);
            }
        }
    }
    None
}

/// Exhaustively explores the primary (or filtered) protocol state machine in `module`.
pub fn check_protocol_model(module: &Module, opts: &ModelOptions) -> ModelReport {
    let mut reps = check_protocol_models(module, opts);
    if let Some(failed_idx) = reps.iter().position(|r| !r.passed()) {
        return reps.swap_remove(failed_idx);
    }
    reps.into_iter().next().unwrap_or_default()
}

/// Exhaustively explores all `@protocol_state` concurrent retry / fault state machines in `module`
/// (supporting multi-domain files covering spaceflight CCSDS, aviation CPDLC, SIL-4 rail ETCS,
/// medical bolus lockouts, and enterprise EFT in a single module).
pub fn check_protocol_models(module: &Module, opts: &ModelOptions) -> Vec<ModelReport> {
    let mut fns: HashMap<String, &FnDecl> = HashMap::new();
    let mut structs: HashMap<String, Vec<FieldDecl>> = HashMap::new();
    let mut type_invs: HashMap<String, (Vec<Expr>, Span)> = HashMap::new();
    let mut enums: HashMap<String, Vec<String>> = HashMap::new();
    let mut explicit_state_tys: Vec<String> = Vec::new();

    for item in &module.items {
        match item {
            Item::FnDecl(f) => {
                fns.insert(f.name.clone(), f);
            }
            Item::TypeDecl {
                attrs,
                name,
                body: TypeDefBody::Struct(fields),
                invariants,
                span,
                ..
            } => {
                structs.insert(name.clone(), fields.clone());
                if !invariants.is_empty() {
                    type_invs.insert(name.clone(), (invariants.clone(), *span));
                }
                if attrs.iter().any(|a| a.name == "protocol_state")
                    && !explicit_state_tys.contains(name)
                {
                    explicit_state_tys.push(name.clone());
                }
            }
            Item::EnumDecl { name, variants, .. } => {
                enums.insert(
                    name.clone(),
                    variants.iter().map(|v| v.name.clone()).collect(),
                );
            }
            _ => {}
        }
    }

    let mut consts: HashMap<String, MVal> = HashMap::new();
    for item in &module.items {
        if let Item::ConstDecl { name, value, .. } = item {
            let v_opt = {
                let tmp_eval = EvalEnv {
                    fns: &fns,
                    structs: &structs,
                    consts: &consts,
                    enums: &enums,
                };
                tmp_eval.eval_expr(value, &mut BTreeMap::new()).ok()
            };
            if let Some(v) = v_opt {
                consts.insert(name.clone(), v);
            }
        }
    }
    let eval = EvalEnv {
        fns: &fns,
        structs: &structs,
        consts: &consts,
        enums: &enums,
    };

    // Discover candidate state types if `@protocol_state` was not explicitly written.
    let mut state_tys = explicit_state_tys;
    if state_tys.is_empty() {
        for item in &module.items {
            let Item::FnDecl(f) = item else { continue };
            let candidate = if f
                .attrs
                .iter()
                .any(|a| matches!(a.name.as_str(), "step" | "fault" | "replay"))
            {
                f.params.first().map(|p| p.ty.name.clone())
            } else if f.attrs.iter().any(|a| a.name == "protocol_init") {
                f.ret_ty.as_ref().map(|t| t.name.clone())
            } else {
                None
            };
            if let Some(st) = candidate {
                if structs.contains_key(&st) && !state_tys.contains(&st) {
                    state_tys.push(st);
                }
            }
        }
    }
    if state_tys.is_empty() {
        if let Some(st) = module.items.iter().find_map(|it| match it {
            Item::FnDecl(f) => f
                .params
                .first()
                .filter(|p| p.mode == ParamMode::Inout && structs.contains_key(&p.ty.name))
                .map(|p| p.ty.name.clone()),
            _ => None,
        }) {
            state_tys.push(st);
        }
    }
    if let Some(ref flt) = opts.state_filter {
        state_tys.retain(|s| s == flt);
    }
    if state_tys.is_empty() {
        return Vec::new();
    }

    let mut reports = Vec::with_capacity(state_tys.len());
    for state_ty in state_tys {
        if !structs.contains_key(&state_ty) {
            continue;
        }
        reports.push(explore_single_state_ty(
            module, &eval, &structs, &type_invs, &state_ty, opts,
        ));
    }
    reports
}

fn explore_single_state_ty<'a>(
    module: &'a Module,
    eval: &EvalEnv<'a>,
    structs: &HashMap<String, Vec<FieldDecl>>,
    type_invs: &HashMap<String, (Vec<Expr>, Span)>,
    state_ty: &str,
    opts: &ModelOptions,
) -> ModelReport {
    let _ = structs;
    // Partition phased steps (`@step(phase: k)`), fault/replay steps (`@fault`, `@replay`, or
    // unphased `@step`), initializer (`@protocol_init`), and invariants matching `state_ty`.
    let mut phased_steps: Vec<(i64, &FnDecl)> = Vec::new();
    let mut fault_steps: Vec<&FnDecl> = Vec::new();
    let mut init_fn: Option<&FnDecl> = None;
    let mut always_invs: Vec<&FnDecl> = Vec::new();
    let mut quiescent_invs: Vec<&FnDecl> = Vec::new();

    let takes_state =
        |f: &FnDecl| -> bool { f.params.first().is_some_and(|p| p.ty.name == state_ty) };

    for item in &module.items {
        let Item::FnDecl(f) = item else { continue };
        if f.attrs.iter().any(|a| a.name == "protocol_init")
            && f.ret_ty.as_ref().is_some_and(|t| t.name == state_ty)
        {
            init_fn = Some(f);
        }
        if f.attrs.iter().any(|a| a.name == "protocol_invariant") && takes_state(f) {
            always_invs.push(f);
        }
        if f.attrs.iter().any(|a| a.name == "quiescent_invariant") && takes_state(f) {
            quiescent_invs.push(f);
        }
        if !takes_state(f) {
            continue;
        }
        if let Some(sa) = f.attrs.iter().find(|a| a.name == "step") {
            match attr_int(sa, "phase") {
                Some(ph) => phased_steps.push((ph, f)),
                None => fault_steps.push(f),
            }
        } else if f
            .attrs
            .iter()
            .any(|a| a.name == "fault" || a.name == "replay")
        {
            fault_steps.push(f);
        }
    }
    phased_steps.sort_by_key(|(p, _)| *p);

    if phased_steps.is_empty() && fault_steps.is_empty() {
        for item in &module.items {
            if let Item::FnDecl(f) = item {
                if f.params
                    .first()
                    .is_some_and(|p| p.mode == ParamMode::Inout && p.ty.name == state_ty)
                {
                    phased_steps.push((phased_steps.len() as i64 + 1, f));
                }
            }
        }
    }

    let init_shared = match init_fn {
        Some(f) => eval
            .call_fn(f, Vec::new(), &mut [], 64)
            .unwrap_or_else(|_| default_struct(eval, state_ty)),
        None => default_struct(eval, state_ty),
    };

    let n_actors = if phased_steps.is_empty() {
        0
    } else {
        opts.actors.max(1)
    };
    let start = SysState {
        shared: init_shared.clone(),
        actors: vec![ActorSlot { pc: 0, token: 0 }; n_actors],
        faults_used: 0,
    };

    let mut inv_names: Vec<String> = Vec::new();
    if type_invs.contains_key(state_ty) {
        inv_names.push(format!("{state_ty}::type_invariant"));
    }
    for f in &always_invs {
        inv_names.push(f.name.clone());
    }
    for f in &quiescent_invs {
        inv_names.push(format!("{} (quiescent)", f.name));
    }

    let mut rep = ModelReport {
        state_type: state_ty.to_string(),
        actors: n_actors,
        max_faults: opts.max_faults,
        phases: phased_steps
            .iter()
            .map(|(p, f)| format!("phase {p}: {}", f.name))
            .collect(),
        fault_actions: fault_steps.iter().map(|f| f.name.clone()).collect(),
        invariants_checked: inv_names,
        ..ModelReport::default()
    };

    let init_step = TraceStep {
        action: init_fn
            .map(|f| f.name.clone())
            .unwrap_or_else(|| format!("{state_ty}::default")),
        actor: None,
        phase: None,
        token_out: None,
        state_summary: init_shared.display(),
        concurrent_inflight: false,
    };

    // BFS over canonical states: parent map reconstructs exact minimal trace on failure.
    let mut visited: HashSet<SysState> = HashSet::new();
    let mut states: Vec<SysState> = vec![start.clone()];
    let mut parents: Vec<Option<(usize, TraceStep)>> = vec![None];
    let mut depths: Vec<usize> = vec![0];
    visited.insert(start);
    let mut queue: VecDeque<usize> = VecDeque::from([0usize]);

    let build_trace = |idx: usize,
                       parents: &[Option<(usize, TraceStep)>],
                       last_step: Option<TraceStep>|
     -> Vec<TraceStep> {
        let mut rev = Vec::new();
        if let Some(ls) = last_step {
            rev.push(ls);
        }
        let mut cur = idx;
        while let Some((p, ref st)) = parents[cur] {
            rev.push(st.clone());
            cur = p;
        }
        rev.push(init_step.clone());
        rev.reverse();
        rev
    };

    let check_state_invs =
        |st: &SysState, quiescent: bool| -> Option<(String, &'static str, Span)> {
            if let Some((exprs, sp)) = type_invs.get(state_ty) {
                if let MVal::Struct(_, fields) = &st.shared {
                    let mut env = fields.clone();
                    env.insert("self".into(), st.shared.clone());
                    for (k, v) in fields {
                        env.insert(format!("self.{k}"), v.clone());
                    }
                    for e in exprs {
                        match eval.eval_expr(e, &mut env) {
                            Ok(v) if v.as_bool() == Some(true) => {}
                            _ => {
                                return Some((
                                    format!("type invariant on `{state_ty}`"),
                                    "type_invariant",
                                    *sp,
                                ))
                            }
                        }
                    }
                }
            }
            for inv_fn in &always_invs {
                match eval.call_fn(inv_fn, vec![st.shared.clone()], &mut [None], 64) {
                    Ok(v) if v.as_bool() == Some(true) => {}
                    _ => return Some((inv_fn.name.clone(), "protocol_invariant", inv_fn.span)),
                }
            }
            if quiescent {
                for q_fn in &quiescent_invs {
                    match eval.call_fn(q_fn, vec![st.shared.clone()], &mut [None], 64) {
                        Ok(v) if v.as_bool() == Some(true) => {}
                        _ => {
                            return Some((
                                format!("{} (quiescent)", q_fn.name),
                                "quiescent_invariant",
                                q_fn.span,
                            ))
                        }
                    }
                }
            }
            None
        };

    while let Some(idx) = queue.pop_front() {
        let cur = states[idx].clone();
        let depth = depths[idx];
        rep.max_depth_reached = rep.max_depth_reached.max(depth);
        let all_done = cur.actors.iter().all(|a| a.pc >= phased_steps.len());
        if all_done {
            rep.quiescent_states += 1;
        }
        if let Some((prop, kind, sp)) = check_state_invs(&cur, all_done) {
            rep.explored_states = states.len();
            rep.violation = Some(ModelViolation {
                property: prop,
                kind,
                span: sp,
                final_state: cur.shared.display(),
                trace: build_trace(idx, &parents, None),
            });
            return rep;
        }
        if depth >= opts.max_depth {
            continue;
        }

        // 1. Interleave every runnable actor at its next phase.
        let any_midflight = cur
            .actors
            .iter()
            .enumerate()
            .filter(|(_, a)| a.pc > 0 && a.pc < phased_steps.len())
            .map(|(i, _)| i)
            .collect::<Vec<_>>();

        for actor_idx in 0..cur.actors.len() {
            let slot = &cur.actors[actor_idx];
            if slot.pc >= phased_steps.len() {
                continue;
            }
            let (phase_no, step_fn) = phased_steps[slot.pc];
            let actor_id = (actor_idx + 1) as i64;
            let call_args = build_step_args(eval, step_fn, &cur.shared, actor_id, slot.token);
            let mut inout_out = vec![None; call_args.len()];
            rep.explored_transitions += 1;
            let other_inflight = any_midflight.iter().any(|&o| o != actor_idx);
            match eval.call_fn(step_fn, call_args, &mut inout_out, 64) {
                Err((msg, sp)) => {
                    let bad_step = TraceStep {
                        action: format!("{} ({msg})", step_fn.name),
                        actor: Some(actor_idx + 1),
                        phase: Some(phase_no),
                        token_out: None,
                        state_summary: cur.shared.display(),
                        concurrent_inflight: other_inflight,
                    };
                    rep.explored_states = states.len();
                    rep.violation = Some(ModelViolation {
                        property: msg,
                        kind: "step_assertion",
                        span: sp,
                        final_state: cur.shared.display(),
                        trace: build_trace(idx, &parents, Some(bad_step)),
                    });
                    return rep;
                }
                Ok(ret) => {
                    let next_shared = inout_out
                        .first()
                        .and_then(|x| x.clone())
                        .unwrap_or_else(|| cur.shared.clone());
                    let next_tok = ret.as_int().unwrap_or(slot.token);
                    let mut next_actors = cur.actors.clone();
                    next_actors[actor_idx] = ActorSlot {
                        pc: slot.pc + 1,
                        token: next_tok,
                    };
                    let next_state = SysState {
                        shared: next_shared.clone(),
                        actors: next_actors,
                        faults_used: cur.faults_used,
                    };
                    let tstep = TraceStep {
                        action: step_fn.name.clone(),
                        actor: Some(actor_idx + 1),
                        phase: Some(phase_no),
                        token_out: Some(next_tok),
                        state_summary: next_shared.display(),
                        concurrent_inflight: other_inflight,
                    };
                    if visited.insert(next_state.clone()) {
                        if states.len() >= opts.max_states {
                            rep.explored_states = states.len();
                            rep.exhausted = false;
                            return rep;
                        }
                        let nidx = states.len();
                        states.push(next_state);
                        parents.push(Some((idx, tstep)));
                        depths.push(depth + 1);
                        queue.push_back(nidx);
                    }
                }
            }
        }

        // 2. Interleave asynchronous environment / fault transitions (`@fault`, e.g. lease expiry).
        if cur.faults_used < opts.max_faults {
            for fault_fn in &fault_steps {
                let call_args = build_step_args(eval, fault_fn, &cur.shared, 0, 0);
                let mut inout_out = vec![None; call_args.len()];
                rep.explored_transitions += 1;
                match eval.call_fn(fault_fn, call_args, &mut inout_out, 64) {
                    Err((msg, sp)) => {
                        let bad_step = TraceStep {
                            action: format!("{} ({msg})", fault_fn.name),
                            actor: None,
                            phase: None,
                            token_out: None,
                            state_summary: cur.shared.display(),
                            concurrent_inflight: !any_midflight.is_empty(),
                        };
                        rep.explored_states = states.len();
                        rep.violation = Some(ModelViolation {
                            property: msg,
                            kind: "fault_assertion",
                            span: sp,
                            final_state: cur.shared.display(),
                            trace: build_trace(idx, &parents, Some(bad_step)),
                        });
                        return rep;
                    }
                    Ok(_) => {
                        let next_shared = inout_out
                            .first()
                            .and_then(|x| x.clone())
                            .unwrap_or_else(|| cur.shared.clone());
                        let next_state = SysState {
                            shared: next_shared.clone(),
                            actors: cur.actors.clone(),
                            faults_used: cur.faults_used + 1,
                        };
                        let tstep = TraceStep {
                            action: format!("fault:{}", fault_fn.name),
                            actor: None,
                            phase: None,
                            token_out: None,
                            state_summary: next_shared.display(),
                            concurrent_inflight: !any_midflight.is_empty(),
                        };
                        if visited.insert(next_state.clone()) {
                            if states.len() >= opts.max_states {
                                rep.explored_states = states.len();
                                rep.exhausted = false;
                                return rep;
                            }
                            let nidx = states.len();
                            states.push(next_state);
                            parents.push(Some((idx, tstep)));
                            depths.push(depth + 1);
                            queue.push_back(nidx);
                        }
                    }
                }
            }
        }
    }

    rep.explored_states = states.len();
    rep.exhausted = true;
    let mut digest_buf = format!(
        "apsis-model-v1|{}|{}|{}|{}",
        rep.state_type, rep.actors, rep.explored_states, rep.explored_transitions
    );
    for s in states.iter().take(64) {
        digest_buf.push('|');
        digest_buf.push_str(&s.shared.display());
    }
    let h = crate::sha256::hex_encode(&crate::sha256::sha256(digest_buf.as_bytes()));
    rep.state_space_hash = format!("ss:{}", &h[..24]);
    rep
}

fn default_struct(eval: &EvalEnv<'_>, name: &str) -> MVal {
    eval.default_val(&TypeExpr {
        is_linear: false,
        is_dyn: false,
        name: name.to_string(),
        args: Vec::new(),
        refinement: None,
        span: Span::default(),
    })
}

fn build_step_args(
    eval: &EvalEnv<'_>,
    f: &FnDecl,
    shared: &MVal,
    actor_id: i64,
    token: i64,
) -> Vec<MVal> {
    let mut out = Vec::with_capacity(f.params.len());
    for (i, p) in f.params.iter().enumerate() {
        if i == 0 {
            out.push(shared.clone());
        } else if i == 1 {
            out.push(MVal::Int(actor_id));
        } else if i == 2 {
            out.push(MVal::Int(token));
        } else {
            out.push(eval.default_val(&p.ty));
        }
    }
    out
}
