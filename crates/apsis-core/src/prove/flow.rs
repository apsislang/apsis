//! Sound information-flow analysis for SPARK-style `Depends` contracts.
//!
//! ```text
//! @depends(a, b)                              // result depends only on a, b
//! @depends(result: [a, b], counter: [counter, step])
//! @depends(result: [])                        // result depends on no input
//! ```
//! Each output (the return value and every `inout` parameter) may only be influenced
//! by its declared inputs. Influence includes data flow *and* control flow: branch
//! conditions, loop conditions, `match` scrutinees, and — crucially — any condition
//! guarding an early `return`/`break`/`continue`, which taints everything after it.
//! Loops are iterated to a fixpoint. Calls use the callee's own `@depends` contract when
//! present (modular), otherwise every output of the call depends on every argument.

use crate::ast::*;
use crate::diag::Span;
use std::collections::{BTreeMap, BTreeSet, HashMap};

type Deps = BTreeSet<String>;

#[derive(Clone, Debug)]
pub struct FlowViolation {
    pub output: String,
    pub input: String,
    pub span: Span,
}

#[derive(Clone, Debug, Default)]
pub struct FlowResult {
    pub checked_outputs: usize,
    pub violations: Vec<FlowViolation>,
    pub declared: bool,
}

/// Parses a `@depends` attribute into `output -> allowed inputs`.
pub fn parse_depends(f: &FnDecl) -> Option<(BTreeMap<String, Deps>, Span)> {
    let attr = f.attrs.iter().find(|a| a.name == "depends")?;
    let mut map: BTreeMap<String, Deps> = BTreeMap::new();
    let mut legacy: Deps = BTreeSet::new();
    let mut any_labeled = false;
    fn names(e: &Expr, out: &mut Deps) {
        match e {
            Expr::Path { segments, .. } => {
                if let Some(s) = segments.first() {
                    if s != "null" {
                        out.insert(s.clone());
                    }
                }
            }
            Expr::ArrayLit { elements, .. } | Expr::Tuple { elements, .. } => {
                elements.iter().for_each(|x| names(x, out))
            }
            _ => {}
        }
    }
    for (label, e) in &attr.args {
        match label {
            Some(out) => {
                any_labeled = true;
                let mut s = BTreeSet::new();
                names(e, &mut s);
                map.entry(out.clone()).or_default().extend(s);
            }
            None => names(e, &mut legacy),
        }
    }
    if !any_labeled || !legacy.is_empty() {
        map.entry("result".into()).or_default().extend(legacy);
    }
    Some((map, attr.span))
}

struct Flow<'a> {
    fns: &'a HashMap<String, &'a FnDecl>,
    inputs: Deps,
    result: Deps,
    inout_out: BTreeMap<String, Deps>,
    inout_names: Vec<String>,
    /// Conditions guarding an abrupt exit seen so far (monotone).
    reach: Deps,
}

impl<'a> Flow<'a> {
    fn expr(&mut self, e: &Expr, env: &mut BTreeMap<String, Deps>, pc: &Deps) -> Deps {
        let mut out = Deps::new();
        match e {
            Expr::Path { segments, .. } => {
                if let Some(d) = env.get(&segments[0]) {
                    out.extend(d.iter().cloned());
                }
            }
            Expr::FieldAccess {
                receiver, field, ..
            } => {
                if field == "old" {
                    if let Some(p) = match receiver.as_ref() {
                        Expr::Path { segments, .. } => segments.first(),
                        _ => None,
                    } {
                        if self.inputs.contains(p) {
                            out.insert(p.clone());
                        }
                    }
                } else {
                    out = self.expr(receiver, env, pc);
                }
            }
            Expr::Call { callee, args, .. } => {
                let name = match callee.as_ref() {
                    Expr::Path { segments, .. } => segments.join("."),
                    _ => String::new(),
                };
                if name == "old" && args.len() == 1 {
                    if let Expr::Path { segments, .. } = &args[0].expr {
                        if self.inputs.contains(&segments[0]) {
                            out.insert(segments[0].clone());
                        }
                    }
                    return out;
                }
                if matches!(
                    name.as_str(),
                    "assert" | "assume" | "loop_invariant" | "loop_variant" | "ghost_assert"
                ) {
                    return out;
                }
                if matches!(name.as_str(), "forall" | "exists") && args.len() == 3 {
                    out.extend(self.expr(&args[0].expr, env, pc));
                    out.extend(self.expr(&args[1].expr, env, pc));
                    if let Expr::Closure { params, body, .. } = &args[2].expr {
                        let mut sub_env = env.clone();
                        for p in params {
                            sub_env.insert(p.clone(), BTreeSet::new());
                        }
                        out.extend(self.expr(body, &mut sub_env, pc));
                    }
                    return out;
                }
                out = self.call(&name, args, env, pc);
            }
            Expr::MethodCall { receiver, args, .. } => {
                out.extend(self.expr(receiver, env, pc));
                let mut all = out.clone();
                for a in args {
                    all.extend(self.expr(&a.expr, env, pc));
                }
                if let Expr::Path { segments, .. } = receiver.as_ref() {
                    let mut nd = all.clone();
                    nd.extend(pc.iter().cloned());
                    nd.extend(self.reach.iter().cloned());
                    env.entry(segments[0].clone()).or_default().extend(nd);
                }
                out = all;
            }
            Expr::Closure { .. } => {}
            Expr::IfExpr {
                cond,
                then_expr,
                else_expr,
                ..
            } => {
                let c = self.expr(cond, env, pc);
                let mut pc2 = pc.clone();
                pc2.extend(c.iter().cloned());
                out.extend(c);
                out.extend(self.expr(then_expr, env, &pc2));
                out.extend(self.expr(else_expr, env, &pc2));
            }
            Expr::MatchExpr {
                scrutinee, arms, ..
            } => {
                let s = self.expr(scrutinee, env, pc);
                let mut pc2 = pc.clone();
                pc2.extend(s.iter().cloned());
                out.extend(s.iter().cloned());
                for arm in arms {
                    bind_pattern(&arm.pattern, &s, env);
                    if let Some(g) = &arm.guard {
                        let gd = self.expr(g, env, &pc2);
                        pc2.extend(gd.iter().cloned());
                        out.extend(gd);
                    }
                    out.extend(self.block_value(&arm.body, env, &pc2));
                }
            }
            Expr::Block { stmts, .. } => out = self.block_value(stmts, env, pc),
            _ => {
                // generic: union over all sub-expressions
                for_each_subexpr(e, &mut |x| {
                    let d = self.expr(x, env, pc);
                    out.extend(d);
                });
            }
        }
        out
    }

    fn block_value(&mut self, body: &[Stmt], env: &mut BTreeMap<String, Deps>, pc: &Deps) -> Deps {
        let mut out = Deps::new();
        if let Some((last, init)) = body.split_last() {
            self.stmts(init, env, pc);
            match last {
                Stmt::Expr { expr, .. } => out = self.expr(expr, env, pc),
                other => self.stmts(std::slice::from_ref(other), env, pc),
            }
        }
        out
    }

    fn call(
        &mut self,
        name: &str,
        args: &[CallArg],
        env: &mut BTreeMap<String, Deps>,
        pc: &Deps,
    ) -> Deps {
        let arg_deps: Vec<Deps> = args.iter().map(|a| self.expr(&a.expr, env, pc)).collect();
        let all: Deps = arg_deps.iter().flatten().cloned().collect();
        let callee = self.fns.get(name).copied();
        let contract = callee.and_then(parse_depends);
        let param_index = |p: &str| callee.and_then(|f| f.params.iter().position(|q| q.name == p));
        let deps_of_output = |out: &str| -> Deps {
            match (&contract, callee) {
                (Some((m, _)), Some(_)) => match m.get(out) {
                    Some(ins) => ins
                        .iter()
                        .filter_map(|i| param_index(i))
                        .filter_map(|i| arg_deps.get(i))
                        .flatten()
                        .cloned()
                        .collect(),
                    None => all.clone(),
                },
                _ => all.clone(),
            }
        };
        // inout arguments receive new values
        for (i, a) in args.iter().enumerate() {
            if a.mode == ArgMode::Inout {
                if let Expr::Path { segments, .. } = &a.expr {
                    let pname = callee
                        .and_then(|f| f.params.get(i))
                        .map(|p| p.name.clone())
                        .unwrap_or_default();
                    let mut nd = deps_of_output(&pname);
                    nd.extend(pc.iter().cloned());
                    nd.extend(self.reach.iter().cloned());
                    env.insert(segments[0].clone(), nd);
                }
            }
        }
        deps_of_output("result")
    }

    fn assign(
        &mut self,
        target: &str,
        d: Deps,
        env: &mut BTreeMap<String, Deps>,
        pc: &Deps,
        strong: bool,
    ) {
        let mut nd = d;
        nd.extend(pc.iter().cloned());
        nd.extend(self.reach.iter().cloned());
        let base = target.split('.').next().unwrap_or(target).to_string();
        if strong && !target.contains('.') {
            env.insert(base, nd);
        } else {
            env.entry(base).or_default().extend(nd);
        }
    }

    fn record_exit(&mut self, env: &BTreeMap<String, Deps>, pc: &Deps) {
        for p in self.inout_names.clone() {
            let mut d = env.get(&p).cloned().unwrap_or_default();
            d.extend(pc.iter().cloned());
            d.extend(self.reach.iter().cloned());
            self.inout_out.entry(p).or_default().extend(d);
        }
    }

    fn may_exit(stmts: &[Stmt]) -> bool {
        stmts.iter().any(|s| match s {
            Stmt::Return { .. } | Stmt::Break { .. } | Stmt::Continue { .. } => true,
            Stmt::If {
                then_body, else_body, ..
            } => Self::may_exit(then_body) || Self::may_exit(else_body),
            Stmt::Guard { .. } => true,
            Stmt::Match { arms, .. } => arms.iter().any(|a| Self::may_exit(&a.body)),
            Stmt::While { body, .. } | Stmt::ForRange { body, .. } | Stmt::ForIn { body, .. } => {
                // break/continue inside nested loops stay local, returns escape
                body.iter().any(|b| matches!(b, Stmt::Return { .. })) || Self::has_return(body)
            }
            Stmt::Expr { expr, .. } => matches!(expr.as_ref(), Expr::Call { callee, .. } if matches!(callee.as_ref(), Expr::Path { segments, .. } if segments[0] == "unreachable")),
            _ => false,
        })
    }

    fn has_return(stmts: &[Stmt]) -> bool {
        stmts.iter().any(|s| match s {
            Stmt::Return { .. } => true,
            Stmt::If {
                then_body,
                else_body,
                ..
            } => Self::has_return(then_body) || Self::has_return(else_body),
            Stmt::Match { arms, .. } => arms.iter().any(|a| Self::has_return(&a.body)),
            Stmt::While { body, .. } | Stmt::ForRange { body, .. } | Stmt::ForIn { body, .. } => {
                Self::has_return(body)
            }
            Stmt::Guard { else_body, .. } => Self::has_return(else_body),
            _ => false,
        })
    }

    fn join(a: &mut BTreeMap<String, Deps>, b: &BTreeMap<String, Deps>) {
        for (k, v) in b {
            a.entry(k.clone()).or_default().extend(v.iter().cloned());
        }
    }

    fn stmts(&mut self, stmts: &[Stmt], env: &mut BTreeMap<String, Deps>, pc: &Deps) {
        for s in stmts {
            match s {
                Stmt::Let { name, init, .. } => {
                    let d = self.expr(init, env, pc);
                    self.assign(name, d, env, pc, true);
                }
                Stmt::TupleLet { names, init, .. } | Stmt::ArrayLet { names, init, .. } => {
                    let d = self.expr(init, env, pc);
                    for n in names {
                        self.assign(n, d.clone(), env, pc, true);
                    }
                }
                Stmt::BitLet { segments, init, .. } => {
                    let d = self.expr(init, env, pc);
                    for (n, _, _) in segments {
                        self.assign(n, d.clone(), env, pc, true);
                    }
                }
                Stmt::Assign {
                    target, op, value, ..
                } => {
                    let mut d = self.expr(value, env, pc);
                    if *op != AssignOp::Assign {
                        if let Some(cur) = env.get(target.split('.').next().unwrap_or("")) {
                            d.extend(cur.iter().cloned());
                        }
                    }
                    self.assign(target, d, env, pc, *op == AssignOp::Assign);
                }
                Stmt::IndexAssign {
                    target,
                    index,
                    value,
                    ..
                } => {
                    let mut d = self.expr(index, env, pc);
                    d.extend(self.expr(value, env, pc));
                    self.assign(target, d, env, pc, false);
                }
                Stmt::MultiIndexAssign {
                    target,
                    indices,
                    value,
                    ..
                } => {
                    let mut d = self.expr(value, env, pc);
                    for i in indices {
                        d.extend(self.expr(i, env, pc));
                    }
                    self.assign(target, d, env, pc, false);
                }
                Stmt::DynamicFieldAssign {
                    target,
                    field_var,
                    value,
                    ..
                } => {
                    let mut d = self.expr(value, env, pc);
                    d.extend(env.get(field_var).cloned().unwrap_or_default());
                    self.assign(target, d, env, pc, false);
                }
                Stmt::If {
                    cond,
                    then_body,
                    else_body,
                    ..
                } => {
                    let c = self.expr(cond, env, pc);
                    let mut pc2 = pc.clone();
                    pc2.extend(c.iter().cloned());
                    let mut e2 = env.clone();
                    self.stmts(then_body, env, &pc2);
                    self.stmts(else_body, &mut e2, &pc2);
                    Self::join(env, &e2);
                    if Self::may_exit(then_body) || Self::may_exit(else_body) {
                        self.reach.extend(c);
                    }
                }
                Stmt::Guard {
                    cond, else_body, ..
                } => {
                    let c = self.expr(cond, env, pc);
                    let mut pc2 = pc.clone();
                    pc2.extend(c.iter().cloned());
                    let mut e2 = env.clone();
                    self.stmts(else_body, &mut e2, &pc2);
                    Self::join(env, &e2);
                    self.reach.extend(c);
                }
                Stmt::While { cond, body, .. } => {
                    for _ in 0..64 {
                        let before = (env.clone(), self.reach.clone(), self.result.clone());
                        let c = self.expr(cond, env, pc);
                        let mut pc2 = pc.clone();
                        pc2.extend(c.iter().cloned());
                        // loop termination is control dependent on the condition
                        self.reach.extend(c.iter().cloned());
                        let mut e2 = env.clone();
                        self.stmts(body, &mut e2, &pc2);
                        Self::join(env, &e2);
                        if (env.clone(), self.reach.clone(), self.result.clone()) == before {
                            break;
                        }
                    }
                }
                Stmt::ForRange {
                    var,
                    start,
                    end,
                    body,
                    ..
                } => {
                    let mut b = self.expr(start, env, pc);
                    b.extend(self.expr(end, env, pc));
                    self.loop_body(var, b, body, env, pc);
                }
                Stmt::ForIn {
                    var, iter, body, ..
                } => {
                    let b = self.expr(iter, env, pc);
                    self.loop_body(var, b, body, env, pc);
                }
                Stmt::Match {
                    scrutinee, arms, ..
                } => {
                    let sd = self.expr(scrutinee, env, pc);
                    let mut pc2 = pc.clone();
                    pc2.extend(sd.iter().cloned());
                    let start = env.clone();
                    let mut any_exit = false;
                    for arm in arms {
                        let mut e2 = start.clone();
                        bind_pattern(&arm.pattern, &sd, &mut e2);
                        let mut pca = pc2.clone();
                        if let Some(g) = &arm.guard {
                            pca.extend(self.expr(g, &mut e2, &pc2));
                        }
                        self.stmts(&arm.body, &mut e2, &pca);
                        any_exit |= Self::may_exit(&arm.body);
                        Self::join(env, &e2);
                    }
                    if any_exit {
                        self.reach.extend(sd);
                    }
                }
                Stmt::Return { expr, .. } => {
                    if let Some(e) = expr {
                        let mut d = self.expr(e, env, pc);
                        d.extend(pc.iter().cloned());
                        d.extend(self.reach.iter().cloned());
                        self.result.extend(d);
                    }
                    self.record_exit(env, pc);
                }
                Stmt::Break { .. } | Stmt::Continue { .. } => {}
                Stmt::Defer { expr, .. }
                | Stmt::ErrDefer { expr, .. }
                | Stmt::OkDefer { expr, .. } => {
                    let _ = self.expr(expr, env, pc);
                }
                Stmt::GhostBlock { .. } | Stmt::Calc { .. } => {}
                Stmt::StaticIf {
                    then_body,
                    else_body,
                    ..
                } => {
                    let mut e2 = env.clone();
                    self.stmts(then_body, env, pc);
                    self.stmts(else_body, &mut e2, pc);
                    Self::join(env, &e2);
                }
                Stmt::StaticFor { body, .. } => self.stmts(body, env, pc),
                Stmt::Expr { expr, .. } => {
                    let _ = self.expr(expr, env, pc);
                }
            }
        }
    }

    fn loop_body(
        &mut self,
        var: &str,
        bounds: Deps,
        body: &[Stmt],
        env: &mut BTreeMap<String, Deps>,
        pc: &Deps,
    ) {
        for _ in 0..64 {
            let before = (env.clone(), self.reach.clone(), self.result.clone());
            let mut pc2 = pc.clone();
            pc2.extend(bounds.iter().cloned());
            let mut e2 = env.clone();
            let mut vd = bounds.clone();
            vd.extend(pc.iter().cloned());
            e2.insert(var.to_string(), vd);
            self.reach.extend(bounds.iter().cloned());
            self.stmts(body, &mut e2, &pc2);
            e2.remove(var);
            Self::join(env, &e2);
            if (env.clone(), self.reach.clone(), self.result.clone()) == before {
                break;
            }
        }
    }
}

fn bind_pattern(p: &Pattern, d: &Deps, env: &mut BTreeMap<String, Deps>) {
    match p {
        Pattern::Ident(n, _) => {
            env.insert(n.clone(), d.clone());
        }
        Pattern::Variant { bindings, .. } => {
            for b in bindings {
                env.insert(b.clone(), d.clone());
            }
        }
        Pattern::Or(ps, _) => ps.iter().for_each(|q| bind_pattern(q, d, env)),
        Pattern::BitString { segments, .. } => {
            for s in segments {
                if let BitPatKind::Bind(n) = &s.kind {
                    env.insert(n.clone(), d.clone());
                }
            }
        }
        _ => {}
    }
}

fn for_each_subexpr(e: &Expr, f: &mut dyn FnMut(&Expr)) {
    match e {
        Expr::ArrayLit { elements, .. } | Expr::Tuple { elements, .. } => {
            elements.iter().for_each(&mut *f)
        }
        Expr::StructInit { fields, base, .. } => {
            fields.iter().for_each(|x| f(&x.1));
            if let Some(b) = base {
                f(b);
            }
        }
        Expr::Index {
            receiver, index, ..
        } => {
            f(receiver);
            f(index);
        }
        Expr::MultiIndex {
            receiver, indices, ..
        } => {
            f(receiver);
            indices.iter().for_each(&mut *f);
        }
        Expr::Slice {
            receiver,
            start,
            end,
            ..
        } => {
            f(receiver);
            f(start);
            f(end);
        }
        Expr::DynamicField { receiver, .. } => f(receiver),
        Expr::Try { inner, .. } | Expr::UnaryNeg { inner, .. } | Expr::UnaryNot { inner, .. } => {
            f(inner)
        }
        Expr::Binary { lhs, rhs, .. } => {
            f(lhs);
            f(rhs);
        }
        Expr::Handle { expr, .. } | Expr::OrElse { expr, .. } => f(expr),
        Expr::BitPack { segments, .. } => segments.iter().for_each(|x| f(&x.0)),
        Expr::EnumArrayLit { entries, .. } => entries.iter().for_each(|x| f(&x.1)),
        Expr::InferredVariant {
            payload: Some(p), ..
        } => f(p),
        _ => {}
    }
}

/// Checks the function's `@depends` contract, if any.
pub fn check_flow(f: &FnDecl, fns: &HashMap<String, &FnDecl>) -> FlowResult {
    let Some((declared, span)) = parse_depends(f) else {
        return FlowResult::default();
    };
    let inputs: Deps = f.params.iter().map(|p| p.name.clone()).collect();
    let inout_names: Vec<String> = f
        .params
        .iter()
        .filter(|p| p.mode == ParamMode::Inout)
        .map(|p| p.name.clone())
        .collect();
    let mut env: BTreeMap<String, Deps> = BTreeMap::new();
    for p in &f.params {
        env.insert(p.name.clone(), [p.name.clone()].into_iter().collect());
    }
    let mut fl = Flow {
        fns,
        inputs: inputs.clone(),
        result: Deps::new(),
        inout_out: BTreeMap::new(),
        inout_names,
        reach: Deps::new(),
    };
    fl.stmts(&f.body, &mut env, &Deps::new());
    fl.record_exit(&env, &Deps::new());
    let mut res = FlowResult {
        declared: true,
        ..Default::default()
    };
    let mut outputs: Vec<(String, Deps)> = vec![("result".into(), fl.result.clone())];
    for (k, v) in &fl.inout_out {
        outputs.push((k.clone(), v.clone()));
    }
    for (out, actual) in outputs {
        let Some(allowed) = declared.get(&out) else {
            continue;
        };
        res.checked_outputs += 1;
        for dep in actual.intersection(&inputs) {
            if !allowed.contains(dep) {
                res.violations.push(FlowViolation {
                    output: out.clone(),
                    input: dep.clone(),
                    span,
                });
            }
        }
    }
    res
}
