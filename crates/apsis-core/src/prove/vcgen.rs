//! Verification-condition generator: sound symbolic execution of Apsis functions into
//! Hoare-style proof obligations over exact linear integer arithmetic.
//!
//! Design rules (soundness first):
//! * Every runtime check the language performs or relies on (integer overflow on every
//!   arithmetic operator at its *exact* machine width, division/remainder by zero,
//!   `MIN / -1`, array/slice bounds, shift amounts, refinement-subtype and conversion
//!   ranges, callee preconditions, `match` exhaustiveness, `unreachable()`) becomes an
//!   obligation. Contracts (`requires`/`ensures`, `assert`, loop invariants/variants,
//!   type invariants) are obligations too.
//! * Facts are only ever *added* along a path and are guarded by the path condition
//!   at every merge, so hypotheses can never become stronger than the real semantics.
//! * Anything the generator cannot model precisely becomes a fresh, unconstrained (but
//!   type-ranged) variable — a sound over-approximation — and the state is flagged
//!   `approx` so counterexamples are reported as *possible* rather than definite.
//! * Constructs that could hide a runtime check the generator does not understand are
//!   recorded as `unsupported`; such a function can never be reported as fully proved.
//! * Specifications (contracts, assertions, invariants) are evaluated in mathematical
//!   integers: they can never overflow, which removes a whole class of spec bugs.

use super::lin::{lin_in_bounds, Lin, Var, F};
use crate::ast::*;
use crate::diag::Span;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CheckKind {
    Overflow,
    DivZero,
    Index,
    Range,
    Shift,
    Precondition,
    Postcondition,
    Assert,
    LoopInvInit,
    LoopInvPreserve,
    LoopVariant,
    Unreachable,
    TypeInvariant,
    MatchExhaustive,
    CalcStep,
    Idempotency,
}

impl CheckKind {
    pub fn code(self) -> &'static str {
        match self {
            CheckKind::Overflow | CheckKind::Shift => "E0511",
            CheckKind::DivZero => "E0509",
            CheckKind::Index => "E0508",
            CheckKind::Range => "E0503",
            CheckKind::Precondition => "E0507",
            CheckKind::Postcondition => "E0501",
            CheckKind::Assert => "E0513",
            CheckKind::LoopInvInit | CheckKind::LoopInvPreserve => "E0506",
            CheckKind::LoopVariant => "E0512",
            CheckKind::Unreachable => "E0517",
            CheckKind::TypeInvariant => "E0504",
            CheckKind::MatchExhaustive => "E0524",
            CheckKind::CalcStep => "E0519",
            CheckKind::Idempotency => "E0526",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            CheckKind::Overflow => "overflow check",
            CheckKind::DivZero => "division check",
            CheckKind::Index => "index check",
            CheckKind::Range => "range check",
            CheckKind::Shift => "shift check",
            CheckKind::Precondition => "precondition",
            CheckKind::Postcondition => "postcondition",
            CheckKind::Assert => "assertion",
            CheckKind::LoopInvInit => "loop invariant initialization",
            CheckKind::LoopInvPreserve => "loop invariant preservation",
            CheckKind::LoopVariant => "loop variant",
            CheckKind::Unreachable => "unreachable code",
            CheckKind::TypeInvariant => "type invariant",
            CheckKind::MatchExhaustive => "match exhaustiveness",
            CheckKind::CalcStep => "calc proof step",
            CheckKind::Idempotency => "idempotency",
        }
    }

    /// gnatprove-style summary category.
    pub fn category(self) -> &'static str {
        match self {
            CheckKind::Overflow
            | CheckKind::DivZero
            | CheckKind::Index
            | CheckKind::Range
            | CheckKind::Shift
            | CheckKind::Unreachable
            | CheckKind::MatchExhaustive => "Run-time checks",
            CheckKind::Assert
            | CheckKind::LoopInvInit
            | CheckKind::LoopInvPreserve
            | CheckKind::CalcStep => "Assertions",
            CheckKind::Precondition
            | CheckKind::Postcondition
            | CheckKind::TypeInvariant
            | CheckKind::Idempotency => "Functional contracts",
            CheckKind::LoopVariant => "Termination",
        }
    }

    pub fn from_code_or_name(s: &str) -> Vec<CheckKind> {
        let all = [
            CheckKind::Overflow,
            CheckKind::DivZero,
            CheckKind::Index,
            CheckKind::Range,
            CheckKind::Shift,
            CheckKind::Precondition,
            CheckKind::Postcondition,
            CheckKind::Assert,
            CheckKind::LoopInvInit,
            CheckKind::LoopInvPreserve,
            CheckKind::LoopVariant,
            CheckKind::Unreachable,
            CheckKind::TypeInvariant,
            CheckKind::MatchExhaustive,
            CheckKind::CalcStep,
            CheckKind::Idempotency,
        ];
        let s = s.trim().to_ascii_lowercase();
        all.into_iter()
            .filter(|k| k.code().eq_ignore_ascii_case(&s) || k.label().starts_with(&s))
            .collect()
    }
}

#[derive(Clone, Debug)]
pub struct Obligation {
    pub kind: CheckKind,
    pub span: Span,
    pub desc: String,
    pub hyps: Vec<F>,
    pub goal: F,
    pub approx: bool,
}

#[derive(Clone, Debug, Default)]
pub struct FnVcs {
    pub name: String,
    pub span: Span,
    pub obligations: Vec<Obligation>,
    pub prods: Vec<(Var, Var, Var)>,
    pub var_names: Vec<String>,
    pub cex_vars: Vec<(String, Var)>,
    pub unsupported: Vec<(Span, String)>,
    pub assumptions: Vec<String>,
    pub callees: BTreeSet<String>,
}

// ---------------------------------------------------------------------------------------
// Types and values
// ---------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IntTy {
    pub bits: u32,
    pub signed: bool,
    pub min: i128,
    pub max: i128,
}

const I64: IntTy = IntTy {
    bits: 64,
    signed: true,
    min: i64::MIN as i128,
    max: i64::MAX as i128,
};

pub fn int_ty(name: &str) -> Option<IntTy> {
    if name == "char" {
        return Some(IntTy {
            bits: 21,
            signed: false,
            min: 0,
            max: 0x10FFFF,
        });
    }
    let (signed, bits) = crate::checker::parse_arb_int_type(name)?;
    if bits > 64 {
        return None;
    }
    let (min, max) = if signed {
        (-(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1)
    } else {
        (0, (1i128 << bits) - 1)
    };
    Some(IntTy {
        bits,
        signed,
        min,
        max,
    })
}

#[derive(Clone, Debug, PartialEq)]
pub enum DTy {
    Int {
        base: IntTy,
        lo: Option<i128>,
        hi: Option<i128>,
    },
    Bool,
    Arr {
        elem: Box<DTy>,
        len: Option<i128>,
        cap: Option<i128>,
    },
    Struct(String),
    Tuple(Vec<DTy>),
    Float,
    Opaque,
}

impl DTy {
    fn int(base: IntTy) -> DTy {
        DTy::Int {
            base,
            lo: None,
            hi: None,
        }
    }
    fn bounds(&self) -> Option<(i128, i128)> {
        match self {
            DTy::Int { base, lo, hi } => Some((
                lo.unwrap_or(base.min).max(base.min),
                hi.unwrap_or(base.max).min(base.max),
            )),
            _ => None,
        }
    }
    fn has_subtype(&self) -> bool {
        matches!(self, DTy::Int { lo, hi, .. } if lo.is_some() || hi.is_some())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ArrV {
    len: Lin,
    elems: Option<Vec<Val>>,
    elem: DTy,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Val {
    Int(Lin, Option<IntTy>),
    Bool(F),
    Arr(Box<ArrV>),
    Struct(String, BTreeMap<String, Val>),
    Tuple(Vec<Val>),
    Float,
    Opaque,
    Unit,
}

#[derive(Clone, Debug, PartialEq)]
struct Slot {
    val: Val,
    dty: DTy,
}

type Env = BTreeMap<String, Slot>;

#[derive(Clone, Debug)]
struct St {
    facts: Vec<F>,
    env: Env,
    live: bool,
    approx: bool,
}

// ---------------------------------------------------------------------------------------
// Module context
// ---------------------------------------------------------------------------------------

pub struct ModCtx<'a> {
    pub fns: HashMap<String, &'a FnDecl>,
    pub methods: HashMap<(String, String), &'a FnDecl>,
    aliases: HashMap<String, &'a TypeExpr>,
    structs: HashMap<String, Vec<(String, TypeExpr)>>,
    invariants: HashMap<String, Vec<Expr>>,
    enums: HashMap<String, Vec<String>>,
    consts: HashMap<String, (i128, Option<IntTy>)>,
    pub recursive: HashSet<String>,
}

impl<'a> ModCtx<'a> {
    pub fn new(module: &'a Module) -> Self {
        let mut m = ModCtx {
            fns: HashMap::new(),
            methods: HashMap::new(),
            aliases: HashMap::new(),
            structs: HashMap::new(),
            invariants: HashMap::new(),
            enums: HashMap::new(),
            consts: HashMap::new(),
            recursive: HashSet::new(),
        };
        for item in &module.items {
            match item {
                Item::FnDecl(f) => {
                    m.fns.insert(f.name.clone(), f);
                }
                Item::ImplDecl {
                    target_ty, methods, ..
                } => {
                    for f in methods {
                        m.methods
                            .insert((target_ty.name.clone(), f.name.clone()), f);
                    }
                }
                Item::TypeDecl {
                    name,
                    body,
                    invariants,
                    ..
                } => {
                    match body {
                        TypeDefBody::Alias(t) => {
                            m.aliases.insert(name.clone(), t);
                        }
                        TypeDefBody::Struct(fs) => {
                            m.structs.insert(
                                name.clone(),
                                fs.iter().map(|f| (f.name.clone(), f.ty.clone())).collect(),
                            );
                        }
                    }
                    if !invariants.is_empty() {
                        m.invariants.insert(name.clone(), invariants.clone());
                    }
                }
                Item::EnumDecl { name, variants, .. }
                    if variants.iter().all(|v| v.fields.is_empty()) =>
                {
                    m.enums.insert(
                        name.clone(),
                        variants.iter().map(|v| v.name.clone()).collect(),
                    );
                }
                _ => {}
            }
        }
        for item in &module.items {
            if let Item::ConstDecl {
                name, ty, value, ..
            } = item
            {
                if let Some(v) = m.const_eval(value) {
                    m.consts.insert(name.clone(), (v, int_ty(&ty.name)));
                }
            }
        }
        // Recursion detection over the direct call graph.
        let mut graph: HashMap<String, BTreeSet<String>> = HashMap::new();
        let all: Vec<&FnDecl> = m
            .fns
            .values()
            .copied()
            .chain(m.methods.values().copied())
            .collect();
        for f in &all {
            let mut calls = BTreeSet::new();
            collect_calls_stmts(&f.body, &mut calls);
            graph.insert(f.name.clone(), calls);
        }
        for f in &all {
            let mut seen = HashSet::new();
            let mut stack: Vec<String> =
                graph.get(&f.name).into_iter().flatten().cloned().collect();
            while let Some(g) = stack.pop() {
                if g == f.name {
                    m.recursive.insert(f.name.clone());
                    break;
                }
                if seen.insert(g.clone()) {
                    stack.extend(graph.get(&g).into_iter().flatten().cloned());
                }
            }
        }
        m
    }

    fn const_eval(&self, e: &Expr) -> Option<i128> {
        match e {
            Expr::IntLit { value, .. } => Some(*value as i128),
            Expr::CharLit { value, .. } => Some(*value as i128),
            Expr::UnaryNeg { inner, .. } => self.const_eval(inner)?.checked_neg(),
            Expr::Path { segments, .. } if segments.len() == 1 => {
                self.consts.get(&segments[0]).map(|c| c.0)
            }
            Expr::Binary { op, lhs, rhs, .. } => {
                let (a, b) = (self.const_eval(lhs)?, self.const_eval(rhs)?);
                match op {
                    BinOp::Add => a.checked_add(b),
                    BinOp::Sub => a.checked_sub(b),
                    BinOp::Mul => a.checked_mul(b),
                    BinOp::Div if b != 0 => a.checked_div(b),
                    BinOp::Rem if b != 0 => a.checked_rem(b),
                    BinOp::Shl if (0..100).contains(&b) => a.checked_mul(1i128 << b),
                    BinOp::Shr if (0..127).contains(&b) => Some(a >> b),
                    BinOp::BitAnd => Some(a & b),
                    BinOp::BitOr => Some(a | b),
                    BinOp::BitXor => Some(a ^ b),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    pub fn resolve(&self, t: &TypeExpr) -> DTy {
        self.resolve_depth(t, 0)
    }

    fn resolve_depth(&self, t: &TypeExpr, depth: usize) -> DTy {
        if depth > 16 {
            return DTy::Opaque;
        }
        let mut d = if let Some(it) = int_ty(&t.name) {
            DTy::int(it)
        } else {
            match t.name.as_str() {
                "bool" => DTy::Bool,
                "f32" | "f64" | "f16" | "bf16" | "Fixed" => DTy::Float,
                "Fin" => match t.args.first() {
                    Some(TypeArg::ConstInt(n)) if *n > 0 => DTy::Int {
                        base: I64,
                        lo: Some(0),
                        hi: Some(*n as i128 - 1),
                    },
                    Some(TypeArg::Expr(e)) => match self.const_eval(e) {
                        Some(n) if n > 0 => DTy::Int {
                            base: I64,
                            lo: Some(0),
                            hi: Some(n - 1),
                        },
                        _ => DTy::Opaque,
                    },
                    _ => DTy::Opaque,
                },
                "Array" | "Slice" | "Vec" | "BoundedVec" => {
                    let elem = match t.args.first() {
                        Some(TypeArg::Type(e)) => self.resolve_depth(e, depth + 1),
                        _ => DTy::Opaque,
                    };
                    let n = match t.args.get(1) {
                        Some(TypeArg::ConstInt(n)) => Some(*n as i128),
                        Some(TypeArg::Expr(e)) => self.const_eval(e),
                        _ => None,
                    };
                    let (len, cap) = match t.name.as_str() {
                        "Array" => (n, None),
                        "BoundedVec" => (None, n),
                        _ => (None, None),
                    };
                    DTy::Arr {
                        elem: Box::new(elem),
                        len,
                        cap,
                    }
                }
                "__tuple" => DTy::Tuple(
                    t.args
                        .iter()
                        .map(|a| match a {
                            TypeArg::Type(e) => self.resolve_depth(e, depth + 1),
                            _ => DTy::Opaque,
                        })
                        .collect(),
                ),
                n => {
                    if let Some(inner) = self.aliases.get(n) {
                        self.resolve_depth(inner, depth + 1)
                    } else if self.structs.contains_key(n) {
                        DTy::Struct(n.to_string())
                    } else if let Some(vs) = self.enums.get(n) {
                        DTy::Int {
                            base: I64,
                            lo: Some(0),
                            hi: Some(vs.len() as i128 - 1),
                        }
                    } else {
                        DTy::Opaque
                    }
                }
            }
        };
        if let Some(r) = t.refinement.as_deref() {
            if let (DTy::Int { lo, hi, .. }, Some(a), Some(b)) =
                (&mut d, self.const_eval(&r.0), self.const_eval(&r.1))
            {
                *lo = Some(lo.map_or(a, |x| x.max(a)));
                *hi = Some(hi.map_or(b, |x| x.min(b)));
            }
        }
        d
    }

    fn enum_ordinal(&self, path: &[String]) -> Option<(i128, usize)> {
        let variant = path.last()?;
        if path.len() >= 2 {
            let en = &path[path.len() - 2];
            let vs = self.enums.get(en)?;
            let i = vs.iter().position(|v| v == variant)?;
            return Some((i as i128, vs.len()));
        }
        let mut hit = None;
        for vs in self.enums.values() {
            if let Some(i) = vs.iter().position(|v| v == variant) {
                if hit.is_some() {
                    return None;
                }
                hit = Some((i as i128, vs.len()));
            }
        }
        hit
    }
}

fn collect_calls_expr(e: &Expr, out: &mut BTreeSet<String>) {
    match e {
        Expr::Call { callee, args, .. } => {
            if let Expr::Path { segments, .. } = callee.as_ref() {
                if let Some(s) = segments.last() {
                    out.insert(s.clone());
                }
            }
            args.iter().for_each(|a| collect_calls_expr(&a.expr, out));
        }
        Expr::MethodCall {
            receiver,
            method,
            args,
            ..
        } => {
            out.insert(method.clone());
            collect_calls_expr(receiver, out);
            args.iter().for_each(|a| collect_calls_expr(&a.expr, out));
        }
        Expr::Binary { lhs, rhs, .. } => {
            collect_calls_expr(lhs, out);
            collect_calls_expr(rhs, out);
        }
        Expr::UnaryNeg { inner, .. } | Expr::UnaryNot { inner, .. } | Expr::Try { inner, .. } => {
            collect_calls_expr(inner, out)
        }
        Expr::IfExpr {
            cond,
            then_expr,
            else_expr,
            ..
        } => {
            collect_calls_expr(cond, out);
            collect_calls_expr(then_expr, out);
            collect_calls_expr(else_expr, out);
        }
        Expr::Index {
            receiver, index, ..
        } => {
            collect_calls_expr(receiver, out);
            collect_calls_expr(index, out);
        }
        Expr::FieldAccess { receiver, .. } => collect_calls_expr(receiver, out),
        Expr::ArrayLit { elements, .. } | Expr::Tuple { elements, .. } => {
            elements.iter().for_each(|x| collect_calls_expr(x, out))
        }
        Expr::StructInit { fields, .. } => {
            fields.iter().for_each(|f| collect_calls_expr(&f.1, out))
        }
        Expr::MatchExpr {
            scrutinee, arms, ..
        } => {
            collect_calls_expr(scrutinee, out);
            arms.iter().for_each(|a| collect_calls_stmts(&a.body, out));
        }
        Expr::Closure { body, .. } => collect_calls_expr(body, out),
        Expr::Block { stmts, .. } => collect_calls_stmts(stmts, out),
        _ => {}
    }
}

fn collect_calls_stmts(stmts: &[Stmt], out: &mut BTreeSet<String>) {
    for s in stmts {
        match s {
            Stmt::Let { init, .. }
            | Stmt::TupleLet { init, .. }
            | Stmt::ArrayLet { init, .. }
            | Stmt::BitLet { init, .. } => collect_calls_expr(init, out),
            Stmt::Assign { value, .. } => collect_calls_expr(value, out),
            Stmt::IndexAssign { index, value, .. } => {
                collect_calls_expr(index, out);
                collect_calls_expr(value, out);
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
                ..
            } => {
                collect_calls_expr(cond, out);
                collect_calls_stmts(then_body, out);
                collect_calls_stmts(else_body, out);
            }
            Stmt::Guard {
                cond, else_body, ..
            } => {
                collect_calls_expr(cond, out);
                collect_calls_stmts(else_body, out);
            }
            Stmt::While { cond, body, .. } => {
                collect_calls_expr(cond, out);
                collect_calls_stmts(body, out);
            }
            Stmt::ForRange {
                start, end, body, ..
            } => {
                collect_calls_expr(start, out);
                collect_calls_expr(end, out);
                collect_calls_stmts(body, out);
            }
            Stmt::ForIn { iter, body, .. } => {
                collect_calls_expr(iter, out);
                collect_calls_stmts(body, out);
            }
            Stmt::Match {
                scrutinee, arms, ..
            } => {
                collect_calls_expr(scrutinee, out);
                arms.iter().for_each(|a| collect_calls_stmts(&a.body, out));
            }
            Stmt::Return { expr: Some(e), .. }
            | Stmt::Expr { expr: e, .. }
            | Stmt::Defer { expr: e, .. } => collect_calls_expr(e, out),
            Stmt::Calc {
                start_expr, steps, ..
            } => {
                collect_calls_expr(start_expr, out);
                for (_, e, _) in steps {
                    collect_calls_expr(e, out);
                }
            }
            Stmt::GhostBlock { body, .. } => collect_calls_stmts(body, out),
            _ => {}
        }
    }
}

/// Collects direct user-defined callees referenced in `f` (body + contracts + decreases)
/// for deterministic `ca:<sha256>` closure hashing before VC generation.
pub fn direct_user_callees(ctx: &ModCtx<'_>, f: &FnDecl) -> BTreeSet<String> {
    let mut raw = BTreeSet::new();
    for r in &f.requires {
        collect_calls_expr(r, &mut raw);
    }
    for e in &f.ensures {
        collect_calls_expr(e, &mut raw);
    }
    for a in &f.attrs {
        if a.name == "decreases" {
            for (_, e) in &a.args {
                collect_calls_expr(e, &mut raw);
            }
        }
    }
    collect_calls_stmts(&f.body, &mut raw);
    raw.into_iter()
        .filter(|c| ctx.fns.contains_key(c) || ctx.methods.keys().any(|(_, m)| m == c))
        .collect()
}

// ---------------------------------------------------------------------------------------
// Generator
// ---------------------------------------------------------------------------------------

enum FrameKind {
    Top {
        ensures: Vec<Expr>,
        ret_dty: Option<DTy>,
        inout: Vec<(String, DTy)>,
    },
    Inline {
        rets: Vec<(St, Val)>,
    },
}

struct LoopCtx {
    label: Option<String>,
    breaks: Vec<St>,
    conts: Vec<St>,
}

pub struct Gen<'m, 'a> {
    m: &'m ModCtx<'a>,
    out: FnVcs,
    prod_memo: HashMap<(Var, Var), Var>,
    /// Recorded pure deterministic function applications `(callee, args, ret)` for
    /// EUF congruence closure (`args_a == args_b ==> f(args_a) == f(args_b)`).
    pure_calls: Vec<(String, Vec<Lin>, Lin)>,
    suppress: usize,
    math: bool,
    frames: Vec<FrameKind>,
    old_envs: Vec<Env>,
    loops: Vec<LoopCtx>,
    dollar: Vec<Lin>,
    inline_depth: usize,
    cur_fn_name: String,
    cur_fn_decreases: Option<(Expr, Lin)>,
}

fn fn_decreases_expr(f: &FnDecl) -> Option<&Expr> {
    f.attrs
        .iter()
        .find(|a| a.name == "decreases")
        .and_then(|a| a.args.first().map(|(_, e)| e))
}

const MAX_KNOWN_ELEMS: usize = 64;

fn is_void(t: &Option<TypeExpr>) -> bool {
    match t {
        None => true,
        Some(t) => {
            matches!(t.name.as_str(), "void" | "never" | "()")
                || (t.name == "__tuple" && t.args.is_empty())
        }
    }
}

fn path_name(e: &Expr) -> Option<Vec<String>> {
    match e {
        Expr::Path { segments, .. } => Some(segments.clone()),
        Expr::FieldAccess {
            receiver, field, ..
        } => {
            let mut p = path_name(receiver)?;
            p.push(field.clone());
            Some(p)
        }
        _ => None,
    }
}

fn callee_name(e: &Expr) -> Option<String> {
    match e {
        Expr::Path { segments, .. } => Some(segments.join(".")),
        _ => None,
    }
}

impl<'m, 'a> Gen<'m, 'a> {
    pub fn new(m: &'m ModCtx<'a>) -> Self {
        Gen {
            m,
            out: FnVcs::default(),
            prod_memo: HashMap::new(),
            pure_calls: Vec::new(),
            suppress: 0,
            math: false,
            frames: Vec::new(),
            old_envs: Vec::new(),
            loops: Vec::new(),
            dollar: Vec::new(),
            inline_depth: 0,
            cur_fn_name: String::new(),
            cur_fn_decreases: None,
        }
    }

    // ----- primitives -------------------------------------------------------------------

    fn fresh(&mut self, name: &str) -> Var {
        let v = self.out.var_names.len() as Var;
        self.out.var_names.push(name.to_string());
        v
    }

    fn unsupported(&mut self, span: Span, what: impl Into<String>) {
        if self.suppress == 0 || self.inline_depth == 0 {
            let w = what.into();
            if !self
                .out
                .unsupported
                .iter()
                .any(|(s, x)| *s == span && *x == w)
            {
                self.out.unsupported.push((span, w));
            }
        }
    }

    fn assume_note(&mut self, s: String) {
        if !self.out.assumptions.contains(&s) {
            self.out.assumptions.push(s);
        }
    }

    fn oblige(&mut self, st: &St, kind: CheckKind, span: Span, desc: impl Into<String>, goal: F) {
        if self.suppress > 0 || !st.live {
            return;
        }
        self.out.obligations.push(Obligation {
            kind,
            span,
            desc: desc.into(),
            hyps: st.facts.clone(),
            goal,
            approx: st.approx,
        });
    }

    /// Emits the obligation and then assumes it (standard: later code runs only if the
    /// check passed).
    fn check(
        &mut self,
        st: &mut St,
        kind: CheckKind,
        span: Span,
        desc: impl Into<String>,
        goal: F,
    ) {
        self.oblige(st, kind, span, desc, goal.clone());
        st.facts.push(goal);
    }

    /// Returns `l` if it is within the global magnitude bound, else a fresh variable.
    fn bound_lin(&mut self, l: Option<Lin>, st: &mut St, what: &str) -> Lin {
        match l {
            Some(l) if lin_in_bounds(&l) => l,
            _ => {
                st.approx = true;
                Lin::var(self.fresh(what))
            }
        }
    }

    fn range_facts(&self, l: &Lin, dty: &DTy) -> Vec<F> {
        match dty.bounds() {
            Some((lo, hi)) => vec![
                F::le(&Lin::constant(lo), l).unwrap_or(F::True),
                F::le(l, &Lin::constant(hi)).unwrap_or(F::True),
            ],
            None => vec![],
        }
    }

    fn in_range(l: &Lin, lo: i128, hi: i128) -> F {
        F::and(vec![
            F::le(&Lin::constant(lo), l).unwrap_or(F::False),
            F::le(l, &Lin::constant(hi)).unwrap_or(F::False),
        ])
    }

    fn fresh_bool(&mut self, st: &mut St, name: &str) -> F {
        let b = self.fresh(name);
        st.facts.push(F::ge(Lin::var(b)));
        st.facts.push(F::ge(
            Lin::constant(1).sub(&Lin::var(b)).unwrap_or_default(),
        ));
        F::ge(Lin::var(b).add_k(-1).unwrap_or_default())
    }

    fn havoc(&mut self, dty: &DTy, name: &str, st: &mut St, assume_inv: bool, depth: usize) -> Val {
        if depth > 8 {
            return Val::Opaque;
        }
        match dty {
            DTy::Int { base, .. } => {
                let v = Lin::var(self.fresh(name));
                for f in self.range_facts(&v, dty) {
                    st.facts.push(f);
                }
                Val::Int(v, Some(*base))
            }
            DTy::Bool => Val::Bool(self.fresh_bool(st, name)),
            DTy::Arr { elem, len, cap } => {
                let l = match len {
                    Some(n) => Lin::constant(*n),
                    None => {
                        let v = Lin::var(self.fresh(&format!("len({name})")));
                        st.facts.push(F::ge(v.clone()));
                        let hi = cap.unwrap_or(i64::MAX as i128);
                        st.facts
                            .push(F::le(&v, &Lin::constant(hi)).unwrap_or(F::True));
                        v
                    }
                };
                let elems = match len {
                    Some(n) if (0..=32).contains(n) && depth <= 2 => Some(
                        (0..*n)
                            .map(|i| {
                                self.havoc(elem, &format!("{name}[{i}]"), st, assume_inv, depth + 1)
                            })
                            .collect(),
                    ),
                    _ => None,
                };
                Val::Arr(Box::new(ArrV {
                    len: l,
                    elems,
                    elem: (**elem).clone(),
                }))
            }
            DTy::Struct(sname) => {
                let fields = self.m.structs.get(sname).cloned().unwrap_or_default();
                let mut map = BTreeMap::new();
                for (f, t) in &fields {
                    let fd = self.m.resolve(t);
                    let v = self.havoc(&fd, &format!("{name}.{f}"), st, assume_inv, depth + 1);
                    map.insert(f.clone(), v);
                }
                let val = Val::Struct(sname.clone(), map);
                if assume_inv {
                    if let Some(f) = self.type_inv_formula(sname, &val, st) {
                        st.facts.push(f);
                    }
                }
                val
            }
            DTy::Tuple(ts) => Val::Tuple(
                ts.iter()
                    .enumerate()
                    .map(|(i, t)| self.havoc(t, &format!("{name}.{i}"), st, assume_inv, depth + 1))
                    .collect(),
            ),
            DTy::Float => Val::Float,
            DTy::Opaque => Val::Opaque,
        }
    }

    fn type_inv_formula(&mut self, sname: &str, val: &Val, st: &mut St) -> Option<F> {
        let invs = self.m.invariants.get(sname)?.clone();
        let Val::Struct(_, fields) = val else {
            return None;
        };
        let mut tmp = st.clone();
        for (k, v) in fields {
            tmp.env.insert(
                k.clone(),
                Slot {
                    val: v.clone(),
                    dty: DTy::Opaque,
                },
            );
            tmp.env.insert(
                format!("self.{k}"),
                Slot {
                    val: v.clone(),
                    dty: DTy::Opaque,
                },
            );
        }
        tmp.env.insert(
            "self".into(),
            Slot {
                val: val.clone(),
                dty: DTy::Struct(sname.to_string()),
            },
        );
        let mut fs = Vec::new();
        for inv in &invs {
            fs.push(self.spec(inv, &mut tmp));
        }
        st.facts.extend(tmp.facts.drain(st.facts.len()..));
        Some(F::and(fs))
    }

    fn dty_of(&self, v: &Val) -> DTy {
        match v {
            Val::Int(_, Some(t)) => DTy::int(*t),
            Val::Int(_, None) => DTy::int(I64),
            Val::Bool(_) => DTy::Bool,
            Val::Arr(a) => DTy::Arr {
                elem: Box::new(a.elem.clone()),
                len: a.len.as_const(),
                cap: None,
            },
            Val::Struct(n, _) => DTy::Struct(n.clone()),
            Val::Tuple(vs) => DTy::Tuple(vs.iter().map(|x| self.dty_of(x)).collect()),
            Val::Float => DTy::Float,
            Val::Opaque | Val::Unit => DTy::Opaque,
        }
    }

    fn as_int(&mut self, v: Val, st: &mut St, span: Span) -> (Lin, Option<IntTy>) {
        match v {
            Val::Int(l, t) => (l, t),
            Val::Bool(f) => {
                // bool used as integer (0/1)
                let b = self.fresh("bool2int");
                let bl = Lin::var(b);
                st.facts.push(F::or(vec![
                    F::and(vec![f.clone(), F::eq(bl.add_k(-1).unwrap_or_default())]),
                    F::and(vec![f.not(), F::eq(bl.clone())]),
                ]));
                (bl, Some(I64))
            }
            _ => {
                self.unsupported(span, "integer operation on a value of unmodelled type");
                st.approx = true;
                let v = Lin::var(self.fresh("unmodelled"));
                for f in self.range_facts(&v, &DTy::int(I64)) {
                    st.facts.push(f);
                }
                (v, Some(I64))
            }
        }
    }

    fn as_bool(&mut self, v: Val, st: &mut St) -> F {
        match v {
            Val::Bool(f) => f,
            _ => {
                st.approx = true;
                self.fresh_bool(st, "unknown_bool")
            }
        }
    }

    fn product(&mut self, a: &Lin, b: &Lin, st: &mut St) -> Lin {
        if let Some(c) = a.as_const() {
            let l = b.scale(c);
            return self.bound_lin(l, st, "mul");
        }
        if let Some(c) = b.as_const() {
            let l = a.scale(c);
            return self.bound_lin(l, st, "mul");
        }
        // Full expansion through exact product variables.
        let mut acc = Some(Lin::constant(0));
        for &(u, cu) in &a.terms {
            for &(v, cv) in &b.terms {
                let key = (u.min(v), u.max(v));
                let p = match self.prod_memo.get(&key) {
                    Some(&p) => p,
                    None => {
                        let p = self.fresh(&format!(
                            "{}*{}",
                            self.out.var_names[key.0 as usize], self.out.var_names[key.1 as usize]
                        ));
                        self.prod_memo.insert(key, p);
                        self.out.prods.push((p, key.0, key.1));
                        p
                    }
                };
                acc = acc.and_then(|x| x.add(&Lin::var(p).scale(cu.checked_mul(cv)?)?));
            }
            acc = acc.and_then(|x| x.add(&Lin::var(u).scale(cu.checked_mul(b.k)?)?));
        }
        for &(v, cv) in &b.terms {
            acc = acc.and_then(|x| x.add(&Lin::var(v).scale(cv.checked_mul(a.k)?)?));
        }
        acc = acc.and_then(|x| x.add_k(a.k.checked_mul(b.k)?));
        self.bound_lin(acc, st, "mul")
    }

    // ----- spec evaluation --------------------------------------------------------------

    fn spec(&mut self, e: &Expr, st: &mut St) -> F {
        self.suppress += 1;
        let saved = self.math;
        self.math = true;
        let v = self.eval(e, st);
        let f = self.as_bool(v, st);
        self.math = saved;
        self.suppress -= 1;
        f
    }

    fn spec_int(&mut self, e: &Expr, st: &mut St) -> Lin {
        self.suppress += 1;
        let saved = self.math;
        self.math = true;
        let v = self.eval(e, st);
        let (l, _) = self.as_int(v, st, e.span());
        self.math = saved;
        self.suppress -= 1;
        l
    }

    // ----- function entry ---------------------------------------------------------------

    pub fn analyze_fn(mut self, f: &FnDecl, self_ty: Option<&str>) -> FnVcs {
        self.out.name = f.name.clone();
        self.out.span = f.span;
        let is_lemma = f.is_ghost || f.attrs.iter().any(|a| a.name == "lemma");
        if is_lemma {
            self.math = true;
        }
        let mut st = St {
            facts: Vec::new(),
            env: Env::new(),
            live: true,
            approx: false,
        };
        let mut inout = Vec::new();
        for p in &f.params {
            let dty = match (p.name.as_str(), p.ty.name.as_str(), self_ty) {
                ("self", "" | "Self" | "self", Some(t)) => DTy::Struct(t.to_string()),
                _ => self.m.resolve(&p.ty),
            };
            let v = self.havoc(&dty, &p.name, &mut st, true, 0);
            if let Val::Int(l, _) = &v {
                if let Some(var) = l.as_single_var() {
                    self.out.cex_vars.push((p.name.clone(), var));
                }
            }
            if let Val::Arr(a) = &v {
                if let Some(var) = a.len.as_single_var() {
                    self.out.cex_vars.push((format!("len({})", p.name), var));
                }
            }
            if let Val::Struct(_, fields) = &v {
                for (fk, fv) in fields {
                    if let Val::Int(l, _) = fv {
                        if let Some(var) = l.as_single_var() {
                            self.out.cex_vars.push((format!("{}.{fk}", p.name), var));
                        }
                    }
                }
            }
            if p.mode == ParamMode::Inout {
                inout.push((p.name.clone(), dty.clone()));
            }
            st.env.insert(p.name.clone(), Slot { val: v, dty });
        }
        self.old_envs.push(st.env.clone());
        for r in &f.requires {
            let fr = self.spec(r, &mut st);
            st.facts.push(fr);
        }
        self.cur_fn_name = f.name.clone();
        if let Some(dec_expr) = fn_decreases_expr(f) {
            let entry_m = self.spec_int(dec_expr, &mut st);
            self.cur_fn_decreases = Some((dec_expr.clone(), entry_m));
        } else if self.m.recursive.contains(&f.name)
            && (is_lemma || f.attrs.iter().any(|a| a.name == "verified"))
        {
            self.oblige(
                &st,
                CheckKind::LoopVariant,
                f.span,
                format!(
                    "recursive function `{}` must declare a `decreases` termination measure",
                    f.name
                ),
                F::False,
            );
        }
        let init_snapshot = st.clone();
        let ret_dty = if is_void(&f.ret_ty) {
            None
        } else {
            f.ret_ty.as_ref().map(|t| self.m.resolve(t))
        };
        self.frames.push(FrameKind::Top {
            ensures: f.ensures.clone(),
            ret_dty,
            inout,
        });
        self.exec_block(&f.body, &mut st);
        if st.live {
            self.exec_return(None, f.span, &mut st);
        }
        self.frames.pop();
        if f.attrs.iter().any(|a| a.name == "idempotent") && !self.m.recursive.contains(&f.name) {
            self.verify_idempotency(f, init_snapshot);
        }
        self.out
    }

    // ----- statements -------------------------------------------------------------------

    fn exec_block(&mut self, stmts: &[Stmt], st: &mut St) {
        let before: Env = st.env.clone();
        let mut declared: Vec<String> = Vec::new();
        for s in stmts {
            if !st.live {
                break;
            }
            match s {
                Stmt::Let { name, .. } => declared.push(name.clone()),
                Stmt::TupleLet { names, .. } | Stmt::ArrayLet { names, .. } => {
                    declared.extend(names.iter().cloned())
                }
                Stmt::BitLet { segments, .. } => {
                    declared.extend(segments.iter().map(|s| s.0.clone()))
                }
                _ => {}
            }
            self.exec_stmt(s, st);
        }
        for n in declared {
            match before.get(&n) {
                Some(slot) => {
                    st.env.insert(n, slot.clone());
                }
                None => {
                    st.env.remove(&n);
                }
            }
        }
    }

    fn bind_checked(&mut self, name: &str, dty: DTy, val: Val, span: Span, st: &mut St) {
        let val = self.coerce(val, &dty, span, st, "assignment");
        st.env.insert(name.to_string(), Slot { val, dty });
    }

    /// Converts `val` to the declared type `dty`, emitting a range check when the value
    /// may not fit the (sub)type.
    fn coerce(&mut self, val: Val, dty: &DTy, span: Span, st: &mut St, ctx: &str) -> Val {
        match (val, dty) {
            (Val::Int(l, vt), DTy::Int { base, .. }) => {
                let (lo, hi) = dty.bounds().unwrap_or((base.min, base.max));
                let const_ok = l.as_const().is_some_and(|c| c >= lo && c <= hi);
                let needs = !const_ok && (dty.has_subtype() || vt.is_none_or(|t| t != *base));
                if needs && !self.math {
                    let g = Self::in_range(&l, lo, hi);
                    self.check(
                        st,
                        CheckKind::Range,
                        span,
                        format!("{ctx}: value must fit in [{lo}, {hi}]"),
                        g,
                    );
                }
                Val::Int(l, Some(*base))
            }
            (Val::Arr(mut a), DTy::Arr { elem, len, .. }) => {
                if let Some(n) = len {
                    if !self.math {
                        let g = F::eq_terms(&a.len, &Lin::constant(*n)).unwrap_or(F::False);
                        self.check(
                            st,
                            CheckKind::Range,
                            span,
                            format!("{ctx}: array length must be {n}"),
                            g,
                        );
                    }
                }
                if let Some(es) = a.elems.take() {
                    let mut out = Vec::with_capacity(es.len());
                    for e in es {
                        out.push(self.coerce(e, elem, span, st, ctx));
                    }
                    a.elems = Some(out);
                }
                a.elem = (**elem).clone();
                Val::Arr(a)
            }
            (v, _) => v,
        }
    }

    fn exec_stmt(&mut self, s: &Stmt, st: &mut St) {
        match s {
            Stmt::Let {
                is_ghost,
                name,
                ty,
                init,
                span,
                ..
            } => {
                let saved = self.math;
                if *is_ghost {
                    self.math = true;
                }
                let v = self.eval(init, st);
                let dty = match ty {
                    Some(t) => self.m.resolve(t),
                    None => self.dty_of(&v),
                };
                self.bind_checked(name, dty, v, *span, st);
                self.math = saved;
            }
            Stmt::TupleLet { names, init, span } => {
                let v = self.eval(init, st);
                match v {
                    Val::Tuple(vs) if vs.len() == names.len() => {
                        for (n, v) in names.iter().zip(vs) {
                            let d = self.dty_of(&v);
                            st.env.insert(n.clone(), Slot { val: v, dty: d });
                        }
                    }
                    _ => {
                        st.approx = true;
                        for n in names {
                            let d = DTy::Opaque;
                            st.env.insert(
                                n.clone(),
                                Slot {
                                    val: Val::Opaque,
                                    dty: d,
                                },
                            );
                        }
                        let _ = span;
                    }
                }
            }
            Stmt::ArrayLet {
                names, init, span, ..
            } => {
                let v = self.eval(init, st);
                let mut ok = false;
                if let Val::Arr(a) = &v {
                    if let Some(es) = &a.elems {
                        if es.len() >= names.len() {
                            for (n, e) in names.iter().zip(es) {
                                let d = self.dty_of(e);
                                st.env.insert(
                                    n.clone(),
                                    Slot {
                                        val: e.clone(),
                                        dty: d,
                                    },
                                );
                            }
                            ok = true;
                        }
                    }
                }
                if !ok {
                    self.unsupported(*span, "array destructuring of unknown-length array");
                    for n in names {
                        st.env.insert(
                            n.clone(),
                            Slot {
                                val: Val::Opaque,
                                dty: DTy::Opaque,
                            },
                        );
                    }
                }
            }
            Stmt::BitLet {
                segments,
                init,
                span,
                ..
            } => {
                let _ = self.eval(init, st);
                for (n, w, _) in segments {
                    let d = DTy::int(IntTy {
                        bits: *w,
                        signed: false,
                        min: 0,
                        max: if *w >= 64 {
                            u64::MAX as i128
                        } else {
                            (1i128 << w) - 1
                        },
                    });
                    let v = self.havoc(&d, n, st, false, 0);
                    st.approx = true;
                    st.env.insert(n.clone(), Slot { val: v, dty: d });
                }
                let _ = span;
            }
            Stmt::Calc {
                start_expr,
                steps,
                span,
            } => {
                self.exec_calc(start_expr, steps, *span, st);
            }
            Stmt::Assign {
                target,
                op,
                value,
                span,
            } => {
                let path: Vec<String> = target.split('.').map(|s| s.to_string()).collect();
                let rhs = self.eval(value, st);
                let newv = if *op == AssignOp::Assign {
                    rhs
                } else {
                    let cur = self.read_path(&path, st, *span);
                    self.compound(*op, cur, rhs, *span, st)
                };
                self.write_path(&path, newv, *span, st);
            }
            Stmt::IndexAssign {
                target,
                index,
                op,
                value,
                span,
            } => {
                let path: Vec<String> = target.split('.').map(|s| s.to_string()).collect();
                let arr = self.read_path(&path, st, *span);
                let Val::Arr(mut a) = arr else {
                    self.unsupported(*span, "indexed assignment into a non-array value");
                    let _ = self.eval(value, st);
                    return;
                };
                self.dollar.push(a.len.clone());
                let iv = self.eval(index, st);
                self.dollar.pop();
                let (i, _) = self.as_int(iv, st, *span);
                let g = F::and(vec![
                    F::ge(i.clone()),
                    F::lt(&i, &a.len).unwrap_or(F::False),
                ]);
                self.check(st, CheckKind::Index, *span, "array index in bounds", g);
                let rhs = self.eval(value, st);
                let newv = if *op == AssignOp::Assign {
                    rhs
                } else {
                    let cur = self.read_elem(&a, &i, st);
                    self.compound(*op, cur, rhs, *span, st)
                };
                let elem_d = a.elem.clone();
                let newv = self.coerce(newv, &elem_d, *span, st, "array element");
                match (&mut a.elems, i.as_const()) {
                    (Some(es), Some(k)) if k >= 0 && (k as usize) < es.len() => {
                        es[k as usize] = newv
                    }
                    (Some(es), None) if es.len() <= 16 => {
                        // ite per element: e'_k = (i == k) ? newv : e_k
                        let base = st.facts.len();
                        let _ = base;
                        let mut out = Vec::with_capacity(es.len());
                        for (k, e) in es.iter().enumerate() {
                            let ik = F::eq(i.add_k(-(k as i128)).unwrap_or_default());
                            out.push(self.ite_val(ik, newv.clone(), e.clone(), &elem_d, st));
                        }
                        a.elems = Some(out);
                    }
                    _ => a.elems = None,
                }
                self.write_path(&path, Val::Arr(a), *span, st);
            }
            Stmt::MultiIndexAssign {
                target,
                value,
                span,
                ..
            }
            | Stmt::DynamicFieldAssign {
                target,
                value,
                span,
                ..
            } => {
                let _ = self.eval(value, st);
                self.unsupported(*span, "multi-index / dynamic-field assignment");
                let base = target.split('.').next().unwrap_or("").to_string();
                if let Some(slot) = st.env.get(&base).cloned() {
                    let v = self.havoc(&slot.dty, &base, st, false, 0);
                    st.env.insert(
                        base,
                        Slot {
                            val: v,
                            dty: slot.dty,
                        },
                    );
                }
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
                ..
            } => {
                let cv = self.eval(cond, st);
                let c = self.as_bool(cv, st);
                let base = st.clone();
                let mut t = st.clone();
                t.facts.push(c.clone());
                self.exec_block(then_body, &mut t);
                let mut e = st.clone();
                e.facts.push(c.not());
                self.exec_block(else_body, &mut e);
                *st = self.join(&base, vec![t, e]);
            }
            Stmt::StaticIf { span, .. } | Stmt::StaticFor { span, .. } => {
                self.unsupported(*span, "unexpanded comptime construct");
            }
            Stmt::Guard {
                cond, else_body, ..
            } => {
                let cv = self.eval(cond, st);
                let c = self.as_bool(cv, st);
                let base = st.clone();
                let mut t = st.clone();
                t.facts.push(c.clone());
                let mut e = st.clone();
                e.facts.push(c.not());
                self.exec_block(else_body, &mut e);
                *st = self.join(&base, vec![t, e]);
            }
            Stmt::While {
                label,
                cond,
                invariant,
                decreases,
                body,
                ..
            } => self.exec_while(
                label,
                cond,
                invariant.as_deref(),
                decreases.as_deref(),
                body,
                st,
            ),
            Stmt::ForRange {
                label,
                var,
                start,
                end,
                inclusive,
                body,
                span,
                ..
            } => {
                let sv = self.eval(start, st);
                let (a, at) = self.as_int(sv, st, *span);
                let ev = self.eval(end, st);
                let (e0, et) = self.as_int(ev, st, *span);
                let e = if *inclusive {
                    e0.add_k(1).unwrap_or(e0.clone())
                } else {
                    e0
                };
                let ty = at.or(et).unwrap_or(I64);
                self.exec_counted_loop(label, Some(var), &a, &e, ty, None, body, *span, st);
            }
            Stmt::ForIn {
                label,
                var,
                iter,
                body,
                span,
                ..
            } => {
                let iv = self.eval(iter, st);
                match iv {
                    Val::Arr(arr) => {
                        let zero = Lin::constant(0);
                        self.exec_counted_loop(
                            label,
                            None,
                            &zero,
                            &arr.len.clone(),
                            I64,
                            Some((var, *arr)),
                            body,
                            *span,
                            st,
                        );
                    }
                    _ => {
                        self.unsupported(*span, "for-in over a non-array iterable");
                        let arr = ArrV {
                            len: Lin::var(self.fresh("len(iter)")),
                            elems: None,
                            elem: DTy::Opaque,
                        };
                        st.facts.push(F::ge(arr.len.clone()));
                        let zero = Lin::constant(0);
                        self.exec_counted_loop(
                            label,
                            None,
                            &zero,
                            &arr.len.clone(),
                            I64,
                            Some((var, arr)),
                            body,
                            *span,
                            st,
                        );
                    }
                }
            }
            Stmt::Match {
                scrutinee,
                arms,
                span,
            } => {
                let sv = self.eval(scrutinee, st);
                let base = st.clone();
                let states = self.exec_match_arms(&sv, arms, *span, st, |g, body, s| {
                    g.exec_block(body, s);
                    Val::Unit
                });
                let sts: Vec<St> = states.into_iter().map(|x| x.0).collect();
                *st = self.join(&base, sts);
            }
            Stmt::Return { expr, span } => {
                let v = expr.as_ref().map(|e| e.as_ref());
                self.exec_return(v, *span, st);
            }
            Stmt::Defer { expr, span }
            | Stmt::ErrDefer { expr, span }
            | Stmt::OkDefer { expr, span } => {
                // A deferred call whose arguments are plain variables cannot trap here.
                let trivially_safe = match expr.as_ref() {
                    Expr::Call { args, .. } => {
                        args.iter().all(|a| matches!(a.expr, Expr::Path { .. }))
                    }
                    _ => false,
                };
                if !trivially_safe {
                    self.unsupported(*span, "deferred expression with computations");
                }
            }
            Stmt::Break { label, .. } => {
                let idx = self.find_loop(label);
                if let Some(i) = idx {
                    self.loops[i].breaks.push(st.clone());
                }
                st.live = false;
            }
            Stmt::Continue { label, .. } => {
                let idx = self.find_loop(label);
                if let Some(i) = idx {
                    self.loops[i].conts.push(st.clone());
                }
                st.live = false;
            }
            Stmt::GhostBlock { body, .. } => {
                let mut g = st.clone();
                let saved = self.math;
                self.math = true;
                self.exec_block(body, &mut g);
                self.math = saved;
                if g.live {
                    st.facts = g.facts;
                    st.approx |= g.approx;
                }
            }
            Stmt::Expr { expr, .. } => {
                let _ = self.eval(expr, st);
            }
        }
    }

    fn find_loop(&self, label: &Option<String>) -> Option<usize> {
        match label {
            None => self.loops.len().checked_sub(1),
            Some(l) => self
                .loops
                .iter()
                .rposition(|c| c.label.as_deref() == Some(l.as_str())),
        }
    }

    fn compound(&mut self, op: AssignOp, cur: Val, rhs: Val, span: Span, st: &mut St) -> Val {
        let bop = match op {
            AssignOp::AddAssign => BinOp::Add,
            AssignOp::SubAssign => BinOp::Sub,
            AssignOp::MulAssign => BinOp::Mul,
            AssignOp::DivAssign => BinOp::Div,
            AssignOp::BitAndAssign => BinOp::BitAnd,
            AssignOp::BitOrAssign => BinOp::BitOr,
            AssignOp::BitXorAssign => BinOp::BitXor,
            AssignOp::ShlAssign => BinOp::Shl,
            AssignOp::ShrAssign => BinOp::Shr,
            AssignOp::Assign => return rhs,
        };
        self.binop(bop, cur, rhs, span, st)
    }

    fn read_path(&mut self, path: &[String], st: &mut St, span: Span) -> Val {
        let Some(slot) = st.env.get(&path[0]) else {
            self.unsupported(span, format!("unknown variable `{}`", path[0]));
            return Val::Opaque;
        };
        let mut v = slot.val.clone();
        for f in &path[1..] {
            v = match v {
                Val::Struct(_, m) => m.get(f).cloned().unwrap_or(Val::Opaque),
                Val::Tuple(vs) => f
                    .parse::<usize>()
                    .ok()
                    .and_then(|i| vs.get(i).cloned())
                    .unwrap_or(Val::Opaque),
                _ => Val::Opaque,
            };
        }
        v
    }

    fn write_path(&mut self, path: &[String], val: Val, span: Span, st: &mut St) {
        let Some(slot) = st.env.get(&path[0]).cloned() else {
            self.unsupported(
                span,
                format!("assignment to unknown variable `{}`", path[0]),
            );
            return;
        };
        if path.len() == 1 {
            let v = self.coerce(val, &slot.dty, span, st, "assignment");
            st.env.insert(
                path[0].clone(),
                Slot {
                    val: v,
                    dty: slot.dty,
                },
            );
            return;
        }
        // field update with subtype coercion of the leaf
        let sname = match &slot.val {
            Val::Struct(n, _) => Some(n.clone()),
            _ => None,
        };
        let leaf_dty = sname
            .as_ref()
            .and_then(|n| self.m.structs.get(n))
            .and_then(|fs| {
                fs.iter()
                    .find(|(f, _)| *f == path[1])
                    .map(|(_, t)| t.clone())
            })
            .map(|t| self.m.resolve(&t));
        let val = match (&leaf_dty, path.len()) {
            (Some(d), 2) => self.coerce(val, d, span, st, "field assignment"),
            _ => val,
        };
        fn set(v: &mut Val, path: &[String], val: Val) -> bool {
            if path.is_empty() {
                *v = val;
                return true;
            }
            match v {
                Val::Struct(_, m) => match m.get_mut(&path[0]) {
                    Some(x) => set(x, &path[1..], val),
                    None => false,
                },
                Val::Tuple(vs) => match path[0].parse::<usize>().ok().and_then(|i| vs.get_mut(i)) {
                    Some(x) => set(x, &path[1..], val),
                    None => false,
                },
                _ => false,
            }
        }
        let mut root = slot.val.clone();
        if !set(&mut root, &path[1..], val) {
            self.unsupported(span, "assignment to an unmodelled field path");
            root = self.havoc(&slot.dty, &path[0], st, false, 0);
        }
        st.env.insert(
            path[0].clone(),
            Slot {
                val: root,
                dty: slot.dty,
            },
        );
    }

    fn ite_val(&mut self, c: F, a: Val, b: Val, dty: &DTy, st: &mut St) -> Val {
        if a == b {
            return a;
        }
        match (&a, &b) {
            (Val::Int(la, ta), Val::Int(lb, _)) => {
                let v = Lin::var(self.fresh("ite"));
                st.facts.push(F::or(vec![
                    F::and(vec![c.clone(), F::eq_terms(&v, la).unwrap_or(F::True)]),
                    F::and(vec![c.not(), F::eq_terms(&v, lb).unwrap_or(F::True)]),
                ]));
                Val::Int(v, *ta)
            }
            (Val::Bool(fa), Val::Bool(fb)) => Val::Bool(F::or(vec![
                F::and(vec![c.clone(), fa.clone()]),
                F::and(vec![c.not(), fb.clone()]),
            ])),
            _ => {
                st.approx = true;
                self.havoc(dty, "ite", st, false, 0)
            }
        }
    }

    // ----- merging ----------------------------------------------------------------------

    fn join(&mut self, base: &St, states: Vec<St>) -> St {
        let live: Vec<St> = states.into_iter().filter(|s| s.live).collect();
        if live.is_empty() {
            let mut s = base.clone();
            s.live = false;
            return s;
        }
        if live.len() == 1 {
            return live.into_iter().next().unwrap_or_else(|| base.clone());
        }
        let blen = base.facts.len();
        let mut eqs: Vec<Vec<F>> = vec![Vec::new(); live.len()];
        let mut global: Vec<F> = Vec::new();
        let mut env = Env::new();
        for (k, bslot) in &base.env {
            let vals: Vec<Val> = live
                .iter()
                .map(|s| s.env.get(k).map(|x| x.val.clone()).unwrap_or(Val::Opaque))
                .collect();
            let merged = self.merge_vals(k, &vals, &bslot.dty, &mut eqs, &mut global, 0);
            env.insert(
                k.clone(),
                Slot {
                    val: merged,
                    dty: bslot.dty.clone(),
                },
            );
        }
        let mut facts = base.facts.clone();
        facts.extend(global);
        let mut disj = Vec::with_capacity(live.len());
        for (i, s) in live.iter().enumerate() {
            let mut conj: Vec<F> = s.facts.get(blen..).map(|x| x.to_vec()).unwrap_or_default();
            conj.append(&mut eqs[i]);
            disj.push(F::and(conj));
        }
        facts.push(F::or(disj));
        St {
            facts,
            env,
            live: true,
            approx: live.iter().any(|s| s.approx) || base.approx,
        }
    }

    fn merge_vals(
        &mut self,
        name: &str,
        vals: &[Val],
        dty: &DTy,
        eqs: &mut [Vec<F>],
        global: &mut Vec<F>,
        depth: usize,
    ) -> Val {
        if vals.windows(2).all(|w| w[0] == w[1]) {
            return vals[0].clone();
        }
        if depth > 8 {
            return Val::Opaque;
        }
        if vals.iter().all(|v| matches!(v, Val::Int(..))) {
            let v = Lin::var(self.fresh(&format!("{name}#")));
            let mut ty = None;
            for (i, x) in vals.iter().enumerate() {
                if let Val::Int(l, t) = x {
                    ty = ty.or(*t);
                    eqs[i].push(F::eq_terms(&v, l).unwrap_or(F::True));
                }
            }
            return Val::Int(v, ty);
        }
        if vals.iter().all(|v| matches!(v, Val::Bool(_))) {
            let b = self.fresh(&format!("{name}#"));
            let bl = Lin::var(b);
            global.push(F::ge(bl.clone()));
            global.push(F::ge(Lin::constant(1).sub(&bl).unwrap_or_default()));
            let fb = F::ge(bl.add_k(-1).unwrap_or_default());
            for (i, x) in vals.iter().enumerate() {
                if let Val::Bool(f) = x {
                    eqs[i].push(F::or(vec![
                        F::and(vec![fb.clone(), f.clone()]),
                        F::and(vec![fb.not(), f.not()]),
                    ]));
                }
            }
            return Val::Bool(fb);
        }
        if vals.iter().all(|v| matches!(v, Val::Arr(_))) {
            let arrs: Vec<&ArrV> = vals
                .iter()
                .filter_map(|v| {
                    if let Val::Arr(a) = v {
                        Some(a.as_ref())
                    } else {
                        None
                    }
                })
                .collect();
            let lens: Vec<Val> = arrs
                .iter()
                .map(|a| Val::Int(a.len.clone(), Some(I64)))
                .collect();
            let len = match self.merge_vals(
                &format!("len({name})"),
                &lens,
                &DTy::int(I64),
                eqs,
                global,
                depth + 1,
            ) {
                Val::Int(l, _) => l,
                _ => Lin::var(self.fresh("len")),
            };
            let elem_d = arrs[0].elem.clone();
            let elems = if arrs.iter().all(|a| {
                a.elems.as_ref().map(|e| e.len()) == arrs[0].elems.as_ref().map(|e| e.len())
            }) && arrs[0].elems.is_some()
            {
                let n = arrs[0].elems.as_ref().map(|e| e.len()).unwrap_or(0);
                let mut out = Vec::with_capacity(n);
                for j in 0..n {
                    let col: Vec<Val> = arrs
                        .iter()
                        .map(|a| {
                            a.elems
                                .as_ref()
                                .map(|e| e[j].clone())
                                .unwrap_or(Val::Opaque)
                        })
                        .collect();
                    out.push(self.merge_vals(
                        &format!("{name}[{j}]"),
                        &col,
                        &elem_d,
                        eqs,
                        global,
                        depth + 1,
                    ));
                }
                Some(out)
            } else {
                None
            };
            return Val::Arr(Box::new(ArrV {
                len,
                elems,
                elem: elem_d,
            }));
        }
        if let Val::Struct(sn, first) = &vals[0] {
            if vals
                .iter()
                .all(|v| matches!(v, Val::Struct(n, _) if n == sn))
            {
                let mut out = BTreeMap::new();
                for k in first.keys() {
                    let col: Vec<Val> = vals
                        .iter()
                        .map(|v| match v {
                            Val::Struct(_, m) => m.get(k).cloned().unwrap_or(Val::Opaque),
                            _ => Val::Opaque,
                        })
                        .collect();
                    let fd = self
                        .m
                        .structs
                        .get(sn)
                        .and_then(|fs| fs.iter().find(|(f, _)| f == k).map(|(_, t)| t.clone()))
                        .map(|t| self.m.resolve(&t))
                        .unwrap_or(DTy::Opaque);
                    out.insert(
                        k.clone(),
                        self.merge_vals(&format!("{name}.{k}"), &col, &fd, eqs, global, depth + 1),
                    );
                }
                return Val::Struct(sn.clone(), out);
            }
        }
        if let Val::Tuple(first) = &vals[0] {
            let n = first.len();
            if vals
                .iter()
                .all(|v| matches!(v, Val::Tuple(x) if x.len() == n))
            {
                let mut out = Vec::with_capacity(n);
                for j in 0..n {
                    let col: Vec<Val> = vals
                        .iter()
                        .map(|v| match v {
                            Val::Tuple(x) => x[j].clone(),
                            _ => Val::Opaque,
                        })
                        .collect();
                    let d = match dty {
                        DTy::Tuple(ts) => ts.get(j).cloned().unwrap_or(DTy::Opaque),
                        _ => DTy::Opaque,
                    };
                    out.push(self.merge_vals(name, &col, &d, eqs, global, depth + 1));
                }
                return Val::Tuple(out);
            }
        }
        if vals.iter().all(|v| matches!(v, Val::Float)) {
            return Val::Float;
        }
        Val::Opaque
    }

    // ----- loops ------------------------------------------------------------------------

    fn assigned_in(&self, stmts: &[Stmt], out: &mut BTreeSet<String>) {
        fn expr_inouts(e: &Expr, out: &mut BTreeSet<String>) {
            match e {
                Expr::Call { args, .. } => {
                    for a in args {
                        if a.mode != ArgMode::Let {
                            if let Some(p) = path_name(&a.expr) {
                                out.insert(p[0].clone());
                            }
                        }
                        expr_inouts(&a.expr, out);
                    }
                }
                Expr::MethodCall { receiver, args, .. } => {
                    if let Some(p) = path_name(receiver) {
                        out.insert(p[0].clone());
                    }
                    for a in args {
                        if a.mode != ArgMode::Let {
                            if let Some(p) = path_name(&a.expr) {
                                out.insert(p[0].clone());
                            }
                        }
                        expr_inouts(&a.expr, out);
                    }
                }
                Expr::Binary { lhs, rhs, .. } => {
                    expr_inouts(lhs, out);
                    expr_inouts(rhs, out);
                }
                Expr::UnaryNeg { inner, .. } | Expr::UnaryNot { inner, .. } => {
                    expr_inouts(inner, out)
                }
                Expr::IfExpr {
                    cond,
                    then_expr,
                    else_expr,
                    ..
                } => {
                    expr_inouts(cond, out);
                    expr_inouts(then_expr, out);
                    expr_inouts(else_expr, out);
                }
                Expr::Index {
                    receiver, index, ..
                } => {
                    expr_inouts(receiver, out);
                    expr_inouts(index, out);
                }
                _ => {}
            }
        }
        for s in stmts {
            match s {
                Stmt::Assign { target, value, .. } => {
                    out.insert(target.split('.').next().unwrap_or("").to_string());
                    expr_inouts(value, out);
                }
                Stmt::IndexAssign {
                    target,
                    index,
                    value,
                    ..
                } => {
                    out.insert(target.split('.').next().unwrap_or("").to_string());
                    expr_inouts(index, out);
                    expr_inouts(value, out);
                }
                Stmt::MultiIndexAssign { target, .. } | Stmt::DynamicFieldAssign { target, .. } => {
                    out.insert(target.split('.').next().unwrap_or("").to_string());
                }
                Stmt::Let { init, .. }
                | Stmt::TupleLet { init, .. }
                | Stmt::ArrayLet { init, .. }
                | Stmt::BitLet { init, .. } => expr_inouts(init, out),
                Stmt::If {
                    cond,
                    then_body,
                    else_body,
                    ..
                } => {
                    expr_inouts(cond, out);
                    self.assigned_in(then_body, out);
                    self.assigned_in(else_body, out);
                }
                Stmt::Guard {
                    cond, else_body, ..
                } => {
                    expr_inouts(cond, out);
                    self.assigned_in(else_body, out);
                }
                Stmt::While { cond, body, .. } => {
                    expr_inouts(cond, out);
                    self.assigned_in(body, out);
                }
                Stmt::ForRange { body, .. } | Stmt::ForIn { body, .. } => {
                    self.assigned_in(body, out)
                }
                Stmt::Match {
                    scrutinee, arms, ..
                } => {
                    expr_inouts(scrutinee, out);
                    for a in arms {
                        self.assigned_in(&a.body, out);
                    }
                }
                Stmt::Return { expr: Some(e), .. } | Stmt::Expr { expr: e, .. } => {
                    expr_inouts(e, out)
                }
                _ => {}
            }
        }
    }

    fn havoc_vars(&mut self, names: &BTreeSet<String>, st: &mut St) {
        for n in names {
            if let Some(slot) = st.env.get(n).cloned() {
                // Arrays keep their (immutable) length when the loop only writes elements.
                let v = match &slot.val {
                    Val::Arr(a) => Val::Arr(Box::new(ArrV {
                        len: a.len.clone(),
                        elems: None,
                        elem: a.elem.clone(),
                    })),
                    _ => self.havoc(&slot.dty, &format!("{n}@loop"), st, false, 0),
                };
                st.env.insert(
                    n.clone(),
                    Slot {
                        val: v,
                        dty: slot.dty,
                    },
                );
            }
        }
        st.approx = true;
    }

    fn split_pragmas(body: &[Stmt]) -> (Vec<&Expr>, Option<&Expr>, &[Stmt]) {
        let mut invs = Vec::new();
        let mut var = None;
        let mut i = 0;
        while i < body.len() {
            let Stmt::Expr { expr, .. } = &body[i] else {
                break;
            };
            let Expr::Call { callee, args, .. } = expr.as_ref() else {
                break;
            };
            match callee_name(callee).as_deref() {
                Some("loop_invariant") if args.len() == 1 => invs.push(&args[0].expr),
                Some("loop_variant") if args.len() == 1 => var = Some(&args[0].expr),
                _ => break,
            }
            i += 1;
        }
        (invs, var, &body[i..])
    }

    fn exec_while(
        &mut self,
        label: &Option<String>,
        cond: &Expr,
        inv_clause: Option<&Expr>,
        dec_clause: Option<&Expr>,
        body: &[Stmt],
        st: &mut St,
    ) {
        let (mut invs, pvar, rest) = Self::split_pragmas(body);
        if let Some(i) = inv_clause {
            invs.insert(0, i);
        }
        let variant = dec_clause.or(pvar);
        let span = cond.span();
        // 1. initiation
        for inv in &invs {
            let mut s = st.clone();
            let g = self.spec(inv, &mut s);
            self.oblige(
                &s,
                CheckKind::LoopInvInit,
                inv.span(),
                "loop invariant holds on entry",
                g,
            );
        }
        // 2. arbitrary iteration
        let mut assigned = BTreeSet::new();
        self.assigned_in(body, &mut assigned);
        let mut h = st.clone();
        self.havoc_vars(&assigned, &mut h);
        for inv in &invs {
            let f = self.spec(inv, &mut h);
            h.facts.push(f);
        }
        let cv = self.eval(cond, &mut h);
        let c = self.as_bool(cv, &mut h);
        let mut b = h.clone();
        b.facts.push(c.clone());
        let v0 = variant.map(|v| self.spec_int(v, &mut b));
        self.loops.push(LoopCtx {
            label: label.clone(),
            breaks: Vec::new(),
            conts: Vec::new(),
        });
        self.exec_block(rest, &mut b);
        let ctx = self.loops.pop().unwrap_or(LoopCtx {
            label: None,
            breaks: Vec::new(),
            conts: Vec::new(),
        });
        let mut ends = ctx.conts;
        if b.live {
            ends.push(b);
        }
        for mut e in ends {
            for inv in &invs {
                let g = self.spec(inv, &mut e);
                self.oblige(
                    &e,
                    CheckKind::LoopInvPreserve,
                    inv.span(),
                    "loop invariant preserved by each iteration",
                    g,
                );
            }
            if let (Some(v), Some(v0)) = (variant, &v0) {
                let v1 = self.spec_int(v, &mut e);
                let g = F::lt(&v1, v0).unwrap_or(F::False);
                self.oblige(
                    &e,
                    CheckKind::LoopVariant,
                    v.span(),
                    "loop variant strictly decreases",
                    g,
                );
            }
        }
        let _ = span;
        let mut exit = h.clone();
        exit.facts.push(c.not());
        let mut states = vec![exit];
        states.extend(ctx.breaks);
        *st = self.join(&h, states);
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_counted_loop(
        &mut self,
        label: &Option<String>,
        var: Option<&String>,
        a: &Lin,
        e: &Lin,
        ty: IntTy,
        elems: Option<(&String, ArrV)>,
        body: &[Stmt],
        span: Span,
        st: &mut St,
    ) {
        let (invs, variant, rest) = Self::split_pragmas(body);
        let hidden = format!("__idx{}", self.out.var_names.len());
        let ivar_name = var.cloned().unwrap_or(hidden);
        let run = F::lt(a, e).unwrap_or(F::True);
        let saved_i = st.env.get(&ivar_name).cloned();
        let saved_x = elems.as_ref().and_then(|(x, _)| st.env.get(*x).cloned());
        let bind = |g: &mut Self, s: &mut St, i: &Lin| {
            s.env.insert(
                ivar_name.clone(),
                Slot {
                    val: Val::Int(i.clone(), Some(ty)),
                    dty: DTy::int(ty),
                },
            );
            if let Some((x, arr)) = &elems {
                let v = g.read_elem(arr, i, s);
                let d = arr.elem.clone();
                s.env.insert((*x).clone(), Slot { val: v, dty: d });
            }
        };
        // initiation (only meaningful if the loop runs)
        for inv in &invs {
            let mut s = st.clone();
            s.facts.push(run.clone());
            bind(self, &mut s, a);
            let g = self.spec(inv, &mut s);
            self.oblige(
                &s,
                CheckKind::LoopInvInit,
                inv.span(),
                "loop invariant holds on entry",
                g,
            );
        }
        let mut assigned = BTreeSet::new();
        self.assigned_in(body, &mut assigned);
        assigned.remove(&ivar_name);
        // arbitrary iteration
        let mut h = st.clone();
        h.facts.push(run.clone());
        self.havoc_vars(&assigned, &mut h);
        let iv = Lin::var(self.fresh(&ivar_name));
        h.facts.push(F::le(a, &iv).unwrap_or(F::True));
        h.facts.push(F::lt(&iv, e).unwrap_or(F::True));
        bind(self, &mut h, &iv);
        for inv in &invs {
            let f = self.spec(inv, &mut h);
            h.facts.push(f);
        }
        let mut b = h.clone();
        let v0 = variant.map(|v| self.spec_int(v, &mut b));
        self.loops.push(LoopCtx {
            label: label.clone(),
            breaks: Vec::new(),
            conts: Vec::new(),
        });
        self.exec_block(rest, &mut b);
        let ctx = self.loops.pop().unwrap_or(LoopCtx {
            label: None,
            breaks: Vec::new(),
            conts: Vec::new(),
        });
        let mut ends = ctx.conts;
        if b.live {
            ends.push(b);
        }
        let next = iv.add_k(1).unwrap_or(iv.clone());
        for mut en in ends {
            if !invs.is_empty() {
                // invariant at the start of the next iteration (or at loop exit: i == end)
                en.env.insert(
                    ivar_name.clone(),
                    Slot {
                        val: Val::Int(next.clone(), Some(ty)),
                        dty: DTy::int(ty),
                    },
                );
                if let Some((x, _)) = &elems {
                    // the element variable is not meaningful after the last iteration
                    let d = en.env.get(*x).map(|s| s.dty.clone()).unwrap_or(DTy::Opaque);
                    let v = self.havoc(&d, x, &mut en, false, 0);
                    en.env.insert((*x).clone(), Slot { val: v, dty: d });
                }
                for inv in &invs {
                    let g = self.spec(inv, &mut en);
                    self.oblige(
                        &en,
                        CheckKind::LoopInvPreserve,
                        inv.span(),
                        "loop invariant preserved by each iteration",
                        g,
                    );
                }
            }
            if let (Some(v), Some(v0)) = (variant, &v0) {
                let v1 = self.spec_int(v, &mut en);
                let g = F::lt(&v1, v0).unwrap_or(F::False);
                self.oblige(
                    &en,
                    CheckKind::LoopVariant,
                    v.span(),
                    "loop variant strictly decreases",
                    g,
                );
            }
        }
        // exit: either the loop did not run, or it completed with i == end
        let mut notrun = st.clone();
        notrun.facts.push(run.not());
        let mut ran = st.clone();
        ran.facts.push(run);
        self.havoc_vars(&assigned, &mut ran);
        if !invs.is_empty() {
            let mut tmp = ran.clone();
            tmp.env.insert(
                ivar_name.clone(),
                Slot {
                    val: Val::Int(e.clone(), Some(ty)),
                    dty: DTy::int(ty),
                },
            );
            if let Some((x, _)) = &elems {
                let d = tmp
                    .env
                    .get(*x)
                    .map(|s| s.dty.clone())
                    .unwrap_or(DTy::Opaque);
                let v = self.havoc(&d, x, &mut tmp, false, 0);
                tmp.env.insert((*x).clone(), Slot { val: v, dty: d });
            }
            for inv in &invs {
                let f = self.spec(inv, &mut tmp);
                tmp.facts.push(f);
            }
            ran.facts = tmp.facts;
        }
        let mut states = vec![notrun, ran];
        for mut bs in ctx.breaks {
            bs.env.remove(&ivar_name);
            states.push(bs);
        }
        let mut joined = self.join(st, states);
        match saved_i {
            Some(s) => {
                joined.env.insert(ivar_name.clone(), s);
            }
            None => {
                joined.env.remove(&ivar_name);
            }
        }
        if let Some((x, _)) = &elems {
            match saved_x {
                Some(s) => {
                    joined.env.insert((*x).clone(), s);
                }
                None => {
                    joined.env.remove(*x);
                }
            }
        }
        let _ = span;
        *st = joined;
    }

    // ----- match ------------------------------------------------------------------------

    fn pattern_cond(&mut self, p: &Pattern, sv: &Val, st: &mut St) -> Option<F> {
        let int = |sv: &Val| {
            if let Val::Int(l, _) = sv {
                Some(l.clone())
            } else {
                None
            }
        };
        match p {
            Pattern::Wildcard(_) => Some(F::True),
            Pattern::Ident(name, _) => {
                if let Some(c) = self.m.consts.get(name) {
                    let l = int(sv)?;
                    return F::eq_terms(&l, &Lin::constant(c.0));
                }
                if let Some((ord, _)) = self.m.enum_ordinal(std::slice::from_ref(name)) {
                    if let Some(l) = int(sv) {
                        return F::eq_terms(&l, &Lin::constant(ord));
                    }
                }
                let d = self.dty_of(sv);
                st.env.insert(
                    name.clone(),
                    Slot {
                        val: sv.clone(),
                        dty: d,
                    },
                );
                Some(F::True)
            }
            Pattern::IntLit(v, _) => match sv {
                Val::Int(l, _) => F::eq_terms(l, &Lin::constant(*v as i128)),
                Val::Bool(f) => Some(if *v != 0 { f.clone() } else { f.not() }),
                _ => None,
            },
            Pattern::Range {
                start,
                end,
                inclusive,
                ..
            } => {
                let l = int(sv)?;
                let hi = if *inclusive {
                    *end as i128
                } else {
                    *end as i128 - 1
                };
                Some(Self::in_range(&l, *start as i128, hi))
            }
            Pattern::Or(ps, _) => {
                let mut v = Vec::new();
                for q in ps {
                    v.push(self.pattern_cond(q, sv, st)?);
                }
                Some(F::or(v))
            }
            Pattern::Variant { path, bindings, .. } => {
                if bindings.is_empty() {
                    if let (Some((ord, _)), Some(l)) = (self.m.enum_ordinal(path), int(sv)) {
                        return F::eq_terms(&l, &Lin::constant(ord));
                    }
                    if path.len() == 1 && (path[0] == "true" || path[0] == "false") {
                        if let Val::Bool(f) = sv {
                            return Some(if path[0] == "true" {
                                f.clone()
                            } else {
                                f.not()
                            });
                        }
                    }
                }
                for b in bindings {
                    st.env.insert(
                        b.clone(),
                        Slot {
                            val: Val::Opaque,
                            dty: DTy::Opaque,
                        },
                    );
                }
                None
            }
            Pattern::BitString { .. } => None,
        }
    }

    fn exec_match_arms(
        &mut self,
        sv: &Val,
        arms: &[MatchArm],
        span: Span,
        st: &mut St,
        mut run: impl FnMut(&mut Self, &[Stmt], &mut St) -> Val,
    ) -> Vec<(St, Val)> {
        let mut prev_not: Vec<F> = Vec::new();
        let mut all_known = true;
        let mut covers: Vec<F> = Vec::new();
        let mut out = Vec::new();
        for arm in arms {
            let mut s = st.clone();
            s.facts.extend(prev_not.iter().cloned());
            let c = self.pattern_cond(&arm.pattern, sv, &mut s);
            if c.is_none() {
                all_known = false;
                s.approx = true;
            }
            let c = c.unwrap_or(F::True);
            s.facts.push(c.clone());
            let full = match &arm.guard {
                Some(g) => {
                    let gv = self.eval(g, &mut s);
                    let gf = self.as_bool(gv, &mut s);
                    s.facts.push(gf.clone());
                    F::and(vec![c.clone(), gf])
                }
                None => c.clone(),
            };
            covers.push(full.clone());
            let v = run(self, &arm.body, &mut s);
            out.push((s, v));
            if all_known {
                prev_not.push(full.not());
            }
        }
        if all_known {
            let g = F::or(covers);
            if g != F::True {
                self.check(
                    st,
                    CheckKind::MatchExhaustive,
                    span,
                    "some match arm always applies",
                    g,
                );
            }
        }
        out
    }

    // ----- returns ----------------------------------------------------------------------

    fn exec_return(&mut self, e: Option<&Expr>, span: Span, st: &mut St) {
        let mut val = match e {
            Some(e) => self.eval(e, st),
            None => Val::Unit,
        };
        if !st.live {
            return;
        }
        let top = matches!(self.frames.last(), Some(FrameKind::Top { .. }));
        if top {
            let (ensures, ret_dty, inout) = match self.frames.last() {
                Some(FrameKind::Top {
                    ensures,
                    ret_dty,
                    inout,
                }) => (ensures.clone(), ret_dty.clone(), inout.clone()),
                _ => (Vec::new(), None, Vec::new()),
            };
            if let Some(d) = &ret_dty {
                val = self.coerce(val, d, span, st, "return value");
                if let (DTy::Struct(n), Val::Struct(..)) = (d, &val) {
                    if self.m.invariants.contains_key(n) {
                        let mut s = st.clone();
                        if let Some(g) = self.type_inv_formula(n, &val, &mut s) {
                            self.oblige(
                                &s,
                                CheckKind::TypeInvariant,
                                span,
                                format!("type invariant of `{n}` on return"),
                                g,
                            );
                        }
                    }
                }
            }
            for (p, d) in &inout {
                if let DTy::Struct(n) = d {
                    if self.m.invariants.contains_key(n) {
                        let v = st.env.get(p).map(|s| s.val.clone()).unwrap_or(Val::Opaque);
                        let mut s = st.clone();
                        if let Some(g) = self.type_inv_formula(n, &v, &mut s) {
                            self.oblige(
                                &s,
                                CheckKind::TypeInvariant,
                                span,
                                format!("type invariant of `{n}` on `inout {p}` at return"),
                                g,
                            );
                        }
                    }
                }
            }
            for ens in &ensures {
                let (binder, body) = match ens {
                    Expr::Closure { params, body, .. } => (
                        params.first().cloned().unwrap_or_else(|| "result".into()),
                        body.as_ref(),
                    ),
                    other => ("result".to_string(), other),
                };
                let mut s = st.clone();
                let d = self.dty_of(&val);
                s.env.insert(
                    binder.clone(),
                    Slot {
                        val: val.clone(),
                        dty: d.clone(),
                    },
                );
                if binder != "result" {
                    s.env.insert(
                        "result".into(),
                        Slot {
                            val: val.clone(),
                            dty: d,
                        },
                    );
                }
                let g = self.spec(body, &mut s);
                self.oblige(
                    &s,
                    CheckKind::Postcondition,
                    ens.span(),
                    "postcondition holds on return",
                    g,
                );
            }
        } else if let Some(FrameKind::Inline { rets }) = self.frames.last_mut() {
            rets.push((st.clone(), val));
        }
        st.live = false;
    }

    // ----- expressions ------------------------------------------------------------------

    fn read_elem(&mut self, a: &ArrV, i: &Lin, st: &mut St) -> Val {
        if let Some(es) = &a.elems {
            if let Some(k) = i.as_const() {
                if k >= 0 && (k as usize) < es.len() {
                    return es[k as usize].clone();
                }
            }
            if es.len() <= MAX_KNOWN_ELEMS
                && es.iter().all(|e| matches!(e, Val::Int(..)))
                && !es.is_empty()
            {
                let ty = if let Val::Int(_, t) = &es[0] {
                    *t
                } else {
                    None
                };
                let v = Lin::var(self.fresh("elem"));
                let mut disj = Vec::with_capacity(es.len());
                for (k, e) in es.iter().enumerate() {
                    if let Val::Int(l, _) = e {
                        disj.push(F::and(vec![
                            F::eq(i.add_k(-(k as i128)).unwrap_or_default()),
                            F::eq_terms(&v, l).unwrap_or(F::True),
                        ]));
                    }
                }
                // Only meaningful when the index is in bounds (checked separately).
                let inb = F::and(vec![
                    F::ge(i.clone()),
                    F::lt(i, &Lin::constant(es.len() as i128)).unwrap_or(F::False),
                ]);
                st.facts.push(F::implies(inb, F::or(disj)));
                return Val::Int(v, ty);
            }
        }
        let d = a.elem.clone();
        self.havoc(&d, "elem", st, false, 0)
    }

    fn eval(&mut self, e: &Expr, st: &mut St) -> Val {
        if !st.live {
            return Val::Opaque;
        }
        match e {
            Expr::IntLit { value, .. } => Val::Int(Lin::constant(*value as i128), None),
            Expr::CharLit { value, .. } => Val::Int(Lin::constant(*value as i128), int_ty("char")),
            Expr::BoolLit { value, .. } => Val::Bool(F::bool(*value)),
            Expr::FloatLit { .. } => Val::Float,
            Expr::StringLit { .. } => Val::Opaque,
            Expr::Path { segments, span } => self.eval_path(segments, *span, st),
            Expr::ArrayLit { elements, .. } => {
                let vals: Vec<Val> = elements.iter().map(|x| self.eval(x, st)).collect();
                let elem = vals.first().map(|v| self.dty_of(v)).unwrap_or(DTy::Opaque);
                Val::Arr(Box::new(ArrV {
                    len: Lin::constant(vals.len() as i128),
                    elems: Some(vals),
                    elem,
                }))
            }
            Expr::Tuple { elements, .. } => {
                Val::Tuple(elements.iter().map(|x| self.eval(x, st)).collect())
            }
            Expr::StructInit {
                path,
                fields,
                base,
                span,
                ..
            } => {
                let sname = path.last().cloned().unwrap_or_default();
                let decl = self.m.structs.get(&sname).cloned();
                let mut map = BTreeMap::new();
                if let Some(b) = base {
                    if let Val::Struct(_, m) = self.eval(b, st) {
                        map = m;
                    }
                }
                for (fname, fe) in fields {
                    let v = self.eval(fe, st);
                    let fd = decl
                        .as_ref()
                        .and_then(|fs| fs.iter().find(|(n, _)| n == fname).map(|(_, t)| t.clone()))
                        .map(|t| self.m.resolve(&t));
                    let v = match fd {
                        Some(d) => self.coerce(v, &d, *span, st, "field initialisation"),
                        None => v,
                    };
                    map.insert(fname.clone(), v);
                }
                if let Some(fs) = &decl {
                    for (n, t) in fs {
                        if !map.contains_key(n) {
                            let d = self.m.resolve(t);
                            let v = self.havoc(&d, n, st, false, 0);
                            map.insert(n.clone(), v);
                        }
                    }
                }
                let val = Val::Struct(sname.clone(), map);
                if self.m.invariants.contains_key(&sname) && !self.math {
                    let mut s = st.clone();
                    if let Some(g) = self.type_inv_formula(&sname, &val, &mut s) {
                        self.oblige(
                            &s,
                            CheckKind::TypeInvariant,
                            *span,
                            format!("type invariant of `{sname}` at construction"),
                            g.clone(),
                        );
                        st.facts.push(g);
                    }
                }
                val
            }
            Expr::Call {
                callee, args, span, ..
            } => self.eval_call(callee, args, *span, st),
            Expr::MethodCall {
                receiver,
                method,
                args,
                span,
            } => self.eval_method(receiver, method, args, *span, st),
            Expr::FieldAccess {
                receiver,
                field,
                span,
            } => {
                if field == "old" {
                    return self.eval_old(receiver, st);
                }
                if field == "now" {
                    return self.eval(receiver, st);
                }
                let r = self.eval(receiver, st);
                match r {
                    Val::Struct(_, m) => m.get(field).cloned().unwrap_or(Val::Opaque),
                    Val::Arr(a) if field == "len" || field == "length" => {
                        Val::Int(a.len.clone(), Some(I64))
                    }
                    Val::Tuple(vs) => field
                        .parse::<usize>()
                        .ok()
                        .and_then(|i| vs.get(i).cloned())
                        .unwrap_or(Val::Opaque),
                    _ => {
                        let _ = span;
                        Val::Opaque
                    }
                }
            }
            Expr::Index {
                receiver,
                index,
                span,
            } => {
                let r = self.eval(receiver, st);
                let Val::Arr(a) = r else {
                    let _ = self.eval(index, st);
                    self.unsupported(*span, "indexing into a value that is not a modelled array");
                    return Val::Opaque;
                };
                self.dollar.push(a.len.clone());
                let iv = self.eval(index, st);
                self.dollar.pop();
                let (i, _) = self.as_int(iv, st, *span);
                if !self.math {
                    let g = F::and(vec![
                        F::ge(i.clone()),
                        F::lt(&i, &a.len).unwrap_or(F::False),
                    ]);
                    self.check(st, CheckKind::Index, *span, "array index in bounds", g);
                }
                self.read_elem(&a, &i, st)
            }
            Expr::IndexDollar { span } => match self.dollar.last() {
                Some(l) => Val::Int(l.clone(), Some(I64)),
                None => {
                    self.unsupported(*span, "`$` outside of an index");
                    Val::Opaque
                }
            },
            Expr::Slice {
                receiver,
                start,
                end,
                inclusive,
                span,
            } => {
                let r = self.eval(receiver, st);
                let Val::Arr(a) = r else {
                    self.unsupported(*span, "slicing a value that is not a modelled array");
                    return Val::Opaque;
                };
                self.dollar.push(a.len.clone());
                let sv = self.eval(start, st);
                let ev = self.eval(end, st);
                self.dollar.pop();
                let (s, _) = self.as_int(sv, st, *span);
                let (e0, _) = self.as_int(ev, st, *span);
                let e = if *inclusive {
                    e0.add_k(1).unwrap_or(e0)
                } else {
                    e0
                };
                if !self.math {
                    let g = F::and(vec![
                        F::ge(s.clone()),
                        F::le(&s, &e).unwrap_or(F::False),
                        F::le(&e, &a.len).unwrap_or(F::False),
                    ]);
                    self.check(st, CheckKind::Index, *span, "slice bounds within array", g);
                }
                let len = e.sub(&s);
                let len = self.bound_lin(len, st, "slice_len");
                Val::Arr(Box::new(ArrV {
                    len,
                    elems: None,
                    elem: a.elem.clone(),
                }))
            }
            Expr::UnaryNeg { inner, span } => {
                let v = self.eval(inner, st);
                if matches!(v, Val::Float) {
                    return Val::Float;
                }
                let (l, t) = self.as_int(v, st, *span);
                self.binop(
                    BinOp::Sub,
                    Val::Int(Lin::constant(0), t),
                    Val::Int(l, t),
                    *span,
                    st,
                )
            }
            Expr::UnaryNot { inner, span } => {
                let v = self.eval(inner, st);
                match v {
                    Val::Bool(f) => Val::Bool(f.not()),
                    Val::Int(l, t) => {
                        // bitwise not: !x == -x - 1 (two's complement), never overflows
                        let r = l.neg().and_then(|n| n.add_k(-1));
                        let r = self.bound_lin(r, st, "bitnot");
                        match t {
                            Some(ty) if !ty.signed => {
                                // unsigned: !x == max - x
                                let r2 = Lin::constant(ty.max).sub(&l);
                                Val::Int(self.bound_lin(r2, st, "bitnot"), t)
                            }
                            _ => Val::Int(r, t),
                        }
                    }
                    _ => {
                        let _ = span;
                        let f = self.as_bool(v, st);
                        Val::Bool(f.not())
                    }
                }
            }
            Expr::Binary { op, lhs, rhs, span } => self.eval_binary(*op, lhs, rhs, *span, st),
            Expr::IfExpr {
                cond,
                then_expr,
                else_expr,
                ..
            } => {
                let cv = self.eval(cond, st);
                let c = self.as_bool(cv, st);
                if c == F::True {
                    return self.eval(then_expr, st);
                }
                if c == F::False {
                    return self.eval(else_expr, st);
                }
                let base = st.clone();
                let mut t = st.clone();
                t.facts.push(c.clone());
                let tv = self.eval(then_expr, &mut t);
                let mut f = st.clone();
                f.facts.push(c.not());
                let fv = self.eval(else_expr, &mut f);
                self.join_values(&base, vec![(t, tv), (f, fv)], st)
            }
            Expr::MatchExpr {
                scrutinee,
                arms,
                span,
            } => {
                let sv = self.eval(scrutinee, st);
                let base = st.clone();
                let pairs = self.exec_match_arms(&sv, arms, *span, st, |g, body, s| {
                    g.eval_block_value(body, s)
                });
                self.join_values(&base, pairs, st)
            }
            Expr::Block { stmts, .. } => self.eval_block_value(stmts, st),
            other => {
                self.unsupported(other.span(), "expression form outside the proof fragment");
                Val::Opaque
            }
        }
    }

    /// Evaluates a block used as a value: all statements but a trailing expression /
    /// `return`-less tail are executed; the tail provides the value.
    fn eval_block_value(&mut self, body: &[Stmt], st: &mut St) -> Val {
        if body.is_empty() {
            return Val::Unit;
        }
        let (last, init) = body.split_last().unwrap_or((&body[0], &[]));
        let before = st.env.clone();
        let mut declared: Vec<String> = Vec::new();
        for s in init {
            match s {
                Stmt::Let { name, .. } => declared.push(name.clone()),
                Stmt::TupleLet { names, .. } | Stmt::ArrayLet { names, .. } => {
                    declared.extend(names.iter().cloned())
                }
                Stmt::BitLet { segments, .. } => {
                    declared.extend(segments.iter().map(|s| s.0.clone()))
                }
                _ => {}
            }
        }
        self.exec_block_keep(init, st);
        let v = match last {
            Stmt::Expr { expr, .. } => self.eval(expr, st),
            other => {
                self.exec_stmt(other, st);
                Val::Unit
            }
        };
        for n in declared {
            match before.get(&n) {
                Some(slot) => {
                    st.env.insert(n, slot.clone());
                }
                None => {
                    st.env.remove(&n);
                }
            }
        }
        v
    }

    fn exec_block_keep(&mut self, stmts: &[Stmt], st: &mut St) {
        for s in stmts {
            if !st.live {
                break;
            }
            self.exec_stmt(s, st);
        }
    }

    fn join_values(&mut self, base: &St, pairs: Vec<(St, Val)>, st: &mut St) -> Val {
        const KEY: &str = "\u{0}value";
        let mut b = base.clone();
        b.env.insert(
            KEY.into(),
            Slot {
                val: Val::Unit,
                dty: DTy::Opaque,
            },
        );
        let states: Vec<St> = pairs
            .into_iter()
            .map(|(mut s, v)| {
                let d = self.dty_of(&v);
                s.env.insert(KEY.into(), Slot { val: v, dty: d });
                s
            })
            .collect();
        let first_dty = states
            .iter()
            .find(|s| s.live)
            .and_then(|s| s.env.get(KEY))
            .map(|s| s.dty.clone());
        if let Some(d) = first_dty {
            if let Some(slot) = b.env.get_mut(KEY) {
                slot.dty = d;
            }
        }
        let mut j = self.join(&b, states);
        let v = j.env.remove(KEY).map(|s| s.val).unwrap_or(Val::Opaque);
        *st = j;
        v
    }

    fn eval_old(&mut self, inner: &Expr, st: &mut St) -> Val {
        let Some(old) = self.old_envs.last().cloned() else {
            return self.eval(inner, st);
        };
        let saved = std::mem::replace(&mut st.env, old);
        let v = self.eval(inner, st);
        st.env = saved;
        v
    }

    fn eval_path(&mut self, segs: &[String], span: Span, st: &mut St) -> Val {
        if let Some(slot) = st.env.get(&segs[0]) {
            let mut v = slot.val.clone();
            for f in &segs[1..] {
                v = match v {
                    Val::Struct(_, m) => m.get(f).cloned().unwrap_or(Val::Opaque),
                    Val::Arr(a) if f == "len" => Val::Int(a.len.clone(), Some(I64)),
                    _ => Val::Opaque,
                };
            }
            return v;
        }
        if segs.len() == 1 {
            if let Some((c, t)) = self.m.consts.get(&segs[0]) {
                return Val::Int(Lin::constant(*c), *t);
            }
            match segs[0].as_str() {
                "true" => return Val::Bool(F::True),
                "false" => return Val::Bool(F::False),
                _ => {}
            }
        }
        if let Some((ord, _)) = self.m.enum_ordinal(segs) {
            return Val::Int(Lin::constant(ord), Some(I64));
        }
        // Integer type constants such as `i64.MAX` / `u8::MAX`.
        if segs.len() == 2 {
            if let Some(t) = int_ty(&segs[0]) {
                match segs[1].as_str() {
                    "MAX" => return Val::Int(Lin::constant(t.max), Some(t)),
                    "MIN" => return Val::Int(Lin::constant(t.min), Some(t)),
                    _ => {}
                }
            }
        }
        let _ = span;
        st.approx = true;
        Val::Opaque
    }

    fn eval_binary(&mut self, op: BinOp, lhs: &Expr, rhs: &Expr, span: Span, st: &mut St) -> Val {
        match op {
            BinOp::And | BinOp::Or => {
                let lv = self.eval(lhs, st);
                let l = self.as_bool(lv, st);
                let guard = if op == BinOp::And { l.clone() } else { l.not() };
                if guard == F::False {
                    return Val::Bool(l);
                }
                let mut s2 = st.clone();
                s2.facts.push(guard.clone());
                let rv = self.eval(rhs, &mut s2);
                let r = self.as_bool(rv, &mut s2);
                if s2.env != st.env {
                    let mut other = st.clone();
                    other.facts.push(guard.not());
                    let base = st.clone();
                    *st = self.join(&base, vec![s2, other]);
                } else {
                    let new: Vec<F> = s2.facts[st.facts.len()..].to_vec();
                    if !new.is_empty() {
                        st.facts.push(F::implies(guard, F::and(new)));
                    }
                    st.approx |= s2.approx;
                }
                Val::Bool(if op == BinOp::And {
                    F::and(vec![l, r])
                } else {
                    F::or(vec![l, r])
                })
            }
            BinOp::Pipe => match desugar_pipe_expr(lhs, rhs, span) {
                Some(e) => self.eval(&e, st),
                None => {
                    self.unsupported(span, "pipe form");
                    Val::Opaque
                }
            },
            _ => {
                let lv = self.eval(lhs, st);
                let rv = self.eval(rhs, st);
                self.binop(op, lv, rv, span, st)
            }
        }
    }

    fn binop(&mut self, op: BinOp, lv: Val, rv: Val, span: Span, st: &mut St) -> Val {
        use BinOp::*;
        if matches!(lv, Val::Float) || matches!(rv, Val::Float) {
            return match op {
                Eq | NotEq | Lt | LtEq | Gt | GtEq => {
                    st.approx = true;
                    Val::Bool(self.fresh_bool(st, "fcmp"))
                }
                _ => Val::Float,
            };
        }
        match op {
            Eq | NotEq => {
                let f = match (&lv, &rv) {
                    (Val::Bool(a), Val::Bool(b)) => F::or(vec![
                        F::and(vec![a.clone(), b.clone()]),
                        F::and(vec![a.not(), b.not()]),
                    ]),
                    (Val::Int(a, _), Val::Int(b, _)) => F::eq_terms(a, b).unwrap_or(F::True),
                    _ => {
                        st.approx = true;
                        return Val::Bool(self.fresh_bool(st, "cmp"));
                    }
                };
                return Val::Bool(if op == Eq { f } else { f.not() });
            }
            Lt | LtEq | Gt | GtEq => {
                let (Val::Int(a, _), Val::Int(b, _)) = (&lv, &rv) else {
                    st.approx = true;
                    return Val::Bool(self.fresh_bool(st, "cmp"));
                };
                let f = match op {
                    Lt => F::lt(a, b),
                    LtEq => F::le(a, b),
                    Gt => F::lt(b, a),
                    _ => F::le(b, a),
                };
                return Val::Bool(f.unwrap_or_else(|| {
                    st.approx = true;
                    F::True
                }));
            }
            In => {
                self.unsupported(span, "`in` operator");
                return Val::Opaque;
            }
            _ => {}
        }
        if let (Val::Bool(a), Val::Bool(b)) = (&lv, &rv) {
            match op {
                BitAnd => return Val::Bool(F::and(vec![a.clone(), b.clone()])),
                BitOr => return Val::Bool(F::or(vec![a.clone(), b.clone()])),
                BitXor => {
                    return Val::Bool(F::or(vec![
                        F::and(vec![a.clone(), b.not()]),
                        F::and(vec![a.not(), b.clone()]),
                    ]))
                }
                _ => {}
            }
        }
        let (a, ta) = self.as_int(lv, st, span);
        let (b, tb) = self.as_int(rv, st, span);
        let ty = ta.or(tb);
        let rt = ty.unwrap_or(I64);
        let math = self.math;
        let overflow = |g: &mut Self, st: &mut St, r: &Lin, what: &str| {
            if !math {
                let goal = Self::in_range(r, rt.min, rt.max);
                let desc = format!(
                    "{what} result fits in {}{} [{}, {}]",
                    if rt.signed { "i" } else { "u" },
                    rt.bits,
                    rt.min,
                    rt.max
                );
                g.check(st, CheckKind::Overflow, span, desc, goal);
            }
        };
        match op {
            Add | Sub | DotAdd | DotSub => {
                let r = if matches!(op, Add | DotAdd) {
                    a.add(&b)
                } else {
                    a.sub(&b)
                };
                let r = self.bound_lin(r, st, "arith");
                overflow(
                    self,
                    st,
                    &r,
                    if matches!(op, Add | DotAdd) {
                        "addition"
                    } else {
                        "subtraction"
                    },
                );
                Val::Int(r, ty)
            }
            Mul | DotMul => {
                let r = self.product(&a, &b, st);
                overflow(self, st, &r, "multiplication");
                Val::Int(r, ty)
            }
            Div | Rem | DotDiv => {
                if !math {
                    let g = F::eq(b.clone()).not();
                    self.check(st, CheckKind::DivZero, span, "divisor is not zero", g);
                    if rt.signed {
                        let g2 = F::and(vec![
                            F::eq_terms(&a, &Lin::constant(rt.min)).unwrap_or(F::True),
                            F::eq_terms(&b, &Lin::constant(-1)).unwrap_or(F::True),
                        ])
                        .not();
                        self.check(
                            st,
                            CheckKind::Overflow,
                            span,
                            format!("division does not overflow (MIN / -1) in i{}", rt.bits),
                            g2,
                        );
                    }
                }
                let (q, r) = self.divmod(&a, &b, st);
                if matches!(op, Rem) {
                    Val::Int(r, ty)
                } else {
                    Val::Int(q, ty)
                }
            }
            WrapAdd | WrapSub | WrapMul => {
                if rt.bits >= 100 {
                    self.unsupported(span, "wrapping arithmetic on wide type");
                }
                let w = Lin::var(self.fresh("wrap"));
                st.facts.push(Self::in_range(&w, rt.min, rt.max));
                if op != WrapMul {
                    let s = if op == WrapAdd { a.add(&b) } else { a.sub(&b) };
                    let s = self.bound_lin(s, st, "wrap");
                    let t = Lin::var(self.fresh("wrapk"));
                    st.facts.push(Self::in_range(&t, -1, 1));
                    let modulus = 1i128 << rt.bits;
                    if let Some(rhs) = t.scale(modulus).and_then(|x| s.sub(&x)) {
                        st.facts.push(F::eq_terms(&w, &rhs).unwrap_or(F::True));
                    }
                } else {
                    st.approx = true;
                }
                Val::Int(w, ty)
            }
            SatAdd | SatSub | SatMul => {
                let s = match op {
                    SatAdd => a.add(&b),
                    SatSub => a.sub(&b),
                    _ => Some(self.product(&a, &b, st)),
                };
                let s = self.bound_lin(s, st, "sat");
                let w = Lin::var(self.fresh("sat"));
                let (mn, mx) = (Lin::constant(rt.min), Lin::constant(rt.max));
                st.facts.push(F::or(vec![
                    F::and(vec![
                        F::lt(&mx, &s).unwrap_or(F::True),
                        F::eq_terms(&w, &mx).unwrap_or(F::True),
                    ]),
                    F::and(vec![
                        F::lt(&s, &mn).unwrap_or(F::True),
                        F::eq_terms(&w, &mn).unwrap_or(F::True),
                    ]),
                    F::and(vec![
                        Self::in_range(&s, rt.min, rt.max),
                        F::eq_terms(&w, &s).unwrap_or(F::True),
                    ]),
                ]));
                Val::Int(w, ty)
            }
            BitAnd | BitOr | BitXor => {
                let w = Lin::var(self.fresh("bits"));
                st.facts.push(Self::in_range(&w, rt.min, rt.max));
                st.approx = true;
                let nonneg = F::and(vec![F::ge(a.clone()), F::ge(b.clone())]);
                match op {
                    BitAnd => {
                        // x & c in [0, c] for c >= 0 ; for non-negative operands w <= min(a, b)
                        st.facts.push(F::implies(
                            F::ge(b.clone()),
                            F::and(vec![F::ge(w.clone()), F::le(&w, &b).unwrap_or(F::True)]),
                        ));
                        st.facts.push(F::implies(
                            F::ge(a.clone()),
                            F::and(vec![F::ge(w.clone()), F::le(&w, &a).unwrap_or(F::True)]),
                        ));
                    }
                    BitOr => {
                        st.facts.push(F::implies(
                            nonneg,
                            F::and(vec![
                                F::le(&a, &w).unwrap_or(F::True),
                                F::le(&b, &w).unwrap_or(F::True),
                                F::le(&w, &a.add(&b).unwrap_or(w.clone())).unwrap_or(F::True),
                            ]),
                        ));
                    }
                    _ => {
                        st.facts.push(F::implies(
                            nonneg,
                            F::and(vec![
                                F::ge(w.clone()),
                                F::le(&w, &a.add(&b).unwrap_or(w.clone())).unwrap_or(F::True),
                            ]),
                        ));
                    }
                }
                Val::Int(w, ty)
            }
            Shl | Shr => {
                let bits = rt.bits as i128;
                if !math {
                    let g = Self::in_range(&b, 0, bits - 1);
                    self.check(
                        st,
                        CheckKind::Shift,
                        span,
                        format!("shift amount in [0, {}]", bits - 1),
                        g,
                    );
                }
                let shift_one = |g: &mut Self, st: &mut St, k: i128| -> Lin {
                    if op == Shl {
                        let r = a.scale(1i128 << k);
                        g.bound_lin(r, st, "shl")
                    } else {
                        // arithmetic shift right == floor(a / 2^k)
                        let w = Lin::var(g.fresh("shr"));
                        let p = 1i128 << k;
                        if let Some(pw) = w.scale(p) {
                            st.facts.push(F::le(&pw, &a).unwrap_or(F::True));
                            if let Some(up) = pw.add_k(p - 1) {
                                st.facts.push(F::le(&a, &up).unwrap_or(F::True));
                            }
                        }
                        w
                    }
                };
                let r = if let Some(k) = b.as_const() {
                    if (0..bits.min(100)).contains(&k) {
                        shift_one(self, st, k)
                    } else {
                        Lin::var(self.fresh("shift"))
                    }
                } else {
                    // exact case analysis over every legal shift amount
                    let w = Lin::var(self.fresh("shift"));
                    let mut disj = Vec::new();
                    for k in 0..bits.min(64) {
                        let mut tmp = St {
                            facts: Vec::new(),
                            env: Env::new(),
                            live: true,
                            approx: false,
                        };
                        let rk = shift_one(self, &mut tmp, k);
                        let mut conj = vec![F::eq(b.add_k(-k).unwrap_or_default())];
                        conj.extend(tmp.facts);
                        conj.push(F::eq_terms(&w, &rk).unwrap_or(F::True));
                        disj.push(F::and(conj));
                    }
                    st.facts.push(F::or(disj));
                    w
                };
                if op == Shl {
                    overflow(self, st, &r, "left shift");
                }
                Val::Int(r, ty)
            }
            _ => {
                self.unsupported(span, format!("operator {op:?}"));
                Val::Opaque
            }
        }
    }

    /// Exact truncated (toward zero) division: `a = b*q + r`, `|r| < |b|`, `sign(r) = sign(a)`.
    fn divmod(&mut self, a: &Lin, b: &Lin, st: &mut St) -> (Lin, Lin) {
        let q = Lin::var(self.fresh("quot"));
        let bq = self.product(b, &q, st);
        let r = a.sub(&bq);
        let r = self.bound_lin(r, st, "rem");
        let rb = F::or(vec![
            F::and(vec![
                F::ge(b.add_k(-1).unwrap_or_default()),
                F::lt(&r, b).unwrap_or(F::True),
                F::lt(&b.neg().unwrap_or_default(), &r).unwrap_or(F::True),
            ]),
            F::and(vec![
                F::ge(b.neg().and_then(|x| x.add_k(-1)).unwrap_or_default()),
                F::lt(&r, &b.neg().unwrap_or_default()).unwrap_or(F::True),
                F::lt(b, &r).unwrap_or(F::True),
            ]),
        ]);
        let sign = F::or(vec![
            F::and(vec![F::ge(a.clone()), F::ge(r.clone())]),
            F::and(vec![
                F::lt(a, &Lin::constant(0)).unwrap_or(F::True),
                F::le(&r, &Lin::constant(0)).unwrap_or(F::True),
            ]),
        ]);
        // Only meaningful when b != 0 (the division check guards the path otherwise).
        st.facts
            .push(F::implies(F::eq(b.clone()).not(), F::and(vec![rb, sign])));
        // Valid magnitude lemmas |q| <= |a| with sign(q) = sign(a)*sign(b), stated
        // linearly so proofs about quotients rarely need nonlinear search.
        if b.as_const().is_none() {
            let zero = Lin::constant(0);
            let a_nn = F::ge(a.clone());
            let a_np = F::le(a, &zero).unwrap_or(F::False);
            let b_pos = F::ge(b.add_k(-1).unwrap_or_default());
            let b_neg = F::le(b, &Lin::constant(-1)).unwrap_or(F::False);
            let na = a.neg().unwrap_or_default();
            let lemma = |c1: &F, c2: &F, lo: &Lin, hi: &Lin| {
                F::implies(
                    F::and(vec![c1.clone(), c2.clone()]),
                    F::and(vec![
                        F::le(lo, &q).unwrap_or(F::True),
                        F::le(&q, hi).unwrap_or(F::True),
                    ]),
                )
            };
            st.facts.push(lemma(&a_nn, &b_pos, &zero, a));
            st.facts.push(lemma(&a_nn, &b_neg, &na, &zero));
            st.facts.push(lemma(&a_np, &b_pos, a, &zero));
            st.facts.push(lemma(&a_np, &b_neg, &zero, &na));
        }
        (q, r)
    }

    // ----- calls ------------------------------------------------------------------------

    fn eval_method(
        &mut self,
        receiver: &Expr,
        method: &str,
        args: &[CallArg],
        span: Span,
        st: &mut St,
    ) -> Val {
        match method {
            "len" | "length" if args.is_empty() => {
                let r = self.eval(receiver, st);
                if let Val::Arr(a) = r {
                    return Val::Int(a.len.clone(), Some(I64));
                }
                st.approx = true;
                let v = Lin::var(self.fresh("len"));
                st.facts.push(F::ge(v.clone()));
                return Val::Int(v, Some(I64));
            }
            "abs" | "min" | "max" | "clamp" => {
                let mut all = vec![CallArg {
                    label: None,
                    mode: ArgMode::Let,
                    expr: receiver.clone(),
                    span,
                }];
                all.extend(args.iter().cloned());
                if let Some(v) = self.builtin(method, &all, span, st) {
                    return v;
                }
            }
            _ => {}
        }
        // user-defined method: find by receiver struct type
        let rv = self.eval(receiver, st);
        let tname = match &rv {
            Val::Struct(n, _) => Some(n.clone()),
            _ => None,
        };
        let decl = tname
            .as_ref()
            .and_then(|t| {
                self.m
                    .methods
                    .get(&(t.clone(), method.to_string()))
                    .copied()
            })
            .or_else(|| {
                let hits: Vec<&FnDecl> = self
                    .m
                    .methods
                    .iter()
                    .filter(|((_, m), _)| m == method)
                    .map(|(_, f)| *f)
                    .collect();
                if hits.len() == 1 {
                    Some(hits[0])
                } else {
                    None
                }
            });
        if let Some(f) = decl {
            let recv_mode = f.params.first().map(|p| p.mode).unwrap_or(ParamMode::Let);
            let mut all = vec![CallArg {
                label: None,
                mode: if recv_mode == ParamMode::Inout {
                    ArgMode::Inout
                } else {
                    ArgMode::Let
                },
                expr: receiver.clone(),
                span,
            }];
            all.extend(args.iter().cloned());
            return self.call_user(f, &all, span, st);
        }
        for a in args {
            let _ = self.eval(&a.expr, st);
        }
        if let Some(p) = path_name(receiver) {
            if let Some(slot) = st.env.get(&p[0]).cloned() {
                // unknown method may mutate its receiver
                let v = match slot.val {
                    Val::Arr(a) => {
                        let len = Lin::var(self.fresh("len"));
                        st.facts.push(F::ge(len.clone()));
                        Val::Arr(Box::new(ArrV {
                            len,
                            elems: None,
                            elem: a.elem,
                        }))
                    }
                    _ => self.havoc(&slot.dty, &p[0], st, false, 0),
                };
                st.env.insert(
                    p[0].clone(),
                    Slot {
                        val: v,
                        dty: slot.dty,
                    },
                );
            }
        }
        self.assume_note(format!(
            "unverified method `.{method}()` is assumed free of run-time errors"
        ));
        st.approx = true;
        Val::Opaque
    }

    fn builtin(&mut self, name: &str, args: &[CallArg], span: Span, st: &mut St) -> Option<Val> {
        let n = args.len();
        match (name, n) {
            ("abs", 1) | ("abs_i64", 1) => {
                let v = self.eval(&args[0].expr, st);
                if matches!(v, Val::Float) {
                    return Some(Val::Float);
                }
                let (x, t) = self.as_int(v, st, span);
                let rt = t.unwrap_or(I64);
                if !self.math && rt.signed {
                    let g = F::eq_terms(&x, &Lin::constant(rt.min))
                        .unwrap_or(F::True)
                        .not();
                    self.check(
                        st,
                        CheckKind::Overflow,
                        span,
                        "abs() argument is not MIN",
                        g,
                    );
                }
                let w = Lin::var(self.fresh("abs"));
                st.facts.push(F::or(vec![
                    F::and(vec![
                        F::ge(x.clone()),
                        F::eq_terms(&w, &x).unwrap_or(F::True),
                    ]),
                    F::and(vec![
                        F::lt(&x, &Lin::constant(0)).unwrap_or(F::True),
                        F::eq_terms(&w, &x.neg().unwrap_or_default()).unwrap_or(F::True),
                    ]),
                ]));
                Some(Val::Int(w, t))
            }
            ("min", 2) | ("max", 2) | ("min_i64", 2) | ("max_i64", 2) => {
                let av = self.eval(&args[0].expr, st);
                let bv = self.eval(&args[1].expr, st);
                if matches!(av, Val::Float) || matches!(bv, Val::Float) {
                    return Some(Val::Float);
                }
                let (a, ta) = self.as_int(av, st, span);
                let (b, tb) = self.as_int(bv, st, span);
                let w = Lin::var(self.fresh(name));
                let is_min = name.starts_with("min");
                let (c1, c2) = if is_min {
                    (F::le(&a, &b), F::lt(&b, &a))
                } else {
                    (F::le(&b, &a), F::lt(&a, &b))
                };
                st.facts.push(F::or(vec![
                    F::and(vec![
                        c1.unwrap_or(F::True),
                        F::eq_terms(&w, &a).unwrap_or(F::True),
                    ]),
                    F::and(vec![
                        c2.unwrap_or(F::True),
                        F::eq_terms(&w, &b).unwrap_or(F::True),
                    ]),
                ]));
                Some(Val::Int(w, ta.or(tb)))
            }
            ("clamp", 3) | ("clamp_i64", 3) => {
                let xv = self.eval(&args[0].expr, st);
                let lv = self.eval(&args[1].expr, st);
                let hv = self.eval(&args[2].expr, st);
                if [&xv, &lv, &hv].iter().any(|v| matches!(v, Val::Float)) {
                    return Some(Val::Float);
                }
                let (x, t) = self.as_int(xv, st, span);
                let (lo, _) = self.as_int(lv, st, span);
                let (hi, _) = self.as_int(hv, st, span);
                let w = Lin::var(self.fresh("clamp"));
                // max(lo, min(x, hi))
                st.facts.push(F::or(vec![
                    F::and(vec![
                        F::lt(&x, &lo).unwrap_or(F::True),
                        F::eq_terms(&w, &lo).unwrap_or(F::True),
                    ]),
                    F::and(vec![
                        F::le(&lo, &x).unwrap_or(F::True),
                        F::lt(&hi, &x).unwrap_or(F::True),
                        F::eq_terms(&w, &hi).unwrap_or(F::True),
                        F::le(&lo, &hi).unwrap_or(F::True),
                    ]),
                    F::and(vec![
                        F::le(&lo, &x).unwrap_or(F::True),
                        F::lt(&hi, &x).unwrap_or(F::True),
                        F::lt(&hi, &lo).unwrap_or(F::True),
                        F::eq_terms(&w, &lo).unwrap_or(F::True),
                    ]),
                    F::and(vec![
                        F::le(&lo, &x).unwrap_or(F::True),
                        F::le(&x, &hi).unwrap_or(F::True),
                        F::eq_terms(&w, &x).unwrap_or(F::True),
                    ]),
                ]));
                Some(Val::Int(w, t.or(Some(I64))))
            }
            ("len", 1) | ("length", 1) => {
                let v = self.eval(&args[0].expr, st);
                match v {
                    Val::Arr(a) => Some(Val::Int(a.len.clone(), Some(I64))),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn eval_call(&mut self, callee: &Expr, args: &[CallArg], span: Span, st: &mut St) -> Val {
        let Some(name) = callee_name(callee) else {
            self.unsupported(span, "call through a computed callee");
            for a in args {
                let _ = self.eval(&a.expr, st);
            }
            return Val::Opaque;
        };
        match name.as_str() {
            "assert" | "ghost_assert" if args.len() == 1 => {
                let mut s = st.clone();
                let g = self.spec(&args[0].expr, &mut s);
                self.oblige(&s, CheckKind::Assert, span, "assertion holds", g.clone());
                st.facts.extend(s.facts.drain(st.facts.len()..));
                st.facts.push(g);
                return Val::Unit;
            }
            "assume" if args.len() == 1 => {
                let g = self.spec(&args[0].expr, st);
                st.facts.push(g);
                self.assume_note(format!(
                    "`assume(...)` at line {} is trusted without proof",
                    span.line
                ));
                return Val::Unit;
            }
            "loop_invariant" | "loop_variant" => {
                // only meaningful at the head of a loop body; elsewhere a no-op spec
                return Val::Unit;
            }
            "unreachable" if args.is_empty() => {
                self.oblige(
                    st,
                    CheckKind::Unreachable,
                    span,
                    "this point is unreachable",
                    F::False,
                );
                st.live = false;
                return Val::Unit;
            }
            "old" if args.len() == 1 => return self.eval_old(&args[0].expr, st),
            "forall" | "exists" if args.len() == 3 => {
                return self.eval_quantifier(&name, args, span, st);
            }
            "static_assert" | "proof_hole" | "consume_linear" => return Val::Unit,
            "print" | "println" | "print_str" | "print_i64" => {
                for a in args {
                    let _ = self.eval(&a.expr, st);
                }
                return Val::Unit;
            }
            _ => {}
        }
        if let Some(t) = int_ty(&name) {
            if args.len() == 1 {
                let v = self.eval(&args[0].expr, st);
                if matches!(v, Val::Float) {
                    self.unsupported(span, "float to integer conversion");
                    let d = DTy::int(t);
                    return self.havoc(&d, "conv", st, false, 0);
                }
                let (l, _) = self.as_int(v, st, span);
                if !self.math {
                    let g = Self::in_range(&l, t.min, t.max);
                    self.check(
                        st,
                        CheckKind::Range,
                        span,
                        format!("conversion to {name} in range"),
                        g,
                    );
                }
                return Val::Int(l, Some(t));
            }
        }
        if let Some(f) = self.m.fns.get(&name).copied().or_else(|| {
            let short = name.rsplit('.').next().unwrap_or(&name);
            self.m.fns.get(short).copied()
        }) {
            return self.call_user(f, args, span, st);
        }
        if let Some(v) = self.builtin(&name, args, span, st) {
            return v;
        }
        // Unknown routine: evaluate arguments, havoc `inout` targets, result unknown.
        for a in args {
            let v = self.eval(&a.expr, st);
            let _ = v;
            if a.mode != ArgMode::Let {
                if let Some(p) = path_name(&a.expr) {
                    if let Some(slot) = st.env.get(&p[0]).cloned() {
                        let v = self.havoc(&slot.dty, &p[0], st, false, 0);
                        st.env.insert(
                            p[0].clone(),
                            Slot {
                                val: v,
                                dty: slot.dty,
                            },
                        );
                    }
                }
            }
        }
        self.assume_note(format!(
            "unverified routine `{name}` is assumed free of run-time errors"
        ));
        st.approx = true;
        Val::Opaque
    }

    fn call_user(&mut self, f: &FnDecl, args: &[CallArg], span: Span, st: &mut St) -> Val {
        self.out.callees.insert(f.name.clone());
        if f.attrs
            .iter()
            .any(|a| a.name == "trusted" || a.name == "extern")
        {
            self.assume_note(format!(
                "relies on @trusted/@extern specification of `{}`",
                f.name
            ));
        }
        // Bind arguments to parameters (labels, then positional, then defaults).
        let mut bound: Vec<Option<(Val, Option<Vec<String>>)>> = vec![None; f.params.len()];
        let mut pos = 0usize;
        for a in args {
            let idx = match &a.label {
                Some(l) => f.params.iter().position(|p| &p.name == l),
                None => {
                    while pos < f.params.len() && bound[pos].is_some() {
                        pos += 1;
                    }
                    if pos < f.params.len() {
                        Some(pos)
                    } else {
                        None
                    }
                }
            };
            let v = self.eval(&a.expr, st);
            let target = if a.mode == ArgMode::Inout {
                path_name(&a.expr)
            } else {
                None
            };
            if let Some(i) = idx {
                bound[i] = Some((v, target));
            }
        }
        let mut cenv = Env::new();
        let mut inouts: Vec<(String, Vec<String>, DTy)> = Vec::new();
        for (i, p) in f.params.iter().enumerate() {
            let dty = self.m.resolve(&p.ty);
            let (v, target) = match bound[i].take() {
                Some(x) => x,
                None => match &p.default {
                    Some(d) => (self.eval(d, st), None),
                    None => (self.havoc(&dty, &p.name, st, false, 0), None),
                },
            };
            let v = self.coerce(
                v,
                &dty,
                span,
                st,
                &format!("argument `{}` of `{}`", p.name, f.name),
            );
            if p.mode == ParamMode::Inout {
                if let Some(t) = target {
                    inouts.push((p.name.clone(), t, dty.clone()));
                }
            }
            cenv.insert(p.name.clone(), Slot { val: v, dty });
        }
        let pure_arg_lins: Option<Vec<Lin>> =
            if f.effects.is_empty() && f.params.iter().all(|p| p.mode == ParamMode::Let) {
                f.params
                    .iter()
                    .map(|p| match &cenv.get(&p.name)?.val {
                        Val::Int(l, _) => Some(l.clone()),
                        _ => None,
                    })
                    .collect()
            } else {
                None
            };
        // Preconditions.
        for r in &f.requires {
            let mut cs = St {
                facts: std::mem::take(&mut st.facts),
                env: cenv.clone(),
                live: true,
                approx: st.approx,
            };
            self.old_envs.push(cenv.clone());
            let g = self.spec(r, &mut cs);
            self.old_envs.pop();
            self.oblige(
                &cs,
                CheckKind::Precondition,
                span,
                format!("precondition of `{}` holds at call", f.name),
                g.clone(),
            );
            st.facts = cs.facts;
            st.facts.push(g);
        }
        // Recursive termination check (`decreases` measure strictly decreases & is non-negative).
        let is_rec_edge = f.name == self.cur_fn_name
            || (self.m.recursive.contains(&self.cur_fn_name) && self.m.recursive.contains(&f.name));
        if is_rec_edge && self.inline_depth == 0 {
            if let (Some((_, entry_m)), Some(callee_dec)) =
                (self.cur_fn_decreases.clone(), fn_decreases_expr(f))
            {
                let g_nn = F::ge(entry_m.clone());
                self.oblige(
                    st,
                    CheckKind::LoopVariant,
                    span,
                    format!(
                        "recursive termination measure of `{}` is non-negative",
                        self.cur_fn_name
                    ),
                    g_nn,
                );
                let mut cs = St {
                    facts: std::mem::take(&mut st.facts),
                    env: cenv.clone(),
                    live: true,
                    approx: st.approx,
                };
                let call_m = self.spec_int(callee_dec, &mut cs);
                let g_dec = F::lt(&call_m, &entry_m).unwrap_or(F::False);
                self.oblige(
                    &cs,
                    CheckKind::LoopVariant,
                    span,
                    format!(
                        "recursive call to `{}` strictly decreases termination measure",
                        f.name
                    ),
                    g_dec,
                );
                st.facts = cs.facts;
            }
        }
        let can_inline = f.ensures.is_empty()
            && !self.m.recursive.contains(&f.name)
            && self.inline_depth < 3
            && inouts.is_empty()
            && f.params.iter().all(|p| p.mode != ParamMode::Inout);
        if can_inline {
            let base_facts = st.facts.clone();
            let mut cs = St {
                facts: base_facts.clone(),
                env: cenv.clone(),
                live: true,
                approx: st.approx,
            };
            for r in &f.requires {
                let g = self.spec(r, &mut cs);
                cs.facts.push(g);
            }
            self.inline_depth += 1;
            self.suppress += 1;
            self.old_envs.push(cenv.clone());
            self.frames.push(FrameKind::Inline { rets: Vec::new() });
            let saved_loops = std::mem::take(&mut self.loops);
            self.exec_block(&f.body, &mut cs);
            if cs.live {
                self.exec_return(None, f.span, &mut cs);
            }
            self.loops = saved_loops;
            let rets = match self.frames.pop() {
                Some(FrameKind::Inline { rets }) => rets,
                _ => Vec::new(),
            };
            self.old_envs.pop();
            self.suppress -= 1;
            self.inline_depth -= 1;
            let base = St {
                facts: base_facts,
                env: Env::new(),
                live: true,
                approx: st.approx,
            };
            let pairs: Vec<(St, Val)> = rets
                .into_iter()
                .map(|(mut s, v)| {
                    s.env = Env::new();
                    (s, v)
                })
                .collect();
            let mut tmp = base.clone();
            let v = self.join_values(&base, pairs, &mut tmp);
            let env = std::mem::take(&mut st.env);
            *st = tmp;
            st.env = env;
            let ret = match &f.ret_ty {
                Some(t) if !is_void(&f.ret_ty) => {
                    let d = self.m.resolve(t);
                    match v {
                        Val::Int(l, _) => match d {
                            DTy::Int { base, .. } => Val::Int(l, Some(base)),
                            _ => Val::Int(l, None),
                        },
                        other => other,
                    }
                }
                _ => v,
            };
            if !st.live {
                // callee never returns normally
                return Val::Opaque;
            }
            self.record_pure_call_cc(&f.name, &pure_arg_lins, &ret, st);
            return ret;
        }
        // Modular call: assume the callee's postcondition.
        let ret_dty = if is_void(&f.ret_ty) {
            None
        } else {
            f.ret_ty.as_ref().map(|t| self.m.resolve(t))
        };
        let result = match &ret_dty {
            Some(d) => self.havoc(d, &format!("{}()", f.name), st, true, 0),
            None => Val::Unit,
        };
        let pre_env = cenv.clone();
        let mut post_env = cenv;
        for (p, target, dty) in &inouts {
            let nv = self.havoc(dty, &format!("{p}'"), st, true, 0);
            post_env.insert(
                p.clone(),
                Slot {
                    val: nv.clone(),
                    dty: dty.clone(),
                },
            );
            self.write_path(target, nv, span, st);
        }
        if !f.ensures.is_empty() {
            let mut cs = St {
                facts: std::mem::take(&mut st.facts),
                env: post_env,
                live: true,
                approx: st.approx,
            };
            self.old_envs.push(pre_env);
            for ens in &f.ensures {
                let (binder, body) = match ens {
                    Expr::Closure { params, body, .. } => (
                        params.first().cloned().unwrap_or_else(|| "result".into()),
                        body.as_ref(),
                    ),
                    other => ("result".to_string(), other),
                };
                let d = self.dty_of(&result);
                cs.env.insert(
                    binder.clone(),
                    Slot {
                        val: result.clone(),
                        dty: d.clone(),
                    },
                );
                cs.env.insert(
                    "result".into(),
                    Slot {
                        val: result.clone(),
                        dty: d,
                    },
                );
                let g = self.spec(body, &mut cs);
                cs.facts.push(g);
            }
            self.old_envs.pop();
            st.facts = cs.facts;
        }
        self.record_pure_call_cc(&f.name, &pure_arg_lins, &result, st);
        result
    }

    fn record_pure_call_cc(
        &mut self,
        fname: &str,
        pure_args: &Option<Vec<Lin>>,
        ret: &Val,
        st: &mut St,
    ) {
        let (Some(args_l), Val::Int(ret_l, _)) = (pure_args, ret) else {
            return;
        };
        for (prev_name, prev_args, prev_ret) in &self.pure_calls {
            if prev_name == fname && prev_args.len() == args_l.len() {
                let eqs = F::and(
                    args_l
                        .iter()
                        .zip(prev_args.iter())
                        .map(|(a, b)| F::eq_terms(a, b).unwrap_or(F::False))
                        .collect(),
                );
                let ret_eq = F::eq_terms(ret_l, prev_ret).unwrap_or(F::True);
                st.facts.push(F::implies(eqs, ret_eq));
            }
        }
        if self.pure_calls.len() < 64 {
            self.pure_calls
                .push((fname.to_string(), args_l.clone(), ret_l.clone()));
        }
    }

    /// Evaluates bounded universal (`forall(lo, hi, |i| P(i))`) and existential
    /// (`exists(lo, hi, |i| P(i))`) quantifiers into exact kernel-certifiable formulas.
    fn eval_quantifier(&mut self, name: &str, args: &[CallArg], span: Span, st: &mut St) -> Val {
        let is_all = name == "forall";
        let lo_v = self.eval(&args[0].expr, st);
        let hi_v = self.eval(&args[1].expr, st);
        let (lo, _) = self.as_int(lo_v, st, span);
        let (hi, _) = self.as_int(hi_v, st, span);
        let Expr::Closure { params, body, .. } = &args[2].expr else {
            self.unsupported(span, format!("`{name}` requires a closure predicate"));
            st.approx = true;
            return Val::Bool(self.fresh_bool(st, name));
        };
        let Some(binder) = params.first().cloned() else {
            self.unsupported(span, format!("`{name}` closure requires a binder variable"));
            st.approx = true;
            return Val::Bool(self.fresh_bool(st, name));
        };

        // Determine an exact static enclosure `[min_lo, max_hi]` for `[lo, hi)`.
        let enclosure: Option<(i128, i128, bool)> = match (lo.as_const(), hi.as_const()) {
            (Some(a), Some(b)) if b <= a => {
                return Val::Bool(if is_all { F::True } else { F::False })
            }
            (Some(a), Some(b)) if b - a <= 128 => Some((a, b, true)),
            _ => {
                let min_lo = Self::static_lower_bound(&lo, &st.facts);
                let max_hi = Self::static_upper_bound(&hi, &st.facts);
                match (min_lo, max_hi) {
                    (Some(a), Some(b)) if b <= a => {
                        return Val::Bool(if is_all { F::True } else { F::False })
                    }
                    (Some(a), Some(b)) if b - a <= 64 => Some((a, b, false)),
                    _ => None,
                }
            }
        };

        let Some((min_lo, max_hi, exact_const)) = enclosure else {
            self.unsupported(
                span,
                format!("`{name}` over unbounded or >64-element symbolic domain"),
            );
            st.approx = true;
            return Val::Bool(self.fresh_bool(st, name));
        };

        let saved_slot = st.env.get(&binder).cloned();
        let base_fact_len = st.facts.len();
        let mut terms = Vec::with_capacity((max_hi - min_lo) as usize);

        for k in min_lo..max_hi {
            let kl = Lin::constant(k);
            let in_dom = if exact_const {
                F::True
            } else {
                F::and(vec![
                    F::le(&lo, &kl).unwrap_or(F::False),
                    F::lt(&kl, &hi).unwrap_or(F::False),
                ])
            };
            let mut sub_st = st.clone();
            if !exact_const {
                sub_st.facts.push(in_dom.clone());
            }
            sub_st.env.insert(
                binder.clone(),
                Slot {
                    val: Val::Int(kl, Some(I64)),
                    dty: DTy::int(I64),
                },
            );
            let pv = self.eval(body, &mut sub_st);
            let pf = self.as_bool(pv, &mut sub_st);
            let extra_start = if exact_const {
                base_fact_len
            } else {
                base_fact_len + 1
            };
            for aux in sub_st.facts.drain(extra_start..) {
                if exact_const {
                    st.facts.push(aux);
                } else {
                    st.facts.push(F::implies(in_dom.clone(), aux));
                }
            }
            st.approx |= sub_st.approx;
            if exact_const {
                terms.push(pf);
            } else if is_all {
                terms.push(F::implies(in_dom, pf));
            } else {
                terms.push(F::and(vec![in_dom, pf]));
            }
        }

        match saved_slot {
            Some(s) => {
                st.env.insert(binder, s);
            }
            None => {
                st.env.remove(&binder);
            }
        }
        Val::Bool(if is_all { F::and(terms) } else { F::or(terms) })
    }

    fn static_lower_bound(l: &Lin, facts: &[F]) -> Option<i128> {
        if let Some(c) = l.as_const() {
            return Some(c);
        }
        if l.terms.len() != 1 || l.terms[0].1 != 1 {
            return None;
        }
        let v = l.terms[0].0;
        let mut best: Option<i128> = None;
        fn scan_lo(f: &F, v: Var, best: &mut Option<i128>) {
            match f {
                F::Ge(lin) if lin.terms.len() == 1 && lin.terms[0] == (v, 1) => {
                    let b = -lin.k;
                    if best.is_none_or(|cur| b > cur) {
                        *best = Some(b);
                    }
                }
                F::Eq(lin) if lin.terms.len() == 1 && lin.terms[0].0 == v => {
                    let c = lin.terms[0].1;
                    if c == 1 || c == -1 {
                        let b = if c == 1 { -lin.k } else { lin.k };
                        if best.is_none_or(|cur| b > cur) {
                            *best = Some(b);
                        }
                    }
                }
                F::And(fs) => fs.iter().for_each(|x| scan_lo(x, v, best)),
                _ => {}
            }
        }
        for f in facts {
            scan_lo(f, v, &mut best);
        }
        best.and_then(|b| b.checked_add(l.k))
    }

    fn static_upper_bound(l: &Lin, facts: &[F]) -> Option<i128> {
        if let Some(c) = l.as_const() {
            return Some(c);
        }
        if l.terms.len() != 1 || l.terms[0].1 != 1 {
            return None;
        }
        let v = l.terms[0].0;
        let mut best: Option<i128> = None;
        fn scan_hi(f: &F, v: Var, best: &mut Option<i128>) {
            match f {
                F::Ge(lin) if lin.terms.len() == 1 && lin.terms[0] == (v, -1) => {
                    let b = lin.k;
                    if best.is_none_or(|cur| b < cur) {
                        *best = Some(b);
                    }
                }
                F::Eq(lin) if lin.terms.len() == 1 && lin.terms[0].0 == v => {
                    let c = lin.terms[0].1;
                    if c == 1 || c == -1 {
                        let b = if c == 1 { -lin.k } else { lin.k };
                        if best.is_none_or(|cur| b < cur) {
                            *best = Some(b);
                        }
                    }
                }
                F::And(fs) => fs.iter().for_each(|x| scan_hi(x, v, best)),
                _ => {}
            }
        }
        for f in facts {
            scan_hi(f, v, &mut best);
        }
        best.and_then(|b| b.checked_add(l.k))
    }

    /// Verifies each step of a Dafny-style `calc { e0; == e1; <= e2; ... }` equational /
    /// monotonic chain (`E0519`) and exports the transitive conclusion into `st.facts`.
    fn exec_calc(
        &mut self,
        start_expr: &Expr,
        steps: &[(BinOp, Expr, Span)],
        span: Span,
        st: &mut St,
    ) {
        if steps.is_empty() {
            return;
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
                _ => {
                    self.oblige(
                        st,
                        CheckKind::CalcStep,
                        span,
                        "unsupported relational operator in `calc` chain",
                        F::False,
                    );
                    return;
                }
            }
        }
        if (saw_ge || saw_gt) && (saw_le || saw_lt) {
            self.oblige(
                st,
                CheckKind::CalcStep,
                span,
                "incompatible relation directions in `calc` chain (cannot mix `>=`/`>` with `<=`/`<`)",
                F::False,
            );
            return;
        }
        let mut prev = start_expr;
        for (idx, (rel, rhs, step_span)) in steps.iter().enumerate() {
            let step_expr = Expr::Binary {
                op: *rel,
                lhs: Box::new(prev.clone()),
                rhs: Box::new(rhs.clone()),
                span: *step_span,
            };
            let g = self.spec(&step_expr, st);
            self.oblige(
                st,
                CheckKind::CalcStep,
                *step_span,
                format!("calc proof step #{} holds", idx + 1),
                g.clone(),
            );
            st.facts.push(g);
            prev = rhs;
        }
        let combined = if saw_gt {
            BinOp::Gt
        } else if saw_ge {
            BinOp::GtEq
        } else if saw_lt {
            BinOp::Lt
        } else if saw_le {
            BinOp::LtEq
        } else {
            BinOp::Eq
        };
        if let Some((_, last_e, _)) = steps.last() {
            let thm = Expr::Binary {
                op: combined,
                lhs: Box::new(start_expr.clone()),
                rhs: Box::new(last_e.clone()),
                span,
            };
            let thm_f = self.spec(&thm, st);
            st.facts.push(thm_f);
        }
    }

    fn run_body_once_for_composition(&mut self, f: &FnDecl, entry: St) -> (St, Val) {
        let base_facts = entry.facts.clone();
        let base_env = entry.env.clone();
        let mut cs = entry;
        self.inline_depth += 1;
        self.suppress += 1;
        self.old_envs.push(base_env.clone());
        self.frames.push(FrameKind::Inline { rets: Vec::new() });
        let saved_loops = std::mem::take(&mut self.loops);
        self.exec_block(&f.body, &mut cs);
        if cs.live {
            self.exec_return(None, f.span, &mut cs);
        }
        self.loops = saved_loops;
        let rets = match self.frames.pop() {
            Some(FrameKind::Inline { rets }) => rets,
            _ => Vec::new(),
        };
        self.old_envs.pop();
        self.suppress -= 1;
        self.inline_depth -= 1;

        let param_names: BTreeSet<String> = f.params.iter().map(|p| p.name.clone()).collect();
        let mut base = St {
            facts: base_facts,
            env: Env::new(),
            live: true,
            approx: cs.approx,
        };
        for (k, slot) in &base_env {
            if param_names.contains(k) {
                base.env.insert(k.clone(), slot.clone());
            }
        }
        let pairs: Vec<(St, Val)> = rets
            .into_iter()
            .map(|(mut s, v)| {
                s.env.retain(|k, _| param_names.contains(k));
                (s, v)
            })
            .collect();
        let mut out_st = base.clone();
        let ret = self.join_values(&base, pairs, &mut out_st);
        (out_st, ret)
    }

    fn val_eq_formula(a: &Val, b: &Val) -> Option<F> {
        match (a, b) {
            (Val::Unit, Val::Unit) => Some(F::True),
            (Val::Int(la, _), Val::Int(lb, _)) => F::eq_terms(la, lb),
            (Val::Bool(fa), Val::Bool(fb)) => Some(F::or(vec![
                F::and(vec![fa.clone(), fb.clone()]),
                F::and(vec![fa.not(), fb.not()]),
            ])),
            (Val::Struct(na, ma), Val::Struct(nb, mb)) if na == nb && ma.len() == mb.len() => {
                let mut parts = Vec::with_capacity(ma.len());
                for (k, va) in ma {
                    let vb = mb.get(k)?;
                    parts.push(Self::val_eq_formula(va, vb)?);
                }
                Some(F::and(parts))
            }
            (Val::Tuple(va), Val::Tuple(vb)) if va.len() == vb.len() => {
                let mut parts = Vec::with_capacity(va.len());
                for (xa, xb) in va.iter().zip(vb.iter()) {
                    parts.push(Self::val_eq_formula(xa, xb)?);
                }
                Some(F::and(parts))
            }
            (Val::Arr(aa), Val::Arr(ab)) => {
                let (Some(ea), Some(eb)) = (&aa.elems, &ab.elems) else {
                    return None;
                };
                if ea.len() != eb.len() {
                    return Some(F::False);
                }
                let mut parts = vec![F::eq_terms(&aa.len, &ab.len)?];
                for (xa, xb) in ea.iter().zip(eb.iter()) {
                    parts.push(Self::val_eq_formula(xa, xb)?);
                }
                Some(F::and(parts))
            }
            _ => None,
        }
    }

    /// Deductively proves `@idempotent` (`E0526`): applying `f` a second time with the
    /// exact same request inputs leaves every `inout` state parameter and the return
    /// value unchanged (`f(f(s, req), req) == f(s, req)`).
    ///
    /// Soundness note: we deliberately do NOT re-assume `f.requires` on the post-first-call
    /// state `s_1` (`entry2.facts` inherits only `st1.facts`), preventing vacuous UNSAT
    /// proofs when `requires` restricts `s` to pre-execution state (e.g. `requires !s.paid`).
    fn verify_idempotency(&mut self, f: &FnDecl, init_st: St) {
        let inout_params: Vec<String> = f
            .params
            .iter()
            .filter(|p| p.mode == ParamMode::Inout)
            .map(|p| p.name.clone())
            .collect();
        let (st1, ret1) = self.run_body_once_for_composition(f, init_st.clone());
        if !st1.live {
            return;
        }
        let mut env2 = init_st.env.clone();
        if !inout_params.is_empty() {
            for p in &inout_params {
                if let Some(slot1) = st1.env.get(p) {
                    env2.insert(p.clone(), slot1.clone());
                }
            }
        } else if let Some(first) = f.params.first() {
            let first_dty = self.m.resolve(&first.ty);
            let ret_dty = f.ret_ty.as_ref().map(|t| self.m.resolve(t));
            if ret_dty.as_ref() == Some(&first_dty) {
                env2.insert(
                    first.name.clone(),
                    Slot {
                        val: ret1.clone(),
                        dty: first_dty,
                    },
                );
            } else {
                self.unsupported(
                    f.span,
                    "`@idempotent` requires an `inout` state parameter or pure transition `fn(S, ...) -> S`",
                );
                return;
            }
        } else {
            self.unsupported(
                f.span,
                "`@idempotent` requires at least one state parameter (`inout s: S` or `fn(s: S, ...) -> S`)",
            );
            return;
        }
        let entry2 = St {
            facts: st1.facts.clone(),
            env: env2,
            live: true,
            approx: st1.approx,
        };
        let (st2, ret2) = self.run_body_once_for_composition(f, entry2);
        if !st2.live {
            return;
        }
        let mut goals = Vec::new();
        for p in &inout_params {
            let (Some(s1), Some(s2)) = (st1.env.get(p), st2.env.get(p)) else {
                self.unsupported(
                    f.span,
                    format!("`@idempotent` state `{p}` outside proof fragment"),
                );
                return;
            };
            let Some(eq) = Self::val_eq_formula(&s1.val, &s2.val) else {
                self.unsupported(
                    f.span,
                    format!("`@idempotent` comparison on `{p}` outside proof fragment"),
                );
                return;
            };
            goals.push(eq);
        }
        if !is_void(&f.ret_ty) {
            let Some(eq) = Self::val_eq_formula(&ret1, &ret2) else {
                self.unsupported(f.span, "`@idempotent` return value outside proof fragment");
                return;
            };
            goals.push(eq);
        }
        if !goals.is_empty() {
            self.oblige(
                &st2,
                CheckKind::Idempotency,
                f.span,
                format!(
                    "`@idempotent` contract on `{}`: duplicate/retry invocation must leave state and return value unchanged",
                    f.name
                ),
                F::and(goals),
            );
        }
    }
}

/// Generates all proof obligations for one function (`self_ty` for impl methods).
pub fn generate(m: &ModCtx, f: &FnDecl, self_ty: Option<&str>) -> FnVcs {
    Gen::new(m).analyze_fn(f, self_ty)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UpgradeVerdict {
    /// Proved compatible (and kernel-checked) for all inputs.
    Proved,
    /// Incompatible during rolling deploy, with a concrete breaking input/output model.
    Broken(Vec<(String, i128)>),
    /// Outside decidable fragment or resource budget.
    Unknown(String),
}

#[derive(Clone, Debug)]
pub struct ContractUpgradeResult {
    pub pre_contravariant: UpgradeVerdict,
    pub post_covariant: UpgradeVerdict,
}

/// Deductively checks Liskov Behavioral Subtyping between `old_fn` (v1) and `new_fn` (v2)
/// across independently-deployed rolling upgrades:
/// 1. Precondition contravariance: `requires_old ⊢ requires_new` (old callers never rejected by new service)
/// 2. Postcondition covariance: `requires_old ∧ ensures_new ⊢ ensures_old` (new responses satisfy old callers)
pub fn check_contract_upgrade(
    old_mod: &Module,
    old_fn: &FnDecl,
    new_mod: &Module,
    new_fn: &FnDecl,
) -> ContractUpgradeResult {
    if old_fn.params.len() != new_fn.params.len() {
        let msg = format!(
            "arity changed from {} to {}",
            old_fn.params.len(),
            new_fn.params.len()
        );
        return ContractUpgradeResult {
            pre_contravariant: UpgradeVerdict::Broken(vec![(
                "arity_delta".into(),
                new_fn.params.len() as i128,
            )]),
            post_covariant: UpgradeVerdict::Unknown(msg),
        };
    }
    let _ = old_mod;
    let mctx = ModCtx::new(new_mod);
    let mut g = Gen::new(&mctx);
    let mut st = St {
        facts: Vec::new(),
        env: Env::new(),
        live: true,
        approx: false,
    };
    let mut cex_vars: Vec<(String, Var)> = Vec::new();
    for (po, pn) in old_fn.params.iter().zip(new_fn.params.iter()) {
        let d_old = mctx.resolve(&po.ty);
        let d_new = mctx.resolve(&pn.ty);
        let v = g.havoc(&d_old, &po.name, &mut st, true, 0);
        if let Val::Int(l, _) = &v {
            if let Some(var) = l.as_single_var() {
                cex_vars.push((po.name.clone(), var));
            }
        }
        st.env.insert(
            po.name.clone(),
            Slot {
                val: v.clone(),
                dty: d_old.clone(),
            },
        );
        if pn.name != po.name {
            st.env.insert(pn.name.clone(), Slot { val: v, dty: d_new });
        }
    }
    g.old_envs.push(st.env.clone());
    let base_facts = st.facts.clone();

    let mut old_reqs = Vec::new();
    for r in &old_fn.requires {
        old_reqs.push(g.spec(r, &mut st));
    }
    let mut new_reqs = Vec::new();
    // Parameter refinement narrowing (e.g. `i64 in 0..=100` -> `i64 in 10..=100`) is also a precondition!
    for (po, pn) in old_fn.params.iter().zip(new_fn.params.iter()) {
        let d_new = mctx.resolve(&pn.ty);
        if let (Some(slot), Some((lo, hi))) = (st.env.get(&po.name), d_new.bounds()) {
            if let Val::Int(l, _) = &slot.val {
                new_reqs.push(Gen::in_range(l, lo, hi));
            }
        }
    }
    for r in &new_fn.requires {
        new_reqs.push(g.spec(r, &mut st));
    }
    let pre_old_f = F::and(old_reqs);
    let pre_new_f = F::and(new_reqs);

    let eval_verdict = |hyps: Vec<F>,
                        goal: F,
                        prods: &[(Var, Var, Var)],
                        vars: &[(String, Var)]|
     -> UpgradeVerdict {
        let mut formulas = hyps;
        formulas.push(goal.not());
        match super::solver::solve(&formulas, prods, super::solver::Limits::default()) {
            super::solver::Outcome::Unsat(node) => {
                let mut vc = format!("{}", prods.len());
                for (p, x, y) in prods {
                    vc.push_str(&format!(" {p} {x} {y}"));
                }
                vc.push_str(&format!("\n{}", formulas.len()));
                for fm in &formulas {
                    vc.push('\n');
                    super::lin::encode_formula(fm, &mut vc);
                }
                let mut proof = String::new();
                super::solver::encode_node(&node, &mut proof);
                let cert = format!("{} 1 1\n0 1 {vc}\n{proof}\n", super::kernel::MAGIC);
                if super::kernel::check_certificate(&cert).is_ok() {
                    UpgradeVerdict::Proved
                } else {
                    UpgradeVerdict::Unknown("certificate check failed".into())
                }
            }
            super::solver::Outcome::Sat(model) => {
                let m: Vec<(String, i128)> = vars
                    .iter()
                    .map(|(n, v)| (n.clone(), model.get(v).copied().unwrap_or(0)))
                    .collect();
                UpgradeVerdict::Broken(m)
            }
            super::solver::Outcome::Unknown(r) => UpgradeVerdict::Unknown(r),
        }
    };

    let mut pre_hyps = base_facts.clone();
    pre_hyps.push(pre_old_f.clone());
    let pre_verdict = eval_verdict(pre_hyps, pre_new_f.clone(), &g.out.prods, &cex_vars);

    // Postcondition covariance: introduce symbolic return value (plus updated inout state)
    let ret_dty_new = new_fn.ret_ty.as_ref().map(|t| mctx.resolve(t));
    let ret_dty_old = old_fn.ret_ty.as_ref().map(|t| mctx.resolve(t));
    let mut post_st = st.clone();
    let mut post_cex = cex_vars;
    if let Some(rd) = &ret_dty_new {
        let rv = g.havoc(rd, "result", &mut post_st, true, 0);
        if let Val::Int(l, _) = &rv {
            if let Some(var) = l.as_single_var() {
                post_cex.push(("result".into(), var));
            }
        }
        post_st.env.insert(
            "result".into(),
            Slot {
                val: rv,
                dty: rd.clone(),
            },
        );
    }
    let eval_ens_list = |g: &mut Gen, ens_list: &[Expr], pst: &mut St| -> Vec<F> {
        let mut out = Vec::new();
        let res_slot = pst.env.get("result").cloned();
        for ens in ens_list {
            let (binder, body) = match ens {
                Expr::Closure { params, body, .. } => (
                    params.first().cloned().unwrap_or_else(|| "result".into()),
                    body.as_ref(),
                ),
                other => ("result".to_string(), other),
            };
            if let Some(rs) = &res_slot {
                pst.env.insert(binder, rs.clone());
            }
            out.push(g.spec(body, pst));
        }
        out
    };
    let mut ens_new = eval_ens_list(&mut g, &new_fn.ensures, &mut post_st);
    let mut ens_old = eval_ens_list(&mut g, &old_fn.ensures, &mut post_st);
    if let (Some(ro), Some(rs)) = (&ret_dty_old, post_st.env.get("result")) {
        if let (Some((lo, hi)), Val::Int(l, _)) = (ro.bounds(), &rs.val) {
            ens_old.push(Gen::in_range(l, lo, hi));
        }
    }
    if let (Some(rn), Some(rs)) = (&ret_dty_new, post_st.env.get("result")) {
        if let (Some((lo, hi)), Val::Int(l, _)) = (rn.bounds(), &rs.val) {
            ens_new.push(Gen::in_range(l, lo, hi));
        }
    }
    let mut post_hyps = post_st.facts.clone();
    post_hyps.push(pre_old_f);
    post_hyps.push(pre_new_f);
    post_hyps.push(F::and(ens_new));
    let post_verdict = eval_verdict(post_hyps, F::and(ens_old), &g.out.prods, &post_cex);

    ContractUpgradeResult {
        pre_contravariant: pre_verdict,
        post_covariant: post_verdict,
    }
}
