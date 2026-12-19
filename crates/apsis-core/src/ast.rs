use std::collections::BTreeMap;
use crate::diag::Span;

/// Canonical Abelian-group representation of physical SI / domain units:
/// e.g. `m / s^2` => `{"m": 1, "s": -2}`. Empty map = dimensionless (`1`).
pub type UnitMap = BTreeMap<String, i32>;

#[derive(Debug, Clone, PartialEq)]
pub struct Module {
    pub attrs: Vec<Attribute>,
    pub items: Vec<Item>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Attribute {
    pub name: String,
    pub args: Vec<(Option<String>, Expr)>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Item {
    ImportDecl {
        path: Vec<String>,
        members: Vec<String>,
        allowed_effects: Option<Vec<String>>,
        span: Span,
    },
    ConstDecl {
        name: String,
        ty: TypeExpr,
        value: Expr,
        span: Span,
    },
    UnitDecl {
        name: String,
        span: Span,
    },
    SpaceDecl {
        name: String,
        span: Span,
    },
    TypeDecl {
        attrs: Vec<Attribute>,
        is_distinct: bool,
        is_linear: bool,
        name: String,
        generics: Vec<String>,
        body: TypeDefBody,
        invariants: Vec<Expr>,
        span: Span,
    },
    EnumDecl {
        attrs: Vec<Attribute>,
        name: String,
        generics: Vec<String>,
        variants: Vec<EnumVariant>,
        span: Span,
    },
    TraitDecl {
        attrs: Vec<Attribute>,
        name: String,
        generics: Vec<String>,
        methods: Vec<FnDecl>,
        span: Span,
    },
    ImplDecl {
        generics: Vec<String>,
        trait_name: Option<String>,
        target_ty: TypeExpr,
        methods: Vec<FnDecl>,
        span: Span,
    },
    FnDecl(FnDecl),
}

#[derive(Debug, Clone, PartialEq)]
pub enum TypeDefBody {
    Struct(Vec<FieldDecl>),
    Alias(Box<TypeExpr>),
}

#[derive(Debug, Clone, PartialEq)]
pub struct FieldDecl {
    pub name: String,
    pub ty: TypeExpr,
    pub bit_range: Option<(i64, i64)>,
    pub default: Option<Expr>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EnumVariant {
    pub name: String,
    pub fields: Vec<FieldDecl>,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParamMode {
    Let,
    Inout,
    Take,
    Mut,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Param {
    pub mode: ParamMode,
    pub name: String,
    pub ty: TypeExpr,
    pub default: Option<Expr>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FnDecl {
    pub attrs: Vec<Attribute>,
    pub is_ghost: bool,
    pub name: String,
    pub generics: Vec<(String, Option<String>)>,
    pub params: Vec<Param>,
    pub ret_ty: Option<TypeExpr>,
    pub effects: Vec<String>,
    pub requires: Vec<Expr>,
    pub ensures: Vec<Expr>,
    pub body: Vec<Stmt>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TypeExpr {
    pub is_linear: bool,
    pub is_dyn: bool,
    pub name: String,
    pub args: Vec<TypeArg>,
    pub refinement: Option<Box<(Expr, Expr)>>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub enum TypeArg {
    Type(Box<TypeExpr>),
    Unit(UnitMap),
    FrameTransform { from: String, to: String },
    Shape(Vec<String>),
    KeyValue { key: String, value: Box<TypeArg> },
    ConstInt(i64),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssignOp {
    Assign,
    AddAssign,
    SubAssign,
    MulAssign,
    DivAssign,
    BitAndAssign,
    BitOrAssign,
    BitXorAssign,
    ShlAssign,
    ShrAssign,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MatchArm {
    pub pattern: Pattern,
    pub guard: Option<Box<Expr>>,
    pub body: Vec<Stmt>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub enum BitPatKind {
    Wildcard,
    Bind(String),
    Int(i64),
}

#[derive(Debug, Clone, PartialEq)]
pub struct BitPatSeg {
    pub kind: BitPatKind,
    pub width: u32,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Pattern {
    Wildcard(Span),
    Ident(String, Span),
    IntLit(i64, Span),
    Range {
        start: i64,
        end: i64,
        inclusive: bool,
        span: Span,
    },
    Or(Vec<Pattern>, Span),
    Variant {
        path: Vec<String>,
        bindings: Vec<String>,
        has_rest: bool,
        span: Span,
    },
    BitString {
        segments: Vec<BitPatSeg>,
        span: Span,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub enum Stmt {
    Let {
        is_mut: bool,
        is_ghost: bool,
        name: String,
        ty: Option<Box<TypeExpr>>,
        init: Box<Expr>,
        span: Span,
    },
    TupleLet {
        names: Vec<String>,
        init: Box<Expr>,
        span: Span,
    },
    ArrayLet {
        is_mut: bool,
        names: Vec<String>,
        has_rest: bool,
        init: Box<Expr>,
        span: Span,
    },
    BitLet {
        is_mut: bool,
        segments: Vec<(String, u32, Span)>,
        init: Box<Expr>,
        span: Span,
    },
    Calc {
        start_expr: Box<Expr>,
        steps: Vec<(BinOp, Expr, Span)>,
        span: Span,
    },
    Assign {
        target: String,
        op: AssignOp,
        value: Box<Expr>,
        span: Span,
    },
    IndexAssign {
        target: String,
        index: Box<Expr>,
        op: AssignOp,
        value: Box<Expr>,
        span: Span,
    },
    If {
        cond: Box<Expr>,
        then_body: Vec<Stmt>,
        else_body: Vec<Stmt>,
        span: Span,
    },
    Guard {
        cond: Box<Expr>,
        else_body: Vec<Stmt>,
        span: Span,
    },
    While {
        attrs: Vec<Attribute>,
        label: Option<String>,
        cond: Box<Expr>,
        invariant: Option<Box<Expr>>,
        decreases: Option<Box<Expr>>,
        body: Vec<Stmt>,
        span: Span,
    },
    ForRange {
        attrs: Vec<Attribute>,
        label: Option<String>,
        var: String,
        start: Box<Expr>,
        end: Box<Expr>,
        inclusive: bool,
        body: Vec<Stmt>,
        span: Span,
    },
    ForIn {
        attrs: Vec<Attribute>,
        label: Option<String>,
        var: String,
        iter: Box<Expr>,
        body: Vec<Stmt>,
        span: Span,
    },
    Match {
        scrutinee: Box<Expr>,
        arms: Vec<MatchArm>,
        span: Span,
    },
    Return {
        expr: Option<Box<Expr>>,
        span: Span,
    },
    Defer {
        expr: Box<Expr>,
        span: Span,
    },
    ErrDefer {
        expr: Box<Expr>,
        span: Span,
    },
    Break {
        label: Option<String>,
        span: Span,
    },
    Continue {
        label: Option<String>,
        span: Span,
    },
    GhostBlock {
        body: Vec<Stmt>,
        span: Span,
    },
    Expr {
        expr: Box<Expr>,
        span: Span,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArgMode {
    Let,
    Inout,
    Take,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CallArg {
    pub label: Option<String>,
    pub mode: ArgMode,
    pub expr: Expr,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    WrapAdd,
    WrapSub,
    WrapMul,
    SatAdd,
    SatSub,
    SatMul,
    DotAdd,
    DotSub,
    DotMul,
    DotDiv,
    Div,
    Rem,
    Eq,
    NotEq,
    Lt,
    LtEq,
    Gt,
    GtEq,
    And,
    Or,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    Pipe,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EffectArm {
    pub effect: String,
    pub op: Option<String>,
    pub params: Vec<String>,
    pub body: Expr,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    IntLit {
        value: i64,
        unit: Option<String>,
        span: Span,
    },
    FloatLit {
        value: f64,
        unit: Option<String>,
        span: Span,
    },
    StringLit {
        prefix: Option<String>,
        value: String,
        span: Span,
    },
    BoolLit {
        value: bool,
        span: Span,
    },
    ArrayLit {
        elements: Vec<Expr>,
        span: Span,
    },
    Tuple {
        elements: Vec<Expr>,
        span: Span,
    },
    Path {
        segments: Vec<String>,
        span: Span,
    },
    StructInit {
        path: Vec<String>,
        type_args: Vec<TypeArg>,
        fields: Vec<(String, Expr)>,
        base: Option<Box<Expr>>,
        span: Span,
    },
    EnumArrayLit {
        entries: Vec<(Vec<String>, Expr, Span)>,
        span: Span,
    },
    BitPack {
        segments: Vec<(Expr, u32, Span)>,
        span: Span,
    },
    InferredVariant {
        variant: String,
        payload: Option<Box<Expr>>,
        span: Span,
    },
    Call {
        callee: Box<Expr>,
        type_args: Vec<TypeArg>,
        args: Vec<CallArg>,
        span: Span,
    },
    MethodCall {
        receiver: Box<Expr>,
        method: String,
        args: Vec<CallArg>,
        span: Span,
    },
    FieldAccess {
        receiver: Box<Expr>,
        field: String,
        span: Span,
    },
    Index {
        receiver: Box<Expr>,
        index: Box<Expr>,
        span: Span,
    },
    Try {
        inner: Box<Expr>,
        span: Span,
    },
    UnaryNeg {
        inner: Box<Expr>,
        span: Span,
    },
    UnaryNot {
        inner: Box<Expr>,
        span: Span,
    },
    Binary {
        op: BinOp,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
        span: Span,
    },
    Closure {
        params: Vec<String>,
        body: Box<Expr>,
        span: Span,
    },
    IfExpr {
        cond: Box<Expr>,
        then_expr: Box<Expr>,
        else_expr: Box<Expr>,
        span: Span,
    },
    MatchExpr {
        scrutinee: Box<Expr>,
        arms: Vec<MatchArm>,
        span: Span,
    },
    Handle {
        expr: Box<Expr>,
        arms: Vec<EffectArm>,
        handler: Option<Box<Expr>>,
        span: Span,
    },
    OrElse {
        expr: Box<Expr>,
        fallback: Vec<Stmt>,
        span: Span,
    },
    EmbedFile {
        path: String,
        span: Span,
    },
    Block {
        stmts: Vec<Stmt>,
        span: Span,
    },
}

impl Expr {
    pub fn span(&self) -> Span {
        match self {
            Expr::IntLit { span, .. }
            | Expr::FloatLit { span, .. }
            | Expr::StringLit { span, .. }
            | Expr::BoolLit { span, .. }
            | Expr::ArrayLit { span, .. }
            | Expr::Tuple { span, .. }
            | Expr::Path { span, .. }
            | Expr::StructInit { span, .. }
            | Expr::EnumArrayLit { span, .. }
            | Expr::BitPack { span, .. }
            | Expr::InferredVariant { span, .. }
            | Expr::Call { span, .. }
            | Expr::MethodCall { span, .. }
            | Expr::FieldAccess { span, .. }
            | Expr::Index { span, .. }
            | Expr::Try { span, .. }
            | Expr::UnaryNeg { span, .. }
            | Expr::UnaryNot { span, .. }
            | Expr::Binary { span, .. }
            | Expr::Closure { span, .. }
            | Expr::IfExpr { span, .. }
            | Expr::MatchExpr { span, .. }
            | Expr::Handle { span, .. }
            | Expr::OrElse { span, .. }
            | Expr::EmbedFile { span, .. }
            | Expr::Block { span, .. } => *span,
        }
    }
}

/// Desugars `lhs |> rhs`, supporting both Elixir thread-first (`x |> f(a)` -> `f(x, a)`)
/// and Clojure `as->` placeholder slots (`x |> clamp_i64(0, _, 100)` -> `clamp_i64(0, x, 100)`),
/// while preserving `label`, `ArgMode` (`inout _` / `take _`), and postfix `?` (`Expr::Try`).
pub fn desugar_pipe_expr(lhs: &Expr, rhs: &Expr, span: Span) -> Option<Expr> {
    let (rhs_core, try_span) = match rhs {
        Expr::Try { inner, span: tspan } => (inner.as_ref(), Some(*tspan)),
        other => (other, None),
    };
    let is_placeholder =
        |e: &Expr| matches!(e, Expr::Path { segments, .. } if segments.len() == 1 && segments[0] == "_");
    let call_expr = match rhs_core {
        Expr::Call {
            callee,
            type_args,
            args,
            span: cspan,
        } => {
            let has_slot = args.iter().any(|a| is_placeholder(&a.expr));
            let piped = if has_slot {
                args.iter()
                    .map(|a| {
                        if is_placeholder(&a.expr) {
                            CallArg {
                                label: a.label.clone(),
                                mode: a.mode,
                                expr: lhs.clone(),
                                span: a.span,
                            }
                        } else {
                            a.clone()
                        }
                    })
                    .collect()
            } else {
                let mut v = Vec::with_capacity(args.len() + 1);
                v.push(CallArg {
                    label: None,
                    mode: ArgMode::Let,
                    expr: lhs.clone(),
                    span,
                });
                v.extend(args.clone());
                v
            };
            Expr::Call {
                callee: callee.clone(),
                type_args: type_args.clone(),
                args: piped,
                span: *cspan,
            }
        }
        Expr::Path { .. } => Expr::Call {
            callee: Box::new(rhs_core.clone()),
            type_args: Vec::new(),
            args: vec![CallArg {
                label: None,
                mode: ArgMode::Let,
                expr: lhs.clone(),
                span,
            }],
            span,
        },
        _ => return None,
    };
    Some(if let Some(tspan) = try_span {
        Expr::Try {
            inner: Box::new(call_expr),
            span: tspan,
        }
    } else {
        call_expr
    })
}

#[derive(Debug, Clone)]
pub enum TransducerSource {
    Array(Expr),
    Range {
        start: Expr,
        end: Expr,
        inclusive: bool,
        span: Span,
    },
}

#[derive(Debug, Clone)]
pub enum TransducerStage {
    Map {
        param: String,
        body: Expr,
        span: Span,
    },
    Filter {
        param: String,
        pred: Expr,
        span: Span,
    },
    TakeWhile {
        param: String,
        pred: Expr,
        span: Span,
    },
    DropWhile {
        param: String,
        pred: Expr,
        span: Span,
    },
}

#[derive(Debug, Clone)]
pub enum TransducerTerm {
    Fold {
        init: Expr,
        acc_param: String,
        elem_param: String,
        body: Expr,
        span: Span,
    },
    Sum(Span),
    Count(Span),
    Any {
        param: String,
        pred: Expr,
        span: Span,
    },
    All {
        param: String,
        pred: Expr,
        span: Span,
    },
}

#[derive(Debug, Clone)]
pub struct TransducerPipeline {
    pub source: TransducerSource,
    pub stages: Vec<TransducerStage>,
    pub term: TransducerTerm,
    pub span: Span,
}

/// Extracts a Clojure-style zero-allocation transducer pipeline from a left-associative
/// `|>` chain ending in `fold`, `sum`, `count`, `any`, or `all`.
pub fn extract_transducer_pipeline(expr: &Expr) -> Option<TransducerPipeline> {
    let Expr::Binary {
        op: BinOp::Pipe, ..
    } = expr
    else {
        return None;
    };
    let mut chain: Vec<&Expr> = Vec::new();
    let mut cur = expr;
    while let Expr::Binary {
        op: BinOp::Pipe,
        lhs,
        rhs,
        ..
    } = cur
    {
        chain.push(rhs.as_ref());
        cur = lhs.as_ref();
    }
    chain.reverse(); // `[stage_0, stage_1, ..., terminal]`
    let term_expr = *chain.last()?;

    fn parse_call_name(e: &Expr) -> Option<(&str, &[CallArg], Span)> {
        match e {
            Expr::Call {
                callee, args, span, ..
            } => match callee.as_ref() {
                Expr::Path { segments, .. } if segments.len() == 1 => {
                    Some((segments[0].as_str(), args.as_slice(), *span))
                }
                _ => None,
            },
            Expr::Path { segments, span } if segments.len() == 1 => {
                Some((segments[0].as_str(), &[], *span))
            }
            _ => None,
        }
    }

    let (tname, targs, tspan) = parse_call_name(term_expr)?;
    let term = match tname {
        "fold" if targs.len() == 2 => {
            let Expr::Closure { params, body, .. } = &targs[1].expr else {
                return None;
            };
            if params.len() != 2 {
                return None;
            }
            TransducerTerm::Fold {
                init: targs[0].expr.clone(),
                acc_param: params[0].clone(),
                elem_param: params[1].clone(),
                body: (*body.clone()),
                span: tspan,
            }
        }
        "sum" if targs.is_empty() => TransducerTerm::Sum(tspan),
        "count" if targs.is_empty() => TransducerTerm::Count(tspan),
        "any" if targs.len() == 1 => {
            let Expr::Closure { params, body, .. } = &targs[0].expr else {
                return None;
            };
            if params.len() != 1 {
                return None;
            }
            TransducerTerm::Any {
                param: params[0].clone(),
                pred: (*body.clone()),
                span: tspan,
            }
        }
        "all" if targs.len() == 1 => {
            let Expr::Closure { params, body, .. } = &targs[0].expr else {
                return None;
            };
            if params.len() != 1 {
                return None;
            }
            TransducerTerm::All {
                param: params[0].clone(),
                pred: (*body.clone()),
                span: tspan,
            }
        }
        _ => return None,
    };

    let mut stages = Vec::with_capacity(chain.len().saturating_sub(1));
    for &st_expr in &chain[..chain.len() - 1] {
        let (sname, sargs, sspan) = parse_call_name(st_expr)?;
        if sargs.len() != 1 {
            return None;
        }
        let Expr::Closure { params, body, .. } = &sargs[0].expr else {
            return None;
        };
        if params.len() != 1 {
            return None;
        }
        let param = params[0].clone();
        let inner = *body.clone();
        let stage = match sname {
            "map" => TransducerStage::Map {
                param,
                body: inner,
                span: sspan,
            },
            "filter" => TransducerStage::Filter {
                param,
                pred: inner,
                span: sspan,
            },
            "take_while" => TransducerStage::TakeWhile {
                param,
                pred: inner,
                span: sspan,
            },
            "drop_while" => TransducerStage::DropWhile {
                param,
                pred: inner,
                span: sspan,
            },
            _ => return None,
        };
        stages.push(stage);
    }

    let source = match cur {
        Expr::Call {
            callee, args, span, ..
        } if matches!(callee.as_ref(), Expr::Path { segments, .. } if segments.len() == 1 && (segments[0] == "__range_excl" || segments[0] == "__range_incl"))
            && args.len() == 2 =>
        {
            let inclusive = matches!(callee.as_ref(), Expr::Path { segments, .. } if segments[0] == "__range_incl");
            TransducerSource::Range {
                start: args[0].expr.clone(),
                end: args[1].expr.clone(),
                inclusive,
                span: *span,
            }
        }
        other => TransducerSource::Array(other.clone()),
    };

    Some(TransducerPipeline {
        source,
        stages,
        term,
        span: expr.span(),
    })
}

impl TransducerPipeline {
    /// Fuses the entire transducer pipeline into a single zero-allocation `Expr::Block`
    /// loop with zero intermediate arrays and zero runtime closures.
    pub fn desugar_to_fused_block(&self, sum_is_float: bool) -> Expr {
        let sp = self.span;
        let uid = sp.start;
        let acc_name = format!("__td_acc_{uid}");
        let cur_var = format!("__td_el_{uid}");

        let mut outer_stmts: Vec<Stmt> = Vec::new();
        let init_expr = match &self.term {
            TransducerTerm::Fold { init, .. } => init.clone(),
            TransducerTerm::Sum(_) => {
                if sum_is_float {
                    Expr::FloatLit {
                        value: 0.0,
                        unit: None,
                        span: sp,
                    }
                } else {
                    Expr::IntLit {
                        value: 0,
                        unit: None,
                        span: sp,
                    }
                }
            }
            TransducerTerm::Count(_) => Expr::IntLit {
                value: 0,
                unit: None,
                span: sp,
            },
            TransducerTerm::Any { .. } => Expr::BoolLit {
                value: false,
                span: sp,
            },
            TransducerTerm::All { .. } => Expr::BoolLit {
                value: true,
                span: sp,
            },
        };
        outer_stmts.push(Stmt::Let {
            is_mut: true,
            is_ghost: false,
            name: acc_name.clone(),
            ty: None,
            init: Box::new(init_expr),
            span: sp,
        });

        let mut loop_body: Vec<Stmt> = Vec::new();
        let mut live_var = cur_var.clone();

        for (si, st) in self.stages.iter().enumerate() {
            match st {
                TransducerStage::DropWhile { param, pred, span } => {
                    let drop_flag = format!("__td_drop_{uid}_{si}");
                    outer_stmts.push(Stmt::Let {
                        is_mut: true,
                        is_ghost: false,
                        name: drop_flag.clone(),
                        ty: None,
                        init: Box::new(Expr::BoolLit {
                            value: true,
                            span: *span,
                        }),
                        span: *span,
                    });
                    loop_body.push(Stmt::Let {
                        is_mut: false,
                        is_ghost: false,
                        name: param.clone(),
                        ty: None,
                        init: Box::new(Expr::Path {
                            segments: vec![live_var.clone()],
                            span: *span,
                        }),
                        span: *span,
                    });
                    loop_body.push(Stmt::If {
                        cond: Box::new(Expr::Path {
                            segments: vec![drop_flag.clone()],
                            span: *span,
                        }),
                        then_body: vec![Stmt::If {
                            cond: Box::new(pred.clone()),
                            then_body: vec![Stmt::Continue {
                                label: None,
                                span: *span,
                            }],
                            else_body: vec![Stmt::Assign {
                                target: drop_flag,
                                op: AssignOp::Assign,
                                value: Box::new(Expr::BoolLit {
                                    value: false,
                                    span: *span,
                                }),
                                span: *span,
                            }],
                            span: *span,
                        }],
                        else_body: Vec::new(),
                        span: *span,
                    });
                }
                TransducerStage::TakeWhile { param, pred, span } => {
                    loop_body.push(Stmt::Let {
                        is_mut: false,
                        is_ghost: false,
                        name: param.clone(),
                        ty: None,
                        init: Box::new(Expr::Path {
                            segments: vec![live_var.clone()],
                            span: *span,
                        }),
                        span: *span,
                    });
                    loop_body.push(Stmt::If {
                        cond: Box::new(Expr::UnaryNot {
                            inner: Box::new(pred.clone()),
                            span: *span,
                        }),
                        then_body: vec![Stmt::Break {
                            label: None,
                            span: *span,
                        }],
                        else_body: Vec::new(),
                        span: *span,
                    });
                }
                TransducerStage::Filter { param, pred, span } => {
                    loop_body.push(Stmt::Let {
                        is_mut: false,
                        is_ghost: false,
                        name: param.clone(),
                        ty: None,
                        init: Box::new(Expr::Path {
                            segments: vec![live_var.clone()],
                            span: *span,
                        }),
                        span: *span,
                    });
                    loop_body.push(Stmt::If {
                        cond: Box::new(Expr::UnaryNot {
                            inner: Box::new(pred.clone()),
                            span: *span,
                        }),
                        then_body: vec![Stmt::Continue {
                            label: None,
                            span: *span,
                        }],
                        else_body: Vec::new(),
                        span: *span,
                    });
                }
                TransducerStage::Map { param, body, span } => {
                    loop_body.push(Stmt::Let {
                        is_mut: false,
                        is_ghost: false,
                        name: param.clone(),
                        ty: None,
                        init: Box::new(Expr::Path {
                            segments: vec![live_var.clone()],
                            span: *span,
                        }),
                        span: *span,
                    });
                    let next_var = format!("__td_m_{uid}_{si}");
                    loop_body.push(Stmt::Let {
                        is_mut: false,
                        is_ghost: false,
                        name: next_var.clone(),
                        ty: None,
                        init: Box::new(body.clone()),
                        span: *span,
                    });
                    live_var = next_var;
                }
            }
        }

        match &self.term {
            TransducerTerm::Fold {
                acc_param,
                elem_param,
                body,
                span,
                ..
            } => {
                loop_body.push(Stmt::Let {
                    is_mut: false,
                    is_ghost: false,
                    name: acc_param.clone(),
                    ty: None,
                    init: Box::new(Expr::Path {
                        segments: vec![acc_name.clone()],
                        span: *span,
                    }),
                    span: *span,
                });
                loop_body.push(Stmt::Let {
                    is_mut: false,
                    is_ghost: false,
                    name: elem_param.clone(),
                    ty: None,
                    init: Box::new(Expr::Path {
                        segments: vec![live_var],
                        span: *span,
                    }),
                    span: *span,
                });
                loop_body.push(Stmt::Assign {
                    target: acc_name.clone(),
                    op: AssignOp::Assign,
                    value: Box::new(body.clone()),
                    span: *span,
                });
            }
            TransducerTerm::Sum(span) => {
                loop_body.push(Stmt::Assign {
                    target: acc_name.clone(),
                    op: AssignOp::AddAssign,
                    value: Box::new(Expr::Path {
                        segments: vec![live_var],
                        span: *span,
                    }),
                    span: *span,
                });
            }
            TransducerTerm::Count(span) => {
                loop_body.push(Stmt::Assign {
                    target: acc_name.clone(),
                    op: AssignOp::AddAssign,
                    value: Box::new(Expr::IntLit {
                        value: 1,
                        unit: None,
                        span: *span,
                    }),
                    span: *span,
                });
            }
            TransducerTerm::Any { param, pred, span } => {
                loop_body.push(Stmt::Let {
                    is_mut: false,
                    is_ghost: false,
                    name: param.clone(),
                    ty: None,
                    init: Box::new(Expr::Path {
                        segments: vec![live_var],
                        span: *span,
                    }),
                    span: *span,
                });
                loop_body.push(Stmt::If {
                    cond: Box::new(pred.clone()),
                    then_body: vec![
                        Stmt::Assign {
                            target: acc_name.clone(),
                            op: AssignOp::Assign,
                            value: Box::new(Expr::BoolLit {
                                value: true,
                                span: *span,
                            }),
                            span: *span,
                        },
                        Stmt::Break {
                            label: None,
                            span: *span,
                        },
                    ],
                    else_body: Vec::new(),
                    span: *span,
                });
            }
            TransducerTerm::All { param, pred, span } => {
                loop_body.push(Stmt::Let {
                    is_mut: false,
                    is_ghost: false,
                    name: param.clone(),
                    ty: None,
                    init: Box::new(Expr::Path {
                        segments: vec![live_var],
                        span: *span,
                    }),
                    span: *span,
                });
                loop_body.push(Stmt::If {
                    cond: Box::new(Expr::UnaryNot {
                        inner: Box::new(pred.clone()),
                        span: *span,
                    }),
                    then_body: vec![
                        Stmt::Assign {
                            target: acc_name.clone(),
                            op: AssignOp::Assign,
                            value: Box::new(Expr::BoolLit {
                                value: false,
                                span: *span,
                            }),
                            span: *span,
                        },
                        Stmt::Break {
                            label: None,
                            span: *span,
                        },
                    ],
                    else_body: Vec::new(),
                    span: *span,
                });
            }
        }

        let loop_stmt = match &self.source {
            TransducerSource::Range {
                start,
                end,
                inclusive,
                span,
            } => Stmt::ForRange {
                attrs: Vec::new(),
                label: None,
                var: cur_var,
                start: Box::new(start.clone()),
                end: Box::new(end.clone()),
                inclusive: *inclusive,
                body: loop_body,
                span: *span,
            },
            TransducerSource::Array(arr) => Stmt::ForIn {
                attrs: Vec::new(),
                label: None,
                var: cur_var,
                iter: Box::new(arr.clone()),
                body: loop_body,
                span: sp,
            },
        };
        outer_stmts.push(loop_stmt);
        outer_stmts.push(Stmt::Expr {
            expr: Box::new(Expr::Path {
                segments: vec![acc_name],
                span: sp,
            }),
            span: sp,
        });
        Expr::Block {
            stmts: outer_stmts,
            span: sp,
        }
    }
}
