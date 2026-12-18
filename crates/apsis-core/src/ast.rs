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
        label: Option<String>,
        cond: Box<Expr>,
        invariant: Option<Box<Expr>>,
        decreases: Option<Box<Expr>>,
        body: Vec<Stmt>,
        span: Span,
    },
    ForRange {
        label: Option<String>,
        var: String,
        start: Box<Expr>,
        end: Box<Expr>,
        inclusive: bool,
        body: Vec<Stmt>,
        span: Span,
    },
    ForIn {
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
