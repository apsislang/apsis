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
    FnDecl(FnDecl),
}

#[derive(Debug, Clone, PartialEq)]
pub enum TypeDefBody {
    Struct(Vec<FieldDecl>),
    Alias(TypeExpr),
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
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FnDecl {
    pub attrs: Vec<Attribute>,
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
    pub name: String,
    pub args: Vec<TypeArg>,
    pub refinement: Option<Box<(Expr, Expr)>>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub enum TypeArg {
    Type(TypeExpr),
    Unit(UnitMap),
    FrameTransform { from: String, to: String },
    Shape(Vec<String>),
    KeyValue { key: String, value: Box<TypeArg> },
    ConstInt(i64),
}

#[derive(Debug, Clone, PartialEq)]
pub enum Stmt {
    Let {
        is_mut: bool,
        name: String,
        ty: Option<Box<TypeExpr>>,
        init: Box<Expr>,
        span: Span,
    },
    Return {
        expr: Option<Box<Expr>>,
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
    Div,
    Eq,
    NotEq,
    Lt,
    LtEq,
    Gt,
    GtEq,
    And,
    Or,
    Pipe,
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
    Path {
        segments: Vec<String>,
        span: Span,
    },
    StructInit {
        path: Vec<String>,
        fields: Vec<(String, Expr)>,
        span: Span,
    },
    Call {
        callee: Box<Expr>,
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
    Try {
        inner: Box<Expr>,
        span: Span,
    },
    UnaryNeg {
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
}

impl Expr {
    pub fn span(&self) -> Span {
        match self {
            Expr::IntLit { span, .. }
            | Expr::FloatLit { span, .. }
            | Expr::StringLit { span, .. }
            | Expr::BoolLit { span, .. }
            | Expr::Path { span, .. }
            | Expr::StructInit { span, .. }
            | Expr::Call { span, .. }
            | Expr::MethodCall { span, .. }
            | Expr::FieldAccess { span, .. }
            | Expr::Try { span, .. }
            | Expr::UnaryNeg { span, .. }
            | Expr::Binary { span, .. }
            | Expr::Closure { span, .. } => *span,
        }
    }
}
