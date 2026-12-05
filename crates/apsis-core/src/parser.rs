use std::collections::BTreeMap;
use crate::ast::*;
use crate::diag::{Diagnostic, Span};
use crate::lexer::{Token, TokenKind};

pub struct Parser {
    tokens: Vec<Token>,
    pos: usize,
}

impl Parser {
    pub fn new(tokens: Vec<Token>) -> Self {
        Self { tokens, pos: 0 }
    }

    fn peek(&self) -> &Token {
        &self.tokens[self.pos.min(self.tokens.len() - 1)]
    }

    fn peek_n(&self, n: usize) -> &Token {
        &self.tokens[(self.pos + n).min(self.tokens.len() - 1)]
    }

    fn bump(&mut self) -> Token {
        let tok = self.peek().clone();
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    fn eat(&mut self, expected: &TokenKind) -> bool {
        if &self.peek().kind == expected {
            self.bump();
            true
        } else {
            false
        }
    }

    fn expect(&mut self, expected: &TokenKind, msg: &str) -> Result<Token, Diagnostic> {
        if &self.peek().kind == expected {
            Ok(self.bump())
        } else {
            Err(Diagnostic::error(
                "E0010",
                format!("expected {msg}, found {:?}", self.peek().kind),
                self.peek().span,
            ))
        }
    }

    fn expect_ident(&mut self, msg: &str) -> Result<(String, Span), Diagnostic> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::Ident(s) => {
                self.bump();
                Ok((s, tok.span))
            }
            _ => Err(Diagnostic::error(
                "E0011",
                format!("expected identifier ({msg}), found {:?}", tok.kind),
                tok.span,
            )),
        }
    }

    pub fn parse_module(&mut self) -> Result<Module, Diagnostic> {
        let mut mod_attrs = Vec::new();
        let mut items = Vec::new();

        while self.peek().kind != TokenKind::Eof {
            let attrs = self.parse_attributes()?;
            // File-level attribute (e.g., `@profile(freestanding)` before `unit`/`type`)
            if !attrs.is_empty()
                && matches!(
                    self.peek().kind,
                    TokenKind::Unit | TokenKind::Space | TokenKind::Import | TokenKind::Eof
                )
            {
                mod_attrs.extend(attrs);
                if self.peek().kind == TokenKind::Eof {
                    break;
                }
                continue;
            }

            let item = match &self.peek().kind {
                TokenKind::Unit => {
                    let start = self.bump().span;
                    let (name, end) = self.expect_ident("unit name")?;
                    self.eat(&TokenKind::Semi);
                    Item::UnitDecl {
                        name,
                        span: Span::new(start.start, end.end, start.line, start.col),
                    }
                }
                TokenKind::Space => {
                    let start = self.bump().span;
                    let (name, end) = self.expect_ident("space name")?;
                    self.eat(&TokenKind::Semi);
                    Item::SpaceDecl {
                        name,
                        span: Span::new(start.start, end.end, start.line, start.col),
                    }
                }
                TokenKind::Distinct | TokenKind::Linear | TokenKind::Type => {
                    self.parse_type_decl(attrs)?
                }
                TokenKind::Enum => self.parse_enum_decl(attrs)?,
                TokenKind::Fn => Item::FnDecl(self.parse_fn_decl(attrs)?),
                _ => {
                    return Err(Diagnostic::error(
                        "E0012",
                        format!("unexpected top-level token {:?}", self.peek().kind),
                        self.peek().span,
                    ));
                }
            };
            items.push(item);
        }

        Ok(Module {
            attrs: mod_attrs,
            items,
        })
    }

    fn parse_attributes(&mut self) -> Result<Vec<Attribute>, Diagnostic> {
        let mut attrs = Vec::new();
        while self.eat(&TokenKind::At) {
            let (name, span) = self.expect_ident("attribute name")?;
            let mut args = Vec::new();
            if self.eat(&TokenKind::LParen) {
                while self.peek().kind != TokenKind::RParen && self.peek().kind != TokenKind::Eof {
                    let key = if matches!(self.peek().kind, TokenKind::Ident(_))
                        && self.peek_n(1).kind == TokenKind::Colon
                    {
                        let (k, _) = self.expect_ident("attribute key")?;
                        self.bump(); // :
                        Some(k)
                    } else {
                        None
                    };
                    let val = self.parse_expr()?;
                    args.push((key, val));
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                }
                self.expect(&TokenKind::RParen, "`)` after attribute arguments")?;
            }
            attrs.push(Attribute { name, args, span });
        }
        Ok(attrs)
    }

    fn parse_type_decl(&mut self, attrs: Vec<Attribute>) -> Result<Item, Diagnostic> {
        let start = self.peek().span;
        let is_distinct = self.eat(&TokenKind::Distinct);
        let is_linear = self.eat(&TokenKind::Linear);
        self.expect(&TokenKind::Type, "`type`")?;
        let (name, _) = self.expect_ident("type name")?;

        let mut generics = Vec::new();
        if self.eat(&TokenKind::LBracket) {
            while self.peek().kind != TokenKind::RBracket && self.peek().kind != TokenKind::Eof {
                let (g, _) = self.expect_ident("generic parameter")?;
                generics.push(g);
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            self.expect(&TokenKind::RBracket, "`]`")?;
        }

        self.expect(&TokenKind::Eq, "`=` in type declaration")?;

        let body = if self.eat(&TokenKind::LBrace) {
            let fields = self.parse_field_decls()?;
            self.expect(&TokenKind::RBrace, "`}` closing struct")?;
            TypeDefBody::Struct(fields)
        } else {
            let ty = self.parse_type_expr()?;
            TypeDefBody::Alias(ty)
        };

        let mut invariants = Vec::new();
        if self.eat(&TokenKind::Invariant) {
            self.expect(&TokenKind::LBrace, "`{` starting invariant block")?;
            while self.peek().kind != TokenKind::RBrace && self.peek().kind != TokenKind::Eof {
                invariants.push(self.parse_expr()?);
                self.eat(&TokenKind::Comma);
                self.eat(&TokenKind::Semi);
            }
            self.expect(&TokenKind::RBrace, "`}` closing invariant block")?;
        }

        self.eat(&TokenKind::Semi);
        Ok(Item::TypeDecl {
            attrs,
            is_distinct,
            is_linear,
            name,
            generics,
            body,
            invariants,
            span: start,
        })
    }

    fn parse_enum_decl(&mut self, attrs: Vec<Attribute>) -> Result<Item, Diagnostic> {
        let start = self.expect(&TokenKind::Enum, "`enum`")?.span;
        let (name, _) = self.expect_ident("enum name")?;
        let mut generics = Vec::new();
        if self.eat(&TokenKind::LBracket) {
            while self.peek().kind != TokenKind::RBracket && self.peek().kind != TokenKind::Eof {
                let (g, _) = self.expect_ident("generic parameter")?;
                generics.push(g);
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            self.expect(&TokenKind::RBracket, "`]`")?;
        }

        self.expect(&TokenKind::LBrace, "`{` in enum")?;
        let mut variants = Vec::new();
        while self.peek().kind != TokenKind::RBrace && self.peek().kind != TokenKind::Eof {
            let (vname, vspan) = self.expect_ident("variant name")?;
            let fields = if self.eat(&TokenKind::LBrace) {
                let f = self.parse_field_decls()?;
                self.expect(&TokenKind::RBrace, "`}` in enum variant")?;
                f
            } else {
                Vec::new()
            };
            variants.push(EnumVariant {
                name: vname,
                fields,
                span: vspan,
            });
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RBrace, "`}` closing enum")?;
        Ok(Item::EnumDecl {
            attrs,
            name,
            generics,
            variants,
            span: start,
        })
    }

    fn parse_field_decls(&mut self) -> Result<Vec<FieldDecl>, Diagnostic> {
        let mut fields = Vec::new();
        while self.peek().kind != TokenKind::RBrace && self.peek().kind != TokenKind::Eof {
            let (name, span) = self.expect_ident("field name")?;
            self.expect(&TokenKind::Colon, "`:` after field name")?;
            let ty = self.parse_type_expr()?;
            let bit_range = if self.eat(&TokenKind::At) {
                let lo = match self.bump().kind {
                    TokenKind::IntLit { value, .. } => value,
                    other => {
                        return Err(Diagnostic::error(
                            "E0013",
                            format!("expected bit start integer, found {other:?}"),
                            span,
                        ))
                    }
                };
                self.expect(&TokenKind::DotDot, "`..` in @layout bit range")?;
                let hi = match self.bump().kind {
                    TokenKind::IntLit { value, .. } => value,
                    other => {
                        return Err(Diagnostic::error(
                            "E0013",
                            format!("expected bit end integer, found {other:?}"),
                            span,
                        ))
                    }
                };
                Some((lo, hi))
            } else {
                None
            };
            let default = if self.eat(&TokenKind::Eq) {
                Some(self.parse_expr()?)
            } else {
                None
            };
            fields.push(FieldDecl {
                name,
                ty,
                bit_range,
                default,
                span,
            });
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        Ok(fields)
    }

    fn parse_fn_decl(&mut self, attrs: Vec<Attribute>) -> Result<FnDecl, Diagnostic> {
        let start = self.expect(&TokenKind::Fn, "`fn`")?.span;
        let (name, _) = self.expect_ident("function name")?;

        let mut generics = Vec::new();
        if self.eat(&TokenKind::LBracket) {
            while self.peek().kind != TokenKind::RBracket && self.peek().kind != TokenKind::Eof {
                let (g, _) = self.expect_ident("generic parameter")?;
                let bound = if self.eat(&TokenKind::Colon) {
                    let (b, _) = self.expect_ident("generic bound")?;
                    Some(b)
                } else {
                    None
                };
                generics.push((g, bound));
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            self.expect(&TokenKind::RBracket, "`]`")?;
        }

        self.expect(&TokenKind::LParen, "`(`")?;
        let mut params = Vec::new();
        while self.peek().kind != TokenKind::RParen && self.peek().kind != TokenKind::Eof {
            let mode = if self.eat(&TokenKind::Inout) {
                ParamMode::Inout
            } else if self.eat(&TokenKind::Take) {
                ParamMode::Take
            } else if self.eat(&TokenKind::Mut) {
                ParamMode::Mut
            } else {
                ParamMode::Let
            };
            let (pname, pspan) = self.expect_ident("parameter name")?;
            self.expect(&TokenKind::Colon, "`:` after parameter name")?;
            let pty = self.parse_type_expr()?;
            params.push(Param {
                mode,
                name: pname,
                ty: pty,
                span: pspan,
            });
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RParen, "`)`")?;

        let ret_ty = if self.eat(&TokenKind::Arrow) {
            Some(self.parse_type_expr()?)
        } else {
            None
        };

        let mut effects = Vec::new();
        if self.eat(&TokenKind::With) {
            loop {
                self.expect(&TokenKind::Bang, "`!` before effect capability")?;
                let (cap, _) = self.expect_ident("capability name")?;
                effects.push(cap);
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
        }

        let mut requires = Vec::new();
        let mut ensures = Vec::new();
        loop {
            if self.eat(&TokenKind::Requires) {
                requires.push(self.parse_expr()?);
            } else if self.eat(&TokenKind::Ensures) {
                ensures.push(self.parse_expr()?);
            } else {
                break;
            }
        }

        self.expect(&TokenKind::LBrace, "`{` starting function body")?;
        let mut body = Vec::new();
        while self.peek().kind != TokenKind::RBrace && self.peek().kind != TokenKind::Eof {
            body.push(self.parse_stmt()?);
        }
        self.expect(&TokenKind::RBrace, "`}` closing function body")?;

        Ok(FnDecl {
            attrs,
            name,
            generics,
            params,
            ret_ty,
            effects,
            requires,
            ensures,
            body,
            span: start,
        })
    }

    pub fn parse_type_expr(&mut self) -> Result<TypeExpr, Diagnostic> {
        let start = self.peek().span;
        let is_linear = self.eat(&TokenKind::Tilde);
        let (name, _) = self.expect_ident("type name")?;

        let mut args = Vec::new();
        if self.eat(&TokenKind::LBracket) {
            while self.peek().kind != TokenKind::RBracket && self.peek().kind != TokenKind::Eof {
                args.push(self.parse_type_arg()?);
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            self.expect(&TokenKind::RBracket, "`]` closing type arguments")?;
        }

        let refinement = if self.eat(&TokenKind::In) {
            let lo = self.parse_add_expr()?;
            if !self.eat(&TokenKind::DotDotEq) && !self.eat(&TokenKind::DotDot) {
                return Err(Diagnostic::error(
                    "E0014",
                    "expected `..=` or `..` in refinement range",
                    self.peek().span,
                ));
            }
            let hi = self.parse_add_expr()?;
            Some(Box::new((lo, hi)))
        } else {
            None
        };

        Ok(TypeExpr {
            is_linear,
            name,
            args,
            refinement,
            span: start,
        })
    }

    fn parse_type_arg(&mut self) -> Result<TypeArg, Diagnostic> {
        // 1. Tensor shape list: `[B, D]`
        if self.eat(&TokenKind::LBracket) {
            let mut dims = Vec::new();
            while self.peek().kind != TokenKind::RBracket && self.peek().kind != TokenKind::Eof {
                match &self.peek().kind {
                    TokenKind::Ident(d) => {
                        let d = d.clone();
                        self.bump();
                        dims.push(d);
                    }
                    TokenKind::IntLit { value, .. } => {
                        let v = *value;
                        self.bump();
                        dims.push(v.to_string());
                    }
                    other => {
                        return Err(Diagnostic::error(
                            "E0015",
                            format!("expected tensor dimension symbol or int, found {other:?}"),
                            self.peek().span,
                        ))
                    }
                }
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            self.expect(&TokenKind::RBracket, "`]` closing tensor shape")?;
            return Ok(TypeArg::Shape(dims));
        }

        // 2. Integer constant argument (e.g., `Array[RotorCmd, 16]` or `800`)
        if let TokenKind::IntLit { value, unit } = self.peek().kind.clone() {
            self.bump();
            if let Some(u) = unit {
                let mut map = BTreeMap::new();
                map.insert(u, 1);
                return Ok(TypeArg::Unit(map));
            }
            return Ok(TypeArg::ConstInt(value));
        }

        // 3. Key-value budget arg: `Tokens: 800`, `Time: 40_ms`
        if matches!(self.peek().kind, TokenKind::Ident(_))
            && self.peek_n(1).kind == TokenKind::Colon
        {
            let (key, _) = self.expect_ident("type argument key")?;
            self.bump(); // :
            let val = self.parse_type_arg()?;
            return Ok(TypeArg::KeyValue {
                key,
                value: Box::new(val),
            });
        }

        // 4. Coordinate frame morphism: `Body -> World`
        if matches!(self.peek().kind, TokenKind::Ident(_))
            && self.peek_n(1).kind == TokenKind::Arrow
        {
            let (from, _) = self.expect_ident("source frame")?;
            self.bump(); // ->
            let (to, _) = self.expect_ident("target frame")?;
            return Ok(TypeArg::FrameTransform { from, to });
        }

        // 5. Compound unit expression: `m / s`, `m * s^-2`
        if matches!(self.peek().kind, TokenKind::Ident(_))
            && matches!(
                self.peek_n(1).kind,
                TokenKind::Slash | TokenKind::Star | TokenKind::Caret
            )
        {
            let map = self.parse_unit_map()?;
            return Ok(TypeArg::Unit(map));
        }

        // 6. Standard nested TypeExpr (`T`, `Claim[T]`, or single unit/space ident resolved by checker)
        Ok(TypeArg::Type(self.parse_type_expr()?))
    }

    fn parse_unit_map(&mut self) -> Result<UnitMap, Diagnostic> {
        let mut map = BTreeMap::new();
        let mut sign = 1;
        loop {
            let (u, _) = self.expect_ident("unit symbol")?;
            let mut exp = 1;
            if self.eat(&TokenKind::Caret) {
                let neg = if self.eat(&TokenKind::Minus) { -1 } else { 1 };
                match self.bump().kind {
                    TokenKind::IntLit { value, .. } => exp = (value as i32) * neg,
                    other => {
                        return Err(Diagnostic::error(
                            "E0016",
                            format!("expected integer unit exponent, found {other:?}"),
                            self.peek().span,
                        ))
                    }
                }
            }
            let entry = map.entry(u).or_insert(0);
            *entry += sign * exp;
            if *entry == 0 {
                // Keep canonical zero-free form
            }
            if self.eat(&TokenKind::Star) {
                sign = 1;
            } else if self.eat(&TokenKind::Slash) {
                sign = -1;
            } else {
                break;
            }
        }
        map.retain(|_, v| *v != 0);
        Ok(map)
    }

    fn parse_stmt(&mut self) -> Result<Stmt, Diagnostic> {
        let start = self.peek().span;
        if self.eat(&TokenKind::Return) {
            let expr = if self.peek().kind != TokenKind::RBrace
                && self.peek().kind != TokenKind::Semi
            {
                Some(Box::new(self.parse_expr()?))
            } else {
                None
            };
            self.eat(&TokenKind::Semi);
            return Ok(Stmt::Return { expr, span: start });
        }

        // Variable binding: `mut x: T = expr`, `x: T = expr`, `mut x := expr`, `x := expr`
        let is_let = self.peek().kind == TokenKind::Mut
            || (matches!(self.peek().kind, TokenKind::Ident(_))
                && matches!(
                    self.peek_n(1).kind,
                    TokenKind::ColonEq | TokenKind::Colon
                ));

        if is_let {
            let is_mut = self.eat(&TokenKind::Mut);
            let (name, _) = self.expect_ident("binding name")?;
            let ty = if self.eat(&TokenKind::Colon) {
                let t = self.parse_type_expr()?;
                self.expect(&TokenKind::Eq, "`=` after explicit binding type (use `name: Type = expr`, not `:=`)")?;
                Some(Box::new(t))
            } else {
                self.expect(&TokenKind::ColonEq, "`:=` in inferred binding")?;
                None
            };
            let init = Box::new(self.parse_expr()?);
            self.eat(&TokenKind::Semi);
            return Ok(Stmt::Let {
                is_mut,
                name,
                ty,
                init,
                span: start,
            });
        }

        let expr = Box::new(self.parse_expr()?);
        self.eat(&TokenKind::Semi);
        Ok(Stmt::Expr { expr, span: start })
    }

    pub fn parse_expr(&mut self) -> Result<Expr, Diagnostic> {
        let mut lhs = self.parse_logic_or()?;
        while self.eat(&TokenKind::PipeGt) {
            let rhs = self.parse_logic_or()?;
            let span = lhs.span();
            lhs = Expr::Binary {
                op: BinOp::Pipe,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
                span,
            };
        }
        Ok(lhs)
    }

    fn parse_logic_or(&mut self) -> Result<Expr, Diagnostic> {
        let mut lhs = self.parse_logic_and()?;
        while self.eat(&TokenKind::PipePipe) {
            let rhs = self.parse_logic_and()?;
            let span = lhs.span();
            lhs = Expr::Binary {
                op: BinOp::Or,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
                span,
            };
        }
        Ok(lhs)
    }

    fn parse_logic_and(&mut self) -> Result<Expr, Diagnostic> {
        let mut lhs = self.parse_cmp()?;
        while self.eat(&TokenKind::AmpAmp) {
            let rhs = self.parse_cmp()?;
            let span = lhs.span();
            lhs = Expr::Binary {
                op: BinOp::And,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
                span,
            };
        }
        Ok(lhs)
    }

    fn parse_cmp(&mut self) -> Result<Expr, Diagnostic> {
        let lhs = self.parse_add_expr()?;
        let op = match self.peek().kind {
            TokenKind::EqEq => Some(BinOp::Eq),
            TokenKind::NotEq => Some(BinOp::NotEq),
            TokenKind::Lt => Some(BinOp::Lt),
            TokenKind::LtEq => Some(BinOp::LtEq),
            TokenKind::Gt => Some(BinOp::Gt),
            TokenKind::GtEq => Some(BinOp::GtEq),
            _ => None,
        };
        if let Some(op) = op {
            self.bump();
            let rhs = self.parse_add_expr()?;
            let span = lhs.span();
            Ok(Expr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
                span,
            })
        } else {
            Ok(lhs)
        }
    }

    fn parse_add_expr(&mut self) -> Result<Expr, Diagnostic> {
        let mut lhs = self.parse_mul_expr()?;
        loop {
            let op = match self.peek().kind {
                TokenKind::Plus => Some(BinOp::Add),
                TokenKind::Minus => Some(BinOp::Sub),
                _ => None,
            };
            if let Some(op) = op {
                self.bump();
                let rhs = self.parse_mul_expr()?;
                let span = lhs.span();
                lhs = Expr::Binary {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                    span,
                };
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_mul_expr(&mut self) -> Result<Expr, Diagnostic> {
        let mut lhs = self.parse_unary_expr()?;
        loop {
            let op = match self.peek().kind {
                TokenKind::Star => Some(BinOp::Mul),
                TokenKind::Slash => Some(BinOp::Div),
                _ => None,
            };
            if let Some(op) = op {
                self.bump();
                let rhs = self.parse_unary_expr()?;
                let span = lhs.span();
                lhs = Expr::Binary {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                    span,
                };
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_unary_expr(&mut self) -> Result<Expr, Diagnostic> {
        if self.peek().kind == TokenKind::Minus {
            let span = self.bump().span;
            let inner = self.parse_unary_expr()?;
            return Ok(Expr::UnaryNeg {
                inner: Box::new(inner),
                span,
            });
        }
        self.parse_postfix_expr()
    }

    fn parse_postfix_expr(&mut self) -> Result<Expr, Diagnostic> {
        let mut expr = self.parse_primary_expr()?;
        loop {
            if self.eat(&TokenKind::Question) {
                let span = expr.span();
                expr = Expr::Try {
                    inner: Box::new(expr),
                    span,
                };
            } else if self.eat(&TokenKind::LParen) {
                let args = self.parse_call_args()?;
                self.expect(&TokenKind::RParen, "`)` after call arguments")?;
                let span = expr.span();
                expr = Expr::Call {
                    callee: Box::new(expr),
                    args,
                    span,
                };
            } else if self.eat(&TokenKind::Dot) {
                let (member, _) = self.expect_ident("field or method name")?;
                if self.eat(&TokenKind::LParen) {
                    let args = self.parse_call_args()?;
                    self.expect(&TokenKind::RParen, "`)` after method arguments")?;
                    let span = expr.span();
                    expr = Expr::MethodCall {
                        receiver: Box::new(expr),
                        method: member,
                        args,
                        span,
                    };
                } else if self.peek().kind == TokenKind::LBrace
                    && matches!(self.peek_n(1).kind, TokenKind::Ident(_))
                    && self.peek_n(2).kind == TokenKind::Colon
                {
                    // Enum variant struct init: `TriageRoute.HumanQueue { priority: 2 }`
                    let mut path = match expr {
                        Expr::Path { segments, .. } => segments,
                        _ => vec![],
                    };
                    path.push(member);
                    self.bump(); // {
                    let fields = self.parse_struct_init_fields()?;
                    self.expect(&TokenKind::RBrace, "`}` closing variant init")?;
                    let span = self.peek().span;
                    expr = Expr::StructInit { path, fields, span };
                } else {
                    let span = expr.span();
                    expr = Expr::FieldAccess {
                        receiver: Box::new(expr),
                        field: member,
                        span,
                    };
                }
            } else {
                break;
            }
        }
        Ok(expr)
    }

    fn parse_call_args(&mut self) -> Result<Vec<CallArg>, Diagnostic> {
        let mut args = Vec::new();
        while self.peek().kind != TokenKind::RParen && self.peek().kind != TokenKind::Eof {
            let span = self.peek().span;
            let label = if matches!(self.peek().kind, TokenKind::Ident(_))
                && self.peek_n(1).kind == TokenKind::Colon
            {
                let (l, _) = self.expect_ident("argument label")?;
                self.bump(); // :
                Some(l)
            } else {
                None
            };
            let mode = if self.eat(&TokenKind::Inout) {
                ArgMode::Inout
            } else if self.eat(&TokenKind::Take) {
                ArgMode::Take
            } else {
                ArgMode::Let
            };
            let expr = self.parse_expr()?;
            args.push(CallArg {
                label,
                mode,
                expr,
                span,
            });
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        Ok(args)
    }

    fn parse_struct_init_fields(&mut self) -> Result<Vec<(String, Expr)>, Diagnostic> {
        let mut fields = Vec::new();
        while self.peek().kind != TokenKind::RBrace && self.peek().kind != TokenKind::Eof {
            let (fname, _) = self.expect_ident("field name")?;
            self.expect(&TokenKind::Colon, "`:` in struct literal")?;
            let fexpr = self.parse_expr()?;
            fields.push((fname, fexpr));
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        Ok(fields)
    }

    fn parse_primary_expr(&mut self) -> Result<Expr, Diagnostic> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::IntLit { value, unit } => {
                self.bump();
                Ok(Expr::IntLit {
                    value,
                    unit,
                    span: tok.span,
                })
            }
            TokenKind::FloatLit { value, unit } => {
                self.bump();
                Ok(Expr::FloatLit {
                    value,
                    unit,
                    span: tok.span,
                })
            }
            TokenKind::StringLit { prefix, value } => {
                self.bump();
                Ok(Expr::StringLit {
                    prefix,
                    value,
                    span: tok.span,
                })
            }
            TokenKind::True => {
                self.bump();
                Ok(Expr::BoolLit {
                    value: true,
                    span: tok.span,
                })
            }
            TokenKind::False => {
                self.bump();
                Ok(Expr::BoolLit {
                    value: false,
                    span: tok.span,
                })
            }
            TokenKind::Pipe => {
                self.bump();
                let mut params = Vec::new();
                while self.peek().kind != TokenKind::Pipe && self.peek().kind != TokenKind::Eof {
                    let (p, _) = self.expect_ident("closure parameter")?;
                    params.push(p);
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                }
                self.expect(&TokenKind::Pipe, "`|` closing closure parameters")?;
                let body = self.parse_expr()?;
                Ok(Expr::Closure {
                    params,
                    body: Box::new(body),
                    span: tok.span,
                })
            }
            TokenKind::PipePipe => {
                self.bump();
                let body = self.parse_expr()?;
                Ok(Expr::Closure {
                    params: Vec::new(),
                    body: Box::new(body),
                    span: tok.span,
                })
            }
            TokenKind::LParen => {
                self.bump();
                let inner = self.parse_expr()?;
                self.expect(&TokenKind::RParen, "`)`")?;
                Ok(inner)
            }
            TokenKind::Ident(name) => {
                self.bump();
                if self.peek().kind == TokenKind::LBrace
                    && matches!(self.peek_n(1).kind, TokenKind::Ident(_))
                    && self.peek_n(2).kind == TokenKind::Colon
                {
                    self.bump(); // {
                    let fields = self.parse_struct_init_fields()?;
                    self.expect(&TokenKind::RBrace, "`}` closing struct init")?;
                    Ok(Expr::StructInit {
                        path: vec![name],
                        fields,
                        span: tok.span,
                    })
                } else {
                    Ok(Expr::Path {
                        segments: vec![name],
                        span: tok.span,
                    })
                }
            }
            other => Err(Diagnostic::error(
                "E0017",
                format!("unexpected token in expression: {other:?}"),
                tok.span,
            )),
        }
    }
}
