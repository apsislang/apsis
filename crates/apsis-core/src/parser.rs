use crate::ast::*;
use crate::diag::{Diagnostic, Span};
use crate::lexer::{Token, TokenKind};
use std::collections::BTreeMap;

pub struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    no_struct_lit: bool,
    in_contract: bool,
}

impl Parser {
    pub fn new(tokens: Vec<Token>) -> Self {
        Self {
            tokens,
            pos: 0,
            no_struct_lit: false,
            in_contract: false,
        }
    }

    fn parse_contract_clause(&mut self, allow_closure: bool) -> Result<Expr, Diagnostic> {
        let prev_c = self.in_contract;
        self.in_contract = true;
        let res = if self.eat(&TokenKind::LBrace) {
            let e = self.parse_expr();
            if e.is_ok() {
                self.expect(&TokenKind::RBrace, "`}` after braced contract clause")?;
            }
            e
        } else if allow_closure && matches!(self.peek().kind, TokenKind::Pipe | TokenKind::PipePipe)
        {
            self.parse_expr()
        } else {
            self.parse_expr_no_struct()
        };
        self.in_contract = prev_c;
        res
    }

    fn parse_expr_no_struct(&mut self) -> Result<Expr, Diagnostic> {
        let prev = self.no_struct_lit;
        self.no_struct_lit = true;
        let res = self.parse_expr();
        self.no_struct_lit = prev;
        res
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
        if std::mem::discriminant(&self.peek().kind) == std::mem::discriminant(expected) {
            self.bump();
            true
        } else {
            false
        }
    }

    fn eat_semi(&mut self) {
        while matches!(self.peek().kind, TokenKind::Semi) {
            self.bump();
        }
    }

    fn is_ident_kw(&self, kw: &str) -> bool {
        matches!(&self.peek().kind, TokenKind::Ident(s) if s == kw)
    }

    fn is_ident_kw_n(&self, n: usize, kw: &str) -> bool {
        matches!(&self.peek_n(n).kind, TokenKind::Ident(s) if s == kw)
    }

    fn eat_ident_kw(&mut self, kw: &str) -> bool {
        if self.is_ident_kw(kw) {
            self.bump();
            true
        } else {
            false
        }
    }

    fn expect_ident(&mut self, ctx: &str) -> Result<(String, Span), Diagnostic> {
        let tok = self.bump();
        match tok.kind {
            TokenKind::Ident(s) => Ok((s, tok.span)),
            other => Err(Diagnostic::error(
                "E0010",
                format!("expected identifier for {ctx}, found `{other:?}`"),
                tok.span,
            )),
        }
    }

    fn expect_import_segment(&mut self) -> Result<(String, Span), Diagnostic> {
        let tok = self.bump();
        let name = match tok.kind {
            TokenKind::Ident(s) => s,
            TokenKind::Space => "space".to_string(),
            TokenKind::Unit => "unit".to_string(),
            TokenKind::Type => "type".to_string(),
            other => {
                return Err(Diagnostic::error(
                    "E0010",
                    format!("expected import path segment, found `{other:?}`"),
                    tok.span,
                ))
            }
        };
        Ok((name, tok.span))
    }

    fn expect(&mut self, expected: &TokenKind, ctx: &str) -> Result<Span, Diagnostic> {
        let tok = self.bump();
        if std::mem::discriminant(&tok.kind) == std::mem::discriminant(expected) {
            Ok(tok.span)
        } else {
            Err(Diagnostic::error(
                "E0011",
                format!("expected {ctx}, found `{:?}`", tok.kind),
                tok.span,
            ))
        }
    }

    pub fn parse_module(&mut self) -> Result<Module, Diagnostic> {
        let mut module_attrs = Vec::new();
        let mut items = Vec::new();

        while !matches!(self.peek().kind, TokenKind::Eof) {
            self.eat_semi();
            if matches!(self.peek().kind, TokenKind::Eof) {
                break;
            }

            let mut pending_attrs = Vec::new();
            while matches!(self.peek().kind, TokenKind::At | TokenKind::HashLBracket) {
                for attr in self.parse_attribute_group()? {
                    if attr.name == "static_assert" {
                        module_attrs.push(attr);
                    } else {
                        pending_attrs.push(attr);
                    }
                }
                self.eat_semi();
            }

            // Accept optional Rust-style `pub` visibility modifier on top-level declarations
            let _is_pub = self.eat_ident_kw("pub");

            match &self.peek().kind {
                TokenKind::Import => {
                    module_attrs.extend(pending_attrs);
                    items.push(self.parse_import_decl()?);
                }
                TokenKind::Ident(s) if s == "use" => {
                    module_attrs.extend(pending_attrs);
                    items.push(self.parse_import_decl()?);
                }
                TokenKind::Const => {
                    if matches!(self.peek_n(1).kind, TokenKind::Fn) {
                        let cspan = self.bump().span;
                        pending_attrs.push(Attribute {
                            name: "const".to_string(),
                            args: Vec::new(),
                            span: cspan,
                        });
                        items.push(Item::FnDecl(self.parse_fn_decl(pending_attrs)?));
                    } else {
                        module_attrs.extend(pending_attrs);
                        items.push(self.parse_const_decl()?);
                    }
                }
                TokenKind::Unit => {
                    module_attrs.extend(pending_attrs);
                    let start = self.bump().span;
                    let (name, end) = self.expect_ident("unit declaration")?;
                    self.eat_semi();
                    items.push(Item::UnitDecl {
                        name,
                        span: Span::new(start.start, end.end, start.line, start.col),
                    });
                }
                TokenKind::Space => {
                    module_attrs.extend(pending_attrs);
                    let start = self.bump().span;
                    let (name, end) = self.expect_ident("space declaration")?;
                    self.eat_semi();
                    items.push(Item::SpaceDecl {
                        name,
                        span: Span::new(start.start, end.end, start.line, start.col),
                    });
                }
                TokenKind::Distinct | TokenKind::Linear | TokenKind::Type => {
                    items.push(self.parse_type_decl(pending_attrs)?);
                }
                TokenKind::Ident(s) if s == "struct" => {
                    items.push(self.parse_type_decl(pending_attrs)?);
                }
                TokenKind::Enum => {
                    items.push(self.parse_enum_decl(pending_attrs)?);
                }
                TokenKind::Trait => {
                    items.push(self.parse_trait_decl(pending_attrs)?);
                }
                TokenKind::Impl => {
                    items.push(self.parse_impl_decl()?);
                }
                TokenKind::Ghost => {
                    self.bump();
                    let mut decl = self.parse_fn_decl(pending_attrs)?;
                    decl.is_ghost = true;
                    items.push(Item::FnDecl(decl));
                }
                TokenKind::Fn => {
                    items.push(Item::FnDecl(self.parse_fn_decl(pending_attrs)?));
                }
                TokenKind::Eof => {
                    module_attrs.extend(pending_attrs);
                    break;
                }
                other => {
                    return Err(Diagnostic::error(
                        "E0012",
                        format!("unexpected top-level token `{other:?}`"),
                        self.peek().span,
                    ));
                }
            }
        }

        Ok(Module {
            attrs: module_attrs,
            items,
        })
    }

    fn parse_import_decl(&mut self) -> Result<Item, Diagnostic> {
        let start = if self.is_ident_kw("use") {
            self.bump().span
        } else {
            self.expect(&TokenKind::Import, "`import`")?
        };
        let mut path = Vec::new();
        let mut members = Vec::new();
        let (first, mut end) = self.expect_ident("import path")?;
        path.push(first);
        while self.eat(&TokenKind::Dot) || self.eat(&TokenKind::ColonColon) {
            if self.eat(&TokenKind::LBrace) {
                while !matches!(self.peek().kind, TokenKind::RBrace | TokenKind::Eof) {
                    let (m, _) = self.expect_ident("imported member")?;
                    members.push(m);
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                }
                end = self.expect(&TokenKind::RBrace, "`}` in import list")?;
                break;
            } else {
                let (seg, s) = self.expect_import_segment()?;
                end = s;
                path.push(seg);
            }
        }
        // Optional Austral capability firewall: `import mod allow !Eff1, !Eff2` or `allow !Pure`
        let allowed_effects = if matches!(&self.peek().kind, TokenKind::Ident(s) if s == "allow") {
            self.bump();
            let mut allowed = Vec::new();
            loop {
                self.expect(&TokenKind::Bang, "`!` before allowed effect capability")?;
                let (eff, s) = self.expect_ident("allowed effect capability")?;
                end = s;
                if eff != "Pure" {
                    allowed.push(eff);
                }
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            Some(allowed)
        } else {
            None
        };
        self.eat_semi();
        Ok(Item::ImportDecl {
            path,
            members,
            allowed_effects,
            span: Span::new(start.start, end.end, start.line, start.col),
        })
    }

    fn parse_const_decl(&mut self) -> Result<Item, Diagnostic> {
        let start = self.expect(&TokenKind::Const, "`const`")?;
        let (name, _) = self.expect_ident("const name")?;
        self.expect(&TokenKind::Colon, "`:` after const name")?;
        let ty = self.parse_type_expr()?;
        self.expect(&TokenKind::Eq, "`=` in const declaration")?;
        let value = self.parse_expr()?;
        let end = value.span();
        self.eat_semi();
        Ok(Item::ConstDecl {
            name,
            ty,
            value,
            span: Span::new(start.start, end.end, start.line, start.col),
        })
    }

    fn parse_trait_decl(&mut self, attrs: Vec<Attribute>) -> Result<Item, Diagnostic> {
        let start = self.expect(&TokenKind::Trait, "`trait`")?;
        let (name, _) = self.expect_ident("trait name")?;
        let generics = self.parse_simple_generics()?;
        self.expect(&TokenKind::LBrace, "`{` in trait body")?;
        let mut methods = Vec::new();
        while !matches!(self.peek().kind, TokenKind::RBrace | TokenKind::Eof) {
            self.eat_semi();
            if matches!(self.peek().kind, TokenKind::RBrace) {
                break;
            }
            if matches!(self.peek().kind, TokenKind::Const) {
                self.bump();
                let _ = self.expect_ident("associated const")?;
                self.expect(&TokenKind::Colon, "`:`")?;
                let _ = self.parse_type_expr()?;
                self.eat_semi();
            } else {
                let sig = self.parse_fn_sig(Vec::new())?;
                if matches!(self.peek().kind, TokenKind::LBrace) {
                    let body = self.parse_block_stmts()?;
                    methods.push(FnDecl { body, ..sig });
                } else {
                    self.eat_semi();
                    methods.push(sig);
                }
            }
        }
        let end = self.expect(&TokenKind::RBrace, "`}` closing trait")?;
        Ok(Item::TraitDecl {
            attrs,
            name,
            generics,
            methods,
            span: Span::new(start.start, end.end, start.line, start.col),
        })
    }

    fn parse_impl_decl(&mut self) -> Result<Item, Diagnostic> {
        let start = self.expect(&TokenKind::Impl, "`impl`")?;
        let generics = self.parse_simple_generics()?;
        let first_ty = self.parse_type_expr()?;
        let (trait_name, target_ty) = if self.eat(&TokenKind::For) {
            let target = self.parse_type_expr()?;
            (Some(first_ty.name), target)
        } else {
            (None, first_ty)
        };
        self.expect(&TokenKind::LBrace, "`{` in impl block")?;
        let mut methods = Vec::new();
        while !matches!(self.peek().kind, TokenKind::RBrace | TokenKind::Eof) {
            self.eat_semi();
            if matches!(self.peek().kind, TokenKind::RBrace) {
                break;
            }
            let mut mattrs = Vec::new();
            while matches!(self.peek().kind, TokenKind::At | TokenKind::HashLBracket) {
                mattrs.extend(self.parse_attribute_group()?);
            }
            let _is_pub = self.eat_ident_kw("pub");
            let mut m = self.parse_fn_decl(mattrs)?;
            for p in &mut m.params {
                if p.ty.name == "Self" && p.ty.args.is_empty() {
                    p.ty = target_ty.clone();
                }
            }
            if let Some(rt) = &mut m.ret_ty {
                if rt.name == "Self" && rt.args.is_empty() {
                    *rt = target_ty.clone();
                }
            }
            methods.push(m);
        }
        let end = self.expect(&TokenKind::RBrace, "`}` closing impl")?;
        Ok(Item::ImplDecl {
            generics,
            trait_name,
            target_ty,
            methods,
            span: Span::new(start.start, end.end, start.line, start.col),
        })
    }

    fn parse_simple_generics(&mut self) -> Result<Vec<String>, Diagnostic> {
        let mut generics = Vec::new();
        if self.eat(&TokenKind::LBracket) {
            while !matches!(self.peek().kind, TokenKind::RBracket | TokenKind::Eof) {
                let (g, _) = self.expect_ident("generic parameter")?;
                if self.eat(&TokenKind::Colon) {
                    let _ = self.expect_ident("generic bound")?;
                }
                generics.push(g);
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            self.expect(&TokenKind::RBracket, "`]` closing generic parameters")?;
        }
        Ok(generics)
    }

    fn parse_attribute_item(&mut self, start: Span) -> Result<Attribute, Diagnostic> {
        let (name, mut end) = self.expect_ident("attribute name")?;
        let mut args = Vec::new();
        if self.eat(&TokenKind::LParen) {
            while !matches!(self.peek().kind, TokenKind::RParen | TokenKind::Eof) {
                let label = if matches!(self.peek().kind, TokenKind::Ident(_))
                    && matches!(self.peek_n(1).kind, TokenKind::Colon | TokenKind::Eq)
                {
                    let (k, _) = self.expect_ident("attribute key")?;
                    self.bump();
                    Some(k)
                } else {
                    None
                };
                let expr = self.parse_expr()?;
                args.push((label, expr));
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            end = self.expect(&TokenKind::RParen, "`)` closing attribute")?;
        }
        Ok(Attribute {
            name,
            args,
            span: Span::new(start.start, end.end, start.line, start.col),
        })
    }

    fn parse_attribute(&mut self) -> Result<Attribute, Diagnostic> {
        let start = self.expect(&TokenKind::At, "`@`")?;
        self.parse_attribute_item(start)
    }

    /// Parses either `@attr(...)` or Rust-style `#[attr1, attr2(...)]`.
    fn parse_attribute_group(&mut self) -> Result<Vec<Attribute>, Diagnostic> {
        if self.eat(&TokenKind::HashLBracket) {
            let mut group = Vec::new();
            while !matches!(self.peek().kind, TokenKind::RBracket | TokenKind::Eof) {
                let istart = self.peek().span;
                group.push(self.parse_attribute_item(istart)?);
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            self.expect(&TokenKind::RBracket, "`]` closing `#[...]` attribute")?;
            Ok(group)
        } else {
            Ok(vec![self.parse_attribute()?])
        }
    }

    fn parse_type_decl(&mut self, attrs: Vec<Attribute>) -> Result<Item, Diagnostic> {
        let start = self.peek().span;
        let is_distinct = self.eat(&TokenKind::Distinct);
        let is_linear = if !is_distinct {
            self.eat(&TokenKind::Linear)
        } else {
            false
        };
        let is_struct_kw = self.eat_ident_kw("struct");
        if !is_struct_kw {
            self.expect(&TokenKind::Type, "`type` or `struct`")?;
        }
        let (name, _) = self.expect_ident("type name")?;
        let generics = self.parse_simple_generics()?;
        let saw_eq = self.eat(&TokenKind::Eq);
        if !saw_eq && !matches!(self.peek().kind, TokenKind::LBrace) {
            return Err(Diagnostic::error(
                "E0011",
                "expected `=` or `{` in type/struct declaration",
                self.peek().span,
            ));
        }

        let body = if self.eat(&TokenKind::LBrace) {
            let fields = self.parse_field_decls()?;
            self.expect(&TokenKind::RBrace, "`}` closing struct fields")?;
            TypeDefBody::Struct(fields)
        } else {
            TypeDefBody::Alias(Box::new(self.parse_type_expr()?))
        };

        let mut invariants = Vec::new();
        if self.eat(&TokenKind::Invariant) {
            self.expect(&TokenKind::LBrace, "`{` in invariant block")?;
            while !matches!(self.peek().kind, TokenKind::RBrace | TokenKind::Eof) {
                invariants.push(self.parse_expr()?);
                if matches!(self.peek().kind, TokenKind::Comma | TokenKind::Semi) {
                    self.bump();
                }
            }
            self.expect(&TokenKind::RBrace, "`}` closing invariant block")?;
        }
        let end = self.peek().span;
        self.eat_semi();

        Ok(Item::TypeDecl {
            attrs,
            is_distinct,
            is_linear,
            name,
            generics,
            body,
            invariants,
            span: Span::new(start.start, end.end, start.line, start.col),
        })
    }

    fn parse_field_decls(&mut self) -> Result<Vec<FieldDecl>, Diagnostic> {
        let mut fields = Vec::new();
        while !matches!(self.peek().kind, TokenKind::RBrace | TokenKind::Eof) {
            let (name, fstart) = self.expect_ident("field name")?;
            self.expect(&TokenKind::Colon, "`:` after field name")?;
            let ty = self.parse_type_expr()?;
            let mut bit_range = None;
            if self.eat(&TokenKind::At) {
                let lo = match self.bump().kind {
                    TokenKind::IntLit { value, .. } => value,
                    other => {
                        return Err(Diagnostic::error(
                            "E0013",
                            format!("expected integer bit start, found `{other:?}`"),
                            fstart,
                        ))
                    }
                };
                if !matches!(self.peek().kind, TokenKind::DotDot | TokenKind::DotDotEq) {
                    return Err(Diagnostic::error(
                        "E0013",
                        "expected `..` in `@layout` bit range",
                        self.peek().span,
                    ));
                }
                self.bump();
                let hi = match self.bump().kind {
                    TokenKind::IntLit { value, .. } => value,
                    other => {
                        return Err(Diagnostic::error(
                            "E0013",
                            format!("expected integer bit end, found `{other:?}`"),
                            fstart,
                        ))
                    }
                };
                bit_range = Some((lo, hi));
            }
            let default = if self.eat(&TokenKind::Eq) {
                Some(self.parse_expr()?)
            } else {
                None
            };
            let fend = self.peek().span;
            fields.push(FieldDecl {
                name,
                ty,
                bit_range,
                default,
                span: Span::new(fstart.start, fend.end, fstart.line, fstart.col),
            });
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        Ok(fields)
    }

    fn parse_enum_decl(&mut self, attrs: Vec<Attribute>) -> Result<Item, Diagnostic> {
        let start = self.expect(&TokenKind::Enum, "`enum`")?;
        let (name, _) = self.expect_ident("enum name")?;
        let generics = self.parse_simple_generics()?;
        self.expect(&TokenKind::LBrace, "`{` in enum declaration")?;
        let mut variants = Vec::new();
        while !matches!(self.peek().kind, TokenKind::RBrace | TokenKind::Eof) {
            let (vname, vstart) = self.expect_ident("enum variant")?;
            let fields = if self.eat(&TokenKind::LBrace) {
                let f = self.parse_field_decls()?;
                self.expect(&TokenKind::RBrace, "`}` closing variant fields")?;
                f
            } else {
                Vec::new()
            };
            let vend = self.peek().span;
            variants.push(EnumVariant {
                name: vname,
                fields,
                span: Span::new(vstart.start, vend.end, vstart.line, vstart.col),
            });
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        let end = self.expect(&TokenKind::RBrace, "`}` closing enum")?;
        Ok(Item::EnumDecl {
            attrs,
            name,
            generics,
            variants,
            span: Span::new(start.start, end.end, start.line, start.col),
        })
    }

    fn parse_fn_sig(&mut self, mut attrs: Vec<Attribute>) -> Result<FnDecl, Diagnostic> {
        let start = self.expect(&TokenKind::Fn, "`fn`")?;
        let (name, _) = self.expect_ident("function name")?;

        let mut generics = Vec::new();
        if self.eat(&TokenKind::LBracket) {
            while !matches!(self.peek().kind, TokenKind::RBracket | TokenKind::Eof) {
                let is_effect_var = self.eat(&TokenKind::Bang);
                let (g, _) = self.expect_ident("generic parameter")?;
                let g = if is_effect_var { format!("!{g}") } else { g };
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
            self.expect(&TokenKind::RBracket, "`]` closing function generics")?;
        }

        self.expect(&TokenKind::LParen, "`(` in function signature")?;
        let mut params = Vec::new();
        while !matches!(self.peek().kind, TokenKind::RParen | TokenKind::Eof) {
            let pstart = self.peek().span;
            let mode = if self.eat(&TokenKind::Inout) {
                ParamMode::Inout
            } else if self.eat(&TokenKind::Take) {
                ParamMode::Take
            } else if self.eat(&TokenKind::Mut) {
                ParamMode::Mut
            } else if self.eat(&TokenKind::Amp) {
                // Accept Rust-style `&mut x` -> `inout x` and `&x` / `&self` -> `let x`
                if self.eat(&TokenKind::Mut) {
                    ParamMode::Inout
                } else {
                    ParamMode::Let
                }
            } else {
                let _ = self.eat_ident_kw("let");
                ParamMode::Let
            };
            let (pname, pspan) = self.expect_ident("parameter name")?;
            let ty = if pname == "self" && !matches!(self.peek().kind, TokenKind::Colon) {
                TypeExpr {
                    is_linear: false,
                    is_dyn: false,
                    name: "Self".to_string(),
                    args: Vec::new(),
                    refinement: None,
                    span: pspan,
                }
            } else {
                self.expect(&TokenKind::Colon, "`:` after parameter name")?;
                self.parse_type_expr()?
            };
            let default = if self.eat(&TokenKind::Eq) {
                Some(self.parse_expr()?)
            } else {
                None
            };
            let end_pos = default
                .as_ref()
                .map(|d| d.span().end)
                .unwrap_or(ty.span.end);
            params.push(Param {
                mode,
                name: pname,
                span: Span::new(pstart.start, end_pos, pstart.line, pstart.col),
                ty,
                default,
            });
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RParen, "`)` closing parameter list")?;

        let ret_ty = if self.eat(&TokenKind::Arrow) {
            Some(self.parse_type_expr()?)
        } else {
            None
        };

        let mut effects = Vec::new();
        if self.eat(&TokenKind::With) {
            loop {
                self.expect(&TokenKind::Bang, "`!` before effect capability")?;
                let (eff, _) = self.expect_ident("effect capability")?;
                effects.push(eff);
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
        }

        // Optional `where T: Trait, U: Trait2` generic bound clauses (Spec Section 4.2)
        if self.eat(&TokenKind::Where) {
            loop {
                let (gname, _) = self.expect_ident("generic parameter in `where` clause")?;
                self.expect(&TokenKind::Colon, "`:` in `where` clause")?;
                let (bound, _) = self.expect_ident("trait bound in `where` clause")?;
                if let Some(entry) = generics.iter_mut().find(|(g, _)| g == &gname) {
                    entry.1 = Some(bound);
                } else {
                    generics.push((gname, Some(bound)));
                }
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
        }

        let mut requires = Vec::new();
        let mut ensures = Vec::new();
        loop {
            if self.eat(&TokenKind::Requires) {
                requires.push(self.parse_contract_clause(false)?);
            } else if self.eat(&TokenKind::Ensures) {
                ensures.push(self.parse_contract_clause(true)?);
            } else if matches!(self.peek().kind, TokenKind::Decreases) {
                let dspan = self.bump().span;
                let dexpr = self.parse_contract_clause(false)?;
                attrs.push(Attribute {
                    name: "decreases".to_string(),
                    args: vec![(None, dexpr)],
                    span: dspan,
                });
            } else {
                break;
            }
        }

        Ok(FnDecl {
            attrs,
            is_ghost: false,
            name,
            generics,
            params,
            ret_ty,
            effects,
            requires,
            ensures,
            body: Vec::new(),
            span: start,
        })
    }

    fn parse_fn_decl(&mut self, attrs: Vec<Attribute>) -> Result<FnDecl, Diagnostic> {
        let mut sig = self.parse_fn_sig(attrs)?;
        let start = sig.span;
        let (mut body, last_had_semi) = self.parse_block_stmts_tracking_semi()?;
        if !last_had_semi
            && sig
                .ret_ty
                .as_ref()
                .is_some_and(|rt| !is_void_or_never_type(rt))
            && can_promote_tail_stmts(&body)
        {
            promote_tail_return_in_stmts(&mut body);
        }
        sig.body = body;
        let end = self.peek().span;
        sig.span = Span::new(start.start, end.end, start.line, start.col);
        Ok(sig)
    }

    fn parse_block_stmts(&mut self) -> Result<Vec<Stmt>, Diagnostic> {
        Ok(self.parse_block_stmts_tracking_semi()?.0)
    }

    fn parse_block_stmts_tracking_semi(&mut self) -> Result<(Vec<Stmt>, bool), Diagnostic> {
        self.expect(&TokenKind::LBrace, "`{` opening block")?;
        let mut stmts = Vec::new();
        let mut last_had_semi = false;
        while !matches!(self.peek().kind, TokenKind::RBrace | TokenKind::Eof) {
            self.eat_semi();
            if matches!(self.peek().kind, TokenKind::RBrace) {
                break;
            }
            // Struct destructuring: `{ x, y } := expr`, `mut { x, y } := expr`, or `let { x, y } = expr`
            if let Some(mut desugared) = self.try_parse_struct_destructure()? {
                stmts.append(&mut desugared);
            } else {
                stmts.push(self.parse_stmt()?);
            }
            last_had_semi = matches!(self.peek().kind, TokenKind::Semi);
            self.eat_semi();
        }
        self.expect(&TokenKind::RBrace, "`}` closing block")?;
        Ok((stmts, last_had_semi))
    }

    /// Parses struct destructuring (`{ x, y } := expr`, `mut { x, y } := expr`, `let { x, y } = expr`)
    /// and desugars it into a temporary binding plus field extractions so MVS, SMT,
    /// SROA, IR, and all 25 codegen backends support it uniformly.
    fn try_parse_struct_destructure(&mut self) -> Result<Option<Vec<Stmt>>, Diagnostic> {
        let start = self.peek().span;
        let mut look = 0usize;
        let saw_let = self.is_ident_kw_n(look, "let");
        if saw_let {
            look += 1;
        }
        if matches!(self.peek_n(look).kind, TokenKind::Mut) {
            look += 1;
        }
        if !matches!(self.peek_n(look).kind, TokenKind::LBrace) {
            return Ok(None);
        }
        look += 1;
        let mut field_count = 0usize;
        while matches!(self.peek_n(look).kind, TokenKind::Ident(_)) {
            look += 1;
            field_count += 1;
            if matches!(self.peek_n(look).kind, TokenKind::Colon)
                && matches!(self.peek_n(look + 1).kind, TokenKind::Ident(_))
            {
                look += 2;
            }
            if matches!(self.peek_n(look).kind, TokenKind::Comma) {
                look += 1;
            } else {
                break;
            }
        }
        let valid_eq = matches!(self.peek_n(look + 1).kind, TokenKind::ColonEq)
            || (saw_let && matches!(self.peek_n(look + 1).kind, TokenKind::Eq));
        if field_count == 0 || !matches!(self.peek_n(look).kind, TokenKind::RBrace) || !valid_eq {
            return Ok(None);
        }

        let _ = self.eat_ident_kw("let");
        let is_mut = self.eat(&TokenKind::Mut);
        self.expect(&TokenKind::LBrace, "`{` in struct destructuring")?;
        let mut bindings: Vec<(String, String)> = Vec::new();
        while !matches!(self.peek().kind, TokenKind::RBrace | TokenKind::Eof) {
            let (field, _) = self.expect_ident("struct field in destructuring")?;
            let local_name = if self.eat(&TokenKind::Colon) {
                self.expect_ident("local binding name")?.0
            } else {
                field.clone()
            };
            bindings.push((field, local_name));
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RBrace, "`}` closing struct destructuring")?;
        if !self.eat(&TokenKind::ColonEq) {
            self.expect(&TokenKind::Eq, "`:=` or `=` in struct destructuring")?;
        }
        let init = self.parse_expr()?;

        let tmp = format!("__sdestr_{}", start.start);
        let mut out = Vec::with_capacity(bindings.len() + 1);
        out.push(Stmt::Let {
            is_mut: false,
            is_ghost: false,
            name: tmp.clone(),
            ty: None,
            init: Box::new(init),
            span: start,
        });
        for (field, local_name) in bindings {
            out.push(Stmt::Let {
                is_mut,
                is_ghost: false,
                name: local_name,
                ty: None,
                init: Box::new(Expr::FieldAccess {
                    receiver: Box::new(Expr::Path {
                        segments: vec![tmp.clone()],
                        span: start,
                    }),
                    field,
                    span: start,
                }),
                span: start,
            });
        }
        Ok(Some(out))
    }

    pub fn parse_type_expr(&mut self) -> Result<TypeExpr, Diagnostic> {
        let start = self.peek().span;
        // Tolerate Rust-style `&T` / `&mut T` in value-semantic Apsis type annotations
        if self.eat(&TokenKind::Amp) {
            let _ = self.eat(&TokenKind::Mut);
        }
        let is_linear = self.eat(&TokenKind::Tilde);
        let is_dyn = if !is_linear {
            self.eat(&TokenKind::Dyn)
        } else {
            false
        };

        // Uninhabited bottom type `!` (`never`)
        if !is_linear && !is_dyn && self.eat(&TokenKind::Bang) {
            return Ok(TypeExpr {
                is_linear: false,
                is_dyn: false,
                name: "never".to_string(),
                args: Vec::new(),
                refinement: None,
                span: start,
            });
        }

        // Fixed-size array `[5]i64` / `[i64; 5]` or enum-indexed array `[FlightPhase]i64`
        if !is_linear && !is_dyn && self.eat(&TokenKind::LBracket) {
            if let TokenKind::IntLit { value, .. } = self.peek().kind {
                let n = value;
                self.bump();
                self.expect(&TokenKind::RBracket, "`]` closing fixed-size array length")?;
                let elem_ty = self.parse_type_expr()?;
                let end = elem_ty.span;
                return Ok(TypeExpr {
                    is_linear: false,
                    is_dyn: false,
                    name: "Array".to_string(),
                    args: vec![TypeArg::Type(Box::new(elem_ty)), TypeArg::ConstInt(n)],
                    refinement: None,
                    span: Span::new(start.start, end.end, start.line, start.col),
                });
            }
            let first_ty = self.parse_type_expr()?;
            if self.eat(&TokenKind::Semi) {
                let n_arg = self.parse_type_arg()?;
                let end = self.expect(&TokenKind::RBracket, "`]` closing `[T; N]` array type")?;
                return Ok(TypeExpr {
                    is_linear: false,
                    is_dyn: false,
                    name: "Array".to_string(),
                    args: vec![TypeArg::Type(Box::new(first_ty)), n_arg],
                    refinement: None,
                    span: Span::new(start.start, end.end, start.line, start.col),
                });
            }
            self.expect(&TokenKind::RBracket, "`]` closing enum-indexed array type")?;
            let elem_ty = self.parse_type_expr()?;
            let end = elem_ty.span;
            return Ok(TypeExpr {
                is_linear: false,
                is_dyn: false,
                name: "EnumArray".to_string(),
                args: vec![
                    TypeArg::Type(Box::new(first_ty)),
                    TypeArg::Type(Box::new(elem_ty)),
                ],
                refinement: None,
                span: Span::new(start.start, end.end, start.line, start.col),
            });
        }

        // Tuple type: `(T1, T2, ...)`
        if !is_linear && !is_dyn && self.eat(&TokenKind::LParen) {
            let mut args = Vec::new();
            while !matches!(self.peek().kind, TokenKind::RParen | TokenKind::Eof) {
                let inner = self.parse_type_expr()?;
                args.push(TypeArg::Type(Box::new(inner)));
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            let end = self.expect(&TokenKind::RParen, "`)` closing tuple type")?;
            return Ok(TypeExpr {
                is_linear: false,
                is_dyn: false,
                name: "__tuple".to_string(),
                args,
                refinement: None,
                span: Span::new(start.start, end.end, start.line, start.col),
            });
        }

        let (name, mut end) = self.expect_ident("type name")?;
        if name == "typeof" && self.eat(&TokenKind::LParen) {
            let probe = self.parse_expr()?;
            end = self.expect(&TokenKind::RParen, "`)` closing `typeof(...)`")?;
            return Ok(TypeExpr {
                is_linear,
                is_dyn,
                name: "typeof".to_string(),
                args: vec![TypeArg::Expr(Box::new(probe))],
                refinement: None,
                span: Span::new(start.start, end.end, start.line, start.col),
            });
        }
        let mut args = Vec::new();

        if self.eat(&TokenKind::LBracket) {
            while !matches!(self.peek().kind, TokenKind::RBracket | TokenKind::Eof) {
                args.push(self.parse_type_arg()?);
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            end = self.expect(&TokenKind::RBracket, "`]` closing type arguments")?;
        }

        let refinement = if self.eat(&TokenKind::In) {
            let lo = self.parse_add_expr()?;
            if !matches!(self.peek().kind, TokenKind::DotDot | TokenKind::DotDotEq) {
                return Err(Diagnostic::error(
                    "E0014",
                    "expected `..` or `..=` in type refinement range",
                    self.peek().span,
                ));
            }
            self.bump();
            let hi = self.parse_add_expr()?;
            end = hi.span();
            Some(Box::new((lo, hi)))
        } else {
            None
        };

        Ok(TypeExpr {
            is_linear,
            is_dyn,
            name,
            args,
            refinement,
            span: Span::new(start.start, end.end, start.line, start.col),
        })
    }

    fn parse_type_arg(&mut self) -> Result<TypeArg, Diagnostic> {
        if self.eat(&TokenKind::LBracket) {
            let mut dims = Vec::new();
            while !matches!(self.peek().kind, TokenKind::RBracket | TokenKind::Eof) {
                match &self.peek().kind {
                    TokenKind::Ident(s) => {
                        dims.push(s.clone());
                        self.bump();
                    }
                    TokenKind::IntLit { value, .. } => {
                        dims.push(value.to_string());
                        self.bump();
                    }
                    other => {
                        return Err(Diagnostic::error(
                            "E0015",
                            format!("expected tensor dimension symbol or int, found `{other:?}`"),
                            self.peek().span,
                        ));
                    }
                }
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            self.expect(&TokenKind::RBracket, "`]` closing shape")?;
            return Ok(TypeArg::Shape(dims));
        }

        if matches!(self.peek().kind, TokenKind::Ident(_))
            && matches!(self.peek_n(1).kind, TokenKind::Colon)
        {
            let (key, _) = self.expect_ident("type argument key")?;
            self.bump();
            let val = self.parse_type_arg()?;
            return Ok(TypeArg::KeyValue {
                key,
                value: Box::new(val),
            });
        }

        if matches!(self.peek().kind, TokenKind::Ident(_))
            && matches!(self.peek_n(1).kind, TokenKind::Arrow)
        {
            let (from, _) = self.expect_ident("source space")?;
            self.bump();
            let (to, _) = self.expect_ident("target space")?;
            return Ok(TypeArg::FrameTransform { from, to });
        }

        if let TokenKind::IntLit { value, .. } = self.peek().kind {
            self.bump();
            return Ok(TypeArg::ConstInt(value));
        }

        if matches!(self.peek().kind, TokenKind::Ident(_))
            && matches!(
                self.peek_n(1).kind,
                TokenKind::Slash | TokenKind::Star | TokenKind::Caret
            )
        {
            let unit_map = self.parse_unit_algebra()?;
            return Ok(TypeArg::Unit(unit_map));
        }

        Ok(TypeArg::Type(Box::new(self.parse_type_expr()?)))
    }

    fn parse_unit_algebra(&mut self) -> Result<UnitMap, Diagnostic> {
        let mut map = BTreeMap::new();
        let mut sign = 1i32;

        loop {
            let (uname, uspan) = self.expect_ident("unit symbol")?;
            let mut exp = 1i32;
            if self.eat(&TokenKind::Caret) {
                let neg = if self.eat(&TokenKind::Minus) { -1 } else { 1 };
                match self.bump().kind {
                    TokenKind::IntLit { value, .. } => exp = (value as i32) * neg,
                    _ => {
                        return Err(Diagnostic::error(
                            "E0016",
                            "expected integer exponent after `^` in unit expression",
                            uspan,
                        ))
                    }
                }
            }
            let entry = map.entry(uname).or_insert(0);
            *entry += sign * exp;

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

        if self.eat(&TokenKind::Defer) {
            let expr = if matches!(self.peek().kind, TokenKind::LBrace) {
                let b = self.parse_block_stmts()?;
                Expr::Block {
                    stmts: b,
                    span: start,
                }
            } else {
                self.parse_expr()?
            };
            return Ok(Stmt::Defer {
                expr: Box::new(expr),
                span: start,
            });
        }

        if self.eat(&TokenKind::ErrDefer) {
            let expr = if matches!(self.peek().kind, TokenKind::LBrace) {
                let b = self.parse_block_stmts()?;
                Expr::Block {
                    stmts: b,
                    span: start,
                }
            } else {
                self.parse_expr()?
            };
            return Ok(Stmt::ErrDefer {
                expr: Box::new(expr),
                span: start,
            });
        }

        if self.eat(&TokenKind::OkDefer) {
            let expr = if matches!(self.peek().kind, TokenKind::LBrace) {
                let b = self.parse_block_stmts()?;
                Expr::Block {
                    stmts: b,
                    span: start,
                }
            } else {
                self.parse_expr()?
            };
            return Ok(Stmt::OkDefer {
                expr: Box::new(expr),
                span: start,
            });
        }

        // D-style `static if cond { ... } else { ... }` & `static for x in ... { ... }`
        if matches!(&self.peek().kind, TokenKind::Ident(s) if s == "static")
            && matches!(self.peek_n(1).kind, TokenKind::If)
        {
            self.bump(); // `static`
            self.bump(); // `if`
            return self.parse_static_if_stmt(start);
        }
        if matches!(&self.peek().kind, TokenKind::Ident(s) if s == "static")
            && matches!(self.peek_n(1).kind, TokenKind::For)
        {
            self.bump(); // `static`
            self.bump(); // `for`
            let (var, _) = self.expect_ident("loop variable after `static for`")?;
            self.expect(&TokenKind::In, "`in` in `static for`")?;
            let first = Box::new(self.parse_expr_no_struct()?);
            if self.eat(&TokenKind::DotDotEq) {
                let range_end = Box::new(self.parse_expr_no_struct()?);
                let body = self.parse_block_stmts()?;
                return Ok(Stmt::StaticFor {
                    var,
                    start: first,
                    end: range_end,
                    inclusive: true,
                    enum_iter: None,
                    fields_iter: None,
                    body,
                    span: start,
                });
            } else if self.eat(&TokenKind::DotDot) {
                let range_end = Box::new(self.parse_expr_no_struct()?);
                let body = self.parse_block_stmts()?;
                return Ok(Stmt::StaticFor {
                    var,
                    start: first,
                    end: range_end,
                    inclusive: false,
                    enum_iter: None,
                    fields_iter: None,
                    body,
                    span: start,
                });
            } else {
                let mut fields_iter = None;
                let mut enum_name = None;
                match first.as_ref() {
                    Expr::Call { callee, args, .. }
                        if args.len() == 1
                            && matches!(
                                callee.as_ref(),
                                Expr::Path { segments, .. } if segments.len() == 1 && segments[0] == "fields_of"
                            ) =>
                    {
                        if let Expr::Path { segments, .. } = &args[0].expr {
                            if segments.len() == 1 {
                                fields_iter = Some(segments[0].clone());
                            }
                        }
                        if fields_iter.is_none() {
                            fields_iter = Some(String::new());
                        }
                    }
                    Expr::Path { segments, .. } if segments.len() == 1 => {
                        enum_name = Some(segments[0].clone());
                    }
                    _ => {}
                }
                let body = self.parse_block_stmts()?;
                return Ok(Stmt::StaticFor {
                    var,
                    start: first.clone(),
                    end: first,
                    inclusive: false,
                    enum_iter: enum_name,
                    fields_iter,
                    body,
                    span: start,
                });
            }
        }

        if self.eat(&TokenKind::Guard) {
            let cond = Box::new(self.parse_expr_no_struct()?);
            self.expect(&TokenKind::Else, "`else` after `guard` condition")?;
            let else_body = self.parse_block_stmts()?;
            return Ok(Stmt::Guard {
                cond,
                else_body,
                span: start,
            });
        }

        if self.eat(&TokenKind::Break) {
            let label = if let TokenKind::Label(lbl) = self.peek().kind.clone() {
                self.bump();
                Some(lbl)
            } else {
                None
            };
            return Ok(Stmt::Break { label, span: start });
        }

        if self.eat(&TokenKind::Continue) {
            let label = if let TokenKind::Label(lbl) = self.peek().kind.clone() {
                self.bump();
                Some(lbl)
            } else {
                None
            };
            return Ok(Stmt::Continue { label, span: start });
        }

        // Loop contract attributes (`@simd`, `@unroll(N)`, `#[simd]`) before `'label:` / `while` / `for`
        let mut loop_attrs = Vec::new();
        while (matches!(self.peek().kind, TokenKind::At)
            && !matches!(&self.peek_n(1).kind, TokenKind::Ident(s) if s == "embed_file"))
            || matches!(self.peek().kind, TokenKind::HashLBracket)
        {
            loop_attrs.extend(self.parse_attribute_group()?);
            self.eat_semi();
        }

        // Labeled loop: `'outer: while ...` or `'outer: for ...`
        let loop_label = if let TokenKind::Label(lbl) = self.peek().kind.clone() {
            if matches!(self.peek_n(1).kind, TokenKind::Colon) {
                self.bump();
                self.bump();
                Some(lbl)
            } else {
                None
            }
        } else {
            None
        };
        if (loop_label.is_some() || !loop_attrs.is_empty())
            && !matches!(self.peek().kind, TokenKind::While | TokenKind::For)
        {
            return Err(Diagnostic::error(
                "E0002",
                "loop label or `@simd`/`@unroll` attribute must precede `while` or `for`",
                start,
            ));
        }
        if self.eat(&TokenKind::Return) {
            let expr = if !matches!(self.peek().kind, TokenKind::Semi | TokenKind::RBrace) {
                Some(Box::new(self.parse_expr()?))
            } else {
                None
            };
            return Ok(Stmt::Return { expr, span: start });
        }

        if self.eat(&TokenKind::If) {
            return self.parse_if_stmt(start);
        }

        if self.eat(&TokenKind::While) {
            let cond = Box::new(self.parse_expr_no_struct()?);
            let mut invariant = None;
            let mut decreases = None;
            loop {
                if invariant.is_none() && self.eat(&TokenKind::Invariant) {
                    invariant = Some(Box::new(self.parse_contract_clause(false)?));
                } else if decreases.is_none() && self.eat(&TokenKind::Decreases) {
                    decreases = Some(Box::new(self.parse_contract_clause(false)?));
                } else {
                    break;
                }
            }
            let body = self.parse_block_stmts()?;
            return Ok(Stmt::While {
                attrs: loop_attrs,
                label: loop_label,
                cond,
                invariant,
                decreases,
                body,
                span: start,
            });
        }

        if self.eat(&TokenKind::For) {
            let (var, _) = self.expect_ident("loop variable after `for`")?;
            self.expect(&TokenKind::In, "`in` in `for` loop")?;
            let first = Box::new(self.parse_expr_no_struct()?);
            if self.eat(&TokenKind::DotDotEq) {
                let range_end = Box::new(self.parse_expr_no_struct()?);
                let body = self.parse_block_stmts()?;
                return Ok(Stmt::ForRange {
                    attrs: loop_attrs,
                    label: loop_label,
                    var,
                    start: first,
                    end: range_end,
                    inclusive: true,
                    body,
                    span: start,
                });
            } else if self.eat(&TokenKind::DotDot) {
                let range_end = Box::new(self.parse_expr_no_struct()?);
                let body = self.parse_block_stmts()?;
                return Ok(Stmt::ForRange {
                    attrs: loop_attrs,
                    label: loop_label,
                    var,
                    start: first,
                    end: range_end,
                    inclusive: false,
                    body,
                    span: start,
                });
            } else {
                let body = self.parse_block_stmts()?;
                return Ok(Stmt::ForIn {
                    attrs: loop_attrs,
                    label: loop_label,
                    var,
                    iter: first,
                    body,
                    span: start,
                });
            }
        }

        if self.eat(&TokenKind::Match) {
            let scrutinee = Box::new(self.parse_expr_no_struct()?);
            self.expect(&TokenKind::LBrace, "`{` in match")?;
            let mut arms = Vec::new();
            while !matches!(self.peek().kind, TokenKind::RBrace | TokenKind::Eof) {
                let astart = self.peek().span;
                let pattern = self.parse_pattern()?;
                let guard = if self.eat(&TokenKind::If) {
                    Some(Box::new(self.parse_expr_no_struct()?))
                } else {
                    None
                };
                self.expect(&TokenKind::FatArrow, "`=>` in match arm")?;
                let body = if matches!(self.peek().kind, TokenKind::LBrace) {
                    self.parse_block_stmts()?
                } else {
                    let e = self.parse_expr()?;
                    let es = e.span();
                    vec![Stmt::Expr {
                        expr: Box::new(e),
                        span: es,
                    }]
                };
                self.eat(&TokenKind::Comma);
                arms.push(MatchArm {
                    pattern,
                    guard,
                    body,
                    span: astart,
                });
            }
            self.expect(&TokenKind::RBrace, "`}` closing match")?;
            return Ok(Stmt::Match {
                scrutinee,
                arms,
                span: start,
            });
        }

        // Ghost proof block: `ghost { ... }` or `ghost calc { ... }` (100% zero-op erased from IR/codegen)
        if matches!(self.peek().kind, TokenKind::Ghost)
            && matches!(self.peek_n(1).kind, TokenKind::LBrace)
        {
            self.bump();
            let body = self.parse_block_stmts()?;
            return Ok(Stmt::GhostBlock { body, span: start });
        }
        if matches!(self.peek().kind, TokenKind::Ghost)
            && matches!(&self.peek_n(1).kind, TokenKind::Ident(s) if s == "calc")
            && matches!(self.peek_n(2).kind, TokenKind::LBrace)
        {
            self.bump(); // `ghost`
            let calc_stmt = self.parse_calc_stmt(start)?;
            return Ok(Stmt::GhostBlock {
                body: vec![calc_stmt],
                span: start,
            });
        }
        if matches!(&self.peek().kind, TokenKind::Ident(s) if s == "calc")
            && matches!(self.peek_n(1).kind, TokenKind::LBrace)
        {
            return self.parse_calc_stmt(start);
        }

        // Array destructuring binding: `[a, b, c] := expr`, `mut [a, b] := expr`, `let [a, b] = expr`
        {
            let mut look = 0usize;
            let saw_let = self.is_ident_kw_n(look, "let");
            if saw_let {
                look += 1;
            }
            if matches!(self.peek_n(look).kind, TokenKind::Mut) {
                look += 1;
            }
            if matches!(self.peek_n(look).kind, TokenKind::LBracket) {
                look += 1;
                let mut valid_arr_pat = true;
                let mut count = 0usize;
                let mut saw_rest = false;
                while !matches!(self.peek_n(look).kind, TokenKind::RBracket | TokenKind::Eof) {
                    if matches!(self.peek_n(look).kind, TokenKind::DotDot) {
                        saw_rest = true;
                        look += 1;
                        let _ = matches!(self.peek_n(look).kind, TokenKind::Comma) && {
                            look += 1;
                            true
                        };
                        break;
                    }
                    if matches!(self.peek_n(look).kind, TokenKind::Ident(_)) {
                        count += 1;
                        look += 1;
                    } else {
                        valid_arr_pat = false;
                        break;
                    }
                    if matches!(self.peek_n(look).kind, TokenKind::Comma) {
                        look += 1;
                    } else {
                        break;
                    }
                }
                let _ = saw_rest;
                let valid_eq = matches!(self.peek_n(look + 1).kind, TokenKind::ColonEq)
                    || (saw_let && matches!(self.peek_n(look + 1).kind, TokenKind::Eq));
                if valid_arr_pat
                    && count >= 1
                    && matches!(self.peek_n(look).kind, TokenKind::RBracket)
                    && valid_eq
                {
                    let _ = self.eat_ident_kw("let");
                    let is_mut = self.eat(&TokenKind::Mut);
                    self.bump(); // `[`
                    let mut names = Vec::new();
                    let mut has_rest = false;
                    while !matches!(self.peek().kind, TokenKind::RBracket | TokenKind::Eof) {
                        if self.eat(&TokenKind::DotDot) {
                            has_rest = true;
                            self.eat(&TokenKind::Comma);
                            break;
                        }
                        let (n, _) = self.expect_ident("array destructuring binding")?;
                        names.push(n);
                        if !self.eat(&TokenKind::Comma) {
                            break;
                        }
                    }
                    self.expect(&TokenKind::RBracket, "`]` closing array destructuring")?;
                    if !self.eat(&TokenKind::ColonEq) {
                        self.expect(&TokenKind::Eq, "`:=` or `=` in array destructuring")?;
                    }
                    let init = Box::new(self.parse_expr()?);
                    return Ok(Stmt::ArrayLet {
                        is_mut,
                        names,
                        has_rest,
                        init,
                        span: start,
                    });
                }
            }
        }

        // Bitstring destructuring binding: `<<ver:4, flags:4, len:16>> := expr`
        {
            let saved = self.pos;
            let is_mut = self.eat(&TokenKind::Mut);
            if self.eat(&TokenKind::Shl) {
                let mut segs: Vec<(String, u32, Span)> = Vec::new();
                let mut ok = true;
                while !matches!(self.peek().kind, TokenKind::Shr | TokenKind::Eof) {
                    let sspan = self.peek().span;
                    if let TokenKind::Ident(bname) = self.peek().kind.clone() {
                        self.bump();
                        if !self.eat(&TokenKind::Colon) {
                            ok = false;
                            break;
                        }
                        if let TokenKind::IntLit { value: w, .. } = self.peek().kind {
                            self.bump();
                            segs.push((bname, w.max(0) as u32, sspan));
                        } else {
                            ok = false;
                            break;
                        }
                    } else {
                        ok = false;
                        break;
                    }
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                }
                if ok
                    && !segs.is_empty()
                    && self.eat(&TokenKind::Shr)
                    && self.eat(&TokenKind::ColonEq)
                {
                    let init = Box::new(self.parse_expr()?);
                    return Ok(Stmt::BitLet {
                        is_mut,
                        segments: segs,
                        init,
                        span: start,
                    });
                }
            }
            self.pos = saved;
        }

        // Tuple destructuring binding: `(a, b) := expr` or `let (a, b) = expr`
        {
            let mut look = 0usize;
            let saw_let = self.is_ident_kw_n(look, "let");
            if saw_let {
                look += 1;
            }
            if matches!(self.peek_n(look).kind, TokenKind::LParen) {
                look += 1;
                let mut valid_tuple_pat = true;
                let mut count = 0usize;
                loop {
                    match self.peek_n(look).kind {
                        TokenKind::Ident(_) => {
                            count += 1;
                            look += 1;
                        }
                        _ => {
                            valid_tuple_pat = false;
                            break;
                        }
                    }
                    if matches!(self.peek_n(look).kind, TokenKind::Comma) {
                        look += 1;
                        if matches!(self.peek_n(look).kind, TokenKind::RParen) {
                            break;
                        }
                    } else {
                        break;
                    }
                }
                let valid_eq = matches!(self.peek_n(look + 1).kind, TokenKind::ColonEq)
                    || (saw_let && matches!(self.peek_n(look + 1).kind, TokenKind::Eq));
                if valid_tuple_pat
                    && count >= 2
                    && matches!(self.peek_n(look).kind, TokenKind::RParen)
                    && valid_eq
                {
                    let _ = self.eat_ident_kw("let");
                    self.bump(); // `(`
                    let mut names = Vec::new();
                    while !matches!(self.peek().kind, TokenKind::RParen | TokenKind::Eof) {
                        let (n, _) = self.expect_ident("tuple binding name")?;
                        names.push(n);
                        if !self.eat(&TokenKind::Comma) {
                            break;
                        }
                    }
                    self.expect(&TokenKind::RParen, "`)` closing tuple destructuring")?;
                    if !self.eat(&TokenKind::ColonEq) {
                        self.expect(&TokenKind::Eq, "`:=` or `=` in tuple destructuring")?;
                    }
                    let init = Box::new(self.parse_expr()?);
                    return Ok(Stmt::TupleLet {
                        names,
                        init,
                        span: start,
                    });
                }
            }
        }

        // Let binding: `ghost x := ...`, `mut x := ...`, `x := ...`, `mut x: T = ...`, `x: T = ...`,
        // plus Rust/TS-friendly `let [mut] x [: T] = ...` and `x: T := ...`
        let is_explicit_let_kw = self.is_ident_kw("let")
            && (matches!(self.peek_n(1).kind, TokenKind::Mut | TokenKind::Ghost)
                || (matches!(self.peek_n(1).kind, TokenKind::Ident(_))
                    && matches!(
                        self.peek_n(2).kind,
                        TokenKind::Eq | TokenKind::ColonEq | TokenKind::Colon
                    )));
        let is_let = is_explicit_let_kw
            || matches!(self.peek().kind, TokenKind::Mut | TokenKind::Ghost)
            || (matches!(self.peek().kind, TokenKind::Ident(_))
                && matches!(self.peek_n(1).kind, TokenKind::ColonEq | TokenKind::Colon));

        if is_let {
            let saw_let_kw = is_explicit_let_kw && self.eat_ident_kw("let");
            let is_ghost = self.eat(&TokenKind::Ghost);
            let is_mut = self.eat(&TokenKind::Mut);
            let (name, _) = self.expect_ident("variable binding")?;
            let ty = if self.eat(&TokenKind::Colon) {
                let t = self.parse_type_expr()?;
                if !self.eat(&TokenKind::Eq) {
                    self.expect(
                        &TokenKind::ColonEq,
                        "`=` after explicit binding type (use `name: Type = expr`)",
                    )?;
                }
                Some(Box::new(t))
            } else if saw_let_kw && self.eat(&TokenKind::Eq) {
                None
            } else {
                self.expect(&TokenKind::ColonEq, "`:=` in inferred binding")?;
                None
            };
            let init = Box::new(self.parse_expr()?);
            return Ok(Stmt::Let {
                is_mut,
                is_ghost,
                name,
                ty,
                init,
                span: start,
            });
        }

        // Assignment: `x = expr`, `x += expr`, `x |= expr`, `p.field = expr`, etc.
        let is_assign_tok = |k: &TokenKind| {
            matches!(
                k,
                TokenKind::Eq
                    | TokenKind::PlusEq
                    | TokenKind::MinusEq
                    | TokenKind::StarEq
                    | TokenKind::SlashEq
                    | TokenKind::AmpEq
                    | TokenKind::PipeEq
                    | TokenKind::CaretEq
                    | TokenKind::ShlEq
                    | TokenKind::ShrEq
            )
        };
        let to_assign_op = |k: TokenKind| match k {
            TokenKind::Eq => AssignOp::Assign,
            TokenKind::PlusEq => AssignOp::AddAssign,
            TokenKind::MinusEq => AssignOp::SubAssign,
            TokenKind::StarEq => AssignOp::MulAssign,
            TokenKind::SlashEq => AssignOp::DivAssign,
            TokenKind::AmpEq => AssignOp::BitAndAssign,
            TokenKind::PipeEq => AssignOp::BitOrAssign,
            TokenKind::CaretEq => AssignOp::BitXorAssign,
            TokenKind::ShlEq => AssignOp::ShlAssign,
            TokenKind::ShrEq => AssignOp::ShrAssign,
            _ => unreachable!(),
        };
        let is_simple_assign =
            matches!(self.peek().kind, TokenKind::Ident(_)) && is_assign_tok(&self.peek_n(1).kind);
        let is_field_assign = matches!(self.peek().kind, TokenKind::Ident(_))
            && matches!(self.peek_n(1).kind, TokenKind::Dot)
            && matches!(self.peek_n(2).kind, TokenKind::Ident(_))
            && is_assign_tok(&self.peek_n(3).kind);
        if is_simple_assign || is_field_assign {
            let (mut target, _) = self.expect_ident("assignment target")?;
            if is_field_assign {
                self.bump(); // `.`
                let (field, _) = self.expect_ident("assignment field")?;
                target = format!("{target}.{field}");
            }
            let op = to_assign_op(self.bump().kind);
            let value = Box::new(self.parse_expr()?);
            return Ok(Stmt::Assign {
                target,
                op,
                value,
                span: start,
            });
        }

        let expr = Box::new(self.parse_expr()?);
        if is_assign_tok(&self.peek().kind) {
            match *expr {
                Expr::Index {
                    receiver, index, ..
                } => {
                    if let Expr::Path { segments, .. } = *receiver {
                        if segments.len() == 1 {
                            let op = to_assign_op(self.bump().kind);
                            let value = Box::new(self.parse_expr()?);
                            return Ok(Stmt::IndexAssign {
                                target: segments[0].clone(),
                                index,
                                op,
                                value,
                                span: start,
                            });
                        }
                    }
                    return Err(Diagnostic::error(
                        "E0019",
                        "indexed assignment requires a simple array variable target",
                        start,
                    ));
                }
                Expr::MultiIndex {
                    receiver, indices, ..
                } => {
                    if let Expr::Path { segments, .. } = *receiver {
                        if segments.len() == 1 {
                            let op = to_assign_op(self.bump().kind);
                            let value = Box::new(self.parse_expr()?);
                            return Ok(Stmt::MultiIndexAssign {
                                target: segments[0].clone(),
                                indices,
                                op,
                                value,
                                span: start,
                            });
                        }
                    }
                    return Err(Diagnostic::error(
                        "E0019",
                        "multi-dimensional indexed assignment requires a simple variable target",
                        start,
                    ));
                }
                Expr::DynamicField {
                    receiver,
                    field_var,
                    ..
                } => {
                    if let Expr::Path { segments, .. } = *receiver {
                        if segments.len() == 1 {
                            let op = to_assign_op(self.bump().kind);
                            let value = Box::new(self.parse_expr()?);
                            return Ok(Stmt::DynamicFieldAssign {
                                target: segments[0].clone(),
                                field_var,
                                op,
                                value,
                                span: start,
                            });
                        }
                    }
                    return Err(Diagnostic::error(
                        "E0019",
                        "dynamic field assignment requires a simple struct variable target",
                        start,
                    ));
                }
                other => {
                    return Ok(Stmt::Expr {
                        span: other.span(),
                        expr: Box::new(other),
                    });
                }
            }
        }
        let span = expr.span();
        Ok(Stmt::Expr { expr, span })
    }

    fn parse_if_stmt(&mut self, start: Span) -> Result<Stmt, Diagnostic> {
        let mut arms: Vec<(Box<Expr>, Vec<Stmt>, Span)> = Vec::new();
        let mut cur_start = start;
        let final_else = loop {
            let cond = Box::new(self.parse_expr_no_struct()?);
            let then_body = self.parse_block_stmts()?;
            arms.push((cond, then_body, cur_start));
            if self.eat(&TokenKind::Else) {
                if self.eat(&TokenKind::If) {
                    cur_start = self.peek().span;
                    continue;
                } else {
                    break self.parse_block_stmts()?;
                }
            } else {
                break Vec::new();
            }
        };
        let mut else_acc = final_else;
        for (cond, then_body, arm_span) in arms.into_iter().rev() {
            else_acc = vec![Stmt::If {
                cond,
                then_body,
                else_body: else_acc,
                span: arm_span,
            }];
        }
        Ok(else_acc.pop().unwrap())
    }

    fn parse_static_if_stmt(&mut self, start: Span) -> Result<Stmt, Diagnostic> {
        let cond = Box::new(self.parse_expr_no_struct()?);
        let then_body = self.parse_block_stmts()?;
        let else_body = if self.eat(&TokenKind::Else) {
            if matches!(&self.peek().kind, TokenKind::Ident(s) if s == "static")
                && matches!(self.peek_n(1).kind, TokenKind::If)
            {
                let next_start = self.peek().span;
                self.bump();
                self.bump();
                vec![self.parse_static_if_stmt(next_start)?]
            } else if self.eat(&TokenKind::If) {
                let next_start = self.peek().span;
                vec![self.parse_static_if_stmt(next_start)?]
            } else {
                self.parse_block_stmts()?
            }
        } else {
            Vec::new()
        };
        Ok(Stmt::StaticIf {
            cond,
            then_body,
            else_body,
            span: start,
        })
    }

    fn parse_pattern(&mut self) -> Result<Pattern, Diagnostic> {
        let start = self.peek().span;
        let first = self.parse_single_pattern()?;
        if !matches!(self.peek().kind, TokenKind::Pipe) {
            return Ok(first);
        }
        let mut alts = vec![first];
        while self.eat(&TokenKind::Pipe) {
            alts.push(self.parse_single_pattern()?);
        }
        Ok(Pattern::Or(alts, start))
    }

    fn parse_signed_pattern_int(&mut self) -> Result<(i64, Span), Diagnostic> {
        let tok = self.peek().clone();
        if self.eat(&TokenKind::Minus) {
            let num = self.peek().clone();
            if let TokenKind::IntLit { value, .. } = num.kind {
                self.bump();
                return Ok((-value, tok.span));
            }
            return Err(Diagnostic::error(
                "E0002",
                "expected integer literal after `-` in pattern",
                num.span,
            ));
        }
        if let TokenKind::IntLit { value, .. } = tok.kind {
            self.bump();
            return Ok((value, tok.span));
        }
        if let TokenKind::CharLit(c) = tok.kind {
            self.bump();
            return Ok((i64::from(c), tok.span));
        }
        Err(Diagnostic::error(
            "E0002",
            "expected integer or character literal in range pattern",
            tok.span,
        ))
    }

    fn parse_single_pattern(&mut self) -> Result<Pattern, Diagnostic> {
        let tok = self.peek().clone();
        if matches!(
            tok.kind,
            TokenKind::IntLit { .. } | TokenKind::CharLit(_) | TokenKind::Minus
        ) {
            let (start_val, span) = self.parse_signed_pattern_int()?;
            if self.eat(&TokenKind::DotDotEq) {
                let (end_val, _) = self.parse_signed_pattern_int()?;
                return Ok(Pattern::Range {
                    start: start_val,
                    end: end_val,
                    inclusive: true,
                    span,
                });
            }
            if self.eat(&TokenKind::DotDot) {
                let (end_val, _) = self.parse_signed_pattern_int()?;
                return Ok(Pattern::Range {
                    start: start_val,
                    end: end_val,
                    inclusive: false,
                    span,
                });
            }
            return Ok(Pattern::IntLit(start_val, span));
        }
        match tok.kind {
            TokenKind::Shl => {
                let pstart = self.bump().span;
                let mut segments = Vec::new();
                while !matches!(self.peek().kind, TokenKind::Shr | TokenKind::Eof) {
                    let sspan = self.peek().span;
                    let kind = if matches!(
                        self.peek().kind,
                        TokenKind::IntLit { .. } | TokenKind::Minus
                    ) {
                        let (v, _) = self.parse_signed_pattern_int()?;
                        BitPatKind::Int(v)
                    } else if let TokenKind::Ident(id) = self.peek().kind.clone() {
                        self.bump();
                        if id == "_" {
                            BitPatKind::Wildcard
                        } else {
                            BitPatKind::Bind(id)
                        }
                    } else {
                        return Err(Diagnostic::error(
                            "E0018",
                            "expected integer or identifier in `<<...>>` bitstring pattern",
                            sspan,
                        ));
                    };
                    self.expect(
                        &TokenKind::Colon,
                        "`:` before bit width in `<<...>>` pattern",
                    )?;
                    let width = match self.bump().kind {
                        TokenKind::IntLit { value, .. } if value >= 0 => value as u32,
                        _ => {
                            return Err(Diagnostic::error(
                                "E0018",
                                "expected integer bit width after `:` in `<<...>>` pattern",
                                sspan,
                            ));
                        }
                    };
                    segments.push(BitPatSeg {
                        kind,
                        width,
                        span: sspan,
                    });
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                }
                let pend = self.expect(&TokenKind::Shr, "`>>` closing bitstring pattern")?;
                Ok(Pattern::BitString {
                    segments,
                    span: Span::new(pstart.start, pend.end, pstart.line, pstart.col),
                })
            }
            TokenKind::Dot => {
                self.bump();
                let (variant, _) = self.expect_ident("enum variant name after `.`")?;
                let path = vec![String::new(), variant];
                if self.eat(&TokenKind::LParen) {
                    let mut bindings = Vec::new();
                    let mut has_rest = false;
                    while !matches!(self.peek().kind, TokenKind::RParen | TokenKind::Eof) {
                        if self.eat(&TokenKind::DotDot) {
                            has_rest = true;
                        } else {
                            let (b, _) = self.expect_ident("pattern binding")?;
                            bindings.push(b);
                        }
                        if !self.eat(&TokenKind::Comma) {
                            break;
                        }
                    }
                    self.expect(&TokenKind::RParen, "`)` closing variant pattern")?;
                    Ok(Pattern::Variant {
                        path,
                        bindings,
                        has_rest,
                        span: tok.span,
                    })
                } else {
                    Ok(Pattern::Variant {
                        path,
                        bindings: Vec::new(),
                        has_rest: false,
                        span: tok.span,
                    })
                }
            }
            TokenKind::Ident(s) if s == "_" => {
                self.bump();
                Ok(Pattern::Wildcard(tok.span))
            }
            TokenKind::Ident(first) => {
                self.bump();
                let mut path = vec![first];
                while self.eat(&TokenKind::Dot) || self.eat(&TokenKind::ColonColon) {
                    let (seg, _) = self.expect_ident("variant path segment")?;
                    path.push(seg);
                }
                if self.eat(&TokenKind::LBrace) {
                    let mut bindings = Vec::new();
                    let mut has_rest = false;
                    while !matches!(self.peek().kind, TokenKind::RBrace | TokenKind::Eof) {
                        if self.eat(&TokenKind::DotDot) {
                            has_rest = true;
                        } else {
                            let (b, _) = self.expect_ident("pattern field")?;
                            bindings.push(b);
                        }
                        if !self.eat(&TokenKind::Comma) {
                            break;
                        }
                    }
                    self.expect(&TokenKind::RBrace, "`}` closing variant pattern")?;
                    Ok(Pattern::Variant {
                        path,
                        bindings,
                        has_rest,
                        span: tok.span,
                    })
                } else if self.eat(&TokenKind::LParen) {
                    let mut bindings = Vec::new();
                    let mut has_rest = false;
                    while !matches!(self.peek().kind, TokenKind::RParen | TokenKind::Eof) {
                        if self.eat(&TokenKind::DotDot) {
                            has_rest = true;
                        } else {
                            let (b, _) = self.expect_ident("pattern binding")?;
                            bindings.push(b);
                        }
                        if !self.eat(&TokenKind::Comma) {
                            break;
                        }
                    }
                    self.expect(&TokenKind::RParen, "`)` closing variant pattern")?;
                    Ok(Pattern::Variant {
                        path,
                        bindings,
                        has_rest,
                        span: tok.span,
                    })
                } else if path.len() > 1 || path[0] == "None" {
                    Ok(Pattern::Variant {
                        path,
                        bindings: Vec::new(),
                        has_rest: false,
                        span: tok.span,
                    })
                } else {
                    Ok(Pattern::Ident(path.remove(0), tok.span))
                }
            }
            other => Err(Diagnostic::error(
                "E0018",
                format!("expected match pattern, found `{other:?}`"),
                tok.span,
            )),
        }
    }

    pub fn parse_expr(&mut self) -> Result<Expr, Diagnostic> {
        self.parse_pipe_expr()
    }

    fn parse_pipe_expr(&mut self) -> Result<Expr, Diagnostic> {
        let mut lhs = self.parse_logic_or()?;
        while self.eat(&TokenKind::PipeGt) {
            let rhs = self.parse_logic_or()?;
            let span = Span::new(
                lhs.span().start,
                rhs.span().end,
                lhs.span().line,
                lhs.span().col,
            );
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
            let span = Span::new(
                lhs.span().start,
                rhs.span().end,
                lhs.span().line,
                lhs.span().col,
            );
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
        let mut lhs = self.parse_cmp_expr()?;
        while self.eat(&TokenKind::AmpAmp) {
            let rhs = self.parse_cmp_expr()?;
            let span = Span::new(
                lhs.span().start,
                rhs.span().end,
                lhs.span().line,
                lhs.span().col,
            );
            lhs = Expr::Binary {
                op: BinOp::And,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
                span,
            };
        }
        Ok(lhs)
    }

    fn parse_cmp_expr(&mut self) -> Result<Expr, Diagnostic> {
        let lhs = self.parse_bitor_expr()?;

        // Membership & range membership: `x in set`, `x !in set`, `x in lo..hi`, `x in lo..=hi`, `x !in lo..=hi`
        let in_mode = if matches!(self.peek().kind, TokenKind::In) {
            self.bump();
            Some(false)
        } else if matches!(self.peek().kind, TokenKind::Bang)
            && matches!(self.peek_n(1).kind, TokenKind::In)
        {
            self.bump();
            self.bump();
            Some(true)
        } else {
            None
        };
        if let Some(is_neg) = in_mode {
            let rhs_first = self.parse_bitor_expr()?;
            let range_tail = if self.eat(&TokenKind::DotDotEq) {
                Some((true, self.parse_bitor_expr()?))
            } else if self.eat(&TokenKind::DotDot) {
                Some((false, self.parse_bitor_expr()?))
            } else {
                None
            };
            let base_expr = if let Some((inclusive, rhs_hi)) = range_tail {
                let span = Span::new(
                    lhs.span().start,
                    rhs_hi.span().end,
                    lhs.span().line,
                    lhs.span().col,
                );
                let hi_op = if inclusive { BinOp::LtEq } else { BinOp::Lt };
                if is_pure_duplicable_expr(&lhs) {
                    let ge = Expr::Binary {
                        op: BinOp::GtEq,
                        lhs: Box::new(lhs.clone()),
                        rhs: Box::new(rhs_first),
                        span,
                    };
                    let upper = Expr::Binary {
                        op: hi_op,
                        lhs: Box::new(lhs),
                        rhs: Box::new(rhs_hi),
                        span,
                    };
                    Expr::Binary {
                        op: BinOp::And,
                        lhs: Box::new(ge),
                        rhs: Box::new(upper),
                        span,
                    }
                } else {
                    let tmp = format!("__in_tmp_{}", span.start);
                    let tmp_path = Expr::Path {
                        segments: vec![tmp.clone()],
                        span,
                    };
                    let ge = Expr::Binary {
                        op: BinOp::GtEq,
                        lhs: Box::new(tmp_path.clone()),
                        rhs: Box::new(rhs_first),
                        span,
                    };
                    let upper = Expr::Binary {
                        op: hi_op,
                        lhs: Box::new(tmp_path),
                        rhs: Box::new(rhs_hi),
                        span,
                    };
                    let conj = Expr::Binary {
                        op: BinOp::And,
                        lhs: Box::new(ge),
                        rhs: Box::new(upper),
                        span,
                    };
                    Expr::Block {
                        stmts: vec![
                            Stmt::Let {
                                is_mut: false,
                                is_ghost: false,
                                name: tmp,
                                ty: None,
                                init: Box::new(lhs),
                                span,
                            },
                            Stmt::Expr {
                                expr: Box::new(conj),
                                span,
                            },
                        ],
                        span,
                    }
                }
            } else {
                let span = Span::new(
                    lhs.span().start,
                    rhs_first.span().end,
                    lhs.span().line,
                    lhs.span().col,
                );
                Expr::Binary {
                    op: BinOp::In,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs_first),
                    span,
                }
            };
            return Ok(if is_neg {
                let span = base_expr.span();
                Expr::UnaryNot {
                    inner: Box::new(base_expr),
                    span,
                }
            } else {
                base_expr
            });
        }

        // Relational & chained comparisons: `a < b`, `0 <= idx < n`, `lo <= x == y <= hi`
        let next_rel_op = |k: &TokenKind| match k {
            TokenKind::EqEq => Some(BinOp::Eq),
            TokenKind::NotEq => Some(BinOp::NotEq),
            TokenKind::Lt => Some(BinOp::Lt),
            TokenKind::LtEq => Some(BinOp::LtEq),
            TokenKind::Gt => Some(BinOp::Gt),
            TokenKind::GtEq => Some(BinOp::GtEq),
            _ => None,
        };
        let Some(first_op) = next_rel_op(&self.peek().kind) else {
            return Ok(lhs);
        };
        self.bump();
        let first_rhs = self.parse_bitor_expr()?;
        if next_rel_op(&self.peek().kind).is_none() {
            let span = Span::new(
                lhs.span().start,
                first_rhs.span().end,
                lhs.span().line,
                lhs.span().col,
            );
            return Ok(Expr::Binary {
                op: first_op,
                lhs: Box::new(lhs),
                rhs: Box::new(first_rhs),
                span,
            });
        }

        let mut operands = vec![lhs, first_rhs];
        let mut ops = vec![first_op];
        while let Some(op) = next_rel_op(&self.peek().kind) {
            self.bump();
            operands.push(self.parse_bitor_expr()?);
            ops.push(op);
        }
        let full_span = Span::new(
            operands[0].span().start,
            operands.last().unwrap().span().end,
            operands[0].span().line,
            operands[0].span().col,
        );
        let mut temp_lets = Vec::new();
        for idx in 1..(operands.len() - 1) {
            if !is_pure_duplicable_expr(&operands[idx]) {
                let esp = operands[idx].span();
                let tname = format!("__cmp_tmp_{}_{idx}", esp.start);
                let orig = std::mem::replace(
                    &mut operands[idx],
                    Expr::Path {
                        segments: vec![tname.clone()],
                        span: esp,
                    },
                );
                temp_lets.push(Stmt::Let {
                    is_mut: false,
                    is_ghost: false,
                    name: tname,
                    ty: None,
                    init: Box::new(orig),
                    span: esp,
                });
            }
        }
        let mut acc: Option<Expr> = None;
        for (i, &op) in ops.iter().enumerate() {
            let pair_span = Span::new(
                operands[i].span().start,
                operands[i + 1].span().end,
                operands[i].span().line,
                operands[i].span().col,
            );
            let cmp = Expr::Binary {
                op,
                lhs: Box::new(operands[i].clone()),
                rhs: Box::new(operands[i + 1].clone()),
                span: pair_span,
            };
            acc = Some(match acc {
                None => cmp,
                Some(prev) => Expr::Binary {
                    op: BinOp::And,
                    lhs: Box::new(prev),
                    rhs: Box::new(cmp),
                    span: full_span,
                },
            });
        }
        let conj = acc.unwrap();
        if temp_lets.is_empty() {
            Ok(conj)
        } else {
            temp_lets.push(Stmt::Expr {
                expr: Box::new(conj),
                span: full_span,
            });
            Ok(Expr::Block {
                stmts: temp_lets,
                span: full_span,
            })
        }
    }

    fn parse_bitor_expr(&mut self) -> Result<Expr, Diagnostic> {
        let mut lhs = self.parse_bitxor_expr()?;
        while self.eat(&TokenKind::Pipe) {
            let rhs = self.parse_bitxor_expr()?;
            let span = Span::new(
                lhs.span().start,
                rhs.span().end,
                lhs.span().line,
                lhs.span().col,
            );
            lhs = Expr::Binary {
                op: BinOp::BitOr,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
                span,
            };
        }
        Ok(lhs)
    }

    fn parse_bitxor_expr(&mut self) -> Result<Expr, Diagnostic> {
        let mut lhs = self.parse_bitand_expr()?;
        while self.eat(&TokenKind::Caret) {
            let rhs = self.parse_bitand_expr()?;
            let span = Span::new(
                lhs.span().start,
                rhs.span().end,
                lhs.span().line,
                lhs.span().col,
            );
            lhs = Expr::Binary {
                op: BinOp::BitXor,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
                span,
            };
        }
        Ok(lhs)
    }

    fn parse_bitand_expr(&mut self) -> Result<Expr, Diagnostic> {
        let mut lhs = self.parse_shift_expr()?;
        while self.eat(&TokenKind::Amp) {
            let rhs = self.parse_shift_expr()?;
            let span = Span::new(
                lhs.span().start,
                rhs.span().end,
                lhs.span().line,
                lhs.span().col,
            );
            lhs = Expr::Binary {
                op: BinOp::BitAnd,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
                span,
            };
        }
        Ok(lhs)
    }

    fn parse_shift_expr(&mut self) -> Result<Expr, Diagnostic> {
        let mut lhs = self.parse_add_expr()?;
        loop {
            let op = match self.peek().kind {
                TokenKind::Shl => {
                    if self.pos > 0
                        && self.peek().span.line != self.tokens[self.pos - 1].span.line
                        && matches!(self.peek_n(2).kind, TokenKind::Colon)
                    {
                        break;
                    }
                    BinOp::Shl
                }
                TokenKind::Shr => BinOp::Shr,
                _ => break,
            };
            self.bump();
            let rhs = self.parse_add_expr()?;
            let span = Span::new(
                lhs.span().start,
                rhs.span().end,
                lhs.span().line,
                lhs.span().col,
            );
            lhs = Expr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
                span,
            };
        }
        Ok(lhs)
    }

    fn parse_add_expr(&mut self) -> Result<Expr, Diagnostic> {
        let mut lhs = self.parse_mul_expr()?;
        loop {
            let op = match self.peek().kind {
                TokenKind::Plus => BinOp::Add,
                TokenKind::Minus => BinOp::Sub,
                TokenKind::PlusPercent => BinOp::WrapAdd,
                TokenKind::MinusPercent => BinOp::WrapSub,
                TokenKind::PlusPipe => BinOp::SatAdd,
                TokenKind::MinusPipe => BinOp::SatSub,
                TokenKind::DotPlus => BinOp::DotAdd,
                TokenKind::DotMinus => BinOp::DotSub,
                _ => break,
            };
            self.bump();
            let rhs = self.parse_mul_expr()?;
            let span = Span::new(
                lhs.span().start,
                rhs.span().end,
                lhs.span().line,
                lhs.span().col,
            );
            lhs = Expr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
                span,
            };
        }
        Ok(lhs)
    }

    fn parse_mul_expr(&mut self) -> Result<Expr, Diagnostic> {
        let mut lhs = self.parse_unary_expr()?;
        loop {
            let op = match self.peek().kind {
                TokenKind::Star => BinOp::Mul,
                TokenKind::StarPercent => BinOp::WrapMul,
                TokenKind::StarPipe => BinOp::SatMul,
                TokenKind::Slash => BinOp::Div,
                TokenKind::DotStar => BinOp::DotMul,
                TokenKind::DotSlash => BinOp::DotDiv,
                TokenKind::Percent => BinOp::Rem,
                _ => break,
            };
            self.bump();
            let rhs = self.parse_unary_expr()?;
            let span = Span::new(
                lhs.span().start,
                rhs.span().end,
                lhs.span().line,
                lhs.span().col,
            );
            lhs = Expr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
                span,
            };
        }
        Ok(lhs)
    }

    fn parse_unary_expr(&mut self) -> Result<Expr, Diagnostic> {
        if self.eat(&TokenKind::Minus) {
            let inner = self.parse_unary_expr()?;
            let s = inner.span();
            return Ok(Expr::UnaryNeg {
                inner: Box::new(inner),
                span: s,
            });
        }
        if self.eat(&TokenKind::Bang) {
            let inner = self.parse_unary_expr()?;
            let s = inner.span();
            return Ok(Expr::UnaryNot {
                inner: Box::new(inner),
                span: s,
            });
        }
        if self.eat(&TokenKind::Tilde) {
            let inner = self.parse_unary_expr()?;
            let s = inner.span();
            return Ok(Expr::Binary {
                op: BinOp::BitXor,
                lhs: Box::new(inner),
                rhs: Box::new(Expr::IntLit {
                    value: -1,
                    unit: None,
                    span: s,
                }),
                span: s,
            });
        }
        self.parse_postfix_expr()
    }

    fn parse_postfix_expr(&mut self) -> Result<Expr, Diagnostic> {
        let mut expr = self.parse_primary_expr()?;
        loop {
            match &self.peek().kind {
                TokenKind::Question => {
                    let qspan = self.bump().span;
                    let s = expr.span();
                    expr = Expr::Try {
                        inner: Box::new(expr),
                        span: Span::new(s.start, qspan.end, s.line, s.col),
                    };
                }
                TokenKind::Ident(s)
                    if s == "or" && matches!(self.peek_n(1).kind, TokenKind::LBrace) =>
                {
                    self.bump();
                    let fallback = self.parse_block_stmts()?;
                    let end = self.tokens[self.pos.saturating_sub(1)].span;
                    let start = expr.span();
                    expr = Expr::OrElse {
                        expr: Box::new(expr),
                        fallback,
                        span: Span::new(start.start, end.end, start.line, start.col),
                    };
                }
                // Generic call `Fixed[32, 16](...)`, `Simd[i64, 4].splat(7)`, generic struct literal `Valve[Closed] { ... }`,
                // range slice `arr[lo..hi]` / `arr[lo..=hi]`, multi-index `grid[r, c]`, or 1D index `arr[i]`
                TokenKind::LBracket
                    if self.pos > 0
                        && self.peek().span.line == self.tokens[self.pos - 1].span.line =>
                {
                    let mut handled_generic = false;
                    if let Expr::Path { segments, span } = &expr {
                        let saved = self.pos;
                        self.bump(); // `[`
                        let mut targs = Vec::new();
                        let mut ok_targs = true;
                        while !matches!(self.peek().kind, TokenKind::RBracket | TokenKind::Eof) {
                            match self.parse_type_arg() {
                                Ok(ta) => targs.push(ta),
                                Err(_) => {
                                    ok_targs = false;
                                    break;
                                }
                            }
                            if !self.eat(&TokenKind::Comma) {
                                break;
                            }
                        }
                        if ok_targs && !targs.is_empty() && self.eat(&TokenKind::RBracket) {
                            if self.eat(&TokenKind::LParen) {
                                let args = self.parse_call_args()?;
                                let rspan = self.expect(&TokenKind::RParen, "`)`")?;
                                let s = *span;
                                expr = Expr::Call {
                                    callee: Box::new(expr),
                                    type_args: targs,
                                    args,
                                    span: Span::new(s.start, rspan.end, s.line, s.col),
                                };
                                handled_generic = true;
                            } else if !self.no_struct_lit
                                && path_looks_like_type(segments)
                                && matches!(self.peek().kind, TokenKind::LBrace)
                            {
                                let segs = segments.clone();
                                let s = *span;
                                let mut init = self.parse_struct_init(segs, s)?;
                                if let Expr::StructInit { type_args, .. } = &mut init {
                                    *type_args = targs;
                                }
                                expr = init;
                                handled_generic = true;
                            } else if path_looks_like_type(segments)
                                && matches!(
                                    self.peek().kind,
                                    TokenKind::Dot | TokenKind::ColonColon
                                )
                                && matches!(self.peek_n(1).kind, TokenKind::Ident(_))
                                && matches!(self.peek_n(2).kind, TokenKind::LParen)
                            {
                                self.bump(); // `.`
                                let (mname, _) = self.expect_ident("static method name")?;
                                self.bump(); // `(`
                                let args = self.parse_call_args()?;
                                let rspan = self.expect(&TokenKind::RParen, "`)`")?;
                                let mut segs = segments.clone();
                                segs.push(mname);
                                let s = *span;
                                expr = Expr::Call {
                                    callee: Box::new(Expr::Path {
                                        segments: segs,
                                        span: s,
                                    }),
                                    type_args: targs,
                                    args,
                                    span: Span::new(s.start, rspan.end, s.line, s.col),
                                };
                                handled_generic = true;
                            }
                        }
                        if !handled_generic {
                            self.pos = saved;
                        }
                    }
                    if !handled_generic {
                        let lb_span = self.bump().span; // `[`
                        let s = expr.span();
                        // Support `arr[..hi]` and `arr[..=hi]` with omitted `0` start
                        if matches!(self.peek().kind, TokenKind::DotDot | TokenKind::DotDotEq) {
                            let inclusive = self.eat(&TokenKind::DotDotEq);
                            if !inclusive {
                                self.bump(); // `..`
                            }
                            let end_expr =
                                if !inclusive && matches!(self.peek().kind, TokenKind::RBracket) {
                                    Expr::IndexDollar { span: lb_span }
                                } else {
                                    self.parse_expr()?
                                };
                            let rspan = self.expect(&TokenKind::RBracket, "`]` closing slice")?;
                            expr = Expr::Slice {
                                receiver: Box::new(expr),
                                start: Box::new(Expr::IntLit {
                                    value: 0,
                                    unit: None,
                                    span: lb_span,
                                }),
                                end: Box::new(end_expr),
                                inclusive,
                                span: Span::new(s.start, rspan.end, s.line, s.col),
                            };
                        } else {
                            let first_idx = self.parse_expr()?;
                            if matches!(self.peek().kind, TokenKind::DotDot | TokenKind::DotDotEq) {
                                let inclusive = self.eat(&TokenKind::DotDotEq);
                                if !inclusive {
                                    self.bump(); // `..`
                                }
                                let end_expr = if !inclusive
                                    && matches!(self.peek().kind, TokenKind::RBracket)
                                {
                                    Expr::IndexDollar { span: lb_span }
                                } else {
                                    self.parse_expr()?
                                };
                                let rspan =
                                    self.expect(&TokenKind::RBracket, "`]` closing slice")?;
                                expr = Expr::Slice {
                                    receiver: Box::new(expr),
                                    start: Box::new(first_idx),
                                    end: Box::new(end_expr),
                                    inclusive,
                                    span: Span::new(s.start, rspan.end, s.line, s.col),
                                };
                            } else if self.eat(&TokenKind::Comma) {
                                let mut indices = vec![first_idx];
                                while !matches!(
                                    self.peek().kind,
                                    TokenKind::RBracket | TokenKind::Eof
                                ) {
                                    indices.push(self.parse_expr()?);
                                    if !self.eat(&TokenKind::Comma) {
                                        break;
                                    }
                                }
                                let rspan =
                                    self.expect(&TokenKind::RBracket, "`]` closing multi-index")?;
                                expr = Expr::MultiIndex {
                                    receiver: Box::new(expr),
                                    indices,
                                    span: Span::new(s.start, rspan.end, s.line, s.col),
                                };
                            } else {
                                let rspan =
                                    self.expect(&TokenKind::RBracket, "`]` closing index")?;
                                expr = Expr::Index {
                                    receiver: Box::new(expr),
                                    index: Box::new(first_idx),
                                    span: Span::new(s.start, rspan.end, s.line, s.col),
                                };
                            }
                        }
                    }
                }
                TokenKind::LParen
                    if self.pos > 0
                        && self.peek().span.line == self.tokens[self.pos - 1].span.line =>
                {
                    self.bump();
                    let args = self.parse_call_args()?;
                    let rspan = self.expect(&TokenKind::RParen, "`)` closing call")?;
                    let s = expr.span();
                    expr = Expr::Call {
                        callee: Box::new(expr),
                        type_args: Vec::new(),
                        args,
                        span: Span::new(s.start, rspan.end, s.line, s.col),
                    };
                }
                TokenKind::Dot | TokenKind::ColonColon => {
                    let is_colon_colon = matches!(self.peek().kind, TokenKind::ColonColon);
                    self.bump();
                    // Struct reflection dynamic field projection: `pkt.(f)` inside `static for f in fields_of(T)`
                    if !is_colon_colon
                        && matches!(self.peek().kind, TokenKind::LParen)
                        && matches!(self.peek_n(1).kind, TokenKind::Ident(_))
                        && matches!(self.peek_n(2).kind, TokenKind::RParen)
                    {
                        self.bump(); // `(`
                        let (fvar, _) = self.expect_ident("reflection field variable")?;
                        let rspan = self.expect(&TokenKind::RParen, "`)` closing `.(field)`")?;
                        let s = expr.span();
                        expr = Expr::DynamicField {
                            receiver: Box::new(expr),
                            field_var: fvar,
                            span: Span::new(s.start, rspan.end, s.line, s.col),
                        };
                        continue;
                    }
                    if !is_colon_colon {
                        if let TokenKind::IntLit { value, unit: None } = self.peek().kind.clone() {
                            let mspan = self.bump().span;
                            let s = expr.span();
                            expr = Expr::FieldAccess {
                                receiver: Box::new(expr),
                                field: value.to_string(),
                                span: Span::new(s.start, mspan.end, s.line, s.col),
                            };
                            continue;
                        }
                    }
                    let (member, mspan) = self.expect_ident("field or method name")?;
                    if self.eat(&TokenKind::LParen) {
                        let args = self.parse_call_args()?;
                        let rspan = self.expect(&TokenKind::RParen, "`)` closing method call")?;
                        let s = expr.span();
                        // Support module-qualified `std::math::clamp_i64(...)` calls seamlessly
                        if is_colon_colon
                            && matches!(&expr, Expr::Path { segments, .. } if segments.first().is_some_and(|h| h == "std"))
                        {
                            expr = Expr::Call {
                                callee: Box::new(Expr::Path {
                                    segments: vec![member],
                                    span: mspan,
                                }),
                                type_args: Vec::new(),
                                args,
                                span: Span::new(s.start, rspan.end, s.line, s.col),
                            };
                        } else {
                            expr = Expr::MethodCall {
                                receiver: Box::new(expr),
                                method: member,
                                args,
                                span: Span::new(s.start, rspan.end, s.line, s.col),
                            };
                        }
                    } else if let Expr::Path { mut segments, span } = expr {
                        segments.push(member);
                        let full_span = Span::new(span.start, mspan.end, span.line, span.col);
                        if !self.no_struct_lit
                            && matches!(self.peek().kind, TokenKind::LBrace)
                            && path_looks_like_type(&segments)
                        {
                            expr = self.parse_struct_init(segments, full_span)?;
                        } else {
                            expr = Expr::Path {
                                segments,
                                span: full_span,
                            };
                        }
                    } else {
                        let s = expr.span();
                        expr = Expr::FieldAccess {
                            receiver: Box::new(expr),
                            field: member,
                            span: Span::new(s.start, mspan.end, s.line, s.col),
                        };
                    }
                }
                _ => break,
            }
        }
        if self.in_contract {
            let can_juxtapose = matches!(
                self.peek().kind,
                TokenKind::Ident(_)
                    | TokenKind::IntLit { .. }
                    | TokenKind::LParen
                    | TokenKind::LBracket
            );
            if can_juxtapose {
                if let Expr::Path { segments, span } = &expr {
                    let joined = segments.join(".");
                    if joined == "length" {
                        let arg = self.parse_postfix_expr()?;
                        let aspan = arg.span();
                        return Ok(Expr::Call {
                            callee: Box::new(Expr::Path {
                                segments: vec!["len".to_string()],
                                span: *span,
                            }),
                            type_args: Vec::new(),
                            args: vec![CallArg {
                                label: None,
                                mode: ArgMode::Let,
                                expr: arg,
                                span: aspan,
                            }],
                            span: Span::new(span.start, aspan.end, span.line, span.col),
                        });
                    }
                    if matches!(joined.as_str(), "specs.IsAt" | "specs.is_at") {
                        let a0 = self.parse_postfix_expr()?;
                        let a1 = self.parse_postfix_expr()?;
                        let a2 = self.parse_postfix_expr()?;
                        let s0 = a0.span();
                        let s1 = a1.span();
                        let s2 = a2.span();
                        return Ok(Expr::Call {
                            callee: Box::new(Expr::Path {
                                segments: vec!["is_at".to_string()],
                                span: *span,
                            }),
                            type_args: Vec::new(),
                            args: vec![
                                CallArg {
                                    label: None,
                                    mode: ArgMode::Let,
                                    expr: a0,
                                    span: s0,
                                },
                                CallArg {
                                    label: None,
                                    mode: ArgMode::Let,
                                    expr: a1,
                                    span: s1,
                                },
                                CallArg {
                                    label: None,
                                    mode: ArgMode::Let,
                                    expr: a2,
                                    span: s2,
                                },
                            ],
                            span: Span::new(span.start, s2.end, span.line, span.col),
                        });
                    }
                }
            }
        }
        Ok(expr)
    }

    fn parse_call_args(&mut self) -> Result<Vec<CallArg>, Diagnostic> {
        let mut args = Vec::new();
        while !matches!(self.peek().kind, TokenKind::RParen | TokenKind::Eof) {
            let astart = self.peek().span;
            let label = if matches!(self.peek().kind, TokenKind::Ident(_))
                && matches!(self.peek_n(1).kind, TokenKind::Colon)
            {
                let (l, _) = self.expect_ident("argument label")?;
                self.bump();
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
            let aend = expr.span();
            args.push(CallArg {
                label,
                mode,
                expr,
                span: Span::new(astart.start, aend.end, astart.line, astart.col),
            });
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        Ok(args)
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
            TokenKind::CharLit(value) => {
                self.bump();
                Ok(Expr::CharLit {
                    value,
                    span: tok.span,
                })
            }
            TokenKind::ImagFloatLit(im) => {
                self.bump();
                let sp = tok.span;
                Ok(Expr::Call {
                    callee: Box::new(Expr::Path {
                        segments: vec!["Complex".to_string()],
                        span: sp,
                    }),
                    type_args: vec![TypeArg::Type(Box::new(TypeExpr {
                        is_linear: false,
                        is_dyn: false,
                        name: "f64".to_string(),
                        args: Vec::new(),
                        refinement: None,
                        span: sp,
                    }))],
                    args: vec![
                        CallArg {
                            label: None,
                            mode: ArgMode::Let,
                            expr: Expr::FloatLit {
                                value: 0.0,
                                unit: None,
                                span: sp,
                            },
                            span: sp,
                        },
                        CallArg {
                            label: None,
                            mode: ArgMode::Let,
                            expr: Expr::FloatLit {
                                value: im,
                                unit: None,
                                span: sp,
                            },
                            span: sp,
                        },
                    ],
                    span: sp,
                })
            }
            TokenKind::ImagIntLit(im) => {
                self.bump();
                let sp = tok.span;
                Ok(Expr::Call {
                    callee: Box::new(Expr::Path {
                        segments: vec!["Complex".to_string()],
                        span: sp,
                    }),
                    type_args: vec![TypeArg::Type(Box::new(TypeExpr {
                        is_linear: false,
                        is_dyn: false,
                        name: "i64".to_string(),
                        args: Vec::new(),
                        refinement: None,
                        span: sp,
                    }))],
                    args: vec![
                        CallArg {
                            label: None,
                            mode: ArgMode::Let,
                            expr: Expr::IntLit {
                                value: 0,
                                unit: None,
                                span: sp,
                            },
                            span: sp,
                        },
                        CallArg {
                            label: None,
                            mode: ArgMode::Let,
                            expr: Expr::IntLit {
                                value: im,
                                unit: None,
                                span: sp,
                            },
                            span: sp,
                        },
                    ],
                    span: sp,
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
            TokenKind::Question => {
                // Typed expression hole (`?`, `?goal_name`, or `???`) for sketch-first agent coding -> desugars to `todo(...)`
                let qstart = self.bump().span;
                let mut qend = qstart;
                let mut label: Option<String> = None;
                if matches!(self.peek().kind, TokenKind::Question)
                    && self.peek().span.start == qend.end
                {
                    qend = self.bump().span;
                    if matches!(self.peek().kind, TokenKind::Question)
                        && self.peek().span.start == qend.end
                    {
                        qend = self.bump().span;
                    }
                } else if let TokenKind::Ident(lbl) = self.peek().kind.clone() {
                    if self.peek().span.start == qend.end {
                        qend = self.bump().span;
                        label = Some(lbl);
                    }
                }
                let full_span = Span::new(qstart.start, qend.end, qstart.line, qstart.col);
                let args = match label {
                    Some(lbl) => vec![CallArg {
                        label: None,
                        mode: ArgMode::Let,
                        expr: Expr::StringLit {
                            prefix: None,
                            value: lbl,
                            span: full_span,
                        },
                        span: full_span,
                    }],
                    None => Vec::new(),
                };
                Ok(Expr::Call {
                    callee: Box::new(Expr::Path {
                        segments: vec!["todo".to_string()],
                        span: full_span,
                    }),
                    type_args: Vec::new(),
                    args,
                    span: full_span,
                })
            }
            TokenKind::Dollar => {
                let sp = self.bump().span;
                Ok(Expr::IndexDollar { span: sp })
            }
            TokenKind::At => {
                let start = self.bump().span;
                let (dname, dspan) = self.expect_ident("compile-time directive")?;
                if dname == "embed_file" {
                    self.expect(&TokenKind::LParen, "`(` after `@embed_file`")?;
                    let path = match self.peek().kind.clone() {
                        TokenKind::StringLit { value: s, .. } => {
                            self.bump();
                            s
                        }
                        _ => {
                            return Err(Diagnostic::error(
                                "E0002",
                                "expected string literal path in `@embed_file(\"...\")`",
                                self.peek().span,
                            ));
                        }
                    };
                    let end = self.expect(&TokenKind::RParen, "`)` closing `@embed_file`")?;
                    Ok(Expr::EmbedFile {
                        path,
                        span: Span::new(start.start, end.end, start.line, start.col),
                    })
                } else {
                    Err(Diagnostic::error(
                        "E0002",
                        format!("unknown expression directive `@{dname}`"),
                        dspan,
                    ))
                }
            }
            TokenKind::Shl => {
                let start = self.bump().span;
                let mut segments = Vec::new();
                while !matches!(self.peek().kind, TokenKind::Shr | TokenKind::Eof) {
                    let val_expr = self.parse_bitor_expr()?;
                    let sspan = val_expr.span();
                    self.expect(
                        &TokenKind::Colon,
                        "`:` before bit width in `<<...>>` expression",
                    )?;
                    let width = match self.bump().kind {
                        TokenKind::IntLit { value, .. } if value >= 0 => value as u32,
                        _ => {
                            return Err(Diagnostic::error(
                                "E0017",
                                "expected integer bit width after `:` in `<<...>>` bitstring pack",
                                sspan,
                            ));
                        }
                    };
                    segments.push((val_expr, width, sspan));
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                }
                let end = self.expect(&TokenKind::Shr, "`>>` closing bitstring expression")?;
                Ok(Expr::BitPack {
                    segments,
                    span: Span::new(start.start, end.end, start.line, start.col),
                })
            }
            TokenKind::LBracket => {
                let start = self.bump().span;
                let is_enum_keyed = (matches!(self.peek().kind, TokenKind::Dot)
                    && matches!(self.peek_n(1).kind, TokenKind::Ident(_))
                    && matches!(self.peek_n(2).kind, TokenKind::Colon))
                    || (matches!(self.peek().kind, TokenKind::Ident(_))
                        && matches!(self.peek_n(1).kind, TokenKind::Dot)
                        && matches!(self.peek_n(2).kind, TokenKind::Ident(_))
                        && matches!(self.peek_n(3).kind, TokenKind::Colon));
                if is_enum_keyed {
                    let mut entries = Vec::new();
                    while !matches!(self.peek().kind, TokenKind::RBracket | TokenKind::Eof) {
                        let espan = self.peek().span;
                        let key_path = if self.eat(&TokenKind::Dot) {
                            let (v, _) = self.expect_ident("enum variant in enum-indexed array")?;
                            vec![v]
                        } else {
                            let (en, _) = self.expect_ident("enum name in enum-indexed array")?;
                            self.expect(&TokenKind::Dot, "`.` in enum variant key")?;
                            let (v, _) = self.expect_ident("enum variant in enum-indexed array")?;
                            vec![en, v]
                        };
                        self.expect(
                            &TokenKind::Colon,
                            "`:` after variant key in enum-indexed array",
                        )?;
                        let val = self.parse_expr()?;
                        entries.push((key_path, val, espan));
                        if !self.eat(&TokenKind::Comma) {
                            break;
                        }
                    }
                    let end =
                        self.expect(&TokenKind::RBracket, "`]` closing enum-indexed array")?;
                    return Ok(Expr::EnumArrayLit {
                        entries,
                        span: Span::new(start.start, end.end, start.line, start.col),
                    });
                }
                let mut elements = Vec::new();
                while !matches!(self.peek().kind, TokenKind::RBracket | TokenKind::Eof) {
                    elements.push(self.parse_expr()?);
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                }
                let end = self.expect(&TokenKind::RBracket, "`]` closing array literal")?;
                Ok(Expr::ArrayLit {
                    elements,
                    span: Span::new(start.start, end.end, start.line, start.col),
                })
            }
            TokenKind::If => {
                let start = self.bump().span;
                let cond = self.parse_expr_no_struct()?;
                self.expect(&TokenKind::LBrace, "`{` in if expression")?;
                let then_expr = self.parse_expr()?;
                self.expect(&TokenKind::RBrace, "`}` in if expression")?;
                self.expect(&TokenKind::Else, "`else` in if expression")?;
                self.expect(&TokenKind::LBrace, "`{` in else branch")?;
                let else_expr = self.parse_expr()?;
                let end = self.expect(&TokenKind::RBrace, "`}` in else branch")?;
                Ok(Expr::IfExpr {
                    cond: Box::new(cond),
                    then_expr: Box::new(then_expr),
                    else_expr: Box::new(else_expr),
                    span: Span::new(start.start, end.end, start.line, start.col),
                })
            }
            TokenKind::Match => {
                let start = self.bump().span;
                let scrutinee = Box::new(self.parse_expr_no_struct()?);
                self.expect(&TokenKind::LBrace, "`{` in match expression")?;
                let mut arms = Vec::new();
                while !matches!(self.peek().kind, TokenKind::RBrace | TokenKind::Eof) {
                    let astart = self.peek().span;
                    let pattern = self.parse_pattern()?;
                    let guard = if self.eat(&TokenKind::If) {
                        Some(Box::new(self.parse_expr_no_struct()?))
                    } else {
                        None
                    };
                    self.expect(&TokenKind::FatArrow, "`=>` in match arm")?;
                    let body = if matches!(self.peek().kind, TokenKind::LBrace) {
                        self.parse_block_stmts()?
                    } else {
                        let e = self.parse_expr()?;
                        let es = e.span();
                        vec![Stmt::Expr {
                            expr: Box::new(e),
                            span: es,
                        }]
                    };
                    self.eat(&TokenKind::Comma);
                    arms.push(MatchArm {
                        pattern,
                        guard,
                        body,
                        span: astart,
                    });
                }
                let end = self.expect(&TokenKind::RBrace, "`}` closing match expression")?;
                Ok(Expr::MatchExpr {
                    scrutinee,
                    arms,
                    span: Span::new(start.start, end.end, start.line, start.col),
                })
            }
            TokenKind::Handle => {
                let start = self.bump().span;
                let expr = self.parse_expr()?;
                self.expect(&TokenKind::With, "`with` in handle expression")?;
                if matches!(self.peek().kind, TokenKind::LBrace) {
                    self.bump();
                    let mut arms = Vec::new();
                    while !matches!(self.peek().kind, TokenKind::RBrace | TokenKind::Eof) {
                        let arm_start =
                            self.expect(&TokenKind::Bang, "`!` before effect name in handle arm")?;
                        let (effect, _) = self.expect_ident("effect name in handle arm")?;
                        let op = if matches!(self.peek().kind, TokenKind::Dot) {
                            self.bump();
                            let (op_name, _) = self.expect_ident("effect operation name")?;
                            Some(op_name)
                        } else {
                            None
                        };
                        let mut params = Vec::new();
                        if matches!(self.peek().kind, TokenKind::LParen) {
                            self.bump();
                            while !matches!(self.peek().kind, TokenKind::RParen | TokenKind::Eof) {
                                let (p, _) = self.expect_ident("handle arm parameter")?;
                                params.push(p);
                                if matches!(self.peek().kind, TokenKind::Comma) {
                                    self.bump();
                                } else {
                                    break;
                                }
                            }
                            self.expect(&TokenKind::RParen, "`)` after handle arm parameters")?;
                        }
                        self.expect(&TokenKind::FatArrow, "`=>` in handle arm")?;
                        let body = self.parse_expr()?;
                        let arm_end = body.span();
                        arms.push(EffectArm {
                            effect,
                            op,
                            params,
                            body,
                            span: Span::new(
                                arm_start.start,
                                arm_end.end,
                                arm_start.line,
                                arm_start.col,
                            ),
                        });
                        if matches!(self.peek().kind, TokenKind::Comma) {
                            self.bump();
                        }
                    }
                    let end = self.expect(&TokenKind::RBrace, "`}` after handle arms")?;
                    Ok(Expr::Handle {
                        expr: Box::new(expr),
                        arms,
                        handler: None,
                        span: Span::new(start.start, end.end, start.line, start.col),
                    })
                } else {
                    let handler = self.parse_expr()?;
                    let end = handler.span();
                    Ok(Expr::Handle {
                        expr: Box::new(expr),
                        arms: Vec::new(),
                        handler: Some(Box::new(handler)),
                        span: Span::new(start.start, end.end, start.line, start.col),
                    })
                }
            }
            TokenKind::Ident(s)
                if s == "comptime" && matches!(self.peek_n(1).kind, TokenKind::LBrace) =>
            {
                self.bump(); // `comptime`
                self.bump(); // `{`
                let inner = self.parse_expr()?;
                self.expect(&TokenKind::RBrace, "`}` closing `comptime` block")?;
                Ok(inner)
            }
            TokenKind::Ident(s)
                if s == "cond"
                    && !self.no_struct_lit
                    && matches!(self.peek_n(1).kind, TokenKind::LBrace) =>
            {
                let start = self.bump().span; // `cond`
                self.bump(); // `{`
                let mut branches: Vec<(Expr, Expr, Span)> = Vec::new();
                let mut fallback: Option<Expr> = None;
                while !matches!(self.peek().kind, TokenKind::RBrace | TokenKind::Eof) {
                    self.eat_semi();
                    if matches!(self.peek().kind, TokenKind::RBrace) {
                        break;
                    }
                    let arm_span = self.peek().span;
                    let is_default = if self.eat(&TokenKind::Else) {
                        true
                    } else if matches!(&self.peek().kind, TokenKind::Ident(id) if id == "_")
                        && matches!(self.peek_n(1).kind, TokenKind::FatArrow)
                    {
                        self.bump();
                        true
                    } else {
                        false
                    };
                    if is_default {
                        self.expect(&TokenKind::FatArrow, "`=>` in `cond` default arm")?;
                        let val = if matches!(self.peek().kind, TokenKind::LBrace) {
                            let stmts = self.parse_block_stmts()?;
                            Expr::Block {
                                stmts,
                                span: arm_span,
                            }
                        } else {
                            self.parse_expr()?
                        };
                        fallback = Some(val);
                    } else {
                        let c = self.parse_expr_no_struct()?;
                        self.expect(&TokenKind::FatArrow, "`=>` in `cond` arm")?;
                        let val = if matches!(self.peek().kind, TokenKind::LBrace) {
                            let stmts = self.parse_block_stmts()?;
                            Expr::Block {
                                stmts,
                                span: arm_span,
                            }
                        } else {
                            self.parse_expr()?
                        };
                        branches.push((c, val, arm_span));
                    }
                    let _ = self.eat(&TokenKind::Comma) || self.eat(&TokenKind::Semi);
                }
                let end = self.expect(&TokenKind::RBrace, "`}` closing `cond` expression")?;
                let Some(mut acc) = fallback else {
                    return Err(Diagnostic::error(
                        "E0318",
                        "`cond { ... }` expression requires an exhaustive `_ => ...` or `else => ...` fallback arm",
                        Span::new(start.start, end.end, start.line, start.col),
                    ));
                };
                for (c, v, sp) in branches.into_iter().rev() {
                    acc = Expr::IfExpr {
                        cond: Box::new(c),
                        then_expr: Box::new(v),
                        else_expr: Box::new(acc),
                        span: sp,
                    };
                }
                Ok(acc)
            }
            TokenKind::Pipe => {
                let start = self.bump().span;
                let mut params = Vec::new();
                while !matches!(self.peek().kind, TokenKind::Pipe | TokenKind::Eof) {
                    if matches!(
                        self.peek().kind,
                        TokenKind::Inout | TokenKind::Take | TokenKind::Mut
                    ) {
                        self.bump();
                    }
                    let (p, _) = self.expect_ident("closure parameter")?;
                    params.push(p);
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                }
                self.expect(&TokenKind::Pipe, "`|` closing closure parameters")?;
                let body = if matches!(self.peek().kind, TokenKind::LBrace) {
                    let bstart = self.peek().span;
                    let stmts = self.parse_block_stmts()?;
                    let bend = self.tokens[self.pos.saturating_sub(1)].span;
                    Expr::Block {
                        stmts,
                        span: Span::new(bstart.start, bend.end, bstart.line, bstart.col),
                    }
                } else {
                    self.parse_expr()?
                };
                let end = body.span();
                Ok(Expr::Closure {
                    params,
                    body: Box::new(body),
                    span: Span::new(start.start, end.end, start.line, start.col),
                })
            }
            TokenKind::PipePipe => {
                let start = self.bump().span;
                let body = if matches!(self.peek().kind, TokenKind::LBrace) {
                    let bstart = self.peek().span;
                    let stmts = self.parse_block_stmts()?;
                    let bend = self.tokens[self.pos.saturating_sub(1)].span;
                    Expr::Block {
                        stmts,
                        span: Span::new(bstart.start, bend.end, bstart.line, bstart.col),
                    }
                } else {
                    self.parse_expr()?
                };
                let end = body.span();
                Ok(Expr::Closure {
                    params: Vec::new(),
                    body: Box::new(body),
                    span: Span::new(start.start, end.end, start.line, start.col),
                })
            }
            TokenKind::LParen => {
                let start = self.bump().span;
                let prev = self.no_struct_lit;
                self.no_struct_lit = false;
                let inner = match self.parse_expr() {
                    Ok(v) => v,
                    Err(e) => {
                        self.no_struct_lit = prev;
                        return Err(e);
                    }
                };
                if self.eat(&TokenKind::DotDotEq) {
                    let hi = match self.parse_expr() {
                        Ok(v) => v,
                        Err(e) => {
                            self.no_struct_lit = prev;
                            return Err(e);
                        }
                    };
                    self.no_struct_lit = prev;
                    let end = self.expect(&TokenKind::RParen, "`)` closing range expression")?;
                    let sp = Span::new(start.start, end.end, start.line, start.col);
                    return Ok(Expr::Call {
                        callee: Box::new(Expr::Path {
                            segments: vec!["__range_incl".to_string()],
                            span: sp,
                        }),
                        type_args: Vec::new(),
                        args: vec![
                            CallArg {
                                label: None,
                                mode: ArgMode::Let,
                                expr: inner,
                                span: sp,
                            },
                            CallArg {
                                label: None,
                                mode: ArgMode::Let,
                                expr: hi,
                                span: sp,
                            },
                        ],
                        span: sp,
                    });
                }
                if self.eat(&TokenKind::DotDot) {
                    let hi = match self.parse_expr() {
                        Ok(v) => v,
                        Err(e) => {
                            self.no_struct_lit = prev;
                            return Err(e);
                        }
                    };
                    self.no_struct_lit = prev;
                    let end = self.expect(&TokenKind::RParen, "`)` closing range expression")?;
                    let sp = Span::new(start.start, end.end, start.line, start.col);
                    return Ok(Expr::Call {
                        callee: Box::new(Expr::Path {
                            segments: vec!["__range_excl".to_string()],
                            span: sp,
                        }),
                        type_args: Vec::new(),
                        args: vec![
                            CallArg {
                                label: None,
                                mode: ArgMode::Let,
                                expr: inner,
                                span: sp,
                            },
                            CallArg {
                                label: None,
                                mode: ArgMode::Let,
                                expr: hi,
                                span: sp,
                            },
                        ],
                        span: sp,
                    });
                }
                if self.eat(&TokenKind::Comma) {
                    let mut elements = vec![inner];
                    while !matches!(self.peek().kind, TokenKind::RParen | TokenKind::Eof) {
                        match self.parse_expr() {
                            Ok(el) => elements.push(el),
                            Err(e) => {
                                self.no_struct_lit = prev;
                                return Err(e);
                            }
                        }
                        if !self.eat(&TokenKind::Comma) {
                            break;
                        }
                    }
                    self.no_struct_lit = prev;
                    let end = self.expect(&TokenKind::RParen, "`)` closing tuple")?;
                    Ok(Expr::Tuple {
                        elements,
                        span: Span::new(start.start, end.end, start.line, start.col),
                    })
                } else {
                    self.no_struct_lit = prev;
                    self.expect(&TokenKind::RParen, "`)`")?;
                    Ok(inner)
                }
            }
            TokenKind::Ident(first) => {
                self.bump();
                let segments = vec![first];
                if !self.no_struct_lit
                    && matches!(self.peek().kind, TokenKind::LBrace)
                    && path_looks_like_type(&segments)
                {
                    self.parse_struct_init(segments, tok.span)
                } else {
                    Ok(Expr::Path {
                        segments,
                        span: tok.span,
                    })
                }
            }
            TokenKind::Dot if matches!(self.peek_n(1).kind, TokenKind::LBrace) => {
                let dot_tok = self.bump();
                self.parse_struct_init(Vec::new(), dot_tok.span)
            }
            TokenKind::Dot if matches!(self.peek_n(1).kind, TokenKind::Ident(_)) => {
                let dot_tok = self.bump();
                let (variant, vspan) = self.expect_ident("enum variant after `.`")?;
                let payload = if self.eat(&TokenKind::LParen) {
                    let arg = self.parse_expr()?;
                    let end = self.expect(&TokenKind::RParen, "`)` closing `.Variant(...)`")?;
                    return Ok(Expr::InferredVariant {
                        variant,
                        payload: Some(Box::new(arg)),
                        span: Span::new(
                            dot_tok.span.start,
                            end.end,
                            dot_tok.span.line,
                            dot_tok.span.col,
                        ),
                    });
                } else {
                    None
                };
                Ok(Expr::InferredVariant {
                    variant,
                    payload,
                    span: Span::new(
                        dot_tok.span.start,
                        vspan.end,
                        dot_tok.span.line,
                        dot_tok.span.col,
                    ),
                })
            }
            other => Err(Diagnostic::error(
                "E0017",
                format!("expected expression, found `{other:?}`"),
                tok.span,
            )),
        }
    }

    fn parse_calc_stmt(&mut self, start: Span) -> Result<Stmt, Diagnostic> {
        let _ = self.expect_ident("`calc`")?;
        self.expect(&TokenKind::LBrace, "`{` opening `calc` proof chain")?;
        self.eat_semi();
        let start_expr = Box::new(self.parse_bitor_expr()?);
        let mut steps = Vec::new();
        while !matches!(self.peek().kind, TokenKind::RBrace | TokenKind::Eof) {
            self.eat_semi();
            if matches!(self.peek().kind, TokenKind::RBrace) {
                break;
            }
            let step_span = self.peek().span;
            let rel = match self.peek().kind {
                TokenKind::EqEq => BinOp::Eq,
                TokenKind::GtEq => BinOp::GtEq,
                TokenKind::Gt => BinOp::Gt,
                TokenKind::LtEq => BinOp::LtEq,
                TokenKind::Lt => BinOp::Lt,
                ref other => {
                    return Err(Diagnostic::error(
                        "E0002",
                        format!(
                            "expected relational operator (`==`, `>=`, `>`, `<=`, `<`) in `calc` step, found `{other:?}`"
                        ),
                        step_span,
                    ));
                }
            };
            self.bump();
            let rhs = self.parse_bitor_expr()?;
            let full_span = Span::new(
                step_span.start,
                rhs.span().end,
                step_span.line,
                step_span.col,
            );
            steps.push((rel, rhs, full_span));
            self.eat_semi();
        }
        let end = self.expect(&TokenKind::RBrace, "`}` closing `calc` proof chain")?;
        Ok(Stmt::Calc {
            start_expr,
            steps,
            span: Span::new(start.start, end.end, start.line, start.col),
        })
    }

    fn parse_struct_init(&mut self, path: Vec<String>, start: Span) -> Result<Expr, Diagnostic> {
        self.expect(&TokenKind::LBrace, "`{` in struct literal")?;
        let mut fields = Vec::new();
        let mut base: Option<Box<Expr>> = None;
        while !matches!(self.peek().kind, TokenKind::RBrace | TokenKind::Eof) {
            if self.eat(&TokenKind::DotDot) {
                let b_expr = self.parse_expr()?;
                base = Some(Box::new(b_expr));
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
                continue;
            }
            let (fname, _) = self.expect_ident("struct field")?;
            let fexpr = if self.eat(&TokenKind::Colon) {
                self.parse_expr()?
            } else {
                Expr::Path {
                    segments: vec![fname.clone()],
                    span: start,
                }
            };
            fields.push((fname, fexpr));
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        let end = self.expect(&TokenKind::RBrace, "`}` closing struct literal")?;
        Ok(Expr::StructInit {
            path,
            type_args: Vec::new(),
            fields,
            base,
            span: Span::new(start.start, end.end, start.line, start.col),
        })
    }
}

/// Distinguishes `UartControlReg { ... }` / `TriageRoute.HumanQueue { ... }` from
/// condition expressions like `if ok { ... }` or `while active { ... }`:
/// in Apsis, type and enum variant constructors start with an uppercase ASCII letter.
fn path_looks_like_type(segments: &[String]) -> bool {
    segments
        .last()
        .and_then(|s| s.chars().next())
        .map(|c| c.is_ascii_uppercase())
        .unwrap_or(false)
}

fn is_void_or_never_type(rt: &TypeExpr) -> bool {
    matches!(rt.name.as_str(), "void" | "never") || (rt.name == "__tuple" && rt.args.is_empty())
}

fn is_void_stmt_only_call(expr: &Expr) -> bool {
    if let Expr::Call { callee, .. } = expr {
        if let Expr::Path { segments, .. } = callee.as_ref() {
            if segments.len() == 1 {
                return matches!(
                    segments[0].as_str(),
                    "proof_hole"
                        | "assert"
                        | "assume"
                        | "loop_invariant"
                        | "loop_variant"
                        | "ghost_assert"
                        | "static_assert"
                        | "println"
                        | "print"
                        | "print_str"
                        | "print_i64"
                        | "consume_linear"
                        | "unreachable"
                );
            }
        }
    }
    false
}

fn ends_in_return_or_promotable(stmts: &[Stmt]) -> bool {
    matches!(stmts.last(), Some(Stmt::Return { expr: Some(_), .. }))
        || can_promote_tail_stmts(stmts)
}

fn can_promote_tail_stmts(stmts: &[Stmt]) -> bool {
    match stmts.last() {
        Some(Stmt::Expr { expr, .. }) => !is_void_stmt_only_call(expr),
        Some(Stmt::If {
            then_body,
            else_body,
            ..
        }) => {
            !then_body.is_empty()
                && !else_body.is_empty()
                && ends_in_return_or_promotable(then_body)
                && ends_in_return_or_promotable(else_body)
        }
        Some(Stmt::Match { arms, .. }) => {
            !arms.is_empty() && arms.iter().all(|a| ends_in_return_or_promotable(&a.body))
        }
        _ => false,
    }
}

fn promote_tail_return_in_stmts(stmts: &mut [Stmt]) {
    if let Some(last) = stmts.last_mut() {
        match last {
            Stmt::Expr { expr, span } if !is_void_stmt_only_call(expr) => {
                let promoted = Stmt::Return {
                    expr: Some(expr.clone()),
                    span: *span,
                };
                *last = promoted;
            }
            Stmt::If {
                then_body,
                else_body,
                ..
            } => {
                promote_tail_return_in_stmts(then_body);
                promote_tail_return_in_stmts(else_body);
            }
            Stmt::Match { arms, .. } => {
                for arm in arms {
                    promote_tail_return_in_stmts(&mut arm.body);
                }
            }
            _ => {}
        }
    }
}

fn is_pure_duplicable_expr(expr: &Expr) -> bool {
    match expr {
        Expr::IntLit { .. }
        | Expr::FloatLit { .. }
        | Expr::CharLit { .. }
        | Expr::BoolLit { .. }
        | Expr::StringLit { .. }
        | Expr::Path { .. } => true,
        Expr::FieldAccess { receiver, .. }
        | Expr::UnaryNeg {
            inner: receiver, ..
        } => is_pure_duplicable_expr(receiver),
        _ => false,
    }
}
