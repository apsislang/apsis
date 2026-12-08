//! Zero-Clang C11-to-Apsis Lifter & Equivalence Evaluator (`apsis lift`).
//!
//! Lifts pure C11 functions (integer/float arithmetic, bitwise ops, `if`/`else`,
//! `while`, `for`, `break`/`continue`, `return`, `#define` constants, and helper calls)
//! directly into idiomatic `.apsis` source code—and provides a deterministic C
//! reference evaluator so `apsis lift --verify` can prove equivalence against the
//! compiled `ApsisIR` VM across boundary and fuzz test vectors.

use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CTy {
    I64,
    F64,
    Bool,
    Void,
}

impl CTy {
    pub fn as_apsis(&self) -> &'static str {
        match self {
            CTy::I64 => "i64",
            CTy::F64 => "f64",
            CTy::Bool => "bool",
            CTy::Void => "void",
        }
    }
}

#[derive(Debug, Clone)]
pub struct CProgram {
    pub consts: Vec<(String, i64)>,
    pub fns: Vec<CFn>,
}

#[derive(Debug, Clone)]
pub struct CFn {
    pub name: String,
    pub params: Vec<(String, CTy)>,
    pub ret_ty: CTy,
    pub body: Vec<CStmt>,
}

#[derive(Debug, Clone)]
pub enum CStmt {
    VarDecl {
        name: String,
        ty: CTy,
        init: Option<CExpr>,
    },
    Assign {
        name: String,
        op: CAssignOp,
        value: CExpr,
    },
    If {
        cond: CExpr,
        then_body: Vec<CStmt>,
        else_body: Vec<CStmt>,
    },
    While {
        cond: CExpr,
        body: Vec<CStmt>,
    },
    For {
        init: Option<Box<CStmt>>,
        cond: Option<CExpr>,
        step: Option<Box<CStmt>>,
        body: Vec<CStmt>,
    },
    Break,
    Continue,
    Return(Option<CExpr>),
    Expr(CExpr),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CAssignOp {
    Eq,
    AddEq,
    SubEq,
    MulEq,
    DivEq,
}

#[derive(Debug, Clone)]
pub enum CExpr {
    Int(i64),
    Float(f64),
    Bool(bool),
    Ident(String),
    Unary {
        op: CUnaryOp,
        expr: Box<CExpr>,
    },
    Binary {
        op: CBinOp,
        lhs: Box<CExpr>,
        rhs: Box<CExpr>,
    },
    Call {
        callee: String,
        args: Vec<CExpr>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CUnaryOp {
    Neg,
    Not,
    BitNot,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CBinOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
}

#[derive(Debug, Clone, PartialEq)]
enum CTok {
    Ident(String),
    Int(i64),
    Float(f64),
    LParen,
    RParen,
    LBrace,
    RBrace,
    Comma,
    Semi,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Amp,
    Pipe,
    Caret,
    Tilde,
    Bang,
    Eq,
    EqEq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Shl,
    Shr,
    AndAnd,
    OrOr,
    PlusEq,
    MinusEq,
    StarEq,
    SlashEq,
    PlusPlus,
    MinusMinus,
    Eof,
}

type CConstList = Vec<(String, i64)>;

fn tokenize_c(src: &str) -> Result<(CConstList, Vec<CTok>), String> {
    let mut consts = Vec::new();
    let mut cleaned = String::with_capacity(src.len());

    // Strip comments and extract `#define NAME INT`
    let bytes = src.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            continue;
        }
        cleaned.push(bytes[i] as char);
        i += 1;
    }

    let mut body_src = String::with_capacity(cleaned.len());
    for line in cleaned.lines() {
        let trim = line.trim();
        if let Some(rest) = trim.strip_prefix("#define") {
            let parts: Vec<&str> = rest.split_whitespace().collect();
            if parts.len() == 2 {
                if let Some(v) = parse_c_int(parts[1]) {
                    consts.push((parts[0].to_string(), v));
                }
            }
        } else if trim.starts_with('#') {
            continue;
        } else {
            body_src.push_str(line);
            body_src.push('\n');
        }
    }

    let b = body_src.as_bytes();
    let mut pos = 0;
    let mut toks = Vec::new();
    while pos < b.len() {
        let c = b[pos] as char;
        if c.is_ascii_whitespace() {
            pos += 1;
            continue;
        }
        if c.is_ascii_alphabetic() || c == '_' {
            let start = pos;
            while pos < b.len() && ((b[pos] as char).is_ascii_alphanumeric() || b[pos] == b'_') {
                pos += 1;
            }
            toks.push(CTok::Ident(body_src[start..pos].to_string()));
            continue;
        }
        if c.is_ascii_digit() {
            let start = pos;
            if c == '0' && pos + 1 < b.len() && matches!(b[pos + 1], b'x' | b'X') {
                pos += 2;
                while pos < b.len() && (b[pos] as char).is_ascii_hexdigit() {
                    pos += 1;
                }
                let raw = &body_src[start + 2..pos];
                let v = i64::from_str_radix(raw, 16)
                    .map_err(|_| format!("invalid hex literal `0x{raw}`"))?;
                while pos < b.len() && matches!(b[pos], b'u' | b'U' | b'l' | b'L') {
                    pos += 1;
                }
                toks.push(CTok::Int(v));
                continue;
            }
            let mut is_float = false;
            while pos < b.len() && ((b[pos] as char).is_ascii_digit() || b[pos] == b'.') {
                if b[pos] == b'.' {
                    is_float = true;
                }
                pos += 1;
            }
            let raw = &body_src[start..pos];
            while pos < b.len() && matches!(b[pos], b'u' | b'U' | b'l' | b'L' | b'f' | b'F') {
                if matches!(b[pos], b'f' | b'F') {
                    is_float = true;
                }
                pos += 1;
            }
            if is_float {
                let v = raw
                    .parse::<f64>()
                    .map_err(|_| format!("invalid float literal `{raw}`"))?;
                toks.push(CTok::Float(v));
            } else {
                let v = raw
                    .parse::<i64>()
                    .map_err(|_| format!("invalid integer literal `{raw}`"))?;
                toks.push(CTok::Int(v));
            }
            continue;
        }
        let next = if pos + 1 < b.len() {
            Some(b[pos + 1] as char)
        } else {
            None
        };
        let (tok, step) = match (c, next) {
            ('=', Some('=')) => (CTok::EqEq, 2),
            ('!', Some('=')) => (CTok::Ne, 2),
            ('<', Some('=')) => (CTok::Le, 2),
            ('>', Some('=')) => (CTok::Ge, 2),
            ('<', Some('<')) => (CTok::Shl, 2),
            ('>', Some('>')) => (CTok::Shr, 2),
            ('&', Some('&')) => (CTok::AndAnd, 2),
            ('|', Some('|')) => (CTok::OrOr, 2),
            ('+', Some('=')) => (CTok::PlusEq, 2),
            ('-', Some('=')) => (CTok::MinusEq, 2),
            ('*', Some('=')) => (CTok::StarEq, 2),
            ('/', Some('=')) => (CTok::SlashEq, 2),
            ('+', Some('+')) => (CTok::PlusPlus, 2),
            ('-', Some('-')) => (CTok::MinusMinus, 2),
            ('(', _) => (CTok::LParen, 1),
            (')', _) => (CTok::RParen, 1),
            ('{', _) => (CTok::LBrace, 1),
            ('}', _) => (CTok::RBrace, 1),
            (',', _) => (CTok::Comma, 1),
            (';', _) => (CTok::Semi, 1),
            ('+', _) => (CTok::Plus, 1),
            ('-', _) => (CTok::Minus, 1),
            ('*', _) => (CTok::Star, 1),
            ('/', _) => (CTok::Slash, 1),
            ('%', _) => (CTok::Percent, 1),
            ('&', _) => (CTok::Amp, 1),
            ('|', _) => (CTok::Pipe, 1),
            ('^', _) => (CTok::Caret, 1),
            ('~', _) => (CTok::Tilde, 1),
            ('!', _) => (CTok::Bang, 1),
            ('=', _) => (CTok::Eq, 1),
            ('<', _) => (CTok::Lt, 1),
            ('>', _) => (CTok::Gt, 1),
            _ => return Err(format!("unexpected character `{c}` in C source")),
        };
        toks.push(tok);
        pos += step;
    }
    toks.push(CTok::Eof);
    Ok((consts, toks))
}

fn parse_c_int(s: &str) -> Option<i64> {
    let trimmed = s.trim_end_matches(['u', 'U', 'l', 'L']);
    if let Some(hex) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
    {
        i64::from_str_radix(hex, 16).ok()
    } else {
        trimmed.parse::<i64>().ok()
    }
}

struct CParser {
    toks: Vec<CTok>,
    pos: usize,
}

impl CParser {
    fn peek(&self) -> &CTok {
        self.toks.get(self.pos).unwrap_or(&CTok::Eof)
    }

    fn peek_n(&self, n: usize) -> &CTok {
        self.toks.get(self.pos + n).unwrap_or(&CTok::Eof)
    }

    fn bump(&mut self) -> CTok {
        let t = self.peek().clone();
        if self.pos < self.toks.len() {
            self.pos += 1;
        }
        t
    }

    fn eat(&mut self, expected: &CTok) -> bool {
        if self.peek() == expected {
            self.bump();
            true
        } else {
            false
        }
    }

    fn expect(&mut self, expected: &CTok, ctx: &str) -> Result<(), String> {
        if self.eat(expected) {
            Ok(())
        } else {
            Err(format!("expected {ctx}, found `{:?}`", self.peek()))
        }
    }

    fn expect_ident(&mut self, ctx: &str) -> Result<String, String> {
        match self.bump() {
            CTok::Ident(s) => Ok(s),
            other => Err(format!("expected identifier for {ctx}, found `{other:?}`")),
        }
    }

    fn is_type_start(&self) -> bool {
        matches!(
            self.peek(),
            CTok::Ident(s) if matches!(
                s.as_str(),
                "static"
                    | "inline"
                    | "const"
                    | "unsigned"
                    | "signed"
                    | "int"
                    | "long"
                    | "short"
                    | "char"
                    | "int8_t"
                    | "int16_t"
                    | "int32_t"
                    | "int64_t"
                    | "uint8_t"
                    | "uint16_t"
                    | "uint32_t"
                    | "uint64_t"
                    | "size_t"
                    | "ssize_t"
                    | "double"
                    | "float"
                    | "bool"
                    | "_Bool"
                    | "void"
            )
        )
    }

    fn parse_type(&mut self) -> Result<CTy, String> {
        let mut saw_any = false;
        let mut ty = CTy::I64;
        while let CTok::Ident(s) = self.peek() {
            match s.as_str() {
                "static" | "inline" | "const" | "unsigned" | "signed" => {
                    self.bump();
                    saw_any = true;
                }
                "int" | "long" | "short" | "char" | "int8_t" | "int16_t" | "int32_t"
                | "int64_t" | "uint8_t" | "uint16_t" | "uint32_t" | "uint64_t" | "size_t"
                | "ssize_t" => {
                    self.bump();
                    ty = CTy::I64;
                    saw_any = true;
                }
                "double" | "float" => {
                    self.bump();
                    ty = CTy::F64;
                    saw_any = true;
                }
                "bool" | "_Bool" => {
                    self.bump();
                    ty = CTy::Bool;
                    saw_any = true;
                }
                "void" => {
                    self.bump();
                    ty = CTy::Void;
                    saw_any = true;
                }
                _ => break,
            }
        }
        if !saw_any {
            return Err(format!("expected C type, found `{:?}`", self.peek()));
        }
        Ok(ty)
    }

    fn parse_fn(&mut self) -> Result<CFn, String> {
        let ret_ty = self.parse_type()?;
        let name = self.expect_ident("function name")?;
        self.expect(&CTok::LParen, "`(`")?;
        let mut params = Vec::new();
        if !matches!(self.peek(), CTok::RParen) {
            if matches!(self.peek(), CTok::Ident(s) if s == "void")
                && matches!(self.peek_n(1), CTok::RParen)
            {
                self.bump();
            } else {
                loop {
                    let pty = self.parse_type()?;
                    let pname = self.expect_ident("parameter name")?;
                    params.push((pname, pty));
                    if !self.eat(&CTok::Comma) {
                        break;
                    }
                }
            }
        }
        self.expect(&CTok::RParen, "`)`")?;
        let body = self.parse_block()?;
        Ok(CFn {
            name,
            params,
            ret_ty,
            body,
        })
    }

    fn parse_block(&mut self) -> Result<Vec<CStmt>, String> {
        self.expect(&CTok::LBrace, "`{`")?;
        let mut stmts = Vec::new();
        while !matches!(self.peek(), CTok::RBrace | CTok::Eof) {
            stmts.push(self.parse_stmt()?);
        }
        self.expect(&CTok::RBrace, "`}`")?;
        Ok(stmts)
    }

    fn parse_block_or_single(&mut self) -> Result<Vec<CStmt>, String> {
        if matches!(self.peek(), CTok::LBrace) {
            self.parse_block()
        } else {
            Ok(vec![self.parse_stmt()?])
        }
    }

    fn parse_stmt(&mut self) -> Result<CStmt, String> {
        if matches!(self.peek(), CTok::Ident(s) if s == "if") {
            self.bump();
            self.expect(&CTok::LParen, "`(` after `if`")?;
            let cond = self.parse_expr()?;
            self.expect(&CTok::RParen, "`)` after `if` condition")?;
            let then_body = self.parse_block_or_single()?;
            let else_body = if matches!(self.peek(), CTok::Ident(s) if s == "else") {
                self.bump();
                self.parse_block_or_single()?
            } else {
                Vec::new()
            };
            return Ok(CStmt::If {
                cond,
                then_body,
                else_body,
            });
        }
        if matches!(self.peek(), CTok::Ident(s) if s == "while") {
            self.bump();
            self.expect(&CTok::LParen, "`(` after `while`")?;
            let cond = self.parse_expr()?;
            self.expect(&CTok::RParen, "`)` after `while` condition")?;
            let body = self.parse_block_or_single()?;
            return Ok(CStmt::While { cond, body });
        }
        if matches!(self.peek(), CTok::Ident(s) if s == "for") {
            self.bump();
            self.expect(&CTok::LParen, "`(` after `for`")?;
            let init = if self.eat(&CTok::Semi) {
                None
            } else {
                let s = self.parse_simple_stmt()?;
                self.expect(&CTok::Semi, "`;` after `for` init")?;
                Some(Box::new(s))
            };
            let cond = if self.eat(&CTok::Semi) {
                None
            } else {
                let e = self.parse_expr()?;
                self.expect(&CTok::Semi, "`;` after `for` condition")?;
                Some(e)
            };
            let step = if matches!(self.peek(), CTok::RParen) {
                None
            } else {
                Some(Box::new(self.parse_simple_stmt()?))
            };
            self.expect(&CTok::RParen, "`)` after `for` header")?;
            let body = self.parse_block_or_single()?;
            return Ok(CStmt::For {
                init,
                cond,
                step,
                body,
            });
        }
        if matches!(self.peek(), CTok::Ident(s) if s == "break") {
            self.bump();
            self.expect(&CTok::Semi, "`;` after `break`")?;
            return Ok(CStmt::Break);
        }
        if matches!(self.peek(), CTok::Ident(s) if s == "continue") {
            self.bump();
            self.expect(&CTok::Semi, "`;` after `continue`")?;
            return Ok(CStmt::Continue);
        }
        if matches!(self.peek(), CTok::Ident(s) if s == "return") {
            self.bump();
            if self.eat(&CTok::Semi) {
                return Ok(CStmt::Return(None));
            }
            let e = self.parse_expr()?;
            self.expect(&CTok::Semi, "`;` after `return`")?;
            return Ok(CStmt::Return(Some(e)));
        }
        let s = self.parse_simple_stmt()?;
        self.expect(&CTok::Semi, "`;` after statement")?;
        Ok(s)
    }

    fn parse_simple_stmt(&mut self) -> Result<CStmt, String> {
        if self.is_type_start() {
            let ty = self.parse_type()?;
            let name = self.expect_ident("variable name")?;
            let init = if self.eat(&CTok::Eq) {
                Some(self.parse_expr()?)
            } else {
                None
            };
            return Ok(CStmt::VarDecl { name, ty, init });
        }
        if let CTok::Ident(name) = self.peek().clone() {
            match self.peek_n(1) {
                CTok::Eq | CTok::PlusEq | CTok::MinusEq | CTok::StarEq | CTok::SlashEq => {
                    self.bump();
                    let op = match self.bump() {
                        CTok::Eq => CAssignOp::Eq,
                        CTok::PlusEq => CAssignOp::AddEq,
                        CTok::MinusEq => CAssignOp::SubEq,
                        CTok::StarEq => CAssignOp::MulEq,
                        CTok::SlashEq => CAssignOp::DivEq,
                        _ => unreachable!(),
                    };
                    let value = self.parse_expr()?;
                    return Ok(CStmt::Assign { name, op, value });
                }
                CTok::PlusPlus => {
                    self.bump();
                    self.bump();
                    return Ok(CStmt::Assign {
                        name,
                        op: CAssignOp::AddEq,
                        value: CExpr::Int(1),
                    });
                }
                CTok::MinusMinus => {
                    self.bump();
                    self.bump();
                    return Ok(CStmt::Assign {
                        name,
                        op: CAssignOp::SubEq,
                        value: CExpr::Int(1),
                    });
                }
                _ => {}
            }
        }
        if self.eat(&CTok::PlusPlus) {
            let name = self.expect_ident("increment target")?;
            return Ok(CStmt::Assign {
                name,
                op: CAssignOp::AddEq,
                value: CExpr::Int(1),
            });
        }
        if self.eat(&CTok::MinusMinus) {
            let name = self.expect_ident("decrement target")?;
            return Ok(CStmt::Assign {
                name,
                op: CAssignOp::SubEq,
                value: CExpr::Int(1),
            });
        }
        let e = self.parse_expr()?;
        Ok(CStmt::Expr(e))
    }

    fn parse_expr(&mut self) -> Result<CExpr, String> {
        self.parse_or()
    }

    fn parse_or(&mut self) -> Result<CExpr, String> {
        let mut lhs = self.parse_and()?;
        while self.eat(&CTok::OrOr) {
            let rhs = self.parse_and()?;
            lhs = CExpr::Binary {
                op: CBinOp::Or,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_and(&mut self) -> Result<CExpr, String> {
        let mut lhs = self.parse_bitor()?;
        while self.eat(&CTok::AndAnd) {
            let rhs = self.parse_bitor()?;
            lhs = CExpr::Binary {
                op: CBinOp::And,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_bitor(&mut self) -> Result<CExpr, String> {
        let mut lhs = self.parse_bitxor()?;
        while self.eat(&CTok::Pipe) {
            let rhs = self.parse_bitxor()?;
            lhs = CExpr::Binary {
                op: CBinOp::BitOr,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_bitxor(&mut self) -> Result<CExpr, String> {
        let mut lhs = self.parse_bitand()?;
        while self.eat(&CTok::Caret) {
            let rhs = self.parse_bitand()?;
            lhs = CExpr::Binary {
                op: CBinOp::BitXor,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_bitand(&mut self) -> Result<CExpr, String> {
        let mut lhs = self.parse_eq()?;
        while self.eat(&CTok::Amp) {
            let rhs = self.parse_eq()?;
            lhs = CExpr::Binary {
                op: CBinOp::BitAnd,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_eq(&mut self) -> Result<CExpr, String> {
        let mut lhs = self.parse_rel()?;
        loop {
            let op = match self.peek() {
                CTok::EqEq => CBinOp::Eq,
                CTok::Ne => CBinOp::Ne,
                _ => break,
            };
            self.bump();
            let rhs = self.parse_rel()?;
            lhs = CExpr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_rel(&mut self) -> Result<CExpr, String> {
        let mut lhs = self.parse_shift()?;
        loop {
            let op = match self.peek() {
                CTok::Lt => CBinOp::Lt,
                CTok::Le => CBinOp::Le,
                CTok::Gt => CBinOp::Gt,
                CTok::Ge => CBinOp::Ge,
                _ => break,
            };
            self.bump();
            let rhs = self.parse_shift()?;
            lhs = CExpr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_shift(&mut self) -> Result<CExpr, String> {
        let mut lhs = self.parse_add()?;
        loop {
            let op = match self.peek() {
                CTok::Shl => CBinOp::Shl,
                CTok::Shr => CBinOp::Shr,
                _ => break,
            };
            self.bump();
            let rhs = self.parse_add()?;
            lhs = CExpr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_add(&mut self) -> Result<CExpr, String> {
        let mut lhs = self.parse_mul()?;
        loop {
            let op = match self.peek() {
                CTok::Plus => CBinOp::Add,
                CTok::Minus => CBinOp::Sub,
                _ => break,
            };
            self.bump();
            let rhs = self.parse_mul()?;
            lhs = CExpr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<CExpr, String> {
        let mut lhs = self.parse_unary()?;
        loop {
            let op = match self.peek() {
                CTok::Star => CBinOp::Mul,
                CTok::Slash => CBinOp::Div,
                CTok::Percent => CBinOp::Rem,
                _ => break,
            };
            self.bump();
            let rhs = self.parse_unary()?;
            lhs = CExpr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<CExpr, String> {
        if self.eat(&CTok::Minus) {
            return Ok(CExpr::Unary {
                op: CUnaryOp::Neg,
                expr: Box::new(self.parse_unary()?),
            });
        }
        if self.eat(&CTok::Plus) {
            return self.parse_unary();
        }
        if self.eat(&CTok::Bang) {
            return Ok(CExpr::Unary {
                op: CUnaryOp::Not,
                expr: Box::new(self.parse_unary()?),
            });
        }
        if self.eat(&CTok::Tilde) {
            return Ok(CExpr::Unary {
                op: CUnaryOp::BitNot,
                expr: Box::new(self.parse_unary()?),
            });
        }
        self.parse_primary()
    }

    fn parse_primary(&mut self) -> Result<CExpr, String> {
        match self.bump() {
            CTok::Int(v) => Ok(CExpr::Int(v)),
            CTok::Float(v) => Ok(CExpr::Float(v)),
            CTok::Ident(s) => {
                if s == "true" {
                    return Ok(CExpr::Bool(true));
                }
                if s == "false" {
                    return Ok(CExpr::Bool(false));
                }
                if self.eat(&CTok::LParen) {
                    let mut args = Vec::new();
                    if !matches!(self.peek(), CTok::RParen) {
                        loop {
                            args.push(self.parse_expr()?);
                            if !self.eat(&CTok::Comma) {
                                break;
                            }
                        }
                    }
                    self.expect(&CTok::RParen, "`)` after call args")?;
                    Ok(CExpr::Call { callee: s, args })
                } else {
                    Ok(CExpr::Ident(s))
                }
            }
            CTok::LParen => {
                // Handle C-style scalar cast `(int)x` / `(double)x`
                let saved = self.pos;
                if self.is_type_start() && self.parse_type().is_ok() && self.eat(&CTok::RParen) {
                    return self.parse_unary();
                }
                self.pos = saved;
                let e = self.parse_expr()?;
                self.expect(&CTok::RParen, "`)`")?;
                Ok(e)
            }
            other => Err(format!("unexpected token `{other:?}` in C expression")),
        }
    }
}

pub fn parse_c_program(src: &str) -> Result<CProgram, String> {
    let (consts, toks) = tokenize_c(src)?;
    let mut p = CParser { toks, pos: 0 };
    let mut fns = Vec::new();
    while !matches!(p.peek(), CTok::Eof) {
        fns.push(p.parse_fn()?);
    }
    Ok(CProgram { consts, fns })
}

/// Lifts a C11 source string into idiomatic, zero-GC `.apsis` source code.
pub fn lift_c_to_apsis(c_src: &str) -> Result<(CProgram, String), String> {
    let prog = parse_c_program(c_src)?;
    let mut out = String::new();
    out.push_str("// Lifted from C11 by `apsis lift` (Zero-Clang Verified Lifter)\n\n");
    for (name, val) in &prog.consts {
        out.push_str(&format!("const {name}: i64 = {val}\n"));
    }
    if !prog.consts.is_empty() {
        out.push('\n');
    }
    for (idx, f) in prog.fns.iter().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        out.push_str(&format!("fn {}(", f.name));
        for (pi, (pname, pty)) in f.params.iter().enumerate() {
            if pi > 0 {
                out.push_str(", ");
            }
            out.push_str(&format!("{pname}: {}", pty.as_apsis()));
        }
        out.push(')');
        if f.ret_ty != CTy::Void {
            out.push_str(&format!(" -> {}", f.ret_ty.as_apsis()));
        }
        out.push_str(" {\n");
        for st in &f.body {
            emit_stmt(st, 1, None, &mut out);
        }
        out.push_str("}\n");
    }
    Ok((prog, out))
}

fn indent(out: &mut String, depth: usize) {
    for _ in 0..depth {
        out.push_str("    ");
    }
}

fn emit_stmt(st: &CStmt, depth: usize, for_step: Option<&CStmt>, out: &mut String) {
    match st {
        CStmt::VarDecl { name, ty, init } => {
            indent(out, depth);
            let default_init = match ty {
                CTy::I64 => "0".to_string(),
                CTy::F64 => "0.0".to_string(),
                CTy::Bool => "false".to_string(),
                CTy::Void => "0".to_string(),
            };
            let rhs = init.as_ref().map(emit_expr).unwrap_or(default_init);
            out.push_str(&format!("mut {name}: {} = {rhs}\n", ty.as_apsis()));
        }
        CStmt::Assign { name, op, value } => {
            indent(out, depth);
            let op_s = match op {
                CAssignOp::Eq => "=",
                CAssignOp::AddEq => "+=",
                CAssignOp::SubEq => "-=",
                CAssignOp::MulEq => "*=",
                CAssignOp::DivEq => "/=",
            };
            out.push_str(&format!("{name} {op_s} {}\n", emit_expr(value)));
        }
        CStmt::If {
            cond,
            then_body,
            else_body,
        } => {
            indent(out, depth);
            out.push_str(&format!("if {} {{\n", emit_expr(cond)));
            for s in then_body {
                emit_stmt(s, depth + 1, for_step, out);
            }
            indent(out, depth);
            if else_body.is_empty() {
                out.push_str("}\n");
            } else {
                out.push_str("} else {\n");
                for s in else_body {
                    emit_stmt(s, depth + 1, for_step, out);
                }
                indent(out, depth);
                out.push_str("}\n");
            }
        }
        CStmt::While { cond, body } => {
            indent(out, depth);
            out.push_str(&format!("while {} {{\n", emit_expr(cond)));
            for s in body {
                emit_stmt(s, depth + 1, None, out);
            }
            indent(out, depth);
            out.push_str("}\n");
        }
        CStmt::For {
            init,
            cond,
            step,
            body,
        } => {
            if let Some(init_s) = init {
                emit_stmt(init_s, depth, None, out);
            }
            indent(out, depth);
            let cond_s = cond
                .as_ref()
                .map(emit_expr)
                .unwrap_or_else(|| "true".to_string());
            out.push_str(&format!("while {cond_s} {{\n"));
            let inner_step = step.as_deref();
            for s in body {
                emit_stmt(s, depth + 1, inner_step, out);
            }
            if let Some(step_s) = step {
                emit_stmt(step_s, depth + 1, None, out);
            }
            indent(out, depth);
            out.push_str("}\n");
        }
        CStmt::Break => {
            indent(out, depth);
            out.push_str("break\n");
        }
        CStmt::Continue => {
            if let Some(step_s) = for_step {
                emit_stmt(step_s, depth, None, out);
            }
            indent(out, depth);
            out.push_str("continue\n");
        }
        CStmt::Return(expr) => {
            indent(out, depth);
            if let Some(e) = expr {
                out.push_str(&format!("return {}\n", emit_expr(e)));
            } else {
                out.push_str("return\n");
            }
        }
        CStmt::Expr(e) => {
            indent(out, depth);
            out.push_str(&format!("{}\n", emit_expr(e)));
        }
    }
}

fn emit_expr(e: &CExpr) -> String {
    match e {
        CExpr::Int(v) => v.to_string(),
        CExpr::Float(v) => {
            let s = v.to_string();
            if s.contains('.') || s.contains('e') || s.contains('E') {
                s
            } else {
                format!("{s}.0")
            }
        }
        CExpr::Bool(b) => b.to_string(),
        CExpr::Ident(s) => s.clone(),
        CExpr::Unary { op, expr } => {
            let inner = emit_expr(expr);
            match op {
                CUnaryOp::Neg => format!("-({inner})"),
                CUnaryOp::Not => format!("!({inner})"),
                CUnaryOp::BitNot => format!("(({inner}) ^ -1)"),
            }
        }
        CExpr::Binary { op, lhs, rhs } => {
            let l = emit_expr(lhs);
            let r = emit_expr(rhs);
            let op_s = match op {
                CBinOp::Add => "+",
                CBinOp::Sub => "-",
                CBinOp::Mul => "*",
                CBinOp::Div => "/",
                CBinOp::Rem => "%",
                CBinOp::BitAnd => "&",
                CBinOp::BitOr => "|",
                CBinOp::BitXor => "^",
                CBinOp::Shl => "<<",
                CBinOp::Shr => ">>",
                CBinOp::Eq => "==",
                CBinOp::Ne => "!=",
                CBinOp::Lt => "<",
                CBinOp::Le => "<=",
                CBinOp::Gt => ">",
                CBinOp::Ge => ">=",
                CBinOp::And => "&&",
                CBinOp::Or => "||",
            };
            format!("({l} {op_s} {r})")
        }
        CExpr::Call { callee, args } => {
            let rendered: Vec<String> = args.iter().map(emit_expr).collect();
            format!("{callee}({})", rendered.join(", "))
        }
    }
}

/// Deterministic C reference value for equivalence verification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CVal {
    I64(i64),
    F64(f64),
    Bool(bool),
    Void,
}

enum CFlow {
    Next,
    Break,
    Continue,
    Return(CVal),
}

/// Evaluates a parsed C function deterministically for equivalence verification.
pub fn eval_c_fn(prog: &CProgram, fn_name: &str, args: &[CVal]) -> Result<CVal, String> {
    let mut steps = 0usize;
    eval_c_fn_inner(prog, fn_name, args, &mut steps)
}

fn eval_c_fn_inner(
    prog: &CProgram,
    fn_name: &str,
    args: &[CVal],
    steps: &mut usize,
) -> Result<CVal, String> {
    let f = prog
        .fns
        .iter()
        .find(|f| f.name == fn_name)
        .ok_or_else(|| format!("unknown C function `{fn_name}`"))?;
    let mut env: BTreeMap<String, CVal> = BTreeMap::new();
    for (k, v) in &prog.consts {
        env.insert(k.clone(), CVal::I64(*v));
    }
    for ((pname, _), &val) in f.params.iter().zip(args.iter()) {
        env.insert(pname.clone(), val);
    }
    match eval_c_stmts(prog, &f.body, &mut env, steps)? {
        CFlow::Return(v) => Ok(v),
        _ => Ok(CVal::Void),
    }
}

fn eval_c_stmts(
    prog: &CProgram,
    stmts: &[CStmt],
    env: &mut BTreeMap<String, CVal>,
    steps: &mut usize,
) -> Result<CFlow, String> {
    for st in stmts {
        *steps += 1;
        if *steps > 100_000 {
            return Err("C reference evaluator exceeded 100,000 steps".to_string());
        }
        match st {
            CStmt::VarDecl { name, ty, init } => {
                let v = if let Some(e) = init {
                    eval_c_expr(prog, e, env, steps)?
                } else {
                    match ty {
                        CTy::I64 => CVal::I64(0),
                        CTy::F64 => CVal::F64(0.0),
                        CTy::Bool => CVal::Bool(false),
                        CTy::Void => CVal::Void,
                    }
                };
                env.insert(name.clone(), v);
            }
            CStmt::Assign { name, op, value } => {
                let rhs = eval_c_expr(prog, value, env, steps)?;
                let next = match op {
                    CAssignOp::Eq => rhs,
                    _ => {
                        let cur = *env
                            .get(name)
                            .ok_or_else(|| format!("undefined C variable `{name}`"))?;
                        let bin = match op {
                            CAssignOp::AddEq => CBinOp::Add,
                            CAssignOp::SubEq => CBinOp::Sub,
                            CAssignOp::MulEq => CBinOp::Mul,
                            CAssignOp::DivEq => CBinOp::Div,
                            CAssignOp::Eq => unreachable!(),
                        };
                        eval_c_binop(bin, cur, rhs)?
                    }
                };
                env.insert(name.clone(), next);
            }
            CStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let cv = eval_c_expr(prog, cond, env, steps)?;
                let branch = if is_truthy(cv) { then_body } else { else_body };
                let flow = eval_c_stmts(prog, branch, env, steps)?;
                if !matches!(flow, CFlow::Next) {
                    return Ok(flow);
                }
            }
            CStmt::While { cond, body } => loop {
                *steps += 1;
                if *steps > 100_000 {
                    return Err("C reference evaluator exceeded 100,000 steps".to_string());
                }
                if !is_truthy(eval_c_expr(prog, cond, env, steps)?) {
                    break;
                }
                match eval_c_stmts(prog, body, env, steps)? {
                    CFlow::Next | CFlow::Continue => {}
                    CFlow::Break => break,
                    CFlow::Return(v) => return Ok(CFlow::Return(v)),
                }
            },
            CStmt::For {
                init,
                cond,
                step,
                body,
            } => {
                if let Some(init_s) = init {
                    let _ = eval_c_stmts(prog, &[init_s.as_ref().clone()], env, steps)?;
                }
                loop {
                    *steps += 1;
                    if *steps > 100_000 {
                        return Err("C reference evaluator exceeded 100,000 steps".to_string());
                    }
                    if let Some(ce) = cond {
                        if !is_truthy(eval_c_expr(prog, ce, env, steps)?) {
                            break;
                        }
                    }
                    match eval_c_stmts(prog, body, env, steps)? {
                        CFlow::Next | CFlow::Continue => {}
                        CFlow::Break => break,
                        CFlow::Return(v) => return Ok(CFlow::Return(v)),
                    }
                    if let Some(step_s) = step {
                        let _ = eval_c_stmts(prog, &[step_s.as_ref().clone()], env, steps)?;
                    }
                }
            }
            CStmt::Break => return Ok(CFlow::Break),
            CStmt::Continue => return Ok(CFlow::Continue),
            CStmt::Return(e) => {
                let v = if let Some(expr) = e {
                    eval_c_expr(prog, expr, env, steps)?
                } else {
                    CVal::Void
                };
                return Ok(CFlow::Return(v));
            }
            CStmt::Expr(e) => {
                let _ = eval_c_expr(prog, e, env, steps)?;
            }
        }
    }
    Ok(CFlow::Next)
}

fn is_truthy(v: CVal) -> bool {
    match v {
        CVal::Bool(b) => b,
        CVal::I64(n) => n != 0,
        CVal::F64(f) => f != 0.0,
        CVal::Void => false,
    }
}

fn eval_c_expr(
    prog: &CProgram,
    expr: &CExpr,
    env: &BTreeMap<String, CVal>,
    steps: &mut usize,
) -> Result<CVal, String> {
    match expr {
        CExpr::Int(v) => Ok(CVal::I64(*v)),
        CExpr::Float(v) => Ok(CVal::F64(*v)),
        CExpr::Bool(b) => Ok(CVal::Bool(*b)),
        CExpr::Ident(s) => env
            .get(s)
            .copied()
            .ok_or_else(|| format!("undefined C identifier `{s}`")),
        CExpr::Unary { op, expr } => {
            let v = eval_c_expr(prog, expr, env, steps)?;
            match (op, v) {
                (CUnaryOp::Neg, CVal::I64(n)) => Ok(CVal::I64(n.wrapping_neg())),
                (CUnaryOp::Neg, CVal::F64(f)) => Ok(CVal::F64(-f)),
                (CUnaryOp::Not, x) => Ok(CVal::Bool(!is_truthy(x))),
                (CUnaryOp::BitNot, CVal::I64(n)) => Ok(CVal::I64(!n)),
                _ => Err("unsupported unary op in C evaluator".to_string()),
            }
        }
        CExpr::Binary { op, lhs, rhs } => {
            if *op == CBinOp::And {
                let l = eval_c_expr(prog, lhs, env, steps)?;
                if !is_truthy(l) {
                    return Ok(CVal::Bool(false));
                }
                return Ok(CVal::Bool(is_truthy(eval_c_expr(prog, rhs, env, steps)?)));
            }
            if *op == CBinOp::Or {
                let l = eval_c_expr(prog, lhs, env, steps)?;
                if is_truthy(l) {
                    return Ok(CVal::Bool(true));
                }
                return Ok(CVal::Bool(is_truthy(eval_c_expr(prog, rhs, env, steps)?)));
            }
            let l = eval_c_expr(prog, lhs, env, steps)?;
            let r = eval_c_expr(prog, rhs, env, steps)?;
            eval_c_binop(*op, l, r)
        }
        CExpr::Call { callee, args } => {
            let mut vals = Vec::with_capacity(args.len());
            for a in args {
                vals.push(eval_c_expr(prog, a, env, steps)?);
            }
            eval_c_fn_inner(prog, callee, &vals, steps)
        }
    }
}

fn eval_c_binop(op: CBinOp, l: CVal, r: CVal) -> Result<CVal, String> {
    match (l, r) {
        (CVal::I64(a), CVal::I64(b)) => Ok(match op {
            CBinOp::Add => CVal::I64(a.wrapping_add(b)),
            CBinOp::Sub => CVal::I64(a.wrapping_sub(b)),
            CBinOp::Mul => CVal::I64(a.wrapping_mul(b)),
            CBinOp::Div => CVal::I64(if b == 0 { 0 } else { a.wrapping_div(b) }),
            CBinOp::Rem => CVal::I64(if b == 0 { 0 } else { a.wrapping_rem(b) }),
            CBinOp::BitAnd => CVal::I64(a & b),
            CBinOp::BitOr => CVal::I64(a | b),
            CBinOp::BitXor => CVal::I64(a ^ b),
            CBinOp::Shl => CVal::I64(a.wrapping_shl((b as u32) & 63)),
            CBinOp::Shr => CVal::I64(((a as u64).wrapping_shr((b as u32) & 63)) as i64),
            CBinOp::Eq => CVal::Bool(a == b),
            CBinOp::Ne => CVal::Bool(a != b),
            CBinOp::Lt => CVal::Bool(a < b),
            CBinOp::Le => CVal::Bool(a <= b),
            CBinOp::Gt => CVal::Bool(a > b),
            CBinOp::Ge => CVal::Bool(a >= b),
            CBinOp::And => CVal::Bool(a != 0 && b != 0),
            CBinOp::Or => CVal::Bool(a != 0 || b != 0),
        }),
        (CVal::F64(a), CVal::F64(b)) => Ok(match op {
            CBinOp::Add => CVal::F64(a + b),
            CBinOp::Sub => CVal::F64(a - b),
            CBinOp::Mul => CVal::F64(a * b),
            CBinOp::Div => CVal::F64(a / b),
            CBinOp::Eq => CVal::Bool(a == b),
            CBinOp::Ne => CVal::Bool(a != b),
            CBinOp::Lt => CVal::Bool(a < b),
            CBinOp::Le => CVal::Bool(a <= b),
            CBinOp::Gt => CVal::Bool(a > b),
            CBinOp::Ge => CVal::Bool(a >= b),
            _ => return Err("unsupported float op in C evaluator".to_string()),
        }),
        (CVal::Bool(a), CVal::Bool(b)) => Ok(match op {
            CBinOp::Eq => CVal::Bool(a == b),
            CBinOp::Ne => CVal::Bool(a != b),
            CBinOp::And => CVal::Bool(a && b),
            CBinOp::Or => CVal::Bool(a || b),
            _ => return Err("unsupported bool op in C evaluator".to_string()),
        }),
        _ => Err("mismatched operand types in C evaluator".to_string()),
    }
}
