use crate::diag::{Diagnostic, Span};

#[derive(Debug, Clone, PartialEq)]
pub enum TokenKind {
    // Keywords
    Import,
    Const,
    Unit,
    Space,
    Distinct,
    Linear,
    Dyn,
    Type,
    Enum,
    Trait,
    Impl,
    For,
    Fn,
    Ghost,
    Mut,
    Inout,
    Take,
    Return,
    Defer,
    ErrDefer,
    OkDefer,
    Guard,
    With,
    Where,
    Requires,
    Ensures,
    Decreases,
    Invariant,
    In,
    Match,
    If,
    Else,
    While,
    Break,
    Continue,
    Handle,
    True,
    False,

    // Identifiers & Literals
    Ident(String),
    IntLit {
        value: i64,
        unit: Option<String>,
    },
    FloatLit {
        value: f64,
        unit: Option<String>,
    },
    CharLit(u32),
    ImagIntLit(i64),
    ImagFloatLit(f64),
    StringLit {
        prefix: Option<String>,
        value: String,
    },
    Label(String),

    // Punctuation & Operators
    At,           // @
    HashLBracket, // #[
    Tilde,        // ~
    Bang,         // !
    Question,     // ?
    Colon,        // :
    ColonColon,   // ::
    ColonEq,      // :=
    Semi,         // ;
    Comma,        // ,
    Dot,          // .
    DotDot,       // ..
    DotDotEq,     // ..=
    Arrow,        // ->
    FatArrow,     // =>
    Pipe,         // |
    PipePipe,     // ||
    PipeGt,       // |>
    Amp,          // &
    AmpAmp,       // &&
    Shl,          // <<
    Shr,          // >>
    Eq,           // =
    PlusEq,       // +=
    MinusEq,      // -=
    StarEq,       // *=
    SlashEq,      // /=
    AmpEq,        // &=
    PipeEq,       // |=
    CaretEq,      // ^=
    ShlEq,        // <<=
    ShrEq,        // >>=
    EqEq,         // ==
    NotEq,        // !=
    Lt,           // <
    LtEq,         // <=
    Gt,           // >
    GtEq,         // >=
    Plus,         // +
    Minus,        // -
    Star,         // *
    PlusPercent,  // +%
    MinusPercent, // -%
    StarPercent,  // *%
    PlusPipe,     // +|
    MinusPipe,    // -|
    StarPipe,     // *|
    DotPlus,      // .+
    DotMinus,     // .-
    DotStar,      // .*
    DotSlash,     // ./
    Slash,        // /
    Percent,      // %
    Caret,        // ^
    Dollar,       // $

    // Delimiters
    LParen,
    RParen,
    LBracket,
    RBracket,
    LBrace,
    RBrace,

    Eof,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Token {
    pub kind: TokenKind,
    pub span: Span,
}

pub fn tokenize(src: &str) -> Result<Vec<Token>, Diagnostic> {
    let bytes = src.as_bytes();
    let mut i = 0;
    let mut line = 1;
    let mut col = 1;
    let mut tokens = Vec::new();

    // Allow executable script shebang on line 1 (`#!/usr/bin/env apsis`)
    if bytes.starts_with(b"#!") {
        while i < bytes.len() && bytes[i] != b'\n' {
            i += 1;
            col += 1;
        }
    }

    while i < bytes.len() {
        let ch = bytes[i] as char;

        if ch.is_ascii_whitespace() {
            if ch == '\n' {
                line += 1;
                col = 1;
            } else {
                col += 1;
            }
            i += 1;
            continue;
        }

        if ch == '/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
                col += 1;
            }
            continue;
        }

        // Nested multi-line block comments: `/* ... */`
        if ch == '/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            let cstart = i;
            let cline = line;
            let ccol = col;
            i += 2;
            col += 2;
            let mut depth = 1usize;
            while i < bytes.len() && depth > 0 {
                if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                    depth += 1;
                    i += 2;
                    col += 2;
                } else if i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    depth -= 1;
                    i += 2;
                    col += 2;
                } else {
                    if bytes[i] == b'\n' {
                        line += 1;
                        col = 1;
                    } else {
                        col += 1;
                    }
                    i += 1;
                }
            }
            if depth > 0 {
                return Err(Diagnostic::error(
                    "E0001",
                    "unterminated `/* ... */` block comment",
                    Span::new(cstart, i, cline, ccol),
                ));
            }
            continue;
        }

        let start = i;
        let start_col = col;

        if ch.is_ascii_alphabetic() || ch == '_' {
            while i < bytes.len()
                && ((bytes[i] as char).is_ascii_alphanumeric() || bytes[i] == b'_')
            {
                i += 1;
                col += 1;
            }
            let word = &src[start..i];

            if i < bytes.len() && bytes[i] == b'"' {
                i += 1;
                col += 1;
                let mut val = String::new();
                while i < bytes.len() && bytes[i] != b'"' {
                    if bytes[i] == b'\\' && i + 1 < bytes.len() {
                        i += 1;
                        col += 1;
                        match bytes[i] as char {
                            'n' => val.push('\n'),
                            't' => val.push('\t'),
                            '"' => val.push('"'),
                            '\\' => val.push('\\'),
                            other => {
                                val.push('\\');
                                val.push(other);
                            }
                        }
                    } else {
                        if bytes[i] == b'\n' {
                            line += 1;
                            col = 1;
                        } else {
                            col += 1;
                        }
                        val.push(bytes[i] as char);
                    }
                    i += 1;
                    col += 1;
                }
                if i >= bytes.len() {
                    return Err(Diagnostic::error(
                        "E0001",
                        "unterminated custom string literal",
                        Span::new(start, i, line, start_col),
                    ));
                }
                i += 1;
                col += 1;
                tokens.push(Token {
                    kind: TokenKind::StringLit {
                        prefix: Some(word.to_string()),
                        value: val,
                    },
                    span: Span::new(start, i, line, start_col),
                });
                continue;
            }

            let kind = match word {
                "import" => TokenKind::Import,
                "const" => TokenKind::Const,
                "unit" => TokenKind::Unit,
                "space" => TokenKind::Space,
                "distinct" => TokenKind::Distinct,
                "linear" => TokenKind::Linear,
                "dyn" => TokenKind::Dyn,
                "type" => TokenKind::Type,
                "enum" => TokenKind::Enum,
                "trait" => TokenKind::Trait,
                "impl" => TokenKind::Impl,
                "for" => TokenKind::For,
                "fn" => TokenKind::Fn,
                "ghost" => TokenKind::Ghost,
                "mut" => TokenKind::Mut,
                "inout" => TokenKind::Inout,
                "take" => TokenKind::Take,
                "return" => TokenKind::Return,
                "defer" => TokenKind::Defer,
                "errdefer" => TokenKind::ErrDefer,
                "okdefer" => TokenKind::OkDefer,
                "guard" => TokenKind::Guard,
                "with" => TokenKind::With,
                "where" => TokenKind::Where,
                "requires" => TokenKind::Requires,
                "ensures" => TokenKind::Ensures,
                "decreases" => TokenKind::Decreases,
                "invariant" => TokenKind::Invariant,
                "in" => TokenKind::In,
                "match" => TokenKind::Match,
                "if" => TokenKind::If,
                "else" => TokenKind::Else,
                "while" => TokenKind::While,
                "break" => TokenKind::Break,
                "continue" => TokenKind::Continue,
                "handle" => TokenKind::Handle,
                "true" => TokenKind::True,
                "false" => TokenKind::False,
                _ => TokenKind::Ident(word.to_string()),
            };
            tokens.push(Token {
                kind,
                span: Span::new(start, i, line, start_col),
            });
            continue;
        }

        if ch == '\'' {
            // Loop label (`'outer`, `'row`) vs character literal (`'A'`, `'\n'`, `'\0'`)
            if i + 1 < bytes.len()
                && ((bytes[i + 1] as char).is_ascii_alphabetic() || bytes[i + 1] == b'_')
                && (i + 2 >= bytes.len() || bytes[i + 2] != b'\'')
            {
                i += 1;
                col += 1;
                let lbl_start = i;
                while i < bytes.len()
                    && ((bytes[i] as char).is_ascii_alphanumeric() || bytes[i] == b'_')
                {
                    i += 1;
                    col += 1;
                }
                tokens.push(Token {
                    kind: TokenKind::Label(src[lbl_start..i].to_string()),
                    span: Span::new(start, i, line, start_col),
                });
                continue;
            }
            // Character literal (`'A'`, `'\n'`, `'\x41'`, `'\u{03BB}'`, `'λ'`) -> Unicode scalar `CharLit(u32)`
            i += 1;
            col += 1;
            if i >= bytes.len() {
                return Err(Diagnostic::error(
                    "E0001",
                    "unterminated character literal",
                    Span::new(start, i, line, start_col),
                ));
            }
            let ch_val: u32 = if bytes[i] == b'\\' && i + 1 < bytes.len() {
                i += 1;
                col += 1;
                let esc = bytes[i] as char;
                i += 1;
                col += 1;
                match esc {
                    'n' => u32::from(b'\n'),
                    'r' => u32::from(b'\r'),
                    't' => u32::from(b'\t'),
                    '0' => 0,
                    '\\' => u32::from(b'\\'),
                    '\'' => u32::from(b'\''),
                    '"' => u32::from(b'"'),
                    'x' => {
                        if i + 2 > bytes.len() {
                            return Err(Diagnostic::error(
                                "E0001",
                                "expected two hex digits after `\\x` in character literal",
                                Span::new(start, i, line, start_col),
                            ));
                        }
                        let hex = &src[i..i + 2];
                        let byte = u32::from_str_radix(hex, 16).map_err(|_| {
                            Diagnostic::error(
                                "E0001",
                                format!("invalid hex escape `\\x{hex}` in character literal"),
                                Span::new(start, i + 2, line, start_col),
                            )
                        })?;
                        i += 2;
                        col += 2;
                        byte
                    }
                    'u' => {
                        if i >= bytes.len() || bytes[i] != b'{' {
                            return Err(Diagnostic::error(
                                "E0001",
                                "expected `{...}` after `\\u` in Unicode character literal",
                                Span::new(start, i, line, start_col),
                            ));
                        }
                        i += 1;
                        col += 1;
                        let ustart = i;
                        while i < bytes.len() && bytes[i] != b'}' && bytes[i] != b'\'' {
                            i += 1;
                            col += 1;
                        }
                        let hex = &src[ustart..i];
                        if i >= bytes.len() || bytes[i] != b'}' || hex.is_empty() || hex.len() > 6 {
                            return Err(Diagnostic::error(
                                "E0326",
                                "invalid Unicode escape `\\u{...}` (expected 1..=6 hex digits)",
                                Span::new(start, i, line, start_col),
                            ));
                        }
                        i += 1; // `}`
                        col += 1;
                        let code = u32::from_str_radix(hex, 16).map_err(|_| {
                            Diagnostic::error(
                                "E0326",
                                format!("invalid hex digits in Unicode escape `\\u{{{hex}}}`"),
                                Span::new(start, i, line, start_col),
                            )
                        })?;
                        if char::from_u32(code).is_none() {
                            return Err(Diagnostic::error(
                                "E0326",
                                format!(
                                    "invalid Unicode scalar value `U+{code:04X}` (surrogates `D800..=DFFF` and values `> 10FFFF` are forbidden)"
                                ),
                                Span::new(start, i, line, start_col),
                            ));
                        }
                        code
                    }
                    other => {
                        return Err(Diagnostic::error(
                            "E0001",
                            format!("invalid escape sequence `\\{other}` in character literal"),
                            Span::new(start, i, line, start_col),
                        ));
                    }
                }
            } else {
                let Some(decoded) = src[i..].chars().next() else {
                    return Err(Diagnostic::error(
                        "E0001",
                        "unterminated character literal",
                        Span::new(start, i, line, start_col),
                    ));
                };
                i += decoded.len_utf8();
                col += 1;
                decoded as u32
            };
            if i >= bytes.len() || bytes[i] != b'\'' {
                return Err(Diagnostic::error(
                    "E0001",
                    "unterminated character literal (expected closing `'`)",
                    Span::new(start, i, line, start_col),
                ));
            }
            i += 1;
            col += 1;
            tokens.push(Token {
                kind: TokenKind::CharLit(ch_val),
                span: Span::new(start, i, line, start_col),
            });
            continue;
        }

        if ch.is_ascii_digit() {
            // Hexadecimal (`0x1234_ABCD`), octal (`0o755`), and binary (`0b1010_0101`) integer literals
            if ch == '0'
                && i + 1 < bytes.len()
                && matches!(bytes[i + 1], b'x' | b'X' | b'o' | b'O' | b'b' | b'B')
            {
                let radix = match bytes[i + 1] {
                    b'x' | b'X' => 16,
                    b'o' | b'O' => 8,
                    _ => 2,
                };
                i += 2;
                col += 2;
                let dstart = i;
                while i < bytes.len() {
                    let c = bytes[i] as char;
                    let valid_digit = match radix {
                        16 => c.is_ascii_hexdigit(),
                        8 => matches!(c, '0'..='7'),
                        _ => matches!(c, '0' | '1'),
                    };
                    if valid_digit || c == '_' {
                        i += 1;
                        col += 1;
                    } else {
                        break;
                    }
                }
                let digits: String = src[dstart..i].chars().filter(|&c| c != '_').collect();
                let span = Span::new(start, i, line, start_col);
                if digits.is_empty() {
                    return Err(Diagnostic::error(
                        "E0002",
                        "empty radix integer literal",
                        span,
                    ));
                }
                let value = u64::from_str_radix(&digits, radix).map_err(|_| {
                    Diagnostic::error("E0002", format!("invalid radix integer `{digits}`"), span)
                })? as i64;
                tokens.push(Token {
                    kind: TokenKind::IntLit { value, unit: None },
                    span,
                });
                continue;
            }
            let mut is_float = false;
            while i < bytes.len() {
                let c = bytes[i] as char;
                if c.is_ascii_digit()
                    || (c == '_' && i + 1 < bytes.len() && (bytes[i + 1] as char).is_ascii_digit())
                {
                    i += 1;
                    col += 1;
                } else if c == '.'
                    && !is_float
                    && i + 1 < bytes.len()
                    && (bytes[i + 1] as char).is_ascii_digit()
                {
                    is_float = true;
                    i += 1;
                    col += 1;
                } else {
                    break;
                }
            }
            // Scientific notation exponent e.g. `1.0e-6`
            if i < bytes.len() && matches!(bytes[i], b'e' | b'E') {
                let mut j = i + 1;
                if j < bytes.len() && matches!(bytes[j], b'+' | b'-') {
                    j += 1;
                }
                if j < bytes.len() && (bytes[j] as char).is_ascii_digit() {
                    is_float = true;
                    while j < bytes.len() && (bytes[j] as char).is_ascii_digit() {
                        j += 1;
                    }
                    col += j - i;
                    i = j;
                }
            }

            let num_str: String = src[start..i].chars().filter(|&c| c != '_').collect();

            let mut is_imag = false;
            if i < bytes.len()
                && bytes[i] == b'i'
                && (i + 1 >= bytes.len()
                    || (!(bytes[i + 1] as char).is_ascii_alphanumeric() && bytes[i + 1] != b'_'))
            {
                is_imag = true;
                i += 1;
                col += 1;
            }

            let mut unit_suffix = None;
            if !is_imag
                && i + 1 < bytes.len()
                && bytes[i] == b'_'
                && (bytes[i + 1] as char).is_ascii_alphabetic()
            {
                i += 1;
                col += 1;
                let u_start = i;
                while i < bytes.len()
                    && ((bytes[i] as char).is_ascii_alphanumeric() || bytes[i] == b'_')
                {
                    i += 1;
                    col += 1;
                }
                unit_suffix = Some(src[u_start..i].to_string());
            }

            let span = Span::new(start, i, line, start_col);
            let kind = if is_imag {
                if is_float {
                    let value = num_str.parse::<f64>().map_err(|_| {
                        Diagnostic::error("E0002", format!("invalid float `{num_str}`"), span)
                    })?;
                    TokenKind::ImagFloatLit(value)
                } else {
                    let value = num_str.parse::<i64>().map_err(|_| {
                        Diagnostic::error("E0002", format!("invalid integer `{num_str}`"), span)
                    })?;
                    TokenKind::ImagIntLit(value)
                }
            } else if is_float {
                let value = num_str.parse::<f64>().map_err(|_| {
                    Diagnostic::error("E0002", format!("invalid float `{num_str}`"), span)
                })?;
                TokenKind::FloatLit {
                    value,
                    unit: unit_suffix,
                }
            } else {
                let value = num_str.parse::<i64>().map_err(|_| {
                    Diagnostic::error("E0002", format!("invalid integer `{num_str}`"), span)
                })?;
                TokenKind::IntLit {
                    value,
                    unit: unit_suffix,
                }
            };
            tokens.push(Token { kind, span });
            continue;
        }

        if ch == '"' {
            i += 1;
            col += 1;
            let mut value = String::new();
            while i < bytes.len() && bytes[i] != b'"' {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 1;
                    col += 1;
                    match bytes[i] as char {
                        'n' => value.push('\n'),
                        't' => value.push('\t'),
                        '"' => value.push('"'),
                        '\\' => value.push('\\'),
                        other => value.push(other),
                    }
                } else {
                    if bytes[i] == b'\n' {
                        line += 1;
                        col = 1;
                    } else {
                        col += 1;
                    }
                    value.push(bytes[i] as char);
                }
                i += 1;
            }
            if i >= bytes.len() {
                return Err(Diagnostic::error(
                    "E0001",
                    "unterminated string literal",
                    Span::new(start, i, line, start_col),
                ));
            }
            i += 1;
            col += 1;
            tokens.push(Token {
                kind: TokenKind::StringLit {
                    prefix: None,
                    value,
                },
                span: Span::new(start, i, line, start_col),
            });
            continue;
        }

        let next = if i + 1 < bytes.len() {
            Some(bytes[i + 1] as char)
        } else {
            None
        };
        let next2 = if i + 2 < bytes.len() {
            Some(bytes[i + 2] as char)
        } else {
            None
        };

        let (kind, len) = match (ch, next, next2) {
            ('.', Some('.'), Some('=')) => (TokenKind::DotDotEq, 3),
            ('.', Some('.'), _) => (TokenKind::DotDot, 2),
            ('.', Some('+'), _) => (TokenKind::DotPlus, 2),
            ('.', Some('-'), _) => (TokenKind::DotMinus, 2),
            ('.', Some('*'), _) => (TokenKind::DotStar, 2),
            ('.', Some('/'), _) => (TokenKind::DotSlash, 2),
            ('#', Some('['), _) => (TokenKind::HashLBracket, 2),
            (':', Some(':'), _) => (TokenKind::ColonColon, 2),
            (':', Some('='), _) => (TokenKind::ColonEq, 2),
            ('-', Some('>'), _) => (TokenKind::Arrow, 2),
            ('=', Some('>'), _) => (TokenKind::FatArrow, 2),
            ('=', Some('='), _) => (TokenKind::EqEq, 2),
            ('!', Some('='), _) => (TokenKind::NotEq, 2),
            ('<', Some('='), _) => (TokenKind::LtEq, 2),
            ('>', Some('='), _) => (TokenKind::GtEq, 2),
            ('+', Some('='), _) => (TokenKind::PlusEq, 2),
            ('-', Some('='), _) => (TokenKind::MinusEq, 2),
            ('*', Some('='), _) => (TokenKind::StarEq, 2),
            ('+', Some('%'), _) => (TokenKind::PlusPercent, 2),
            ('-', Some('%'), _) => (TokenKind::MinusPercent, 2),
            ('*', Some('%'), _) => (TokenKind::StarPercent, 2),
            ('+', Some('|'), _) => (TokenKind::PlusPipe, 2),
            ('-', Some('|'), _) => (TokenKind::MinusPipe, 2),
            ('*', Some('|'), _) => (TokenKind::StarPipe, 2),
            ('/', Some('='), _) => (TokenKind::SlashEq, 2),
            ('&', Some('='), _) => (TokenKind::AmpEq, 2),
            ('|', Some('='), _) => (TokenKind::PipeEq, 2),
            ('^', Some('='), _) => (TokenKind::CaretEq, 2),
            ('<', Some('<'), Some('=')) => (TokenKind::ShlEq, 3),
            ('>', Some('>'), Some('=')) => (TokenKind::ShrEq, 3),
            ('|', Some('>'), _) => (TokenKind::PipeGt, 2),
            ('|', Some('|'), _) => (TokenKind::PipePipe, 2),
            ('<', Some('<'), _) => (TokenKind::Shl, 2),
            ('>', Some('>'), _) => (TokenKind::Shr, 2),
            ('&', Some('&'), _) => (TokenKind::AmpAmp, 2),
            ('&', _, _) => (TokenKind::Amp, 1),
            ('@', _, _) => (TokenKind::At, 1),
            ('~', _, _) => (TokenKind::Tilde, 1),
            ('!', _, _) => (TokenKind::Bang, 1),
            ('?', _, _) => (TokenKind::Question, 1),
            (':', _, _) => (TokenKind::Colon, 1),
            (';', _, _) => (TokenKind::Semi, 1),
            (',', _, _) => (TokenKind::Comma, 1),
            ('.', _, _) => (TokenKind::Dot, 1),
            ('|', _, _) => (TokenKind::Pipe, 1),
            ('=', _, _) => (TokenKind::Eq, 1),
            ('<', _, _) => (TokenKind::Lt, 1),
            ('>', _, _) => (TokenKind::Gt, 1),
            ('+', _, _) => (TokenKind::Plus, 1),
            ('-', _, _) => (TokenKind::Minus, 1),
            ('*', _, _) => (TokenKind::Star, 1),
            ('/', _, _) => (TokenKind::Slash, 1),
            ('%', _, _) => (TokenKind::Percent, 1),
            ('^', _, _) => (TokenKind::Caret, 1),
            ('$', _, _) => (TokenKind::Dollar, 1),
            ('(', _, _) => (TokenKind::LParen, 1),
            (')', _, _) => (TokenKind::RParen, 1),
            ('[', _, _) => (TokenKind::LBracket, 1),
            (']', _, _) => (TokenKind::RBracket, 1),
            ('{', _, _) => (TokenKind::LBrace, 1),
            ('}', _, _) => (TokenKind::RBrace, 1),
            _ => {
                return Err(Diagnostic::error(
                    "E0003",
                    format!("unexpected character `{ch}`"),
                    Span::new(start, start + 1, line, start_col),
                ));
            }
        };

        i += len;
        col += len;
        tokens.push(Token {
            kind,
            span: Span::new(start, i, line, start_col),
        });
    }

    tokens.push(Token {
        kind: TokenKind::Eof,
        span: Span::new(i, i, line, col),
    });
    Ok(tokens)
}
