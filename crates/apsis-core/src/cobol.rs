//! A deliberately bounded COBOL migration frontend. Numeric fields carry their
//! implied decimal point through each expression. Only a store truncates digits.
//! Copybooks describe logical values, never a native or packed-record ABI.
mod encoding;
mod files;
mod services;
pub use services::{lift_job_source, load_module, load_module_source};
mod source;
pub use encoding::Encoding;
pub use source::SourceOptions;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;
use std::path::Path;

type Result<T> = std::result::Result<T, String>;

struct Tokens {
    words: Vec<(usize, String)>,
    pos: usize,
}

impl Tokens {
    fn new(source: &str) -> Result<Self> {
        let mut words = Vec::new();
        let mut fixed = None;
        for (i, raw) in source.lines().enumerate() {
            let line = i + 1;
            if !raw.split("*>").next().unwrap().is_ascii() && raw.as_bytes().get(6) != Some(&b'*') {
                return Err(format!(
                    "line {line}: convert COBOL to ASCII before importing"
                ));
            }
            let sequence = raw.len() >= 7
                && raw.as_bytes()[..6]
                    .iter()
                    .all(|c| c.is_ascii_digit() || *c == b' ');
            let mut s = raw;
            if raw.trim().is_empty() || raw.trim_start().starts_with("*>") {
                continue;
            }
            if *fixed.get_or_insert(sequence) {
                if !sequence {
                    return Err(format!("line {line}: invalid fixed-format sequence area"));
                }
                match raw.as_bytes()[6] {
                    b'*' | b'/' => continue,
                    b' ' => {
                        s = raw.get(7..raw.len().min(72)).ok_or_else(|| {
                            format!("line {line}: invalid fixed-format byte boundary")
                        })?
                    }
                    _ => {
                        return Err(format!(
                            "line {line}: unsupported fixed-format indicator or continuation"
                        ))
                    }
                }
            }
            let original = s.split("*>").next().unwrap().trim();
            if !original.is_ascii() {
                return Err(format!("line {line}: unsupported non-ASCII source token"));
            }
            let upper = original.to_ascii_uppercase();
            match upper.as_str() {
                ">>SOURCE FORMAT FREE" | ">>SOURCE FORMAT IS FREE" => {
                    fixed = Some(false);
                    continue;
                }
                ">>SOURCE FORMAT FIXED" | ">>SOURCE FORMAT IS FIXED" => {
                    fixed = Some(true);
                    continue;
                }
                _ => {}
            }
            let mut rest = upper.as_str();
            while !rest.is_empty() {
                let b = rest.as_bytes();
                let mut n = 1;
                match b[0] {
                    b' ' | b'\t' | b',' => {
                        rest = &rest[1..];
                        continue;
                    }
                    b'\'' | b'"' => {
                        let end = b[1..]
                            .iter()
                            .position(|c| *c == b[0])
                            .ok_or_else(|| format!("line {line}: unterminated literal"))?
                            + 1;
                        let start = original.len() - rest.len();
                        words.push((line, format!("\"{}\"", &original[start + 1..start + end])));
                        rest = &rest[end + 1..];
                        continue;
                    }
                    b'A'..=b'Z' | b'0'..=b'9' => {
                        while n < b.len()
                            && (b[n].is_ascii_alphanumeric() || matches!(b[n], b'-' | b'_'))
                        {
                            n += 1;
                        }
                        if b[0].is_ascii_digit()
                            && b.get(n) == Some(&b'.')
                            && b.get(n + 1).is_some_and(u8::is_ascii_digit)
                        {
                            n += 1;
                            while n < b.len() && b[n].is_ascii_digit() {
                                n += 1;
                            }
                        }
                    }
                    b'<' | b'>' if b.get(1) == Some(&b'=') || rest.starts_with("<>") => n = 2,
                    b':' | b'_' | b'.' | b'(' | b')' | b'+' | b'-' | b'*' | b'=' | b'<' | b'>' => {}
                    _ => {
                        return Err(format!(
                            "line {line}: unsupported character {:?}",
                            b[0] as char
                        ))
                    }
                }
                words.push((line, rest[..n].to_string()));
                rest = &rest[n..];
            }
        }
        Ok(Self { words, pos: 0 })
    }
    fn peek(&self) -> &str {
        self.words.get(self.pos).map_or("", |(_, w)| w.as_str())
    }
    fn error(&self, msg: &str) -> String {
        let line = self
            .words
            .get(self.pos)
            .or_else(|| self.words.last())
            .map_or(1, |t| t.0);
        format!("line {line}: {msg} near `{}`", self.peek())
    }
    fn take(&mut self, w: &str) -> bool {
        if self.peek() != w {
            return false;
        }
        self.pos += 1;
        true
    }
    fn need(&mut self, w: &str) -> Result<()> {
        if self.take(w) {
            Ok(())
        } else {
            Err(self.error(&format!("expected {w}")))
        }
    }
    fn next(&mut self) -> Result<String> {
        let w = self.peek().to_string();
        if w.is_empty() {
            return Err(self.error("unexpected end of source"));
        }
        self.pos += 1;
        Ok(w)
    }
    fn name(&mut self) -> Result<String> {
        if !self.peek().starts_with(|c: char| c.is_ascii_alphabetic()) || self.peek().ends_with('-')
        {
            return Err(self.error("expected a COBOL identifier"));
        }
        self.next()
    }
    fn level(&mut self) -> Result<u8> {
        let level = self
            .peek()
            .parse::<u8>()
            .map_err(|_| self.error("expected data level"))?;
        if !(1..=49).contains(&level) && level != 77 {
            return Err(self.error("unsupported data level"));
        }
        self.pos += 1;
        Ok(level)
    }
    fn picture(&mut self) -> Result<Pic> {
        if !self.take("PIC") {
            self.need("PICTURE")?;
        }
        self.take("IS");
        let mut text = self.next()?;
        while self.take("(") {
            let n = self.next()?;
            self.need(")")?;
            text.push_str(&format!("({n})"));
            if !self.peek().is_empty()
                && self.peek().bytes().all(|c| matches!(c, b'V' | b'9' | b'X'))
            {
                text += &self.next()?;
            }
        }
        let signed = text.starts_with('S');
        let mut left = text.strip_prefix('S').unwrap_or(&text);
        let alpha = left.starts_with('X');
        let mut width = 0u32;
        let mut scale = None;
        while !left.is_empty() {
            if !alpha && left.starts_with('V') && scale.is_none() {
                scale = Some(width);
                left = &left[1..];
                continue;
            }
            if !left.starts_with(if alpha { 'X' } else { '9' }) {
                return Err(self.error(&format!("unsupported PIC {text}")));
            }
            left = &left[1..];
            let mut repeat = 1;
            if let Some(after) = left.strip_prefix('(') {
                let (n, tail) = after.split_once(')').ok_or("incomplete PIC")?;
                repeat = n
                    .parse::<u32>()
                    .map_err(|_| self.error("invalid PIC repeat"))?;
                if repeat == 0 {
                    return Err(self.error("empty PIC repeat"));
                }
                left = tail;
            }
            width = width.checked_add(repeat).ok_or("oversized PIC")?;
        }
        if width == 0 || (!alpha && width > 18) || (alpha && signed) || scale == Some(width) {
            return Err(self.error(&format!(
                "unsupported PIC {text} (numeric limit is 18 digits)"
            )));
        }
        let usage = self.take("USAGE");
        if usage {
            self.take("IS");
        }
        let packed =
            self.take("COMP-3") || self.take("PACKED-DECIMAL") || self.take("COMPUTATIONAL-3");
        if packed && alpha {
            return Err(self.error("packed text is invalid"));
        }
        if !packed && !self.take("DISPLAY") && usage {
            return Err(self.error("unsupported USAGE"));
        }
        Ok(Pic {
            width,
            scale: scale.map_or(0, |v| width - v),
            signed,
            alpha,
            packed,
            text,
        })
    }
}

fn ident(name: &str) -> String {
    name.to_ascii_lowercase().replace('-', "_")
}

#[derive(Clone)]
struct Pic {
    width: u32,
    scale: u32,
    signed: bool,
    alpha: bool,
    packed: bool,
    text: String,
}
impl Pic {
    fn max(&self) -> i64 {
        10i64.pow(self.width) - 1
    }
    fn min(&self) -> i64 {
        if self.signed {
            -self.max()
        } else {
            0
        }
    }
    fn description(&self) -> String {
        let usage = if self.packed { "COMP-3" } else { "DISPLAY" };
        let bytes = if self.packed {
            self.width / 2 + 1
        } else {
            self.width
        };
        format!(
            "PIC {} {usage}, {bytes} bytes, scale {}",
            self.text, self.scale
        )
    }
}

/// Import flat 01 records with elementary children. Byte offsets refer to
/// the source record. Apsis fields contain decoded strings and scaled i64s.
pub fn import_copybook(source: &str) -> Result<String> {
    import_records(Tokens::new(source)?)
}
pub fn import_copybook_file(path: &Path, options: &SourceOptions) -> Result<String> {
    import_records(options.tokens(path)?)
}
fn import_records(mut t: Tokens) -> Result<String> {
    let mut out = String::from("// Logical COBOL records. Decode DISPLAY and COMP-3 before use.\n");
    let mut seen = BTreeSet::new();
    while !t.peek().is_empty() {
        t.need("01")?;
        let name = ident(&t.name()?);
        if !seen.insert(name.clone()) {
            return Err(t.error("duplicate record"));
        }
        t.need(".")?;
        writeln!(out, "type {name} = {{").unwrap();
        let mut names = BTreeSet::new();
        let mut offset = 0u64;
        let mut level = None;
        while !matches!(t.peek(), "" | "01") {
            let n = t.level()?;
            if !(2..=49).contains(&n) || *level.get_or_insert(n) != n {
                return Err(t.error("expected flat record fields"));
            }
            let field = t.name()?;
            if !names.insert(field.clone()) || field == "FILLER" {
                return Err(t.error("duplicate or unnamed field"));
            }
            let pic = t.picture()?;
            t.need(".")?;
            writeln!(
                out,
                "    // {field} at byte {offset}, {}",
                pic.description()
            )
            .unwrap();
            writeln!(
                out,
                "    {}: {},",
                ident(&field),
                if pic.alpha { "str" } else { "i64" }
            )
            .unwrap();
            offset += u64::from(if pic.packed {
                pic.width / 2 + 1
            } else {
                pic.width
            });
        }
        if names.is_empty() {
            return Err(t.error("empty record"));
        }
        writeln!(out, "}} // {offset} source bytes").unwrap();
    }
    if seen.is_empty() {
        return Err("empty copybook".into());
    }
    check_generated(&out)?;
    Ok(out)
}

fn check_generated(out: &str) -> Result<()> {
    crate::check_source(out)
        .map_err(|ds| format!("generated Apsis failed checking: {}", ds[0].message))?;
    Ok(())
}

type Values = BTreeMap<String, i64>;

enum Expr {
    Field(String),
    Literal(i64, u32),
    Binary(char, Box<Expr>, Box<Expr>),
}

fn literal(s: &str) -> Result<Expr> {
    if matches!(s, "ZERO" | "ZEROS" | "ZEROES") {
        return Ok(Expr::Literal(0, 0));
    }
    let scale = s.split_once('.').map_or(0, |(_, tail)| tail.len() as u32);
    let digits = s.replace('.', "");
    if digits.len() > 18 || !digits.bytes().all(|c| c.is_ascii_digit()) {
        return Err(format!(
            "expected a numeric literal of at most 18 digits, got {s}"
        ));
    }
    Ok(Expr::Literal(
        digits.parse().map_err(|_| "invalid number")?,
        scale,
    ))
}

// Reference evaluation uses wide integers and keeps the decimal scale until
// the receiving PIC is known. Code generation separately bounds every i64 op.
impl Expr {
    fn eval(&self, prog: &Program, vars: &Values) -> (i128, u32) {
        match self {
            Self::Field(n) => (vars[n] as i128, prog.fields[n].scale),
            Self::Literal(v, s) => (*v as i128, *s),
            Self::Binary(op, l, r) => {
                let (x, s) = l.eval(prog, vars);
                let (y, t) = r.eval(prog, vars);
                if *op == '*' {
                    return (x * y, s + t);
                }
                let scale = s.max(t);
                let a = x * 10i128.pow(scale - s);
                let b = y * 10i128.pow(scale - t);
                (if *op == '+' { a + b } else { a - b }, scale)
            }
        }
    }

    fn emit(&self, prog: &Program, initialized: bool) -> Result<Term> {
        match self {
            Self::Field(n) => {
                if !initialized && n == &prog.result {
                    return Err(format!("output {n} read before assignment"));
                }
                let pic = &prog.fields[n];
                Ok(Term {
                    code: var(n),
                    scale: pic.scale,
                    bound: pic.max(),
                })
            }
            Self::Literal(v, s) => Ok(Term {
                code: v.to_string(),
                scale: *s,
                bound: v.abs(),
            }),
            Self::Binary(op, l, r) => {
                let mut a = l.emit(prog, initialized)?;
                let mut b = r.emit(prog, initialized)?;
                let (bound, scale) = if *op == '*' {
                    (a.bound.checked_mul(b.bound), a.scale + b.scale)
                } else {
                    align(&mut a, &mut b)?;
                    (a.bound.checked_add(b.bound), a.scale)
                };
                if scale > 18 {
                    return Err("intermediate decimal scale exceeds 18 places".into());
                }
                Ok(Term {
                    code: format!("({} {op} {})", a.code, b.code),
                    scale,
                    bound: bound.ok_or("arithmetic may exceed i64 for these PIC widths")?,
                })
            }
        }
    }
}

struct Term {
    code: String,
    scale: u32,
    bound: i64,
}
impl Term {
    fn rescale(&mut self, scale: u32) -> Result<()> {
        if self.scale == scale {
            return Ok(());
        }
        let factor = 10i64.pow(scale.abs_diff(self.scale));
        let op = if self.scale < scale {
            self.bound = self
                .bound
                .checked_mul(factor)
                .ok_or("decimal alignment may overflow i64")?;
            '*'
        } else {
            self.bound /= factor;
            '/'
        };
        self.code = format!("({} {op} {factor})", self.code);
        self.scale = scale;
        Ok(())
    }
}
fn align(a: &mut Term, b: &mut Term) -> Result<()> {
    let scale = a.scale.max(b.scale);
    a.rescale(scale)?;
    b.rescale(scale)
}
fn var(n: &str) -> String {
    format!("cob_{}", ident(n))
}

struct Condition(Expr, String, Expr);
impl Condition {
    fn eval(&self, p: &Program, v: &Values) -> bool {
        let (x, s) = self.0.eval(p, v);
        let (y, t) = self.2.eval(p, v);
        let a = x * 10i128.pow(t);
        let b = y * 10i128.pow(s);
        match self.1.as_str() {
            "==" => a == b,
            "!=" => a != b,
            ">" => a > b,
            "<" => a < b,
            ">=" => a >= b,
            "<=" => a <= b,
            _ => unreachable!(),
        }
    }
    fn emit(&self, p: &Program, init: bool) -> Result<String> {
        let mut a = self.0.emit(p, init)?;
        let mut b = self.2.emit(p, init)?;
        align(&mut a, &mut b)?;
        Ok(format!("{} {} {}", a.code, self.1, b.code))
    }
}
enum Repeat {
    Once,
    Times(Expr),
    Until(Condition),
}

enum Statement {
    Service(services::Op),
    File(files::Operation),
    Store(String, Expr),
    If(Condition, Vec<Statement>, Vec<Statement>),
    Perform(Repeat, Vec<Statement>),
    Call(String, Vec<String>, String),
}

struct Program {
    job: bool,
    text_initial: BTreeMap<String, String>,
    files: BTreeMap<String, files::File>,
    texts: BTreeMap<String, u32>,
    data_encoding: Encoding,
    id: String,
    callable: bool,
    using: Vec<String>,
    links: BTreeMap<String, Program>,
    paragraphs: BTreeMap<String, Vec<(usize, String)>>,
    budget: std::cell::Cell<usize>,
    fields: BTreeMap<String, Pic>,
    inputs: Vec<String>,
    result: String,
    initial: Values,
    body: Vec<Statement>,
    uses_status: bool,
}

/// The sampled reference results are in the same scaled units as the emitted function.
pub struct LiftedCobol {
    pub name: String,
    pub source: String,
    pub samples: Vec<(Vec<i64>, i64)>,
}

impl Program {
    fn eval(&self, block: &[Statement], vars: &mut Values, fuel: &mut usize) -> Result<()> {
        for stmt in block {
            *fuel = fuel
                .checked_sub(1)
                .ok_or("COBOL sample exceeds one million statements")?;
            match stmt {
                Statement::Service(_) => return Err("job services cannot be sampled".into()),
                Statement::File(_) => {
                    return Err("file programs cannot run during verification".into())
                }
                Statement::Store(n, e) => {
                    let p = &self.fields[n];
                    let (v, s) = e.eval(self, vars);
                    let x = v * 10i128.pow(p.scale) / 10i128.pow(s);
                    let x = (x % 10i128.pow(p.width)) as i64;
                    vars.insert(n.clone(), if p.signed { x } else { x.abs() });
                }
                Statement::If(test, yes, no) => {
                    self.eval(if test.eval(self, vars) { yes } else { no }, vars, fuel)?
                }
                Statement::Perform(mode, body) => match mode {
                    Repeat::Once => self.eval(body, vars, fuel)?,
                    Repeat::Times(n) => {
                        for _ in 0..n.eval(self, vars).0 {
                            self.eval(body, vars, fuel)?
                        }
                    }
                    Repeat::Until(test) => {
                        while !test.eval(self, vars) {
                            self.eval(body, vars, fuel)?
                        }
                    }
                },
                Statement::Call(name, args, out) => {
                    let callee = &self.links[name];
                    let mut local = callee.initial.clone();
                    for (n, arg) in callee.inputs.iter().zip(args) {
                        local.insert(n.clone(), vars[arg]);
                    }
                    callee.eval(&callee.body, &mut local, fuel)?;
                    vars.insert(out.clone(), local[&callee.result]);
                    vars.insert("RETURN-CODE".into(), 0);
                }
            }
        }
        Ok(())
    }

    fn emit(
        &self,
        block: &[Statement],
        out: &mut String,
        pad: &str,
        mut initialized: bool,
    ) -> Result<bool> {
        for stmt in block {
            match stmt {
                Statement::Store(n, e) => {
                    if self.inputs.contains(n) {
                        return Err(format!(
                            "write to USING input {n}, select a single output with --result"
                        ));
                    }
                    let p = &self.fields[n];
                    let mut term = e.emit(self, initialized)?;
                    term.rescale(p.scale)?;
                    let dest = var(n);
                    if n == "RETURN-CODE" && term.bound > p.max() {
                        return Err(
                            "RETURN-CODE may exceed the supported nine-digit status range".into(),
                        );
                    }
                    if term.bound > p.max() {
                        term.code = format!("({} % {})", term.code, p.max() + 1);
                    }
                    writeln!(out, "{pad}{dest} = {}", term.code).unwrap();
                    if !p.signed {
                        writeln!(out, "{pad}if {dest} < 0 {{ {dest} = -{dest} }}").unwrap();
                    }
                    initialized |= n == &self.result;
                }
                Statement::Service(op) => self.emit_service(op, out, pad)?,
                Statement::File(op) => self.emit_file(op, out, pad)?,
                Statement::Call(name, args, dst) => {
                    if self.inputs.contains(dst) || (!initialized && args.contains(&self.result)) {
                        return Err("invalid CALL input or output".into());
                    }
                    let arglist = args.iter().map(|n| var(n)).collect::<Vec<_>>().join(", ");
                    writeln!(out, "{pad}{} = {}({arglist})", var(dst), ident(name)).unwrap();
                    if self.uses_status || self.result == "RETURN-CODE" {
                        writeln!(out, "{pad}cob_return_code = 0").unwrap();
                    }
                    initialized |= dst == &self.result;
                }
                Statement::Perform(mode, body) => {
                    match mode {
                        Repeat::Once => {
                            initialized = self.emit(body, out, pad, initialized)?;
                            continue;
                        }
                        Repeat::Times(n) => {
                            let term = n.emit(self, initialized)?;
                            if term.scale != 0 {
                                return Err("PERFORM TIMES requires an integer".into());
                            }
                            writeln!(
                                out,
                                "{pad}for iteration_{} in 0..({}) {{",
                                pad.len(),
                                term.code
                            )
                            .unwrap();
                        }
                        Repeat::Until(test) => {
                            writeln!(out, "{pad}while !({}) {{", test.emit(self, initialized)?)
                                .unwrap()
                        }
                    }
                    self.emit(body, out, &format!("{pad}    "), initialized)?;
                    writeln!(out, "{pad}}}").unwrap();
                }
                Statement::If(test, yes, no) => {
                    writeln!(out, "{pad}if {} {{", test.emit(self, initialized)?).unwrap();
                    let inner = format!("{pad}    ");
                    let then_set = self.emit(yes, out, &inner, initialized)?;
                    if !no.is_empty() {
                        writeln!(out, "{pad}}} else {{").unwrap();
                    }
                    let else_set = self.emit(no, out, &inner, initialized)?;
                    initialized = then_set && else_set;
                    writeln!(out, "{pad}}}").unwrap();
                }
            }
        }
        Ok(initialized)
    }

    fn translate(&self, verify: bool) -> Result<LiftedCobol> {
        self.check_files()?;
        if self.job && (verify || self.callable) {
            return Err(
                "job services require a standalone program and fixture tests without --verify"
                    .into(),
            );
        }
        if verify && !self.files.is_empty() {
            return Err(
                "--verify does not run file I/O, lift without it and test on fixture data".into(),
            );
        }
        let effects = if self.files.is_empty() && !self.job {
            ""
        } else {
            " with !FS"
        };
        let program_id = &self.id;
        let callable = self.callable;
        let name = if callable {
            ident(program_id)
        } else {
            "main".to_owned()
        };
        let mut source =
            format!("// Lifted from {program_id}. Numeric values are scaled integers.\n");
        for (n, p) in &self.fields {
            if n != "RETURN-CODE" {
                writeln!(source, "// {} = {n}, {}", var(n), p.description()).unwrap();
            }
        }
        let params = self
            .inputs
            .iter()
            .map(|n| {
                let p = &self.fields[n];
                format!("{}: i64 in {}..={}", var(n), p.min(), p.max())
            })
            .collect::<Vec<_>>()
            .join(", ");
        writeln!(
            source,
            "// Result: {}, scale {}\nfn {name}({params}) -> i64{effects} {{",
            self.result, self.fields[&self.result].scale
        )
        .unwrap();
        if self.job {
            source.push_str("    mut job_data := arena_new(128)\n    defer arena_free(take job_data)\n    arena_push(inout job_data, 0)\n    mut job_rc := 0\n");
            for (name, file) in &self.files {
                if file.index.is_some() || file.group {
                    let id = ident(name);
                    writeln!(
                        source,
                        "    mut buf_{id} := arena_new({})\n    defer arena_free(take buf_{id})",
                        file.bytes
                    )
                    .unwrap();
                }
            }
        }
        for (n, width) in &self.texts {
            let field = var(n);
            let space = if self.data_encoding == Encoding::Utf8 {
                32
            } else {
                64
            };
            writeln!(
                source,
                "    mut {field} := arena_new({width})
    defer arena_free(take {field})
    for i in 0..{width} {{ arena_push(inout {field}, {space}) }}"
            )
            .unwrap();
            if let Some(value) = self.text_initial.get(n) {
                self.write_text(n, value, &mut source, "    ")?;
            }
        }
        for n in self.fields.keys().filter(|n| !self.inputs.contains(n)) {
            if n == "RETURN-CODE" && self.result != "RETURN-CODE" && !self.uses_status {
                continue;
            }
            // Preserve the PIC invariant across loop back-edges into linked calls.
            // Unsigned stores take the magnitude in a separate assignment.
            let pic = &self.fields[n];
            let range = if self.files.is_empty() && !self.links.is_empty() && pic.signed {
                format!(" in {}..={}", pic.min(), pic.max())
            } else {
                String::new()
            };
            writeln!(
                source,
                "    mut {}: i64{range} = {}",
                var(n),
                self.initial.get(n).unwrap_or(&0)
            )
            .unwrap();
        }
        if !self.emit(
            &self.body,
            &mut source,
            "    ",
            self.initial.contains_key(&self.result),
        )? {
            return Err(format!("{} must be assigned on every path", self.result));
        }
        writeln!(source, "    return {}\n}}", var(&self.result)).unwrap();
        for target in self.links.values() {
            source.push('\n');
            source.push_str(&target.translate(false)?.source);
        }
        check_generated(&source)?;
        if !verify {
            return Ok(LiftedCobol {
                name,
                source,
                samples: vec![],
            });
        }
        let mut vectors = BTreeSet::from([vec![0; self.inputs.len()]]);
        for (i, n) in self.inputs.iter().enumerate() {
            let p = &self.fields[n];
            for v in [p.min(), -1, 1, 10i64.pow(p.scale), p.max()] {
                if (p.min()..=p.max()).contains(&v) {
                    let mut row = vec![0; self.inputs.len()];
                    row[i] = v;
                    vectors.insert(row);
                }
            }
        }
        for upper in [false, true] {
            vectors.insert(
                self.inputs
                    .iter()
                    .map(|n| {
                        if upper {
                            self.fields[n].max()
                        } else {
                            self.fields[n].min()
                        }
                    })
                    .collect(),
            );
        }
        let samples = vectors
            .into_iter()
            .map(|args| {
                let mut vars = self.initial.clone();
                vars.extend(self.inputs.iter().cloned().zip(args.iter().copied()));
                self.eval(&self.body, &mut vars, &mut 1_000_000)?;
                Ok((args, vars[&self.result]))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(LiftedCobol {
            name,
            source,
            samples,
        })
    }
}

impl Tokens {
    fn field(&mut self, p: &Program) -> Result<String> {
        if !p.fields.contains_key(self.peek()) {
            return Err(self.error("undeclared numeric field"));
        }
        self.next()
    }
    fn atom(&mut self, p: &Program) -> Result<Expr> {
        if p.fields.contains_key(self.peek()) {
            return Ok(Expr::Field(self.next()?));
        }
        let negative = self.take("-");
        if !negative {
            self.take("+");
        }
        let mut v = literal(&self.next()?)?;
        if let Expr::Literal(n, _) = &mut v {
            if negative {
                *n = -*n
            }
        }
        Ok(v)
    }
    fn expr(&mut self, p: &Program, min: u8, depth: usize) -> Result<Expr> {
        if depth > 32 {
            return Err(self.error("expression nested too deeply"));
        }
        let start = self.pos;
        let mut left = if self.take("(") {
            let inner = self.expr(p, 0, depth + 1)?;
            self.need(")")?;
            inner
        } else {
            self.atom(p)?
        };
        loop {
            if self.pos - start > 128 {
                return Err(self.error("expression too long"));
            }
            let priority = match self.peek() {
                "+" | "-" => 1,
                "*" => 2,
                _ => break,
            };
            if priority < min {
                break;
            }
            let op = self.next()?.chars().next().unwrap();
            let right = self.expr(p, priority + 1, depth + 1)?;
            left = Expr::Binary(op, Box::new(left), Box::new(right));
        }
        Ok(left)
    }
    fn condition(&mut self, p: &Program) -> Result<Condition> {
        let a = self.expr(p, 0, 0)?;
        let op = match self.next()?.as_str() {
            "=" => "==",
            "<>" => "!=",
            ">" => ">",
            "<" => "<",
            ">=" => ">=",
            "<=" => "<=",
            _ => return Err(self.error("unsupported comparison")),
        };
        let b = self.expr(p, 0, 0)?;
        Ok(Condition(a, op.into(), b))
    }
    fn perform(&mut self, p: &Program, depth: usize) -> Result<Statement> {
        let paragraph = if p.paragraphs.contains_key(self.peek()) {
            Some(self.next()?)
        } else {
            None
        };
        let varying = if self.take("VARYING") {
            let n = self.field(p)?;
            self.need("FROM")?;
            let start = self.atom(p)?;
            self.need("BY")?;
            let step = self.atom(p)?;
            if self.peek() != "UNTIL" || p.fields[&n].scale != 0 {
                return Err(self.error("expected integral VARYING with UNTIL"));
            }
            Some((n, start, step))
        } else {
            None
        };
        let mode = if self.take("UNTIL") {
            Repeat::Until(self.condition(p)?)
        } else if self
            .words
            .get(self.pos + 1)
            .is_some_and(|(_, w)| w == "TIMES")
        {
            let n = self.atom(p)?;
            self.need("TIMES")?;
            Repeat::Times(n)
        } else if paragraph.is_some() {
            Repeat::Once
        } else {
            return Err(self.error("expected a paragraph, count TIMES or UNTIL"));
        };
        let mut body = if let Some(name) = paragraph {
            let mut t = Tokens {
                words: p.paragraphs[&name].clone(),
                pos: 0,
            };
            let body = t.block(p, depth + 1)?;
            if !t.peek().is_empty() {
                return Err(t.error("unmatched paragraph terminator"));
            }
            body
        } else {
            let body = self.block(p, depth + 1)?;
            self.need("END-PERFORM")?;
            body
        };
        if let Some((n, start, step)) = varying {
            let increment = Expr::Binary('+', Box::new(Expr::Field(n.clone())), Box::new(step));
            body.push(Statement::Store(n.clone(), increment));
            return Ok(Statement::Perform(
                Repeat::Once,
                vec![Statement::Store(n, start), Statement::Perform(mode, body)],
            ));
        }
        Ok(Statement::Perform(mode, body))
    }
    fn call(&mut self, p: &Program) -> Result<Statement> {
        let literal = self.next()?;
        if !literal.starts_with('"') {
            return self.dynamic_call(p, literal);
        }
        let name = literal.trim_matches('"').to_ascii_uppercase();
        let target = p
            .links
            .get(&name)
            .ok_or_else(|| format!("unresolved CALL {name}, supply --link file.cbl:OUTPUT"))?;
        self.need("USING")?;
        let mut args = Vec::new();
        for formal in &target.using {
            if self.take("BY") {
                self.need("REFERENCE")?;
            }
            let n = self.field(p)?;
            let a = &p.fields[&n];
            let b = &target.fields[formal];
            if (a.width, a.scale, a.signed, a.packed) != (b.width, b.scale, b.signed, b.packed) {
                return Err(format!(
                    "CALL {name}: incompatible PIC for {n} and {formal}"
                ));
            }
            args.push(n);
        }
        let dst = args.pop().ok_or("CALL needs a final output argument")?;
        if args.contains(&dst) {
            return Err("CALL output aliases an input".into());
        }
        self.take("END-CALL");
        Ok(Statement::Call(name, args, dst))
    }
    fn block(&mut self, p: &Program, depth: usize) -> Result<Vec<Statement>> {
        if depth > 32 {
            return Err(self.error("recursive or deeply nested statement"));
        }
        let mut block = Vec::new();
        loop {
            if depth == 0 && self.take(".") {
                continue;
            }
            p.budget.set(
                p.budget
                    .get()
                    .checked_sub(1)
                    .ok_or("recursive or excessively large PERFORM expansion")?,
            );
            let start = self.pos;
            let stmt = match self.peek() {
                "" | "GOBACK" | "STOP" | "END" | "EXIT" if depth == 0 => break,
                "ELSE" | "END-IF" | "END-PERFORM" | "END-READ" | "NOT" if depth != 0 => break,
                "EXEC" => Statement::Service(self.exec(p)?),
                "OPEN" | "READ" | "WRITE" | "CLOSE" | "REWRITE" | "DELETE" => {
                    if let Some(op) = self.index_op(p)? {
                        Statement::Service(op)
                    } else if matches!(self.peek(), "REWRITE" | "DELETE") {
                        return Err(self.error("expected an indexed file"));
                    } else {
                        Statement::File(self.file_op(p, depth)?)
                    }
                }
                "MOVE"
                    if self
                        .words
                        .get(self.pos + 1)
                        .is_some_and(|(_, w)| w.starts_with('"')) =>
                {
                    self.pos += 1;
                    let literal = self.next()?;
                    self.need("TO")?;
                    let n = self.name()?;
                    if !p.texts.contains_key(&n) {
                        return Err(self.error("expected PIC X"));
                    }
                    Statement::Service(services::Op::Text(n, literal.trim_matches('"').into()))
                }
                "" => break,
                "PERFORM" => {
                    self.pos += 1;
                    self.perform(p, depth)?
                }
                "CALL" => {
                    self.pos += 1;
                    self.call(p)?
                }
                "MOVE"
                    if self
                        .words
                        .get(self.pos + 1)
                        .is_some_and(|(_, n)| p.texts.contains_key(n)) =>
                {
                    self.pos += 1;
                    let src = self.name()?;
                    self.need("TO")?;
                    let dst = self.name()?;
                    if !p.texts.contains_key(&dst) {
                        return Err(self.error("expected a PIC X destination"));
                    }
                    Statement::File(files::Operation::MoveBytes(src, dst))
                }
                "MOVE" => {
                    self.pos += 1;
                    let v = self.atom(p)?;
                    self.need("TO")?;
                    Statement::Store(self.field(p)?, v)
                }
                "ADD" | "SUBTRACT" | "MULTIPLY" => {
                    let (op, sep) = match self.next()?.as_str() {
                        "ADD" => ('+', "TO"),
                        "SUBTRACT" => ('-', "FROM"),
                        _ => ('*', "BY"),
                    };
                    let operand = self.atom(p)?;
                    self.need(sep)?;
                    let base = self.atom(p)?;
                    let target = if self.take("GIVING") {
                        self.field(p)?
                    } else if let Expr::Field(n) = &base {
                        n.clone()
                    } else {
                        return Err(self.error("expected a receiving field"));
                    };
                    Statement::Store(target, Expr::Binary(op, Box::new(base), Box::new(operand)))
                }
                "COMPUTE" => {
                    self.pos += 1;
                    let field = self.field(p)?;
                    self.need("=")?;
                    Statement::Store(field, self.expr(p, 0, 0)?)
                }
                "IF" => {
                    self.pos += 1;
                    let test = self.condition(p)?;
                    self.take("THEN");
                    let yes = self.block(p, depth + 1)?;
                    let no = if self.take("ELSE") {
                        self.block(p, depth + 1)?
                    } else {
                        vec![]
                    };
                    self.need("END-IF")?;
                    Statement::If(test, yes, no)
                }
                _ => return Err(self.error("unsupported statement or clause")),
            };
            if self.pos - start > 256 && matches!(stmt, Statement::Store(..)) {
                return Err(self.error("statement too long"));
            }
            block.push(stmt);
        }
        if block.is_empty() {
            return Err(self.error("expected a statement"));
        }
        Ok(block)
    }
}

/// Lift a numeric batch program or a scalar, single-output subprogram.
/// A selected USING output becomes the return value, never an aliased input.
pub fn lift_cobol(source: &str, result: Option<&str>) -> Result<LiftedCobol> {
    parse_program(Tokens::new(source)?, result, BTreeMap::new())?.translate(true)
}

pub fn lift_cobol_file(
    path: &Path,
    result: Option<&str>,
    opts: &SourceOptions,
    verify: bool,
) -> Result<LiftedCobol> {
    let mut links = BTreeMap::new();
    for (file, out) in &opts.links {
        let module = parse_program(opts.tokens(file)?, Some(out), BTreeMap::new())?;
        if !module.callable || module.using.last() != Some(&module.result) || module.uses_status {
            return Err(format!(
                "{} requires a final USING output and implicit success status",
                module.id
            ));
        }
        if links.insert(module.id.clone(), module).is_some() {
            return Err("duplicate external program".into());
        }
    }
    let mut program = parse_program(opts.tokens(path)?, result, links)?;
    program.data_encoding = opts.data_encoding;
    program.translate(verify)
}

fn parse_program(
    mut t: Tokens,
    result: Option<&str>,
    links: BTreeMap<String, Program>,
) -> Result<Program> {
    if !t.take("ID") {
        t.need("IDENTIFICATION")?;
    }
    t.need("DIVISION")?;
    t.need(".")?;
    t.need("PROGRAM-ID")?;
    t.need(".")?;
    let id = t.name()?;
    t.need(".")?;
    let mut p = Program {
        job: t.words.iter().enumerate().any(|(i, (_, w))| {
            matches!(w.as_str(), "EXEC" | "INDEXED")
                || w == "CALL" && t.words.get(i + 1).is_some_and(|(_, s)| !s.starts_with('"'))
        }),
        text_initial: BTreeMap::new(),
        files: BTreeMap::new(),
        texts: BTreeMap::new(),
        data_encoding: Encoding::Utf8,
        id: id.clone(),
        callable: false,
        using: vec![],
        links,
        paragraphs: BTreeMap::new(),
        budget: std::cell::Cell::new(50000),
        fields: BTreeMap::new(),
        inputs: vec![],
        result: result.unwrap_or("RETURN-CODE").to_ascii_uppercase(),
        initial: Values::new(),
        body: vec![],
        uses_status: t.words.iter().any(|(_, w)| w == "RETURN-CODE"),
    };
    t.environment(&mut p)?;
    let mut linkage = BTreeSet::new();
    if t.take("DATA") {
        t.need("DIVISION")?;
        t.need(".")?;
        t.descriptions(&mut p)?;
        for section in ["WORKING-STORAGE", "LINKAGE"] {
            if !t.take(section) {
                continue;
            }
            t.need("SECTION")?;
            t.need(".")?;
            while !matches!(t.peek(), "LINKAGE" | "PROCEDURE") {
                if t.take("EXEC") {
                    for word in ["SQL", "INCLUDE", "SQLCA", "END-EXEC", "."] {
                        t.need(word)?;
                    }
                    continue;
                }
                if !matches!(t.level()?, 1 | 77) {
                    return Err(t.error("expected scalar 01 or 77 field"));
                }
                let name = t.name()?;
                if matches!(
                    name.as_str(),
                    "RETURN-CODE" | "ZERO" | "ZEROS" | "ZEROES" | "FILLER"
                ) || p.fields.contains_key(&name)
                    || p.texts.contains_key(&name)
                {
                    return Err(t.error("duplicate or reserved name"));
                }
                if t.peek() == "." && section == "WORKING-STORAGE" && p.job {
                    let mut group = files::File {
                        group: true,
                        ..Default::default()
                    };
                    t.record(&mut p, &mut group, name.clone())?;
                    if p.files.insert(name, group).is_some() {
                        return Err(t.error("duplicate record group"));
                    }
                    continue;
                }
                let pic = t.picture()?;
                if pic.alpha {
                    if section != "WORKING-STORAGE" || pic.width > 1048576 {
                        return Err(t.error("expected a bounded working-storage PIC X"));
                    }
                    if t.take("VALUE") {
                        t.take("IS");
                        let value = t.next()?;
                        if !value.starts_with('"') {
                            return Err(t.error("expected quoted text"));
                        }
                        p.text_initial
                            .insert(name.clone(), value.trim_matches('"').into());
                    }
                    t.need(".")?;
                    p.texts.insert(name, pic.width);
                    continue;
                }
                p.fields.insert(name.clone(), pic.clone());
                if section == "LINKAGE" {
                    linkage.insert(name);
                } else {
                    let mut initial = 0;
                    if t.take("VALUE") {
                        t.take("IS");
                        let Expr::Literal(n, s) = t.atom(&p)? else {
                            return Err(t.error("expected initial literal"));
                        };
                        let scaled = n as i128 * 10i128.pow(pic.scale);
                        let base = 10i128.pow(s);
                        if scaled % base != 0
                            || !(pic.min() as i128..=pic.max() as i128).contains(&(scaled / base))
                        {
                            return Err(t.error("VALUE does not fit PIC"));
                        }
                        initial = (scaled / base) as i64;
                    }
                    p.initial.insert(name, initial);
                }
                t.need(".")?;
            }
        }
    }
    if p.job && !p.fields.contains_key("SQLCODE") {
        p.fields.insert(
            "SQLCODE".into(),
            Pic {
                width: 9,
                scale: 0,
                signed: true,
                alpha: false,
                packed: false,
                text: "S9(9)".into(),
            },
        );
        p.initial.insert("SQLCODE".into(), 0);
    }
    t.need("PROCEDURE")?;
    t.need("DIVISION")?;
    let callable = t.take("USING");
    p.callable = callable;
    if callable {
        if matches!(t.peek(), "." | "RETURNING") {
            return Err(t.error("empty USING list"));
        }
        while !matches!(t.peek(), "." | "RETURNING") {
            if t.take("BY") {
                t.need("REFERENCE")?;
            }
            let n = t.field(&p)?;
            if !linkage.remove(&n) {
                return Err(t.error("duplicate USING argument or missing LINKAGE item"));
            }
            p.using.push(n.clone());
            if n != p.result {
                p.inputs.push(n)
            }
        }
        if p.inputs.len() > 8 {
            return Err(t.error("at most eight inputs supported"));
        }
    }
    if t.take("RETURNING") {
        let n = t.field(&p)?;
        if !linkage.remove(&n) || (result.is_some() && p.result != n) {
            return Err(t.error("invalid or conflicting RETURNING output"));
        }
        p.result = n;
    }
    if !linkage.is_empty() {
        return Err(t.error("unbound LINKAGE field"));
    }
    t.need(".")?;
    // Treat RETURN-CODE as a signed status. Refuse out-of-range assignments
    // instead of relying on platform-specific binary register truncation.
    p.fields.insert(
        "RETURN-CODE".into(),
        Pic {
            width: 9,
            scale: 0,
            signed: true,
            alpha: false,
            packed: false,
            text: "S9(9)".into(),
        },
    );
    p.initial.insert("RETURN-CODE".into(), 0);
    if !p.fields.contains_key(&p.result) {
        return Err(format!("unknown --result field {}", p.result));
    }
    // A terminating GOBACK/STOP RUN separates the entry body from the
    // out-of-line paragraphs. Expand only explicitly performed paragraphs.
    if let Some(i) = t.words[t.pos..]
        .iter()
        .position(|(_, w)| matches!(w.as_str(), "GOBACK" | "STOP" | "EXIT"))
    {
        let at = t.pos + i;
        let end = at + if t.words[at].1 == "GOBACK" { 2 } else { 3 };
        if end < t.words.len() && t.words[end].1 != "END" {
            let mut tail = Tokens {
                words: t.words.split_off(end),
                pos: 0,
            };
            while !matches!(tail.peek(), "" | "END") {
                let name = tail.name()?;
                tail.need(".")?;
                let mut body = Vec::new();
                while tail.peek() != "." {
                    let line = tail.words.get(tail.pos).map_or(0, |t| t.0);
                    body.push((line, tail.next()?));
                }
                tail.need(".")?;
                if p.paragraphs.insert(name, body).is_some() {
                    return Err("duplicate paragraph".into());
                }
            }
            t.words.extend_from_slice(&tail.words[tail.pos..]);
        }
    }
    p.body = t.block(&p, 0)?;
    if t.take("STOP") {
        if callable {
            return Err(t.error("STOP RUN terminates the caller, use GOBACK for a subprogram"));
        }
        t.need("RUN")?;
        t.need(".")?;
    } else if t.take("EXIT") {
        t.need("PROGRAM")?;
        t.need(".")?;
    } else if t.take("GOBACK") {
        t.need(".")?;
    } else if t.words[t.pos - 1].1 != "." {
        return Err(t.error("expected a terminating period"));
    }
    if t.take("END") {
        t.need("PROGRAM")?;
        t.need(&id)?;
        t.need(".")?;
    }
    if !t.peek().is_empty() {
        return Err(t.error("unexpected trailing statement"));
    }
    Ok(p)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copybook_pic_widths_and_offsets() {
        let s=import_copybook("01 FIRST-ROW. 02 A PIC XX. 02 B PIC S9(4)V9(2) USAGE IS PACKED-DECIMAL. 02 C PIC 999.\n01 SECOND-ROW. 05 D PIC 9.").unwrap();
        assert!(s.contains("B at byte 2, PIC S9(4)V9(2) COMP-3, 4 bytes, scale 2"));
        assert!(s.contains("C at byte 6"));
        assert!(s.contains("D at byte 0"));
        for field in [
            "PIC 9(0)",
            "PIC SXX",
            "PIC X COMP-3",
            "PIC 9(19)",
            "PIC 9 OCCURS 4 TIMES",
            "REDEFINES B PIC X",
            "PIC ZZZ9",
            "PIC 9 COMP",
        ] {
            assert!(
                import_copybook(&format!("01 REC. 05 A {field}.")).is_err(),
                "{field}"
            );
        }
    }

    #[test]
    fn fixed_format_honors_sequence_numbers_comments_and_identification_area() {
        let src=format!("000001 IDENTIFICATION DIVISION.\n000002* comment\n000003 PROGRAM-ID. FIXED-TEST.\n000004 PROCEDURE DIVISION.\n{:<72}12345678\n000006     STOP RUN.","000005     MOVE 42 TO RETURN-CODE.");
        let lifted = lift_cobol(&src, None).unwrap();
        assert_eq!(lifted.samples, vec![(vec![], 42)]);
        assert!(lift_cobol(&src.replace("000002*", "000002-"), None).is_err());
    }

    #[test]
    fn linkage_outputs_must_be_definite_and_inputs_are_read_only() {
        let src = include_str!("../../../examples/cobol/settle.cbl");
        assert!(lift_cobol(src, None).is_err());
        assert!(lift_cobol(src, Some("unknown")).is_err());
        let uninit = src.replace("move balance-chf to closing-chf", "");
        assert!(lift_cobol(&uninit, Some("closing-chf"))
            .err()
            .unwrap()
            .contains("read before assignment"));
        let partial = uninit.replace(
            "subtract debit-chf from closing-chf",
            "move balance-chf to closing-chf",
        );
        assert!(lift_cobol(&partial, Some("closing-chf"))
            .err()
            .unwrap()
            .contains("every path"));
        let lifted = lift_cobol(
            &src.replace("fee-chf closing-chf.", "fee-chf returning closing-chf."),
            None,
        )
        .unwrap();
        assert_eq!(lifted.name, "settle_chf");
        assert_eq!(lifted.samples.len(), 13);
    }

    #[test]
    fn arithmetic_bounds_and_unsigned_receivers() {
        let src = "id division. program-id. calc. data division. working-storage section.
01 A PIC S9(3)V99 VALUE -9.99. 01 B PIC 9(2)V9.
procedure division. multiply 2 by A giving B. goback.";
        assert_eq!(
            lift_cobol(src, Some("B")).unwrap().samples,
            vec![(vec![], 199)]
        );
        let big = src
            .replace("S9(3)", "S9(16)")
            .replace("multiply 2", "multiply 10");
        assert!(lift_cobol(&big, Some("B"))
            .err()
            .unwrap()
            .contains("exceed i64"));
        assert!(lift_cobol(&src.replace("-9.99", "-9.991"), Some("B")).is_err());
    }
}
