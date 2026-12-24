//! Translate fixed-record sequential files to Apsis !FS operations.
//! Only the generated main may touch data files. Lifting never opens them.
use super::*;

#[derive(Default)]
pub(super) struct File {
    pub(super) index: Option<(String, String)>,
    pub(super) group: bool,
    pub(super) path: String,
    pub(super) record: String,
    pub(super) fields: Vec<String>,
    pub(super) bytes: u32,
}

pub(super) enum Operation {
    MoveBytes(String, String),
    Open(Vec<(String, bool)>),
    Close(Vec<String>),
    Read(String, Vec<Statement>, Vec<Statement>),
    Write(String),
}

impl Tokens {
    pub(super) fn environment(&mut self, p: &mut Program) -> Result<()> {
        if !self.take("ENVIRONMENT") {
            return Ok(());
        }
        for token in [
            "DIVISION",
            ".",
            "INPUT-OUTPUT",
            "SECTION",
            ".",
            "FILE-CONTROL",
            ".",
        ] {
            self.need(token)?;
        }
        while self.take("SELECT") {
            let name = self.name()?;
            self.need("ASSIGN")?;
            self.take("TO");
            let literal = self.next()?;
            let path = literal.trim_matches('"');
            if path.is_empty()
                || path.starts_with('.')
                || !path
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
            {
                return Err(self.error("ASSIGN requires a quoted local file name"));
            }
            let indexed = if self.take("ORGANIZATION") {
                self.take("IS");
                if self.take("INDEXED") {
                    true
                } else {
                    self.need("SEQUENTIAL")?;
                    false
                }
            } else {
                false
            };
            let index = if indexed {
                self.need("ACCESS")?;
                self.take("MODE");
                self.take("IS");
                self.need("RANDOM")?;
                self.need("RECORD")?;
                self.need("KEY")?;
                self.take("IS");
                let key = self.name()?;
                self.take("FILE");
                self.need("STATUS")?;
                self.take("IS");
                Some((key, self.name()?))
            } else {
                if !literal.starts_with('"') {
                    return Err(self.error("sequential files require a quoted file name"));
                }
                if self.take("ACCESS") {
                    self.take("MODE");
                    self.take("IS");
                    self.need("SEQUENTIAL")?;
                }
                None
            };
            self.need(".")?;
            if p.files.values().any(|f| f.path.eq_ignore_ascii_case(path))
                || p.files
                    .insert(
                        name,
                        File {
                            path: path.into(),
                            index,
                            ..File::default()
                        },
                    )
                    .is_some()
            {
                return Err(self.error("duplicate file or ASSIGN path"));
            }
        }
        Ok(())
    }

    pub(super) fn descriptions(&mut self, p: &mut Program) -> Result<()> {
        if !self.take("FILE") {
            return Ok(());
        }
        self.need("SECTION")?;
        self.need(".")?;
        while self.take("FD") {
            let name = self.name()?;
            self.need(".")?;
            self.need("01")?;
            let record = self.name()?;
            if p.files.values().any(|f| f.record == record) {
                return Err(self.error("duplicate record"));
            }
            let mut file = p.files.remove(&name).ok_or("FD without SELECT")?;
            if !file.record.is_empty() {
                return Err(self.error("duplicate FD"));
            }
            self.record(p, &mut file, record)?;
            p.files.insert(name, file);
        }
        Ok(())
    }

    pub(super) fn record(
        &mut self,
        p: &mut Program,
        file: &mut File,
        record: String,
    ) -> Result<()> {
        file.record = record.clone();
        let group = self.take(".");
        let mut level = None;
        loop {
            let field = if group {
                let child = self.level()?;
                if !(2..=49).contains(&child) || *level.get_or_insert(child) != child {
                    return Err(self.error("expected a flat FD record"));
                }
                self.name()?
            } else {
                record.clone()
            };
            let pic = self.picture()?;
            if p.texts.contains_key(&field)
                || field == "RETURN-CODE"
                || field == "FILLER"
                || p.fields.contains_key(&field)
            {
                return Err(self.error("FD requires distinct named fields"));
            }
            self.need(".")?;
            file.bytes = file
                .bytes
                .checked_add(pic.bytes())
                .filter(|n| *n <= 1048576)
                .ok_or("FD exceeds one MiB")?;
            file.fields.push(field.clone());
            if pic.alpha {
                p.texts.insert(field, pic.width);
            } else {
                p.initial.insert(field.clone(), 0);
                p.fields.insert(field, pic);
            }
            if !group
                || self.peek().parse::<u8>().is_err()
                || matches!(self.peek(), "01" | "1" | "77")
            {
                break;
            }
        }
        Ok(())
    }

    pub(super) fn file_op(&mut self, p: &Program, depth: usize) -> Result<Operation> {
        let verb = self.next()?;
        let mut file_name = || -> Result<String> {
            let name = self.name()?;
            if !p.files.contains_key(&name)
                || p.files[&name].index.is_some()
                || p.files[&name].group
            {
                return Err(self.error("file is not declared"));
            }
            Ok(name)
        };
        match verb.as_str() {
            "OPEN" => {
                let mut all = vec![];
                loop {
                    let output = if self.take("INPUT") {
                        false
                    } else {
                        self.need("OUTPUT")?;
                        true
                    };
                    if !p.files.contains_key(self.peek()) {
                        return Err(self.error("expected file name"));
                    }
                    while p.files.contains_key(self.peek()) {
                        if p.files[self.peek()].index.is_some() || p.files[self.peek()].group {
                            return Err(self.error("use separate OPEN for indexed files"));
                        }
                        all.push((self.next()?, output));
                    }
                    if !matches!(self.peek(), "OUTPUT" | "INPUT") {
                        break;
                    }
                }
                Ok(Operation::Open(all))
            }
            "CLOSE" => {
                let mut all = vec![file_name()?];
                while p.files.contains_key(self.peek()) {
                    all.push(self.next()?);
                }
                Ok(Operation::Close(all))
            }
            "READ" => {
                let name = file_name()?;
                self.take("AT");
                self.need("END")?;
                let eof = self.block(p, depth + 1)?;
                let data = if self.take("NOT") {
                    self.take("AT");
                    self.need("END")?;
                    self.block(p, depth + 1)?
                } else {
                    vec![]
                };
                self.need("END-READ")?;
                Ok(Operation::Read(name, eof, data))
            }
            "WRITE" => {
                let record = self.name()?;
                let (name, _) = p
                    .files
                    .iter()
                    .find(|(_, f)| f.record == record && !f.group && f.index.is_none())
                    .ok_or("unknown WRITE record")?;
                Ok(Operation::Write(name.clone()))
            }
            _ => unreachable!(),
        }
    }
}

impl Pic {
    pub(super) fn bytes(&self) -> u32 {
        if self.packed {
            self.width / 2 + 1
        } else {
            self.width
        }
    }
}

impl Program {
    // A single, unconditional OPEN/CLOSE lifetime per file prevents using an
    // uninitialized buffer or silently losing the output of a second OPEN.
    pub(super) fn check_files(&self) -> Result<()> {
        self.check_indexes()?;
        if self.files.is_empty() {
            return Ok(());
        }
        if self.callable || self.files.values().any(|f| f.fields.is_empty()) {
            return Err(
                "file processing requires a batch program and an FD for every SELECT".into(),
            );
        }
        fn check(
            body: &[Statement],
            open: &mut BTreeMap<String, bool>,
            closed: &mut BTreeSet<String>,
            root: bool,
        ) -> Result<()> {
            for s in body {
                match s {
                    Statement::File(Operation::MoveBytes(..)) => {}
                    Statement::File(Operation::Open(files)) if root => {
                        for (name, output) in files {
                            if closed.contains(name) || open.insert(name.clone(), *output).is_some()
                            {
                                return Err(format!("repeated OPEN {name}"));
                            }
                        }
                    }
                    Statement::File(Operation::Close(files)) if root => {
                        for name in files {
                            if open.remove(name).is_none() {
                                return Err(format!("CLOSE before OPEN {name}"));
                            }
                            closed.insert(name.clone());
                        }
                    }
                    Statement::File(Operation::Read(n, e, d)) => {
                        if open.get(n) != Some(&false) {
                            return Err(format!("READ requires OPEN INPUT {n}"));
                        }
                        check(e, open, closed, false)?;
                        check(d, open, closed, false)?;
                    }
                    Statement::File(Operation::Write(n)) => {
                        if open.get(n) != Some(&true) {
                            return Err(format!("WRITE requires OPEN OUTPUT {n}"));
                        }
                    }
                    Statement::File(_) => return Err("OPEN and CLOSE must be unconditional".into()),
                    Statement::Perform(_, body) => check(body, open, closed, false)?,
                    Statement::If(_, a, b) => {
                        check(a, open, closed, false)?;
                        check(b, open, closed, false)?;
                    }
                    _ => {}
                }
            }
            Ok(())
        }
        let mut open = BTreeMap::new();
        check(&self.body, &mut open, &mut BTreeSet::new(), true)?;
        if !open.is_empty() {
            return Err("missing CLOSE".into());
        }
        Ok(())
    }

    fn digit(&self) -> i64 {
        if self.data_encoding == Encoding::Utf8 {
            48
        } else {
            240
        }
    }

    pub(super) fn emit_file(&self, op: &Operation, out: &mut String, pad: &str) -> Result<()> {
        match op {
            Operation::MoveBytes(src, dst) => {
                let (s, d) = (var(src), var(dst));
                let (size, len) = (self.texts[src], self.texts[dst]);
                let space = if self.data_encoding == Encoding::Utf8 {
                    32
                } else {
                    64
                };
                writeln!(
                    out,
                    "{pad}for i in 0..{len} {{
{pad}    b := if i < {size} {{ arena_get({s}, i) }} else {{ {space} }}
{pad}    arena_set(inout {d}, i, b)
{pad}}}"
                )
                .unwrap();
            }
            Operation::Open(files) => {
                for (name, output) in files {
                    let f = &self.files[name];
                    let id = ident(name);
                    writeln!(out,"{pad}mut buf_{id} := arena_new(1048576)\n{pad}defer arena_free(take buf_{id})").unwrap();
                    if !output {
                        writeln!(
                            out,
                            "{pad}mut pos_{id} := 0
{pad}size_{id} := fs_read_len(\"{path}\")
{pad}if size_{id} < 0 || size_{id} > 1048576 || size_{id} % {width} != 0 {{ return -1 }}
{pad}if fs_read_arena_u8(\"{path}\", inout buf_{id}) != size_{id} {{ return -1 }}",
                            path = f.path,
                            width = f.bytes
                        )
                        .unwrap();
                    }
                }
            }
            Operation::Close(names) => {
                for name in names {
                    let output=self.body.iter().any(|s|matches!(s,Statement::File(Operation::Open(files)) if files.iter().any(|(n,write)|n==name && *write)));
                    if output {
                        let id = ident(name);
                        writeln!(out,"{pad}if fs_write_arena_u8(\"{}\", inout buf_{id}) != arena_len(buf_{id}) {{ return -3 }}",self.files[name].path).unwrap();
                    }
                }
            }
            Operation::Read(name, eof, data) => {
                let id = ident(name);
                writeln!(out, "{pad}if pos_{id} == size_{id} {{").unwrap();
                let inner = format!("{pad}    ");
                self.emit(eof, out, &inner, true)?;
                writeln!(out, "{pad}}} else {{").unwrap();
                self.unpack_record(name, out, &inner)?;
                self.emit(data, out, &inner, true)?;
                writeln!(out, "{pad}}}").unwrap();
            }
            Operation::Write(name) => {
                let id = ident(name);
                let f = &self.files[name];
                writeln!(
                    out,
                    "{pad}if arena_len(buf_{id}) + {} > 1048576 {{ return -3 }}",
                    f.bytes
                )
                .unwrap();
                self.pack_record(name, out, pad)?;
            }
        }
        Ok(())
    }

    pub(super) fn pack_record(&self, name: &str, out: &mut String, pad: &str) -> Result<()> {
        let id = ident(name);
        let f = &self.files[name];
        let digit = self.digit();
        for n in &f.fields {
            if let Some(width) = self.texts.get(n) {
                writeln!(
                    out,
                    "{pad}for i in 0..{width} {{ arena_push(inout buf_{id}, arena_get({}, i)) }}",
                    var(n)
                )
                .unwrap();
                continue;
            }
            let p = &self.fields[n];
            let field = var(n);
            if p.packed {
                let mag = format!("(if {field} < 0 {{ -{field} }} else {{ {field} }})");
                for i in (1..p.bytes()).rev() {
                    let div = 10i64.pow(2 * i - 1);
                    writeln!(out,"{pad}arena_push(inout buf_{id}, (({mag} / {div}) / 10 % 10) * 16 + ({mag} / {div}) % 10)").unwrap();
                }
                let sign = if p.signed {
                    format!("(if {field} < 0 {{ 13 }} else {{ 12 }})")
                } else {
                    "15".into()
                };
                writeln!(
                    out,
                    "{pad}arena_push(inout buf_{id}, ({mag} % 10) * 16 + {sign})"
                )
                .unwrap();
            } else {
                if p.signed && self.data_encoding == Encoding::Utf8 {
                    return Err("signed DISPLAY files require EBCDIC, or use COMP-3".into());
                }
                let magnitude = if p.signed {
                    format!("(if {field} < 0 {{ -{field} }} else {{ {field} }})")
                } else {
                    field.clone()
                };
                for i in (0..p.width).rev() {
                    let zone = if i == 0 && p.signed {
                        format!("(if {field} < 0 {{ 208 }} else {{ 192 }})")
                    } else {
                        digit.to_string()
                    };
                    writeln!(
                        out,
                        "{pad}arena_push(inout buf_{id}, {zone} + ({magnitude} / {}) % 10)",
                        10i64.pow(i)
                    )
                    .unwrap();
                }
            }
        }

        Ok(())
    }

    pub(super) fn unpack_record(&self, name: &str, out: &mut String, inner: &str) -> Result<()> {
        let id = ident(name);
        let digit = self.digit();
        for n in &self.files[name].fields {
            if let Some(width) = self.texts.get(n) {
                writeln!(
                    out,
                    "{inner}for i in 0..{width} {{
{inner}    arena_set(inout {}, i, arena_get(buf_{id}, pos_{id}))
{inner}    pos_{id} += 1
{inner}}}",
                    var(n)
                )
                .unwrap();
                continue;
            }
            let p = &self.fields[n];
            let field = var(n);
            writeln!(out, "{inner}{field} = 0").unwrap();
            if p.packed {
                let count = p.bytes();
                let limit = if p.width.is_multiple_of(2) { 16 } else { 256 };
                let sign = if p.signed {
                    "if lo == 13 || lo == 11 { neg = 1 } else { if lo < 10 { return -2 } }"
                } else {
                    "if lo != 15 { return -2 }"
                };
                writeln!(
                    out,
                    "{inner}for j in 0..{count} {{
{inner}    b := arena_get(buf_{id}, pos_{id})
{inner}    pos_{id} += 1
{inner}    if b / 16 > 9 || (j == 0 && b >= {limit}) {{ return -2 }}
{inner}    {field} = {field} * 10 + b / 16
{inner}    lo := b % 16
{inner}    if j + 1 == {count} {{
{inner}        mut neg := 0
{inner}        {sign}
{inner}        if neg == 1 {{ {field} = -{field} }}
{inner}    }} else {{
{inner}        if lo > 9 {{ return -2 }}
{inner}        {field} = {field} * 10 + lo
{inner}    }}
{inner}}}"
                )
                .unwrap();
            } else {
                if p.signed && self.data_encoding == Encoding::Utf8 {
                    return Err("signed DISPLAY files require EBCDIC, or use COMP-3".into());
                }
                writeln!(
                    out,
                    "{inner}for j in 0..{} {{
{inner}    d := arena_get(buf_{id}, pos_{id}) - {digit}
{inner}    if d < 0 || d > 9 {{ return -2 }}
{inner}    {field} = {field} * 10 + d
{inner}    pos_{id} += 1
{inner}}}",
                    p.width - u32::from(p.signed)
                )
                .unwrap();
                if p.signed {
                    // EBCDIC trailing overpunch. Accept all IBM sign zones on input.
                    writeln!(
                        out,
                        "{inner}zone_{field} := arena_get(buf_{id}, pos_{id})
{inner}pos_{id} += 1
{inner}if zone_{field} < 160 || zone_{field} % 16 > 9 {{ return -2 }}
{inner}{field} = {field} * 10 + zone_{field} % 16
{inner}if zone_{field} / 16 == 11 || zone_{field} / 16 == 13 {{ {field} = -{field} }}"
                    )
                    .unwrap();
                }
            }
        }

        Ok(())
    }
}
