//! Translate job services to explicit, effect-checked requests. No user SQL
//! strings or executable paths are passed through to the host.
use super::*;

pub(super) enum Op {
    Text(String, String),
    Dynamic(String, Vec<String>, String, Option<(String, Expr)>),
    Index(String, String),
    Cics {
        verb: String,
        file: String,
        group: String,
        key: Option<String>,
        resp: String,
    },
    Sql {
        verb: String,
        table: String,
        key: String,
        value: Option<String>,
    },
    Sync(String, bool),
}

fn signature(p: &Program, names: &[String]) -> String {
    names
        .iter()
        .map(|n| {
            let f = &p.fields[n];
            format!(
                "{}.{}.{}.{}",
                f.width,
                f.scale,
                u8::from(f.signed),
                u8::from(f.packed)
            )
        })
        .collect::<Vec<_>>()
        .join(",")
}

/// Validate both the module and its ABI before making it available for late binding.
pub fn load_module(
    path: &Path,
    output: &str,
    options: &SourceOptions,
) -> Result<(String, String, LiftedCobol)> {
    module_from_tokens(options.tokens(path)?, output)
}

pub fn load_module_source(source: &str, output: &str) -> Result<(String, String, LiftedCobol)> {
    module_from_tokens(Tokens::new(source)?, output)
}
pub fn lift_job_source(source: &str) -> Result<LiftedCobol> {
    parse_program(Tokens::new(source)?, None, BTreeMap::new())?.translate(false)
}
fn module_from_tokens(tokens: Tokens, output: &str) -> Result<(String, String, LiftedCobol)> {
    let p = parse_program(tokens, Some(output), BTreeMap::new())?;
    if !p.callable || p.using.last() != Some(&p.result) || p.uses_status {
        return Err(
            "dynamic module requires a final USING output and implicit success status".into(),
        );
    }
    Ok((p.id.clone(), signature(&p, &p.using), p.translate(false)?))
}

impl Tokens {
    pub(super) fn dynamic_call(&mut self, p: &Program, name: String) -> Result<Statement> {
        if !matches!(p.texts.get(&name), Some(1..=64)) {
            return Err(self.error("CALL identifier requires PIC X(1..64)"));
        }
        self.need("USING")?;
        let mut args = vec![];
        while p.fields.contains_key(self.peek()) || self.peek() == "BY" {
            if self.take("BY") {
                self.need("REFERENCE")?;
            }
            args.push(self.field(p)?);
        }
        let dst = args.pop().ok_or("CALL requires an output")?;
        if args.len() > 8 || args.contains(&dst) {
            return Err(self.error("expected up to eight inputs and a distinct output"));
        }
        let handler = if self.take("ON") {
            self.need("EXCEPTION")?;
            self.need("MOVE")?;
            let value = self.atom(p)?;
            self.need("TO")?;
            Some((self.field(p)?, value))
        } else {
            None
        };
        self.need("END-CALL")?;
        Ok(Statement::Service(Op::Dynamic(name, args, dst, handler)))
    }

    pub(super) fn index_op(&mut self, p: &Program) -> Result<Option<Op>> {
        let verb = self.peek();
        let write = matches!(verb, "WRITE" | "REWRITE");
        let offset = if verb == "OPEN" { 2 } else { 1 };
        let Some((_, target)) = self.words.get(self.pos + offset) else {
            return Ok(None);
        };
        let Some((name, f)) = p.files.iter().find(|(n, f)| {
            f.index.is_some()
                && if write {
                    &f.record == target
                } else {
                    *n == target
                }
        }) else {
            return Ok(None);
        };
        let mut op = self.next()?;
        if op == "OPEN" {
            let mode = self.next()?;
            if !matches!(mode.as_str(), "INPUT" | "I-O" | "OUTPUT") {
                return Err(self.error("expected INPUT, OUTPUT or I-O"));
            }
            op = format!("OPEN-{mode}");
        }
        self.need(if write { &f.record } else { name })?;
        match op.as_str() {
            "READ" => {
                if self.take("KEY") {
                    self.take("IS");
                    self.need(&f.index.as_ref().unwrap().0)?;
                }
                self.take("END-READ");
            }
            "DELETE" => {
                self.take("RECORD");
                self.take("END-DELETE");
            }
            "WRITE" | "REWRITE" => {
                self.take(&format!("END-{op}"));
            }
            _ => {}
        }
        Ok(Some(Op::Index(op, name.clone())))
    }

    pub(super) fn exec(&mut self, p: &Program) -> Result<Op> {
        self.need("EXEC")?;
        let sql = self.take("SQL");
        if !sql {
            self.need("CICS")?
        }
        let verb = self.next()?;
        let op = if sql && matches!(verb.as_str(), "COMMIT" | "ROLLBACK") {
            self.take("WORK");
            Op::Sync(verb, true)
        } else if sql {
            self.sql(p, verb)?
        } else if verb == "SYNCPOINT" {
            Op::Sync(
                if self.take("ROLLBACK") {
                    "ROLLBACK"
                } else {
                    "COMMIT"
                }
                .into(),
                false,
            )
        } else if verb == "RETURN" {
            if self
                .words
                .get(self.pos + 1..)
                .unwrap_or_default()
                .iter()
                .any(|(_, w)| {
                    !matches!(w.as_str(), "." | "GOBACK" | "END" | "PROGRAM") && w != &p.id
                })
            {
                return Err(self.error("only final EXEC CICS RETURN supported"));
            }
            Op::Sync("COMMIT".into(), false)
        } else {
            self.cics(p, verb)?
        };
        self.need("END-EXEC")?;
        Ok(op)
    }

    fn cics(&mut self, p: &Program, mut verb: String) -> Result<Op> {
        if !matches!(verb.as_str(), "READ" | "WRITE" | "REWRITE" | "DELETE") {
            return Err(self.error("unsupported CICS request"));
        }
        let mut opts = BTreeMap::new();
        while self.peek() != "END-EXEC" {
            if verb == "READ" && self.take("UPDATE") {
                verb = "READ-UPDATE".into();
                continue;
            }
            let option = self.name()?;
            self.need("(")?;
            let v = self.next()?;
            self.need(")")?;
            if opts.insert(option, v).is_some() {
                return Err(self.error("duplicate CICS option"));
            }
        }
        let literal = opts.remove("FILE").ok_or("CICS requires FILE")?;
        let file = literal.trim_matches('"').to_ascii_uppercase();
        if !literal.starts_with('"')
            || file.is_empty()
            || !file.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
        {
            return Err("expected literal CICS FILE name".into());
        }
        let resp = opts.remove("RESP").ok_or("CICS requires RESP")?;
        if !p
            .fields
            .get(&resp)
            .is_some_and(|f| f.scale == 0 && f.width >= 2)
        {
            return Err("RESP requires numeric status".into());
        }
        let key = opts.remove("RIDFLD");
        let group = if verb == "DELETE" {
            let key = key.as_ref().ok_or("DELETE requires RIDFLD")?;
            key.clone()
        } else {
            opts.remove(if verb.starts_with("READ") {
                "INTO"
            } else {
                "FROM"
            })
            .ok_or("CICS requires INTO or FROM")?
        };
        if !opts.is_empty() || (verb == "REWRITE") != key.is_none() {
            return Err("unexpected CICS options or missing RIDFLD".into());
        }
        if verb != "DELETE" && !p.files.get(&group).is_some_and(|f| f.group) {
            return Err("expected a flat working-storage group".into());
        }
        if let Some(k) = &key {
            let field = p.fields.get(k).ok_or("expected numeric RIDFLD")?;
            if field.signed || field.scale != 0 || field.packed {
                return Err("RIDFLD requires unsigned DISPLAY".into());
            }
            if verb != "DELETE" && p.key_width(&group)? != field.width {
                return Err("RIDFLD width mismatch".into());
            }
        }
        Ok(Op::Cics {
            verb,
            file,
            group,
            key,
            resp,
        })
    }

    fn host_field(&mut self, p: &Program) -> Result<String> {
        self.need(":")?;
        self.field(p)
    }

    fn sql(&mut self, p: &Program, verb: String) -> Result<Op> {
        let (table, key_col, col, key, value) = match verb.as_str() {
            "INSERT" => {
                self.need("INTO")?;
                let table = self.name()?;
                self.need("(")?;
                let k = self.name()?;
                let c = self.name()?;
                self.need(")")?;
                self.need("VALUES")?;
                self.need("(")?;
                let key = self.host_field(p)?;
                let value = self.host_field(p)?;
                self.need(")")?;
                (table, k, c, key, Some(value))
            }
            "SELECT" | "UPDATE" | "DELETE" => {
                let (t, c, v) = match verb.as_str() {
                    "SELECT" => {
                        let c = self.name()?;
                        self.need("INTO")?;
                        let v = self.host_field(p)?;
                        self.need("FROM")?;
                        (self.name()?, c, Some(v))
                    }
                    "UPDATE" => {
                        let t = self.name()?;
                        self.need("SET")?;
                        let c = self.name()?;
                        self.need("=")?;
                        (t, c, Some(self.host_field(p)?))
                    }
                    _ => {
                        self.need("FROM")?;
                        (self.name()?, String::new(), None)
                    }
                };
                self.need("WHERE")?;
                let k = self.name()?;
                self.need("=")?;
                (t, k, c, self.host_field(p)?, v)
            }
            _ => return Err(self.error("unsupported embedded SQL statement")),
        };
        if key_col == col {
            return Err("SQL key and value must be distinct columns".into());
        }
        let table = format!(
            "{table}:{key_col}:{}:{col}:{}",
            p.fields[&key].scale,
            value
                .as_ref()
                .map(|v| p.fields[v].scale)
                .unwrap_or_default()
        );
        Ok(Op::Sql {
            verb,
            table,
            key,
            value,
        })
    }
}

impl Program {
    fn key_width(&self, name: &str) -> Result<u32> {
        let key = &self.files[name].fields[0];
        let f = self
            .fields
            .get(key)
            .ok_or("expected numeric key first in record")?;
        if f.packed || f.signed || f.scale != 0 {
            return Err("key requires unsigned DISPLAY".into());
        }
        Ok(f.width)
    }
    pub(super) fn check_indexes(&self) -> Result<()> {
        for (name, file) in &self.files {
            if let Some((key, status)) = &file.index {
                if file.fields.first() != Some(key)
                    || !self
                        .fields
                        .get(status)
                        .is_some_and(|s| s.width == 2 && !s.signed && s.scale == 0)
                {
                    return Err("indexed FD needs a leading key and PIC 99 FILE STATUS".into());
                }
                self.key_width(name)?;
            }
        }
        Ok(())
    }
    pub(super) fn write_text(
        &self,
        name: &str,
        value: &str,
        out: &mut String,
        pad: &str,
    ) -> Result<()> {
        let field = var(name);
        let width = self.texts[name];
        let blank = self.data_encoding.encode(" ")?[0];
        writeln!(
            out,
            "{pad}for i in 0..{width} {{ arena_set(inout {field}, i, {blank}) }}"
        )
        .unwrap();
        for (i, b) in self
            .data_encoding
            .encode(value)?
            .into_iter()
            .take(width as usize)
            .enumerate()
        {
            writeln!(out, "{pad}arena_set(inout {field}, {i}, {b})").unwrap();
        }
        Ok(())
    }
    pub(super) fn emit_service(&self, op: &Op, out: &mut String, pad: &str) -> Result<()> {
        match op {
            Op::Text(n, s) => self.write_text(n, s, out, pad)?,
            Op::Dynamic(name, args, dst, handler) => {
                let field = var(name);
                let len = self.texts[name];
                writeln!(out,"{pad}arena_reset(inout job_data)\n{pad}for i in 0..{len} {{ arena_push(inout job_data, arena_get({field}, i)) }}").unwrap();
                for n in args {
                    writeln!(out, "{pad}arena_push(inout job_data, {})", var(n)).unwrap()
                }
                let mut all = args.clone();
                all.push(dst.clone());
                let sig = signature(self, &all);
                writeln!(out,"{pad}job_rc = job_io(\"CALL\", \"{sig}\", inout job_data, {len}, {})\n{pad}if job_rc == 0 {{\n{pad}    {} = arena_get(job_data, 0)", u8::from(self.data_encoding!=Encoding::Utf8),var(dst)).unwrap();
                if self.uses_status || self.result == "RETURN-CODE" {
                    writeln!(out, "{pad}    cob_return_code = 0").unwrap()
                }
                writeln!(out, "{pad}}} else {{").unwrap();
                if let Some((dest, value)) = handler {
                    let mut term = value.emit(self, true)?;
                    term.rescale(self.fields[dest].scale)?;
                    if term.bound > self.fields[dest].max()
                        || !self.fields[dest].signed && !matches!(value,Expr::Literal(n,_) if *n>=0)
                    {
                        return Err("exception handler MOVE must fit destination".into());
                    }
                    writeln!(out, "{pad}    {} = {}", var(dest), term.code).unwrap();
                } else {
                    writeln!(out, "{pad}    return -4").unwrap()
                }
                writeln!(out, "{pad}}}").unwrap();
            }
            Op::Sync(verb, sql) => writeln!(
                out,
                "{pad}{} = job_io(\"{verb}\", \"\", inout job_data, 0, 0)",
                if *sql { "cob_sqlcode" } else { "job_rc" }
            )
            .unwrap(),
            Op::Sql {
                verb,
                table,
                key,
                value,
            } => {
                let v = value.as_ref().map(|n| var(n)).unwrap_or_else(|| "0".into());
                writeln!(out,"{pad}cob_sqlcode = job_io(\"SQL-{verb}\", \"{table}\", inout job_data, {}, {v})",var(key)).unwrap();
                if verb == "SELECT" {
                    let pic = &self.fields[value.as_ref().unwrap()];
                    writeln!(out,"{pad}if cob_sqlcode == 0 {{\n{pad}    if arena_get(job_data, 0) < {} || arena_get(job_data, 0) > {} {{ cob_sqlcode = -304 }} else {{ {v} = arena_get(job_data, 0) }}\n{pad}}}",pic.min(),pic.max()).unwrap()
                }
            }
            Op::Index(verb, name) => {
                let file = &self.files[name];
                let (_, status) = file.index.as_ref().unwrap();
                self.emit_record(out, pad, name, verb, &file.path, None)?;
                writeln!(out, "{pad}{} = job_rc", var(status)).unwrap();
            }
            Op::Cics {
                verb,
                file,
                group,
                key,
                resp,
            } => {
                if verb == "DELETE" {
                    let k = &self.fields[group];
                    writeln!(
                        out,
                        "{pad}job_rc = job_io(\"CICS-DELETE\", \"{file}\", inout job_data, {}, {})",
                        k.width,
                        var(group)
                    )
                    .unwrap()
                } else {
                    self.emit_record(out, pad, group, verb, file, key.as_deref())?;
                }
                writeln!(out, "{pad}{} = job_rc", var(resp)).unwrap();
            }
        }
        Ok(())
    }

    fn emit_record(
        &self,
        out: &mut String,
        pad: &str,
        name: &str,
        verb: &str,
        path: &str,
        key: Option<&str>,
    ) -> Result<()> {
        let file = &self.files[name];
        let id = ident(name);
        let width = self.key_width(name)?;
        let service = if file.group { "CICS" } else { "KS" };
        let key_field = var(&file.fields[0]);
        let lookup = key.map(var).unwrap_or_else(|| key_field.clone());
        writeln!(out, "{pad}arena_reset(inout buf_{id})").unwrap();
        if matches!(verb, "WRITE" | "REWRITE") {
            self.pack_record(name, out, pad)?;
        } else if verb.starts_with("READ") {
            writeln!(
                out,
                "{pad}for i in 0..{} {{ arena_push(inout buf_{id}, 0) }}",
                file.bytes
            )
            .unwrap()
        }
        writeln!(out,"{pad}job_rc = job_io(\"{service}-{verb}\", \"{path}\", inout buf_{id}, {width}, {lookup})").unwrap();
        if verb.starts_with("READ") {
            writeln!(out, "{pad}if job_rc == 0 {{\n{pad}    mut pos_{id} := 0").unwrap();
            self.unpack_record(name, out, &format!("{pad}    "))?;
            writeln!(out, "{pad}}}").unwrap();
        }
        Ok(())
    }
}
