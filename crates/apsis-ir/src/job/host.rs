use super::*;
use crate::vm::JobHost;

pub struct Module {
    pub sig: String,
    pub entry: String,
    pub ir: crate::IrModule,
}
#[derive(Default)]
pub struct Host {
    pub db2: Option<Box<dyn Database>>,
    pub catalog: catalog::Catalog,
    pub modules: BTreeMap<String, Module>,
    pub dd: BTreeMap<String, String>,
    pub opened: BTreeMap<String, String>,
    pub updates: BTreeMap<String, i64>,
}

impl JobHost for Host {
    fn request(&mut self, op: &str, name: &str, data: &mut [i64], a: i64, b: i64) -> Result<i64> {
        if name.chars().any(|c| c.is_control()) {
            return Err("invalid resource name".into());
        }
        match op {
            "CALL" => self.call(name, data, a, b),
            "COMMIT" | "ROLLBACK" => {
                self.finish(op == "COMMIT")?;
                Ok(0)
            }
            _ if op.starts_with("SQL-") => self.sql(&op[4..], name, data, a, b),
            _ if op.starts_with("KS-") || op.starts_with("CICS-") => {
                if self.db2.is_some() {
                    return Err("live Db2 sessions cannot mix with local record services".into());
                }
                let (kind, verb) = op.split_once('-').unwrap();
                self.record(kind == "CICS", verb, name, data, a, b)
            }
            _ => Err(format!("unsupported job service {op}")),
        }
    }
}

impl Host {
    pub fn finish(&mut self, commit: bool) -> Result<()> {
        self.updates.clear();
        if let Some(session) = &self.db2 {
            return session.finish(commit);
        }
        if commit {
            self.catalog.commit()
        } else {
            self.catalog.rollback();
            Ok(())
        }
    }
    fn call(&self, sig: &str, data: &mut [i64], len: i64, ebcdic: i64) -> Result<i64> {
        if !(1..=64).contains(&len) || data.len() < len as usize {
            return Err("bad CALL buffer".into());
        }
        let (bytes, args) = data.split_at(len as usize);
        let raw = bytes
            .iter()
            .map(|b| u8::try_from(*b).map_err(err))
            .collect::<Result<Vec<_>>>()?;
        let encoding = if ebcdic == 0 {
            Encoding::Utf8
        } else {
            Encoding::Ibm037
        };
        let id = encoding
            .decode(&raw)?
            .trim_end_matches(' ')
            .to_ascii_uppercase();
        let Some(m) = self.modules.get(&id) else {
            return Ok(1);
        };
        if m.sig != sig || args.len() + 1 != sig.split(',').count() {
            return Err(format!("CALL {id}: incompatible USING pictures"));
        }
        let (value, _) = Vm::new(&m.ir, Timeline::new_live())
            .call_fn(&m.entry, args.iter().copied().map(Val::Int).collect())?;
        data[0] = value.as_i64();
        Ok(0)
    }

    fn sql(
        &mut self,
        verb: &str,
        spec: &str,
        data: &mut [i64],
        key: i64,
        value: i64,
    ) -> Result<i64> {
        if let Some(db2) = &self.db2 {
            return db2.query(verb, spec, data, key, value);
        }
        let (name, schema) = spec.split_once(':').ok_or("missing SQL schema")?;
        if name.is_empty() || schema.split(':').count() != 4 {
            return Err("invalid SQL table".into());
        }
        let id = format!("SQL:{name}");
        let tables = &mut self.catalog.tables;
        if verb == "INSERT" {
            tables.entry(id.clone()).or_insert_with(|| catalog::Table {
                schema: schema.into(),
                ..Default::default()
            });
        }
        let Some(t) = tables.get_mut(&id) else {
            return Ok(-204);
        };
        let count = if verb == "DELETE" { 2 } else { 4 };
        if t.schema
            .split(':')
            .take(count)
            .ne(schema.split(':').take(count))
        {
            return Ok(-206);
        }
        if verb == "INSERT" {
            if t.rows.contains_key(&key) {
                return Ok(-803);
            }
            t.rows.insert(key, value.to_le_bytes().to_vec());
            return Ok(0);
        }
        let Some(row) = t.rows.get_mut(&key) else {
            return Ok(100);
        };
        match verb {
            "SELECT" => {
                *data.first_mut().ok_or("missing SQL result buffer")? =
                    i64::from_le_bytes(row.as_slice().try_into().map_err(|_| "invalid SQL row")?)
            }
            "UPDATE" => *row = value.to_le_bytes().to_vec(),
            "DELETE" => {
                t.rows.remove(&key);
            }
            _ => return Err("unknown SQL operation".into()),
        }
        Ok(0)
    }

    fn record(
        &mut self,
        cics: bool,
        verb: &str,
        file: &str,
        data: &mut [i64],
        width: i64,
        key: i64,
    ) -> Result<i64> {
        if !(1..=18).contains(&width) || file.is_empty() {
            return Err("invalid record key definition".into());
        }
        let name = file.to_ascii_uppercase();
        let path = self.dd.get(&name).unwrap_or(&name);
        let id = format!("KS:{path}");
        let tables = &mut self.catalog.tables;
        if !cics {
            if let Some(mode) = verb.strip_prefix("OPEN-") {
                if self.opened.contains_key(&id) {
                    return Ok(41);
                }
                if mode == "OUTPUT" {
                    tables.insert(
                        id.clone(),
                        catalog::Table {
                            schema: width.to_string(),
                            ..Default::default()
                        },
                    );
                }
                let Some(t) = tables.get(&id) else {
                    return Ok(35);
                };
                if t.schema != width.to_string() {
                    return Ok(39);
                }
                self.opened.insert(id, mode.into());
                return Ok(0);
            }
            if verb == "CLOSE" {
                return Ok(if self.opened.remove(&id).is_some() {
                    0
                } else {
                    42
                });
            }
            let mode = self.opened.get(&id).map(String::as_str);
            match verb {
                "READ" if !matches!(mode, Some("INPUT" | "I-O")) => return Ok(47),
                "WRITE" if !matches!(mode, Some("OUTPUT" | "I-O")) => return Ok(48),
                "DELETE" | "REWRITE" if mode != Some("I-O") => return Ok(49),
                _ => {}
            }
        }
        let Some(t) = tables.get_mut(&id) else {
            return Ok(if cics { 12 } else { 35 });
        };
        let invalid = if cics { 16 } else { 39 };
        if t.schema != width.to_string() {
            return Ok(invalid);
        }
        let missing = if cics { 13 } else { 23 };
        if cics && verb == "REWRITE" && self.updates.remove(&id) != Some(key) {
            return Ok(invalid);
        }
        if verb != "DELETE"
            && (data.len() < width as usize
                || t.rows
                    .values()
                    .next()
                    .is_some_and(|r| r.len() != data.len()))
        {
            return Ok(invalid);
        }
        match verb {
            "READ" | "READ-UPDATE" => {
                if cics && verb == "READ-UPDATE" && self.updates.contains_key(&id) {
                    return Ok(16);
                }
                let Some(row) = t.rows.get(&key) else {
                    return Ok(missing);
                };
                if row.len() != data.len() {
                    return Err("invalid record length".into());
                }
                for (d, b) in data.iter_mut().zip(row) {
                    *d = i64::from(*b)
                }
                if verb == "READ-UPDATE" {
                    self.updates.insert(id, key);
                }
            }
            "WRITE" | "REWRITE" => {
                if verb == "WRITE" && t.rows.contains_key(&key) {
                    return Ok(if cics { 14 } else { 22 });
                }
                if verb == "REWRITE" && !t.rows.contains_key(&key) {
                    return Ok(missing);
                }
                let bytes = data
                    .iter()
                    .map(|x| u8::try_from(*x).map_err(err))
                    .collect::<Result<Vec<_>>>()?;
                if Table::record_key(&bytes, width as usize)? != key {
                    return Ok(invalid);
                }
                t.rows.insert(key, bytes);
            }
            "DELETE" => {
                if t.rows.remove(&key).is_none() {
                    return Ok(missing);
                }
                self.updates.remove(&id);
            }
            _ => return Err(format!("unknown record operation {verb}")),
        }
        Ok(0)
    }
}
