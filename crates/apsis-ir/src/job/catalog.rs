//! Single-writer fixture catalog. A commit replaces one snapshot so CICS and
//! SQL changes cross the same boundary. Never open a dataset name as a path.
use super::*;
use std::io::Write;

#[derive(Clone, Default)]
pub struct Table {
    pub schema: String,
    pub rows: BTreeMap<i64, Vec<u8>>,
}
pub type Tables = BTreeMap<String, Table>;
const MAGIC: &str = "APSIS-CATALOG-1";
const LIMIT: u64 = 64 * 1024 * 1024;

#[derive(Default)]
pub struct Catalog {
    path: Option<PathBuf>,
    lock: Option<fs::File>,
    saved: Tables,
    pub tables: Tables,
}
impl Catalog {
    pub fn open(path: Option<PathBuf>) -> Result<Self> {
        let Some(path) = path else {
            return Ok(Self::default());
        };
        let lock = fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(sibling(&path, ".lock"))
            .map_err(err)?;
        lock.try_lock().map_err(|e| format!("catalog lock: {e}"))?;
        let mut tables = Tables::new();
        if path.try_exists().map_err(err)? {
            if !fs::symlink_metadata(&path).map_err(err)?.is_file()
                || fs::metadata(&path).map_err(err)?.len() > LIMIT
            {
                return Err("expected regular catalog up to 64 MiB".into());
            }
            let content = fs::read_to_string(&path).map_err(err)?;
            let mut lines = content.lines();
            if lines.next() != Some(MAGIC) {
                return Err("invalid catalog header".into());
            }
            for line in lines {
                let mut cols = line.split('\t');
                let name = cols.next().unwrap();
                let schema = cols.next().ok_or("missing catalog schema")?;
                let mut table = Table {
                    schema: schema.into(),
                    ..Default::default()
                };
                if name.is_empty() || schema.is_empty() {
                    return Err("invalid catalog table".into());
                }
                for row in cols {
                    let (key, hex) = row.split_once('=').ok_or("invalid catalog row")?;
                    let key = key.parse().map_err(err)?;
                    if !hex.is_ascii() || hex.len() % 2 != 0 {
                        return Err("invalid catalog bytes".into());
                    }
                    let data = (0..hex.len())
                        .step_by(2)
                        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).map_err(err))
                        .collect::<Result<Vec<_>>>()?;
                    if table.rows.insert(key, data).is_some() {
                        return Err("duplicate catalog key".into());
                    }
                }
                table.validate(name)?;
                if tables.insert(name.into(), table).is_some() {
                    return Err("duplicate catalog table".into());
                }
            }
        }
        Ok(Self {
            path: Some(path),
            lock: Some(lock),
            saved: tables.clone(),
            tables,
        })
    }
    pub fn rollback(&mut self) {
        self.tables.clone_from(&self.saved)
    }
    pub fn commit(&mut self) -> Result<()> {
        if let Some(path) = &self.path {
            debug_assert!(self.lock.is_some());
            let mut text = format!("{MAGIC}\n");
            for (name, table) in &self.tables {
                use std::fmt::Write;
                write!(text, "{name}\t{}", table.schema).unwrap();
                for (key, row) in &table.rows {
                    write!(text, "\t{key}=").unwrap();
                    for byte in row {
                        write!(text, "{byte:02x}").unwrap()
                    }
                    if text.len() as u64 > LIMIT {
                        return Err("catalog exceeds 64 MiB".into());
                    }
                }
                text.push('\n');
            }
            let tmp = sibling(path, &format!(".{}.tmp", std::process::id()));
            let mut file = fs::File::create_new(&tmp).map_err(err)?;
            let result = file
                .write_all(text.as_bytes())
                .and_then(|_| file.sync_all())
                .and_then(|_| fs::rename(&tmp, path));
            if let Err(e) = result {
                let _ = fs::remove_file(tmp);
                return Err(err(e));
            }
        }
        self.saved.clone_from(&self.tables);
        Ok(())
    }
}
fn sibling(p: &Path, suffix: &str) -> PathBuf {
    let mut name = p.as_os_str().to_owned();
    name.push(suffix);
    name.into()
}

impl Table {
    /// Extract a nonnegative, leading DISPLAY key without touching the
    /// remainder of a record (which may contain packed or binary fields).
    pub fn record_key(row: &[u8], width: usize) -> Result<i64> {
        if !(1..=18).contains(&width) || row.len() < width {
            return Err("invalid DISPLAY key width".into());
        }
        let zero = if row[0].is_ascii_digit() { 0x30 } else { 0xf0 };
        let mut key = 0;
        for &b in &row[..width] {
            if !(zero..=zero + 9).contains(&b) {
                return Err("invalid DISPLAY key".into());
            }
            key = key * 10 + i64::from(b - zero);
        }
        Ok(key)
    }
    fn validate(&self, name: &str) -> Result<()> {
        if name.starts_with("KS:") {
            let width = self.schema.parse::<usize>().map_err(err)?;
            if !(1..=18).contains(&width) {
                return Err("invalid key width".into());
            }
            let length = self.rows.values().next().map(Vec::len);
            for (key, row) in &self.rows {
                if Self::record_key(row, width)? != *key || Some(row.len()) != length {
                    return Err("invalid keyed record in catalog".into());
                }
            }
        } else if !name.starts_with("SQL:")
            || self.schema.split(':').count() != 4
            || self.rows.values().any(|r| r.len() != 8)
        {
            return Err("invalid catalog table".into());
        }
        Ok(())
    }
}
