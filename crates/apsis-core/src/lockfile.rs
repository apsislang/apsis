//! Content-addressed verification records (`apsis.lock`).
//!
//! The SHA3-256 seal checks consistency, not authorship. Always check the actual
//! program before relying on a record from a workspace.

use std::collections::BTreeMap;
use std::path::Path;

pub const LOCKFILE_COMPILER_VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Lockfile {
    pub compiler_version: String,
    pub seal: Option<String>,
    pub entries: BTreeMap<String, LockEntry>,
}

impl Default for Lockfile {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LockEntry {
    pub content_hash: String,
    pub types: usize,
    pub functions: usize,
    pub contracts: usize,
}

impl Lockfile {
    pub fn new() -> Self {
        Self {
            compiler_version: LOCKFILE_COMPILER_VERSION.to_string(),
            seal: None,
            entries: BTreeMap::new(),
        }
    }

    pub fn parse(text: &str) -> Self {
        Self::parse_records(text).unwrap_or_default()
    }

    fn parse_records(text: &str) -> Option<Self> {
        let mut lock = Self::new();
        let mut lines = text
            .lines()
            .filter(|line| !line.is_empty() && !line.starts_with('#'));
        lock.compiler_version = lines
            .next()?
            .strip_prefix("version = \"")?
            .strip_suffix('"')?
            .into();
        lock.seal = Some(
            lines
                .next()?
                .strip_prefix("seal = \"")?
                .strip_suffix('"')?
                .into(),
        );
        for line in lines {
            let mut parts = line.split('\t');
            let path = parts.next()?;
            let digest = parts.next()?;
            if path.is_empty()
                || digest.len() != 64
                || !digest.bytes().all(|b| b.is_ascii_hexdigit())
            {
                return None;
            }
            let entry = LockEntry {
                content_hash: digest.to_owned(),
                types: parts.next()?.parse().ok()?,
                functions: parts.next()?.parse().ok()?,
                contracts: parts.next()?.parse().ok()?,
            };
            if parts.next().is_some() || lock.entries.insert(path.to_owned(), entry).is_some() {
                return None;
            }
        }
        Some(lock)
    }

    /// Computes the expected `SHA3-256` root seal across `compiler_version` and all sorted entries.
    pub fn compute_seal(&self) -> String {
        let mut payload = format!("apsis-lock-v2|ver={}\n", self.compiler_version);
        for (path, e) in &self.entries {
            payload.push_str(&format!(
                "{path}\t{}\t{}\t{}\t{}\n",
                e.content_hash, e.types, e.functions, e.contracts
            ));
        }
        crate::sha3::sha3_256_hex(payload.as_bytes())
    }

    /// Checks the compiler version and unkeyed table checksum only.
    pub fn is_authentic(&self) -> bool {
        if self.compiler_version != LOCKFILE_COMPILER_VERSION {
            return false;
        }
        let Some(recorded) = &self.seal else {
            return false;
        };
        recorded == &self.compute_seal()
    }

    pub fn serialize(&self) -> String {
        let mut canonical = self.clone();
        canonical.compiler_version = LOCKFILE_COMPILER_VERSION.to_string();
        let seal = canonical.compute_seal();
        let mut out = String::from("# apsis.lock — SHA3-256 Sealed Verification Proof Cache\n");
        out.push_str(&format!("version = \"{}\"\n", canonical.compiler_version));
        out.push_str(&format!("seal = \"{seal}\"\n\n"));
        for (path, e) in &canonical.entries {
            out.push_str(&format!(
                "{path}\t{}\t{}\t{}\t{}\n",
                e.content_hash, e.types, e.functions, e.contracts
            ));
        }
        out
    }

    pub fn check_hit(&self, path: &str, src: &str) -> Option<&LockEntry> {
        if !self.is_authentic() {
            return None;
        }
        let h = hash_module_with_imports(Path::new(path), src);
        let entry = self.entries.get(path)?;
        if !h.is_empty() && entry.content_hash == h {
            Some(entry)
        } else {
            None
        }
    }

    pub fn record(
        &mut self,
        path: &str,
        src: &str,
        types: usize,
        functions: usize,
        contracts: usize,
    ) {
        self.compiler_version = LOCKFILE_COMPILER_VERSION.to_string();
        self.entries.insert(
            path.to_string(),
            LockEntry {
                content_hash: hash_module_with_imports(Path::new(path), src),
                types,
                functions,
                contracts,
            },
        );
        self.seal = Some(self.compute_seal());
    }
}

/// Domain-separated `SHA3-256` digest of raw source text (`64` hex chars).
pub fn hash_source(src: &str) -> String {
    let mut buf = Vec::with_capacity(32 + src.len());
    buf.extend_from_slice(b"apsis-src-v2|");
    buf.extend_from_slice(LOCKFILE_COMPILER_VERSION.as_bytes());
    buf.push(b'|');
    buf.extend_from_slice(src.as_bytes());
    crate::sha3::sha3_256_hex(&buf)
}

/// Use the same dependency resolution as the checker. Unresolved sources cannot hit.
pub fn hash_module_with_imports(file_path: &Path, src: &str) -> String {
    let mut digest = String::new();
    if crate::loader::resolve_file_source(file_path, src, Some(&mut digest)).is_err() {
        return String::new();
    }
    digest
}
