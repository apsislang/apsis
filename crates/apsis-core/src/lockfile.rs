//! Tamper-evident, content-addressed verification proof cache (`apsis.lock`).
//!
//! Computes domain-separated `SHA3-256` digests over `(compiler_version, source_bytes,
//! transitive_import_digests)` for each verified `.apsis` module and seals the sorted
//! lockfile table with a cryptographic `SHA3-256` root seal (`seal = "..."`) so forged,
//! hand-edited, or version-skewed proof caches are immediately rejected (`--frozen`).

use std::collections::BTreeMap;
use std::fs;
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
        let mut lock = Self {
            compiler_version: String::new(),
            seal: None,
            entries: BTreeMap::new(),
        };
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if let Some(ver) = line.strip_prefix("version = ") {
                lock.compiler_version = ver.trim_matches('"').to_string();
                continue;
            }
            if let Some(s) = line.strip_prefix("seal = ") {
                lock.seal = Some(s.trim_matches('"').to_string());
                continue;
            }
            let parts: Vec<&str> = line.split('\t').collect();
            if parts.len() == 5 {
                let path = parts[0].to_string();
                let content_hash = parts[1].to_string();
                let Ok(types) = parts[2].parse() else {
                    lock.seal = Some("INVALID".to_string());
                    continue;
                };
                let Ok(functions) = parts[3].parse() else {
                    lock.seal = Some("INVALID".to_string());
                    continue;
                };
                let Ok(contracts) = parts[4].parse() else {
                    lock.seal = Some("INVALID".to_string());
                    continue;
                };
                lock.entries.insert(
                    path,
                    LockEntry {
                        content_hash,
                        types,
                        functions,
                        contracts,
                    },
                );
            } else {
                lock.seal = Some("INVALID".to_string());
            }
        }
        lock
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

    /// Returns `true` iff this lockfile matches the current compiler version and carries an
    /// un-forged `SHA3-256` table seal.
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
        if entry.content_hash == h {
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

/// Computes a transitive `SHA3-256` Merkle digest covering `src` AND any local sibling/workspace
/// `.apsis` modules imported via `import foo.bar`, so editing an imported dependency automatically
/// invalidates dependents' cached proof entries.
pub fn hash_module_with_imports(file_path: &Path, src: &str) -> String {
    let mut visited = std::collections::BTreeSet::new();
    if let Ok(canon) = fs::canonicalize(file_path) {
        visited.insert(canon);
    }
    hash_module_rec(file_path, src, &mut visited)
}

fn hash_module_rec(
    file_path: &Path,
    src: &str,
    visited: &mut std::collections::BTreeSet<std::path::PathBuf>,
) -> String {
    let mut hasher_input = format!(
        "apsis-mod-v2|ver={}|self={}\n",
        LOCKFILE_COMPILER_VERSION,
        hash_source(src)
    );
    let parent = file_path.parent().unwrap_or_else(|| Path::new("."));
    for line in src.lines() {
        let trimmed = line.trim();
        let Some(rest) = trimmed.strip_prefix("import ") else {
            continue;
        };
        let path_part = rest
            .split_whitespace()
            .next()
            .unwrap_or("")
            .split(".{")
            .next()
            .unwrap_or("");
        if path_part.is_empty() || path_part.starts_with("std.") || path_part == "std" {
            continue;
        }
        let rel = format!("{}.apsis", path_part.replace('.', "/"));
        let mut candidate = parent.join(&rel);
        if !candidate.is_file() {
            let segs: Vec<String> = path_part.split('.').map(str::to_string).collect();
            if let Ok(Some(dep_file)) =
                crate::loader::resolve_dep_module_file(parent, &segs, crate::diag::Span::default())
            {
                candidate = dep_file;
            }
        }
        if candidate.is_file() {
            let key = fs::canonicalize(&candidate).unwrap_or_else(|_| candidate.clone());
            if visited.insert(key) {
                if let Ok(dep_src) = fs::read_to_string(&candidate) {
                    let dep_hash = hash_module_rec(&candidate, &dep_src, visited);
                    hasher_input.push_str(&format!("dep:{path_part}={dep_hash}\n"));
                }
            }
        }
    }
    crate::sha3::sha3_256_hex(hasher_input.as_bytes())
}
