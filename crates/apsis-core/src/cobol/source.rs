use super::{Encoding, Result, Tokens};
use std::path::{Path, PathBuf};

#[derive(Default)]
pub struct SourceOptions {
    pub encoding: Encoding,
    pub lrecl: Option<usize>,
    pub includes: Vec<PathBuf>,
    pub links: Vec<(PathBuf, String)>,
    pub data_encoding: Encoding,
}

// Single-word pseudo-text and ordinary word replacements share token semantics.
fn replacement(t: &mut Tokens) -> Result<String> {
    let delimited = t.take("=");
    if delimited {
        t.need("=")?;
    }
    let word = t.name()?;
    if delimited {
        t.need("=")?;
        t.need("=")?;
    }
    Ok(word)
}

impl SourceOptions {
    fn resolve(&self, parent: &Path, member: &str) -> Result<PathBuf> {
        let name = member.trim_matches('"');
        if name.is_empty()
            || name == "."
            || name == ".."
            || !name
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || b"-_.".contains(&c))
        {
            return Err(format!("invalid COPY member {member}"));
        }
        let base = parent.parent().unwrap_or(Path::new("."));
        for dir in std::iter::once(base).chain(self.includes.iter().map(PathBuf::as_path)) {
            let dir = dir
                .canonicalize()
                .map_err(|e| format!("{}: {e}", dir.display()))?;
            for suffix in ["", ".cpy", ".copy"] {
                let candidate = format!("{name}{suffix}");
                let mut hits = Vec::new();
                for entry in std::fs::read_dir(&dir).map_err(|e| e.to_string())? {
                    let path = entry.map_err(|e| e.to_string())?.path();
                    if path
                        .file_name()
                        .unwrap()
                        .to_string_lossy()
                        .eq_ignore_ascii_case(&candidate)
                        && path.is_file()
                    {
                        let found = path.canonicalize().map_err(|e| e.to_string())?;
                        if !found.starts_with(&dir) {
                            return Err("COPY member outside its library".into());
                        }
                        hits.push(found);
                    }
                }
                if hits.len() > 1 {
                    return Err(format!("ambiguous COPY {member}"));
                }
                if let Some(hit) = hits.pop() {
                    return Ok(hit);
                }
            }
        }
        Err(format!("missing COPY member {member}"))
    }

    pub(super) fn tokens(&self, path: &Path) -> Result<Tokens> {
        self.expand(path, &mut Vec::new(), &mut 1_000_000)
    }

    fn expand(&self, path: &Path, stack: &mut Vec<PathBuf>, budget: &mut usize) -> Result<Tokens> {
        let path = path
            .canonicalize()
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if stack.len() >= 32 || stack.contains(&path) {
            return Err(format!(
                "recursive or deeply nested COPY at {}",
                path.display()
            ));
        }
        stack.push(path.clone());
        let data = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let source = self.encoding.source(&data, self.lrecl)?;
        let mut t = Tokens::new(&source).map_err(|e| format!("{}: {e}", path.display()))?;
        *budget = budget
            .checked_sub(t.words.len())
            .ok_or("COPY expansion exceeds one million tokens")?;
        let mut words = Vec::new();
        while !t.peek().is_empty() {
            if !t.take("COPY") {
                words.push(t.words[t.pos].clone());
                t.pos += 1;
                continue;
            }
            let member = t.next()?;
            let mut replace = std::collections::BTreeMap::new();
            if t.take("REPLACING") {
                loop {
                    let old = replacement(&mut t)?;
                    t.need("BY")?;
                    let new = replacement(&mut t)?;
                    if replace.insert(old, new).is_some() {
                        return Err(t.error("duplicate COPY replacement"));
                    }
                    if t.peek() == "." {
                        break;
                    }
                }
            }
            t.need(".")?;
            let file = self.resolve(&path, &member)?;
            let child = self.expand(&file, stack, budget)?;
            for (line, word) in child.words {
                words.push((line, replace.get(&word).cloned().unwrap_or(word)));
            }
        }
        stack.pop();
        Ok(Tokens { words, pos: 0 })
    }
}
