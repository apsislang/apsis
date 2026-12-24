use super::*;

#[derive(Default)]
pub struct Step {
    pub name: String,
    pub program: String,
    pub dd: BTreeMap<String, String>,
    cond: Option<(i64, String, Option<String>)>,
}
impl Step {
    pub fn skip(&self, prior: &BTreeMap<String, i64>) -> bool {
        let Some((code, op, target)) = &self.cond else {
            return false;
        };
        prior.iter().any(|(name, rc)| {
            if target.as_ref().is_some_and(|s| s != name) {
                return false;
            }
            // COND compares the literal on the left and bypasses a step on true.
            match op.as_str() {
                "LT" => code < rc,
                "LE" => code <= rc,
                "GT" => code > rc,
                "GE" => code >= rc,
                "EQ" => code == rc,
                "NE" => code != rc,
                _ => unreachable!(),
            }
        })
    }
}
fn valid(name: &str) -> bool {
    name.len() <= 8
        && name.starts_with(|c: char| c.is_ascii_alphabetic() || "@#$".contains(c))
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"@#$".contains(&b))
}
pub fn parse(text: &str) -> Result<Vec<Step>> {
    let mut steps = Vec::<Step>::new();
    let mut job = false;
    for (i, line) in text.lines().enumerate() {
        let line = line.trim_end();
        if line.is_empty() || line.starts_with("//*") {
            continue;
        }
        let mut words = line
            .strip_prefix("//")
            .ok_or_else(|| format!("expected // on line {}", i + 1))?
            .split_whitespace()
            .map(str::to_ascii_uppercase);
        let name = words.next().ok_or("expected statement name")?;
        if !valid(&name) {
            return Err(format!("invalid JCL name {name}"));
        }
        let op = words.next().ok_or("missing operation")?;
        let params = words.collect::<String>();
        match op.as_str() {
            "JOB" if !job => job = true,
            "EXEC" if job => {
                if steps.iter().any(|s| s.name == name) {
                    return Err("duplicate step".into());
                }
                let args = params.strip_prefix("PGM=").ok_or("expected EXEC PGM=")?;
                let (program, cond) = if let Some((pgm, c)) = args.split_once(",COND=(") {
                    let parts = c
                        .strip_suffix(')')
                        .ok_or("unterminated COND")?
                        .split(',')
                        .collect::<Vec<_>>();
                    if !(2..=3).contains(&parts.len())
                        || !matches!(parts[1], "LT" | "LE" | "GT" | "GE" | "EQ" | "NE")
                    {
                        return Err("unsupported COND".into());
                    }
                    let n = parts[0].parse::<u16>().map_err(err)?;
                    if let Some(step) = parts.get(2) {
                        if !steps.iter().any(|s| s.name == *step) {
                            return Err("unknown COND step".into());
                        }
                    }
                    (
                        pgm,
                        Some((
                            i64::from(n),
                            parts[1].into(),
                            parts.get(2).map(|s| s.to_string()),
                        )),
                    )
                } else {
                    (args, None)
                };
                if !valid(program) {
                    return Err("invalid or unsupported EXEC parameters".into());
                }
                steps.push(Step {
                    name,
                    program: program.into(),
                    cond,
                    ..Default::default()
                });
            }
            "DD" => {
                let step = steps.last_mut().ok_or("DD requires EXEC")?;
                let params = params
                    .strip_suffix(",DISP=SHR")
                    .or_else(|| params.strip_suffix(",DISP=OLD"))
                    .unwrap_or(&params);
                let dsn = params.strip_prefix("DSN=").ok_or("expected DD DSN=")?;
                if dsn.len() > 44
                    || !dsn.split('.').all(valid)
                    || step.dd.insert(name, dsn.into()).is_some()
                {
                    return Err("invalid DD or duplicate name".into());
                }
            }
            _ => return Err(format!("unexpected JCL operation {op} on line {}", i + 1)),
        }
    }
    if steps.is_empty() {
        return Err("JCL requires JOB and EXEC".into());
    }
    Ok(steps)
}
