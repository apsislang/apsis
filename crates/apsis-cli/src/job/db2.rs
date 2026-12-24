//! Optional IBM Db2 CLP session. All client invocations share this parent
//! process. Only identifiers and exact decimal numbers enter generated SQL.
use super::*;

pub(super) struct Session;
fn identifier(s: &str) -> Result<&str> {
    if s.len() > 128
        || !s.starts_with(|c: char| c.is_ascii_alphabetic())
        || !s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
    {
        return Err("Db2 requires a simple SQL identifier".into());
    }
    Ok(s)
}
fn factor(s: &str) -> Result<i64> {
    let scale = s.parse::<u32>().map_err(err)?;
    if scale > 18 {
        return Err("invalid decimal scale".into());
    }
    Ok(10i64.pow(scale))
}
fn decimal(n: i64, scale: &str) -> Result<String> {
    let base = factor(scale)?;
    if base == 1 {
        return Ok(n.to_string());
    }
    let sign = if n < 0 { "-" } else { "" };
    let mag = i128::from(n).abs();
    let unit = i128::from(base);
    Ok(format!(
        "{sign}{}.{:0width$}",
        mag / unit,
        mag % unit,
        width = base.ilog10() as usize
    ))
}
fn statement(verb: &str, spec: &str, key: i64, value: i64) -> Result<String> {
    let fields = spec.split(':').collect::<Vec<_>>();
    let [table, k, ks, c, vs] = fields.as_slice() else {
        return Err("invalid Db2 query layout".into());
    };
    let table = identifier(table)?;
    let k = identifier(k)?;
    let id = decimal(key, ks)?;
    let filter = format!("WHERE {k} = {id}");
    if verb == "DELETE" {
        return Ok(format!("DELETE FROM {table} {filter}"));
    }
    let c = identifier(c)?;
    let number = decimal(value, vs)?;
    match verb {
        "INSERT" => Ok(format!(
            "INSERT INTO {table} ({k}, {c}) VALUES ({id}, {number})"
        )),
        "UPDATE" => Ok(format!("UPDATE {table} SET {c} = {number} {filter}")),
        "SELECT" => Ok(format!(
            "SELECT BIGINT({c} * {}) FROM {table} {filter} FETCH FIRST 2 ROWS ONLY",
            factor(vs)?
        )),
        _ => Err("unsupported Db2 request".into()),
    }
}
fn clp(statement: &str) -> Result<(i64, String)> {
    let output = std::process::Command::new("db2")
        .env_remove("DB2OPTIONS")
        .args(["+c", "-x", statement])
        .output()
        .map_err(|e| format!("Db2 CLP unavailable: {e}"))?;
    let text = String::from_utf8_lossy(&output.stdout);
    if output.status.success() {
        return Ok((0, text.into_owned()));
    }
    let diagnostics = format!("{text}\n{}", String::from_utf8_lossy(&output.stderr));
    for (state, code) in [
        ("23505", -803),
        ("42704", -204),
        ("42703", -206),
        ("02000", 100),
        ("22003", -802),
    ] {
        if diagnostics.contains(&format!("SQLSTATE={state}")) {
            return Ok((code, String::new()));
        }
    }
    if output.status.code() == Some(1) {
        return Ok((100, String::new()));
    }
    Err(format!("Db2 CLP failed ({})", output.status))
}
fn control(s: &str) -> Result<()> {
    let (rc, _) = clp(s)?;
    if rc != 0 {
        return Err(format!("Db2 control operation failed with SQLCODE {rc}"));
    }
    Ok(())
}
impl Session {
    pub fn connect(alias: &str) -> Result<Self> {
        control(&format!("CONNECT TO {}", identifier(alias)?))?;
        Ok(Self)
    }
}
impl apsis_ir::job::Database for Session {
    fn finish(&self, commit: bool) -> Result<()> {
        control(if commit { "COMMIT" } else { "ROLLBACK" })
    }
    fn query(&self, verb: &str, spec: &str, data: &mut [i64], key: i64, value: i64) -> Result<i64> {
        let sql = statement(verb, spec, key, value)?;
        let (rc, out) = clp(&sql)?;
        if rc == 0 && verb == "SELECT" {
            let mut rows = out.lines().map(str::trim).filter(|s| !s.is_empty());
            let Some(first) = rows.next() else {
                return Ok(100);
            };
            let n = first
                .parse::<i64>()
                .map_err(|_| "expected a non-null scaled Db2 number")?;
            if rows.next().is_some() {
                return Ok(-811);
            }
            *data.first_mut().ok_or("missing SQL result buffer")? = n;
        }
        Ok(rc)
    }
}
impl Drop for Session {
    fn drop(&mut self) {
        // Never allow disconnect to commit unfinished work after an error.
        if control("ROLLBACK").is_ok() {
            let _ = control("CONNECT RESET");
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn clp_statements_use_exact_decimals_and_validate_identifiers() {
        let s = "ACCTS:ACCT:0:BAL:2";
        assert_eq!(
            statement("INSERT", s, 42, -5).unwrap(),
            "INSERT INTO ACCTS (ACCT, BAL) VALUES (42, -0.05)"
        );
        assert_eq!(
            statement("SELECT", s, 42, 0).unwrap(),
            "SELECT BIGINT(BAL * 100) FROM ACCTS WHERE ACCT = 42 FETCH FIRST 2 ROWS ONLY"
        );
        assert_eq!(
            statement("DELETE", "ACCTS:ACCT:1::0", 42, 0).unwrap(),
            "DELETE FROM ACCTS WHERE ACCT = 4.2"
        );
        assert!(statement("UPDATE", "BAD NAME:ACCT:0:BAL:2", 42, 0).is_err());
        assert!(statement("SELECT", "A:B:0:C:19", 1, 2).is_err());
    }
}
