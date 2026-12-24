use apsis_core::cobol::{Encoding, SourceOptions};
use std::fs;
use std::path::PathBuf;

pub fn option(opts: &mut SourceOptions, key: &str, value: &str) -> Result<(), String> {
    match key {
        "--encoding" => opts.encoding = value.parse()?,
        "--data-encoding" => opts.data_encoding = value.parse()?,
        "-I" => opts.includes.push(PathBuf::from(value)),
        "--lrecl" => opts.lrecl = Some(value.parse().map_err(|_| "invalid source record length")?),
        "--link" => {
            let (path, name) = value
                .rsplit_once(':')
                .ok_or("expected --link file.cbl:OUTPUT")?;
            opts.links.push((path.into(), name.into()));
        }
        _ => return Err(format!("unknown COBOL option {key}")),
    }
    Ok(())
}

pub fn transcode(args: &[String]) -> Result<(), String> {
    let mut args = args.iter().map(String::as_str);
    let path = args.next().ok_or("expected an input path")?;
    let (mut from, mut to, mut out) = (None, None, None);
    while let Some(k) = args.next() {
        let v = args.next().ok_or_else(|| format!("{k} requires a value"))?;
        match k {
            "--from" => from = Some(v.parse::<Encoding>()?),
            "--to" => to = Some(v.parse::<Encoding>()?),
            "-o" => out = Some(v),
            _ => return Err(format!("unknown option {k}")),
        }
    }
    let bytes = fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let text = from.ok_or("missing --from")?.decode(&bytes)?;
    let encoded = to.ok_or("missing --to")?.encode(&text)?;
    fs::write(out.ok_or("missing -o")?, encoded).map_err(|e| e.to_string())
}
