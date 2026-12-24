//! Local execution is isolated from JES submission. No JCL operand selects
//! a local executable or path. Only explicit CLI bindings can do that.
mod db2;
use apsis_core::cobol::{self, SourceOptions};
use apsis_ir::job::{self, jcl, Catalog, Host};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

type Result<T> = std::result::Result<T, String>;
fn err(e: impl ToString) -> String {
    e.to_string()
}

fn compile(path: &Path, options: &SourceOptions) -> Result<apsis_ir::IrModule> {
    let source = if path.extension().is_some_and(|s| s == "apsis") {
        fs::read_to_string(path).map_err(err)?
    } else {
        cobol::lift_cobol_file(path, None, options, false)?.source
    };
    job::compile(&source)
}

pub fn run(args: &[String]) -> Result<()> {
    if let [flag, path] = args {
        if flag == "--submit-zowe" {
            let file = Path::new(path).canonicalize().map_err(err)?;
            if !file.is_file()
                || !file
                    .extension()
                    .is_some_and(|x| x.eq_ignore_ascii_case("jcl"))
            {
                return Err("expected a JCL file".into());
            }
            let status = std::process::Command::new("zowe")
                .args(["zos-jobs", "submit", "local-file"])
                .arg(file)
                .arg("--wait-for-output")
                .status()
                .map_err(|e| format!("could not start Zowe CLI: {e}"))?;
            return if status.success() {
                Ok(())
            } else {
                Err(format!("Zowe exited with {status}"))
            };
        }
    }
    let input = Path::new(args.first().ok_or("expected a JCL deck or source path")?);
    let mut opts = SourceOptions::default();
    let mut programs = BTreeMap::<String, PathBuf>::new();
    let mut loads = vec![];
    let mut catalog = None;
    let mut alias = None;
    let mut it = args[1..].iter();
    while let Some(k) = it.next() {
        let v = it.next().ok_or_else(|| format!("{k} needs a value"))?;
        match k.as_str() {
            "--program" => {
                let (name, file) = v.split_once('=').ok_or("expected NAME=program.cbl")?;
                if programs
                    .insert(name.to_ascii_uppercase(), file.into())
                    .is_some()
                {
                    return Err("duplicate program".into());
                }
            }
            "--load" => loads.push(v.rsplit_once(':').ok_or("expected file.cbl:OUTPUT")?),
            "--db2" => alias = Some(v),
            "--catalog" => catalog = Some(PathBuf::from(v)),
            _ => super::cobol::option(&mut opts, k, v)?,
        }
    }
    let steps = if input
        .extension()
        .is_some_and(|x| x.eq_ignore_ascii_case("jcl"))
    {
        jcl::parse(&fs::read_to_string(input).map_err(err)?)?
    } else {
        if !programs.is_empty() {
            return Err("--program requires a JCL input".into());
        }
        programs.insert("MAIN".into(), input.into());
        vec![jcl::Step::default()]
    };
    let mut host = Host::default();
    for (file, output) in loads {
        let (id, sig, module) = cobol::load_module(Path::new(file), output, &opts)?;
        host.register(id, sig, module)?;
    }
    let mut compiled = BTreeMap::new();
    for step in &steps {
        let pgm = if step.program.is_empty() {
            "MAIN"
        } else {
            &step.program
        };
        let path = programs
            .get(pgm)
            .ok_or_else(|| format!("unbound PGM {pgm}, supply --program {pgm}=file.cbl"))?;
        if !compiled.contains_key(pgm) {
            compiled.insert(
                pgm.to_string(),
                compile(path, &opts).map_err(|e| format!("{}: {e}", path.display()))?,
            );
        }
    }
    if let Some(alias) = alias {
        if catalog.is_some() {
            return Err("choose --db2 or --catalog".into());
        }
        host.db2 = Some(Box::new(db2::Session::connect(alias)?));
    } else {
        host.catalog = Catalog::open(catalog)?;
    }
    let max = job::execute(&mut host, steps, &compiled, |line| println!("{line}"))?;
    if max != 0 {
        return Err(format!("maximum step RC={max:04}"));
    }
    Ok(())
}

/// Transfer fixed-length logical records, as produced by a sequential unload.
pub fn ksds(args: &[String]) -> Result<()> {
    use std::io::Write;
    let [action, name, file, rest @ ..] = args else {
        return Err("expected import/export NAME file --catalog path".into());
    };
    let mut path = None;
    let mut lrecl = None;
    let mut width = None;
    let mut it = rest.iter();
    while let Some(k) = it.next() {
        let v = it.next().ok_or("missing ksds option value")?;
        match k.as_str() {
            "--catalog" => path = Some(PathBuf::from(v)),
            "--lrecl" => lrecl = Some(v.parse::<usize>().map_err(err)?),
            "--key-width" => width = Some(v.parse::<usize>().map_err(err)?),
            _ => return Err(format!("unknown ksds option {k}")),
        }
    }
    if name.is_empty()
        || !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b".-_$#@".contains(&b))
    {
        return Err("invalid dataset name".into());
    }
    let id = format!("KS:{}", name.to_ascii_uppercase());
    let mut store = Catalog::open(Some(path.ok_or("expected --catalog")?))?;
    match action.as_str() {
        "import" => {
            let n = lrecl.ok_or("expected --lrecl")?;
            let k = width.ok_or("expected --key-width")?;
            if !(1..=18).contains(&k) || n < k || n > 1048576 {
                return Err("invalid key or record length".into());
            }
            if store.tables.contains_key(&id) {
                return Err("dataset already exists".into());
            }
            let meta = fs::metadata(file).map_err(err)?;
            if !meta.is_file() || meta.len() > 32 * 1024 * 1024 {
                return Err("expected a regular unload file up to 32 MiB".into());
            }
            let bytes = fs::read(file).map_err(err)?;
            if bytes.len() % n != 0 {
                return Err("partial unload record".into());
            }
            let mut table = job::Table {
                schema: k.to_string(),
                ..Default::default()
            };
            for row in bytes.chunks_exact(n) {
                let key = job::Table::record_key(row, k)?;
                if table.rows.insert(key, row.to_vec()).is_some() {
                    return Err("duplicate unload key".into());
                }
            }
            store.tables.insert(id, table);
            store.commit()?;
        }
        "export" if width.is_none() && lrecl.is_none() => {
            let table = store.tables.get(&id).ok_or("unknown dataset")?;
            let mut out = fs::File::create_new(file).map_err(err)?;
            for row in table.rows.values() {
                out.write_all(row).map_err(err)?
            }
            out.sync_all().map_err(err)?;
        }
        _ => return Err("expected import with --key-width and --lrecl, or export".into()),
    }
    Ok(())
}
