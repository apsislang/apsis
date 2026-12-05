use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use apsis_core::{check_source, lexer, parse_source};

fn collect_apsis_files(path: &Path, out: &mut Vec<PathBuf>) -> std::io::Result<()> {
    if path.is_file() {
        out.push(path.to_path_buf());
    } else if path.is_dir() {
        let mut entries: Vec<_> = fs::read_dir(path)?.collect::<Result<Vec<_>, _>>()?;
        entries.sort_by_key(|e| e.path());
        for entry in entries {
            let p = entry.path();
            if p.is_dir() {
                collect_apsis_files(&p, out)?;
            } else if p.extension().and_then(|s| s.to_str()) == Some("apsis") {
                out.push(p);
            }
        }
    }
    Ok(())
}

fn print_usage() {
    eprintln!(
        "apsis 0.1.0 — Stage-0 Sovereign Compiler & Tier-1 Verifier (https://apsislang.org)\n\
         \n\
         USAGE:\n\
         \x20 apsis check <file.apsis | directory>...   Verify syntax, MVS, linearity, SI units, Pose frames & Claim[T] gates\n\
         \x20 apsis ast <file.apsis>                    Dump parsed AST\n\
         \x20 apsis tokens <file.apsis>                 Dump lexical token stream"
    );
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_usage();
        return ExitCode::SUCCESS;
    }

    match args[0].as_str() {
        "check" => {
            let targets = if args.len() > 1 {
                args[1..].iter().map(PathBuf::from).collect::<Vec<_>>()
            } else {
                vec![PathBuf::from("examples")]
            };

            let mut files = Vec::new();
            for t in &targets {
                if let Err(e) = collect_apsis_files(t, &mut files) {
                    eprintln!("error: cannot read `{}`: {e}", t.display());
                    return ExitCode::FAILURE;
                }
            }
            if files.is_empty() {
                eprintln!("error: no `.apsis` files found");
                return ExitCode::FAILURE;
            }

            let t0 = Instant::now();
            let mut failed = 0usize;
            let mut total_fns = 0usize;
            let mut total_types = 0usize;

            for file in &files {
                let disp = file.display().to_string();
                let src = match fs::read_to_string(file) {
                    Ok(s) => s,
                    Err(e) => {
                        eprintln!("error: failed to read `{disp}`: {e}");
                        failed += 1;
                        continue;
                    }
                };
                match check_source(&src) {
                    Ok((_, summary)) => {
                        total_fns += summary.functions;
                        total_types += summary.types;
                        println!(
                            "  \x1b[32m✓\x1b[0m {} ({} types, {} fns, {} units, {} spaces)",
                            disp,
                            summary.types,
                            summary.functions,
                            summary.units,
                            summary.spaces
                        );
                    }
                    Err(diags) => {
                        failed += 1;
                        for d in diags {
                            eprint!("{}", d.render(&disp, &src));
                        }
                    }
                }
            }

            let elapsed = t0.elapsed();
            if failed == 0 {
                println!(
                    "\n\x1b[1;32mVerified {} file(s)\x1b[0m ({} types, {} functions) in {:.2} ms — zero external dependencies.",
                    files.len(),
                    total_types,
                    total_fns,
                    elapsed.as_secs_f64() * 1000.0
                );
                ExitCode::SUCCESS
            } else {
                eprintln!(
                    "\n\x1b[1;31mVerification failed\x1b[0m in {failed} of {} file(s).",
                    files.len()
                );
                ExitCode::FAILURE
            }
        }
        "ast" => {
            let Some(path) = args.get(1) else {
                print_usage();
                return ExitCode::FAILURE;
            };
            let src = fs::read_to_string(path).expect("failed to read file");
            match parse_source(&src) {
                Ok(m) => {
                    println!("{m:#?}");
                    ExitCode::SUCCESS
                }
                Err(d) => {
                    eprint!("{}", d.render(path, &src));
                    ExitCode::FAILURE
                }
            }
        }
        "tokens" => {
            let Some(path) = args.get(1) else {
                print_usage();
                return ExitCode::FAILURE;
            };
            let src = fs::read_to_string(path).expect("failed to read file");
            match lexer::tokenize(&src) {
                Ok(toks) => {
                    for t in toks {
                        println!("{:>3}:{:<3} {:?}", t.span.line, t.span.col, t.kind);
                    }
                    ExitCode::SUCCESS
                }
                Err(d) => {
                    eprint!("{}", d.render(path, &src));
                    ExitCode::FAILURE
                }
            }
        }
        other => {
            eprintln!("error: unknown subcommand `{other}`\n");
            print_usage();
            ExitCode::FAILURE
        }
    }
}
