use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use apsis_codegen::{emit_target_binary, Target};
use apsis_core::{check_source, lexer, parse_source};
use apsis_ir::{lower_module, Timeline, Vm};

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
        "apsis 0.1.0 — Zero-LLVM Sovereign Compiler & Verifier (https://apsislang.org)\n\
         \n\
         USAGE:\n\
         \x20 apsis check [file.apsis | dir]...                         Verify MVS, linearity, SI units, Pose frames, WCET & contracts\n\
         \x20 apsis run <file.apsis> [--record <trace.apsislog>]        Compile to ApsisIR (with autodiff) and execute `main`\n\
         \x20 apsis replay <trace.apsislog> <file.apsis>                Deterministically replay recorded effects bit-for-bit\n\
         \x20 apsis build <file.apsis> [-o <out>] [--target <target>]   Emit Zero-LLVM native binary (`macos-arm64`, `linux-arm64`, `wasm32`)\n\
         \x20 apsis ir <file.apsis>                                     Dump 16-byte packed SoA ApsisIR SSA & synthesized `@grad_*`\n\
         \x20 apsis ast <file.apsis>                                    Dump parsed AST\n\
         \x20 apsis tokens <file.apsis>                                 Dump lexical token stream"
    );
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_usage();
        return ExitCode::SUCCESS;
    }

    match args[0].as_str() {
        "check" => cmd_check(&args[1..]),
        "run" => cmd_run(&args[1..]),
        "replay" => cmd_replay(&args[1..]),
        "build" => cmd_build(&args[1..]),
        "ir" => cmd_ir(&args[1..]),
        "ast" => cmd_ast(&args[1..]),
        "tokens" => cmd_tokens(&args[1..]),
        other => {
            eprintln!("error: unknown subcommand `{other}`\n");
            print_usage();
            ExitCode::FAILURE
        }
    }
}

fn cmd_check(args: &[String]) -> ExitCode {
    let targets = if !args.is_empty() {
        args.iter().map(PathBuf::from).collect::<Vec<_>>()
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
    let mut total_contracts = 0usize;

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
                total_contracts += summary.contracts_verified;
                println!(
                    "  \x1b[32m✓\x1b[0m {} ({} types, {} fns, {} units, {} spaces, {} contracts)",
                    disp,
                    summary.types,
                    summary.functions,
                    summary.units,
                    summary.spaces,
                    summary.contracts_verified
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
            "\n\x1b[1;32mVerified {} file(s)\x1b[0m ({} types, {} functions, {} contracts) in {:.2} ms — zero external dependencies.",
            files.len(),
            total_types,
            total_fns,
            total_contracts,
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

fn cmd_run(args: &[String]) -> ExitCode {
    let Some(path) = args.first() else {
        print_usage();
        return ExitCode::FAILURE;
    };
    let mut record_path: Option<String> = None;
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--record" {
            record_path = args.get(i + 1).cloned();
            i += 2;
        } else {
            i += 1;
        }
    }

    let src = match fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: cannot read `{path}`: {e}");
            return ExitCode::FAILURE;
        }
    };

    let t0 = Instant::now();
    let (ast, _) = match check_source(&src) {
        Ok(v) => v,
        Err(diags) => {
            for d in diags {
                eprint!("{}", d.render(path, &src));
            }
            return ExitCode::FAILURE;
        }
    };

    let ir = lower_module(&ast);
    let mut vm = Vm::new(&ir, Timeline::new_live());
    match vm.call_fn("main", Vec::new()) {
        Ok((val, _)) => {
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            println!("\x1b[1;32m✓ Returned:\x1b[0m {val:?} ({ms:.2} ms)");
            if let Some(rec) = record_path {
                let bytes = vm.timeline.to_bytes();
                if let Err(e) = fs::write(&rec, &bytes) {
                    eprintln!("error: failed to write flight log `{rec}`: {e}");
                    return ExitCode::FAILURE;
                }
                println!(
                    "\x1b[36mRecorded {} effect event(s)\x1b[0m ({} bytes) -> {rec}",
                    vm.timeline.events.len(),
                    bytes.len()
                );
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("runtime error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn cmd_replay(args: &[String]) -> ExitCode {
    if args.len() < 2 {
        print_usage();
        return ExitCode::FAILURE;
    }
    let log_path = &args[0];
    let src_path = &args[1];

    let log_bytes = match fs::read(log_path) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("error: cannot read flight log `{log_path}`: {e}");
            return ExitCode::FAILURE;
        }
    };
    let timeline = match Timeline::from_replay_bytes(&log_bytes) {
        Ok(tl) => tl,
        Err(e) => {
            eprintln!("error: invalid flight log `{log_path}`: {e}");
            return ExitCode::FAILURE;
        }
    };
    let num_events = timeline.events.len();

    let src = match fs::read_to_string(src_path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: cannot read `{src_path}`: {e}");
            return ExitCode::FAILURE;
        }
    };
    let (ast, _) = match check_source(&src) {
        Ok(v) => v,
        Err(diags) => {
            for d in diags {
                eprint!("{}", d.render(src_path, &src));
            }
            return ExitCode::FAILURE;
        }
    };

    let t0 = Instant::now();
    let ir = lower_module(&ast);
    let mut vm = Vm::new(&ir, timeline);
    match vm.call_fn("main", Vec::new()) {
        Ok((val, _)) => {
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            println!(
                "\x1b[1;36m↺ Replayed {num_events} causal event(s)\x1b[0m -> {val:?} ({ms:.2} ms)"
            );
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("replay error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn cmd_build(args: &[String]) -> ExitCode {
    let Some(path) = args.first() else {
        print_usage();
        return ExitCode::FAILURE;
    };

    let mut target = Target::host_default();
    let mut out_path: Option<PathBuf> = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "-o" => {
                out_path = args.get(i + 1).map(PathBuf::from);
                i += 2;
            }
            "--target" => {
                let Some(tname) = args.get(i + 1) else {
                    eprintln!("error: `--target` expects `macos-arm64`, `linux-arm64`, or `wasm32`");
                    return ExitCode::FAILURE;
                };
                let Some(parsed) = Target::parse(tname) else {
                    eprintln!(
                        "error: unknown target `{tname}` (supported: `macos-arm64`, `linux-arm64`, `wasm32`)"
                    );
                    return ExitCode::FAILURE;
                };
                target = parsed;
                i += 2;
            }
            _ => i += 1,
        }
    }

    let default_out = {
        let stem = Path::new(path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("a.out");
        if target == Target::Wasm32 {
            PathBuf::from(format!("{stem}.wasm"))
        } else {
            PathBuf::from(stem)
        }
    };
    let out = out_path.unwrap_or(default_out);

    let src = match fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: cannot read `{path}`: {e}");
            return ExitCode::FAILURE;
        }
    };

    let t0 = Instant::now();
    let (ast, _) = match check_source(&src) {
        Ok(v) => v,
        Err(diags) => {
            for d in diags {
                eprint!("{}", d.render(path, &src));
            }
            return ExitCode::FAILURE;
        }
    };

    let ir = lower_module(&ast);
    let bytes = match emit_target_binary(&ir, target) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("codegen error: {e}");
            return ExitCode::FAILURE;
        }
    };

    if let Err(e) = fs::write(&out, &bytes) {
        eprintln!("error: failed to write `{}`: {e}", out.display());
        return ExitCode::FAILURE;
    }

    #[cfg(unix)]
    if target != Target::Wasm32 {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&out, fs::Permissions::from_mode(0o755));
    }

    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "\x1b[1;32m✓ Built Zero-LLVM {:?} binary\x1b[0m -> `{}` ({} bytes in {:.2} ms)",
        target,
        out.display(),
        bytes.len(),
        ms
    );
    ExitCode::SUCCESS
}

fn cmd_ir(args: &[String]) -> ExitCode {
    let Some(path) = args.first() else {
        print_usage();
        return ExitCode::FAILURE;
    };
    let src = fs::read_to_string(path).expect("failed to read file");
    match check_source(&src) {
        Ok((ast, _)) => {
            let ir = lower_module(&ast);
            print!("{}", ir.dump());
            ExitCode::SUCCESS
        }
        Err(diags) => {
            for d in diags {
                eprint!("{}", d.render(path, &src));
            }
            ExitCode::FAILURE
        }
    }
}

fn cmd_ast(args: &[String]) -> ExitCode {
    let Some(path) = args.first() else {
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

fn cmd_tokens(args: &[String]) -> ExitCode {
    let Some(path) = args.first() else {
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
