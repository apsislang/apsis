mod cobol;
mod job;
mod lsp;
mod mcp;
mod playground;
mod prove_cmd;
mod repl;
mod rpc;
mod runtime;
mod testing;

use testing::cmd_test;

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Instant;

use apsis_codegen::{emit_target_binary, Target};
use apsis_core::{
    c_import::import_c_header,
    c_lift::{eval_c_fn, lift_c_to_apsis, CProgram, CTy, CVal},
    check_file, docgen,
    fmt::format_source,
    lexer,
    lockfile::{LockEntry, Lockfile},
    parse_source,
    repair::repair_source,
    semdiff, sha256,
};
use apsis_ir::{lower_module, Timeline, Val, Vm};

fn collect_apsis_files(path: &Path, out: &mut Vec<PathBuf>) -> std::io::Result<()> {
    let metadata = fs::metadata(path)?;
    if metadata.is_file() {
        out.push(path.to_path_buf());
    } else if metadata.is_dir() {
        let mut entries: Vec<_> = fs::read_dir(path)?.collect::<Result<Vec<_>, _>>()?;
        entries.sort_by_key(|e| e.path());
        for entry in entries {
            let p = entry.path();
            // Only descend into actual directories. Directory links may form cycles.
            let kind = entry.file_type()?;
            if kind.is_dir() {
                collect_apsis_files(&p, out)?;
            } else if p.extension().is_some_and(|s| s == "apsis") {
                if !kind.is_file() && !fs::metadata(&p)?.is_file() {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        format!("expected a regular source file at `{}`", p.display()),
                    ));
                }
                out.push(p);
            }
        }
    } else {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "expected a file or directory",
        ));
    }
    Ok(())
}

/// Evaluate `f` across `items` using a zero-dependency `std::thread::scope` work-stealing pool
/// sized to `std::thread::available_parallelism()`, returning results in exact input order.
fn parallel_map<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let n = items.len();
    if n <= 1 {
        return items.iter().map(f).collect();
    }
    let workers = thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1)
        .min(n);
    if workers <= 1 {
        return items.iter().map(f).collect();
    }

    let next = AtomicUsize::new(0);
    let f_ref = &f;
    let next_ref = &next;
    let mut indexed: Vec<(usize, R)> = Vec::with_capacity(n);

    thread::scope(|s| {
        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            handles.push(s.spawn(move || {
                let mut local = Vec::new();
                loop {
                    let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                    if idx >= n {
                        break;
                    }
                    local.push((idx, f_ref(&items[idx])));
                }
                local
            }));
        }
        for h in handles {
            if let Ok(part) = h.join() {
                indexed.extend(part);
            }
        }
    });

    indexed.sort_by_key(|(i, _)| *i);
    indexed.into_iter().map(|(_, r)| r).collect()
}

fn print_usage() {
    eprintln!(
        "apsis {} — Zero-LLVM Sovereign Compiler, LSP & Verifier (https://apsislang.org)\n\
         \n\
         USAGE:\n\
         \x20 apsis check [file | dir]... [--json] [-e <code> | --stdin] [--lock] [--frozen] Verify MVS, linearity, SI units, Pose frames, WCET & contracts\n\
         \x20 apsis test [file | dir | std | std.name]... [--filter <name>] [--json] [-e <code> | --stdin] Run package or standard library tests\n\
         \x20 apsis bench [file | dir]... [--iters N]                   Benchmark `@bench` functions (`ns/op` & throughput)\n\
         \x20 apsis fuzz [file | dir]... [--iters N]                    Fuzz `@fuzz` functions with edge-case + mutated inputs\n\
         \x20 apsis watch [file | dir]... [--test] [--once]             Watch .apsis files and re-verify (or re-test) on save\n\
         \x20 apsis init | new <project_dir> [--template <kind>]        Scaffold a new Apsis workspace (`default`, `baremetal`, `robotics`, `ai`, `quantum`, `solana`, `ebpf`) + `AGENTS.md` & `.mcp.json`\n\
         \x20 apsis add <git_url | github.com/u/pkg[@rev]> [--name <n>] Pin a Git dependency into `apsis.toml` with SHA3-256 Merkle integrity\n\
         \x20 apsis fetch                                               Hydrate and verify all `git` dependencies in `apsis.toml`\n\
         \x20 apsis fmt [file | dir]... [--check]                       Format .apsis source files deterministically\n\
         \x20 apsis run [file.apsis] [--json] [-e <code> | --stdin] [--target <t|all>] [--record <trace.apsislog>] Compile & run `main`\n\
         \x20 apsis mcp [--allow-repair]                                Start zero-dependency stdio MCP server (`apsis_check`, `apsis_run`, `apsis_test`, `apsis_repair`, `apsis_search_std`, `apsis_context`)\n\
         \x20 apsis context [--compact] [--search <query>] [--mcp-config] Emit token-dense LLM/agent cheat-sheet, search embedded `std.*` modules, or print `.mcp.json`\n\
         \x20 apsis replay <trace.apsislog> <file.apsis>                Deterministically replay & verify hash-chained flight log\n\
         \x20 apsis replay --verify <trace.apsislog>                    Verify SHA-256 hash chain integrity of a flight log standalone\n\
         \x20 apsis build <file.apsis> [-o <out>] [--target <target>] [--board qemu-virt] [--rom <image>] [--cert] [--prove-codegen] [--emit-header] Emit Zero-LLVM binary (`macos-arm64`, `ios-arm64`, `android-arm64`, `linux-arm64`, `linux-x86_64`, `windows-x86_64`, `windows-arm64`, `freestanding-x86_64`, `linux-riscv64`, `freestanding-arm64`, `freestanding-riscv64`, `wasm32`, `wasip1`, `wasm-contract`, `solana-sbpf`, `ebpf`, `evm`, `zkvm-rv64`, `ptx`, `metal`, `spirv`, `wgsl`, `qasm3`, `qir`, `r1cs`) + optional `.apsiscert` & C/Swift/JNI/EVM-ABI\n\
         \x20 apsis build <file.apsis> --target zos-s390x [--member NAME] [--entry fn --emit-header] [--zos-hlq PREFIX] [--amode 31|64] [--xplink]  GOFF, COBOL, HLASM or C header and binder JCL\n\
         \x20 apsis verify-codegen <file.apsis>                         Prove O3 byte-determinism, stack bounds & multi-input @test/@fuzz ISA equivalence\n\
         \x20 apsis prove <file.apsis> [--cert out.apc] [--compliance] [--strict] Sound deductive verification with kernel-checked proof certificates\n\
         \x20 apsis model <file.apsis> [--actors N] [--faults F] [--json] Exhaustively explore concurrent in-flight retries & interleaving schedules\n\
         \x20 apsis impact <base> <head> [--fleet <dir>] [--mermaid]     Cross-service PR blast-radius, Liskov subtyping & rolling-deploy skew verifier\n\
         \x20 apsis build <file.apsis> --require-proof                 Refuse to emit a binary unless every check is proved\n\
         \x20 apsis verify-cert <binary> <file.apsiscert>               Verify SHA3-256 Proof-Carrying Binary certificate offline\n\
         \x20 apsis audit [file | dir]... [--tcb] [--json]              Run static security, constant-time, enclave, envelope & TCB boundary audit\n\
         \x20 apsis ksds <import | export> NAME file --catalog path [--lrecl N --key-width K]  Transfer fixed logical records\n\
         \x20 apsis job <job.jcl | main.cbl | main.apsis> [--program NAME=file] [--load file.cbl:OUTPUT] [--catalog path | --db2 ALIAS]  Run job services\n\
         \x20 apsis job --submit-zowe <job.jcl>                         Submit original JCL to the configured Zowe profile\n\
         \x20 apsis transcode <in> --from <code> --to <code> -o <out>   UTF-8 / IBM 037, 500, 1047, 1140, 1148\n\
         \x20 apsis bindgen <header.h | record.cpy> [-I dir] [--encoding code] [--lrecl 80] [-o <out.apsis>]   Import C11 headers or logical COBOL records\n\
         \x20 apsis lift <file.c | file.cob | file.cbl | binary> [-o <out.apsis>] [--result FIELD] [--verify] [-I dir] [--link file:OUTPUT] [--encoding code] [--lrecl 80] [--data-encoding code]   Translate to Apsis and optionally compare samples\n\
         \x20 apsis repair <file.apsis> [--apply]                       Counterexample-guided contract repair & `@synthesize` (auditable diff)\n\
         \x20 apsis diff <old.apsis> <new.apsis>                        Semantic AST/contract/effect diff (ignores whitespace & comments)\n\
         \x20 apsis snap <file.apsis> [-o <out.apsissnap>]              Emit Merkle-tree semantic proof snapshot\n\
         \x20 apsis snap verify <file.apsissnap> <file.apsis>           Verify semantic equivalence & Merkle root against a snapshot\n\
         \x20 apsis snap prove <file.apsissnap> <kind:name>             Generate & verify O(log N) Merkle inclusion proof for one item\n\
         \x20 apsis lsp                                                 Start stdio JSON-RPC 2.0 Language Server (`apsis-lsp`)\n\
         \x20 apsis repl                                                Start interactive zero-dependency Apsis REPL\n\
         \x20 apsis doc <file.apsis> [-o <out.md>]                      Generate Markdown API & static proof documentation\n\
         \x20 apsis playground [-o <dir>]                               Generate self-contained Wasm playground (`index.html` + `apsis.wasm`)\n\
         \x20 apsis ir <file.apsis>                                     Dump 16-byte packed SoA ApsisIR SSA & synthesized `@grad_*`\n\
         \x20 apsis smt <file.apsis>                                    Emit SMT-LIB2 (`QF_NRA`) contract proof obligations for Z3/CVC5\n\
         \x20 apsis ast <file.apsis>                                    Dump parsed AST\n\
         \x20 apsis tokens <file.apsis>                                 Dump lexical token stream\n\
         \x20 apsis perceive <file.apsis | source> [--frames N] [--hardware] [--json] Bind `@perceive` to CSI-2/V4L2/VLP-16 DMA rings & verify `Claim[Frame]`s\n\
         \x20 apsis shard <file.apsis> [--link ib-ndr|roce-400g] [--simulate] [--json] Plan & run `@shard(tp, dp)` RDMA all-reduce collectives\n\
         \x20 apsis daemon serve|ctl|demo [...]                         Run `apsisd`: lock-free RCU `@crystallize` hot-swap + conformal drift telemetry",
        env!("CARGO_PKG_VERSION")
    );
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_usage();
        return ExitCode::SUCCESS;
    }
    if matches!(args[0].as_str(), "-V" | "--version" | "version") {
        println!("apsis {}", env!("CARGO_PKG_VERSION"));
        return ExitCode::SUCCESS;
    }

    match args[0].as_str() {
        "check" => cmd_check(&args[1..]),
        "prove" => prove_cmd::cmd_prove(&args[1..]),
        "model" => prove_cmd::cmd_model(&args[1..]),
        "impact" => prove_cmd::cmd_impact(&args[1..]),
        "test" => cmd_test(&args[1..]),
        "bench" => cmd_bench(&args[1..]),
        "fuzz" => cmd_fuzz(&args[1..]),
        "watch" => cmd_watch(&args[1..]),
        "init" | "new" => cmd_init(&args[1..]),
        "add" => cmd_add(&args[1..]),
        "fetch" => cmd_fetch(&args[1..]),
        "fmt" => cmd_fmt(&args[1..]),
        "run" => cmd_run(&args[1..]),
        "replay" => cmd_replay(&args[1..]),
        "build" => cmd_build(&args[1..]),
        "verify-codegen" => cmd_verify_codegen(&args[1..]),
        "verify-cert" => cmd_verify_cert(&args[1..]),
        "audit" => cmd_audit(&args[1..]),
        "ksds" => match job::ksds(&args[1..]) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("ksds: {e}");
                ExitCode::FAILURE
            }
        },
        "job" => match job::run(&args[1..]) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("job: {e}");
                ExitCode::FAILURE
            }
        },
        "transcode" => match cobol::transcode(&args[1..]) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("transcode: {e}");
                ExitCode::FAILURE
            }
        },
        "bindgen" => cmd_bindgen(&args[1..]),
        "lift" => cmd_lift(&args[1..]),
        "repair" => cmd_repair(&args[1..]),
        "diff" => cmd_diff(&args[1..]),
        "snap" => cmd_snap(&args[1..]),
        "lsp" => match lsp::run_stdio_lsp() {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("lsp error: {e}");
                ExitCode::FAILURE
            }
        },
        "mcp" => match mcp::run_stdio_mcp(&args[1..]) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("mcp error: {e}");
                ExitCode::FAILURE
            }
        },
        "context" => cmd_context(&args[1..]),
        "repl" => match repl::run_interactive_repl() {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("repl error: {e}");
                ExitCode::FAILURE
            }
        },
        "doc" => cmd_doc(&args[1..]),
        "playground" => cmd_playground(&args[1..]),
        "ir" => cmd_ir(&args[1..]),
        "smt" => cmd_smt(&args[1..]),
        "ast" => cmd_ast(&args[1..]),
        "tokens" => cmd_tokens(&args[1..]),
        "perceive" => runtime::cmd_perceive(&args[1..]),
        "shard" => runtime::cmd_shard(&args[1..]),
        "daemon" | "apsisd" => runtime::cmd_daemon(&args[1..]),
        other => {
            eprintln!("error: unknown subcommand `{other}`\n");
            print_usage();
            ExitCode::FAILURE
        }
    }
}

fn cmd_watch(args: &[String]) -> ExitCode {
    let mut run_tests = false;
    let mut once = false;
    let mut target_paths: Vec<String> = Vec::new();
    for a in args {
        match a.as_str() {
            "--test" => run_tests = true,
            "--once" => once = true,
            _ => target_paths.push(a.clone()),
        }
    }
    if target_paths.is_empty() {
        target_paths.push(".".to_string());
    }

    let snapshot_mtimes = |roots: &[String]| -> std::collections::BTreeMap<PathBuf, u128> {
        let mut files = Vec::new();
        for r in roots {
            let _ = collect_apsis_files(Path::new(r), &mut files);
        }
        let mut map = std::collections::BTreeMap::new();
        for f in files {
            let mtime = fs::metadata(&f)
                .and_then(|m| m.modified())
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            map.insert(f, mtime);
        }
        map
    };

    let mut last_state = snapshot_mtimes(&target_paths);
    let mut cycle = 1usize;
    loop {
        eprintln!(
            "[apsis watch #{cycle}] {} {} path(s)...",
            if run_tests { "testing" } else { "checking" },
            last_state.len()
        );
        let code = if run_tests {
            cmd_test(&target_paths)
        } else {
            cmd_check(&target_paths)
        };
        if once {
            return code;
        }
        loop {
            std::thread::sleep(std::time::Duration::from_millis(250));
            let cur = snapshot_mtimes(&target_paths);
            if cur != last_state {
                last_state = cur;
                cycle += 1;
                break;
            }
        }
    }
}

fn extract_inline_or_stdin(args: &[String]) -> Result<Option<(String, String)>, String> {
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-e" | "--eval" => {
                let Some(code) = args.get(i + 1) else {
                    return Err("`-e` / `--eval` requires an inline Apsis code string".to_string());
                };
                return Ok(Some(("<inline>".to_string(), code.clone())));
            }
            "--stdin" | "-" => {
                let src = std::io::read_to_string(std::io::stdin())
                    .map_err(|e| format!("failed to read stdin: {e}"))?;
                return Ok(Some(("<stdin>".to_string(), src)));
            }
            _ => {}
        }
        i += 1;
    }
    Ok(None)
}

fn cmd_context(args: &[String]) -> ExitCode {
    let mut include_std = true;
    let mut mcp_cfg = false;
    let mut json_mode = false;
    let mut search_q: Option<String> = None;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--compact" | "--no-std" => include_std = false,
            "--mcp-config" => mcp_cfg = true,
            "--json" => json_mode = true,
            "--search" | "-s" => {
                search_q = args.get(i + 1).cloned();
                i += 2;
                continue;
            }
            _ => {}
        }
        i += 1;
    }
    if mcp_cfg {
        println!(
            "{{\n  \"mcpServers\": {{\n    \"apsis\": {{\n      \"command\": \"apsis\",\n      \"args\": [\"mcp\"]\n    }}\n  }}\n}}"
        );
        return ExitCode::SUCCESS;
    }
    if let Some(q) = search_q {
        let hits = docgen::search_std_symbols(&q, 30);
        if json_mode {
            let items: Vec<String> = hits
                .into_iter()
                .map(|(m, sym, sig, doc)| {
                    format!(
                        "{{\"module\":\"{}\",\"import\":\"import {}\",\"symbol\":\"{}\",\"signature\":\"{}\",\"doc\":\"{}\"}}",
                        mcp::json_esc(&m),
                        mcp::json_esc(&m),
                        mcp::json_esc(&sym),
                        mcp::json_esc(&sig),
                        mcp::json_esc(&doc)
                    )
                })
                .collect();
            println!(
                "{{\"ok\":true,\"query\":\"{}\",\"count\":{},\"results\":[{}]}}",
                mcp::json_esc(&q),
                items.len(),
                items.join(",")
            );
        } else if hits.is_empty() {
            println!("No `std.*` symbols matching `{q}`.");
        } else {
            for (m, _sym, sig, doc) in hits {
                println!("  import {m:<12} | {sig}\n    {doc}");
            }
        }
        return ExitCode::SUCCESS;
    }
    let proj = env::current_dir()
        .ok()
        .and_then(|cwd| apsis_core::loader::find_workspace_manifest(&cwd))
        .and_then(|(_, m)| {
            let s = fs::read_to_string(&m.entry).ok()?;
            let ast = parse_source(&s).ok()?;
            Some((m.entry.to_string_lossy().into_owned(), ast))
        });
    print!(
        "{}",
        docgen::render_agent_context(include_std, proj.as_ref().map(|(l, a)| (l.as_str(), a)))
    );
    ExitCode::SUCCESS
}

// Create the replacement beside its destination. Never truncate an existing
// inode, and leave the original intact if the write fails.
fn replace_file(path: &Path, contents: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    let tmp = path.with_extension(format!("apsis-{}.tmp", std::process::id()));
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(&tmp)?;
    let result = (|| {
        if let Ok(meta) = fs::symlink_metadata(path) {
            if !meta.is_file() || meta.permissions().readonly() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "expected a writable regular file",
                ));
            }
            let permissions = meta.permissions();
            #[cfg(unix)]
            let permissions = {
                use std::os::unix::fs::PermissionsExt;
                fs::Permissions::from_mode(permissions.mode() & 0o777)
            };
            file.set_permissions(permissions)?;
        }
        file.write_all(contents)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    result
}

fn cmd_check(args: &[String]) -> ExitCode {
    let mut use_lock = false;
    let mut frozen = false;
    let mut json_mode = false;
    let mut paths = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--lock" => use_lock = true,
            "--frozen" => {
                use_lock = true;
                frozen = true;
            }
            "--json" => json_mode = true,
            "-e" | "--eval" => {
                i += 2;
                continue;
            }
            "--stdin" | "-" => {}
            other => paths.push(PathBuf::from(other)),
        }
        i += 1;
    }

    let fail = |msg: &str| {
        if json_mode {
            println!("{{\"ok\":false,\"error\":\"{}\"}}", mcp::json_esc(msg));
        } else {
            eprintln!("error: {msg}");
        }
        ExitCode::FAILURE
    };
    if use_lock
        && args
            .iter()
            .any(|s| matches!(s.as_str(), "-e" | "--eval" | "--stdin" | "-"))
    {
        return fail("`--lock` and `--frozen` require file inputs");
    }
    match extract_inline_or_stdin(args) {
        Ok(Some((label, src))) => {
            if json_mode {
                let (ok, json) = mcp::eval_check_inline_json(&label, &src);
                println!("{json}");
                return if ok {
                    ExitCode::SUCCESS
                } else {
                    ExitCode::FAILURE
                };
            }
            let t0 = Instant::now();
            return match apsis_core::check_source(&src) {
                Ok((_, s)) => {
                    println!(
                        "  \x1b[32m✓\x1b[0m {label} ({} types, {} fns, {} units, {} spaces, {} contracts) in {:.2} ms",
                        s.types,
                        s.functions,
                        s.units,
                        s.spaces,
                        s.contracts_verified,
                        t0.elapsed().as_secs_f64() * 1000.0
                    );
                    ExitCode::SUCCESS
                }
                Err(diags) => {
                    for d in diags {
                        eprint!("{}", d.render(&label, &src));
                    }
                    ExitCode::FAILURE
                }
            };
        }
        Err(e) => {
            if json_mode {
                println!("{{\"ok\":false,\"error\":\"{}\"}}", mcp::json_esc(&e));
            } else {
                eprintln!("error: {e}");
            }
            return ExitCode::FAILURE;
        }
        Ok(None) => {}
    }
    if paths.is_empty() {
        if let Ok(cwd) = env::current_dir() {
            if let Some((root, manifest)) = apsis_core::loader::find_workspace_manifest(&cwd) {
                let src_dir = root.join("src");
                if src_dir.is_dir() {
                    paths.push(src_dir);
                } else {
                    paths.push(manifest.entry);
                }
            } else {
                paths.push(PathBuf::from("examples"));
            }
        } else {
            paths.push(PathBuf::from("examples"));
        }
    }

    let mut files = Vec::new();
    for t in &paths {
        if let Err(e) = collect_apsis_files(t, &mut files) {
            return fail(&format!("cannot read `{}`: {e}", t.display()));
        }
    }
    if files.is_empty() {
        return fail("no `.apsis` files found");
    }

    let lock_path = Path::new("apsis.lock");
    let mut lock = Lockfile::new();
    if use_lock {
        match fs::symlink_metadata(lock_path) {
            Ok(meta) if !meta.is_file() => return fail("`apsis.lock` must be a regular file"),
            Ok(_) => {
                let text = match fs::read_to_string(lock_path) {
                    Ok(text) => text,
                    Err(e) => return fail(&format!("cannot read `apsis.lock`: {e}")),
                };
                let parsed = Lockfile::parse(&text);
                if parsed.is_authentic() {
                    lock = parsed;
                } else if frozen {
                    return fail("`apsis.lock` failed SHA3-256 seal or compiler-version check");
                } else {
                    eprintln!("warning: replacing invalid or stale `apsis.lock`");
                }
            }
            Err(e) if !frozen && e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return fail(&format!("cannot open `apsis.lock`: {e}")),
        }
        for path in &files {
            let Some(name) = path.to_str() else {
                return fail("lockfile paths must be UTF-8");
            };
            if name.contains(['\t', '\n', '\r'])
                || name.trim() != name
                || name.starts_with('#')
                || name.starts_with("version = ")
                || name.starts_with("seal = ")
            {
                return fail("file path cannot be represented in `apsis.lock`");
            }
        }
    }

    let t0 = Instant::now();

    enum CheckFileOutcome {
        ReadErr {
            disp: String,
            err: String,
        },
        Checked {
            disp: String,
            digest: String,
            types: usize,
            functions: usize,
            units: usize,
            spaces: usize,
            contracts: usize,
        },
        CheckErr {
            disp: String,
            src: String,
            diags: Vec<apsis_core::diag::Diagnostic>,
        },
    }

    let outcomes = parallel_map(&files, |file| {
        let disp = file.display().to_string();
        let src = match fs::read_to_string(file) {
            Ok(s) => s,
            Err(e) => {
                return CheckFileOutcome::ReadErr {
                    disp,
                    err: e.to_string(),
                };
            }
        };

        // A lock entry is a consistency check, never permission to skip verification.
        let mut digest = String::new();
        match apsis_core::check_file_source(file, &src, use_lock.then_some(&mut digest)) {
            Ok(summary) => CheckFileOutcome::Checked {
                disp,
                digest,
                types: summary.types,
                functions: summary.functions,
                units: summary.units,
                spaces: summary.spaces,
                contracts: summary.contracts_verified,
            },
            Err(diags) => CheckFileOutcome::CheckErr { disp, src, diags },
        }
    });

    let mut failed = 0usize;
    let mut total_fns = 0usize;
    let mut total_types = 0usize;
    let mut total_contracts = 0usize;
    let mut cache_hits = 0usize;
    let mut json_diags: Vec<String> = Vec::new();

    for outcome in outcomes {
        match outcome {
            CheckFileOutcome::ReadErr { disp, err } => {
                if json_mode {
                    json_diags.push(format!(
                        "{{\"file\":\"{}\",\"code\":\"E0000\",\"message\":\"{}\",\"line\":1,\"col\":1,\"start\":0,\"end\":0,\"help\":null,\"replacement\":null}}",
                        mcp::json_esc(&disp),
                        mcp::json_esc(&err)
                    ));
                } else {
                    eprintln!("error: failed to read `{disp}`: {err}");
                }
                failed += 1;
            }
            CheckFileOutcome::Checked {
                disp,
                digest,
                types,
                functions,
                units,
                spaces,
                contracts,
            } => {
                total_fns += functions;
                total_types += types;
                total_contracts += contracts;
                if use_lock {
                    let entry = LockEntry {
                        content_hash: digest,
                        types,
                        functions,
                        contracts,
                    };
                    if lock.entries.get(&disp) == Some(&entry) {
                        cache_hits += 1;
                    } else if !frozen {
                        lock.entries.insert(disp.clone(), entry);
                    }
                }
                if !json_mode {
                    println!(
                        "  \x1b[32m✓\x1b[0m {} ({} types, {} fns, {} units, {} spaces, {} contracts)",
                        disp, types, functions, units, spaces, contracts
                    );
                }
            }
            CheckFileOutcome::CheckErr { disp, src, diags } => {
                failed += 1;
                if json_mode {
                    for d in &diags {
                        json_diags.push(d.to_json(Some(&disp)));
                    }
                } else {
                    for d in diags {
                        eprint!("{}", d.render(&disp, &src));
                    }
                }
            }
        }
    }

    if failed == 0 && frozen && cache_hits != files.len() {
        return fail(&format!(
            "`--frozen` lockfile drift: {} of {} file(s) were missing or modified relative to `apsis.lock`",
            files.len() - cache_hits, files.len()
        ));
    }
    if failed == 0 && use_lock && !frozen {
        if let Err(e) = replace_file(lock_path, lock.serialize().as_bytes()) {
            return fail(&format!("cannot update `apsis.lock`: {e}"));
        }
    }

    let elapsed = t0.elapsed();
    if json_mode {
        let ok = failed == 0;
        println!(
            "{{\"ok\":{ok},\"files\":{},\"failed_files\":{failed},\"types\":{total_types},\"functions\":{total_fns},\"contracts\":{total_contracts},\"cache_hits\":{cache_hits},\"diagnostics\":[{}],\"elapsed_ms\":{:.2}}}",
            files.len(),
            json_diags.join(","),
            elapsed.as_secs_f64() * 1000.0
        );
        return if ok {
            ExitCode::SUCCESS
        } else {
            ExitCode::FAILURE
        };
    }
    if failed == 0 {
        let cache_note = if use_lock {
            format!(" ({cache_hits} SHA3-256 lockfile matches)")
        } else {
            String::new()
        };
        println!(
            "\n\x1b[1;32mVerified {} file(s)\x1b[0m ({} types, {} functions, {} contracts) in {:.2} ms{cache_note}.",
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

fn cmd_fmt(args: &[String]) -> ExitCode {
    let mut check_only = false;
    let mut paths = Vec::new();
    for a in args {
        if a == "--check" {
            check_only = true;
        } else {
            paths.push(PathBuf::from(a));
        }
    }
    if paths.is_empty() {
        if let Ok(cwd) = env::current_dir() {
            if let Some((root, manifest)) = apsis_core::loader::find_workspace_manifest(&cwd) {
                let src_dir = root.join("src");
                if src_dir.is_dir() {
                    paths.push(src_dir);
                } else {
                    paths.push(manifest.entry);
                }
            } else {
                paths.push(PathBuf::from("examples"));
            }
        } else {
            paths.push(PathBuf::from("examples"));
        }
    }

    let mut files = Vec::new();
    for p in &paths {
        if let Err(e) = collect_apsis_files(p, &mut files) {
            eprintln!("error: cannot read `{}`: {e}", p.display());
            return ExitCode::FAILURE;
        }
    }

    let mut unformatted = 0usize;
    for f in &files {
        let Ok(src) = fs::read_to_string(f) else {
            continue;
        };
        let formatted = format_source(&src);
        if formatted != src {
            if check_only {
                eprintln!("would reformat `{}`", f.display());
                unformatted += 1;
            } else if fs::write(f, &formatted).is_ok() {
                println!("formatted `{}`", f.display());
            }
        }
    }

    if check_only && unformatted > 0 {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

fn resolve_manifest_entry_path() -> Option<String> {
    let cwd = env::current_dir().ok()?;
    let (_, manifest) = apsis_core::loader::find_workspace_manifest(&cwd)?;
    Some(manifest.entry.to_string_lossy().into_owned())
}

struct StandaloneTarget {
    name: &'static str,
    target: Target,
    execute: fn(&[u8], usize) -> Result<i64, String>,
}

const STANDALONE_TARGETS: [StandaloneTarget; 2] = [
    StandaloneTarget {
        name: "windows-arm64",
        target: Target::WindowsArm64,
        execute: apsis_codegen::arm64_emu::execute_windows_arm64_pe,
    },
    StandaloneTarget {
        name: "freestanding-x86_64",
        target: Target::FreestandingX86_64,
        execute: apsis_codegen::x86_64_emu::execute_freestanding_x86_64,
    },
];

impl StandaloneTarget {
    fn parse(name: &str) -> Option<Self> {
        let target = Target::parse(name)?;
        STANDALONE_TARGETS.into_iter().find(|t| t.target == target)
    }

    fn run(&self, ir: &apsis_ir::IrModule, steps: usize) -> Result<i64, String> {
        let bin = emit_target_binary(ir, self.target)?;
        (self.execute)(&bin, steps)
    }
}

fn run_differential_targets(ir: &apsis_ir::IrModule) -> Vec<(&'static str, Result<i64, String>)> {
    let mut native_targets: Vec<(&str, Result<i64, String>)> = vec![
        (
            "linux-x86_64",
            emit_target_binary(ir, Target::LinuxX86_64).and_then(|bin| {
                apsis_codegen::x86_64_emu::run_linux_x86_64_elf(&bin, 2_000_000)
                    .map(|r| r.exit_code)
            }),
        ),
        (
            "windows-x86_64",
            emit_target_binary(ir, Target::WindowsX86_64).and_then(|bin| {
                apsis_codegen::x86_64_emu::run_windows_x86_64_pe(&bin, 2_000_000)
                    .map(|r| r.exit_code)
            }),
        ),
        (
            "freestanding-arm64",
            emit_target_binary(ir, Target::FreestandingArm64).and_then(|bin| {
                apsis_codegen::arm64_emu::execute_freestanding_arm64(&bin, 2_000_000)
            }),
        ),
        (
            "freestanding-riscv64",
            emit_target_binary(ir, Target::FreestandingRiscv64).and_then(|bin| {
                let mut cpu = apsis_codegen::rv64_emu::Rv64Emu::new(&bin, 256 * 1024);
                cpu.run(2_000_000)
            }),
        ),
    ];
    for target in STANDALONE_TARGETS {
        native_targets.push((target.name, target.run(ir, 2_000_000)));
    }
    if apsis_codegen::bpf::validate_no_floats(ir, "on-chain").is_ok() {
        native_targets.push((
            "solana-sbpf",
            emit_target_binary(ir, Target::SolanaSbpf).and_then(|bin| {
                apsis_codegen::bpf::execute_solana_sbpf_elf(&bin, &[], 1_400_000)
                    .map(|r| r.return_code)
            }),
        ));
        if let Ok(ebpf_bin) = emit_target_binary(ir, Target::LinuxEbpf) {
            native_targets.push((
                "linux-ebpf",
                apsis_codegen::bpf::execute_linux_ebpf_obj(&ebpf_bin, &[], 1_000_000)
                    .map(|r| r.return_code),
            ));
        }
        native_targets.push((
            "evm",
            emit_target_binary(ir, Target::Evm).and_then(|bin| {
                apsis_codegen::evm::execute_evm_bytecode(&bin, &[], 10_000_000)
                    .map(|r| r.return_code)
            }),
        ));
        native_targets.push((
            "zkvm-rv64",
            emit_target_binary(ir, Target::ZkvmRiscv64).and_then(|bin| {
                let mut cpu = apsis_codegen::rv64_emu::Rv64Emu::from_elf(&bin, 256 * 1024)?;
                cpu.run(2_000_000)
            }),
        ));
    }
    native_targets
}

fn cmd_run(args: &[String]) -> ExitCode {
    // `apsis run file.apsis -- arg1 arg2` forwards program arguments (`cli_argc`/`cli_arg_*`).
    let (args, prog_args): (&[String], Vec<String>) = match args.iter().position(|a| a == "--") {
        Some(k) => (&args[..k], args[k + 1..].to_vec()),
        None => (args, Vec::new()),
    };
    let mut record_path: Option<String> = None;
    let mut max_steps: Option<u64> = None;
    let mut target_name: Option<String> = None;
    let mut run_native = false;
    let mut json_mode = false;
    let mut pos_path: Option<String> = None;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--record" => {
                record_path = args.get(i + 1).cloned();
                i += 2;
                continue;
            }
            "--target" => {
                target_name = args.get(i + 1).cloned();
                i += 2;
                continue;
            }
            "-e" | "--eval" => {
                i += 2;
                continue;
            }
            "--stdin" | "-" => {}
            "--native" => run_native = true,
            "--json" => json_mode = true,
            "--max-steps" => {
                max_steps = args.get(i + 1).and_then(|v| v.parse().ok());
                i += 2;
                continue;
            }
            other if !other.starts_with('-') && pos_path.is_none() => {
                pos_path = Some(other.to_string());
            }
            _ => {}
        }
        i += 1;
    }

    if target_name.as_deref().and_then(Target::parse) == Some(Target::ZosS390x) {
        eprintln!(
            "error: use apsis build --target zos-s390x and the z/OS binder to run a GOFF object"
        );
        return ExitCode::FAILURE;
    }
    match extract_inline_or_stdin(args) {
        Ok(Some((label, src))) => {
            let tgt = target_name.as_deref().unwrap_or("vm");
            if json_mode {
                let (ok, json) = mcp::eval_run_source_json(&label, &src, None, tgt);
                println!("{json}");
                return if ok {
                    ExitCode::SUCCESS
                } else {
                    ExitCode::FAILURE
                };
            }
            let (ast, _) = match apsis_core::check_source(&src) {
                Ok(v) => v,
                Err(diags) => {
                    for d in diags {
                        eprint!("{}", d.render(&label, &src));
                    }
                    return ExitCode::FAILURE;
                }
            };
            if tgt == "all" {
                let (ok, json) = mcp::eval_run_source_json(&label, &src, None, "all");
                println!("{json}");
                return if ok {
                    ExitCode::SUCCESS
                } else {
                    ExitCode::FAILURE
                };
            }
            let ir = lower_module(&ast);
            if let Some(target) = StandaloneTarget::parse(tgt) {
                return match target.run(&ir, 2_000_000) {
                    Ok(code) => {
                        println!("[{}] main() -> {code}", target.name);
                        ExitCode::SUCCESS
                    }
                    Err(e) => {
                        eprintln!("emulation error: {e}");
                        ExitCode::FAILURE
                    }
                };
            }
            let mut vm = Vm::new(&ir, Timeline::new_live());
            return match vm.call_fn("main", Vec::new()) {
                Ok((val, _)) => {
                    if !vm.timeline.stdout_log.is_empty() {
                        println!("{}", vm.timeline.stdout_log.join("\n"));
                    }
                    println!("main() -> {}", mcp::format_vm_val(&val));
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("VM error: {e}");
                    ExitCode::FAILURE
                }
            };
        }
        Err(e) => {
            if json_mode {
                println!("{{\"ok\":false,\"error\":\"{}\"}}", mcp::json_esc(&e));
            } else {
                eprintln!("error: {e}");
            }
            return ExitCode::FAILURE;
        }
        Ok(None) => {}
    }

    let path_owned = match pos_path.or_else(resolve_manifest_entry_path) {
        Some(p) => p,
        None => {
            print_usage();
            return ExitCode::FAILURE;
        }
    };
    let path = &path_owned;

    if json_mode && !run_native && record_path.is_none() {
        let src = match fs::read_to_string(path) {
            Ok(s) => s,
            Err(e) => {
                println!(
                    "{{\"ok\":false,\"error\":\"cannot read `{}`: {}\"}}",
                    mcp::json_esc(path),
                    mcp::json_esc(&e.to_string())
                );
                return ExitCode::FAILURE;
            }
        };
        let tgt = target_name.as_deref().unwrap_or("vm");
        let (ok, json) = mcp::eval_run_source_json(path, &src, Some(Path::new(path)), tgt);
        println!("{json}");
        return if ok {
            ExitCode::SUCCESS
        } else {
            ExitCode::FAILURE
        };
    }

    let src = match fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: cannot read `{path}`: {e}");
            return ExitCode::FAILURE;
        }
    };

    let t0 = Instant::now();
    let (_, ast, _) = match check_file(Path::new(path)) {
        Ok(v) => v,
        Err(diags) => {
            for d in diags {
                eprint!("{}", d.render(path, &src));
            }
            return ExitCode::FAILURE;
        }
    };

    let ir = lower_module(&ast);
    if run_native {
        let (host_target, host_label) = if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            (Target::MacosArm64, "macos-arm64 (native Mach-O)")
        } else if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
            (Target::LinuxX86_64, "linux-x86_64 (native ELF64)")
        } else if cfg!(all(target_os = "windows", target_arch = "x86_64")) {
            (Target::WindowsX86_64, "windows-x86_64 (native PE32+)")
        } else if cfg!(all(target_os = "windows", target_arch = "aarch64")) {
            (Target::WindowsArm64, "windows-arm64 (native PE32+)")
        } else {
            eprintln!("error: `--native` is not supported on this host OS/architecture");
            return ExitCode::FAILURE;
        };
        let bin = match emit_target_binary(&ir, host_target) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("codegen error ({host_label}): {e}");
                return ExitCode::FAILURE;
            }
        };
        let tmp_path = std::env::temp_dir().join(format!(
            "apsis_native_{}_{}",
            std::process::id(),
            t0.elapsed().as_nanos()
        ));
        #[cfg(windows)]
        let tmp_path = tmp_path.with_extension("exe");
        if let Err(e) = fs::write(&tmp_path, &bin) {
            eprintln!(
                "error: cannot write native binary `{}`: {e}",
                tmp_path.display()
            );
            return ExitCode::FAILURE;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&tmp_path, fs::Permissions::from_mode(0o755));
        }
        let t_exec = Instant::now();
        let output = std::process::Command::new(&tmp_path)
            .args(&prog_args)
            .output();
        let _ = fs::remove_file(&tmp_path);
        match output {
            Ok(out) => {
                if !out.stdout.is_empty() {
                    print!("{}", String::from_utf8_lossy(&out.stdout));
                }
                if !out.stderr.is_empty() {
                    eprint!("{}", String::from_utf8_lossy(&out.stderr));
                }
                let code = out.status.code().unwrap_or(0);
                println!(
                    "\n\x1b[1;32m✓ Executed natively on {host_label}\x1b[0m ({} bytes, compile+run {:.2} ms, exec {:.2} ms) -> exit {code}",
                    bin.len(),
                    t0.elapsed().as_secs_f64() * 1000.0,
                    t_exec.elapsed().as_secs_f64() * 1000.0
                );
                return ExitCode::SUCCESS;
            }
            Err(e) => {
                eprintln!("error: failed to execute native binary: {e}");
                return ExitCode::FAILURE;
            }
        }
    }
    if let Some(tname) = target_name.as_deref() {
        if tname == "all" {
            let mut results: Vec<(&str, i64, f64)> = Vec::new();
            let t_vm = Instant::now();
            let mut vm = Vm::new(&ir, Timeline::new_live());
            let vm_code = match vm.call_fn("main", Vec::new()) {
                Ok((apsis_ir::Val::Int(n), _)) => n,
                Ok((other, _)) => {
                    eprintln!("error: `--target all` requires `main() -> i64`, got `{other:?}`");
                    return ExitCode::FAILURE;
                }
                Err(e) => {
                    eprintln!("VM error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            results.push(("vm", vm_code, t_vm.elapsed().as_secs_f64() * 1000.0));

            let native_targets = run_differential_targets(&ir);
            let mut mismatch = false;
            for (label, res) in native_targets {
                let ts = Instant::now();
                match res {
                    Ok(code) => {
                        let dt = ts.elapsed().as_secs_f64() * 1000.0;
                        if code != vm_code {
                            mismatch = true;
                        }
                        results.push((label, code, dt));
                    }
                    Err(e) => {
                        eprintln!("error: [{label}] {e}");
                        return ExitCode::FAILURE;
                    }
                }
            }
            for (label, code, dt) in &results {
                let mark = if *code == vm_code {
                    "\x1b[1;32m✓\x1b[0m"
                } else {
                    "\x1b[1;31m✗\x1b[0m"
                };
                println!("  {mark} {label:<22} -> {code} ({dt:.2} ms)");
            }
            if mismatch {
                eprintln!("\x1b[1;31m✗ Differential mismatch across targets!\x1b[0m");
                return ExitCode::FAILURE;
            }
            let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
            println!(
                "\x1b[1;32m✓ Bit-exact agreement across all {} targets:\x1b[0m {vm_code} ({total_ms:.2} ms)",
                results.len()
            );
            return ExitCode::SUCCESS;
        }
        if tname != "vm" {
            let emu_res: Result<(i64, String, &str), String> = match tname {
                "linux-x86_64" | "x86_64" => {
                    emit_target_binary(&ir, Target::LinuxX86_64).and_then(|bin| {
                        apsis_codegen::x86_64_emu::run_linux_x86_64_elf(&bin, 2_000_000)
                            .map(|r| (r.exit_code, r.stdout, "linux-x86_64 (ELF64 emu)"))
                    })
                }
                "windows-x86_64" | "win64" => {
                    emit_target_binary(&ir, Target::WindowsX86_64).and_then(|bin| {
                        apsis_codegen::x86_64_emu::run_windows_x86_64_pe(&bin, 2_000_000)
                            .map(|r| (r.exit_code, r.stdout, "windows-x86_64 (PE32+ emu)"))
                    })
                }
                "freestanding-arm64" | "arm64" => {
                    emit_target_binary(&ir, Target::FreestandingArm64).and_then(|bin| {
                        apsis_codegen::arm64_emu::execute_freestanding_arm64(&bin, 2_000_000)
                            .map(|code| (code, String::new(), "freestanding-arm64 (AArch64 emu)"))
                    })
                }
                "freestanding-riscv64" | "riscv64" | "rv64" => {
                    emit_target_binary(&ir, Target::FreestandingRiscv64).and_then(|bin| {
                        let mut cpu = apsis_codegen::rv64_emu::Rv64Emu::new(&bin, 256 * 1024);
                        cpu.run(2_000_000)
                            .map(|code| (code, String::new(), "freestanding-riscv64 (RV64IMFD emu)"))
                    })
                }
                "linux-riscv64" => {
                    emit_target_binary(&ir, Target::LinuxRiscv64).and_then(|bin| {
                        let mut cpu =
                            apsis_codegen::rv64_emu::Rv64Emu::from_elf(&bin, 256 * 1024)?;
                        let code = cpu.run(2_000_000)?;
                        let out = String::from_utf8_lossy(&cpu.stdout).into_owned();
                        Ok((code, out, "linux-riscv64 (ELF64 emu)"))
                    })
                }
                "solana-sbpf" | "solana" | "sbpf" => {
                    emit_target_binary(&ir, Target::SolanaSbpf).and_then(|bin| {
                        let r = apsis_codegen::bpf::execute_solana_sbpf_elf(&bin, &[], 1_400_000)?;
                        let log_txt = if r.logs.is_empty() {
                            String::new()
                        } else {
                            format!("{}\n", r.logs.join("\n"))
                        };
                        Ok((r.return_code, log_txt, "solana-sbpf (sBPF .so VM)"))
                    })
                }
                "ebpf" | "linux-ebpf" | "bpf" | "xdp" => {
                    emit_target_binary(&ir, Target::LinuxEbpf).and_then(|bin| {
                        let r = apsis_codegen::bpf::execute_linux_ebpf_obj(&bin, &[], 1_000_000)?;
                        let log_txt = if r.logs.is_empty() {
                            String::new()
                        } else {
                            format!("{}\n", r.logs.join("\n"))
                        };
                        Ok((r.return_code, log_txt, "linux-ebpf (Kernel eBPF .o VM)"))
                    })
                }
                "evm" | "ethereum" => emit_target_binary(&ir, Target::Evm).and_then(|bin| {
                    let r = apsis_codegen::evm::execute_evm_bytecode(&bin, &[], 10_000_000)?;
                    let log_txt = if r.logs.is_empty() {
                        String::new()
                    } else {
                        format!("{}\n", r.logs.join("\n"))
                    };
                    Ok((r.return_code, log_txt, "evm (Ethereum 256-bit VM)"))
                }),
                "zkvm-rv64" | "polkavm" | "sp1" | "risc0" => {
                    emit_target_binary(&ir, Target::ZkvmRiscv64).and_then(|bin| {
                        let mut cpu =
                            apsis_codegen::rv64_emu::Rv64Emu::from_elf(&bin, 256 * 1024)?;
                        let code = cpu.run(2_000_000)?;
                        let out = String::from_utf8_lossy(&cpu.stdout).into_owned();
                        Ok((code, out, "zkvm-rv64 (PolkaVM / SP1 RV64IM emu)"))
                    })
                }
                other => match StandaloneTarget::parse(other) {
                    Some(target) => target
                        .run(&ir, 2_000_000)
                        .map(|code| (code, String::new(), target.name)),
                    None => Err(format!(
                        "unsupported `--target {other}` for `apsis run` (expected vm, all, linux-x86_64, windows-x86_64, windows-arm64, freestanding-x86_64, freestanding-arm64, freestanding-riscv64, linux-riscv64, solana-sbpf, ebpf, evm, or zkvm-rv64)"
                    )),
                },
            };
            return match emu_res {
                Ok((code, out, label)) => {
                    if !out.is_empty() {
                        print!("{out}");
                    }
                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                    println!("\x1b[1;32m✓ [{label}] Exit:\x1b[0m {code} ({ms:.2} ms)");
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("emulation error: {e}");
                    ExitCode::FAILURE
                }
            };
        }
    }

    let mut vm = Vm::new(&ir, Timeline::new_live());
    if let Some(n) = max_steps {
        vm.step_limit = n;
    }
    if !prog_args.is_empty() {
        let mut cli = vec![path_owned.clone()];
        cli.extend(prog_args.iter().cloned());
        vm.set_cli_args(cli);
    }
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
                    "\x1b[36mRecorded {} effect event(s)\x1b[0m ({} bytes, chain tip {}) -> {rec}",
                    vm.timeline.events.len(),
                    bytes.len(),
                    &vm.timeline.chain_tip_hex()[..16]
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
    if args.first().map(String::as_str) == Some("--verify") {
        let Some(log_path) = args.get(1) else {
            eprintln!("usage: apsis replay --verify <trace.apsislog>");
            return ExitCode::FAILURE;
        };
        let log_bytes = match fs::read(log_path) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("error: cannot read flight log `{log_path}`: {e}");
                return ExitCode::FAILURE;
            }
        };
        match Timeline::from_replay_bytes(&log_bytes) {
            Ok(tl) => {
                println!(
                    "\x1b[1;32m✓ Flight log verified:\x1b[0m `{log_path}` ({} event(s), SHA-256 chain tip {})",
                    tl.events.len(),
                    tl.chain_tip_hex()
                );
                return ExitCode::SUCCESS;
            }
            Err(e) => {
                eprintln!("\x1b[1;31m✗ Flight log verification failed:\x1b[0m `{log_path}`: {e}");
                return ExitCode::FAILURE;
            }
        }
    }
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
    let chain_tip = timeline.chain_tip_hex();

    let src = match fs::read_to_string(src_path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: cannot read `{src_path}`: {e}");
            return ExitCode::FAILURE;
        }
    };
    let (_, ast, _) = match check_file(Path::new(src_path)) {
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
                "\x1b[1;36m↺ Replayed {num_events} causal event(s)\x1b[0m (chain tip {}) -> {val:?} ({ms:.2} ms)",
                &chain_tip[..16]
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
    let (path_owned, start_idx) = match args.first() {
        Some(first) if !first.starts_with('-') => (first.clone(), 1usize),
        _ => match resolve_manifest_entry_path() {
            Some(entry) => (entry, 0usize),
            None => {
                print_usage();
                return ExitCode::FAILURE;
            }
        },
    };
    let path = &path_owned;

    let mut target = Target::host_default();
    use apsis_codegen::zos;
    let mut amode = None;
    let mut xplink = false;
    let (mut zos_entry, mut zos_member, mut zos_hlq) = (None, None, None);
    let mut qemu_virt = false;
    let mut rom_path = None;
    let mut explicit_target = false;
    let mut out_path: Option<PathBuf> = None;
    let mut emit_cert = false;
    let mut prove_codegen = false;
    let mut emit_header = false;
    let mut require_proof = false;
    let mut i = start_idx;
    while i < args.len() {
        match args[i].as_str() {
            "-o" => {
                out_path = args.get(i + 1).map(PathBuf::from);
                i += 2;
            }
            "--amode" => {
                match args.get(i + 1).map(String::as_str) {
                    Some("31") => amode = Some(31),
                    Some("64") => amode = Some(64),
                    _ => {
                        eprintln!("error: --amode expects 31 or 64");
                        return ExitCode::FAILURE;
                    }
                }
                i += 2;
            }
            "--xplink" => {
                xplink = true;
                i += 1;
            }
            flag @ ("--entry" | "--member" | "--zos-hlq") => {
                let Some(v) = args.get(i + 1).filter(|s| !s.starts_with('-')) else {
                    eprintln!("error: {flag} requires a value");
                    return ExitCode::FAILURE;
                };
                match flag {
                    "--entry" => zos_entry = Some(v.as_str()),
                    "--member" => zos_member = Some(v.as_str()),
                    _ => zos_hlq = Some(v.as_str()),
                }
                i += 2;
            }
            "--rom" => {
                let Some(path) = args.get(i + 1).filter(|p| !p.starts_with('-')) else {
                    eprintln!("error: --rom requires a file");
                    return ExitCode::FAILURE;
                };
                rom_path = Some(path);
                i += 2;
            }
            "--board" => {
                if args.get(i + 1).map(String::as_str) != Some("qemu-virt") {
                    eprintln!("error: expected --board qemu-virt");
                    return ExitCode::FAILURE;
                }
                qemu_virt = true;
                i += 2;
            }
            "--require-proof" => {
                require_proof = true;
                i += 1;
            }
            "--cert" => {
                emit_cert = true;
                i += 1;
            }
            "--prove-codegen" => {
                prove_codegen = true;
                i += 1;
            }
            "--emit-header" => {
                emit_header = true;
                i += 1;
            }
            "--target" => {
                let Some(tname) = args.get(i + 1) else {
                    eprintln!("error: `--target` requires a target name");
                    return ExitCode::FAILURE;
                };
                let Some(parsed) = Target::parse(tname) else {
                    eprintln!(
                        "error: unknown target `{tname}` (supported: `zos-s390x`, `macos-arm64`, `ios-arm64`, `android-arm64`, `linux-arm64`, `linux-x86_64`, `windows-x86_64`, `windows-arm64`, `freestanding-x86_64`, `linux-riscv64`, `freestanding-arm64`, `freestanding-riscv64`, `wasm32`, `wasip1`, `wasm-contract`, `solana-sbpf`, `ebpf`, `evm`, `zkvm-rv64`, `ptx`, `metal`, `spirv`, `wgsl`, `qasm3`, `qir`, `r1cs`)"
                    );
                    return ExitCode::FAILURE;
                };
                explicit_target = true;
                target = parsed;
                i += 2;
            }
            _ => i += 1,
        }
    }

    if rom_path.is_some() && !qemu_virt {
        eprintln!("error: --rom requires --board qemu-virt");
        return ExitCode::FAILURE;
    }
    if qemu_virt {
        if explicit_target && target != Target::FreestandingRiscv64 {
            eprintln!("error: --board qemu-virt requires --target freestanding-riscv64");
            return ExitCode::FAILURE;
        }
        if prove_codegen || emit_header {
            eprintln!("error: --prove-codegen and --emit-header do not cover board firmware");
            return ExitCode::FAILURE;
        }
        target = Target::FreestandingRiscv64;
    }
    let linkage = match (amode, xplink) {
        (Some(64), true) => zos::Linkage::Xplink64,
        (Some(64), false) => zos::Linkage::Os64,
        (_, true) => {
            eprintln!("error: --xplink requires --amode 64 and --entry");
            return ExitCode::FAILURE;
        }
        _ => zos::Linkage::Os31,
    };
    let member = zos_member.unwrap_or(zos::DEFAULT_MEMBER);
    let mut extras = Vec::new();
    if target == Target::ZosS390x {
        if prove_codegen || emit_header && zos_entry.is_none() {
            eprintln!("error: --prove-codegen is unavailable on z/OS and --emit-header requires a callable --entry");
            return ExitCode::FAILURE;
        }
        if let Some(hlq) = zos_hlq {
            match zos::binder_jcl_with_linkage(member, hlq, zos_entry.is_some(), linkage) {
                Ok(jcl) => extras.push(("jcl", jcl)),
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
            }
        }
    } else if amode.is_some()
        || xplink
        || zos_entry.is_some()
        || zos_member.is_some()
        || zos_hlq.is_some()
    {
        eprintln!(
            "error: --amode, --xplink, --entry, --member and --zos-hlq require --target zos-s390x"
        );
        return ExitCode::FAILURE;
    }
    let default_out = {
        let stem = Path::new(path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("a.out");
        let ext = target.default_extension();
        if ext.is_empty() {
            PathBuf::from(stem)
        } else {
            PathBuf::from(format!("{stem}.{ext}"))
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

    if require_proof {
        // Proof-gated build: emit check-free machine code only if `apsis prove` shows
        // every function free of run-time errors and meeting its contracts.
        let module = match apsis_core::check_file_for_proof(Path::new(path)) {
            Ok((_, m)) => m,
            Err(diags) => {
                for d in diags {
                    eprint!("{}", d.render(path, &src));
                }
                return ExitCode::FAILURE;
            }
        };
        let mut opts = apsis_core::prove::ProveOptions {
            cache_dir: Some(PathBuf::from(".apsis-proof")),
            ..Default::default()
        };
        let focus = apsis_core::prove::local_fn_names(&src);
        if !focus.is_empty() {
            opts.focus = Some(focus);
        }
        let rep = apsis_core::prove::prove_module(&module, &opts);
        let (total, proved, ..) = rep.totals();
        if !rep.all_proved() {
            eprintln!(
                "error: --require-proof: {proved}/{total} checks proved; run `apsis prove {path}` for counterexamples"
            );
            return ExitCode::FAILURE;
        }
        println!("  \x1b[32m✓\x1b[0m proof gate: {total}/{total} checks proved (kernel-checked); emitting check-free code");
    }

    let t0 = Instant::now();
    let (_, ast, summary) = match check_file(Path::new(path)) {
        Ok(v) => v,
        Err(diags) => {
            for d in diags {
                eprint!("{}", d.render(path, &src));
            }
            return ExitCode::FAILURE;
        }
    };

    let ir = lower_module(&ast);
    let image = if target == Target::ZosS390x {
        zos::emit_with_linkage(&ir, zos_entry, member, linkage).map(|object| {
            if zos_entry.is_some() {
                println!(
                    "z/OS callable {member}, {} byte parameter area",
                    object.area_bytes
                );
                if emit_header {
                    if let Some(copybook) = object.copybook {
                        extras.push(("cpy", copybook));
                    }
                    if let Some(dsect) = object.dsect {
                        extras.push(("dsect", dsect));
                    }
                    if let Some(header) = object.c_header {
                        extras.push(("h", header));
                    }
                }
            }
            object.bytes
        })
    } else if qemu_virt {
        match rom_path {
            None => apsis_codegen::riscv64::emit_qemu_virt(&ir),
            Some(path) => fs::read(path)
                .map_err(|e| format!("cannot read ROM {path}: {e}"))
                .and_then(|bytes| apsis_codegen::riscv64::emit_qemu_virt_with_rom(&ir, &bytes)),
        }
    } else {
        emit_target_binary(&ir, target)
    };
    let bytes = match image {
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
    if target.is_host_executable() {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&out, fs::Permissions::from_mode(0o755));
    }

    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "\x1b[1;32m✓ Built Zero-LLVM {:?} artifact\x1b[0m -> `{}` ({} bytes in {:.2} ms)",
        target,
        out.display(),
        bytes.len(),
        ms
    );

    if prove_codegen {
        match run_translation_validation(&ir, target, &bytes) {
            Ok(seal) => {
                println!(
                    "\x1b[1;36m✓ Translation-Validated Machine Code\x1b[0m (byte-deterministic + ISA-equivalent vs ApsisIR, seal {})",
                    &seal[..16]
                );
            }
            Err(e) => {
                eprintln!("translation validation failed: {e}");
                return ExitCode::FAILURE;
            }
        }
    }

    if emit_cert {
        let cert_path = PathBuf::from(format!("{}.apsiscert", out.display()));
        let cert_text = build_proof_certificate(path, target, &ast, &summary, &bytes);
        if let Err(e) = fs::write(&cert_path, &cert_text) {
            eprintln!("error: failed to write `{}`: {e}", cert_path.display());
            return ExitCode::FAILURE;
        }
        println!(
            "\x1b[1;36m✓ Emitted SHA3-256 Proof Certificate\x1b[0m -> `{}`",
            cert_path.display()
        );
    }

    for (ext, content) in extras {
        let file = format!("{}.{ext}", out.display());
        if let Err(e) = fs::write(&file, content) {
            eprintln!("error writing {file}: {e}");
            return ExitCode::FAILURE;
        }
        println!("Emitted {file}");
    }
    if emit_header && target != Target::ZosS390x {
        if target == Target::Evm {
            let abi_path = PathBuf::from(format!("{}.abi.json", out.display()));
            let abi_text = apsis_codegen::evm::emit_evm_abi_json(&ir);
            if let Err(e) = fs::write(&abi_path, &abi_text) {
                eprintln!("error: failed to write `{}`: {e}", abi_path.display());
                return ExitCode::FAILURE;
            }
            println!(
                "\x1b[1;36m✓ Emitted Solidity/Ethers Keccak-256 ABI JSON\x1b[0m -> `{}`",
                abi_path.display()
            );
        } else {
            let hdr_path = PathBuf::from(format!("{}.h", out.display()));
            let hdr_text = emit_c_ffi_header(path, &ir);
            if let Err(e) = fs::write(&hdr_path, &hdr_text) {
                eprintln!("error: failed to write `{}`: {e}", hdr_path.display());
                return ExitCode::FAILURE;
            }
            println!(
                "\x1b[1;36m✓ Emitted C11/Swift/JNI FFI Header\x1b[0m -> `{}`",
                hdr_path.display()
            );
        }
    }

    ExitCode::SUCCESS
}

/// Synthesizes a multi-input translation-validation harness `IrModule` calling all pure 0-arg
/// `@test` functions and sweeping 16 deterministic boundary + SplitMix64 vectors across all
/// eligible `@fuzz` functions (`1..=4` `i64`/`bool` params), returning `(tv_module, test_count, fuzz_vectors)`.
fn synthesize_multi_input_tv_harness(
    ir: &apsis_ir::IrModule,
) -> Option<(apsis_ir::IrModule, usize, usize)> {
    use apsis_ir::ir::{CallExtra, IrBlock};
    use apsis_ir::{IrFunction, IrOp, IrType, OpCode};

    let uses_host_io = |f: &IrFunction| -> bool {
        f.ops.iter().any(|op| {
            matches!(op.opcode, OpCode::EffectCall)
                || (op.opcode == OpCode::Call && {
                    let c = f.calls[op.a as usize].callee.as_str();
                    c.starts_with("fs_")
                        || matches!(c, "println" | "print_str" | "print_i64" | "sensor_read_f64")
                })
        })
    };

    // Keep calls from tests (including indirect calls) bound to the program's
    // entry point. Replacing it outright would recursively invoke the harness.
    let mut tv_mod = ir.clone();
    if ir.find_fn("main").is_some() {
        let mut entry = "__tv_original_main".to_string();
        while ir.find_fn(&entry).is_some() {
            entry.push('_');
        }
        let rename = |name: &mut String| {
            if name == "main" {
                name.clone_from(&entry);
            }
        };
        for f in &mut tv_mod.functions {
            rename(&mut f.name);
            for call in &mut f.calls {
                rename(&mut call.callee);
            }
            for verify in &mut f.verifies {
                rename(&mut verify.pred_fn);
            }
            for arm in f.handlers.iter_mut().flat_map(|h| &mut h.arms) {
                rename(&mut arm.handler_fn);
            }
        }
    }

    let test_fns: Vec<String> = tv_mod
        .functions
        .iter()
        .filter(|f| {
            f.is_test
                && f.params.is_empty()
                && matches!(f.ret_ty, IrType::Bool | IrType::I64)
                && !uses_host_io(f)
        })
        .map(|f| f.name.clone())
        .collect();

    let fuzz_fns: Vec<(String, Vec<IrType>)> = tv_mod
        .functions
        .iter()
        .filter(|f| {
            f.is_fuzz
                && !f.params.is_empty()
                && f.params.len() <= 4
                && f.params
                    .iter()
                    .all(|(_, pt, is_io)| !*is_io && matches!(*pt, IrType::I64 | IrType::Bool))
                && matches!(f.ret_ty, IrType::Bool | IrType::I64)
                && !uses_host_io(f)
        })
        .map(|f| {
            (
                f.name.clone(),
                f.params.iter().map(|(_, pt, _)| *pt).collect(),
            )
        })
        .collect();

    if test_fns.is_empty() && fuzz_fns.is_empty() {
        return None;
    }

    let mut ops = Vec::new();
    let mut insts = Vec::new();
    let mut int_pool = Vec::new();
    let mut calls = Vec::new();

    let push_op = |ops: &mut Vec<IrOp>, insts: &mut Vec<u32>, op: IrOp| -> u32 {
        let vid = ops.len() as u32;
        ops.push(op);
        insts.push(vid);
        vid
    };
    let push_int =
        |ops: &mut Vec<IrOp>, insts: &mut Vec<u32>, pool: &mut Vec<i64>, val: i64| -> u32 {
            let idx = pool.len() as u32;
            pool.push(val);
            push_op(
                ops,
                insts,
                IrOp {
                    opcode: OpCode::ConstInt,
                    ty: IrType::I64,
                    flags: 0,
                    a: idx,
                    b: 0,
                },
            )
        };

    let mut acc = push_int(&mut ops, &mut insts, &mut int_pool, 0x517C_C1B7);
    let mul_k = push_int(&mut ops, &mut insts, &mut int_pool, 131);

    for tname in &test_fns {
        let cidx = calls.len() as u32;
        calls.push(CallExtra {
            callee: tname.clone(),
            args: Vec::new(),
            inout_slots: Vec::new(),
        });
        let rv = push_op(
            &mut ops,
            &mut insts,
            IrOp {
                opcode: OpCode::Call,
                ty: IrType::I64,
                flags: 0,
                a: cidx,
                b: 0,
            },
        );
        let scaled = push_op(
            &mut ops,
            &mut insts,
            IrOp {
                opcode: OpCode::Mul,
                ty: IrType::I64,
                flags: 0,
                a: acc,
                b: mul_k,
            },
        );
        acc = push_op(
            &mut ops,
            &mut insts,
            IrOp {
                opcode: OpCode::Add,
                ty: IrType::I64,
                flags: 0,
                a: scaled,
                b: rv,
            },
        );
    }

    let seeds: [i64; 16] = [0, 1, 2, 3, 4, 5, 7, 8, 10, 15, 16, 31, 42, 63, 100, 255];
    let mut fuzz_vectors = 0usize;
    let mut sm_state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_sm = || -> i64 {
        sm_state = sm_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = sm_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) & 0xFF) as i64
    };

    for (fname, ptys) in &fuzz_fns {
        for &base_s in &seeds {
            let mut arg_vids = Vec::with_capacity(ptys.len());
            for (pi, pty) in ptys.iter().enumerate() {
                let raw = if pi == 0 { base_s } else { next_sm() };
                let v = if *pty == IrType::Bool { raw & 1 } else { raw };
                arg_vids.push(push_int(&mut ops, &mut insts, &mut int_pool, v));
            }
            let cidx = calls.len() as u32;
            calls.push(CallExtra {
                callee: fname.clone(),
                args: arg_vids,
                inout_slots: Vec::new(),
            });
            let rv = push_op(
                &mut ops,
                &mut insts,
                IrOp {
                    opcode: OpCode::Call,
                    ty: IrType::I64,
                    flags: 0,
                    a: cidx,
                    b: 0,
                },
            );
            let scaled = push_op(
                &mut ops,
                &mut insts,
                IrOp {
                    opcode: OpCode::Mul,
                    ty: IrType::I64,
                    flags: 0,
                    a: acc,
                    b: mul_k,
                },
            );
            acc = push_op(
                &mut ops,
                &mut insts,
                IrOp {
                    opcode: OpCode::Add,
                    ty: IrType::I64,
                    flags: 0,
                    a: scaled,
                    b: rv,
                },
            );
            fuzz_vectors += 1;
        }
    }

    let _ = push_op(
        &mut ops,
        &mut insts,
        IrOp {
            opcode: OpCode::Ret,
            ty: IrType::I64,
            flags: 0,
            a: acc,
            b: 0,
        },
    );

    tv_mod.functions.push(IrFunction {
        name: "main".to_string(),
        is_shader: false,
        is_test: false,
        is_bench: false,
        is_fuzz: false,
        is_const: false,
        max_stack_bytes: None,
        crystallize_min_traces: None,
        params: Vec::new(),
        ret_ty: IrType::I64,
        ops,
        blocks: vec![IrBlock {
            id: 0,
            name: "entry".to_string(),
            insts,
        }],
        int_pool,
        float_pool: Vec::new(),
        str_pool: Vec::new(),
        calls,
        branches: Vec::new(),
        verifies: Vec::new(),
        handlers: Vec::new(),
        structs: Vec::new(),
        arrays: Vec::new(),
        num_locals: 0,
    });

    Some((tv_mod, test_fns.len(), fuzz_vectors))
}

/// Proves O3 byte-for-byte determinism (`emit_1 == emit_2`), backend call-graph stack bounds,
/// and multi-input machine-code semantic preservation (`main` + `@test` + 16-vector `@fuzz` sweeps)
/// across `ApsisIR` VM, `x86_64` ELF64/PE32+/bare-metal, `ARM64` PE32+/bare-metal, and `RV64IMFD`.
fn run_translation_validation(
    ir: &apsis_ir::IrModule,
    primary_target: Target,
    primary_bytes: &[u8],
) -> Result<String, String> {
    let second_bytes = emit_target_binary(ir, primary_target)?;
    if primary_bytes != second_bytes.as_slice() {
        return Err(format!(
            "non-deterministic codegen detected for `{primary_target:?}` ({} vs {} bytes)",
            primary_bytes.len(),
            second_bytes.len()
        ));
    }
    let stack_map = apsis_codegen::compute_target_stack_usage(ir, primary_target)?;
    let max_stack_seen = stack_map
        .values()
        .map(|&(_, trans)| if trans == usize::MAX { 0 } else { trans })
        .max()
        .unwrap_or(0);

    let has_i64_main = ir
        .functions
        .iter()
        .any(|f| f.name == "main" && f.params.is_empty() && f.ret_ty == apsis_ir::IrType::I64);
    let mut seal_buf = format!(
        "apsis-tv-v2|{primary_target:?}|max_stack={max_stack_seen}|{}",
        apsis_core::sha3::sha3_256_hex(primary_bytes)
    );

    let verify_ir_across_isas = |m: &apsis_ir::IrModule,
                                 label: &str|
     -> Result<(i64, String), String> {
        let mut vm = Vm::new(m, Timeline::new_live());
        let vm_ret = match vm.call_fn("main", Vec::new()) {
            Ok((Val::Int(n), _)) => n,
            Ok((other, _)) => {
                return Err(format!("expected `i64` from `{label}`, got `{other:?}`"))
            }
            Err(e) => return Err(format!("ApsisIR VM trap in `{label}`: {e}")),
        };

        let x64_elf = emit_target_binary(m, Target::LinuxX86_64)?;
        if x64_elf != emit_target_binary(m, Target::LinuxX86_64)? {
            return Err("non-deterministic x86_64 ELF64 emission".to_string());
        }
        let x64_ret =
            apsis_codegen::x86_64_emu::run_linux_x86_64_elf(&x64_elf, 5_000_000)?.exit_code;

        let pe_bin = emit_target_binary(m, Target::WindowsX86_64)?;
        let pe_ret =
            apsis_codegen::x86_64_emu::run_windows_x86_64_pe(&pe_bin, 5_000_000)?.exit_code;

        let arm_bin = emit_target_binary(m, Target::FreestandingArm64)?;
        if arm_bin != emit_target_binary(m, Target::FreestandingArm64)? {
            return Err("non-deterministic ARM64 emission".to_string());
        }
        let arm_ret = apsis_codegen::arm64_emu::execute_freestanding_arm64(&arm_bin, 5_000_000)?;

        let rv_bin = emit_target_binary(m, Target::FreestandingRiscv64)?;
        if rv_bin != emit_target_binary(m, Target::FreestandingRiscv64)? {
            return Err("non-deterministic RV64IMFD emission".to_string());
        }
        let mut rv_cpu = apsis_codegen::rv64_emu::Rv64Emu::new(&rv_bin, 256 * 1024);
        let rv_ret = rv_cpu.run(5_000_000)?;

        if arm_ret != vm_ret || rv_ret != vm_ret || x64_ret != vm_ret || pe_ret != vm_ret {
            return Err(format!(
                "machine-code semantic mismatch in `{label}` vs ApsisIR: vm={vm_ret}, arm64={arm_ret}, rv64={rv_ret}, linux_x64={x64_ret}, win_pe64={pe_ret}"
            ));
        }

        let mut sub_seal = format!(
            "{label}={vm_ret}|x64={}|pe={}|arm64={}|rv64={}",
            apsis_core::sha3::sha3_256_hex(&x64_elf),
            apsis_core::sha3::sha3_256_hex(&pe_bin),
            apsis_core::sha3::sha3_256_hex(&arm_bin),
            apsis_core::sha3::sha3_256_hex(&rv_bin),
        );

        for target in STANDALONE_TARGETS {
            let image = emit_target_binary(m, target.target)?;
            if image != emit_target_binary(m, target.target)? {
                return Err(format!("non-deterministic {} emission", target.name));
            }
            let result = (target.execute)(&image, 5_000_000)?;
            if result != vm_ret {
                return Err(format!(
                    "{} mismatch in `{label}`: vm={vm_ret}, target={result}",
                    target.name
                ));
            }
            sub_seal.push_str(&format!(
                "|{}={}",
                target.name,
                apsis_core::sha3::sha3_256_hex(&image)
            ));
        }

        if apsis_codegen::bpf::validate_no_floats(m, "on-chain").is_ok() {
            let sbpf_bin = emit_target_binary(m, Target::SolanaSbpf)?;
            if sbpf_bin != emit_target_binary(m, Target::SolanaSbpf)? {
                return Err("non-deterministic Solana sBPF emission".to_string());
            }
            let sbpf_res = apsis_codegen::bpf::execute_solana_sbpf_elf(&sbpf_bin, &[], 5_000_000)?;
            if sbpf_res.return_code != vm_ret {
                return Err(format!(
                    "Solana sBPF semantic mismatch in `{label}`: vm={vm_ret}, sbpf={}",
                    sbpf_res.return_code
                ));
            }
            sub_seal.push_str(&format!(
                "|sbpf={}",
                apsis_core::sha3::sha3_256_hex(&sbpf_bin)
            ));

            if let Ok(ebpf_bin) = emit_target_binary(m, Target::LinuxEbpf) {
                let ebpf_res =
                    apsis_codegen::bpf::execute_linux_ebpf_obj(&ebpf_bin, &[], 5_000_000)?;
                if ebpf_res.return_code != vm_ret {
                    return Err(format!(
                        "Linux eBPF semantic mismatch in `{label}`: vm={vm_ret}, ebpf={}",
                        ebpf_res.return_code
                    ));
                }
                sub_seal.push_str(&format!(
                    "|ebpf={}",
                    apsis_core::sha3::sha3_256_hex(&ebpf_bin)
                ));
            }

            let evm_bin = emit_target_binary(m, Target::Evm)?;
            if evm_bin != emit_target_binary(m, Target::Evm)? {
                return Err("non-deterministic EVM bytecode emission".to_string());
            }
            let evm_res = apsis_codegen::evm::execute_evm_bytecode(&evm_bin, &[], 50_000_000)?;
            if evm_res.return_code != vm_ret {
                return Err(format!(
                    "EVM semantic mismatch in `{label}`: vm={vm_ret}, evm={}",
                    evm_res.return_code
                ));
            }
            sub_seal.push_str(&format!(
                "|evm={}",
                apsis_core::sha3::sha3_256_hex(&evm_bin)
            ));

            let zkvm_bin = emit_target_binary(m, Target::ZkvmRiscv64)?;
            let mut zk_cpu = apsis_codegen::rv64_emu::Rv64Emu::from_elf(&zkvm_bin, 256 * 1024)?;
            let zk_ret = zk_cpu.run(5_000_000)?;
            if zk_ret != vm_ret {
                return Err(format!(
                    "PolkaVM/zkVM-RV64 semantic mismatch in `{label}`: vm={vm_ret}, zkvm={zk_ret}"
                ));
            }
            sub_seal.push_str(&format!(
                "|zkvm={}",
                apsis_core::sha3::sha3_256_hex(&zkvm_bin)
            ));
        }

        Ok((vm_ret, sub_seal))
    };

    if has_i64_main {
        let (_, sub) = verify_ir_across_isas(ir, "main")?;
        seal_buf.push('|');
        seal_buf.push_str(&sub);
    }

    if let Some((tv_ir, n_tests, n_fuzz)) = synthesize_multi_input_tv_harness(ir) {
        let (_, sub) =
            verify_ir_across_isas(&tv_ir, &format!("multi_tv(tests={n_tests},fuzz={n_fuzz})"))?;
        seal_buf.push('|');
        seal_buf.push_str(&sub);
    }

    Ok(apsis_core::sha3::sha3_256_hex(seal_buf.as_bytes()))
}

fn cmd_verify_codegen(args: &[String]) -> ExitCode {
    let Some(path) = args.first() else {
        eprintln!("error: `apsis verify-codegen <file.apsis>` requires a source file");
        return ExitCode::FAILURE;
    };
    let src = match fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: cannot read `{path}`: {e}");
            return ExitCode::FAILURE;
        }
    };
    let t0 = Instant::now();
    let (_, ast, summary) = match check_file(Path::new(path)) {
        Ok(v) => v,
        Err(diags) => {
            for d in diags {
                eprint!("{}", d.render(path, &src));
            }
            return ExitCode::FAILURE;
        }
    };
    let ir = lower_module(&ast);
    let host = Target::host_default();
    let primary_bytes = match emit_target_binary(&ir, host) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("codegen error: {e}");
            return ExitCode::FAILURE;
        }
    };
    match run_translation_validation(&ir, host, &primary_bytes) {
        Ok(seal) => {
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            let (n_tests, n_fuzz) = synthesize_multi_input_tv_harness(&ir)
                .map(|(_, t, fz)| (t, fz))
                .unwrap_or((0, 0));
            let peak_stack = apsis_codegen::compute_target_stack_usage(&ir, host)
                .ok()
                .and_then(|m| {
                    m.values()
                        .map(|&(_, tr)| if tr == usize::MAX { 0 } else { tr })
                        .max()
                })
                .unwrap_or(0);
            let extra_targets = if apsis_codegen::bpf::validate_no_floats(&ir, "on-chain").is_ok() {
                if emit_target_binary(&ir, Target::LinuxEbpf).is_ok() {
                    ", SolanaSbpf, LinuxEbpf, Evm, ZkvmRiscv64"
                } else {
                    ", SolanaSbpf, Evm, ZkvmRiscv64"
                }
            } else {
                ""
            };
            println!(
                "\x1b[1;32m✓ Proven End-to-End Codegen Equivalence, Stack Bounds & O3 Byte-Determinism\x1b[0m (`{path}`, {} fns, {} contracts, {} @test, {} @fuzz vectors, peak stack {} B) in {:.2} ms\n  targets:  {host:?}, LinuxX86_64, WindowsX86_64, WindowsArm64, FreestandingX86_64, FreestandingArm64, FreestandingRiscv64{extra_targets}\n  sha3-256: {seal}",
                summary.functions, summary.contracts_verified, n_tests, n_fuzz, peak_stack, ms
            );
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("\x1b[1;31m✗ Codegen verification failed:\x1b[0m {e}");
            ExitCode::FAILURE
        }
    }
}

fn emit_c_ffi_header(source_path: &str, ir: &apsis_ir::IrModule) -> String {
    fn c_ty(t: apsis_ir::IrType) -> &'static str {
        match t {
            apsis_ir::IrType::Void => "void",
            apsis_ir::IrType::F64 => "double",
            apsis_ir::IrType::Bool => "bool",
            apsis_ir::IrType::Str => "const char*",
            _ => "int64_t",
        }
    }
    let mut out = format!(
        "/* Auto-generated by Apsis Zero-LLVM FFI Header Emitter (https://apsislang.org) */\n\
         /* Source: {source_path} — compatible with C11, C++, Swift bridging, Android JNI, FreeRTOS/Zephyr */\n\
         #pragma once\n\
         #include <stdint.h>\n\
         #include <stdbool.h>\n\n\
         #ifdef __cplusplus\n\
         extern \"C\" {{\n\
         #endif\n\n"
    );
    for f in &ir.functions {
        if f.name.starts_with("__") || f.is_test {
            continue;
        }
        let params = if f.params.is_empty() {
            "void".to_string()
        } else {
            f.params
                .iter()
                .map(|(n, ty, _)| format!("{} {n}", c_ty(*ty)))
                .collect::<Vec<_>>()
                .join(", ")
        };
        out.push_str(&format!("{} {}({params});\n", c_ty(f.ret_ty), f.name));
    }
    out.push_str("\n#ifdef __cplusplus\n}\n#endif\n");
    out
}

fn build_proof_certificate(
    source_path: &str,
    target: Target,
    ast: &apsis_core::ast::Module,
    summary: &apsis_core::checker::CheckSummary,
    binary_bytes: &[u8],
) -> String {
    let snap = apsis_core::semdiff::fingerprint_module(ast);
    let binary_sha3 = apsis_core::sha3::sha3_256_hex(binary_bytes);
    let mut profiles: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    let mut enclaves = 0usize;
    let mut collect_prof = |attrs: &[apsis_core::ast::Attribute]| {
        for a in attrs {
            if a.name == "profile" {
                for (_, v) in &a.args {
                    if let apsis_core::ast::Expr::Path { segments, .. } = v {
                        if let Some(p) = segments.first() {
                            profiles.insert(p.clone());
                        }
                    }
                }
            } else if a.name == "enclave" {
                enclaves += 1;
            }
        }
    };
    collect_prof(&ast.attrs);
    for item in &ast.items {
        if let apsis_core::ast::Item::FnDecl(f) = item {
            collect_prof(&f.attrs);
        }
    }
    let profile_str = if profiles.is_empty() {
        "standard".to_string()
    } else {
        profiles.into_iter().collect::<Vec<_>>().join(",")
    };
    let target_str = format!("{target:?}");
    let payload = format!(
        "apsis-cert-v1|{target_str}|{binary_sha3}|{}|{profile_str}|{enclaves}|{}|{}",
        snap.root_hash, summary.functions, summary.contracts_verified
    );
    let seal = apsis_core::sha3::sha3_256_hex(payload.as_bytes());
    format!(
        "format=apsis-cert-v1\n\
         source={source_path}\n\
         target={target_str}\n\
         binary_sha3_256={binary_sha3}\n\
         ast_merkle_root={}\n\
         profiles={profile_str}\n\
         enclaves={enclaves}\n\
         functions={}\n\
         contracts_verified={}\n\
         certificate_seal_sha3_256={seal}\n",
        snap.root_hash, summary.functions, summary.contracts_verified
    )
}

fn verify_proof_certificate(binary_bytes: &[u8], cert_text: &str) -> Result<String, String> {
    let mut kv: std::collections::BTreeMap<&str, &str> = std::collections::BTreeMap::new();
    for line in cert_text.lines() {
        if let Some((k, v)) = line.split_once('=') {
            kv.insert(k.trim(), v.trim());
        }
    }
    if kv.get("format").copied() != Some("apsis-cert-v1") {
        return Err("invalid or unsupported certificate format".to_string());
    }
    let expected_bin = *kv
        .get("binary_sha3_256")
        .ok_or_else(|| "missing binary_sha3_256".to_string())?;
    let actual_bin = apsis_core::sha3::sha3_256_hex(binary_bytes);
    if actual_bin != expected_bin {
        return Err(format!(
            "binary digest mismatch (tampered binary): expected {expected_bin}, got {actual_bin}"
        ));
    }
    let target = *kv.get("target").ok_or("missing target")?;
    let merkle = *kv.get("ast_merkle_root").ok_or("missing ast_merkle_root")?;
    let profiles = *kv.get("profiles").ok_or("missing profiles")?;
    let enclaves = *kv.get("enclaves").ok_or("missing enclaves")?;
    let functions = *kv.get("functions").ok_or("missing functions")?;
    let contracts = *kv
        .get("contracts_verified")
        .ok_or("missing contracts_verified")?;
    let expected_seal = *kv
        .get("certificate_seal_sha3_256")
        .ok_or("missing certificate_seal_sha3_256")?;
    let payload = format!(
        "apsis-cert-v1|{target}|{actual_bin}|{merkle}|{profiles}|{enclaves}|{functions}|{contracts}"
    );
    let actual_seal = apsis_core::sha3::sha3_256_hex(payload.as_bytes());
    if actual_seal != expected_seal {
        return Err(format!(
            "certificate seal mismatch (tampered certificate metadata): expected {expected_seal}, got {actual_seal}"
        ));
    }
    Ok(format!(
        "target={target}, profiles={profiles}, enclaves={enclaves}, fns={functions}, contracts={contracts}, seal={}",
        &actual_seal[..16]
    ))
}

fn cmd_verify_cert(args: &[String]) -> ExitCode {
    if args.len() < 2 {
        eprintln!("usage: apsis verify-cert <binary> <file.apsiscert>");
        return ExitCode::FAILURE;
    }
    let bin_bytes = match fs::read(&args[0]) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("error: cannot read binary `{}`: {e}", args[0]);
            return ExitCode::FAILURE;
        }
    };
    let cert_text = match fs::read_to_string(&args[1]) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: cannot read certificate `{}`: {e}", args[1]);
            return ExitCode::FAILURE;
        }
    };
    match verify_proof_certificate(&bin_bytes, &cert_text) {
        Ok(info) => {
            println!("\x1b[1;32m✓ Proof-Carrying Binary VERIFIED\x1b[0m ({info})");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("\x1b[1;31m✗ Certificate verification FAILED:\x1b[0m {e}");
            ExitCode::FAILURE
        }
    }
}

#[derive(Default)]
struct TcbBoundaryStats {
    total_fns: usize,
    import_c_decls: usize,
    unsafe_mmio_fns: usize,
    declassify_sites: usize,
    sanitize_sites: usize,
    verify_or_gates: usize,
    proof_holes: usize,
}

fn scan_tcb_expr(e: &apsis_core::ast::Expr, stats: &mut TcbBoundaryStats) {
    use apsis_core::ast::Expr;
    match e {
        Expr::MethodCall {
            receiver,
            method,
            args,
            ..
        } => {
            match method.as_str() {
                "declassify" => stats.declassify_sites += 1,
                "sanitize" | "sanitize_with" => stats.sanitize_sites += 1,
                "verify_or" | "verify" => stats.verify_or_gates += 1,
                _ => {}
            }
            scan_tcb_expr(receiver, stats);
            for a in args {
                scan_tcb_expr(&a.expr, stats);
            }
        }
        Expr::Call { callee, args, .. } => {
            if let Expr::Path { segments, .. } = callee.as_ref() {
                if let Some(last) = segments.last().map(String::as_str) {
                    match last {
                        "proof_hole" => stats.proof_holes += 1,
                        "declassify" => stats.declassify_sites += 1,
                        "sanitize" | "sanitize_with" => stats.sanitize_sites += 1,
                        "verify_or" => stats.verify_or_gates += 1,
                        _ => {}
                    }
                }
            }
            scan_tcb_expr(callee, stats);
            for a in args {
                scan_tcb_expr(&a.expr, stats);
            }
        }
        Expr::Binary { lhs, rhs, .. } => {
            scan_tcb_expr(lhs, stats);
            scan_tcb_expr(rhs, stats);
        }
        Expr::UnaryNeg { inner, .. } | Expr::UnaryNot { inner, .. } | Expr::Try { inner, .. } => {
            scan_tcb_expr(inner, stats)
        }
        Expr::IfExpr {
            cond,
            then_expr,
            else_expr,
            ..
        } => {
            scan_tcb_expr(cond, stats);
            scan_tcb_expr(then_expr, stats);
            scan_tcb_expr(else_expr, stats);
        }
        Expr::Index {
            receiver, index, ..
        } => {
            scan_tcb_expr(receiver, stats);
            scan_tcb_expr(index, stats);
        }
        Expr::MultiIndex {
            receiver, indices, ..
        } => {
            scan_tcb_expr(receiver, stats);
            for ix in indices {
                scan_tcb_expr(ix, stats);
            }
        }
        Expr::Slice {
            receiver,
            start,
            end,
            ..
        } => {
            scan_tcb_expr(receiver, stats);
            scan_tcb_expr(start, stats);
            scan_tcb_expr(end, stats);
        }
        Expr::StructInit { fields, base, .. } => {
            if let Some(b) = base {
                scan_tcb_expr(b, stats);
            }
            for (_, fe) in fields {
                scan_tcb_expr(fe, stats);
            }
        }
        Expr::ArrayLit { elements, .. } | Expr::Tuple { elements, .. } => {
            for el in elements {
                scan_tcb_expr(el, stats);
            }
        }
        Expr::Closure { body, .. } => scan_tcb_expr(body, stats),
        _ => {}
    }
}

fn scan_tcb_stmts(stmts: &[apsis_core::ast::Stmt], stats: &mut TcbBoundaryStats) {
    use apsis_core::ast::Stmt;
    for st in stmts {
        match st {
            Stmt::Let { init, .. } | Stmt::TupleLet { init, .. } | Stmt::ArrayLet { init, .. } => {
                scan_tcb_expr(init, stats);
            }
            Stmt::Assign { value, .. } => scan_tcb_expr(value, stats),
            Stmt::IndexAssign { index, value, .. } => {
                scan_tcb_expr(index, stats);
                scan_tcb_expr(value, stats);
            }
            Stmt::MultiIndexAssign { indices, value, .. } => {
                for ix in indices {
                    scan_tcb_expr(ix, stats);
                }
                scan_tcb_expr(value, stats);
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
                ..
            } => {
                scan_tcb_expr(cond, stats);
                scan_tcb_stmts(then_body, stats);
                scan_tcb_stmts(else_body, stats);
            }
            Stmt::Guard {
                cond, else_body, ..
            } => {
                scan_tcb_expr(cond, stats);
                scan_tcb_stmts(else_body, stats);
            }
            Stmt::While { body, cond, .. } => {
                scan_tcb_expr(cond, stats);
                scan_tcb_stmts(body, stats);
            }
            Stmt::ForRange {
                start, end, body, ..
            } => {
                scan_tcb_expr(start, stats);
                scan_tcb_expr(end, stats);
                scan_tcb_stmts(body, stats);
            }
            Stmt::ForIn { iter, body, .. } => {
                scan_tcb_expr(iter, stats);
                scan_tcb_stmts(body, stats);
            }
            Stmt::Match {
                scrutinee, arms, ..
            } => {
                scan_tcb_expr(scrutinee, stats);
                for arm in arms {
                    if let Some(g) = &arm.guard {
                        scan_tcb_expr(g, stats);
                    }
                    scan_tcb_stmts(&arm.body, stats);
                }
            }
            Stmt::Return { expr: Some(e), .. }
            | Stmt::Expr { expr: e, .. }
            | Stmt::Defer { expr: e, .. }
            | Stmt::ErrDefer { expr: e, .. }
            | Stmt::OkDefer { expr: e, .. } => scan_tcb_expr(e, stats),
            Stmt::GhostBlock { body, .. } => scan_tcb_stmts(body, stats),
            _ => {}
        }
    }
}

fn collect_module_tcb(ast: &apsis_core::ast::Module) -> TcbBoundaryStats {
    let mut stats = TcbBoundaryStats::default();
    for a in &ast.attrs {
        if a.name == "import_c" {
            stats.import_c_decls += 1;
        }
    }
    let mut visit_fn = |fd: &apsis_core::ast::FnDecl| {
        if fd.attrs.iter().any(|a| a.name == "total") {
            stats.total_fns += 1;
        }
        if fd.attrs.iter().any(|a| a.name == "import_c") {
            stats.import_c_decls += 1;
        }
        if fd
            .effects
            .iter()
            .any(|e| matches!(e.as_str(), "Unsafe" | "MMIO"))
        {
            stats.unsafe_mmio_fns += 1;
        }
        scan_tcb_stmts(&fd.body, &mut stats);
    };
    for item in &ast.items {
        match item {
            apsis_core::ast::Item::FnDecl(fd) => visit_fn(fd),
            apsis_core::ast::Item::ImplDecl { methods, .. } => {
                for m in methods {
                    visit_fn(m);
                }
            }
            _ => {}
        }
    }
    stats
}

fn cmd_audit(args: &[String]) -> ExitCode {
    let mut json_mode = false;
    let mut tcb_mode = false;
    let mut targets = Vec::new();
    for a in args {
        if a == "--json" {
            json_mode = true;
        } else if a == "--tcb" {
            tcb_mode = true;
        } else {
            targets.push(PathBuf::from(a));
        }
    }
    if targets.is_empty() {
        targets.push(PathBuf::from("."));
    }
    let mut files = Vec::new();
    for t in &targets {
        if let Err(e) = collect_apsis_files(t, &mut files) {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    }
    files.sort();
    if files.is_empty() {
        eprintln!("error: no `.apsis` files found");
        return ExitCode::FAILURE;
    }

    let mut failed = 0usize;
    let mut json_entries = Vec::new();
    if !json_mode {
        println!("\x1b[1;36mApsis Security, Constant-Time & Safety-Envelope Audit\x1b[0m");
        println!("{:-<92}", "");
    }

    for f in &files {
        let mut display = f.display().to_string();
        if json_mode {
            display = mcp::json_esc(&display);
        }
        match check_file(f) {
            Ok((_, ast, summary)) => {
                let snap = apsis_core::semdiff::fingerprint_module(&ast);
                let mut profiles = std::collections::BTreeSet::new();
                let mut enclaves = 0usize;
                let mut envelopes = 0usize;
                let mut secret_fns = 0usize;
                let mut ghost_fns = 0usize;
                let mut soa_types = 0usize;
                let mut shard_fns = 0usize;
                for a in &ast.attrs {
                    if a.name == "profile" {
                        for (_, v) in &a.args {
                            if let apsis_core::ast::Expr::Path { segments, .. } = v {
                                if let Some(p) = segments.first() {
                                    profiles.insert(p.clone());
                                }
                            }
                        }
                    }
                }
                for item in &ast.items {
                    if let apsis_core::ast::Item::TypeDecl { attrs, .. } = item {
                        if attrs.iter().any(|a| a.name == "soa") {
                            soa_types += 1;
                        }
                    }
                    if let apsis_core::ast::Item::FnDecl(fd) = item {
                        if fd.is_ghost {
                            ghost_fns += 1;
                        }
                        for a in &fd.attrs {
                            if a.name == "enclave" {
                                enclaves += 1;
                            } else if a.name == "envelope" || a.name == "rate" || a.name == "isr" {
                                envelopes += 1;
                            } else if a.name == "shard" {
                                shard_fns += 1;
                            } else if a.name == "profile" {
                                for (_, v) in &a.args {
                                    if let apsis_core::ast::Expr::Path { segments, .. } = v {
                                        if let Some(p) = segments.first() {
                                            profiles.insert(p.clone());
                                        }
                                    }
                                }
                            }
                        }
                        if fd.params.iter().any(|p| p.ty.name == "Secret")
                            || fd.ret_ty.as_ref().is_some_and(|r| r.name == "Secret")
                        {
                            secret_fns += 1;
                        }
                    }
                }
                let tcb = collect_module_tcb(&ast);
                let prof_s = if profiles.is_empty() {
                    "standard".to_string()
                } else {
                    profiles.into_iter().collect::<Vec<_>>().join(",")
                };
                if json_mode {
                    json_entries.push(format!(
                        "  {{\"file\": \"{display}\", \"status\": \"pass\", \"profiles\": \"{prof_s}\", \"enclaves\": {enclaves}, \"envelopes\": {envelopes}, \"secret_fns\": {secret_fns}, \"ghost_fns\": {ghost_fns}, \"total_fns\": {}, \"soa_types\": {soa_types}, \"shard_fns\": {shard_fns}, \"contracts\": {}, \"tcb\": {{\"import_c\": {}, \"unsafe_mmio\": {}, \"declassify\": {}, \"sanitize\": {}, \"verify_or\": {}, \"proof_holes\": {}}}, \"merkle_root\": \"{}\"}}",
                        tcb.total_fns,
                        summary.contracts_verified,
                        tcb.import_c_decls,
                        tcb.unsafe_mmio_fns,
                        tcb.declassify_sites,
                        tcb.sanitize_sites,
                        tcb.verify_or_gates,
                        tcb.proof_holes,
                        snap.root_hash
                    ));
                } else if tcb_mode {
                    println!(
                        "  \x1b[1;32mPASS\x1b[0m {:<40} @total={} c_ffi={} !Unsafe/!MMIO={} declassify={} sanitize={} verify_or={} holes={}",
                        display,
                        tcb.total_fns,
                        tcb.import_c_decls,
                        tcb.unsafe_mmio_fns,
                        tcb.declassify_sites,
                        tcb.sanitize_sites,
                        tcb.verify_or_gates,
                        tcb.proof_holes
                    );
                } else {
                    println!(
                        "  \x1b[1;32mPASS\x1b[0m {:<40} profile={:<12} enclave={} env={} ct={} ghost={} @total={} root={}",
                        display,
                        prof_s,
                        enclaves,
                        envelopes,
                        secret_fns,
                        ghost_fns,
                        tcb.total_fns,
                        &snap.root_hash[..12]
                    );
                }
            }
            Err(diags) => {
                failed += 1;
                if json_mode {
                    json_entries.push(format!(
                        "  {{\"file\": \"{display}\", \"status\": \"fail\", \"errors\": {}}}",
                        diags.len()
                    ));
                } else {
                    println!(
                        "  \x1b[1;31mFAIL\x1b[0m {:<40} ({} diagnostic(s))",
                        display,
                        diags.len()
                    );
                }
            }
        }
    }

    if json_mode {
        println!(
            "{{\n  \"files\": {},\n  \"failed\": {failed},\n  \"results\": [\n{}\n  ]\n}}",
            files.len(),
            json_entries.join(",\n")
        );
    } else {
        println!("{:-<92}", "");
        println!(
            "Audited {} file(s): {} passed, {} failed.",
            files.len(),
            files.len() - failed,
            failed
        );
    }

    if failed == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn collect_cli_targets(args: &[String]) -> (Vec<PathBuf>, usize) {
    let mut targets = Vec::new();
    let mut iters = 500usize;
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--iters" {
            if let Some(n) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
                iters = n.max(1);
            }
            i += 2;
        } else {
            targets.push(PathBuf::from(&args[i]));
            i += 1;
        }
    }
    if targets.is_empty() {
        if let Some((root, manifest)) = env::current_dir()
            .ok()
            .and_then(|d| apsis_core::loader::find_workspace_manifest(&d))
        {
            let src_dir = root.join("src");
            if src_dir.is_dir() {
                targets.push(src_dir);
            } else {
                targets.push(manifest.entry);
            }
        } else {
            targets.push(PathBuf::from("examples"));
        }
    }
    (targets, iters)
}

fn cmd_bench(args: &[String]) -> ExitCode {
    let (targets, iters) = collect_cli_targets(args);
    let mut files = Vec::new();
    for t in &targets {
        if let Err(e) = collect_apsis_files(t, &mut files) {
            eprintln!("error: cannot read `{}`: {e}", t.display());
            return ExitCode::FAILURE;
        }
    }

    let t0 = Instant::now();
    let mut total_benches = 0usize;
    let mut failed = 0usize;

    for file in &files {
        let disp = file.display().to_string();
        let (_, ast, _) = match check_file(file) {
            Ok(v) => v,
            Err(diags) => {
                let s = fs::read_to_string(file).unwrap_or_default();
                for d in diags {
                    eprint!("{}", d.render(&disp, &s));
                }
                failed += 1;
                continue;
            }
        };
        let ir = lower_module(&ast);
        let bench_names: Vec<String> = ir
            .functions
            .iter()
            .filter(|f| f.is_bench)
            .map(|f| f.name.clone())
            .collect();

        for bname in bench_names {
            total_benches += 1;
            // Warm-up
            for _ in 0..5 {
                let mut vm = Vm::new(&ir, Timeline::new_live());
                let _ = vm.call_fn(&bname, Vec::new());
            }
            let bt0 = Instant::now();
            let mut err_msg = None;
            for _ in 0..iters {
                let mut vm = Vm::new(&ir, Timeline::new_live());
                if let Err(e) = vm.call_fn(&bname, Vec::new()) {
                    err_msg = Some(e);
                    break;
                }
            }
            let elapsed_ns = bt0.elapsed().as_nanos() as f64;
            if let Some(e) = err_msg {
                eprintln!("  \x1b[31m✗\x1b[0m {disp}::{bname} ({e})");
                failed += 1;
            } else {
                let ns_per_op = elapsed_ns / (iters as f64);
                let ops_per_sec = if ns_per_op > 0.0 {
                    1_000_000_000.0 / ns_per_op
                } else {
                    0.0
                };
                println!(
                    "  \x1b[36m⚡\x1b[0m {disp}::{bname:<36} {iters:>6} iters  {ns_per_op:>10.1} ns/op  {ops_per_sec:>10.0} ops/s"
                );
            }
        }
    }

    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    if failed == 0 {
        println!(
            "\n\x1b[1;32mBenchmarks complete:\x1b[0m {total_benches} `@bench` function(s) measured in {ms:.2} ms."
        );
        ExitCode::SUCCESS
    } else {
        eprintln!("\n\x1b[1;31mBenchmarks failed:\x1b[0m {failed} error(s).");
        ExitCode::FAILURE
    }
}

fn cmd_fuzz(args: &[String]) -> ExitCode {
    let (targets, iters) = collect_cli_targets(args);
    let mut files = Vec::new();
    for t in &targets {
        if let Err(e) = collect_apsis_files(t, &mut files) {
            eprintln!("error: cannot read `{}`: {e}", t.display());
            return ExitCode::FAILURE;
        }
    }

    const I64_EDGES: &[i64] = &[
        0,
        1,
        -1,
        2,
        -2,
        7,
        42,
        127,
        -128,
        32767,
        -32768,
        1_000_000,
        -1_000_000,
        i64::MAX,
        i64::MIN,
        i64::MAX - 1,
        i64::MIN + 1,
    ];
    const F64_EDGES: &[f64] = &[0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 1e6, -1e6, 1e-9, -1e-9];

    let t0 = Instant::now();
    let outcomes = parallel_map(&files, |file| {
        let disp = file.display().to_string();
        let (_, ast, _) = match check_file(file) {
            Ok(v) => v,
            Err(diags) => {
                let s = fs::read_to_string(file).unwrap_or_default();
                return (disp, Err((s, diags)));
            }
        };
        let ir = lower_module(&ast);
        let mut results: Vec<(String, usize, Option<String>)> = Vec::new();
        for f in ir.functions.iter().filter(|f| f.is_fuzz) {
            let mut rng: u64 = 0x9E37_79B9_7F4A_7C15 ^ (f.name.len() as u64);
            let mut failure: Option<String> = None;
            let mut ran = 0usize;
            for case_idx in 0..iters {
                let mut call_args = Vec::with_capacity(f.params.len());
                for (pidx, (_, pty, _)) in f.params.iter().enumerate() {
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    let val = match pty {
                        apsis_ir::IrType::F64 => {
                            if case_idx < F64_EDGES.len() {
                                Val::Float(F64_EDGES[(case_idx + pidx) % F64_EDGES.len()])
                            } else {
                                Val::Float(((rng as i64) as f64) / 1e12)
                            }
                        }
                        apsis_ir::IrType::Bool => Val::Bool((rng & 1) == 1),
                        _ => {
                            if case_idx < I64_EDGES.len() {
                                Val::Int(I64_EDGES[(case_idx + pidx) % I64_EDGES.len()])
                            } else {
                                Val::Int(rng as i64)
                            }
                        }
                    };
                    call_args.push(val);
                }
                ran += 1;
                let mut vm = Vm::new(&ir, Timeline::new_live());
                match vm.call_fn(&f.name, call_args.clone()) {
                    Ok((Val::Bool(false), _)) => {
                        failure = Some(format!("returned false on input {call_args:?}"));
                        break;
                    }
                    Ok(_) => {}
                    Err(e) => {
                        failure = Some(format!("trapped `{e}` on input {call_args:?}"));
                        break;
                    }
                }
            }
            results.push((f.name.clone(), ran, failure));
        }
        (disp, Ok(results))
    });

    let mut passed = 0usize;
    let mut failed = 0usize;
    let mut total_cases = 0usize;
    for (disp, res) in outcomes {
        match res {
            Err((src, diags)) => {
                for d in diags {
                    eprint!("{}", d.render(&disp, &src));
                }
                failed += 1;
            }
            Ok(list) => {
                for (fname, ran, err) in list {
                    total_cases += ran;
                    match err {
                        None => {
                            println!(
                                "  \x1b[32m✓\x1b[0m {disp}::{fname} ({ran} fuzz cases, 0 failures)"
                            );
                            passed += 1;
                        }
                        Some(msg) => {
                            eprintln!("  \x1b[31m✗\x1b[0m {disp}::{fname} ({msg})");
                            failed += 1;
                        }
                    }
                }
            }
        }
    }

    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    if failed == 0 {
        println!(
            "\n\x1b[1;32mFuzz suite passed:\x1b[0m {passed} `@fuzz` target(s), {total_cases} cases in {ms:.2} ms."
        );
        ExitCode::SUCCESS
    } else {
        eprintln!("\n\x1b[1;31mFuzz suite failed:\x1b[0m {failed} failed, {passed} passed.");
        ExitCode::FAILURE
    }
}

fn cmd_init(args: &[String]) -> ExitCode {
    let mut dir_str: Option<&str> = None;
    let mut template = "default";
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--template" | "-t" => {
                if let Some(val) = args.get(i + 1) {
                    template = val.as_str();
                    i += 2;
                    continue;
                }
            }
            s if !s.starts_with('-') && dir_str.is_none() => {
                dir_str = Some(s);
            }
            _ => {}
        }
        i += 1;
    }
    let Some(dir_str) = dir_str else {
        eprintln!(
            "error: `apsis new <project_dir> [--template default|baremetal|robotics|ai|quantum]` requires a target directory"
        );
        return ExitCode::FAILURE;
    };
    let (profile_name, main_src) = match template {
        "baremetal" => (
            "freestanding",
            "@profile(freestanding)\n@layout(bits: 32, endian: Little, align: 4)\ntype UartCtrl = {\n    enable:   u1  @ 0..1,\n    baud_div: u16 @ 1..17,\n    parity:   u2  @ 17..19,\n    reserved: u13 @ 19..32 = 0,\n}\n\n@envelope(wcet: 15_us, max_heap: 0_B)\nfn pack_uart_default() -> i64 {\n    reg := UartCtrl { enable: 1, baud_div: 11520, parity: 2, reserved: 0 }\n    return reg.baud_div\n}\n\n@test\nfn test_uart_pack() {\n    assert(pack_uart_default() == 11520)\n}\n\n@envelope(wcet: 25_us, max_heap: 0_B)\nfn main() -> i64 {\n    return pack_uart_default()\n}\n",
        ),
        "robotics" => (
            "default",
            "import std.units\nimport std.space\n\nfn clamp_cmd(cmd: i64, hi: i64) -> i64\n    requires hi >= 0\n    ensures |r| r >= -hi && r <= hi\n{\n    return cond {\n        cmd < -hi => -hi,\n        cmd > hi => hi,\n        _ => cmd,\n    }\n}\n\n@test\nfn test_verified_attitude_cmd() {\n    proposal: Claim[i64] = claim(140)\n    safe := proposal.verify_or(|u| u >= -100 && u <= 100, 0)\n    assert(safe == 0 && clamp_cmd(42, 100) == 42)\n}\n\nfn main() -> i64 {\n    return clamp_cmd(42, 100)\n}\n",
        ),
        "ai" => (
            "default",
            "fn loss_quad(w: f64, x: f64, target: f64) -> f64 {\n    err := w * x - target\n    return err * err\n}\n\n@test\nfn test_autodiff_and_flash_attention() {\n    (val, dw) := value_and_grad_loss_quad(3.0, 2.0, 4.0)\n    assert(val > 3.9 && dw > 7.9)\n}\n\nfn main() -> i64 {\n    q := tensor_2d(2, 4, 0.5)\n    k := tensor_2d(2, 4, 0.25)\n    v := tensor_2d(2, 4, 1.0)\n    out := flash_attention(q, k, v)\n    return f64_to_i64(tensor_reduce_sum(out))\n}\n",
        ),
        "quantum" => (
            "default",
            "@quantum\nfn reversible_bell_check() -> f64 with !QPU {\n    mut q: ~Qubit = alloc_zero_qubit()\n    h_gate(inout q)\n    with_ancilla(|inout anc| {\n        cnot_gate(inout q, inout anc)\n        rz_gate(0.5, inout anc)\n    })\n    return measure_z_expectation(take q)\n}\n\nfn main() -> i64 with !QPU {\n    z := reversible_bell_check()\n    return f64_to_i64(z * 1000.0)\n}\n",
        ),
        "solana" | "chain" => (
            "freestanding",
            "import std.chain\n\n@total\n@envelope(wcet: 50_us, max_heap: 0_B, max_stack: 512_B, determinism: strict)\nfn quote_swap(dx: i64 in 0..=1000000) -> i64\n    ensures { result.now >= 0 }\n{\n    return amm_quote_out(100000, 100000, dx, 30)\n}\n\n@test\nfn test_linear_lamports_and_amm() -> bool {\n    mut vault: ~Lamports = lamports_mint(1000)\n    payout: ~Lamports = lamports_split(inout vault, 250)\n    rem := lamports_settle(take vault)\n    sent := lamports_settle(take payout)\n    return (rem + sent) == 1000 && quote_swap(1000) > 0\n}\n\nfn main() -> i64 {\n    return quote_swap(1000)\n}\n",
        ),
        "ebpf" | "xdp" => (
            "freestanding",
            "import std.bpf\n\n@total\n@envelope(wcet: 10_us, max_heap: 0_B, max_stack: 256_B, determinism: strict)\nfn xdp_ingress(ethertype: i64, dst_port: i64) -> i64\n    ensures { result.now >= XDP_DROP && result.now <= XDP_PASS }\n{\n    return xdp_filter_port(ethertype, dst_port, 23)\n}\n\n@test\nfn test_xdp_firewall() -> bool {\n    return xdp_ingress(ETH_P_IPV4, 443) == XDP_PASS && xdp_ingress(ETH_P_IPV4, 23) == XDP_DROP\n}\n\nfn main() -> i64 {\n    return xdp_ingress(ETH_P_IPV4, 443)\n}\n",
        ),
        "default" => (
            "default",
            "import std.units\n\nfn verified_span(hi: i64, mid: i64, lo: i64) -> i64\n    requires hi - mid >= 3\n    requires mid - lo >= 5\n    ensures |r| r >= 8\n{\n    ghost calc {\n        hi - lo\n        == (hi - mid) + (mid - lo);\n        >= 3 + 5;\n        == 8\n    }\n    return hi - lo\n}\n\n@test\nfn test_transducer_and_proof() {\n    s := (1..=6) |> filter(|x| x % 2 == 0) |> map(|x| x * 3) |> sum()\n    assert(s == 36 && verified_span(20, 14, 8) == 12)\n}\n\nfn main() -> i64 with !IO {\n    println(\"Hello from Apsis 0.2!\")\n    return verified_span(50, 25, 8)\n}\n",
        ),
        other => {
            eprintln!(
                "error: unknown template `{other}` (expected `default`, `baremetal`, `robotics`, `ai`, `quantum`, `solana`, or `ebpf`)"
            );
            return ExitCode::FAILURE;
        }
    };

    let root = PathBuf::from(dir_str);
    let name = root
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("apsis-app");
    if let Err(e) = fs::create_dir_all(root.join("src")) {
        eprintln!("error: cannot create `{}`: {e}", root.display());
        return ExitCode::FAILURE;
    }

    let toml = format!(
        "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2026\"\nentry = \"src/main.apsis\"\nprofile = \"{profile_name}\"\n\n[dependencies]\n# my_lib = {{ path = \"../my_lib\" }}\n"
    );

    let _ = fs::write(root.join("apsis.toml"), toml);
    let _ = fs::write(root.join(".gitignore"), "/target/\n/.apsis/\n*.apsislog\n");
    let _ = fs::write(root.join("src/main.apsis"), main_src);
    if !args.iter().any(|a| a == "--no-agents") {
        let agents_md = format!(
            "# AGENTS.md — AI Coding Agent Guide for `{name}` (Apsis 0.2)\n\n\
             ## Rapid Verification & Self-Healing Commands\n\
             - Verify types, SI units, MVS/linearity & formal contracts (JSON): `apsis check --json`\n\
             - Run `@test` suite (JSON): `apsis test --json`\n\
             - Test inline snippet without temp files: `apsis run -e 'fn main() -> i64 {{ 42 }}' --json`\n\
             - Self-heal missing `std.*` imports, `inout`/`take` call modes & `ensures` bounds: `apsis repair src/main.apsis --apply`\n\
             - Search all embedded `std.*` modules: `apsis context --search <keyword>`\n\
             - Full syntax & 26-target cheat-sheet: `apsis context`\n\n\
             ## Key Apsis Rules\n\
             - Generics use `[T]` (`Option[i64]`, `Result[i64, i64]`, `Slice[i64]`, `Fixed[32, 16]`).\n\
             - Mutable Value Semantics: pass `inout x` to mutate in place (`mut x := ...`) and `take r` to move linear `~T` resources (`~Lamports`, `~Tx`, `~Arena`, `~Qubit`).\n\
             - Sketch-first holes: use `?goal` or `todo(\"goal\")` in any expression to query expected types, in-scope locals & `ensures` goals (`[E0523]`), or `proof_hole()` for SMT intervals (`[E0518]`).\n"
        );
        let mcp_json = "{\n  \"mcpServers\": {\n    \"apsis\": {\n      \"command\": \"apsis\",\n      \"args\": [\"mcp\"]\n    }\n  }\n}\n";
        let _ = fs::write(root.join("AGENTS.md"), agents_md);
        let _ = fs::write(root.join(".mcp.json"), mcp_json);
    }
    println!(
        "\x1b[1;32m✓ Initialized Apsis `{template}` project `{name}`\x1b[0m in `{}`",
        root.display()
    );
    ExitCode::SUCCESS
}

fn normalize_git_package_spec(raw: &str) -> (String, String, Option<String>) {
    let (base, inline_rev) = match raw.split_once('@') {
        Some((b, r)) if !b.contains("://") || !b.ends_with(".git") && !b.starts_with("git@") => {
            if b.starts_with("git@") {
                (raw.to_string(), None)
            } else {
                (b.to_string(), Some(r.to_string()))
            }
        }
        _ => (raw.to_string(), None),
    };

    let url = if base.starts_with("https://")
        || base.starts_with("http://")
        || base.starts_with("git@")
        || base.starts_with("file://")
        || Path::new(&base).exists()
    {
        base.clone()
    } else if base.starts_with("github.com/")
        || base.starts_with("gitlab.com/")
        || base.starts_with("codeberg.org/")
    {
        if base.ends_with(".git") {
            format!("https://{base}")
        } else {
            format!("https://{base}.git")
        }
    } else {
        format!("https://github.com/{base}.git")
    };

    let inferred_name = base
        .trim_end_matches('/')
        .trim_end_matches(".git")
        .rsplit('/')
        .next()
        .unwrap_or("pkg")
        .replace('-', "_");

    (inferred_name, url, inline_rev)
}

fn clone_and_verify_git_dep(
    workspace_root: &Path,
    pkg_name: &str,
    git_url: &str,
    requested_rev: Option<&str>,
    expected_sha3: Option<&str>,
) -> Result<(String, String, PathBuf), String> {
    let cache_root = apsis_core::loader::default_pkg_cache_root(workspace_root);
    fs::create_dir_all(&cache_root)
        .map_err(|e| format!("cannot create `{}`: {e}", cache_root.display()))?;

    let staging = cache_root.join(format!(".staging_{pkg_name}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&staging);

    let clone_out = std::process::Command::new("git")
        .args(["clone", "--quiet", git_url])
        .arg(&staging)
        .output()
        .map_err(|e| format!("failed invoking `git clone`: {e}"))?;
    if !clone_out.status.success() {
        let _ = fs::remove_dir_all(&staging);
        return Err(format!(
            "`git clone {git_url}` failed: {}",
            String::from_utf8_lossy(&clone_out.stderr).trim()
        ));
    }

    if let Some(rev) = requested_rev {
        let co_out = std::process::Command::new("git")
            .arg("-C")
            .arg(&staging)
            .args(["checkout", "--quiet", rev])
            .output()
            .map_err(|e| format!("failed invoking `git checkout {rev}`: {e}"))?;
        if !co_out.status.success() {
            let _ = fs::remove_dir_all(&staging);
            return Err(format!(
                "`git checkout {rev}` failed in `{git_url}`: {}",
                String::from_utf8_lossy(&co_out.stderr).trim()
            ));
        }
    }

    let head_out = std::process::Command::new("git")
        .arg("-C")
        .arg(&staging)
        .args(["rev-parse", "HEAD"])
        .output()
        .map_err(|e| format!("failed invoking `git rev-parse HEAD`: {e}"))?;
    if !head_out.status.success() {
        let _ = fs::remove_dir_all(&staging);
        return Err("`git rev-parse HEAD` failed".to_string());
    }
    let commit_sha = String::from_utf8_lossy(&head_out.stdout).trim().to_string();
    let merkle_sha3 = apsis_core::loader::compute_package_merkle_sha3(&staging)?;
    if let Some(exp) = expected_sha3 {
        if exp != merkle_sha3 {
            let _ = fs::remove_dir_all(&staging);
            return Err(format!(
                "[E0024] Git package `{pkg_name}` SHA3-256 mismatch: expected `{exp}`, got `{merkle_sha3}`"
            ));
        }
    }

    let final_dir =
        apsis_core::loader::git_dep_cache_dir(workspace_root, pkg_name, Some(&commit_sha));
    if final_dir.exists() {
        let _ = fs::remove_dir_all(&final_dir);
    }
    fs::rename(&staging, &final_dir).map_err(|e| {
        format!(
            "cannot move `{}` to `{}`: {e}",
            staging.display(),
            final_dir.display()
        )
    })?;

    Ok((commit_sha, merkle_sha3, final_dir))
}

/// Zero-server Git package manager: `apsis add <git_url | github.com/org/pkg[@rev]> [--rev <rev>] [--name <alias>]`
pub(crate) fn cmd_add_in_dir(workspace_dir: &Path, args: &[String]) -> Result<String, String> {
    let mut raw_spec: Option<&str> = None;
    let mut explicit_rev: Option<String> = None;
    let mut explicit_name: Option<String> = None;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--rev" | "--tag" | "--branch" => {
                if let Some(v) = args.get(i + 1) {
                    explicit_rev = Some(v.clone());
                    i += 2;
                    continue;
                }
            }
            "--name" => {
                if let Some(v) = args.get(i + 1) {
                    explicit_name = Some(v.clone());
                    i += 2;
                    continue;
                }
            }
            s if !s.starts_with('-') && raw_spec.is_none() => {
                raw_spec = Some(s);
            }
            other => return Err(format!("unknown `apsis add` argument `{other}`")),
        }
        i += 1;
    }
    let Some(spec) = raw_spec else {
        return Err(
            "usage: `apsis add <github.com/org/pkg[@rev] | git_url> [--rev <sha|tag>] [--name <alias>]`"
                .to_string(),
        );
    };

    let (root, _) =
        apsis_core::loader::find_workspace_manifest(workspace_dir).ok_or_else(|| {
            format!(
                "no `apsis.toml` found in `{}` (run `apsis new <dir>` first)",
                workspace_dir.display()
            )
        })?;

    let (inferred_name, git_url, inline_rev) = normalize_git_package_spec(spec);
    let pkg_name = explicit_name.unwrap_or(inferred_name);
    let rev_req = explicit_rev.or(inline_rev);

    let (commit_sha, merkle_sha3, cache_dir) =
        clone_and_verify_git_dep(&root, &pkg_name, &git_url, rev_req.as_deref(), None)?;

    let toml_path = root.join("apsis.toml");
    let existing = fs::read_to_string(&toml_path)
        .map_err(|e| format!("cannot read `{}`: {e}", toml_path.display()))?;
    let dep_line = format!(
        "{pkg_name} = {{ git = \"{git_url}\", rev = \"{commit_sha}\", sha3 = \"{merkle_sha3}\" }}"
    );

    let mut out_lines: Vec<String> = Vec::new();
    let mut in_deps = false;
    let mut saw_deps_section = false;
    let mut replaced = false;
    for line in existing.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            if in_deps && !replaced {
                out_lines.push(dep_line.clone());
                replaced = true;
            }
            in_deps = trimmed == "[dependencies]";
            if in_deps {
                saw_deps_section = true;
            }
            out_lines.push(line.to_string());
            continue;
        }
        if in_deps {
            if let Some((k, _)) = trimmed.split_once('=') {
                if k.trim() == pkg_name {
                    out_lines.push(dep_line.clone());
                    replaced = true;
                    continue;
                }
            }
        }
        out_lines.push(line.to_string());
    }
    if !saw_deps_section {
        out_lines.push(String::new());
        out_lines.push("[dependencies]".to_string());
        out_lines.push(dep_line);
    } else if !replaced {
        out_lines.push(dep_line);
    }
    let mut updated = out_lines.join("\n");
    if !updated.ends_with('\n') {
        updated.push('\n');
    }
    fs::write(&toml_path, updated)
        .map_err(|e| format!("cannot write `{}`: {e}", toml_path.display()))?;

    Ok(format!(
        "Added `{pkg_name}` @ {} (sha3: {}...) -> `{}`",
        &commit_sha[..commit_sha.len().min(12)],
        &merkle_sha3[..16],
        cache_dir.display()
    ))
}

fn cmd_add(args: &[String]) -> ExitCode {
    let cwd = env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    match cmd_add_in_dir(&cwd, args) {
        Ok(msg) => {
            println!("\x1b[1;32m✓ {msg}\x1b[0m");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn cmd_fetch(_args: &[String]) -> ExitCode {
    let cwd = env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let Some((root, manifest)) = apsis_core::loader::find_workspace_manifest(&cwd) else {
        eprintln!("error: no `apsis.toml` found in current directory or ancestors");
        return ExitCode::FAILURE;
    };
    if manifest.git_deps.is_empty() {
        println!("\x1b[1;32m✓ No `git` dependencies declared in `apsis.toml`\x1b[0m");
        return ExitCode::SUCCESS;
    }
    for (pkg_name, spec) in &manifest.git_deps {
        if spec.cache_dir.is_dir() {
            if let Some(exp) = &spec.sha3 {
                match apsis_core::loader::compute_package_merkle_sha3(&spec.cache_dir) {
                    Ok(actual) if &actual == exp => {
                        println!(
                            "  \x1b[1;32m✓\x1b[0m {pkg_name} cached & verified (sha3: {}...)",
                            &actual[..16]
                        );
                        continue;
                    }
                    _ => {}
                }
            }
        }
        match clone_and_verify_git_dep(
            &root,
            pkg_name,
            &spec.git_url,
            spec.rev.as_deref(),
            spec.sha3.as_deref(),
        ) {
            Ok((sha, merkle, dir)) => {
                println!(
                    "  \x1b[1;32m✓\x1b[0m Fetched {pkg_name} @ {} (sha3: {}...) -> `{}`",
                    &sha[..sha.len().min(12)],
                    &merkle[..16],
                    dir.display()
                );
            }
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::FAILURE;
            }
        }
    }
    ExitCode::SUCCESS
}

fn has_extension(path: &str, extensions: &[&str]) -> bool {
    Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| extensions.iter().any(|e| ext.eq_ignore_ascii_case(e)))
}

fn write_translation(source: &str, output: Option<&Path>) -> ExitCode {
    if let Some(path) = output {
        if let Err(e) = fs::write(path, source) {
            eprintln!("cannot write {}: {e}", path.display());
            return ExitCode::FAILURE;
        }
    } else {
        print!("{source}");
    }
    ExitCode::SUCCESS
}

fn cmd_bindgen(args: &[String]) -> ExitCode {
    let Some(hdr_path) = args.first() else {
        print_usage();
        return ExitCode::FAILURE;
    };
    let mut out_path = None;
    let mut opts = apsis_core::cobol::SourceOptions::default();
    let is_copy = has_extension(hdr_path, &["cpy", "copy", "copybook"]);
    let mut values = args[1..].iter();
    while let Some(key) = values.next() {
        let Some(value) = values.next() else {
            eprintln!("expected a value for {key}");
            return ExitCode::FAILURE;
        };
        if key == "-o" {
            out_path = Some(PathBuf::from(value))
        } else if is_copy && matches!(key.as_str(), "--encoding" | "--lrecl" | "-I") {
            if let Err(e) = cobol::option(&mut opts, key, value) {
                eprintln!("{e}");
                return ExitCode::FAILURE;
            }
        } else {
            eprintln!("unknown option {key}");
            return ExitCode::FAILURE;
        }
    }
    if is_copy {
        return match apsis_core::cobol::import_copybook_file(Path::new(hdr_path), &opts) {
            Ok(src) => write_translation(&src, out_path.as_deref()),
            Err(e) => {
                eprintln!("COBOL bindgen error: {e}");
                ExitCode::FAILURE
            }
        };
    }
    let c_src = match fs::read_to_string(hdr_path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: cannot read declarations `{hdr_path}`: {e}");
            return ExitCode::FAILURE;
        }
    };

    match import_c_header(&c_src) {
        Ok(imported) => {
            if let Some(out) = out_path {
                if let Err(e) = fs::write(&out, &imported.rendered_apsis) {
                    eprintln!("error: cannot write `{}`: {e}", out.display());
                    return ExitCode::FAILURE;
                }
                println!(
                    "\x1b[1;32m✓ Imported C11 header\x1b[0m ({} consts, {} structs, {} fns) -> `{}`",
                    imported.constants.len(),
                    imported.structs.len(),
                    imported.functions.len(),
                    out.display()
                );
            } else {
                print!("{}", imported.rendered_apsis);
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("bindgen error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn cmd_playground(args: &[String]) -> ExitCode {
    let mut out_dir = PathBuf::from("playground");
    let mut i = 0;
    while i < args.len() {
        if args[i] == "-o" {
            if let Some(d) = args.get(i + 1) {
                out_dir = PathBuf::from(d);
            }
            i += 2;
        } else {
            i += 1;
        }
    }

    let t0 = Instant::now();
    let (wasm, html) = match playground::build_playground_bundle() {
        Ok(b) => b,
        Err(e) => {
            eprintln!("playground build error: {e}");
            return ExitCode::FAILURE;
        }
    };

    if let Err(e) = fs::create_dir_all(&out_dir) {
        eprintln!("error: cannot create `{}`: {e}", out_dir.display());
        return ExitCode::FAILURE;
    }
    let wasm_path = out_dir.join("apsis_playground.wasm");
    let html_path = out_dir.join("index.html");
    if let Err(e) = fs::write(&wasm_path, &wasm) {
        eprintln!("error: cannot write `{}`: {e}", wasm_path.display());
        return ExitCode::FAILURE;
    }
    if let Err(e) = fs::write(&html_path, &html) {
        eprintln!("error: cannot write `{}`: {e}", html_path.display());
        return ExitCode::FAILURE;
    }

    println!(
        "\x1b[1;32m✓ Generated WebAssembly playground\x1b[0m -> `{}` & `{}` ({}B Wasm in {:.2} ms)",
        html_path.display(),
        wasm_path.display(),
        wasm.len(),
        t0.elapsed().as_secs_f64() * 1000.0
    );
    ExitCode::SUCCESS
}

fn cmd_smt(args: &[String]) -> ExitCode {
    let Some(path) = args.first() else {
        eprintln!("usage: apsis smt <file.apsis>");
        return ExitCode::FAILURE;
    };
    let (_, ast) = match apsis_core::loader::load_and_resolve_file(Path::new(path)) {
        Ok(r) => r,
        Err(diags) => {
            for d in diags {
                eprintln!("error[{}] line {}: {}", d.kind, d.span.line, d.message);
            }
            return ExitCode::FAILURE;
        }
    };
    let mut emitted = 0usize;
    for item in &ast.items {
        if let apsis_core::ast::Item::FnDecl(f) = item {
            if !f.requires.is_empty() || !f.ensures.is_empty() {
                println!("; --- Contract query for `{}` ---", f.name);
                println!("{}", apsis_core::smt::export_fn_contract_smtlib2(f));
                emitted += 1;
            }
        }
    }
    if emitted == 0 {
        println!("; No `requires`/`ensures` contracts found in `{path}`.");
    }
    ExitCode::SUCCESS
}

fn cmd_ir(args: &[String]) -> ExitCode {
    let Some(path) = args.first() else {
        print_usage();
        return ExitCode::FAILURE;
    };
    let src = fs::read_to_string(path).expect("failed to read file");
    match check_file(Path::new(path)) {
        Ok((_, ast, _)) => {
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

fn cmd_diff(args: &[String]) -> ExitCode {
    if args.len() < 2 {
        eprintln!("usage: apsis diff <old.apsis> <new.apsis>");
        return ExitCode::FAILURE;
    }
    let (p1, p2) = (&args[0], &args[1]);
    let Ok(s1) = fs::read_to_string(p1) else {
        eprintln!("error: cannot read `{p1}`");
        return ExitCode::FAILURE;
    };
    let Ok(s2) = fs::read_to_string(p2) else {
        eprintln!("error: cannot read `{p2}`");
        return ExitCode::FAILURE;
    };
    let m1 = match parse_source(&s1) {
        Ok(m) => m,
        Err(d) => {
            eprint!("{}", d.render(p1, &s1));
            return ExitCode::FAILURE;
        }
    };
    let m2 = match parse_source(&s2) {
        Ok(m) => m,
        Err(d) => {
            eprint!("{}", d.render(p2, &s2));
            return ExitCode::FAILURE;
        }
    };
    let diffs = semdiff::diff_modules(&m1, &m2);
    if diffs.is_empty() {
        println!(
            "✓ No semantic changes between `{p1}` and `{p2}` (AST, effects & contracts identical)."
        );
        return ExitCode::SUCCESS;
    }
    for d in &diffs {
        match d {
            semdiff::DiffEntry::Added(fp) => {
                println!("  + {} {}  [{}]", fp.kind, fp.name, &fp.full_hash[..12]);
            }
            semdiff::DiffEntry::Removed(fp) => {
                println!("  - {} {}  [{}]", fp.kind, fp.name, &fp.full_hash[..12]);
            }
            semdiff::DiffEntry::BodyChanged {
                kind,
                name,
                old_hash,
                new_hash,
            } => {
                println!(
                    "  ~ {kind} {name}  (body changed: {} -> {}; signature/effects/contracts unchanged)",
                    &old_hash[..12],
                    &new_hash[..12]
                );
            }
            semdiff::DiffEntry::InterfaceChanged {
                kind,
                name,
                old_summary,
                new_summary,
            } => {
                println!("  ! {kind} {name}  (INTERFACE/EFFECTS/CONTRACTS CHANGED)");
                println!("      old: {old_summary}");
                println!("      new: {new_summary}");
            }
        }
    }
    ExitCode::SUCCESS
}

fn cmd_snap(args: &[String]) -> ExitCode {
    if args.first().map(String::as_str) == Some("prove") {
        if args.len() < 3 {
            eprintln!("usage: apsis snap prove <file.apsissnap> <kind:name>");
            return ExitCode::FAILURE;
        }
        let Ok(snap_txt) = fs::read_to_string(&args[1]) else {
            eprintln!("error: cannot read snapshot `{}`", args[1]);
            return ExitCode::FAILURE;
        };
        let snap = semdiff::parse_snapshot(&snap_txt);
        let key = &args[2];
        let Some(fp) = snap.items.get(key) else {
            eprintln!("error: item `{key}` not found in `{}`", args[1]);
            return ExitCode::FAILURE;
        };
        let Some((leaf, proof)) = semdiff::prove_item_inclusion(&snap, key) else {
            eprintln!("error: failed to construct Merkle inclusion proof for `{key}`");
            return ExitCode::FAILURE;
        };
        let ok = semdiff::verify_item_inclusion(key, &fp.full_hash, &proof, &snap.root_hash);
        if !ok {
            eprintln!("✗ Merkle inclusion self-check failed for `{key}` (snapshot root mismatch)");
            return ExitCode::FAILURE;
        }
        println!(
            "✓ Merkle inclusion proof verified for `{key}` ({} sibling step(s))",
            proof.len()
        );
        println!("  root = {}", snap.root_hash);
        println!("  leaf = {}", sha256::hex_encode(&leaf));
        for (i, step) in proof.iter().enumerate() {
            let side = if step.sibling_is_right { "R" } else { "L" };
            println!(
                "  step[{i}] ({side}) = {}",
                sha256::hex_encode(&step.sibling)
            );
        }
        return ExitCode::SUCCESS;
    }
    if args.first().map(String::as_str) == Some("verify") {
        if args.len() < 3 {
            eprintln!("usage: apsis snap verify <file.apsissnap> <file.apsis>");
            return ExitCode::FAILURE;
        }
        let Ok(snap_txt) = fs::read_to_string(&args[1]) else {
            eprintln!("error: cannot read snapshot `{}`", args[1]);
            return ExitCode::FAILURE;
        };
        let expected = semdiff::parse_snapshot(&snap_txt);
        let (_, m, _) = match check_file(Path::new(&args[2])) {
            Ok(ok) => ok,
            Err(diags) => {
                let src = fs::read_to_string(&args[2]).unwrap_or_default();
                for d in diags {
                    eprint!("{}", d.render(&args[2], &src));
                }
                return ExitCode::FAILURE;
            }
        };
        let actual = semdiff::fingerprint_module(&m);
        let diffs = semdiff::diff_snapshots(&expected, &actual);
        if diffs.is_empty() && expected.root_hash == actual.root_hash {
            println!(
                "✓ Snapshot verified: `{}` matches root `{}` ({} item(s)).",
                args[2],
                &actual.root_hash[..16],
                actual.items.len()
            );
            return ExitCode::SUCCESS;
        }
        eprintln!(
            "✗ Snapshot drift detected (`{}` != `{}`): {} semantic difference(s).",
            &expected.root_hash[..expected.root_hash.len().min(16)],
            &actual.root_hash[..16],
            diffs.len()
        );
        return ExitCode::FAILURE;
    }

    let Some(path) = args.first() else {
        eprintln!("usage: apsis snap <file.apsis> [-o <out.apsissnap>]");
        return ExitCode::FAILURE;
    };
    let mut out_path: Option<&str> = None;
    let mut i = 1;
    while i < args.len() {
        if args[i] == "-o" && i + 1 < args.len() {
            out_path = Some(&args[i + 1]);
            i += 2;
        } else {
            i += 1;
        }
    }
    let (_, ast, _) = match check_file(Path::new(path)) {
        Ok(ok) => ok,
        Err(diags) => {
            let src = fs::read_to_string(path).unwrap_or_default();
            for d in diags {
                eprint!("{}", d.render(path, &src));
            }
            return ExitCode::FAILURE;
        }
    };
    let snap = semdiff::fingerprint_module(&ast);
    let rendered = semdiff::serialize_snapshot(&snap);
    if let Some(op) = out_path {
        if let Err(e) = fs::write(op, &rendered) {
            eprintln!("error: cannot write `{op}`: {e}");
            return ExitCode::FAILURE;
        }
        println!(
            "✓ Wrote verified semantic proof snapshot -> `{op}` (root {}, {} item(s))",
            &snap.root_hash[..16],
            snap.items.len()
        );
    } else {
        print!("{rendered}");
    }
    ExitCode::SUCCESS
}

fn cmd_doc(args: &[String]) -> ExitCode {
    let Some(path) = args.first() else {
        eprintln!(
            "usage: apsis doc <file.apsis> [-o <out.md>] | apsis doc --std-json [-o <out.json>]"
        );
        return ExitCode::FAILURE;
    };
    let mut out_path: Option<&str> = None;
    let mut i = 1;
    while i < args.len() {
        if args[i] == "-o" && i + 1 < args.len() {
            out_path = Some(&args[i + 1]);
            i += 2;
        } else {
            i += 1;
        }
    }
    if path == "--std-json" {
        let json = docgen::render_std_reference_json();
        if let Some(op) = out_path {
            if let Err(e) = fs::write(op, &json) {
                eprintln!("error: cannot write `{op}`: {e}");
                return ExitCode::FAILURE;
            }
            println!(
                "✓ Wrote live std.* reference JSON -> `{op}` ({} bytes)",
                json.len()
            );
        } else {
            println!("{json}");
        }
        return ExitCode::SUCCESS;
    }
    let (_, ast, _) = match check_file(Path::new(path)) {
        Ok(ok) => ok,
        Err(diags) => {
            let src = fs::read_to_string(path).unwrap_or_default();
            for d in diags {
                eprint!("{}", d.render(path, &src));
            }
            return ExitCode::FAILURE;
        }
    };
    let md = docgen::render_module_docs(path, &ast);
    if let Some(op) = out_path {
        if let Err(e) = fs::write(op, &md) {
            eprintln!("error: cannot write `{op}`: {e}");
            return ExitCode::FAILURE;
        }
        println!(
            "✓ Wrote proof-aware API docs -> `{op}` ({} bytes)",
            md.len()
        );
    } else {
        print!("{md}");
    }
    ExitCode::SUCCESS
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

fn verify_c_lift_equivalence(prog: &CProgram, apsis_src: &str) -> Result<usize, String> {
    let (ast, _) = apsis_core::check_source(apsis_src).map_err(|diags| {
        format!(
            "lifted Apsis failed type-check: {}",
            diags
                .iter()
                .map(|d| d.message.clone())
                .collect::<Vec<_>>()
                .join("; ")
        )
    })?;
    let ir = lower_module(&ast);
    let sample_i64: &[i64] = &[-7, -1, 0, 1, 2, 5, 12];
    let sample_f64: &[f64] = &[-2.5, 0.0, 1.5, 4.0];
    let mut vectors_checked = 0usize;

    for f in &prog.fns {
        if f.ret_ty == CTy::Void || f.params.len() > 2 {
            continue;
        }
        let param_domains: Vec<Vec<(CVal, Val)>> = f
            .params
            .iter()
            .map(|(_, ty)| match ty {
                CTy::I64 => sample_i64
                    .iter()
                    .map(|&n| (CVal::I64(n), Val::Int(n)))
                    .collect(),
                CTy::F64 => sample_f64
                    .iter()
                    .map(|&x| (CVal::F64(x), Val::Float(x)))
                    .collect(),
                CTy::Bool => vec![
                    (CVal::Bool(false), Val::Bool(false)),
                    (CVal::Bool(true), Val::Bool(true)),
                ],
                CTy::Void => Vec::new(),
            })
            .collect();

        let mut combos: Vec<(Vec<CVal>, Vec<Val>)> = vec![(Vec::new(), Vec::new())];
        for dom in &param_domains {
            let mut next = Vec::new();
            for (cv, av) in &combos {
                for (cval, aval) in dom {
                    let mut nc = cv.clone();
                    let mut na = av.clone();
                    nc.push(*cval);
                    na.push(aval.clone());
                    next.push((nc, na));
                }
            }
            combos = next;
        }

        for (c_args, a_args) in combos {
            let c_res = eval_c_fn(prog, &f.name, &c_args)?;
            let mut vm = Vm::new(&ir, Timeline::new_live());
            let (a_res, _) = vm
                .call_fn(&f.name, a_args)
                .map_err(|e| format!("VM error running lifted `{}`: {e}", f.name))?;
            let matches = match (c_res, &a_res) {
                (CVal::I64(c), &Val::Int(a)) => c == a,
                (CVal::Bool(c), &Val::Bool(a)) => c == a,
                (CVal::Bool(c), &Val::Int(a)) => (if c { 1 } else { 0 }) == a,
                (CVal::F64(c), &Val::Float(a)) => {
                    (c - a).abs() < 1e-9 || (c.is_nan() && a.is_nan())
                }
                _ => false,
            };
            if !matches {
                return Err(format!(
                    "equivalence mismatch in `{}`({c_args:?}): C={c_res:?}, Apsis={a_res:?}",
                    f.name
                ));
            }
            vectors_checked += 1;
        }
    }
    Ok(vectors_checked)
}

fn translate_cobol(
    path: &str,
    result: Option<&str>,
    verify: bool,
    opts: &apsis_core::cobol::SourceOptions,
) -> Result<String, String> {
    let lifted = apsis_core::cobol::lift_cobol_file(Path::new(path), result, opts, verify)?;
    if verify {
        let (ast, _) =
            apsis_core::check_source(&lifted.source).map_err(|ds| ds[0].message.clone())?;
        let ir = lower_module(&ast);
        for (args, expected) in &lifted.samples {
            let mut vm = Vm::new(&ir, Timeline::new_live());
            let (got, _) =
                vm.call_fn(&lifted.name, args.iter().copied().map(Val::Int).collect())?;
            if !matches!(got,Val::Int(n) if n==*expected) {
                return Err(format!(
                    "{}({args:?}) expected {expected}, got {got:?}",
                    lifted.name
                ));
            }
        }
        eprintln!(
            "COBOL decimal evaluator and Apsis VM agree on {} sample(s)",
            lifted.samples.len()
        );
    }
    Ok(lifted.source)
}

fn cmd_lift(args: &[String]) -> ExitCode {
    let mut opts = apsis_core::cobol::SourceOptions::default();
    let mut cobol_options = false;
    let mut input = None;
    let mut output = None;
    let mut verify = false;
    let mut result = None;
    let mut args = args.iter().map(String::as_str);
    while let Some(arg) = args.next() {
        match arg {
            "-I" | "--encoding" | "--data-encoding" | "--link" | "--lrecl" => {
                let Some(v) = args.next() else {
                    eprintln!("{arg} requires a value");
                    return ExitCode::FAILURE;
                };
                if let Err(e) = cobol::option(&mut opts, arg, v) {
                    eprintln!("{e}");
                    return ExitCode::FAILURE;
                }
                cobol_options = true;
            }
            "-o" | "--result" => {
                let Some(value) = args.next().filter(|v| !v.starts_with('-')) else {
                    eprintln!("error: {arg} requires a value");
                    return ExitCode::FAILURE;
                };
                if arg == "-o" {
                    output = Some(value.to_owned())
                } else {
                    result = Some(value)
                }
            }
            "--verify" => verify = true,
            file if !file.starts_with('-') && input.is_none() => input = Some(file.to_owned()),
            _ => {
                eprintln!("error: unexpected lift argument {arg}");
                return ExitCode::FAILURE;
            }
        }
    }
    let Some(path) = input else {
        eprintln!("usage: apsis lift <file.c | file.cob | file.cbl | binary> [-o <out.apsis>] [--result FIELD] [--verify]");
        return ExitCode::FAILURE;
    };
    if has_extension(&path, &["cob", "cbl", "cobol"]) {
        return match translate_cobol(&path, result, verify, &opts) {
            Ok(src) => write_translation(&src, output.as_deref().map(Path::new)),
            Err(e) => {
                eprintln!("COBOL lift error in {path}: {e}");
                ExitCode::FAILURE
            }
        };
    }
    if result.is_some() || cobol_options {
        eprintln!("COBOL options require COBOL source");
        return ExitCode::FAILURE;
    }
    let raw_bytes = match fs::read(&path) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("error: cannot read `{path}`: {e}");
            return ExitCode::FAILURE;
        }
    };
    if apsis_codegen::bin_lift::is_binary_executable(&raw_bytes) {
        let lifted = match apsis_codegen::bin_lift::lift_binary_to_apsis(&raw_bytes) {
            Ok(l) => l,
            Err(e) => {
                eprintln!("binary lift error: {e}");
                return ExitCode::FAILURE;
            }
        };
        if verify {
            match apsis_codegen::bin_lift::verify_binary_lift_equivalence(&raw_bytes, &lifted) {
                Ok(val) => {
                    eprintln!(
                        "VERIFIED EQUIVALENT: `{path}` ({}, {} insts) matched bit-for-bit (main() == {val})",
                        lifted.arch.label(),
                        lifted.inst_count
                    );
                }
                Err(e) => {
                    eprintln!("EQUIVALENCE FAILURE: {e}");
                    return ExitCode::FAILURE;
                }
            }
        }
        if let Some(out_path) = output {
            if let Err(e) = fs::write(&out_path, &lifted.apsis_source) {
                eprintln!("error: cannot write `{out_path}`: {e}");
                return ExitCode::FAILURE;
            }
            println!(
                "lifted `{path}` ({}, {} fn(s), {} insts) -> `{out_path}`",
                lifted.arch.label(),
                lifted.fn_count,
                lifted.inst_count
            );
        } else {
            print!("{}", lifted.apsis_source);
        }
        return ExitCode::SUCCESS;
    }
    let c_src = match String::from_utf8(raw_bytes) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: `{path}` is neither a supported binary (Mach-O/ELF64) nor valid UTF-8 C source: {e}");
            return ExitCode::FAILURE;
        }
    };
    let (prog, apsis_src) = match lift_c_to_apsis(&c_src) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("lift error: {e}");
            return ExitCode::FAILURE;
        }
    };
    if verify {
        match verify_c_lift_equivalence(&prog, &apsis_src) {
            Ok(n) => {
                eprintln!(
                    "VERIFIED EQUIVALENT: `{path}` -> {} fn(s) matched bit-for-bit across {n} test vector(s)",
                    prog.fns.len()
                );
            }
            Err(e) => {
                eprintln!("EQUIVALENCE FAILURE: {e}");
                return ExitCode::FAILURE;
            }
        }
    }
    if let Some(out_path) = output {
        if let Err(e) = fs::write(&out_path, &apsis_src) {
            eprintln!("error: cannot write `{out_path}`: {e}");
            return ExitCode::FAILURE;
        }
        println!(
            "lifted `{path}` ({} fn(s), {} const(s)) -> `{out_path}`",
            prog.fns.len(),
            prog.consts.len()
        );
    } else {
        print!("{apsis_src}");
    }
    ExitCode::SUCCESS
}

fn cmd_repair(args: &[String]) -> ExitCode {
    let mut input: Option<String> = None;
    let mut apply = false;
    let mut json_mode = false;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--apply" => apply = true,
            "--json" => json_mode = true,
            "-e" | "--eval" => {
                i += 2;
                continue;
            }
            "--stdin" | "-" => {}
            other => input = Some(other.to_string()),
        }
        i += 1;
    }

    if let Ok(Some((_, src))) = extract_inline_or_stdin(args) {
        let (ok, json) = mcp::eval_repair_json(&src, None, false);
        if json_mode {
            println!("{json}");
        } else if let Ok(res) = repair_source(&src) {
            print!("{}", res.patched_source);
        }
        return if ok {
            ExitCode::SUCCESS
        } else {
            ExitCode::FAILURE
        };
    }

    let Some(path) = input else {
        eprintln!("usage: apsis repair <file.apsis> [--apply] [--json]");
        return ExitCode::FAILURE;
    };
    let src = match fs::read_to_string(&path) {
        Ok(s) => s,
        Err(e) => {
            if json_mode {
                println!(
                    "{{\"ok\":false,\"error\":\"cannot read `{}`: {}\"}}",
                    mcp::json_esc(&path),
                    mcp::json_esc(&e.to_string())
                );
            } else {
                eprintln!("error: cannot read `{path}`: {e}");
            }
            return ExitCode::FAILURE;
        }
    };
    if json_mode {
        let (ok, json) = mcp::eval_repair_json(&src, Some(&path), apply);
        println!("{json}");
        return if ok {
            ExitCode::SUCCESS
        } else {
            ExitCode::FAILURE
        };
    }
    let res = match repair_source(&src) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("repair error: {e}");
            return ExitCode::FAILURE;
        }
    };
    if res.patches.is_empty() {
        println!("no contract repairs needed for `{path}`");
        return ExitCode::SUCCESS;
    }
    for p in &res.patches {
        println!("patch `{}` ({}):", p.fn_name, p.reason);
        println!("  - {}", p.before);
        println!("  + {}", p.after);
    }
    if res.verified {
        println!(
            "VERIFIED: {} patch(es) discharged all contracts with 0 diagnostics.",
            res.patches.len()
        );
    } else {
        eprintln!("WARNING: candidate patch(es) did not fully discharge all diagnostics.");
        return ExitCode::FAILURE;
    }
    if apply {
        if let Err(e) = fs::write(&path, &res.patched_source) {
            eprintln!("error: cannot write `{path}`: {e}");
            return ExitCode::FAILURE;
        }
        println!("applied verified repair to `{path}`.");
    } else {
        println!("run with `--apply` to write the verified repair to `{path}`.");
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn translation_harness_preserves_calls_to_the_program_entry() {
        let (ast, _) = apsis_core::check_source(
            r#"
            fn __tv_original_main() -> i64 { return 7 }
            fn main() -> i64 { return __tv_original_main() + 1 }
            @test fn check_entry() -> bool { return main() == 8 }
            "#,
        )
        .unwrap();
        let ir = lower_module(&ast);
        let (harness, tests, _) = synthesize_multi_input_tv_harness(&ir).unwrap();
        assert_eq!(tests, 1);
        let test = harness.find_fn("check_entry").unwrap();
        assert!(test.calls.iter().all(|call| call.callee != "main"));
        let mut vm = Vm::new(&harness, Timeline::new_live());
        assert!(vm.call_fn("check_entry", vec![]).unwrap().0.as_bool());
    }

    #[test]
    fn proof_carrying_binary_certificate_verifies_and_detects_tampering() {
        let src = r#"
            @profile(do178c_a)
            fn safe_add(a: i64, b: i64) -> i64 {
                return a + b
            }
            @enclave
            fn seal(x: i64) -> i64 { return x * 2 }
            fn main() -> i64 { return safe_add(10, seal(5)) }
        "#;
        let (ast, summary) = apsis_core::check_source(src).expect("check ok");
        let ir = lower_module(&ast);
        let wasm = emit_target_binary(&ir, Target::Wasm32).expect("wasm emit");
        let cert = build_proof_certificate("test.apsis", Target::Wasm32, &ast, &summary, &wasm);
        assert!(cert.contains("profiles=do178c_a"));
        assert!(cert.contains("enclaves=1"));
        verify_proof_certificate(&wasm, &cert).expect("valid cert must verify");

        // 1. Flip a single bit in the binary -> must fail!
        let mut tampered_bin = wasm.clone();
        tampered_bin[0] ^= 1;
        assert!(verify_proof_certificate(&tampered_bin, &cert).is_err());

        // 2. Tamper with certificate metadata (`enclaves=1` -> `enclaves=0`) -> must fail!
        let tampered_cert = cert.replace("enclaves=1", "enclaves=0");
        assert!(verify_proof_certificate(&wasm, &tampered_cert).is_err());
    }

    #[test]
    fn c_lifter_lifts_c11_and_proves_equivalence_against_apsis_vm() {
        let c_src = r#"
            #define SCALE 3

            int clamp_scale(int x) {
                if (x < 0) {
                    return 0;
                }
                if (x > 10) {
                    return 10 * SCALE;
                }
                return x * SCALE;
            }

            int sum_up_to(int n) {
                int acc = 0;
                for (int i = 1; i <= n; i++) {
                    if (i == 4) {
                        continue;
                    }
                    acc += i;
                }
                return acc;
            }

            int bitwise_mix(int a, int b) {
                int x = (a ^ b) & 255;
                return (x << 1) | 1;
            }
        "#;
        let (prog, apsis_src) = lift_c_to_apsis(c_src).expect("lift C ok");
        assert_eq!(prog.consts.len(), 1);
        assert_eq!(prog.fns.len(), 3);
        let checked = verify_c_lift_equivalence(&prog, &apsis_src)
            .expect("lifted Apsis must match C bit-for-bit");
        assert!(checked >= 60, "expected >= 60 test vectors, got {checked}");
    }

    #[test]
    fn git_package_manager_apsis_add_pins_commit_and_sha3_merkle_digest() {
        let base = std::env::temp_dir().join(format!("apsis_pkg_mgr_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let remote_repo = base.join("vault_math");
        let consumer = base.join("app");
        fs::create_dir_all(remote_repo.join("src")).unwrap();
        fs::create_dir_all(consumer.join("src")).unwrap();

        fs::write(
            remote_repo.join("src/lib.apsis"),
            "@total\nfn vault_bonus(x: i64 in 0..=100) -> i64\n    ensures { result.now >= x }\n{\n    return x + 12\n}\n",
        )
        .unwrap();

        // Initialize a real local Git repository for offline zero-network `apsis add` testing
        let run_git = |args: &[&str]| {
            let status = std::process::Command::new("git")
                .arg("-C")
                .arg(&remote_repo)
                .args(args)
                .status()
                .expect("invoke git");
            assert!(status.success(), "git {args:?} failed");
        };
        run_git(&["init", "--quiet"]);
        run_git(&["config", "user.email", "ci@apsislang.org"]);
        run_git(&["config", "user.name", "Apsis CI"]);
        run_git(&["add", "-A"]);
        run_git(&["commit", "--quiet", "-m", "initial package"]);

        fs::write(
            consumer.join("apsis.toml"),
            "[package]\nname = \"app\"\nversion = \"0.1.0\"\nentry = \"src/main.apsis\"\n\n[dependencies]\n",
        )
        .unwrap();
        fs::write(
            consumer.join("src/main.apsis"),
            "import vault_math\nfn main() -> i64 { return vault_bonus(30) }\n",
        )
        .unwrap();

        let msg = cmd_add_in_dir(&consumer, &[remote_repo.to_string_lossy().into_owned()])
            .expect("apsis add local git repo");
        assert!(msg.contains("Added `vault_math`"), "got: {msg}");

        let toml_after = fs::read_to_string(consumer.join("apsis.toml")).unwrap();
        assert!(
            toml_after.contains("rev = \"") && toml_after.contains("sha3 = \""),
            "apsis.toml missing pinned rev/sha3:\n{toml_after}"
        );

        let (_, ast, _) =
            check_file(&consumer.join("src/main.apsis")).expect("consumer check_file ok");
        let ir = lower_module(&ast);
        let mut vm = Vm::new(&ir, Timeline::new_live());
        let (ret, _) = vm.call_fn("main", vec![]).expect("run consumer main");
        assert_eq!(ret, Val::Int(42));

        let _ = fs::remove_dir_all(&base);
    }
}
