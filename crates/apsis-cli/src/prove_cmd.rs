//! `apsis prove`, `apsis model`, and `apsis impact` CLI front-ends:
//! 1. `apsis prove`: Sound deductive verification with kernel-checked `.apc` proof certificates,
//!    content-addressed closure hashes (`ca:...`), and DO-178C / EN-50128 / IEC-62304 / ISO-26262 /
//!    ECSS / NASA / EFT certification matrices.
//! 2. `apsis model`: Exhaustive bounded concurrent retry & interleaving model checker (catching
//!    races when another service retries a payment or a lease expires while Attempt #1 is mid-flight).
//! 3. `apsis impact`: Cross-service PR blast-radius, Liskov contract subtyping & rolling-deploy
//!    version-skew verifier across multi-service fleets.

use apsis_core::prove::impact::{analyze_fleet_impact, build_service_unit, ServiceUnit, SkewClass};
use apsis_core::prove::model::{check_protocol_models, ModelOptions};
use apsis_core::prove::{self, ProveOptions, Status};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

const PROVE_USAGE: &str = "usage: apsis prove <file.apsis | -e CODE> [options]
  --json                 machine-readable report
  --sarif <out.sarif>    write SARIF 2.1.0 (CI code scanning)
  --cert <out.apc>       write the proof certificate (independently checkable)
  --replay <in.apc>      check the certificate still matches this source, then re-check it
  --check-cert <in.apc>  only run the independent proof kernel on a certificate
  --compliance           print DO-178C / EN-50128 / IEC-62304 / ISO-26262 / EFT traceability & content-addressed hash matrix
  --assumptions          list every trusted assumption the proofs rely on
  --strict               fail unless EVERY function is fully proved
  --fn <name>            only analyse one function
  --cache <dir>          proof cache directory (default: .apsis-proof)  | --no-cache
  --steps <N>            deterministic search budget per check (default 4000)
  --threads <N>          parallel proving threads (default: all cores)
  -v, --verbose          show proved checks too";

const MODEL_USAGE: &str = "usage: apsis model <file.apsis | -e CODE> [options]
  --actors <N>           concurrent callers / in-flight retry attempts (default: 2)
  --faults <F>           max asynchronous @fault events e.g. lease expiry / pause (default: 2)
  --depth <D>            max interleaved schedule depth (default: 32)
  --states <S>           max distinct states to explore (default: 25000)
  --json                 machine-readable state-space & counterexample trace report";

const IMPACT_USAGE: &str = "usage: apsis impact <base_file_or_dir> <head_file_or_dir> [options]
  --fleet <dir>          directory of untouched sibling services to include in blast-radius analysis
  --mermaid              print Mermaid cross-service blast-radius dependency graph
  --json                 machine-readable cross-service skew & rollout wave report";

pub fn cmd_prove(args: &[String]) -> ExitCode {
    let mut json = false;
    let mut sarif: Option<PathBuf> = None;
    let mut cert: Option<PathBuf> = None;
    let mut replay: Option<PathBuf> = None;
    let mut check_only: Option<PathBuf> = None;
    let mut show_assumptions = false;
    let mut show_compliance = false;
    let mut strict = false;
    let mut verbose = false;
    let mut opts = ProveOptions {
        cache_dir: Some(PathBuf::from(".apsis-proof")),
        ..ProveOptions::default()
    };
    let mut path: Option<PathBuf> = None;
    let mut inline: Option<String> = None;
    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        let val = args.get(i + 1).cloned();
        match a {
            "--json" => json = true,
            "--sarif" => {
                sarif = val.map(PathBuf::from);
                i += 1;
            }
            "--cert" => {
                cert = val.map(PathBuf::from);
                i += 1;
            }
            "--replay" => {
                replay = val.map(PathBuf::from);
                i += 1;
            }
            "--check-cert" => {
                check_only = val.map(PathBuf::from);
                i += 1;
            }
            "--compliance" => show_compliance = true,
            "--assumptions" => show_assumptions = true,
            "--strict" => strict = true,
            "-v" | "--verbose" => verbose = true,
            "--fn" => {
                opts.only = val;
                i += 1;
            }
            "--cache" => {
                opts.cache_dir = val.map(PathBuf::from);
                i += 1;
            }
            "--no-cache" => opts.cache_dir = None,
            "--steps" => {
                if let Some(n) = val.and_then(|v| v.parse().ok()) {
                    opts.limits.max_nodes = n;
                }
                i += 1;
            }
            "--threads" => {
                if let Some(n) = val.and_then(|v| v.parse().ok()) {
                    opts.threads = n;
                }
                i += 1;
            }
            "-e" | "--eval" => {
                inline = val;
                i += 1;
            }
            "-h" | "--help" => {
                println!("{PROVE_USAGE}");
                return ExitCode::SUCCESS;
            }
            other => path = Some(PathBuf::from(other)),
        }
        i += 1;
    }

    if let Some(c) = check_only {
        let Ok(src) = fs::read_to_string(&c) else {
            eprintln!("error: cannot read `{}`", c.display());
            return ExitCode::FAILURE;
        };
        let t0 = Instant::now();
        return match prove::kernel::check_certificate(&src) {
            Ok(r) => {
                println!(
                    "  \x1b[32m✓\x1b[0m proof kernel accepted `{}`: {} proof(s) re-checked, {} open obligation(s), in {:.2} ms",
                    c.display(),
                    r.proved_checked,
                    r.open,
                    t0.elapsed().as_secs_f64() * 1000.0
                );
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!(
                    "  \x1b[31m✗\x1b[0m proof kernel REJECTED `{}`: {e}",
                    c.display()
                );
                ExitCode::FAILURE
            }
        };
    }

    if inline.is_some() {
        opts.cache_dir = None;
    }
    let (label, src, module) = match (&inline, &path) {
        (Some(code), _) => match apsis_core::check_source_for_proof(code) {
            Ok(m) => ("<inline>".to_string(), code.clone(), m),
            Err(diags) => {
                for d in diags {
                    eprint!("{}", d.render("<inline>", code));
                }
                return ExitCode::FAILURE;
            }
        },
        (None, Some(p)) => match apsis_core::check_file_for_proof(p) {
            Ok((src, m)) => (p.display().to_string(), src, m),
            Err(diags) => {
                let src = fs::read_to_string(p).unwrap_or_default();
                for d in diags {
                    eprint!("{}", d.render(&p.display().to_string(), &src));
                }
                return ExitCode::FAILURE;
            }
        },
        _ => {
            eprintln!("{PROVE_USAGE}");
            return ExitCode::FAILURE;
        }
    };

    let focus = prove::local_fn_names(&src);
    if !focus.is_empty() {
        opts.focus = Some(focus);
    }
    let t0 = Instant::now();
    let report = prove::prove_module(&module, &opts);
    let elapsed = t0.elapsed().as_secs_f64() * 1000.0;

    if let Some(r) = &replay {
        let Ok(c) = fs::read_to_string(r) else {
            eprintln!("error: cannot read `{}`", r.display());
            return ExitCode::FAILURE;
        };
        match prove::replay_matches(&report, &c)
            .and_then(|n| prove::kernel::check_certificate(&c).map(|k| (n, k)))
        {
            Ok((n, k)) => {
                if !json {
                    println!(
                        "  \x1b[32m✓\x1b[0m replay: `{}` matches all {n} obligation(s) of `{label}`; kernel re-checked {} proof(s)",
                        r.display(),
                        k.proved_checked
                    );
                }
            }
            Err(e) => {
                eprintln!("  \x1b[31m✗\x1b[0m replay failed: {e}");
                return ExitCode::FAILURE;
            }
        }
    }
    if let Some(c) = &cert {
        if let Err(e) = fs::write(c, report.certificate(&label)) {
            eprintln!("error: cannot write certificate: {e}");
            return ExitCode::FAILURE;
        }
    }
    if let Some(s) = &sarif {
        if let Err(e) = fs::write(s, report.to_sarif(&label)) {
            eprintln!("error: cannot write SARIF: {e}");
            return ExitCode::FAILURE;
        }
    }

    let ok = if strict {
        report.all_proved()
    } else {
        report.verified_ok() && !has_refuted(&report)
    };
    if json {
        println!("{}", report.to_json(&label));
        return if ok {
            ExitCode::SUCCESS
        } else {
            ExitCode::FAILURE
        };
    }
    print_human(
        &report,
        &label,
        &src,
        verbose,
        show_assumptions,
        show_compliance,
    );
    let (total, proved, _, _, _) = report.totals();
    let fully = report.fns.iter().filter(|f| f.fully_proved()).count();
    println!(
        "\n  {} {}/{} checks proved, {}/{} functions fully proved in {:.1} ms ({} cached){}{}",
        if report.all_proved() {
            "\x1b[32m✓\x1b[0m"
        } else {
            "\x1b[33m●\x1b[0m"
        },
        proved,
        total,
        fully,
        report.fns.len(),
        elapsed,
        report.cache_hits,
        cert.as_ref()
            .map(|c| format!(" — certificate: {}", c.display()))
            .unwrap_or_default(),
        if report.all_proved() {
            " — every proof kernel-checked"
        } else {
            ""
        }
    );
    if ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

pub fn cmd_model(args: &[String]) -> ExitCode {
    let mut opts = ModelOptions::default();
    let mut json = false;
    let mut path: Option<PathBuf> = None;
    let mut inline: Option<String> = None;
    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        let val = args.get(i + 1).cloned();
        match a {
            "--json" => json = true,
            "--actors" => {
                if let Some(n) = val.and_then(|v| v.parse().ok()) {
                    opts.actors = n;
                }
                i += 1;
            }
            "--faults" => {
                if let Some(n) = val.and_then(|v| v.parse().ok()) {
                    opts.max_faults = n;
                }
                i += 1;
            }
            "--depth" => {
                if let Some(n) = val.and_then(|v| v.parse().ok()) {
                    opts.max_depth = n;
                }
                i += 1;
            }
            "--states" => {
                if let Some(n) = val.and_then(|v| v.parse().ok()) {
                    opts.max_states = n;
                }
                i += 1;
            }
            "--state" => {
                opts.state_filter = val;
                i += 1;
            }
            "-e" | "--eval" => {
                inline = val;
                i += 1;
            }
            "-h" | "--help" => {
                println!("{MODEL_USAGE}");
                return ExitCode::SUCCESS;
            }
            other => path = Some(PathBuf::from(other)),
        }
        i += 1;
    }

    let (label, module) = match (&inline, &path) {
        (Some(code), _) => match apsis_core::check_source_for_proof(code) {
            Ok(m) => ("<inline>".to_string(), m),
            Err(diags) => {
                for d in diags {
                    eprint!("{}", d.render("<inline>", code));
                }
                return ExitCode::FAILURE;
            }
        },
        (None, Some(p)) => match apsis_core::check_file_for_proof(p) {
            Ok((_, m)) => (p.display().to_string(), m),
            Err(diags) => {
                let src = fs::read_to_string(p).unwrap_or_default();
                for d in diags {
                    eprint!("{}", d.render(&p.display().to_string(), &src));
                }
                return ExitCode::FAILURE;
            }
        },
        _ => {
            eprintln!("{MODEL_USAGE}");
            return ExitCode::FAILURE;
        }
    };

    let t0 = Instant::now();
    let reps = check_protocol_models(&module, &opts);
    let elapsed = t0.elapsed().as_secs_f64() * 1000.0;

    if json {
        if reps.len() <= 1 {
            let single = reps.into_iter().next().unwrap_or_default();
            println!("{}", single.to_json(&label));
            return if single.passed() {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            };
        }
        let all_ok = reps.iter().all(|r| r.passed());
        let items: Vec<String> = reps.iter().map(|r| r.to_json(&label)).collect();
        println!(
            "{{\"file\":\"{}\",\"passed\":{all_ok},\"models\":[{}]}}",
            crate::mcp::json_esc(&label),
            items.join(",")
        );
        return if all_ok {
            ExitCode::SUCCESS
        } else {
            ExitCode::FAILURE
        };
    }

    if reps.is_empty() || reps.iter().all(|r| r.state_type.is_empty()) {
        eprintln!("error: no protocol state struct found in `{label}` (annotate `@protocol_state` or define `@step` functions taking `inout s: State`)");
        return ExitCode::FAILURE;
    }

    println!(
        "\x1b[1mapsis model\x1b[0m — concurrent in-flight retry & interleaving verification of `{label}` ({} protocol model(s))",
        reps.len()
    );
    let mut all_passed = true;
    for rep in &reps {
        println!(
            "\n  \x1b[1m[{}]\x1b[0m concurrent actors/retries: {} | fault budget: {} | phases: [{}]",
            rep.state_type,
            rep.actors,
            rep.max_faults,
            rep.phases.join(" -> ")
        );
        if !rep.fault_actions.is_empty() {
            println!(
                "    async faults/replays: [{}]",
                rep.fault_actions.join(", ")
            );
        }
        println!(
            "    invariants:           [{}]",
            rep.invariants_checked.join(", ")
        );

        if let Some(v) = &rep.violation {
            all_passed = false;
            println!(
                "    \x1b[31m✗ CONCURRENT SCHEDULE VIOLATION\x1b[0m ({}) at line {}: `{}` failed!",
                v.kind, v.span.line, v.property
            );
            println!(
                "    Shortest interleaved counterexample trace ({} step(s), explored {} states):",
                v.trace.len().saturating_sub(1),
                rep.explored_states
            );
            for (k, st) in v.trace.iter().enumerate() {
                let who = match st.actor {
                    Some(1) => "actor#1 (attempt 1)".to_string(),
                    Some(a) => format!("actor#{a} (retry #{})", a - 1),
                    None => "system             ".to_string(),
                };
                let tok = st
                    .token_out
                    .map(|t| format!(" [token={t}]"))
                    .unwrap_or_default();
                let race = if st.concurrent_inflight {
                    "  \x1b[33m⚡ concurrent retry while prior attempt still in-flight!\x1b[0m"
                } else {
                    ""
                };
                println!(
                    "      [{k:>2}] {who} :: {:<22}{tok} -> {}{race}",
                    st.action, st.state_summary
                );
            }
        } else {
            println!(
                "    \x1b[32m✓\x1b[0m 0 invariant violations across {} reachable interleaved states ({} transitions, {} quiescent, max depth {}) [{}]",
                rep.explored_states,
                rep.explored_transitions,
                rep.quiescent_states,
                rep.max_depth_reached,
                rep.state_space_hash
            );
        }
    }
    println!("\n  Total model-check time: {:.2} ms", elapsed);
    if all_passed {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

pub fn cmd_impact(args: &[String]) -> ExitCode {
    let mut fleet_dir: Option<PathBuf> = None;
    let mut show_mermaid = false;
    let mut json = false;
    let mut positional: Vec<PathBuf> = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--fleet" => {
                fleet_dir = args.get(i + 1).map(PathBuf::from);
                i += 1;
            }
            "--mermaid" => show_mermaid = true,
            "--json" => json = true,
            "-h" | "--help" => {
                println!("{IMPACT_USAGE}");
                return ExitCode::SUCCESS;
            }
            other => positional.push(PathBuf::from(other)),
        }
        i += 1;
    }

    if positional.len() < 2 {
        eprintln!("{IMPACT_USAGE}");
        return ExitCode::FAILURE;
    }
    let base_units = match load_service_units(&positional[0]) {
        Ok(u) => u,
        Err(e) => {
            eprintln!("error loading base `{}`: {e}", positional[0].display());
            return ExitCode::FAILURE;
        }
    };
    let mut head_units = match load_service_units(&positional[1]) {
        Ok(u) => u,
        Err(e) => {
            eprintln!("error loading head `{}`: {e}", positional[1].display());
            return ExitCode::FAILURE;
        }
    };
    let mut full_base = base_units;
    if let Some(fd) = &fleet_dir {
        let fleet = match load_service_units(fd) {
            Ok(u) => u,
            Err(e) => {
                eprintln!("error loading fleet `{}`: {e}", fd.display());
                return ExitCode::FAILURE;
            }
        };
        for u in fleet {
            if !full_base.iter().any(|x| x.name == u.name) {
                full_base.push(u.clone());
            }
            if !head_units.iter().any(|x| x.name == u.name) {
                head_units.push(u);
            }
        }
    }

    let t0 = Instant::now();
    let rep = analyze_fleet_impact(&full_base, &head_units);
    let elapsed = t0.elapsed().as_secs_f64() * 1000.0;

    if json {
        println!("{}", rep.to_json());
        return if rep.safe_for_independent_rollout() {
            ExitCode::SUCCESS
        } else {
            ExitCode::FAILURE
        };
    }

    println!(
        "\x1b[1mapsis impact\x1b[0m — cross-service PR blast-radius & rolling-deploy skew analysis ({} service(s), {:.2} ms)",
        rep.total_services, elapsed
    );
    println!(
        "  PR touched:                [{}]",
        rep.touched_services.join(", ")
    );
    println!(
        "  Untouched direct blast:    [{}]",
        if rep.directly_impacted_untouched.is_empty() {
            "none".into()
        } else {
            rep.directly_impacted_untouched.join(", ")
        }
    );
    println!(
        "  Untouched transitive:      [{}]",
        if rep.transitively_impacted_untouched.is_empty() {
            "none".into()
        } else {
            rep.transitively_impacted_untouched.join(", ")
        }
    );

    println!("\n  Boundary & Rolling-Deploy Skew Findings:");
    for f in &rep.findings {
        let badge = match f.classification {
            SkewClass::SafeInternal => "\x1b[32mSAFE_INTERNAL\x1b[0m",
            SkewClass::ProvedCompatible => "\x1b[32mPROVED_COMPATIBLE\x1b[0m",
            SkewClass::RollingSkewOrderRequired => "\x1b[33mROLLING_SKEW_HAZARD\x1b[0m",
            SkewClass::BreakingSkew => "\x1b[31mBREAKING_BLAST_RADIUS\x1b[0m",
        };
        println!(
            "    • [{badge}] {}::{} ({}) — {}",
            f.service, f.item_name, f.item_kind, f.detail
        );
        if let Some(cex) = &f.counterexample {
            let kv: Vec<String> = cex.iter().map(|(k, v)| format!("{k} = {v}")).collect();
            println!(
                "        = breaking rolling-deploy payload counterexample: {}",
                kv.join(", ")
            );
        }
        if !f.affected_services.is_empty() {
            println!(
                "        = impacts untouched service(s): {}",
                f.affected_services.join(", ")
            );
        }
    }

    if !rep.rollout_waves.is_empty() {
        let waves: Vec<String> = rep
            .rollout_waves
            .iter()
            .enumerate()
            .map(|(idx, w)| format!("wave {}: [{}]", idx + 1, w.join(", ")))
            .collect();
        println!(
            "\n  Recommended Rolling-Deploy Order: {}",
            waves.join(" -> ")
        );
    }
    if rep.requires_staging_canary {
        println!(
            "  \x1b[33m⚠ Staging / dual-version rollout gate:\x1b[0m REQUIRED (PR alters cross-service wire schemas or contracts under mixed `v1 <-> v2` skew)"
        );
    } else {
        println!(
            "  \x1b[32m✓ Independent rolling deploy:\x1b[0m PROVED SAFE across mixed `v1 <-> v2` service versions"
        );
    }
    if show_mermaid {
        println!("\n```mermaid\n{}```", rep.mermaid_graph());
    }

    if rep.safe_for_independent_rollout() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

pub fn load_service_units(path: &Path) -> Result<Vec<ServiceUnit>, String> {
    if path.is_file() {
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("service");
        let src = fs::read_to_string(path)
            .map_err(|e| format!("cannot read `{}`: {e}", path.display()))?;
        let m = apsis_core::parse_source(&src).map_err(|d| d.message)?;
        return Ok(vec![build_service_unit(
            stem,
            &path.display().to_string(),
            m,
        )]);
    }
    let entries =
        fs::read_dir(path).map_err(|e| format!("cannot list `{}`: {e}", path.display()))?;
    let mut files: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("apsis"))
        .collect();
    files.sort();
    let mut out = Vec::with_capacity(files.len());
    for f in files {
        let stem = f.file_stem().and_then(|s| s.to_str()).unwrap_or("service");
        let src =
            fs::read_to_string(&f).map_err(|e| format!("cannot read `{}`: {e}", f.display()))?;
        let m = apsis_core::parse_source(&src)
            .map_err(|d| format!("{}: {}", f.display(), d.message))?;
        out.push(build_service_unit(stem, &f.display().to_string(), m));
    }
    Ok(out)
}

fn has_refuted(r: &prove::ProofReport) -> bool {
    r.fns.iter().any(|f| {
        !f.flow.violations.is_empty()
            || f.obligations
                .iter()
                .any(|o| matches!(o.status, Status::Counterexample { .. }))
    })
}

fn snippet(src: &str, line: usize, col: usize) -> String {
    match src.lines().nth(line.saturating_sub(1)) {
        Some(l) => format!(
            "     {:>3} | {}\n         | {}^",
            line,
            l,
            " ".repeat(col.saturating_sub(1))
        ),
        None => String::new(),
    }
}

fn print_human(
    r: &prove::ProofReport,
    label: &str,
    src: &str,
    verbose: bool,
    show_assumptions: bool,
    show_compliance: bool,
) {
    println!("\x1b[1mapsis prove\x1b[0m — sound deductive verification of `{label}`\n");
    println!("{}", r.summary_table());
    if show_compliance {
        println!("{}\n", r.compliance_matrix());
    }
    for f in &r.fns {
        let mark = if f.fully_proved() {
            "\x1b[32m✓\x1b[0m"
        } else if f
            .obligations
            .iter()
            .any(|o| matches!(o.status, Status::Counterexample { .. }))
            || !f.flow.violations.is_empty()
        {
            "\x1b[31m✗\x1b[0m"
        } else {
            "\x1b[33m●\x1b[0m"
        };
        let proved = f
            .obligations
            .iter()
            .filter(|o| matches!(o.status, Status::Proved))
            .count();
        let prof_badge = match (&f.profile, f.is_lemma) {
            (Some(p), _) => format!(" @profile({p})"),
            (None, true) => " @lemma".to_string(),
            (None, false) => String::new(),
        };
        println!(
            "  {mark} {}{}{}  ({proved}/{} checks{}) [{}]",
            f.name,
            if f.must_verify { " @verified" } else { "" },
            prof_badge,
            f.obligations.len(),
            if f.flow.declared {
                format!(
                    ", flow {}",
                    if f.flow.violations.is_empty() {
                        "ok"
                    } else {
                        "VIOLATED"
                    }
                )
            } else {
                String::new()
            },
            f.ca_hash
        );
        for o in &f.obligations {
            match &o.status {
                Status::Proved => {
                    if verbose {
                        println!(
                            "      \x1b[32mproved\x1b[0m  {}:{} {} — {}",
                            o.span.line,
                            o.span.col,
                            o.kind.label(),
                            o.desc
                        );
                    }
                }
                Status::Justified(reason) => {
                    println!(
                        "      \x1b[36mjustified\x1b[0m {}:{} {} — \"{reason}\"",
                        o.span.line,
                        o.span.col,
                        o.kind.label()
                    );
                }
                Status::Counterexample { model, definite } => {
                    let m: Vec<String> = model.iter().map(|(k, v)| format!("{k} = {v}")).collect();
                    println!(
                        "      \x1b[31merror[{}]\x1b[0m {}:{} {} might fail: {}",
                        o.kind.code(),
                        o.span.line,
                        o.span.col,
                        o.kind.label(),
                        o.desc
                    );
                    println!("{}", snippet(src, o.span.line, o.span.col));
                    println!(
                        "         = {}counterexample: {}",
                        if *definite { "" } else { "possible " },
                        if m.is_empty() {
                            "(any input)".to_string()
                        } else {
                            m.join(", ")
                        }
                    );
                }
                Status::Unknown(reason) => {
                    println!(
                        "      \x1b[33munproved[{}]\x1b[0m {}:{} {}: {} ({reason})",
                        o.kind.code(),
                        o.span.line,
                        o.span.col,
                        o.kind.label(),
                        o.desc
                    );
                }
            }
        }
        for v in &f.flow.violations {
            println!(
                "      \x1b[31merror[E0510]\x1b[0m information flow: `{}` depends on `{}`, which is not declared in @depends",
                v.output, v.input
            );
        }
        for (sp, w) in &f.unsupported {
            println!(
                "      \x1b[33mnot analysed[E0525]\x1b[0m line {}: {w}",
                sp.line
            );
        }
        if show_assumptions {
            for a in &f.assumptions {
                println!("      \x1b[35massumes\x1b[0m {a}");
            }
        }
    }
}
