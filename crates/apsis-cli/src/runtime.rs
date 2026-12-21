//! Stage-3 runtime subcommands: `apsis perceive`, `apsis shard`, `apsis daemon`.

use std::path::Path;
use std::process::ExitCode;
use std::time::Duration;

use apsis_core::check_file;
use apsis_rt::perceive::{capture, perceive_bindings, resolve_alias, SensorSource};
use apsis_rt::rdma::collective::LinkProfile;
use apsis_rt::rdma::{plan_shard, shard_specs, simulate_plan};

fn json_str(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

fn load_verified(path: &str) -> Result<apsis_core::ast::Module, String> {
    match check_file(Path::new(path)) {
        Ok((_, module, _)) => Ok(module),
        Err(diags) => {
            let src = std::fs::read_to_string(path).unwrap_or_default();
            let rendered: Vec<String> = diags.iter().map(|d| d.render(path, &src)).collect();
            Err(format!(
                "{path} failed verification:\n{}",
                rendered.join("\n")
            ))
        }
    }
}

/// `apsis perceive <file.apsis | source-spec> [--frames N] [--source SPEC] [--hardware]
///                 [--min-confidence C] [--json]`
pub fn cmd_perceive(args: &[String]) -> ExitCode {
    let mut target = None;
    let mut frames = 8usize;
    let mut source_override = None;
    let mut hardware = false;
    let mut min_conf = 0.99f64;
    let mut json = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--frames" if i + 1 < args.len() => {
                frames = args[i + 1].parse().unwrap_or(frames);
                i += 1;
            }
            "--source" if i + 1 < args.len() => {
                source_override = Some(args[i + 1].clone());
                i += 1;
            }
            "--min-confidence" if i + 1 < args.len() => {
                min_conf = args[i + 1].parse().unwrap_or(min_conf);
                i += 1;
            }
            "--hardware" => hardware = true,
            "--json" => json = true,
            other => target = Some(other.to_string()),
        }
        i += 1;
    }
    let Some(target) = target else {
        eprintln!("usage: apsis perceive <file.apsis | source-spec> [--frames N] [--source SPEC] [--hardware] [--min-confidence C] [--json]");
        return ExitCode::FAILURE;
    };

    // (binding name, resolved spec)
    let mut jobs: Vec<(String, String)> = Vec::new();
    if target.ends_with(".apsis") {
        let module = match load_verified(&target) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("{e}");
                return ExitCode::FAILURE;
            }
        };
        let bindings = perceive_bindings(&module);
        if bindings.is_empty() {
            eprintln!("{target}: no `@perceive` functions found");
            return ExitCode::FAILURE;
        }
        for b in bindings {
            let spec = source_override
                .clone()
                .unwrap_or_else(|| resolve_alias(&b.source, hardware));
            jobs.push((format!("{} (source: \"{}\")", b.fn_name, b.source), spec));
        }
    } else {
        jobs.push((target.clone(), source_override.unwrap_or(target)));
    }

    let mut ok = true;
    let mut json_items = Vec::new();
    for (name, spec) in jobs {
        let source = match SensorSource::parse(&spec) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("{name}: {e}");
                ok = false;
                continue;
            }
        };
        let report = match capture(&source, frames, Duration::from_secs(30)) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("{name}: {e}");
                ok = false;
                continue;
            }
        };
        let verified = report.verified(min_conf);
        ok &= verified == report.claims.len() && report.claims.len() == frames;
        if json {
            let claims: Vec<String> = report
                .claims
                .iter()
                .map(|c| {
                    format!(
                        "{{\"seq\":{},\"timestamp_ns\":{},\"bytes\":{},\"confidence\":{:.6},\"verified\":{},\"arena_addr\":\"{:#x}\"}}",
                        c.meta.seq,
                        c.meta.timestamp_ns,
                        c.meta.len,
                        c.confidence,
                        c.verify(min_conf),
                        c.arena_addr
                    )
                })
                .collect();
            json_items.push(format!(
                "{{\"binding\":{},\"source\":{},\"driver\":{},\"frames\":{},\"verified\":{},\"bytes\":{},\"elapsed_ms\":{:.3},\"ecc_corrected\":{},\"crc_errors\":{},\"overruns\":{},\"claims\":[{}]}}",
                json_str(&name),
                json_str(&spec),
                json_str(&report.source),
                report.claims.len(),
                verified,
                report.bytes,
                report.elapsed.as_secs_f64() * 1e3,
                report.ecc_corrected,
                report.crc_errors,
                report.overruns,
                claims.join(",")
            ));
        } else {
            println!("@perceive {name}");
            println!("  driver   : {}", report.source);
            println!(
                "  captured : {} frame(s), {} bytes in {:.1} ms ({:.1} MB/s) — zero-copy DMA ring leases",
                report.claims.len(),
                report.bytes,
                report.elapsed.as_secs_f64() * 1e3,
                report.bytes as f64 / report.elapsed.as_secs_f64().max(1e-9) / 1e6
            );
            println!(
                "  integrity: {} ECC-corrected header(s), {} CRC error(s), {} overrun(s)",
                report.ecc_corrected, report.crc_errors, report.overruns
            );
            for c in report.claims.iter().take(12) {
                println!(
                    "    Claim[Frame] seq={:<5} t={:>10.3} ms  {:>8} B  confidence={:.4}  {}",
                    c.meta.seq,
                    c.meta.timestamp_ns as f64 / 1e6,
                    c.meta.len,
                    c.confidence,
                    if c.verify(min_conf) {
                        "verified"
                    } else {
                        "rejected"
                    }
                );
            }
            if report.claims.len() > 12 {
                println!("    ... {} more", report.claims.len() - 12);
            }
            for n in &report.notes {
                println!("  note     : {n}");
            }
            println!(
                "  verify({min_conf}) : {verified}/{} claims accepted",
                report.claims.len()
            );
        }
    }
    if json {
        println!("{{\"perceive\":[{}]}}", json_items.join(","));
    }
    if ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

/// `apsis shard <file.apsis> [--link ib-ndr|ib-hdr|roce-100g|roce-400g] [--simulate]
///               [--loss P] [--tflops T] [--json]`
pub fn cmd_shard(args: &[String]) -> ExitCode {
    let mut file = None;
    let mut link = LinkProfile::IB_NDR;
    let mut simulate = false;
    let mut loss = 0.0f64;
    let mut tflops = 400.0f64;
    let mut json = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--link" if i + 1 < args.len() => {
                match LinkProfile::by_name(&args[i + 1]) {
                    Some(l) => link = l,
                    None => {
                        eprintln!(
                            "unknown --link `{}` (ib-hdr, ib-ndr, roce-100g, roce-400g)",
                            args[i + 1]
                        );
                        return ExitCode::FAILURE;
                    }
                }
                i += 1;
            }
            "--loss" if i + 1 < args.len() => {
                loss = args[i + 1].parse().unwrap_or(0.0);
                i += 1;
            }
            "--tflops" if i + 1 < args.len() => {
                tflops = args[i + 1].parse().unwrap_or(tflops);
                i += 1;
            }
            "--simulate" => simulate = true,
            "--json" => json = true,
            other => file = Some(other.to_string()),
        }
        i += 1;
    }
    let Some(file) = file else {
        eprintln!("usage: apsis shard <file.apsis> [--link ib-ndr|ib-hdr|roce-100g|roce-400g] [--simulate] [--loss P] [--tflops T] [--json]");
        return ExitCode::FAILURE;
    };
    let module = match load_verified(&file) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
    };
    let specs = shard_specs(&module);
    if specs.is_empty() {
        eprintln!("{file}: no `@shard` functions found");
        return ExitCode::FAILURE;
    }
    let mut ok = true;
    let mut items = Vec::new();
    for spec in &specs {
        let plan = plan_shard(spec, &link, tflops);
        let sim = if simulate {
            match simulate_plan(&plan, loss, 1 << 16) {
                Ok(s) => {
                    ok &= s.bit_identical && s.max_abs_error < 1e-2;
                    Some(s)
                }
                Err(e) => {
                    eprintln!("{}: simulation failed: {e}", spec.fn_name);
                    ok = false;
                    None
                }
            }
        } else {
            None
        };
        if json {
            let phases: Vec<String> = plan
                .phases
                .iter()
                .map(|p| {
                    format!(
                        "{{\"name\":{},\"algo\":{},\"groups\":{},\"group_size\":{},\"elems\":{},\"steps\":{},\"wire_bytes_per_rank\":{},\"est_us\":{:.3}}}",
                        json_str(&p.name),
                        json_str(p.algo.name()),
                        p.groups.len(),
                        p.groups.first().map(Vec::len).unwrap_or(0),
                        p.elems,
                        p.steps,
                        p.wire_bytes_per_rank,
                        p.est_us
                    )
                })
                .collect();
            let overlap = plan
                .overlap
                .as_ref()
                .map(|o| {
                    format!(
                        "{{\"buckets\":{},\"compute_end_us\":{:.3},\"comm_end_us\":{:.3},\"exposed_us\":{:.3},\"serial_comm_us\":{:.3}}}",
                        o.slots.len(),
                        o.compute_end_us,
                        o.comm_end_us,
                        o.exposed_us,
                        o.serial_comm_us
                    )
                })
                .unwrap_or_else(|| "null".into());
            let simj = sim
                .as_ref()
                .map(|s| {
                    let ph: Vec<String> = s
                        .phases
                        .iter()
                        .map(|(n, d, pk, rt)| {
                            format!(
                                "{{\"name\":{},\"elapsed_ms\":{:.3},\"packets\":{pk},\"retransmits\":{rt}}}",
                                json_str(n),
                                d.as_secs_f64() * 1e3
                            )
                        })
                        .collect();
                    format!(
                        "{{\"ranks\":{},\"bit_identical\":{},\"max_abs_error\":{:e},\"phases\":[{}]}}",
                        s.ranks,
                        s.bit_identical,
                        s.max_abs_error,
                        ph.join(",")
                    )
                })
                .unwrap_or_else(|| "null".into());
            items.push(format!(
                "{{\"fn\":{},\"tp\":{},\"dp\":{},\"ranks\":{},\"link\":{},\"total_us\":{:.3},\"phases\":[{}],\"overlap\":{},\"simulation\":{}}}",
                json_str(&spec.fn_name),
                spec.mesh.tp,
                spec.mesh.dp,
                spec.mesh.ranks(),
                json_str(link.name),
                plan.total_us(),
                phases.join(","),
                overlap,
                simj
            ));
            continue;
        }
        println!(
            "@shard(tp: {}, dp: {}) {} — {} ranks over {}",
            spec.mesh.tp,
            spec.mesh.dp,
            spec.fn_name,
            spec.mesh.ranks(),
            link.name
        );
        for t in &spec.params {
            println!(
                "  param {:<10} Tensor[{}, {:?}]  ({} elems, {} bytes/rank shard)",
                t.name,
                t.dtype,
                t.shape,
                t.elems(),
                (t.elems().div_ceil(spec.mesh.tp) as f64 * t.bytes_per_elem()) as u64
            );
        }
        for p in &plan.phases {
            println!(
                "  phase {:<38} {:>2} group(s) x {:<3} ranks  {:<27} {:>3} steps  {:>10.0} B/rank  ~{:>9.2} us",
                p.name,
                p.groups.len(),
                p.groups.first().map(Vec::len).unwrap_or(0),
                p.algo.name(),
                p.steps,
                p.wire_bytes_per_rank,
                p.est_us
            );
        }
        if let Some(o) = &plan.overlap {
            println!(
                "  overlap: {} gradient bucket(s) on the comm stream; {:.2} us of {:.2} us all-reduce exposed after backward ({:.2} us @ {tflops} TFLOP/s)",
                o.slots.len(),
                o.exposed_us,
                o.serial_comm_us,
                o.compute_end_us
            );
        }
        println!(
            "  estimated collective time per step: {:.2} us",
            plan.total_us()
        );
        if let Some(s) = &sim {
            println!(
                "  simulate: {} RDMA nodes (RC queue pairs, RoCEv2 ICRC, loss {:.1}%) — bit-identical={}, max |err|={:.2e}",
                s.ranks,
                loss * 100.0,
                s.bit_identical,
                s.max_abs_error
            );
            for (n, d, pk, rt) in &s.phases {
                println!(
                    "    {:<38} {:>8.2} ms  {:>7} packets  {:>5} retransmits",
                    n,
                    d.as_secs_f64() * 1e3,
                    pk,
                    rt
                );
            }
        }
    }
    if json {
        println!("{{\"shard\":[{}]}}", items.join(","));
    }
    if ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

/// `apsis daemon ...` delegates to the `apsisd` entry point.
pub fn cmd_daemon(args: &[String]) -> ExitCode {
    let code = apsis_rt::apsisd::run_cli(args);
    ExitCode::from(code.clamp(0, 255) as u8)
}
