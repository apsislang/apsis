//! Zero-dependency stdio Model Context Protocol (MCP) Server (`apsis mcp`).
//!
//! Exposes the Apsis formal verifier, multi-target VM/sBPF/eBPF/EVM runner, `@test` runner,
//! self-healing `repair` engine, 31-module `std.*` search, and token-dense language context
//! directly over JSON-RPC 2.0 to coding agents (Claude Code, Antigravity, Cursor, Codex, Zed).

use std::fs;
use std::io::{self, Write};
use std::path::Path;
use std::time::Instant;

use apsis_codegen::{emit_target_binary, Target};
use apsis_core::{check_file, check_source, docgen, parse_source, repair::repair_source};
use apsis_ir::{lower_module, Timeline, Val, Vm};

pub fn json_esc(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

pub fn run_stdio_mcp(args: &[String]) -> io::Result<()> {
    let repair_root = match args {
        [] => None,
        [flag] if flag == "--allow-repair" => Some(std::env::current_dir()?.canonicalize()?),
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "usage: apsis mcp [--allow-repair]",
            ))
        }
    };
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = stdin.lock();
    let mut writer = stdout.lock();

    while let Some((payload, framed)) = crate::rpc::read_message(&mut reader, true)? {
        if let Some(resp) = handle_request(&payload, repair_root.as_deref()) {
            if framed {
                write!(writer, "Content-Length: {}\r\n\r\n{}", resp.len(), resp)?;
            } else {
                writeln!(writer, "{resp}")?;
            }
            writer.flush()?;
        }
    }
    Ok(())
}

fn handle_request(msg: &str, repair_root: Option<&Path>) -> Option<String> {
    let method = extract_json_str(msg, "method").unwrap_or_default();
    let req_id = extract_json_raw_id(msg);

    // Notifications carry no `id` and expect no response
    if method.starts_with("notifications/") || method == "initialized" {
        return None;
    }

    let id = req_id.unwrap_or_else(|| "null".to_string());

    match method.as_str() {
        "initialize" => {
            let client_ver =
                extract_json_str(msg, "protocolVersion").unwrap_or_else(|| "2024-11-05".to_string());
            let proto = if client_ver.starts_with("2025-") {
                client_ver
            } else {
                "2024-11-05".to_string()
            };
            Some(format!(
                "{{\"jsonrpc\":\"2.0\",\"id\":{id},\"result\":{{\"protocolVersion\":\"{}\",\"capabilities\":{{\"tools\":{{\"listChanged\":false}}}},\"serverInfo\":{{\"name\":\"apsis-mcp\",\"version\":\"0.4.0\"}},\"instructions\":\"Use apsis_check / apsis_run / apsis_test for instant <5ms formal verification and execution, apsis_search_std to discover the 31 std.* modules, apsis_repair to auto-fix missing imports/inout/take/ensures clamps, and apsis_context for the Apsis syntax & contract cheat-sheet.\"}}}}",
                json_esc(&proto)
            ))
        }
        "ping" => Some(format!("{{\"jsonrpc\":\"2.0\",\"id\":{id},\"result\":{{}}}}")),
        "tools/list" => Some(format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":{id},\"result\":{{\"tools\":[{}]}}}}",
            tools_schema_json()
        )),
        "tools/call" => {
            let tool_name = extract_tool_call_name(msg).unwrap_or_default();
            let args_slice = extract_json_object_field(msg, "arguments").unwrap_or("{}");
            let (is_err, text_payload) = dispatch_tool(&tool_name, args_slice, repair_root);
            Some(format!(
                "{{\"jsonrpc\":\"2.0\",\"id\":{id},\"result\":{{\"content\":[{{\"type\":\"text\",\"text\":\"{}\"}}],\"isError\":{is_err}}}}}",
                json_esc(&text_payload)
            ))
        }
        _ => Some(format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":{id},\"error\":{{\"code\":-32601,\"message\":\"Method not found: {}\"}}}}",
            json_esc(&method)
        )),
    }
}

fn tools_schema_json() -> &'static str {
    concat!(
        r#"{"name":"apsis_check","description":"Statically verify Apsis (.apsis) source code or a file path in <5ms (MVS, linear ~T conservation, SI units, 3D Pose frames, @total + omega/grind/cc contracts, typed holes E0523, proof holes E0518) and return structured JSON diagnostics with actionable fix hints.","inputSchema":{"type":"object","properties":{"source":{"type":"string","description":"Inline .apsis source code to verify"},"path":{"type":"string","description":"Path to a .apsis file on disk (used if source is omitted)"}}}},"#,
        r#"{"name":"apsis_run","description":"Verify, compile (O3 ApsisIR), and execute main() in Apsis source code or a file path. Pass target='all' to prove bit-exact execution across all 9 VMs (ApsisVM, x86_64, Win64, ARM64, RV64, Solana sBPF, Linux eBPF, Ethereum EVM, zkVM-RV64).","inputSchema":{"type":"object","properties":{"source":{"type":"string","description":"Inline .apsis source code with fn main()"},"path":{"type":"string","description":"Path to a .apsis file on disk"},"target":{"type":"string","description":"Execution target: 'vm' (default) or 'all' (9-target cross-ISA/sBPF/eBPF/EVM verification)"}}}},"#,
        r#"{"name":"apsis_test","description":"Verify and execute all @test functions in Apsis source code or a file/directory path, returning structured JSON test results.","inputSchema":{"type":"object","properties":{"source":{"type":"string","description":"Inline .apsis source containing @test functions"},"path":{"type":"string","description":"Path to a .apsis file"}}}}, "#,
        r#"{"name":"apsis_repair","description":"Self-heal failing .apsis code: auto-inserts missing `import std.<mod>` declarations (E0215), missing `inout`/`take` call-site modifiers (E0305/E0303), and `clamp_i64`/`clamp_f64` postcondition bounds (E0501/@synthesize), then re-verifies.","inputSchema":{"type":"object","properties":{"source":{"type":"string","description":"Inline .apsis source to repair"},"path":{"type":"string","description":"Path to a .apsis file to repair"},"apply":{"type":"boolean","description":"Requires apsis mcp --allow-repair. Provide only path, an existing .apsis file under the server working directory."}}}}, "#,
        r#"{"name":"apsis_search_std","description":"Fuzzy-search all 37 embedded Apsis `std.*` modules (functions, types, linear tokens, generational handles, SWAR NDJSON, embedded live-query DB, SI units, enterprise/EFT/aviation/ATC/rail/medical/launch safety contracts) by keyword so you never guess stdlib names.","inputSchema":{"type":"object","properties":{"query":{"type":"string","description":"Keyword or symbol name (e.g. 'swar', 'gen_pool', 'db_live', 'lamports', 'iban', 'fencing', 'tcas', 'etcs', 'radiation')"},"limit":{"type":"integer","description":"Max results to return (default 20)"}},"required":["query"]}},"#,
        r#"{"name":"apsis_prove","description":"Run the sound deductive verifier (`apsis prove`) with kernel-checked `.apc` proof certificates, exact machine-width overflow/AoRTE checks, `@idempotent` retry verification, `@lemma`/`calc` chains, content-addressed `ca:...` hashes, and safety certification compliance.","inputSchema":{"type":"object","properties":{"source":{"type":"string","description":"Inline .apsis source code to prove"},"path":{"type":"string","description":"Path to a .apsis file on disk"},"strict":{"type":"boolean","description":"Require every function to be 100% proved (default false)"}}}},"#,
        r#"{"name":"apsis_model","description":"Exhaustively model-check concurrent in-flight retries, multi-phase actor interleavings, and `@fault` events (e.g. Service B retrying a payment or lease expiring while Attempt #1 is still running), returning shortest counterexample schedule traces.","inputSchema":{"type":"object","properties":{"source":{"type":"string","description":"Inline .apsis protocol source code"},"path":{"type":"string","description":"Path to a .apsis file"},"actors":{"type":"integer","description":"Concurrent callers / retry attempts (default 2)"},"faults":{"type":"integer","description":"Max async @fault events (default 2)"}}}},"#,
        r#"{"name":"apsis_impact","description":"Analyze cross-service PR blast radius, Liskov `requires`/`ensures` contract subtyping, wire/enum rolling-deploy version skew (`v1 <-> v2`), and safe rollout waves across multi-service directories or files.","inputSchema":{"type":"object","properties":{"base":{"type":"string","description":"Base file or directory path (v1)"},"head":{"type":"string","description":"Head file or directory path (v2)"},"fleet":{"type":"string","description":"Optional directory of untouched sibling services"}} ,"required":["base","head"]}},"#,
        r#"{"name":"apsis_context","description":"Return a token-dense Apsis language, syntax, MVS/linearity, formal contract, 23-target, and 37-stdlib cheat-sheet tailored for coding agents.","inputSchema":{"type":"object","properties":{"include_std":{"type":"boolean","description":"Include all std.* module summaries (default true)"}}}}"#
    )
}

fn dispatch_tool(name: &str, args_json: &str, repair_root: Option<&Path>) -> (bool, String) {
    let source_opt = extract_json_str(args_json, "source");
    let path_opt = extract_json_str(args_json, "path");

    match name {
        "apsis_check" => {
            if let Some(src) = source_opt {
                let (ok, json) = eval_check_inline_json("<mcp>", &src);
                (!ok, json)
            } else if let Some(p) = path_opt {
                let (ok, json) = eval_check_path_json(Path::new(&p));
                (!ok, json)
            } else {
                (
                    true,
                    "{\"ok\":false,\"error\":\"provide `source` or `path`\"}".to_string(),
                )
            }
        }
        "apsis_run" => {
            let target = extract_json_str(args_json, "target").unwrap_or_else(|| "vm".to_string());
            if let Some(src) = source_opt {
                let (ok, json) = eval_run_source_json("<mcp>", &src, None, &target);
                (!ok, json)
            } else if let Some(p) = path_opt {
                match fs::read_to_string(&p) {
                    Ok(src) => {
                        let (ok, json) =
                            eval_run_source_json(&p, &src, Some(Path::new(&p)), &target);
                        (!ok, json)
                    }
                    Err(e) => (
                        true,
                        format!(
                            "{{\"ok\":false,\"error\":\"cannot read `{}`: {}\"}}",
                            json_esc(&p),
                            json_esc(&e.to_string())
                        ),
                    ),
                }
            } else {
                (
                    true,
                    "{\"ok\":false,\"error\":\"provide `source` or `path`\"}".to_string(),
                )
            }
        }
        "apsis_test" => {
            if let Some(src) = source_opt {
                let (ok, json) = eval_test_source_json("<mcp>", &src, None);
                (!ok, json)
            } else if let Some(p) = path_opt {
                match fs::read_to_string(&p) {
                    Ok(src) => {
                        let (ok, json) = eval_test_source_json(&p, &src, Some(Path::new(&p)));
                        (!ok, json)
                    }
                    Err(e) => (
                        true,
                        format!(
                            "{{\"ok\":false,\"error\":\"cannot read `{}`: {}\"}}",
                            json_esc(&p),
                            json_esc(&e.to_string())
                        ),
                    ),
                }
            } else {
                (
                    true,
                    "{\"ok\":false,\"error\":\"provide `source` or `path`\"}".to_string(),
                )
            }
        }
        "apsis_repair" => {
            let apply = extract_json_bool(args_json, "apply").unwrap_or(false);
            let path_opt = if apply {
                let Some(root) = repair_root else {
                    return (
                        true,
                        r#"{"ok":false,"error":"disk repairs require apsis mcp --allow-repair"}"#
                            .into(),
                    );
                };
                let Some(path) = path_opt.as_deref().filter(|_| source_opt.is_none()) else {
                    return (
                        true,
                        r#"{"ok":false,"error":"apply requires path without inline source"}"#
                            .into(),
                    );
                };
                let path = Path::new(path);
                let resolved = path.canonicalize().ok().filter(|p| {
                    p.starts_with(root)
                        && p.is_file()
                        && !path.is_symlink()
                        && p.extension().is_some_and(|ext| ext == "apsis")
                });
                let Some(target) = resolved.and_then(|p| p.into_os_string().into_string().ok())
                else {
                    return (true, r#"{"ok":false,"error":"expected a regular .apsis file in the repair workspace"}"#.into());
                };
                Some(target)
            } else {
                path_opt
            };
            let (src, disk_path) = if let Some(s) = source_opt {
                (s, None)
            } else if let Some(p) = path_opt {
                match fs::read_to_string(&p) {
                    Ok(s) => (s, Some(p)),
                    Err(e) => {
                        return (
                            true,
                            format!(
                                "{{\"ok\":false,\"error\":\"cannot read `{}`: {}\"}}",
                                json_esc(&p),
                                json_esc(&e.to_string())
                            ),
                        )
                    }
                }
            } else {
                return (
                    true,
                    "{\"ok\":false,\"error\":\"provide `source` or `path`\"}".to_string(),
                );
            };
            let (ok, json) = eval_repair_json(&src, disk_path.as_deref(), apply);
            (!ok, json)
        }
        "apsis_search_std" => {
            let query = extract_json_str(args_json, "query").unwrap_or_default();
            let limit = extract_json_usize(args_json, "limit").unwrap_or(20);
            let hits = docgen::search_std_symbols(&query, limit);
            let items: Vec<String> = hits
                .into_iter()
                .map(|(m, sym, sig, doc)| {
                    format!(
                        "{{\"module\":\"{}\",\"import\":\"import {}\",\"symbol\":\"{}\",\"signature\":\"{}\",\"doc\":\"{}\"}}",
                        json_esc(&m),
                        json_esc(&m),
                        json_esc(&sym),
                        json_esc(&sig),
                        json_esc(&doc)
                    )
                })
                .collect();
            (
                false,
                format!(
                    "{{\"ok\":true,\"query\":\"{}\",\"count\":{},\"results\":[{}]}}",
                    json_esc(&query),
                    items.len(),
                    items.join(",")
                ),
            )
        }
        "apsis_prove" => {
            let strict = extract_json_bool(args_json, "strict").unwrap_or(false);
            let (label, raw_src, mod_res) = if let Some(src) = source_opt {
                let r = apsis_core::check_source_for_proof(&src);
                ("<mcp>".to_string(), src, r)
            } else if let Some(p) = path_opt {
                match apsis_core::check_file_for_proof(Path::new(&p)) {
                    Ok((s, m)) => (p, s, Ok(m)),
                    Err(d) => {
                        let s = fs::read_to_string(&p).unwrap_or_default();
                        (p, s, Err(d))
                    }
                }
            } else {
                return (
                    true,
                    "{\"ok\":false,\"error\":\"provide `source` or `path`\"}".to_string(),
                );
            };
            match mod_res {
                Ok(m) => {
                    let mut opts = apsis_core::prove::ProveOptions::default();
                    let focus = apsis_core::prove::local_fn_names(&raw_src);
                    if !focus.is_empty() {
                        opts.focus = Some(focus);
                    }
                    let rep = apsis_core::prove::prove_module(&m, &opts);
                    let ok = if strict {
                        rep.all_proved()
                    } else {
                        rep.verified_ok()
                            && !rep.fns.iter().any(|f| {
                                !f.flow.violations.is_empty()
                                    || f.obligations.iter().any(|o| {
                                        matches!(
                                            o.status,
                                            apsis_core::prove::Status::Counterexample { .. }
                                        )
                                    })
                            })
                    };
                    (!ok, rep.to_json(&label))
                }
                Err(diags) => (
                    true,
                    format!(
                        "{{\"ok\":false,\"error\":\"{}\"}}",
                        json_esc(
                            diags
                                .first()
                                .map(|d| d.message.as_str())
                                .unwrap_or("type error"),
                        )
                    ),
                ),
            }
        }
        "apsis_model" => {
            let actors = extract_json_usize(args_json, "actors").unwrap_or(2);
            let faults = extract_json_usize(args_json, "faults").unwrap_or(2);
            let (label, mod_res) = if let Some(src) = source_opt {
                (
                    "<mcp>".to_string(),
                    apsis_core::check_source_for_proof(&src),
                )
            } else if let Some(p) = path_opt {
                (
                    p.clone(),
                    apsis_core::check_file_for_proof(Path::new(&p)).map(|(_, m)| m),
                )
            } else {
                return (
                    true,
                    "{\"ok\":false,\"error\":\"provide `source` or `path`\"}".to_string(),
                );
            };
            match mod_res {
                Ok(m) => {
                    let opts = apsis_core::prove::model::ModelOptions {
                        actors,
                        max_faults: faults,
                        ..Default::default()
                    };
                    let rep = apsis_core::prove::model::check_protocol_model(&m, &opts);
                    (!rep.passed(), rep.to_json(&label))
                }
                Err(diags) => (
                    true,
                    format!(
                        "{{\"ok\":false,\"error\":\"{}\"}}",
                        json_esc(
                            diags
                                .first()
                                .map(|d| d.message.as_str())
                                .unwrap_or("type error"),
                        )
                    ),
                ),
            }
        }
        "apsis_impact" => {
            let Some(base_p) = extract_json_str(args_json, "base") else {
                return (
                    true,
                    "{\"ok\":false,\"error\":\"`base` and `head` paths required\"}".to_string(),
                );
            };
            let Some(head_p) = extract_json_str(args_json, "head") else {
                return (
                    true,
                    "{\"ok\":false,\"error\":\"`base` and `head` paths required\"}".to_string(),
                );
            };
            let mut base_u = match crate::prove_cmd::load_service_units(Path::new(&base_p)) {
                Ok(u) => u,
                Err(e) => {
                    return (
                        true,
                        format!("{{\"ok\":false,\"error\":\"{}\"}}", json_esc(&e)),
                    )
                }
            };
            let mut head_u = match crate::prove_cmd::load_service_units(Path::new(&head_p)) {
                Ok(u) => u,
                Err(e) => {
                    return (
                        true,
                        format!("{{\"ok\":false,\"error\":\"{}\"}}", json_esc(&e)),
                    )
                }
            };
            if let Some(fl) = extract_json_str(args_json, "fleet") {
                if let Ok(extra) = crate::prove_cmd::load_service_units(Path::new(&fl)) {
                    for u in extra {
                        if !base_u.iter().any(|x| x.name == u.name) {
                            base_u.push(u.clone());
                        }
                        if !head_u.iter().any(|x| x.name == u.name) {
                            head_u.push(u);
                        }
                    }
                }
            }
            let rep = apsis_core::prove::impact::analyze_fleet_impact(&base_u, &head_u);
            (!rep.safe_for_independent_rollout(), rep.to_json())
        }
        "apsis_context" => {
            let include_std = extract_json_bool(args_json, "include_std").unwrap_or(true);
            let proj = std::env::current_dir()
                .ok()
                .and_then(|cwd| apsis_core::loader::find_workspace_manifest(&cwd))
                .and_then(|(_, m)| {
                    let s = fs::read_to_string(&m.entry).ok()?;
                    let ast = parse_source(&s).ok()?;
                    Some((m.entry.to_string_lossy().into_owned(), ast))
                });
            let text = docgen::render_agent_context(
                include_std,
                proj.as_ref().map(|(l, a)| (l.as_str(), a)),
            );
            (false, text)
        }
        other => (
            true,
            format!(
                "{{\"ok\":false,\"error\":\"unknown MCP tool `{}`\"}}",
                json_esc(other)
            ),
        ),
    }
}

pub fn eval_check_inline_json(label: &str, src: &str) -> (bool, String) {
    let t0 = Instant::now();
    match check_source(src) {
        Ok((_, s)) => (
            true,
            format!(
                "{{\"ok\":true,\"file\":\"{}\",\"types\":{},\"functions\":{},\"units\":{},\"spaces\":{},\"contracts\":{},\"diagnostics\":[],\"elapsed_ms\":{:.2}}}",
                json_esc(label),
                s.types,
                s.functions,
                s.units,
                s.spaces,
                s.contracts_verified,
                t0.elapsed().as_secs_f64() * 1000.0
            ),
        ),
        Err(diags) => {
            let ds: Vec<String> = diags.iter().map(|d| d.to_json(Some(label))).collect();
            (
                false,
                format!(
                    "{{\"ok\":false,\"file\":\"{}\",\"diagnostics\":[{}],\"elapsed_ms\":{:.2}}}",
                    json_esc(label),
                    ds.join(","),
                    t0.elapsed().as_secs_f64() * 1000.0
                ),
            )
        }
    }
}

pub fn eval_check_path_json(path: &Path) -> (bool, String) {
    let t0 = Instant::now();
    let label = path.display().to_string();
    match check_file(path) {
        Ok((_, _, s)) => (
            true,
            format!(
                "{{\"ok\":true,\"file\":\"{}\",\"types\":{},\"functions\":{},\"units\":{},\"spaces\":{},\"contracts\":{},\"diagnostics\":[],\"elapsed_ms\":{:.2}}}",
                json_esc(&label),
                s.types,
                s.functions,
                s.units,
                s.spaces,
                s.contracts_verified,
                t0.elapsed().as_secs_f64() * 1000.0
            ),
        ),
        Err(diags) => {
            let ds: Vec<String> = diags.iter().map(|d| d.to_json(Some(&label))).collect();
            (
                false,
                format!(
                    "{{\"ok\":false,\"file\":\"{}\",\"diagnostics\":[{}],\"elapsed_ms\":{:.2}}}",
                    json_esc(&label),
                    ds.join(","),
                    t0.elapsed().as_secs_f64() * 1000.0
                ),
            )
        }
    }
}

pub fn eval_run_source_json(
    label: &str,
    src: &str,
    file_path: Option<&Path>,
    target: &str,
) -> (bool, String) {
    let t0 = Instant::now();
    let checked = match file_path {
        Some(p) => check_file(p).map(|(_, ast, s)| (ast, s)),
        None => check_source(src),
    };
    let (ast, summary) = match checked {
        Ok(v) => v,
        Err(diags) => {
            let ds: Vec<String> = diags.iter().map(|d| d.to_json(Some(label))).collect();
            return (
                false,
                format!(
                    "{{\"ok\":false,\"file\":\"{}\",\"diagnostics\":[{}],\"elapsed_ms\":{:.2}}}",
                    json_esc(label),
                    ds.join(","),
                    t0.elapsed().as_secs_f64() * 1000.0
                ),
            );
        }
    };
    let ir = lower_module(&ast);
    let mut vm = Vm::new(&ir, Timeline::new_live());
    let (val, _) = match vm.call_fn("main", Vec::new()) {
        Ok(v) => v,
        Err(e) => {
            return (
                false,
                format!(
                    "{{\"ok\":false,\"file\":\"{}\",\"error\":\"{}\",\"diagnostics\":[],\"elapsed_ms\":{:.2}}}",
                    json_esc(label),
                    json_esc(&e.to_string()),
                    t0.elapsed().as_secs_f64() * 1000.0
                ),
            );
        }
    };
    let stdout = vm.timeline.stdout_log.join("\n");
    let res_str = format_vm_val(&val);

    if target == "all" {
        let Val::Int(vm_code) = val else {
            return (
                false,
                format!(
                    "{{\"ok\":false,\"error\":\"`--target all` requires `main() -> i64`, got `{}`\"}}",
                    json_esc(&res_str)
                ),
            );
        };
        let mut target_entries = vec![format!("{{\"target\":\"vm\",\"result\":{vm_code}}}")];
        let mut checks: Vec<(&str, Result<i64, String>)> = vec![
            (
                "linux-x86_64",
                emit_target_binary(&ir, Target::LinuxX86_64).and_then(|b| {
                    apsis_codegen::x86_64_emu::run_linux_x86_64_elf(&b, 2_000_000)
                        .map(|r| r.exit_code)
                }),
            ),
            (
                "windows-x86_64",
                emit_target_binary(&ir, Target::WindowsX86_64).and_then(|b| {
                    apsis_codegen::x86_64_emu::run_windows_x86_64_pe(&b, 2_000_000)
                        .map(|r| r.exit_code)
                }),
            ),
            (
                "freestanding-arm64",
                emit_target_binary(&ir, Target::FreestandingArm64).and_then(|b| {
                    apsis_codegen::arm64_emu::execute_freestanding_arm64(&b, 2_000_000)
                }),
            ),
            (
                "freestanding-riscv64",
                emit_target_binary(&ir, Target::FreestandingRiscv64).and_then(|b| {
                    let mut cpu = apsis_codegen::rv64_emu::Rv64Emu::new(&b, 256 * 1024);
                    cpu.run(2_000_000)
                }),
            ),
        ];
        if apsis_codegen::bpf::validate_no_floats(&ir, "on-chain").is_ok() {
            checks.push((
                "solana-sbpf",
                emit_target_binary(&ir, Target::SolanaSbpf).and_then(|b| {
                    apsis_codegen::bpf::execute_solana_sbpf_elf(&b, &[], 1_400_000)
                        .map(|r| r.return_code)
                }),
            ));
            if let Ok(eb) = emit_target_binary(&ir, Target::LinuxEbpf) {
                checks.push((
                    "linux-ebpf",
                    apsis_codegen::bpf::execute_linux_ebpf_obj(&eb, &[], 1_000_000)
                        .map(|r| r.return_code),
                ));
            }
            checks.push((
                "evm",
                emit_target_binary(&ir, Target::Evm).and_then(|b| {
                    apsis_codegen::evm::execute_evm_bytecode(&b, &[], 10_000_000)
                        .map(|r| r.return_code)
                }),
            ));
            checks.push((
                "zkvm-rv64",
                emit_target_binary(&ir, Target::ZkvmRiscv64).and_then(|b| {
                    let mut cpu = apsis_codegen::rv64_emu::Rv64Emu::from_elf(&b, 256 * 1024)?;
                    cpu.run(2_000_000)
                }),
            ));
        }
        for (tname, res) in checks {
            match res {
                Ok(c) if c == vm_code => {
                    target_entries.push(format!("{{\"target\":\"{tname}\",\"result\":{c}}}"));
                }
                Ok(c) => {
                    return (
                        false,
                        format!(
                            "{{\"ok\":false,\"error\":\"target `{tname}` returned {c}, expected {vm_code}\"}}"
                        ),
                    );
                }
                Err(e) => {
                    return (
                        false,
                        format!(
                            "{{\"ok\":false,\"error\":\"target `{tname}` failed: {}\"}}",
                            json_esc(&e)
                        ),
                    );
                }
            }
        }
        return (
            true,
            format!(
                "{{\"ok\":true,\"file\":\"{}\",\"result\":\"{}\",\"stdout\":\"{}\",\"contracts\":{},\"targets\":[{}],\"elapsed_ms\":{:.2}}}",
                json_esc(label),
                json_esc(&res_str),
                json_esc(&stdout),
                summary.contracts_verified,
                target_entries.join(","),
                t0.elapsed().as_secs_f64() * 1000.0
            ),
        );
    }

    (
        true,
        format!(
            "{{\"ok\":true,\"file\":\"{}\",\"result\":\"{}\",\"stdout\":\"{}\",\"contracts\":{},\"elapsed_ms\":{:.2}}}",
            json_esc(label),
            json_esc(&res_str),
            json_esc(&stdout),
            summary.contracts_verified,
            t0.elapsed().as_secs_f64() * 1000.0
        ),
    )
}

pub fn eval_test_source_json(label: &str, src: &str, file_path: Option<&Path>) -> (bool, String) {
    let t0 = Instant::now();
    let checked = match file_path {
        Some(p) => check_file(p).map(|(_, ast, _)| ast),
        None => check_source(src).map(|(ast, _)| ast),
    };
    let ast = match checked {
        Ok(a) => a,
        Err(diags) => {
            let ds: Vec<String> = diags.iter().map(|d| d.to_json(Some(label))).collect();
            return (
                false,
                format!(
                    "{{\"ok\":false,\"file\":\"{}\",\"diagnostics\":[{}],\"tests\":[],\"elapsed_ms\":{:.2}}}",
                    json_esc(label),
                    ds.join(","),
                    t0.elapsed().as_secs_f64() * 1000.0
                ),
            );
        }
    };
    let ir = lower_module(&ast);
    let test_names: Vec<String> = ir
        .functions
        .iter()
        .filter(|f| f.is_test)
        .map(|f| f.name.clone())
        .collect();
    let mut passed = 0usize;
    let mut failed = 0usize;
    let mut entries = Vec::with_capacity(test_names.len());
    for tname in test_names {
        let mut vm = Vm::new(&ir, Timeline::new_live());
        match vm.call_fn(&tname, Vec::new()) {
            Ok((Val::Bool(false), _)) => {
                failed += 1;
                entries.push(format!(
                    "{{\"name\":\"{}\",\"ok\":false,\"error\":\"returned false\"}}",
                    json_esc(&tname)
                ));
            }
            Ok(_) => {
                passed += 1;
                entries.push(format!("{{\"name\":\"{}\",\"ok\":true}}", json_esc(&tname)));
            }
            Err(e) => {
                failed += 1;
                entries.push(format!(
                    "{{\"name\":\"{}\",\"ok\":false,\"error\":\"{}\"}}",
                    json_esc(&tname),
                    json_esc(&e.to_string())
                ));
            }
        }
    }
    let ok = failed == 0;
    (
        ok,
        format!(
            "{{\"ok\":{ok},\"file\":\"{}\",\"passed\":{passed},\"failed\":{failed},\"tests\":[{}],\"diagnostics\":[],\"elapsed_ms\":{:.2}}}",
            json_esc(label),
            entries.join(","),
            t0.elapsed().as_secs_f64() * 1000.0
        ),
    )
}

pub fn eval_repair_json(src: &str, path: Option<&str>, apply: bool) -> (bool, String) {
    match repair_source(src) {
        Ok(res) => {
            let mut applied = false;
            if apply && res.verified && !res.patches.is_empty() {
                if let Some(p) = path {
                    if fs::read_to_string(p).as_deref().ok() != Some(src) {
                        return (
                            false,
                            r#"{"ok":false,"applied":false,"error":"file changed during repair"}"#
                                .into(),
                        );
                    }
                    if let Err(e) = crate::replace_file(Path::new(p), res.patched_source.as_bytes())
                    {
                        return (
                            false,
                            format!(
                                r#"{{"ok":false,"applied":false,"error":"{}"}}"#,
                                json_esc(&e.to_string())
                            ),
                        );
                    }
                    applied = true;
                }
            }
            let ps: Vec<String> = res
                .patches
                .iter()
                .map(|p| {
                    format!(
                        "{{\"target\":\"{}\",\"reason\":\"{}\",\"before\":\"{}\",\"after\":\"{}\"}}",
                        json_esc(&p.fn_name),
                        json_esc(&p.reason),
                        json_esc(&p.before),
                        json_esc(&p.after)
                    )
                })
                .collect();
            let ok = res.verified || res.patches.is_empty();
            (
                ok,
                format!(
                    "{{\"ok\":{ok},\"verified\":{},\"applied\":{applied},\"patch_count\":{},\"patches\":[{}],\"patched_source\":\"{}\"}}",
                    res.verified,
                    res.patches.len(),
                    ps.join(","),
                    json_esc(&res.patched_source)
                ),
            )
        }
        Err(e) => (
            false,
            format!(
                "{{\"ok\":false,\"verified\":false,\"error\":\"{}\"}}",
                json_esc(&e)
            ),
        ),
    }
}

pub fn format_vm_val(v: &Val) -> String {
    match v {
        Val::Void => "()".to_string(),
        Val::Int(n) => n.to_string(),
        Val::Float(f) => format!("{f}"),
        Val::Bool(b) => b.to_string(),
        Val::Str(s) => s.clone(),
        other => format!("{other:?}"),
    }
}

fn extract_tool_call_name(msg: &str) -> Option<String> {
    let params = extract_json_object_field(msg, "params")?;
    extract_json_str(params, "name")
}

fn extract_json_object_field<'a>(json: &'a str, key: &str) -> Option<&'a str> {
    let pat = format!("\"{key}\"");
    let pos = json.find(&pat)?;
    let after = &json[pos + pat.len()..];
    let colon = after.find(':')?;
    let rest = after[colon + 1..].trim_start();
    if !rest.starts_with('{') {
        return None;
    }
    let bytes = rest.as_bytes();
    let mut depth = 0usize;
    let mut in_str = false;
    let mut i = 0usize;
    while i < bytes.len() {
        if in_str {
            if bytes[i] == b'\\' {
                i += 2;
                continue;
            }
            if bytes[i] == b'"' {
                in_str = false;
            }
        } else {
            match bytes[i] {
                b'"' => in_str = true,
                b'{' => depth += 1,
                b'}' => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        return Some(&rest[..=i]);
                    }
                }
                _ => {}
            }
        }
        i += 1;
    }
    None
}

fn extract_json_str(json: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\"");
    let mut search_from = 0usize;
    while let Some(rel) = json[search_from..].find(&pat) {
        let pos = search_from + rel;
        let after = json[pos + pat.len()..].trim_start();
        if let Some(val_start) = after.strip_prefix(':') {
            let v = val_start.trim_start();
            if let Some(stripped) = v.strip_prefix('"') {
                let mut out = String::new();
                let mut chars = stripped.chars();
                while let Some(c) = chars.next() {
                    if c == '\\' {
                        match chars.next()? {
                            'n' => out.push('\n'),
                            'r' => out.push('\r'),
                            't' => out.push('\t'),
                            '"' => out.push('"'),
                            '\\' => out.push('\\'),
                            '/' => out.push('/'),
                            'u' => {
                                let mut hex = String::new();
                                for _ in 0..4 {
                                    hex.push(chars.next()?);
                                }
                                if let Ok(cp) = u32::from_str_radix(&hex, 16) {
                                    if let Some(uc) = char::from_u32(cp) {
                                        out.push(uc);
                                    }
                                }
                            }
                            other => out.push(other),
                        }
                    } else if c == '"' {
                        return Some(out);
                    } else {
                        out.push(c);
                    }
                }
            }
        }
        search_from = pos + pat.len();
    }
    None
}

pub(crate) fn extract_json_raw_id(json: &str) -> Option<String> {
    let pos = json.find("\"id\"")?;
    let after = json[pos + 4..].trim_start().strip_prefix(':')?.trim_start();
    if after.starts_with('"') {
        let s = extract_json_str(json, "id")?;
        return Some(format!("\"{}\"", json_esc(&s)));
    }
    let end = after
        .find([',', '}', ' ', '\n', '\r'])
        .unwrap_or(after.len());
    let raw = after[..end].trim();
    if raw == "null" || raw.parse::<i64>().is_ok_and(|id| id.to_string() == raw) {
        Some(raw.to_string())
    } else {
        None
    }
}

fn extract_json_usize(json: &str, key: &str) -> Option<usize> {
    let pat = format!("\"{key}\"");
    let pos = json.find(&pat)?;
    let after = json[pos + pat.len()..]
        .trim_start()
        .strip_prefix(':')?
        .trim_start();
    let digits: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().ok()
}

fn extract_json_bool(json: &str, key: &str) -> Option<bool> {
    let pat = format!("\"{key}\"");
    let pos = json.find(&pat)?;
    let after = json[pos + pat.len()..]
        .trim_start()
        .strip_prefix(':')?
        .trim_start();
    if after.starts_with("true") {
        Some(true)
    } else if after.starts_with("false") {
        Some(false)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn handle_mcp_request(msg: &str) -> Option<String> {
        handle_request(msg, None)
    }

    #[test]
    fn mcp_server_handles_initialize_list_check_run_search_and_repair() {
        let init = handle_mcp_request(
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05"}}"#,
        )
        .expect("init response");
        assert!(init.contains("\"name\":\"apsis-mcp\""));

        let list = handle_mcp_request(r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#)
            .expect("list response");
        assert!(list.contains("apsis_check") && list.contains("apsis_search_std"));

        // Run Rust-style agent code with implicit tail return over MCP `apsis_run` across all 9 targets!
        let run_resp = handle_mcp_request(
            r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"apsis_run","arguments":{"source":"pub fn double(x: i64) -> i64 { x * 2 }\npub fn main() -> i64 { let a = 21; double(a) }","target":"all"}}}"#,
        )
        .expect("run response");
        assert!(
            run_resp.contains("\\\"ok\\\":true")
                && run_resp.contains("\\\"result\\\":\\\"42\\\"")
                && run_resp.contains("solana-sbpf")
                && run_resp.contains("evm"),
            "unexpected run_resp: {run_resp}"
        );

        // Typed hole `?goal` inspection over MCP `apsis_check` -> E0523
        let hole_resp = handle_mcp_request(
            r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"apsis_check","arguments":{"source":"fn pick(x: i64, flag: bool) -> i64 ensures { result.now >= 0 } { return ?goal }"}}}"#,
        )
        .expect("hole response");
        assert!(
            hole_resp.contains("E0523") && hole_resp.contains("*x: i64"),
            "unexpected hole_resp: {hole_resp}"
        );

        // Self-healing `apsis_repair` auto-imports `std.chain` + adds `inout` and `take`
        let repair_resp = handle_mcp_request(
            r#"{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"apsis_repair","arguments":{"source":"fn main() -> i64 {\n    mut c: ~Lamports = lamports_mint(100)\n    part: ~Lamports = lamports_split(c, 40)\n    return lamports_settle(c) + lamports_settle(part)\n}"}}}"#,
        )
        .expect("repair response");
        assert!(
            repair_resp.contains("\\\"verified\\\":true")
                && repair_resp.contains("import std.chain")
                && repair_resp.contains("inout c")
                && repair_resp.contains("take c"),
            "unexpected repair_resp: {repair_resp}"
        );

        // Stdlib search over MCP `apsis_search_std`
        let search_resp = handle_mcp_request(
            r#"{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"apsis_search_std","arguments":{"query":"lamports","limit":5}}}"#,
        )
        .expect("search response");
        assert!(
            search_resp.contains("std.chain") && search_resp.contains("lamports_mint"),
            "unexpected search_resp: {search_resp}"
        );

        // Sound deductive `apsis_prove` + concurrent retry `apsis_model` over MCP
        let prove_resp = handle_mcp_request(
            r#"{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"apsis_prove","arguments":{"source":"fn clamp10(x: i64) -> i64 ensures |r| (r >= 0 && r <= 10) { if x < 0 { return 0 } if x > 10 { return 10 } return x }","strict":true}}}"#,
        )
        .expect("prove response");
        assert!(
            prove_resp.contains("\\\"all_proved\\\":true") && prove_resp.contains("ca:"),
            "unexpected prove_resp: {prove_resp}"
        );

        let model_resp = handle_mcp_request(
            r#"{"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"apsis_model","arguments":{"source":"@protocol_state\ntype S = { status: i64, charges: i64 }\n@step(phase: 1)\nfn p1(inout s: S, _a: i64) -> i64 { if s.status != 0 { return -1 } s.status = 1; return 1 }\n@step(phase: 2)\nfn p2(inout s: S, _a: i64, t: i64) -> i64 { if t <= 0 || s.status != 1 { return -1 } s.charges += 1; s.status = 2; return 1 }\n@protocol_invariant\nfn inv(s: S) -> bool { return s.charges <= 1 }","actors":2}}}"#,
        )
        .expect("model response");
        assert!(
            model_resp.contains("\\\"passed\\\":true"),
            "unexpected model_resp: {model_resp}"
        );
    }
}
