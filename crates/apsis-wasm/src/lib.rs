//! Zero-dependency WebAssembly & C-ABI bridge for the Apsis compiler, SMT verifier,
//! O3 IR optimizer, 26-target zero-LLVM code generator, and multi-ISA hardware emulators.
//!
//! Compile for browsers with:
//! `cargo build -p apsis-wasm --target wasm32-unknown-unknown --release`

use apsis_codegen::{
    arm64_emu, bin_lift, bpf, emit_target_binary, evm, gpu, qasm, qir, r1cs, rv64_emu, x86_64_emu,
    Target,
};
use apsis_core::{ast::Item, check_source, sha256::sha256};
use apsis_ir::{lower_module, IrModule, Timeline, Val, Vm};
use std::alloc::{alloc, dealloc, Layout};

/// Check, SMT-verify, lower to `ApsisIR`, optimize at O3, execute `main()` on the Apsis VM,
/// and synthesize live multi-target inspector views (`O3 ApsisIR`, `ARM64/x86_64/RV64/Wasm32`,
/// `GPU PTX/WGSL/Metal`, `Quantum QASM3/QIR & R1CS`, and `SMT-LIB2`).
pub fn check_and_run_json(source: &str) -> String {
    match check_source(source) {
        Ok((ast, summary)) => {
            let ir = lower_module(&ast);
            let mut vm = Vm::new(&ir, Timeline::new_live());
            let has_main = ir.functions.iter().any(|f| f.name == "main");
            let (ret_str, run_err) = if has_main {
                match vm.call_fn("main", Vec::new()) {
                    Ok((val, _)) => (format_val(&val), None),
                    Err(e) => (String::new(), Some(e)),
                }
            } else {
                ("(no main)".to_string(), None)
            };
            let stdout_joined = vm.timeline.stdout_log.join("\n");
            let ir_dump = ir.dump();
            let native_dump = render_native_inspector(&ir, has_main);
            let gpu_dump = render_gpu_inspector(&ir);
            let qasm_dump = render_quantum_and_wasm_inspector(&ast, &ir);
            let chain_dump = render_onchain_and_bpf_inspector(&ir, has_main);
            let smt_dump = render_smt_inspector(&ast, &summary);

            format!(
                "{{\"ok\":{},\"types\":{},\"functions\":{},\"contracts\":{},\"units\":{},\"spaces\":{},\"result\":\"{}\",\"stdout\":\"{}\",\"error\":\"\",\"diagnostics\":[],\"ir\":\"{}\",\"native\":\"{}\",\"gpu\":\"{}\",\"qasm\":\"{}\",\"chain\":\"{}\",\"smt\":\"{}\"}}",
                run_err.is_none(),
                summary.types,
                summary.functions,
                summary.contracts_verified,
                summary.units,
                summary.spaces,
                escape_json(&ret_str),
                escape_json(&stdout_joined),
                escape_json(&ir_dump),
                escape_json(&native_dump),
                escape_json(&gpu_dump),
                escape_json(&qasm_dump),
                escape_json(&chain_dump),
                escape_json(&smt_dump),
            )
            .replacen(
                "\"error\":\"\"",
                &format!("\"error\":\"{}\"", escape_json(run_err.as_deref().unwrap_or(""))),
                1,
            )
        }
        Err(diags) => diagnostics_json(&diags),
    }
}

/// Run only the editor's unit tests, independently of main and the inspector.
pub fn test_json(source: &str) -> String {
    let (ast, _) = match check_source(source) {
        Ok(checked) => checked,
        Err(diags) => return diagnostics_json(&diags),
    };
    let tests = apsis_ir::run_tests(&ast, None);
    let failed = tests.iter().filter(|(_, result)| result.is_err()).count();
    let entries: Vec<_> = tests
        .iter()
        .map(|(name, result)| {
            format!(
                r#"{{"name":"{}","ok":{},"error":"{}"}}"#,
                escape_json(name),
                result.is_ok(),
                escape_json(
                    result
                        .as_ref()
                        .err()
                        .map(String::as_str)
                        .unwrap_or_default()
                )
            )
        })
        .collect();
    format!(
        r#"{{"ok":{},"passed":{},"failed":{failed},"tests":[{}]}}"#,
        failed == 0,
        tests.len() - failed,
        entries.join(",")
    )
}

fn diagnostics_json(diags: &[apsis_core::diag::Diagnostic]) -> String {
    let rendered: Vec<String> = diags
        .iter()
        .map(|d| match d.effective_help() {
            Some(h) => {
                format!(
                    "[{}] line {}: {}\n  = help: {h}",
                    d.kind,
                    d.span.line.max(1),
                    d.message
                )
            }
            None => format!("[{}] line {}: {}", d.kind, d.span.line.max(1), d.message),
        })
        .collect();
    let diag_objs: Vec<String> = diags
        .iter()
        .map(|d| {
            let help_str = d.effective_help().unwrap_or_default();
            format!(
                "{{\"code\":\"{}\",\"line\":{},\"col\":{},\"message\":\"{}\",\"help\":\"{}\"}}",
                escape_json(d.kind),
                d.span.line.max(1),
                d.span.col.max(1),
                escape_json(&d.message),
                escape_json(&help_str)
            )
        })
        .collect();
    format!(
                "{{\"ok\":false,\"types\":0,\"functions\":0,\"contracts\":0,\"units\":0,\"spaces\":0,\"result\":\"\",\"stdout\":\"\",\"error\":\"{}\",\"diagnostics\":[{}],\"ir\":\"\",\"native\":\"\",\"gpu\":\"\",\"qasm\":\"\",\"chain\":\"\",\"smt\":\"\"}}",
                escape_json(&rendered.join("\n")),
                diag_objs.join(",")
            )
}

fn hex_digest(bytes: &[u8]) -> String {
    hex_bytes(&sha256(bytes))
}

fn hex_bytes(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn render_native_inspector(ir: &IrModule, has_main: bool) -> String {
    use std::fmt::Write;
    let mut out = String::from("; === Zero-LLVM Multi-ISA Native Machine-Code Synthesis ===\n");

    let arm_elf = emit_target_binary(ir, Target::LinuxArm64);
    let arm_raw = emit_target_binary(ir, Target::FreestandingArm64);
    let arm_pe = emit_target_binary(ir, Target::WindowsArm64);
    let x86_raw = emit_target_binary(ir, Target::FreestandingX86_64);
    let x86_elf = emit_target_binary(ir, Target::LinuxX86_64);
    let rv_raw = emit_target_binary(ir, Target::FreestandingRiscv64);
    let wasm_bin = emit_target_binary(ir, Target::Wasm32);

    if let Ok(b) = &arm_elf {
        let _ = writeln!(
            &mut out,
            "; Linux ARM64 ELF64    : {:>5} bytes | sha256: {}...",
            b.len(),
            &hex_digest(b)[..24]
        );
    }
    if let Ok(b) = &x86_elf {
        let _ = writeln!(
            &mut out,
            "; Linux x86_64 ELF64   : {:>5} bytes | sha256: {}...",
            b.len(),
            &hex_digest(b)[..24]
        );
    }
    for (label, artifact) in [
        ("Windows ARM64 PE32+", &arm_pe),
        ("Bare-Metal x86_64", &x86_raw),
    ] {
        if let Ok(b) = artifact {
            let _ = writeln!(
                &mut out,
                "; {label:<21}: {:>5} bytes | sha256: {}...",
                b.len(),
                &hex_digest(b)[..24]
            );
        }
    }
    if let Ok(b) = &rv_raw {
        let _ = writeln!(
            &mut out,
            "; Bare-Metal RV64IMFD  : {:>5} bytes | sha256: {}...",
            b.len(),
            &hex_digest(b)[..24]
        );
    }
    if let Ok(b) = &wasm_bin {
        let _ = writeln!(
            &mut out,
            "; WebAssembly (Wasm32) : {:>5} bytes | sha256: {}...",
            b.len(),
            &hex_digest(b)[..24]
        );
    }

    if has_main {
        let mut emu_notes = Vec::new();
        if let Ok(raw) = &arm_raw {
            if let Ok(v) = arm64_emu::execute_freestanding_arm64(raw, 200_000) {
                emu_notes.push(format!("ARM64={v}"));
            }
        }
        if let Ok(elf) = &x86_elf {
            if let Ok(res) = x86_64_emu::run_linux_x86_64_elf(elf, 200_000) {
                emu_notes.push(format!("x86_64={}", res.exit_code));
            }
        }
        if let Ok(pe) = &arm_pe {
            if let Ok(v) = arm64_emu::execute_windows_arm64_pe(pe, 200_000) {
                emu_notes.push(format!("windows-arm64={v}"));
            }
        }
        if let Ok(raw) = &x86_raw {
            if let Ok(v) = x86_64_emu::execute_freestanding_x86_64(raw, 200_000) {
                emu_notes.push(format!("freestanding-x86_64={v}"));
            }
        }
        if let Ok(raw) = &rv_raw {
            let mut cpu = rv64_emu::Rv64Emu::new(raw, 128 * 1024);
            if let Ok(v) = cpu.run(200_000) {
                emu_notes.push(format!("RV64IMFD={v}"));
            }
        }
        if !emu_notes.is_empty() {
            let _ = writeln!(
                &mut out,
                "; In-Browser Hardware Emulators : {}",
                emu_notes.join(" | ")
            );
        }
    }

    out.push('\n');
    if let Ok(elf) = &arm_elf {
        match bin_lift::lift_binary_to_apsis(elf) {
            Ok(lifted) => {
                let _ = writeln!(
                    &mut out,
                    "// Disassembled {} ({} fns, {} instructions):",
                    lifted.arch.label(),
                    lifted.fn_count,
                    lifted.inst_count
                );
                for line in lifted.apsis_source.lines() {
                    let t = line.trim();
                    if t.starts_with("fn ") || t.starts_with("// 0x") || t == "}" {
                        let _ = writeln!(&mut out, "{line}");
                    }
                }
            }
            Err(_) => {
                if let Ok(raw) = &arm_raw {
                    let _ = writeln!(
                        &mut out,
                        "// Freestanding ARMv8-A 32-bit Instruction Words ({} bytes):",
                        raw.len()
                    );
                    let (words, _) = raw.as_chunks::<4>();
                    for (idx, &word) in words.iter().take(96).enumerate() {
                        let w = u32::from_le_bytes(word);
                        let _ = writeln!(&mut out, "  0x{:04x}:  0x{w:08x}", idx * 4);
                    }
                }
            }
        }
    } else if let Err(e) = arm_elf {
        let _ = writeln!(&mut out, "; Native ARM64 emission note: {e}");
    }
    out
}

fn render_gpu_inspector(ir: &IrModule) -> String {
    let mut out = String::new();
    match gpu::emit_webgpu_wgsl(ir) {
        Ok(wgsl) => {
            out.push_str("// === 1. WebGPU WGSL 1.0 Compute Shader ===\n");
            out.push_str(&wgsl);
            out.push('\n');
        }
        Err(e) => {
            out.push_str(&format!("// WebGPU WGSL note: {e}\n\n"));
        }
    }
    if let Ok(ptx) = gpu::emit_nvidia_ptx(ir) {
        out.push_str("\n// === 2. NVIDIA PTX 8.0 (sm_90) Kernel ===\n");
        out.push_str(&ptx);
        out.push('\n');
    }
    if let Ok(msl) = gpu::emit_apple_metal(ir) {
        out.push_str("\n// === 3. Apple Metal Shading Language (MSL) ===\n");
        out.push_str(&msl);
    }
    out
}

fn render_quantum_and_wasm_inspector(ast: &apsis_core::ast::Module, ir: &IrModule) -> String {
    use std::fmt::Write;
    let has_quantum = ast.items.iter().any(|it| match it {
        Item::FnDecl(f) => {
            f.attrs.iter().any(|a| a.name == "quantum") || f.effects.iter().any(|e| e == "QPU")
        }
        _ => false,
    });
    let mut out = String::new();
    if has_quantum {
        out.push_str("// === OpenQASM 3.0 Hardware Circuit ===\n");
        out.push_str(&qasm::emit_openqasm3(ir));
        out.push_str("\n// === QIR 1.0 Base Profile (LLVM IR) ===\n");
        out.push_str(&qir::emit_qir(ir));
    } else {
        out.push_str("// === OpenQASM 3.0 & QIR 1.0 + BN254 R1CS + Wasm32 ===\n");
        out.push_str("// Tip: select the `Quantum with_ancilla` preset (or mark a function `@quantum` with `!QPU`) to view synthesized OpenQASM 3.0 & QIR 1.0 circuits.\n\n");
        if let Ok(zk) = r1cs::emit_zk_r1cs(ir) {
            out.push_str("// --- BN254 Zero-Knowledge R1CS Circuit ---\n");
            let preview: String = zk.lines().take(28).collect::<Vec<_>>().join("\n");
            out.push_str(&preview);
            out.push_str("\n\n");
        }
        if let Ok(wasm) = emit_target_binary(ir, Target::Wasm32) {
            let _ = writeln!(
                &mut out,
                "// --- Direct Wasm32 Binary ({} bytes, magic \\0asm v1) ---",
                wasm.len()
            );
            for (row, chunk) in wasm.chunks(16).take(16).enumerate() {
                let hex: Vec<String> = chunk.iter().map(|b| format!("{b:02x}")).collect();
                let _ = writeln!(&mut out, "  {:04x}: {}", row * 16, hex.join(" "));
            }
        }
    }
    out
}

fn render_smt_inspector(
    ast: &apsis_core::ast::Module,
    summary: &apsis_core::checker::CheckSummary,
) -> String {
    use std::fmt::Write;
    let mut out = String::new();
    let _ = writeln!(
        &mut out,
        "; === Apsis Sound Deductive Prover (`apsis prove` + `.apc` Proof Kernel + SPARK AoRTE) ==="
    );
    let _ = writeln!(
        &mut out,
        "; Tier-1 Verified: {} types | {} functions | {} contracts | {} SI units | {} 3D spaces",
        summary.types, summary.functions, summary.contracts_verified, summary.units, summary.spaces
    );
    let opts = apsis_core::prove::ProveOptions {
        threads: 1,
        ..apsis_core::prove::ProveOptions::default()
    };
    let rep = apsis_core::prove::prove_module(ast, &opts);
    let (total_obs, proved_obs, cex_obs, unk_obs, just_obs) = rep.totals();
    let cert_status = if rep.all_proved() {
        let cert_text = rep.certificate("playground.apsis");
        match apsis_core::prove::kernel::check_certificate(&cert_text) {
            Ok(kr) => format!(
                "CERTIFIED ({}/{} obligations kernel-checked)",
                kr.proved_checked, kr.total
            ),
            Err(e) => format!("cert-warn: {e}"),
        }
    } else {
        format!("{cex_obs} refuted / {unk_obs} unknown")
    };
    let _ = writeln!(
        &mut out,
        "; Deductive Proof: {}/{total_obs} obligations proved ({just_obs} justified) | `.apc` Kernel: {}\n",
        proved_obs, cert_status
    );
    for fr in &rep.fns {
        if fr.obligations.is_empty() {
            continue;
        }
        let icon = if fr.fully_proved() { "✓" } else { "✗" };
        let fn_proved = fr
            .obligations
            .iter()
            .filter(|o| {
                matches!(
                    o.status,
                    apsis_core::prove::Status::Proved | apsis_core::prove::Status::Justified(_)
                )
            })
            .count();
        let _ = writeln!(
            &mut out,
            ";   {icon} fn {:<28} ({}/{} proved) [{}]",
            fr.name,
            fn_proved,
            fr.obligations.len(),
            &fr.ca_hash[..19.min(fr.ca_hash.len())]
        );
        for c in &fr.obligations {
            if let apsis_core::prove::Status::Counterexample { model, .. } = &c.status {
                let model_str = if model.is_empty() {
                    "(any input)".to_string()
                } else {
                    model
                        .iter()
                        .map(|(k, v)| format!("{k} = {v}"))
                        .collect::<Vec<_>>()
                        .join(", ")
                };
                let _ = writeln!(
                    &mut out,
                    ";       ! [{}] line {}: {} (counterexample: {})",
                    c.kind.code(),
                    c.span.line,
                    c.desc,
                    model_str
                );
            }
        }
    }
    let has_protocol_attrs = ast.items.iter().any(|it| match it {
        Item::TypeDecl { attrs, .. } => attrs.iter().any(|a| a.name == "protocol_state"),
        Item::FnDecl(f) => f.attrs.iter().any(|a| {
            matches!(
                a.name.as_str(),
                "step" | "fault" | "replay" | "protocol_invariant"
            )
        }),
        _ => false,
    });
    if has_protocol_attrs {
        let mopts = apsis_core::prove::model::ModelOptions {
            actors: 3,
            max_faults: 2,
            max_states: 8_000,
            max_depth: 24,
            state_filter: None,
        };
        let mreps = apsis_core::prove::model::check_protocol_models(ast, &mopts);
        if !mreps.is_empty() {
            let _ = writeln!(
                &mut out,
                "\n; === Concurrent Retry & Interleaving Model Checker (`apsis model`, 3 actors, 2 faults) ==="
            );
            for mr in &mreps {
                if mr.passed() {
                    let _ = writeln!(
                        &mut out,
                        ";   ✓ Protocol `{}`: 0 violations across {} reachable states ({} transitions) [{}]",
                        mr.state_type, mr.explored_states, mr.explored_transitions, mr.state_space_hash
                    );
                } else if let Some(v) = &mr.violation {
                    let _ = writeln!(
                        &mut out,
                        ";   ✗ Protocol `{}` VIOLATION at line {}: `{}` ({} step trace)",
                        mr.state_type,
                        v.span.line,
                        v.property,
                        v.trace.len().saturating_sub(1)
                    );
                }
            }
        }
    }
    out.push('\n');
    let mut count = 0usize;
    for item in &ast.items {
        if let Item::FnDecl(f) = item {
            if !f.requires.is_empty() || !f.ensures.is_empty() {
                let _ = writeln!(
                    &mut out,
                    "; --- SMT-LIB2 Obligation for `fn {}` ---",
                    f.name
                );
                out.push_str(&apsis_core::smt::export_fn_contract_smtlib2(f));
                out.push('\n');
                count += 1;
            }
        }
    }
    if count == 0 {
        out.push_str(
            "; All Tier-1 type, SI unit, Pose[A -> B] frame, MVS ownership, linear `~` resource,\n",
        );
        out.push_str("; SPARK AoRTE (divide-by-zero/bounds/overflow), and epistemic `Claim[T]` checks passed.\n");
        out.push_str("; Add `requires ...` / `ensures |r| ...` on any function to export SMT-LIB2 obligations.\n");
    }
    out
}

fn render_onchain_and_bpf_inspector(ir: &IrModule, has_main: bool) -> String {
    use std::fmt::Write;
    let mut out =
        String::from("; === Zero-LLVM Verifiable Smart-Contract & Kernel VM Synthesis ===\n");

    if let Err(reason) = bpf::validate_no_floats(ir, "on-chain/eBPF") {
        let _ = writeln!(&mut out, "; Note: {reason}");
        let _ = writeln!(
            &mut out,
            "; Tip : Replace `f64` with `Fixed[32, 16]` / `Fixed[64, 18]` or `i64` for Solana sBPF, Linux eBPF, EVM, PolkaVM & Soroban."
        );
        return out;
    }

    let sbpf = emit_target_binary(ir, Target::SolanaSbpf);
    let ebpf = emit_target_binary(ir, Target::LinuxEbpf);
    let evm_bin = emit_target_binary(ir, Target::Evm);
    let zkvm = emit_target_binary(ir, Target::ZkvmRiscv64);
    let wcontract = emit_target_binary(ir, Target::WasmContract);

    if let Ok(b) = &sbpf {
        let _ = writeln!(
            &mut out,
            "; Solana sBPF (.so)     : {:>5} bytes | EM_SBPF 0x0107 | sha256: {}...",
            b.len(),
            &hex_digest(b)[..20]
        );
    }
    if let Ok(b) = &ebpf {
        let _ = writeln!(
            &mut out,
            "; Linux Kernel eBPF (.o): {:>5} bytes | EM_BPF 247     | sha256: {}...",
            b.len(),
            &hex_digest(b)[..20]
        );
    }
    if let Ok(b) = &evm_bin {
        let _ = writeln!(
            &mut out,
            "; Ethereum EVM (.bin)   : {:>5} bytes | Cancun 256-bit | sha256: {}...",
            b.len(),
            &hex_digest(b)[..20]
        );
    }
    if let Ok(b) = &zkvm {
        let _ = writeln!(
            &mut out,
            "; PolkaVM / SP1 zkVM    : {:>5} bytes | RV64IM ELF64   | sha256: {}...",
            b.len(),
            &hex_digest(b)[..20]
        );
    }
    if let Ok(b) = &wcontract {
        let _ = writeln!(
            &mut out,
            "; Soroban / CosmWasm    : {:>5} bytes | contractmetav0 | sha256: {}...",
            b.len(),
            &hex_digest(b)[..20]
        );
    }

    if has_main {
        let mut live = Vec::new();
        if let Ok(b) = &sbpf {
            if let Ok(r) = bpf::execute_solana_sbpf_elf(b, &[], 500_000) {
                live.push(format!(
                    "Solana sBPF={} ({} CUs, frame {}/4096 B)",
                    r.return_code, r.compute_units, r.max_frame_bytes
                ));
            }
        }
        if let Ok(b) = &ebpf {
            if let Ok(r) = bpf::execute_linux_ebpf_obj(b, &[], 500_000) {
                live.push(format!(
                    "eBPF={} (frame {}/512 B)",
                    r.return_code, r.max_frame_bytes
                ));
            }
        }
        if let Ok(b) = &evm_bin {
            if let Ok(r) = evm::execute_evm_bytecode(b, &[], 5_000_000) {
                live.push(format!("EVM={} ({} gas)", r.return_code, r.gas_used));
            }
        }
        if !live.is_empty() {
            let _ = writeln!(&mut out, "; Live In-Browser VMs   : {}", live.join(" | "));
        }
    }

    if let Ok(b) = &sbpf {
        if let Ok(dis) = bpf::disassemble_bpf_elf(b, 28) {
            out.push('\n');
            out.push_str(&dis);
        }
    }
    if let Ok(b) = &evm_bin {
        out.push('\n');
        out.push_str(&evm::disassemble_evm_bytecode(b, 22));
        out.push_str("\n; Keccak-256 ABI JSON:\n");
        out.push_str(&evm::emit_evm_abi_json(ir));
    }

    out
}

fn format_val(v: &Val) -> String {
    match v {
        Val::Int(n) => n.to_string(),
        Val::Float(f) => format!("{f:.6}"),
        Val::Bool(b) => b.to_string(),
        Val::Str(s) => s.clone(),
        Val::Void => "void".to_string(),
        other => format!("{other:?}"),
    }
}

fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write;
                let _ = write!(&mut out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

/// Allocate `len` bytes in linear memory for JS host string passing.
#[no_mangle]
pub extern "C" fn apsis_alloc(len: usize) -> *mut u8 {
    let Ok(layout) = Layout::from_size_align(len.max(1), 1) else {
        return std::ptr::null_mut();
    };
    unsafe { alloc(layout) }
}

/// Free a buffer previously allocated by `apsis_alloc`.
///
/// # Safety
/// `ptr` must have been allocated by `apsis_alloc(len)`.
#[no_mangle]
pub unsafe extern "C" fn apsis_free(ptr: *mut u8, len: usize) {
    if !ptr.is_null() {
        if let Ok(layout) = Layout::from_size_align(len.max(1), 1) {
            unsafe { dealloc(ptr, layout) };
        }
    }
}

/// Compile, SMT-verify, run on ApsisVM, and synthesize multi-target inspector views.
/// Returns a packed `u64`: `(out_ptr << 32) | out_len` pointing to UTF-8 JSON.
///
/// # Safety
/// `ptr..ptr+len` must be valid UTF-8 bytes in WASM linear memory.
#[no_mangle]
pub unsafe extern "C" fn apsis_check_and_run(ptr: *const u8, len: usize) -> u64 {
    let slice = unsafe { std::slice::from_raw_parts(ptr, len) };
    let src = std::str::from_utf8(slice).unwrap_or("");
    let json = check_and_run_json(src);
    pack_json(&json)
}

/// Run all @test functions and return packed UTF-8 JSON as in apsis_check_and_run.
///
/// # Safety
/// `ptr..ptr+len` must be valid UTF-8 bytes in WASM linear memory.
#[no_mangle]
pub unsafe extern "C" fn apsis_test(ptr: *const u8, len: usize) -> u64 {
    let slice = unsafe { std::slice::from_raw_parts(ptr, len) };
    pack_json(&test_json(std::str::from_utf8(slice).unwrap_or("")))
}

/// Compile the current editor contents without executing them. Keep the same
/// packed JSON ownership convention as the other browser compiler operations.
///
/// # Safety
/// `ptr..ptr+len` must be valid bytes in WASM linear memory.
#[no_mangle]
pub unsafe extern "C" fn apsis_qemu_virt(ptr: *const u8, len: usize) -> u64 {
    let bytes = unsafe { std::slice::from_raw_parts(ptr, len) };
    pack_json(&firmware_json(std::str::from_utf8(bytes).unwrap_or("")))
}

fn firmware_json(source: &str) -> String {
    let (ast, _) = match check_source(source) {
        Ok(v) => v,
        Err(ds) => return diagnostics_json(&ds),
    };
    match apsis_codegen::riscv64::emit_qemu_virt(&lower_module(&ast)) {
        Ok(bin) => format!(r#"{{"ok":true,"hex":"{}"}}"#, hex_bytes(&bin)),
        Err(e) => format!(r#"{{"ok":false,"error":"{}"}}"#, escape_json(&e)),
    }
}

/// Return the exact sources used by `apsis test std`, keyed by module name.
/// The caller frees the packed UTF-8 JSON with `apsis_free`.
#[no_mangle]
pub extern "C" fn apsis_std_test_sources() -> u64 {
    let entries: Vec<_> = apsis_ir::stdlib_tests::SUITES
        .iter()
        .map(|(name, source)| format!(r#""{}":"{}""#, escape_json(name), escape_json(source)))
        .collect();
    pack_json(&format!("{{{}}}", entries.join(",")))
}

/// Build a sample object and its binder inputs entirely in browser memory.
///
/// # Safety
/// `ptr` must address `len` readable bytes for the duration of this call.
#[no_mangle]
pub unsafe extern "C" fn apsis_zos_kit(ptr: *const u8, len: usize, example: u32) -> u64 {
    let bytes = unsafe { std::slice::from_raw_parts(ptr, len) };
    match zos_kit(std::str::from_utf8(bytes).unwrap_or(""), example) {
        Ok(json) => pack_json(&json),
        Err(e) => pack_json(&format!(r#"{{"ok":false,"error":"{}"}}"#, escape_json(&e))),
    }
}

fn zos_kit(prefix: &str, example: u32) -> Result<String, String> {
    use apsis_codegen::zos;
    let (source, member, entry) = match example {
        0 => (
            include_str!("../../../examples/88_zos_reconcile.apsis"),
            "APSBATCH",
            None,
        ),
        1 => (
            include_str!("../../../examples/86_cobol_settlement.apsis"),
            "APSSETTL",
            Some("settle_chf"),
        ),
        2 => (
            include_str!("../../../examples/86_cobol_settlement.apsis"),
            "APSXP64",
            Some("settle_chf"),
        ),
        3 => (
            include_str!("../../../examples/86_cobol_settlement.apsis"),
            "APSOS64",
            Some("settle_chf"),
        ),
        _ => return Err("unknown z/OS example".into()),
    };
    let linkage = if example == 2 {
        zos::Linkage::Xplink64
    } else if example == 3 {
        zos::Linkage::Os64
    } else {
        zos::Linkage::Os31
    };
    let jcl = zos::binder_jcl_with_linkage(member, prefix, entry.is_some(), linkage)?;
    let (ast, _) = check_source(source).map_err(|_| "invalid bundled source")?;
    let obj = zos::emit_with_linkage(&lower_module(&ast), entry, member, linkage)?;
    Ok(format!(
        r#"{{"ok":true,"member":"{member}","hex":"{}","jcl":"{}","copybook":"{}","header":"{}","dsect":"{}"}}"#,
        hex_bytes(&obj.bytes),
        escape_json(&jcl),
        escape_json(obj.copybook.as_deref().unwrap_or("")),
        escape_json(obj.c_header.as_deref().unwrap_or("")),
        escape_json(obj.dsect.as_deref().unwrap_or(""))
    ))
}

/// Run only the bundled, in-memory accounts deck. The browser has no
/// external database adapter, arbitrary module loader or submission path.
#[no_mangle]
pub extern "C" fn apsis_payment_job(debit: u32, scenario: u32) -> u64 {
    match payment_job(debit, scenario) {
        Ok(json) => pack_json(&json),
        Err(e) => pack_json(&format!(r#"{{"ok":false,"error":"{}"}}"#, escape_json(&e))),
    }
}

fn payment_job(debit: u32, scenario: u32) -> Result<String, String> {
    use apsis_core::cobol::{lift_job_source, load_module_source};
    use apsis_ir::job::{self, Host};
    if debit > 49950 || scenario > 2 {
        return Err("invalid payment scenario".into());
    }
    let mut deck = include_str!("../../../examples/cobol/accounts.jcl").to_owned();
    if scenario == 2 {
        deck=deck.replace("//AUDIT", "//REPEAT EXEC PGM=PAYMENT,COND=(0,NE)\n//LEDGER DD DSN=DEMO.ACCOUNTS,DISP=OLD\n//AUDIT");
    }
    let expected = 50000 - debit - if debit > 0 { 50 } else { 0 };
    let pay = include_str!("../../../examples/cobol/pay.cbl").replace(
        "value 125.",
        &format!("value {}.{:02}.", debit / 100, debit % 100),
    );
    let audit = include_str!("../../../examples/cobol/audit.cbl").replace(
        "374.50",
        &format!("{}.{:02}", expected / 100, expected % 100),
    );
    let mut programs = std::collections::BTreeMap::new();
    for (name, src) in [
        ("INIT", include_str!("../../../examples/cobol/init.cbl")),
        ("PAYMENT", &pay),
        ("CHECKBAL", &audit),
    ] {
        programs.insert(
            name.to_string(),
            job::compile(&lift_job_source(src)?.source)?,
        );
    }
    let mut host = Host::default();
    if scenario != 1 {
        let (id, sig, module) = load_module_source(
            include_str!("../../../examples/cobol/settle.cbl"),
            "CLOSING-CHF",
        )?;
        host.register(id, sig, module)?;
    }
    let mut log = vec![];
    let rc = job::execute(&mut host, job::jcl::parse(&deck)?, &programs, |line| {
        log.push(line.to_string())
    })?;
    let row = host
        .catalog
        .tables
        .get("KS:DEMO.ACCOUNTS")
        .and_then(|t| t.rows.get(&42))
        .ok_or("missing account")?;
    let hex = hex_bytes(row);
    let balance = hex
        .get(10..21)
        .and_then(|s| s.parse::<u32>().ok())
        .ok_or("invalid packed amount")?;
    let postings = host
        .catalog
        .tables
        .get("SQL:POSTINGS")
        .map_or(0, |t| t.rows.len());
    Ok(format!(
        r#"{{"ok":true,"rc":{rc},"log":"{}","balance":{balance},"postings":{postings},"record":"{hex}"}}"#,
        escape_json(&log.join("\n"))
    ))
}

#[test]
fn payments_run_with_real_job_services() {
    for (debit, scenario, balance, rc) in [
        (12500, 0, 37450, 0),
        (0, 0, 50000, 0),
        (49950, 0, 0, 0),
        (500, 1, 50000, 8),
        (100, 2, 49850, 12),
    ] {
        let result = payment_job(debit, scenario).unwrap();
        assert!(
            result.contains(&format!("\"balance\":{balance},"))
                && result.contains(&format!("\"rc\":{rc},")),
            "{result}"
        );
    }
    assert!(payment_job(50000, 0).is_err());
}

fn pack_json(json: &str) -> u64 {
    let bytes = json.as_bytes();
    let out = apsis_alloc(bytes.len());
    if !out.is_null() {
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), out, bytes.len()) };
    }
    ((out as u64) << 32) | (bytes.len() as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boot_image_matches_cli_and_reports_invalid_entries() {
        let source = include_str!("../../../examples/85_boot_inference.apsis");
        let (ast, _) = check_source(source).unwrap();
        let image = apsis_codegen::riscv64::emit_qemu_virt(&lower_module(&ast)).unwrap();
        assert_eq!(
            firmware_json(source),
            format!(r#"{{"ok":true,"hex":"{}"}}"#, hex_bytes(&image))
        );
        assert!(firmware_json("fn main(x:i64) -> i64 { return x }").contains("parameterless"));
        assert!(firmware_json("fn main(").contains(r#""ok":false"#));
    }

    #[test]
    fn runs_const_fn_and_contracts_and_emits_all_five_inspector_tabs() {
        let src = r#"
            const fn sq(x: i64) -> i64 { return x * x }
            fn checked_add(a: i64, b: i64) -> i64
                requires a >= 0 && b >= 0
                ensures |r| r >= a
            {
                return a + b
            }
            fn main() -> i64 { return comptime { sq(6) } + checked_add(2, 4) }
        "#;
        let out = check_and_run_json(src);
        assert!(out.contains("\"ok\":true"), "got {out}");
        assert!(out.contains("\"result\":\"42\""), "got {out}");
        assert!(
            out.contains("Linux ARM64 ELF64"),
            "missing native tab: {out}"
        );
        assert!(
            out.contains("windows-arm64=42") && out.contains("freestanding-x86_64=42"),
            "got {out}"
        );
        assert!(out.contains("WebGPU WGSL 1.0"), "missing gpu tab: {out}");
        assert!(
            out.contains("SMT-LIB2 Obligation"),
            "missing smt tab: {out}"
        );
        assert!(
            out.contains("Solana sBPF (.so)") && out.contains("Ethereum EVM (.bin)"),
            "missing chain tab: {out}"
        );
    }

    #[test]
    fn playground_tests_report_failures_without_running_main() {
        let out = test_json(
            r#"
            import std.testing
            @test fn good() { assert_eq_str("x", "x") }
            @test fn bad() { assert_near_f64(1.0, 1.5, 0.1) }
        "#,
        );
        assert!(out.contains(r#""passed":1,"failed":1"#), "{out}");
        assert!(out.contains("assertion failed in assert_near_f64"), "{out}");
        assert!(test_json("fn main() {}").contains(r#""tests":[]"#));
    }

    #[test]
    fn reports_smt_precondition_error_as_json() {
        let src = r#"
            fn thrust(p: i64) -> i64 requires p >= 0 { return p }
            fn main() -> i64 { return thrust(-1) }
        "#;
        let out = check_and_run_json(src);
        assert!(out.contains("\"ok\":false"), "got {out}");
        assert!(out.contains("E0507"), "got {out}");
        assert!(
            out.contains("\"diagnostics\":[{\"code\":\"E0507\",\"line\":"),
            "missing structured diagnostics: {out}"
        );
    }
}
