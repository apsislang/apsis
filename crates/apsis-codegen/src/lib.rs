pub mod arm64;
pub mod arm64_emu;
pub mod bin_lift;
pub mod bpf;
pub mod concurrency;
pub mod elf;
pub mod evm;
pub mod gpu;
pub mod macho;
mod pe;
pub mod qasm;
pub mod qir;
pub mod r1cs;
pub mod regalloc;
pub mod riscv64;
pub mod rv64_emu;
pub mod sha256;
pub mod wasm;
pub mod x86_64;
pub mod x86_64_emu;
pub mod zos;

use apsis_ir::IrModule;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Target {
    MacosArm64,
    IosArm64,
    AndroidArm64,
    LinuxArm64,
    LinuxX86_64,
    WindowsX86_64,
    WindowsArm64,
    LinuxRiscv64,
    FreestandingArm64,
    FreestandingX86_64,
    FreestandingRiscv64,
    Wasm32,
    WasiP1,
    NvidiaPtx,
    AppleMetal,
    VulkanSpirv,
    WebGpuWgsl,
    OpenQasm3,
    Qir,
    ZkR1cs,
    SolanaSbpf,
    LinuxEbpf,
    Evm,
    ZkvmRiscv64,
    WasmContract,
    ZosS390x,
}

impl Target {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "zos-s390x" | "s390x-ibm-zos" => Some(Self::ZosS390x),
            "macos-arm64" | "aarch64-apple-darwin" | "native" => Some(Self::MacosArm64),
            "ios-arm64" | "aarch64-apple-ios" | "ios" => Some(Self::IosArm64),
            "android-arm64" | "aarch64-linux-android" | "android" => Some(Self::AndroidArm64),
            "linux-arm64" | "aarch64-unknown-linux" | "elf-arm64" => Some(Self::LinuxArm64),
            "linux-x86_64" | "x86_64-unknown-linux" | "elf-x86_64" => Some(Self::LinuxX86_64),
            "windows-arm64" | "aarch64-pc-windows" | "aarch64-pc-windows-msvc" | "win-arm64" => {
                Some(Self::WindowsArm64)
            }
            "freestanding-x86_64" | "x86_64-none" | "x86_64-unknown-none" => {
                Some(Self::FreestandingX86_64)
            }
            "windows-x86_64" | "x86_64-pc-windows" | "win64" | "pe" => Some(Self::WindowsX86_64),
            "linux-riscv64" | "riscv64-unknown-linux" | "elf-riscv64" => Some(Self::LinuxRiscv64),
            "freestanding-arm64" | "aarch64-none" => Some(Self::FreestandingArm64),
            "freestanding-riscv64" | "riscv64-none" => Some(Self::FreestandingRiscv64),
            "wasm32" | "wasm" => Some(Self::Wasm32),
            "wasip1" | "wasm32-wasip1" | "wasi" => Some(Self::WasiP1),
            "ptx" | "cuda" | "nvidia-ptx" => Some(Self::NvidiaPtx),
            "metal" | "msl" | "apple-metal" => Some(Self::AppleMetal),
            "spirv" | "spv" | "vulkan-spirv" => Some(Self::VulkanSpirv),
            "wgsl" | "webgpu" | "webgpu-wgsl" => Some(Self::WebGpuWgsl),
            "qasm3" | "qasm" | "openqasm" => Some(Self::OpenQasm3),
            "qir" | "qir1" | "qir-ll" => Some(Self::Qir),
            "r1cs" | "zk" | "zk-r1cs" => Some(Self::ZkR1cs),
            "solana-sbpf" | "solana" | "sbpf" | "sbf" => Some(Self::SolanaSbpf),
            "ebpf" | "linux-ebpf" | "bpf" | "xdp" => Some(Self::LinuxEbpf),
            "evm" | "ethereum" | "evm-bin" => Some(Self::Evm),
            "zkvm-rv64" | "polkavm" | "sp1" | "risc0" | "zkvm" => Some(Self::ZkvmRiscv64),
            "wasm-contract" | "soroban" | "cosmwasm" | "near-wasm" => Some(Self::WasmContract),
            _ => None,
        }
    }

    pub fn host_default() -> Self {
        if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            Self::MacosArm64
        } else if cfg!(all(target_os = "windows", target_arch = "aarch64")) {
            Self::WindowsArm64
        } else if cfg!(all(target_os = "linux", target_arch = "aarch64")) {
            Self::LinuxArm64
        } else if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
            Self::LinuxX86_64
        } else {
            Self::Wasm32
        }
    }

    pub fn default_extension(self) -> &'static str {
        match self {
            Self::MacosArm64
            | Self::IosArm64
            | Self::AndroidArm64
            | Self::LinuxArm64
            | Self::LinuxX86_64
            | Self::LinuxRiscv64 => "",
            Self::WindowsX86_64 | Self::WindowsArm64 => "exe",
            Self::FreestandingArm64 | Self::FreestandingX86_64 | Self::FreestandingRiscv64 => "bin",
            Self::Wasm32 | Self::WasiP1 => "wasm",
            Self::NvidiaPtx => "ptx",
            Self::AppleMetal => "metal",
            Self::VulkanSpirv => "spv",
            Self::WebGpuWgsl => "wgsl",
            Self::OpenQasm3 => "qasm",
            Self::Qir => "ll",
            Self::ZkR1cs => "r1cs.json",
            Self::SolanaSbpf => "so",
            Self::LinuxEbpf => "o",
            Self::Evm => "evm.bin",
            Self::ZkvmRiscv64 => "zkvm.elf",
            Self::WasmContract => "contract.wasm",
            Self::ZosS390x => "obj",
        }
    }

    pub fn is_host_executable(self) -> bool {
        matches!(
            self,
            Self::MacosArm64
                | Self::IosArm64
                | Self::AndroidArm64
                | Self::LinuxArm64
                | Self::LinuxX86_64
                | Self::LinuxRiscv64
        )
    }
}

pub(crate) fn build_live_spill_map(
    f: &apsis_ir::IrFunction,
    plan: &regalloc::RegAllocPlan,
) -> (Vec<u32>, usize) {
    use apsis_ir::{OpCode, ValueId};
    let mut is_live = vec![false; f.ops.len()];
    for bb in &f.blocks {
        for &vid in &bb.insts {
            if let Some(slot) = is_live.get_mut(vid as usize) {
                *slot = true;
            }
        }
    }
    let mut spill_map = vec![0u32; f.ops.len()];
    let mut num_spills = 0usize;
    for (idx, op) in f.ops.iter().enumerate() {
        let vid = idx as ValueId;
        if is_live[idx]
            && plan.reg_of(vid).is_none()
            && !matches!(
                op.opcode,
                OpCode::Nop | OpCode::Jump | OpCode::BranchIf | OpCode::Ret | OpCode::RetVoid
            )
        {
            spill_map[idx] = num_spills as u32;
            num_spills += 1;
        }
    }
    (spill_map, num_spills)
}

fn compute_fn_own_stack_bytes(f: &apsis_ir::IrFunction, target: Target) -> Result<usize, String> {
    use apsis_ir::OpCode;

    let arr_elems: usize = f.arrays.iter().map(Vec::len).sum();
    let mut arena_qwords: usize = 0;
    for op in &f.ops {
        if matches!(op.opcode, OpCode::Call | OpCode::EffectCall) {
            let c = &f.calls[op.a as usize];
            if matches!(c.callee.as_str(), "arena_new" | "place_sram" | "place_dram")
                && c.args.len() == 1
            {
                let cap_op = f.ops[c.args[0] as usize];
                if cap_op.opcode == OpCode::ConstInt {
                    let cap = f.int_pool[cap_op.a as usize].max(0) as usize;
                    arena_qwords += 2 + cap;
                }
            } else if c.callee == "budget_new" && c.args.len() == 1 {
                arena_qwords += 1;
            }
        }
    }

    let count_spills = |plan: &regalloc::RegAllocPlan| -> usize { build_live_spill_map(f, plan).1 };

    match target {
        Target::MacosArm64
        | Target::IosArm64
        | Target::AndroidArm64
        | Target::LinuxArm64
        | Target::WindowsArm64
        | Target::FreestandingArm64 => {
            let has_calls = f.ops.iter().any(|op| match op.opcode {
                OpCode::Call => {
                    let callee = f.calls[op.a as usize].callee.as_str();
                    !matches!(
                        callee,
                        "arena_new"
                            | "arena_push"
                            | "arena_get"
                            | "arena_set"
                            | "arena_len"
                            | "arena_cap"
                            | "arena_reset"
                            | "arena_free"
                            | "place_sram"
                            | "place_dram"
                            | "place_push"
                            | "place_get"
                            | "place_set"
                            | "place_len"
                            | "place_cap"
                            | "place_reset"
                            | "place_free"
                            | "budget_new"
                            | "budget_try_spend"
                            | "budget_spend"
                            | "budget_remaining"
                            | "budget_close"
                            | "i64_to_f64"
                            | "f64_to_i64"
                    )
                }
                OpCode::EffectCall | OpCode::VerifyOr | OpCode::PushHandler => true,
                _ => false,
            });
            let max_param = f
                .blocks
                .first()
                .and_then(|b0| {
                    b0.insts
                        .iter()
                        .filter_map(|&vid| {
                            let op = f.ops[vid as usize];
                            (op.opcode == OpCode::Param).then_some(op.a)
                        })
                        .max()
                })
                .map(|m| (m + 1) as u8)
                .unwrap_or(0);
            let mut avail: Vec<u8> = Vec::with_capacity(20);
            if !has_calls {
                avail.extend_from_slice(&[12, 13, 14, 15]);
                for r in max_param.max(1)..=7 {
                    avail.push(r);
                }
            }
            avail.extend_from_slice(&[19, 20, 21, 22, 23, 24, 25, 26, 27, 28]);
            let plan = regalloc::allocate_registers_opts(f, &avail, true);
            let saved = plan.used_regs.iter().filter(|&&r| r >= 19).count();
            let spills = count_spills(&plan);
            let qwords = 2 + saved + (f.num_locals as usize) + spills + arr_elems + arena_qwords;
            Ok(qwords.div_ceil(2) * 16)
        }
        Target::LinuxX86_64 | Target::WindowsX86_64 | Target::FreestandingX86_64 => {
            let plan = regalloc::allocate_registers(f, &[3, 12, 13, 14, 15]);
            let saved = plan.used_regs.len();
            let spills = count_spills(&plan);
            // Include 16 bytes for x86_64 `call` return address (8 B) + `push rbp` (8 B).
            let k0 = saved + (f.num_locals as usize) + spills;
            let body_qwords = (k0 + arr_elems + arena_qwords).div_ceil(2) * 2;
            Ok((2 + body_qwords) * 8)
        }
        Target::LinuxRiscv64 | Target::FreestandingRiscv64 | Target::ZkvmRiscv64 => {
            let plan =
                regalloc::allocate_registers(f, &[9, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27]);
            let saved = plan.used_regs.len();
            let spills = count_spills(&plan);
            let qwords = 2 + saved + (f.num_locals as usize) + spills + arr_elems + arena_qwords;
            Ok(qwords.div_ceil(2) * 16)
        }
        Target::ZosS390x => Ok(zos::frame_bytes(f)),
        Target::SolanaSbpf | Target::LinuxEbpf => bpf::compute_bpf_fn_frame_bytes(f),
        _ => Ok(0),
    }
}

/// Computes `(own_prologue_frame_bytes, max_transitive_call_stack_bytes)` for every function in
/// `module` on `target`, and returns an `[E0414]` error if any function annotated with
/// `@envelope(max_stack: N_B)` exceeds its declared hardware stack ceiling or enters recursion.
pub fn compute_target_stack_usage(
    module: &IrModule,
    target: Target,
) -> Result<std::collections::BTreeMap<String, (usize, usize)>, String> {
    use apsis_ir::OpCode;
    use std::collections::{BTreeMap, BTreeSet};

    let mut own_map: BTreeMap<String, usize> = BTreeMap::new();
    let mut callees_map: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let defined: BTreeSet<String> = module.functions.iter().map(|f| f.name.clone()).collect();

    for f in &module.functions {
        own_map.insert(f.name.clone(), compute_fn_own_stack_bytes(f, target)?);
        let mut cs = BTreeSet::new();
        for op in &f.ops {
            if matches!(op.opcode, OpCode::Call | OpCode::EffectCall) {
                let cname = &f.calls[op.a as usize].callee;
                if defined.contains(cname) {
                    cs.insert(cname.clone());
                }
            }
        }
        callees_map.insert(f.name.clone(), cs);
    }

    fn dfs_stack(
        name: &str,
        own_map: &BTreeMap<String, usize>,
        callees_map: &BTreeMap<String, BTreeSet<String>>,
        memo: &mut BTreeMap<String, Option<usize>>,
        visiting: &mut BTreeSet<String>,
    ) -> Option<usize> {
        if let Some(&cached) = memo.get(name) {
            return cached;
        }
        if !visiting.insert(name.to_string()) {
            return None; // cycle -> unbounded stack
        }
        let own = own_map.get(name).copied().unwrap_or(0);
        let mut max_child = 0usize;
        if let Some(children) = callees_map.get(name) {
            for ch in children {
                let c_depth = dfs_stack(ch, own_map, callees_map, memo, visiting)?;
                max_child = max_child.max(c_depth);
            }
        }
        visiting.remove(name);
        let total = own.saturating_add(max_child);
        memo.insert(name.to_string(), Some(total));
        Some(total)
    }

    let mut memo: BTreeMap<String, Option<usize>> = BTreeMap::new();
    let mut out: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for f in &module.functions {
        let mut visiting = BTreeSet::new();
        let own = own_map.get(&f.name).copied().unwrap_or(0);
        match dfs_stack(&f.name, &own_map, &callees_map, &mut memo, &mut visiting) {
            Some(trans) => {
                if let Some(limit) = f.max_stack_bytes {
                    if (trans as u64) > limit {
                        return Err(format!(
                            "[E0414] backend stack envelope exceeded on `{target:?}`: `{}` requires {trans} B worst-case machine stack (own prologue frame {own} B) > `@envelope(max_stack: {limit}_B)`",
                            f.name
                        ));
                    }
                }
                out.insert(f.name.clone(), (own, trans));
            }
            None => {
                if let Some(limit) = f.max_stack_bytes {
                    return Err(format!(
                        "[E0414] backend stack envelope violated on `{target:?}`: `{}` (`@envelope(max_stack: {limit}_B)`) participates in recursion (unbounded hardware stack)",
                        f.name
                    ));
                }
                out.insert(f.name.clone(), (own, usize::MAX));
            }
        }
    }
    Ok(out)
}

// These entrypoints have no host runtime. Never encode Linux syscalls in their images.
fn validate_standalone_entry(module: &IrModule, target: Target) -> Result<(), String> {
    use apsis_ir::OpCode;
    let main = module
        .functions
        .iter()
        .find(|f| f.name == "main")
        .ok_or("module has no `main` entrypoint")?;
    if !main.params.is_empty() {
        return Err(format!("{target:?} requires a parameterless `main`"));
    }
    for f in &module.functions {
        for &id in f.blocks.iter().flat_map(|bb| &bb.insts) {
            let op = f.ops[id as usize];
            if matches!(op.opcode, OpCode::Call | OpCode::EffectCall) {
                let name = f.calls[op.a as usize].callee.as_str();
                if matches!(
                    name,
                    "print_i64"
                        | "print_str"
                        | "cli_argc"
                        | "cli_arg_arena_u8"
                        | "fs_exists"
                        | "fs_write_str"
                        | "fs_read_byte"
                        | "fs_read_len"
                        | "fs_read_arena_u8"
                        | "fs_write_arena_u32"
                        | "fs_write_arena_u8"
                        | "fs_read_path_arena_u8"
                        | "fs_write_path_arena_u8"
                ) {
                    return Err(format!(
                        "{target:?} does not support host I/O (`{name}` in `{}`)",
                        f.name
                    ));
                }
            }
        }
    }
    Ok(())
}

pub fn emit_target_binary(module: &IrModule, target: Target) -> Result<Vec<u8>, String> {
    if let Some(e) = module.lowering_errors.first() {
        return Err(e.clone());
    }
    match target {
        Target::MacosArm64 => {
            let m = concurrency::lower_structured_concurrency(module)?;
            compute_target_stack_usage(&m, target)?;
            macho::emit_macos_arm64_macho(&m)
        }
        Target::IosArm64 => {
            let m = concurrency::lower_structured_concurrency(module)?;
            compute_target_stack_usage(&m, target)?;
            macho::emit_ios_arm64_macho(&m)
        }
        Target::AndroidArm64 | Target::LinuxArm64 => {
            let m = concurrency::lower_structured_concurrency(module)?;
            compute_target_stack_usage(&m, target)?;
            elf::emit_linux_arm64_elf(&m)
        }
        Target::LinuxX86_64 => {
            let m = concurrency::lower_structured_concurrency(module)?;
            compute_target_stack_usage(&m, target)?;
            x86_64::emit_linux_x86_64_elf(&m)
        }
        Target::WindowsArm64 | Target::FreestandingX86_64 => {
            let mut m = concurrency::lower_structured_concurrency(module)?;
            compute_target_stack_usage(&m, target)?;
            apsis_ir::prune_unreachable_functions(&mut m, &["main"]);
            validate_standalone_entry(&m, target)?;
            if target == Target::WindowsArm64 {
                arm64::emit_windows_arm64_pe(&m)
            } else {
                x86_64::emit_freestanding_x86_64(&m)
            }
        }
        Target::WindowsX86_64 => {
            let m = concurrency::lower_structured_concurrency(module)?;
            compute_target_stack_usage(&m, target)?;
            x86_64::emit_windows_x86_64_pe(&m)
        }
        Target::LinuxRiscv64 => {
            let m = concurrency::lower_structured_concurrency(module)?;
            compute_target_stack_usage(&m, target)?;
            riscv64::emit_linux_riscv64_elf(&m)
        }
        Target::FreestandingArm64 => {
            let m = concurrency::lower_structured_concurrency(module)?;
            compute_target_stack_usage(&m, target)?;
            arm64::emit_freestanding_arm64(&m)
        }
        Target::FreestandingRiscv64 => {
            let m = concurrency::lower_structured_concurrency(module)?;
            compute_target_stack_usage(&m, target)?;
            riscv64::emit_freestanding_riscv64(&m)
        }
        Target::Wasm32 => {
            let m = concurrency::lower_structured_concurrency(module)?;
            wasm::emit_wasm_module(&m)
        }
        Target::WasiP1 => {
            let m = concurrency::lower_structured_concurrency(module)?;
            wasm::emit_wasip1_module(&m)
        }
        Target::NvidiaPtx => gpu::emit_nvidia_ptx(module).map(String::into_bytes),
        Target::AppleMetal => gpu::emit_apple_metal(module).map(String::into_bytes),
        Target::VulkanSpirv => gpu::emit_vulkan_spirv(module),
        Target::WebGpuWgsl => gpu::emit_webgpu_wgsl(module).map(String::into_bytes),
        Target::OpenQasm3 => Ok(qasm::emit_openqasm3(module).into_bytes()),
        Target::Qir => Ok(qir::emit_qir(module).into_bytes()),
        Target::ZkR1cs => r1cs::emit_zk_r1cs(module).map(String::into_bytes),
        Target::SolanaSbpf => {
            let m = concurrency::lower_structured_concurrency(module)?;
            compute_target_stack_usage(&m, target)?;
            bpf::emit_solana_sbpf_elf(&m)
        }
        Target::LinuxEbpf => {
            let m = concurrency::lower_structured_concurrency(module)?;
            compute_target_stack_usage(&m, target)?;
            bpf::emit_linux_ebpf_obj(&m)
        }
        Target::Evm => {
            let m = concurrency::lower_structured_concurrency(module)?;
            evm::emit_evm_bytecode(&m)
        }
        Target::ZkvmRiscv64 => {
            let m = concurrency::lower_structured_concurrency(module)?;
            compute_target_stack_usage(&m, target)?;
            riscv64::emit_zkvm_riscv64_elf(&m)
        }
        Target::ZosS390x => zos::emit(module, None, zos::DEFAULT_MEMBER).map(|o| o.bytes),
        Target::WasmContract => {
            let m = concurrency::lower_structured_concurrency(module)?;
            wasm::emit_wasm_contract_module(&m)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use apsis_core::check_source;
    use apsis_ir::lower_module;

    #[test]
    fn windows_arm64_and_freestanding_x86_64_execute_standalone_code() {
        let (ast, _) = check_source(
            r#"
            fn accumulate(n: i64) -> i64 {
                mut i := 0
                mut acc := 0.0
                while i < n {
                    acc += i64_to_f64(i) * 2.0
                    i += 1
                }
                return f64_to_i64(acc)
            }
            fn main() -> i64 { return accumulate(7) }
        "#,
        )
        .unwrap();
        let ir = lower_module(&ast);
        let win = Target::WindowsArm64;
        let raw = Target::FreestandingX86_64;
        for name in ["windows-arm64", "aarch64-pc-windows-msvc", "win-arm64"] {
            assert_eq!(Target::parse(name), Some(win));
        }
        for name in ["freestanding-x86_64", "x86_64-none", "x86_64-unknown-none"] {
            assert_eq!(Target::parse(name), Some(raw));
        }
        assert_eq!(win.default_extension(), "exe");
        assert_eq!(raw.default_extension(), "bin");
        let pe = emit_target_binary(&ir, win).unwrap();
        let image = emit_target_binary(&ir, raw).unwrap();
        assert_eq!(pe, emit_target_binary(&ir, win).unwrap());
        assert_eq!(image, emit_target_binary(&ir, raw).unwrap());
        assert_eq!(&pe[0x84..0x86], &0xaa64u16.to_le_bytes());
        assert_eq!(&pe[0x98 + 68..0x98 + 70], &3u16.to_le_bytes());
        assert!(x86_64_emu::run_windows_x86_64_pe(&pe, 10000).is_err());
        assert_eq!(arm64_emu::execute_windows_arm64_pe(&pe, 10000).unwrap(), 42);
        assert_eq!(image[0], 0xe8);
        assert_eq!(&image[5..8], &[0xf4, 0xeb, 0xfd]);
        assert_eq!(
            x86_64_emu::execute_freestanding_x86_64(&image, 10000).unwrap(),
            42
        );
        for target in [win, raw] {
            assert!(compute_target_stack_usage(&ir, target).unwrap()["main"].0 > 0);
        }
    }

    #[test]
    fn standalone_targets_reject_host_io_and_missing_entry() {
        for (src, expected) in [
            (
                "fn main() -> i64 with !IO { print_i64(1)\n return 0 }",
                "print_i64",
            ),
            ("fn helper() -> i64 { return 42 }", "main"),
            ("fn main(n: i64) -> i64 { return n }", "parameterless"),
        ] {
            let (ast, _) = check_source(src).unwrap();
            let ir = lower_module(&ast);
            for target in [Target::WindowsArm64, Target::FreestandingX86_64] {
                let err = emit_target_binary(&ir, target).unwrap_err();
                assert!(err.contains(expected), "{err}");
            }
        }
    }

    fn compile_and_emulate_rv64(src: &str) -> Result<i64, String> {
        let (ast, _) = check_source(src).map_err(|e| format!("{e:?}"))?;
        let ir = lower_module(&ast);
        let image = emit_target_binary(&ir, Target::FreestandingRiscv64)?;
        let mut emu = rv64_emu::Rv64Emu::new(&image, 1 << 20);
        emu.run(5_000_000)
    }

    #[test]
    fn executes_freestanding_riscv64_firmware_in_emulator() {
        let fib = r#"
            fn fib(n: i64) -> i64 {
                if n <= 1 { return n } else { return fib(n - 1) + fib(n - 2) }
            }
            fn main() -> i64 { return fib(15) }
        "#;
        assert_eq!(compile_and_emulate_rv64(fib).unwrap(), 610);

        let loops = r#"
            fn main() -> i64 {
                mut acc := 0
                mut i := 1
                while i <= 10 {
                    if i % 2 == 0 { acc += i * 3 } else { acc -= i / 2 }
                    i += 1
                }
                return acc
            }
        "#;
        // even i -> 3*(2+4+6+8+10) = 90 ; odd i -> 0+1+2+3+4 = 10 ; 90 - 10 = 80
        assert_eq!(compile_and_emulate_rv64(loops).unwrap(), 80);

        let big = "fn main() -> i64 { return 123456789012345 }";
        assert_eq!(compile_and_emulate_rv64(big).unwrap(), 123_456_789_012_345);

        let neg = r#"
            fn id(x: i64) -> i64 { return x }
            fn main() -> i64 { return id(-9876543210) }
        "#;
        assert_eq!(compile_and_emulate_rv64(neg).unwrap(), -9_876_543_210);
    }

    fn find_node() -> Option<std::path::PathBuf> {
        if std::process::Command::new("node")
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success())
        {
            return Some(std::path::PathBuf::from("node"));
        }
        if let Ok(home) = std::env::var("HOME") {
            let fnm =
                std::path::PathBuf::from(home).join(".local/share/fnm/aliases/default/bin/node");
            if fnm.exists() {
                return Some(fnm);
            }
        }
        None
    }

    /// Executes emitted `.wasm` in Node's V8 engine when `node` is available (skips otherwise).
    fn run_wasm_in_node(wasm: &[u8], js_body: &str) -> Option<String> {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let node = find_node()?;
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("apsis_wasm_test_{}_{seq}.wasm", std::process::id()));
        std::fs::write(&path, wasm).ok()?;
        let script = format!(
            "const fs=require('fs');WebAssembly.instantiate(fs.readFileSync({:?}),{{}}).then(({{instance}})=>{{const e=instance.exports;{js_body}}}).catch(err=>{{console.log('ERR:'+err.message);}});",
            path.to_string_lossy()
        );
        let out = std::process::Command::new(node)
            .arg("-e")
            .arg(script)
            .output()
            .ok()?;
        let _ = std::fs::remove_file(&path);
        Some(String::from_utf8_lossy(&out.stdout).trim().to_string())
    }

    #[test]
    fn executes_wasm32_module_in_v8_when_node_available() {
        let src = r#"
            fn sq_loss(w: f64, x: f64, target: f64) -> f64 {
                err := w * x - target
                return err * err
            }
            fn sum_odd_squares(n: i64) -> i64 {
                mut acc := 0
                mut i := 1
                while i <= n {
                    if i % 2 == 1 { acc += i * i } else { acc += 0 }
                    i += 1
                }
                return acc
            }
            fn fib(n: i64) -> i64 {
                if n <= 1 { return n } else { return fib(n - 1) + fib(n - 2) }
            }
            fn gated(x: f64, hi: f64) -> f64 {
                lo := 10.0
                c: Claim[f64] = claim(x)
                return c.verify_or(|v| v > lo && v < hi, 7.0)
            }
            fn main() -> f64 {
                return grad_sq_loss(3.0, 4.0, 10.0)
            }
        "#;
        let (ast, _) = check_source(src).expect("check ok");
        let ir = lower_module(&ast);
        let wasm = emit_target_binary(&ir, Target::Wasm32).expect("wasm emit");

        let js = "console.log([e.sq_loss(3,4,10), e.grad_sq_loss(3,4,10), e.sum_odd_squares(9n), e.fib(20n), e.gated(150,200), e.gated(250,200), e.main()].join(','));";
        match run_wasm_in_node(&wasm, js) {
            None => eprintln!("skipping Wasm execution test: `node` not available"),
            Some(out) => {
                // 1+9+25+49+81 = 165 ; fib(20) = 6765 ; dL/dw = 2*(12-10)*4 = 16 ; gated(150)=150, gated(250)=7
                assert_eq!(out, "4,16,165,6765,150,7,16", "V8 execution mismatch");
            }
        }
    }

    #[test]
    fn emits_and_executes_wasip1_module_in_v8_with_stdout() {
        let src = r#"
            type Point = { x: i64, y: i64 }

            fn add_pts(a: Point, b: Point) -> Point {
                return .{ x: a.x + b.x, y: a.y + b.y }
            }

            fn main() -> i64 with !IO {
                p: Point = .{ x: 10, y: 32 }
                q := add_pts(p, .{ x: -10, y: 0 })
                print_str("apsis-wasip1-ok")
                print_i64(q.x + q.y)
                print_i64(-12345)
                return 0
            }
        "#;
        let (ast, _) = check_source(src).expect("check ok");
        let ir = lower_module(&ast);
        let wasm = emit_target_binary(&ir, Target::WasiP1).expect("wasip1 emit");
        assert_eq!(&wasm[..8], b"\0asm\x01\0\0\0");
        assert_eq!(Target::parse("wasip1"), Some(Target::WasiP1));
        assert_eq!(Target::parse("wasm32-wasip1"), Some(Target::WasiP1));

        let Some(node) = find_node() else {
            eprintln!("skipping WASI execution test: `node` not available");
            return;
        };
        let path =
            std::env::temp_dir().join(format!("apsis_wasip1_test_{}.wasm", std::process::id()));
        std::fs::write(&path, &wasm).expect("write wasip1");
        let script = format!(
            concat!(
                "const fs=require('fs');",
                "let out='', exitCode=-1, mem=null;",
                "const imports={{wasi_snapshot_preview1:{{",
                "fd_write(fd,iovs,iovsLen,nwritten){{",
                "  const dv=new DataView(mem.buffer), u8=new Uint8Array(mem.buffer);",
                "  let total=0;",
                "  for(let i=0;i<iovsLen;i++){{",
                "    const ptr=dv.getUint32(iovs+i*8,true), len=dv.getUint32(iovs+i*8+4,true);",
                "    out+=Buffer.from(u8.subarray(ptr,ptr+len)).toString('utf8');",
                "    total+=len;",
                "  }}",
                "  dv.setUint32(nwritten,total,true); return 0;",
                "}},",
                "proc_exit(code){{ exitCode=code; throw new Error('WASI_EXIT'); }}",
                "}}}};",
                "WebAssembly.instantiate(fs.readFileSync({:?}),imports).then(({{instance}})=>{{",
                "  mem=instance.exports.memory;",
                "  try{{ instance.exports._start(); }}catch(e){{ if(e.message!=='WASI_EXIT') throw e; }}",
                "  console.log(JSON.stringify({{out,exitCode}}));",
                "}}).catch(e=>{{ console.error(e); process.exit(1); }});"
            ),
            path.to_string_lossy()
        );
        let out = std::process::Command::new(node)
            .arg("-e")
            .arg(script)
            .output()
            .expect("run node");
        let _ = std::fs::remove_file(&path);
        assert!(
            out.status.success(),
            "node stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
        assert_eq!(
            stdout, r#"{"out":"apsis-wasip1-ok\n32\n-12345\n","exitCode":0}"#,
            "WASI Preview 1 output mismatch"
        );
    }

    #[test]
    fn executes_verify_or_closure_lifting_on_riscv64_emulator() {
        let src = r#"
            fn main() -> i64 {
                lo := 10
                hi := 200
                c1: Claim[i64] = claim(250)
                r1 := c1.verify_or(|v| v > lo && v < hi, 7)
                c2: Claim[i64] = claim(150)
                r2 := c2.verify_or(|v| v > lo && v < hi, 7)
                return r1 * 1000 + r2
            }
        "#;
        assert_eq!(compile_and_emulate_rv64(src).unwrap(), 7150);
    }

    #[test]
    fn rejects_unknown_capture_in_verify_or_closure_explicitly() {
        let src = r#"
            fn main() -> i64 {
                c: Claim[i64] = claim(50)
                return c.verify_or(|v| v < nonexistent_var, 0)
            }
        "#;
        let diagnostics = check_source(src).expect_err("unknown capture must fail checking");
        assert!(diagnostics
            .iter()
            .any(|d| d.kind == "E0216" && d.message.contains("nonexistent_var")));
        // Keep exercising the backend independently with an unchecked AST.
        let ast = apsis_core::parse_source(src).unwrap();
        let ir = lower_module(&ast);
        let err = emit_target_binary(&ir, Target::Wasm32).unwrap_err();
        assert!(
            err.contains("unknown outer identifier"),
            "expected unknown identifier error, got: {err}"
        );
    }

    fn workspace_root() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf()
    }

    fn validate_metal_source(msl: &str, tag: &str) {
        let msl_path =
            std::env::temp_dir().join(format!("apsis_{tag}_{}.metal", std::process::id()));
        let air_path = std::env::temp_dir().join(format!("apsis_{tag}_{}.air", std::process::id()));
        std::fs::write(&msl_path, msl).unwrap();

        // Prefer real Apple `metal` compiler via Xcode when available.
        let xcode_dev = std::path::Path::new("/Applications/Xcode.app/Contents/Developer");
        let metal_res = if xcode_dev.exists() {
            std::process::Command::new("xcrun")
                .env("DEVELOPER_DIR", xcode_dev)
                .args(["-sdk", "macosx", "metal", "-c"])
                .arg(&msl_path)
                .arg("-o")
                .arg(&air_path)
                .output()
                .ok()
        } else {
            None
        };
        let _ = std::fs::remove_file(&msl_path);
        let _ = std::fs::remove_file(&air_path);

        if let Some(o) = metal_res {
            let stderr = String::from_utf8_lossy(&o.stderr);
            if !stderr.contains("missing Metal Toolchain") {
                assert!(
                    o.status.success(),
                    "Apple metal compiler rejected generated MSL:\n{stderr}\n---\n{msl}"
                );
                return;
            }
        }

        // Fallback: clang++ syntax check with minimal Metal shim.
        let shim = "#define kernel\n#define device\ntypedef unsigned int uint;\ntypedef unsigned long ulong;\nnamespace metal {}\n";
        let body = msl.replace("#include <metal_stdlib>", "");
        let cpp_path = std::env::temp_dir().join(format!("apsis_{tag}_{}.cpp", std::process::id()));
        std::fs::write(&cpp_path, format!("{shim}{body}")).unwrap();
        let out = std::process::Command::new("clang++")
            .args([
                "-fsyntax-only",
                "-std=c++17",
                "-Wno-unknown-attributes",
                "-Werror",
            ])
            .arg(&cpp_path)
            .output();
        let _ = std::fs::remove_file(&cpp_path);
        if let Ok(o) = out {
            assert!(
                o.status.success(),
                "generated Metal failed clang++ syntax check:\n{}\n---\n{msl}",
                String::from_utf8_lossy(&o.stderr)
            );
        }
    }

    fn validate_spirv_bytes(spv: &[u8], tag: &str) {
        let local = workspace_root().join("target/vendor/build/tools/spirv-val");
        let bin = if local.exists() {
            Some(local)
        } else if std::process::Command::new("spirv-val")
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success())
        {
            Some(std::path::PathBuf::from("spirv-val"))
        } else {
            None
        };
        let Some(spirv_val) = bin else {
            return;
        };
        let path = std::env::temp_dir().join(format!("apsis_{tag}_{}.spv", std::process::id()));
        std::fs::write(&path, spv).unwrap();
        let out = std::process::Command::new(spirv_val)
            .args(["--target-env", "vulkan1.3"])
            .arg(&path)
            .output()
            .expect("run spirv-val");
        let _ = std::fs::remove_file(&path);
        assert!(
            out.status.success(),
            "spirv-val rejected generated SPIR-V:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    fn validate_ptx_source(ptx: &str, tag: &str) {
        let root = workspace_root();
        let local_ptxas = root.join("target/vendor/cuda/nvidia/cuda_nvcc/bin/ptxas");
        if !local_ptxas.exists() {
            return;
        }
        let colima_ok = std::process::Command::new("colima")
            .args(["ssh", "--", "true"])
            .output()
            .is_ok_and(|o| o.status.success());
        if !colima_ok {
            return;
        }
        let dir = root.join("target/lnx");
        let _ = std::fs::create_dir_all(&dir);
        let ptx_path = dir.join(format!("test_{tag}_{}.ptx", std::process::id()));
        let cubin_path = dir.join(format!("test_{tag}_{}.cubin", std::process::id()));
        std::fs::write(&ptx_path, ptx).unwrap();
        let out = std::process::Command::new("colima")
            .args(["ssh", "--"])
            .arg(&local_ptxas)
            .args(["-arch=sm_90"])
            .arg(&ptx_path)
            .arg("-o")
            .arg(&cubin_path)
            .output()
            .expect("run ptxas via colima");
        let _ = std::fs::remove_file(&ptx_path);
        let _ = std::fs::remove_file(&cubin_path);
        assert!(
            out.status.success(),
            "ptxas rejected generated PTX:\n{}\n---\n{ptx}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    /// Validates straight-line + autodiff GPU kernels with real Apple `metal`,
    /// Khronos `spirv-val`, and NVIDIA `ptxas` (when available).
    #[test]
    fn gpu_straight_line_autodiff_validates_with_vendor_tools() {
        let src = r#"
            fn energy_term(k: f64, disp: f64, rest: f64) -> f64 {
                stretch := disp - rest
                return 0.5 * k * stretch * stretch
            }
            fn scale(x: f64) -> f64 { return x * 2.0 }
            @shader
            fn spring_force_kernel(k: f64, disp: f64, rest: f64) -> f64 {
                return scale(grad_energy_term(k, disp, rest))
            }
            fn main() -> i64 { return 0 }
        "#;
        let (ast, _) = check_source(src).expect("check ok");
        let ir = lower_module(&ast);

        let msl = gpu::emit_apple_metal(&ir).expect("metal emit");
        let k_pos = msl.find("kernel void spring_force_kernel").unwrap();
        assert!(msl.find("grad_energy_term(").unwrap() < k_pos);
        assert!(msl.find("inline float scale(").unwrap() < k_pos);
        validate_metal_source(&msl, "straight");

        let ptx = gpu::emit_nvidia_ptx(&ir).expect("ptx emit");
        assert!(
            ptx.contains("call.uni"),
            "PTX must contain real calls: {ptx}"
        );
        assert!(
            ptx.find(".func (.param .f64 scale_ret) scale(").unwrap()
                < ptx.find(".visible .entry").unwrap()
        );
        validate_ptx_source(&ptx, "straight");

        let spv = gpu::emit_vulkan_spirv(&ir).expect("spirv emit");
        assert_eq!(spv.len() % 4, 0);
        validate_spirv_bytes(&spv, "straight");
    }

    /// Validates control-flow (if/else, while loop, comparisons, verify_or) GPU kernels
    /// with real Apple `metal`, Khronos `spirv-val`, and NVIDIA `ptxas`.
    #[test]
    fn gpu_control_flow_and_loops_validate_with_vendor_tools() {
        let src = include_str!("../tests/programs/gpu_control_flow.apsis");
        let (ast, _) = check_source(src).expect("check ok");
        let ir = lower_module(&ast);

        let msl = gpu::emit_apple_metal(&ir).expect("metal emit");
        assert!(
            msl.contains("switch (_bb)"),
            "expected structured switch loop in Metal"
        );
        validate_metal_source(&msl, "cf");

        let ptx = gpu::emit_nvidia_ptx(&ir).expect("ptx emit");
        assert!(
            ptx.contains("@%p0 bra $BB_"),
            "expected conditional branch in PTX"
        );
        validate_ptx_source(&ptx, "cf");

        let spv = gpu::emit_vulkan_spirv(&ir).expect("spirv emit");
        assert_eq!(spv.len() % 4, 0);
        validate_spirv_bytes(&spv, "cf");
    }

    #[test]
    fn gpu_backends_reject_recursion_clearly() {
        let src = r#"
            @shader
            fn rec(n: i64) -> i64 {
                if n <= 1 { return n } else { return rec(n - 1) }
            }
        "#;
        let (ast, _) = check_source(src).expect("check ok");
        let ir = lower_module(&ast);
        let err = gpu::emit_apple_metal(&ir).unwrap_err();
        assert!(err.contains("recursion"), "got: {err}");
    }

    #[test]
    fn differential_semantics_match_across_vm_and_native_targets() {
        use std::os::unix::fs::PermissionsExt;

        let src = include_str!("../tests/programs/diff_semantics.apsis");
        let (ast, _) = check_source(src).expect("check ok");
        let ir = lower_module(&ast);
        let expected = "1\n0\n1\n0\n1\n0\n0\n7\n150\n3\n99\n150\n5\n8080\n3000\n65535\n";

        // 1. VM
        let mut vm = apsis_ir::Vm::new(&ir, apsis_ir::Timeline::new_live());
        let (ret, _) = vm.call_fn("main", vec![]).expect("vm run");
        assert_eq!(ret, apsis_ir::Val::Int(0));
        assert_eq!(
            vm.timeline.stdout_log.join("\n") + "\n",
            expected,
            "VM differential mismatch"
        );

        // 2. macOS arm64 native execution (on Apple Silicon)
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let macho = emit_target_binary(&ir, Target::MacosArm64).expect("macho emit");
            let bin = std::env::temp_dir().join(format!("apsis_diff_mac_{}", std::process::id()));
            std::fs::write(&bin, &macho).unwrap();
            std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
            let out = std::process::Command::new(&bin)
                .output()
                .expect("run macos-arm64");
            let _ = std::fs::remove_file(&bin);
            assert_eq!(out.status.code(), Some(0));
            assert_eq!(
                String::from_utf8_lossy(&out.stdout),
                expected,
                "macos-arm64 differential mismatch"
            );
        }

        // 3. Linux arm64 + Linux x86_64 via Colima VM (when running)
        let colima_ok = std::process::Command::new("colima")
            .args(["ssh", "--", "true"])
            .output()
            .is_ok_and(|o| o.status.success());
        if colima_ok {
            let dir = workspace_root().join("target/lnx");
            let _ = std::fs::create_dir_all(&dir);
            for (name, target) in [
                ("linux_arm64", Target::LinuxArm64),
                ("linux_x86_64", Target::LinuxX86_64),
            ] {
                let elf = emit_target_binary(&ir, target).expect("elf emit");
                let bin = dir.join(format!("diff_{name}_{}", std::process::id()));
                std::fs::write(&bin, &elf).unwrap();
                std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
                let out = std::process::Command::new("colima")
                    .args(["ssh", "--"])
                    .arg(&bin)
                    .output()
                    .expect("run linux elf via colima");
                let _ = std::fs::remove_file(&bin);
                assert_eq!(out.status.code(), Some(0), "{name} non-zero exit");
                assert_eq!(
                    String::from_utf8_lossy(&out.stdout),
                    expected,
                    "{name} differential mismatch"
                );
            }
        }
    }

    #[test]
    fn executes_algebraic_effect_handlers_natively_across_all_targets() {
        use std::os::unix::fs::PermissionsExt;

        // Pure `main` discharges `!Sensor` and `!Clock` via nested `handle ... with`
        // with captured outer locals (`bias`, `base_ts`), compiled with zero runtime
        // handler-stack overhead across VM, macOS ARM64, Linux ARM64, Linux x86_64,
        // and WebAssembly (V8).
        let src = r#"
            fn sample_sensor(seed: f64) -> f64 with !Sensor {
                return sensor_read_f64(seed) + 1.0
            }
            fn telemetry_step(seed: f64) -> i64 with !Sensor, !Clock {
                s := sample_sensor(seed)
                t := clock_now_us()
                return f64_to_i64(s) + t
            }
            fn compute() -> i64 {
                bias := 10.0
                base_ts := 1000
                outer := handle telemetry_step(3.0) with {
                    !Sensor(x) => x * 2.0 + bias,
                    !Clock() => base_ts + 23
                }
                nested := handle (
                    handle telemetry_step(3.0) with {
                        !Sensor(x) => x * 100.0
                    }
                ) with {
                    !Sensor(x) => x * 2.0,
                    !Clock() => 50
                }
                return outer * 1000 + nested
            }
            fn main() -> i64 with !IO {
                print_i64(compute())
                return 0
            }
        "#;
        let (ast, _) = check_source(src).expect("check ok");
        let ir = lower_module(&ast);
        let expected = "1040351\n";

        // 1. VM
        let mut vm = apsis_ir::Vm::new(&ir, apsis_ir::Timeline::new_live());
        let (ret, _) = vm.call_fn("main", vec![]).expect("vm run");
        assert_eq!(ret, apsis_ir::Val::Int(0));
        assert_eq!(vm.timeline.stdout_log.join("\n") + "\n", expected);

        // 2. macOS ARM64 native
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let macho = emit_target_binary(&ir, Target::MacosArm64).expect("macho emit");
            let bin = std::env::temp_dir().join(format!("apsis_eff_mac_{}", std::process::id()));
            std::fs::write(&bin, &macho).unwrap();
            std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
            let out = std::process::Command::new(&bin)
                .output()
                .expect("run macos-arm64");
            let _ = std::fs::remove_file(&bin);
            assert_eq!(out.status.code(), Some(0));
            assert_eq!(String::from_utf8_lossy(&out.stdout), expected);
        }

        // 3. Linux ARM64 + Linux x86_64 via Colima
        let colima_ok = std::process::Command::new("colima")
            .args(["ssh", "--", "true"])
            .output()
            .is_ok_and(|o| o.status.success());
        if colima_ok {
            let dir = workspace_root().join("target/lnx");
            let _ = std::fs::create_dir_all(&dir);
            for (name, target) in [
                ("linux_arm64", Target::LinuxArm64),
                ("linux_x86_64", Target::LinuxX86_64),
            ] {
                let elf = emit_target_binary(&ir, target).expect("elf emit");
                let bin = dir.join(format!("eff_{name}_{}", std::process::id()));
                std::fs::write(&bin, &elf).unwrap();
                std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
                let out = std::process::Command::new("colima")
                    .args(["ssh", "--"])
                    .arg(&bin)
                    .output()
                    .expect("run linux elf via colima");
                let _ = std::fs::remove_file(&bin);
                assert_eq!(out.status.code(), Some(0), "{name} non-zero exit");
                assert_eq!(String::from_utf8_lossy(&out.stdout), expected);
            }
        }

        // 4. WebAssembly (V8) — pure `main` without `!IO`
        let pure_wasm_src = src.replace(
            "fn main() -> i64 with !IO {\n                print_i64(compute())\n                return 0\n            }",
            "fn main() -> i64 { return compute() }",
        );
        let (wast, _) = check_source(&pure_wasm_src).expect("wasm check ok");
        let wir = lower_module(&wast);
        let wasm = emit_target_binary(&wir, Target::Wasm32).expect("wasm emit");
        if let Some(out) = run_wasm_in_node(&wasm, "console.log(e.main().toString());") {
            assert_eq!(out, "1040351", "Wasm V8 effect handler mismatch");
        }

        // 5. RISC-V RV64IM emulator (integer `!Clock` handler with capture)
        let rv_src = r#"
            fn stamp(offset: i64) -> i64 with !Clock {
                return clock_now_us() + offset
            }
            fn main() -> i64 {
                base := 4000
                return handle stamp(23) with {
                    !Clock() => base + 100
                }
            }
        "#;
        assert_eq!(compile_and_emulate_rv64(rv_src).unwrap(), 4123);
    }

    #[test]
    fn executes_bit_exact_layout_mmio_packing_across_all_targets() {
        use std::os::unix::fs::PermissionsExt;

        // Packs a 32-bit hardware UART register with exact bit ranges:
        //   enable=1 @ 0..1      -> 0x0000_0001
        //   baud_div=11520 @ 1..17 -> 11520 << 1 = 0x0000_5A00
        //   parity=2 @ 17..19    -> 2 << 17     = 0x0004_0000
        //   reserved=0 @ 19..32  -> default 0
        // Total packed 32-bit word = 0x0004_5A01 = 285185.
        // Also tests bitmask truncation (enable=3 masks to 1) and unpacking via a typed helper fn!
        let src = r#"
            @layout(bits: 32, endian: Little, align: 4)
            type UartControlReg = {
                enable:   u1  @ 0..1,
                baud_div: u16 @ 1..17,
                parity:   u2  @ 17..19,
                reserved: u13 @ 19..32 = 0,
            }

            fn make_reg(baud: i64, par: i64) -> UartControlReg {
                return UartControlReg {
                    enable: 3,
                    baud_div: baud,
                    parity: par,
                }
            }

            fn decode_sum(r: UartControlReg) -> i64 {
                return r.enable + r.baud_div * 10 + r.parity * 1000000
            }

            fn compute_all() -> i64 {
                reg := make_reg(11520, 2)
                // reg.bits == 285185, decode_sum == 1 + 115200 + 2000000 = 2115201
                return reg.bits * 10000000 + decode_sum(reg)
            }

            fn main() -> i64 with !IO {
                reg := make_reg(11520, 2)
                print_i64(reg.bits)
                print_i64(reg.enable)
                print_i64(reg.baud_div)
                print_i64(reg.parity)
                print_i64(decode_sum(reg))
                return 0
            }
        "#;
        let (ast, _) = check_source(src).expect("check ok");
        let ir = lower_module(&ast);
        let expected = "285185\n1\n11520\n2\n2115201\n";

        // 1. VM
        let mut vm = apsis_ir::Vm::new(&ir, apsis_ir::Timeline::new_live());
        let (ret, _) = vm.call_fn("main", vec![]).expect("vm run");
        assert_eq!(ret, apsis_ir::Val::Int(0));
        assert_eq!(vm.timeline.stdout_log.join("\n") + "\n", expected);

        // 2. macOS ARM64 native
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let macho = emit_target_binary(&ir, Target::MacosArm64).expect("macho emit");
            let bin = std::env::temp_dir().join(format!("apsis_layout_mac_{}", std::process::id()));
            std::fs::write(&bin, &macho).unwrap();
            std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
            let out = std::process::Command::new(&bin)
                .output()
                .expect("run macos-arm64");
            let _ = std::fs::remove_file(&bin);
            assert_eq!(out.status.code(), Some(0));
            assert_eq!(String::from_utf8_lossy(&out.stdout), expected);
        }

        // 3. Linux ARM64 + Linux x86_64 via Colima
        let colima_ok = std::process::Command::new("colima")
            .args(["ssh", "--", "true"])
            .output()
            .is_ok_and(|o| o.status.success());
        if colima_ok {
            let dir = workspace_root().join("target/lnx");
            let _ = std::fs::create_dir_all(&dir);
            for (name, target) in [
                ("linux_arm64", Target::LinuxArm64),
                ("linux_x86_64", Target::LinuxX86_64),
            ] {
                let elf = emit_target_binary(&ir, target).expect("elf emit");
                let bin = dir.join(format!("layout_{name}_{}", std::process::id()));
                std::fs::write(&bin, &elf).unwrap();
                std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
                let out = std::process::Command::new("colima")
                    .args(["ssh", "--"])
                    .arg(&bin)
                    .output()
                    .expect("run linux elf via colima");
                let _ = std::fs::remove_file(&bin);
                assert_eq!(out.status.code(), Some(0), "{name} non-zero exit");
                assert_eq!(String::from_utf8_lossy(&out.stdout), expected);
            }
        }

        // 4. WebAssembly (V8) & 5. RISC-V RV64IM emulator (pure `main`)
        let pure_src = src.replace(
            "fn main() -> i64 with !IO {\n                reg := make_reg(11520, 2)\n                print_i64(reg.bits)\n                print_i64(reg.enable)\n                print_i64(reg.baud_div)\n                print_i64(reg.parity)\n                print_i64(decode_sum(reg))\n                return 0\n            }",
            "fn main() -> i64 { return compute_all() }",
        );
        let (past, _) = check_source(&pure_src).expect("pure check ok");
        let pir = lower_module(&past);
        let wasm = emit_target_binary(&pir, Target::Wasm32).expect("wasm emit");
        if let Some(out) = run_wasm_in_node(&wasm, "console.log(e.main().toString());") {
            assert_eq!(out, "2851852115201", "Wasm V8 @layout mismatch");
        }
        assert_eq!(
            compile_and_emulate_rv64(&pure_src).unwrap(),
            2_851_852_115_201
        );
    }

    #[test]
    fn executes_std_math_bits_nn_natively_and_in_wasm() {
        let src = r#"
            import std.math.{sqrt_f64, clamp_f64, lerp_f64}
            import std.bits.{align_up, is_even}
            import std.nn.{leaky_relu_f64}

            fn main() -> i64 {
                s := sqrt_f64(81.0)
                c := clamp_f64(150.0, 0.0, 100.0)
                l := lerp_f64(10.0, 20.0, 0.5)
                r := leaky_relu_f64(-10.0, 0.1)
                a := align_up(19, 8)
                e := if is_even(a) { 1 } else { 0 }
                // s=9, c=100, l=15, r=-1 => sum=123 ; a=24, e=1 => 123*100 + 24 + 1 = 12325
                return f64_to_i64(s + c + l + r) * 100 + a + e
            }
        "#;
        let (ast, _) = check_source(src).expect("std check ok");
        let ir = lower_module(&ast);

        // VM
        let mut vm = apsis_ir::Vm::new(&ir, apsis_ir::Timeline::new_live());
        let (ret, _) = vm.call_fn("main", vec![]).expect("vm run");
        assert_eq!(ret, apsis_ir::Val::Int(12325));

        // Wasm (V8)
        let wasm = emit_target_binary(&ir, Target::Wasm32).expect("wasm emit");
        if let Some(out) = run_wasm_in_node(&wasm, "console.log(e.main().toString());") {
            assert_eq!(out, "12325", "Wasm V8 std.* mismatch");
        }
    }

    #[test]
    fn executes_zero_heap_region_arena_across_all_six_targets() {
        use std::os::unix::fs::PermissionsExt;

        let src = r#"
            fn arena_demo() -> i64 {
                a := arena_new(8)
                i0 := arena_push(inout a, 10)
                i1 := arena_push(inout a, 25)
                arena_set(inout a, i0, 15)
                sum1 := arena_get(a, i0) + arena_get(a, i1) + arena_len(a) * 100
                arena_reset(inout a)
                _r0 := arena_push(inout a, 7)
                sum2 := arena_get(a, 0) + arena_len(a) * 10 + arena_cap(a)
                arena_free(take a)
                // sum1 = 15 + 25 + 200 = 240 ; sum2 = 7 + 10 + 8 = 25 => 240025
                return sum1 * 1000 + sum2
            }

            fn main() -> i64 with !IO {
                print_i64(arena_demo())
                return 0
            }
        "#;
        let (ast, _) = check_source(src).expect("check ok");
        let ir = lower_module(&ast);
        let expected = "240025\n";

        // 1. VM
        let mut vm = apsis_ir::Vm::new(&ir, apsis_ir::Timeline::new_live());
        let (ret, _) = vm.call_fn("main", vec![]).expect("vm run");
        assert_eq!(ret, apsis_ir::Val::Int(0));
        assert_eq!(vm.timeline.stdout_log.join("\n") + "\n", expected);

        // 2. macOS ARM64 native
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let macho = emit_target_binary(&ir, Target::MacosArm64).expect("macho emit");
            let bin = std::env::temp_dir().join(format!("apsis_arena_mac_{}", std::process::id()));
            std::fs::write(&bin, &macho).unwrap();
            std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
            let out = std::process::Command::new(&bin)
                .output()
                .expect("run macos-arm64");
            let _ = std::fs::remove_file(&bin);
            assert_eq!(out.status.code(), Some(0));
            assert_eq!(String::from_utf8_lossy(&out.stdout), expected);
        }

        // 3. Linux ARM64 + Linux x86_64 via Colima
        let colima_ok = std::process::Command::new("colima")
            .args(["ssh", "--", "true"])
            .output()
            .is_ok_and(|o| o.status.success());
        if colima_ok {
            let dir = workspace_root().join("target/lnx");
            let _ = std::fs::create_dir_all(&dir);
            for (name, target) in [
                ("linux_arm64", Target::LinuxArm64),
                ("linux_x86_64", Target::LinuxX86_64),
            ] {
                let elf = emit_target_binary(&ir, target).expect("elf emit");
                let bin = dir.join(format!("arena_{name}_{}", std::process::id()));
                std::fs::write(&bin, &elf).unwrap();
                std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
                let out = std::process::Command::new("colima")
                    .args(["ssh", "--"])
                    .arg(&bin)
                    .output()
                    .expect("run linux elf via colima");
                let _ = std::fs::remove_file(&bin);
                assert_eq!(out.status.code(), Some(0), "{name} non-zero exit");
                assert_eq!(String::from_utf8_lossy(&out.stdout), expected);
            }
        }

        // 4. WebAssembly (V8) & 5. RISC-V RV64IM emulator
        let pure_src = src.replace(
            "fn main() -> i64 with !IO {\n                print_i64(arena_demo())\n                return 0\n            }",
            "fn main() -> i64 { return arena_demo() }",
        );
        let (past, _) = check_source(&pure_src).expect("pure check ok");
        let pir = lower_module(&past);
        let wasm = emit_target_binary(&pir, Target::Wasm32).expect("wasm emit");
        if let Some(out) = run_wasm_in_node(&wasm, "console.log(e.main().toString());") {
            assert_eq!(out, "240025", "Wasm V8 Arena mismatch");
        }
        assert_eq!(compile_and_emulate_rv64(&pure_src).unwrap(), 240_025);
    }

    #[test]
    fn executes_sovereign_runtime_example_and_budget_across_all_targets() {
        use std::os::unix::fs::PermissionsExt;

        let src = include_str!("../../../examples/12_sovereign_runtime.apsis");
        let (ast, _) = check_source(src).expect("12_sovereign_runtime check ok");
        let ir = lower_module(&ast);
        let expected = "425060\n";

        // 1. VM
        let mut vm = apsis_ir::Vm::new(&ir, apsis_ir::Timeline::new_live());
        let (ret, _) = vm.call_fn("main", vec![]).expect("vm run");
        assert_eq!(ret, apsis_ir::Val::Int(0));
        assert_eq!(vm.timeline.stdout_log.join("\n") + "\n", expected);

        // 2. macOS ARM64 native
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let macho = emit_target_binary(&ir, Target::MacosArm64).expect("macho emit");
            let bin = std::env::temp_dir().join(format!("apsis_sov_mac_{}", std::process::id()));
            std::fs::write(&bin, &macho).unwrap();
            std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
            let out = std::process::Command::new(&bin)
                .output()
                .expect("run macos-arm64");
            let _ = std::fs::remove_file(&bin);
            assert_eq!(out.status.code(), Some(0));
            assert_eq!(String::from_utf8_lossy(&out.stdout), expected);
        }

        // 3. Linux ARM64 + Linux x86_64 via Colima
        let colima_ok = std::process::Command::new("colima")
            .args(["ssh", "--", "true"])
            .output()
            .is_ok_and(|o| o.status.success());
        if colima_ok {
            let dir = workspace_root().join("target/lnx");
            let _ = std::fs::create_dir_all(&dir);
            for (name, target) in [
                ("linux_arm64", Target::LinuxArm64),
                ("linux_x86_64", Target::LinuxX86_64),
            ] {
                let elf = emit_target_binary(&ir, target).expect("elf emit");
                let bin = dir.join(format!("sov_{name}_{}", std::process::id()));
                std::fs::write(&bin, &elf).unwrap();
                std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
                let out = std::process::Command::new("colima")
                    .args(["ssh", "--"])
                    .arg(&bin)
                    .output()
                    .expect("run linux elf via colima");
                let _ = std::fs::remove_file(&bin);
                assert_eq!(out.status.code(), Some(0), "{name} non-zero exit");
                assert_eq!(String::from_utf8_lossy(&out.stdout), expected);
            }
        }

        // 4. WebAssembly (V8) with `i64_to_f64` + `~Budget` + `~Arena`
        let wasm_src = r#"
            fn main() -> i64 {
                b := budget_new(100)
                ok1 := budget_try_spend(inout b, 35)
                ok2 := budget_try_spend(inout b, 80)
                rem := budget_remaining(b)
                budget_close(take b)
                scaled := i64_to_f64(rem) * 2.0
                if ok1 && !ok2 {
                    return f64_to_i64(scaled)
                }
                return 0
            }
        "#;
        let (wast, _) = check_source(wasm_src).expect("wasm budget check ok");
        let wir = lower_module(&wast);
        let wasm = emit_target_binary(&wir, Target::Wasm32).expect("wasm emit");
        if let Some(out) = run_wasm_in_node(&wasm, "console.log(e.main().toString());") {
            assert_eq!(out, "130", "Wasm V8 budget + i64_to_f64 mismatch");
        }

        // 5. RISC-V RV64IM emulator (`~Budget`)
        let rv_src = r#"
            fn main() -> i64 {
                b := budget_new(100)
                ok1 := budget_try_spend(inout b, 35)
                ok2 := budget_try_spend(inout b, 80)
                rem := budget_remaining(b)
                budget_close(take b)
                if ok1 && !ok2 {
                    return rem
                }
                return 0
            }
        "#;
        assert_eq!(compile_and_emulate_rv64(rv_src).unwrap(), 65);
    }

    #[test]
    fn executes_rv64d_fp64_autodiff_nan_and_sovereign_runtime() {
        // 1. Reverse-mode autodiff `grad_sq_loss(3.0, 4.0, 10.0)` (= 16.0) + `sqrt_f64(81.0)` (= 9.0)
        //    + IEEE-754 NaN comparisons + `i64_to_f64` on RV64IMFD!
        let fp_src = r#"
            import std.math.{sqrt_f64}

            fn sq_loss(w: f64, x: f64, target: f64) -> f64 {
                err := w * x - target
                return err * err
            }

            fn main() -> i64 {
                g := grad_sq_loss(3.0, 4.0, 10.0)
                s := sqrt_f64(81.0)
                z := 0.0
                nan := z / z
                n_eq := if nan == nan { 1 } else { 0 }
                n_ne := if nan != nan { 1 } else { 0 }
                n_lt := if nan < 1.0 { 1 } else { 0 }
                b := i64_to_f64(5) * 2.0
                // g=16, s=9, b=10 => 35 ; n_eq=0, n_ne=1, n_lt=0 => 35010
                return f64_to_i64(g + s + b) * 1000 + n_eq * 100 + n_ne * 10 + n_lt
            }
        "#;
        assert_eq!(compile_and_emulate_rv64(fp_src).unwrap(), 35_010);

        // 2. Full `12_sovereign_runtime.apsis` (`@layout` + `Untrusted` + `handle ... with` +
        //    `~Arena` + `~Budget` + `f64` sensor) executed on RV64IMFD!
        let sov_src = include_str!("../../../examples/12_sovereign_runtime.apsis").replace(
            "fn main() -> i64 with !IO {\n    r := run_cycle(untrusted(400))\n    print_i64(r)\n    return 0\n}",
            "fn main() -> i64 {\n    return run_cycle(untrusted(400))\n}",
        );
        assert_eq!(compile_and_emulate_rv64(&sov_src).unwrap(), 425_060);
    }

    #[test]
    fn executes_bitwise_std_bits_and_validates_gpu_layout_bitwise_kernels() {
        let src = r#"
            import std.bits.{popcount_u64, set_bit, toggle_bit, get_bit}

            @layout(bits: 32, endian: Little, align: 4)
            type PacketHdr = {
                ver:   u4  @ 0..4,
                flags: u4  @ 4..8,
                len:   u16 @ 8..24,
                pad:   u8  @ 24..32 = 0,
            }

            @shader
            fn packet_hash_kernel(raw_ver: i64, raw_len: i64) -> i64 {
                hdr := PacketHdr {
                    ver: raw_ver,
                    flags: set_bit(0, 2) | (1 << 0),
                    len: raw_len,
                }
                mixed := (hdr.bits ^ (hdr.len << 1)) >> 1
                return popcount_u64(mixed & 255) + get_bit(toggle_bit(hdr.flags, 2), 0)
            }

            fn main() -> i64 {
                // hdr: ver=4, flags=5 (0b0101), len=100 => hdr.bits = 0x6454 (25684)
                // mixed = (0x6454 ^ 0x00C8) >> 1 = 0x649C >> 1 = 0x324E ; 0x4E = 0b01001110 -> popcount=4
                // toggle_bit(5, 2) = 1 -> get_bit(1, 0) = 1 => 4 + 1 = 5
                return packet_hash_kernel(4, 100)
            }
        "#;
        let (ast, _) = check_source(src).expect("bitwise + gpu @layout check ok");
        let ir = lower_module(&ast);

        // 1. VM & Wasm V8 execution
        let mut vm = apsis_ir::Vm::new(&ir, apsis_ir::Timeline::new_live());
        let (ret, _) = vm.call_fn("main", vec![]).expect("vm run");
        assert_eq!(ret, apsis_ir::Val::Int(5));

        let wasm = emit_target_binary(&ir, Target::Wasm32).expect("wasm emit");
        if let Some(out) = run_wasm_in_node(&wasm, "console.log(e.main().toString());") {
            assert_eq!(out, "5", "Wasm V8 bitwise mismatch");
        }

        // 2. Validate GPU `@layout` + bitwise (`&`, `|`, `^`, `<<`, `>>`) kernel with all 3 real vendor tools!
        let msl = gpu::emit_apple_metal(&ir).expect("metal emit");
        validate_metal_source(&msl, "bitwise");

        let ptx = gpu::emit_nvidia_ptx(&ir).expect("ptx emit");
        validate_ptx_source(&ptx, "bitwise");

        let spv = gpu::emit_vulkan_spirv(&ir).expect("spirv emit");
        validate_spirv_bytes(&spv, "bitwise");
    }

    #[test]
    fn executes_multi_block_branch_and_loop_autodiff_across_cpu_wasm_and_gpu() {
        let src = r#"
            fn leaky_relu(x: f64, alpha: f64) -> f64 {
                if x > 0.0 {
                    return x * x
                } else {
                    return alpha * x
                }
            }

            fn pow_loop(x: f64, n: i64) -> f64 {
                mut acc := 1.0
                mut i := 0
                while i < n {
                    acc = acc * x
                    i = i + 1
                }
                return acc
            }

            @shader
            fn grad_kernel(x: f64, n: i64) -> f64 {
                return grad_leaky_relu(x, 0.25) + grad_pow_loop(x, n)
            }

            fn main() -> i64 {
                // d/dx [x^2] at x=4 => 8.0 ; d/dx [0.25*x] at x=-3 => 0.25
                // d/dx [x^3] via while-loop at x=4 => 3*16 = 48.0
                // Scaled by 100: (8.0 + 0.25 + 48.0) * 100 = 5625
                g1 := grad_leaky_relu(4.0, 0.25)
                g2 := grad_leaky_relu(-3.0, 0.25)
                g3 := grad_pow_loop(4.0, 3)
                return f64_to_i64((g1 + g2 + g3) * 100.0)
            }
        "#;
        let (ast, _) = check_source(src).expect("multi-block AD check ok");
        let ir = lower_module(&ast);

        // 1. VM
        let mut vm = apsis_ir::Vm::new(&ir, apsis_ir::Timeline::new_live());
        let (ret, _) = vm.call_fn("main", vec![]).expect("vm run");
        assert_eq!(ret, apsis_ir::Val::Int(5625));

        // 2. Wasm V8
        let wasm = emit_target_binary(&ir, Target::Wasm32).expect("wasm emit");
        if let Some(out) = run_wasm_in_node(&wasm, "console.log(e.main().toString());") {
            assert_eq!(out, "5625", "Wasm V8 multi-block AD mismatch");
        }

        // 3. RV64IMFD emulator
        assert_eq!(compile_and_emulate_rv64(src).unwrap(), 5625);

        // 4. Apple Metal, NVIDIA PTX, Vulkan 1.3 SPIR-V vendor validation
        let msl = gpu::emit_apple_metal(&ir).expect("metal emit");
        validate_metal_source(&msl, "ad_cfg");

        let ptx = gpu::emit_nvidia_ptx(&ir).expect("ptx emit");
        validate_ptx_source(&ptx, "ad_cfg");

        let spv = gpu::emit_vulkan_spirv(&ir).expect("spirv emit");
        validate_spirv_bytes(&spv, "ad_cfg");
    }

    #[test]
    fn executes_place_dma_copy_across_all_six_targets() {
        use std::os::unix::fs::PermissionsExt;

        let src = r#"
            fn dma_demo() -> i64 {
                dram := place_dram(8)
                sram := place_sram(3)
                _0 := place_push(inout dram, 11)
                _1 := place_push(inout dram, 22)
                _2 := place_push(inout dram, 33)
                _3 := place_push(inout dram, 44)
                // Copy from DRAM (len 4) into SRAM (cap 3) => copies 3 words: 11, 22, 33
                copied := place_dma_copy(inout sram, dram)
                sum := place_get(sram, 0) + place_get(sram, 1) + place_get(sram, 2)
                len := place_len(sram)
                place_free(take sram)
                place_free(take dram)
                // copied=3, len=3, sum=66 => 3*1000 + 3*100 + 66 = 3366
                return copied * 1000 + len * 100 + sum
            }

            fn main() -> i64 with !IO {
                print_i64(dma_demo())
                return 0
            }
        "#;
        let (ast, _) = check_source(src).expect("place dma check ok");
        let ir = lower_module(&ast);
        let expected = "3366\n";

        // 1. VM
        let mut vm = apsis_ir::Vm::new(&ir, apsis_ir::Timeline::new_live());
        let (ret, _) = vm.call_fn("main", vec![]).expect("vm run");
        assert_eq!(ret, apsis_ir::Val::Int(0));
        assert_eq!(vm.timeline.stdout_log.join("\n") + "\n", expected);

        // 2. macOS ARM64 native
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let macho = emit_target_binary(&ir, Target::MacosArm64).expect("macho emit");
            let bin = std::env::temp_dir().join(format!("apsis_dma_mac_{}", std::process::id()));
            std::fs::write(&bin, &macho).unwrap();
            std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
            let out = std::process::Command::new(&bin)
                .output()
                .expect("run macos-arm64");
            let _ = std::fs::remove_file(&bin);
            assert_eq!(out.status.code(), Some(0));
            assert_eq!(String::from_utf8_lossy(&out.stdout), expected);
        }

        // 3. Linux ARM64 + Linux x86_64 via Colima (`rep movsq` on x86_64!)
        let colima_ok = std::process::Command::new("colima")
            .args(["ssh", "--", "true"])
            .output()
            .is_ok_and(|o| o.status.success());
        if colima_ok {
            let dir = workspace_root().join("target/lnx");
            let _ = std::fs::create_dir_all(&dir);
            for (name, target) in [
                ("linux_arm64", Target::LinuxArm64),
                ("linux_x86_64", Target::LinuxX86_64),
            ] {
                let elf = emit_target_binary(&ir, target).expect("elf emit");
                let bin = dir.join(format!("dma_{name}_{}", std::process::id()));
                std::fs::write(&bin, &elf).unwrap();
                std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
                let out = std::process::Command::new("colima")
                    .args(["ssh", "--"])
                    .arg(&bin)
                    .output()
                    .expect("run linux elf via colima");
                let _ = std::fs::remove_file(&bin);
                assert_eq!(out.status.code(), Some(0), "{name} non-zero exit");
                assert_eq!(String::from_utf8_lossy(&out.stdout), expected);
            }
        }

        // 4. WebAssembly (V8 `memory.copy`) & 5. RISC-V RV64IMFD emulator
        let pure_src = src.replace(
            "fn main() -> i64 with !IO {\n                print_i64(dma_demo())\n                return 0\n            }",
            "fn main() -> i64 { return dma_demo() }",
        );
        let (past, _) = check_source(&pure_src).expect("pure check ok");
        let pir = lower_module(&past);
        let wasm = emit_target_binary(&pir, Target::Wasm32).expect("wasm emit");
        if let Some(out) = run_wasm_in_node(&wasm, "console.log(e.main().toString());") {
            assert_eq!(out, "3366", "Wasm V8 Place DMA mismatch");
        }
        assert_eq!(compile_and_emulate_rv64(&pure_src).unwrap(), 3366);
    }

    #[test]
    fn sha256_matches_nist_vector() {
        let digest = sha256::sha256(b"abc");
        let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(
            hex,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn emits_valid_wasm32_linux_elf64_x86_64_and_gpu_targets() {
        let src = r#"
            @shader
            fn saxpy_kernel(a: f64, x: f64, y: f64) -> f64 {
                return a * x + y
            }
            fn main() -> i64 {
                return 42
            }
        "#;
        let (ast, _) = check_source(src).expect("check ok");
        let ir = lower_module(&ast);

        let wasm_bytes = emit_target_binary(&ir, Target::Wasm32).expect("wasm emit ok");
        assert_eq!(&wasm_bytes[0..8], b"\0asm\x01\x00\x00\x00");

        let elf_arm = emit_target_binary(&ir, Target::LinuxArm64).expect("elf arm64 ok");
        assert_eq!(&elf_arm[0..4], b"\x7FELF");
        assert_eq!(u16::from_le_bytes([elf_arm[18], elf_arm[19]]), 183);

        let elf_x64 = emit_target_binary(&ir, Target::LinuxX86_64).expect("elf x86_64 ok");
        assert_eq!(&elf_x64[0..4], b"\x7FELF");
        assert_eq!(u16::from_le_bytes([elf_x64[18], elf_x64[19]]), 62);

        let elf_rv64 = emit_target_binary(&ir, Target::LinuxRiscv64).expect("elf riscv64 ok");
        assert_eq!(&elf_rv64[0..4], b"\x7FELF");
        assert_eq!(u16::from_le_bytes([elf_rv64[18], elf_rv64[19]]), 243);

        let fw_arm = emit_target_binary(&ir, Target::FreestandingArm64).expect("fw arm64 ok");
        assert!(fw_arm.len() >= 16);

        let fw_rv = emit_target_binary(&ir, Target::FreestandingRiscv64).expect("fw riscv64 ok");
        assert!(fw_rv.len() >= 16);

        let ptx = String::from_utf8(emit_target_binary(&ir, Target::NvidiaPtx).unwrap()).unwrap();
        assert!(ptx.contains(".version 8.0") && ptx.contains(".visible .entry saxpy_kernel"));
        assert!(
            ptx.contains("st.global.f64"),
            "kernel must write its result: {ptx}"
        );

        let msl = String::from_utf8(emit_target_binary(&ir, Target::AppleMetal).unwrap()).unwrap();
        assert!(msl.contains("kernel void saxpy_kernel") && msl.contains("out[tid] ="));
        assert!(
            !msl.contains(" main("),
            "host `main` must not be emitted to GPU"
        );

        let spv = emit_target_binary(&ir, Target::VulkanSpirv).unwrap();
        assert_eq!(
            u32::from_le_bytes([spv[0], spv[1], spv[2], spv[3]]),
            0x0723_0203
        );
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn executes_zero_llvm_native_arm64_int_and_fp64_autodiff_on_silicon() {
        use std::os::unix::fs::PermissionsExt;

        // Synthesizes reverse-mode `grad_sq_loss(3.0, 4.0, 10.0)` (= 16.0) + `fib(10)` (= 55) = 71,
        // compiles BOTH IEEE-754 ARM64 `fmul`/`fsub`/`fadd` AND integer recursion to bare ARM64
        // machine code, signs the Mach-O binary in pure Rust, and executes it on Apple Silicon!
        let src = r#"
            fn sq_loss(w: f64, x: f64, target: f64) -> f64 {
                err := w * x - target
                return err * err
            }
            fn fib(n: i64) -> i64 {
                if n <= 1 {
                    return n
                } else {
                    return fib(n - 1) + fib(n - 2)
                }
            }
            fn main() -> i64 {
                dl_dw := grad_sq_loss(3.0, 4.0, 10.0)
                return fib(10) + f64_to_i64(dl_dw)
            }
        "#;
        let (ast, _) = check_source(src).expect("check ok");
        let ir = lower_module(&ast);
        let macho = emit_target_binary(&ir, Target::MacosArm64).expect("macho emit ok");

        let bin_path = std::env::temp_dir().join("apsis_zero_llvm_fp64_grad_test");
        std::fs::write(&bin_path, &macho).expect("write binary");
        std::fs::set_permissions(&bin_path, std::fs::Permissions::from_mode(0o755))
            .expect("chmod +x");

        let status = std::process::Command::new(&bin_path)
            .status()
            .expect("spawn native arm64 binary");
        let _ = std::fs::remove_file(&bin_path);

        assert_eq!(
            status.code(),
            Some(71),
            "native ARM64 FP64 autodiff + fib binary exit status mismatch!"
        );
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn executes_zero_llvm_native_arm64_stdout_print_str_and_print_i64() {
        use std::os::unix::fs::PermissionsExt;

        let src = r#"
            fn fib(n: i64) -> i64 {
                if n <= 1 {
                    return n
                } else {
                    return fib(n - 1) + fib(n - 2)
                }
            }
            fn main() -> i64 with !IO {
                print_str("Apsis Zero-LLVM Silicon Ready")
                print_i64(fib(20))
                print_i64(-42)
                return 0
            }
        "#;
        let (ast, _) = check_source(src).expect("check ok");
        let ir = lower_module(&ast);
        let macho = emit_target_binary(&ir, Target::MacosArm64).expect("macho emit ok");

        let bin_path = std::env::temp_dir().join("apsis_zero_llvm_stdout_test");
        std::fs::write(&bin_path, &macho).expect("write binary");
        std::fs::set_permissions(&bin_path, std::fs::Permissions::from_mode(0o755))
            .expect("chmod +x");

        let out = std::process::Command::new(&bin_path)
            .output()
            .expect("spawn native arm64 stdout binary");
        let _ = std::fs::remove_file(&bin_path);

        assert_eq!(out.status.code(), Some(0));
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert_eq!(stdout, "Apsis Zero-LLVM Silicon Ready\n6765\n-42\n");
    }

    #[test]
    fn executes_secret_constant_time_std_crypto_identically_across_vm_rv64_wasm_and_arm64() {
        let src = r#"
            import std.crypto
            fn ct_mac_check(a: Secret[i64], b: Secret[i64]) -> i64 {
                m1 := rotl64_secret(a ^ secret(918273), 13)
                m2 := rotl64_secret(b ^ secret(918273), 13)
                eq_mask := ct_eq_mask_secret(m1, m2)
                return ct_select_secret(eq_mask, secret(42), secret(7)).declassify()
            }
            fn main() -> i64 {
                hit := ct_mac_check(secret(123456), secret(123456))
                miss := ct_mac_check(secret(123456), secret(123457))
                r := rotr64(rotl64(10, 17), 17)
                return hit + miss + r
            }
        "#;
        let mut visited = std::collections::BTreeSet::new();
        let ast = apsis_core::loader::resolve_source_with_imports(src, None, &mut visited)
            .expect("resolve std.crypto");
        let mut checker = apsis_core::checker::Checker::new();
        checker.check_module(&ast).expect("check ok");
        let ir = lower_module(&ast);

        // Expected: hit=42, miss=7, r=10 -> 59
        let mut vm = apsis_ir::vm::Vm::new(&ir, apsis_ir::vm::Timeline::new_live());
        let (vm_val, _) = vm.call_fn("main", vec![]).expect("vm ok");
        assert_eq!(vm_val.as_i64(), 59);

        // RV64IMFD
        let rv_image = emit_target_binary(&ir, Target::FreestandingRiscv64).expect("rv64 emit ok");
        let mut emu = rv64_emu::Rv64Emu::new(&rv_image, 1 << 20);
        assert_eq!(emu.run(5_000_000).expect("rv64 emu ok"), 59);

        // Wasm32 (V8 if node available)
        let wasm = emit_target_binary(&ir, Target::Wasm32).expect("wasm emit ok");
        assert_eq!(&wasm[0..4], b"\0asm");
        if let Some(out) = run_wasm_in_node(&wasm, "console.log(e.main().toString());") {
            assert_eq!(out.trim(), "59");
        }

        // Native macOS ARM64
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            use std::os::unix::fs::PermissionsExt;
            let macho = emit_target_binary(&ir, Target::MacosArm64).expect("arm64 emit ok");
            let bin_path = std::env::temp_dir().join("apsis_std_crypto_arm64_test");
            std::fs::write(&bin_path, &macho).expect("write macho");
            std::fs::set_permissions(&bin_path, std::fs::Permissions::from_mode(0o755))
                .expect("chmod +x");
            let status = std::process::Command::new(&bin_path)
                .status()
                .expect("exec arm64");
            let _ = std::fs::remove_file(&bin_path);
            assert_eq!(status.code(), Some(59));
        }
    }

    #[test]
    fn executes_structured_concurrency_task_and_chan_across_all_six_targets() {
        use std::os::unix::fs::PermissionsExt;

        let src = r#"
            fn square(x: i64) -> i64 {
                return x * x
            }
            fn producer(inout ch: ~Chan, base: i64) -> i64 {
                chan_send(inout ch, base + 10)
                chan_send(inout ch, base + 20)
                return 2
            }
            fn run_conc() -> i64 {
                t1 := task_spawn(square, 12)
                t2 := task_spawn(square, 13)
                a := task_join(take t1)
                b := task_join(take t2)
                par := task_par_sum(square, 1, 11)
                ch := chan_new()
                tp := task_spawn(producer, ch, 100)
                m1 := chan_recv(inout ch)
                m2 := chan_recv(inout ch)
                sent := task_join(take tp)
                chan_close(take ch)
                // a=144, b=169 => 313; par=385; m1+m2+sent = 110+120+2 = 232 => 930
                return a + b + par + m1 + m2 + sent
            }
            fn main() -> i64 with !IO {
                print_i64(run_conc())
                return 0
            }
        "#;
        let (ast, _) = check_source(src).expect("concurrency check ok");
        let ir = lower_module(&ast);
        let expected = "930\n";

        // 1. VM (real OS threads + mpsc)
        let mut vm = apsis_ir::Vm::new(&ir, apsis_ir::Timeline::new_live());
        let (ret, _) = vm.call_fn("main", vec![]).expect("vm run");
        assert_eq!(ret, apsis_ir::Val::Int(0));
        assert_eq!(vm.timeline.stdout_log.join("\n") + "\n", expected);

        // 2. macOS ARM64 native
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let macho = emit_target_binary(&ir, Target::MacosArm64).expect("macho emit");
            let bin = std::env::temp_dir().join(format!("apsis_conc_mac_{}", std::process::id()));
            std::fs::write(&bin, &macho).unwrap();
            std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
            let out = std::process::Command::new(&bin)
                .output()
                .expect("run macos-arm64");
            let _ = std::fs::remove_file(&bin);
            assert_eq!(out.status.code(), Some(0));
            assert_eq!(String::from_utf8_lossy(&out.stdout), expected);
        }

        // 3 & 4. Linux ARM64 + Linux x86_64 via Colima
        let colima_ok = std::process::Command::new("colima")
            .args(["ssh", "--", "true"])
            .output()
            .is_ok_and(|o| o.status.success());
        if colima_ok {
            let dir = workspace_root().join("target/lnx");
            let _ = std::fs::create_dir_all(&dir);
            for (name, target) in [
                ("linux_arm64", Target::LinuxArm64),
                ("linux_x86_64", Target::LinuxX86_64),
            ] {
                let elf = emit_target_binary(&ir, target).expect("elf emit");
                let bin = dir.join(format!("conc_{name}_{}", std::process::id()));
                std::fs::write(&bin, &elf).unwrap();
                std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
                let out = std::process::Command::new("colima")
                    .args(["ssh", "--"])
                    .arg(&bin)
                    .output()
                    .expect("run linux elf via colima");
                let _ = std::fs::remove_file(&bin);
                assert_eq!(out.status.code(), Some(0), "{name} non-zero exit");
                assert_eq!(String::from_utf8_lossy(&out.stdout), expected);
            }
        }

        // 5. WebAssembly (V8) & 6. RISC-V RV64IMFD emulator
        let pure_src = src.replace(
            "fn main() -> i64 with !IO {\n                print_i64(run_conc())\n                return 0\n            }",
            "fn main() -> i64 { return run_conc() }",
        );
        let (past, _) = check_source(&pure_src).expect("pure check ok");
        let pir = lower_module(&past);
        let wasm = emit_target_binary(&pir, Target::Wasm32).expect("wasm emit");
        if let Some(out) = run_wasm_in_node(&wasm, "console.log(e.main().toString());") {
            assert_eq!(out, "930", "Wasm V8 structured concurrency mismatch");
        }
        assert_eq!(compile_and_emulate_rv64(&pure_src).unwrap(), 930);
    }

    #[test]
    fn executes_linux_riscv64_elf64_binaries_via_pt_load_and_sys_exit() {
        let src = r#"
            @grad(target: sq_loss, wrt: w)
            fn sq_loss(w: f64, x: f64, y: f64) -> f64 {
                d := w * x - y
                return d * d
            }
            fn square(x: i64) -> i64 { return x * x }
            fn main() -> i64 with !IO {
                // grad_sq_loss(3.0, 4.0, 10.0) = 2*(12-10)*4 = 16.0
                g := f64_to_i64(grad_sq_loss(3.0, 4.0, 10.0))
                // task_par_sum(square, 1, 6) = 1 + 4 + 9 + 16 + 25 = 55
                s := task_par_sum(square, 1, 6)
                print_str("Apsis RV64 Linux Ready")
                print_i64(g + s)
                print_i64(0)
                print_i64(-42)
                return g + s
            }
        "#;
        let (ast, _) = check_source(src).expect("check ok");
        let ir = lower_module(&ast);
        let elf = emit_target_binary(&ir, Target::LinuxRiscv64).expect("linux-riscv64 elf emit");
        let mut emu = rv64_emu::Rv64Emu::from_elf(&elf, 1 << 20).expect("load ELF64");
        let exit_code = emu.run(5_000_000).expect("run linux-riscv64 ELF64");
        assert_eq!(exit_code, 71, "linux-riscv64 ELF64 SYS_exit code mismatch");
        assert_eq!(
            String::from_utf8_lossy(&emu.stdout),
            "Apsis RV64 Linux Ready\n71\n0\n-42\n"
        );
    }

    #[test]
    fn executes_pqc_mlkem_ntt_and_secret_buf_zeroize_across_all_six_targets() {
        use std::os::unix::fs::PermissionsExt;

        let src = r#"
            import std.crypto
            fn mlkem_demo() -> i64 {
                sb := secret_buf_new(4)
                _0 := secret_buf_push(inout sb, secret(1234))
                _1 := secret_buf_push(inout sb, secret(2500))
                a := secret_buf_get(sb, 0)
                b := secret_buf_get(sb, 1)
                // ML-KEM q=3329 Cooley-Tukey NTT butterfly with zeta=17
                lo := mlkem_ntt_butterfly_lo(a, b, 17)
                hi := mlkem_ntt_butterfly_hi(a, b, 17)
                secret_buf_zeroize(take sb)
                // lo = (1234 + 2500*17) mod 3329 = 457
                // hi = (1234 - 2500*17) mod 3329 = 2011
                return lo.declassify() * 10000 + hi.declassify()
            }
            fn main() -> i64 with !IO {
                print_i64(mlkem_demo())
                return 0
            }
        "#;
        let mut visited = std::collections::BTreeSet::new();
        let ast = apsis_core::loader::resolve_source_with_imports(src, None, &mut visited)
            .expect("resolve std.crypto");
        let mut checker = apsis_core::checker::Checker::new();
        checker.check_module(&ast).expect("pqc check ok");
        let ir = lower_module(&ast);
        let expected = "4572011\n";

        // 1. VM
        let mut vm = apsis_ir::Vm::new(&ir, apsis_ir::Timeline::new_live());
        let (ret, _) = vm.call_fn("main", vec![]).expect("vm run");
        assert_eq!(ret, apsis_ir::Val::Int(0));
        assert_eq!(vm.timeline.stdout_log.join("\n") + "\n", expected);

        // 2. macOS ARM64 native
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let macho = emit_target_binary(&ir, Target::MacosArm64).expect("macho emit");
            let bin = std::env::temp_dir().join(format!("apsis_pqc_mac_{}", std::process::id()));
            std::fs::write(&bin, &macho).unwrap();
            std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
            let out = std::process::Command::new(&bin)
                .output()
                .expect("run macos-arm64");
            let _ = std::fs::remove_file(&bin);
            assert_eq!(out.status.code(), Some(0));
            assert_eq!(String::from_utf8_lossy(&out.stdout), expected);
        }

        // 3 & 4. Linux ARM64 + Linux x86_64 via Colima
        let colima_ok = std::process::Command::new("colima")
            .args(["ssh", "--", "true"])
            .output()
            .is_ok_and(|o| o.status.success());
        if colima_ok {
            let dir = workspace_root().join("target/lnx");
            let _ = std::fs::create_dir_all(&dir);
            for (name, target) in [
                ("linux_arm64", Target::LinuxArm64),
                ("linux_x86_64", Target::LinuxX86_64),
            ] {
                let elf = emit_target_binary(&ir, target).expect("elf emit");
                let bin = dir.join(format!("pqc_{name}_{}", std::process::id()));
                std::fs::write(&bin, &elf).unwrap();
                std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
                let out = std::process::Command::new("colima")
                    .args(["ssh", "--"])
                    .arg(&bin)
                    .output()
                    .expect("run linux elf via colima");
                let _ = std::fs::remove_file(&bin);
                assert_eq!(out.status.code(), Some(0), "{name} non-zero exit");
                assert_eq!(String::from_utf8_lossy(&out.stdout), expected);
            }
        }

        // 5. Linux RISC-V 64 ELF64 (with SYS_write stdout!)
        let rv_elf = emit_target_binary(&ir, Target::LinuxRiscv64).expect("rv64 elf emit");
        let mut rv_emu = rv64_emu::Rv64Emu::from_elf(&rv_elf, 1 << 20).expect("load rv64 elf");
        assert_eq!(rv_emu.run(5_000_000).expect("run rv64 elf"), 0);
        assert_eq!(String::from_utf8_lossy(&rv_emu.stdout), expected);

        // 6. WebAssembly (V8)
        let pure_src = src.replace(
            "fn main() -> i64 with !IO {\n                print_i64(mlkem_demo())\n                return 0\n            }",
            "fn main() -> i64 { return mlkem_demo() }",
        );
        let mut pv = std::collections::BTreeSet::new();
        let past = apsis_core::loader::resolve_source_with_imports(&pure_src, None, &mut pv)
            .expect("resolve pure");
        let pir = lower_module(&past);
        let wasm = emit_target_binary(&pir, Target::Wasm32).expect("wasm emit");
        if let Some(out) = run_wasm_in_node(&wasm, "console.log(e.main().toString());") {
            assert_eq!(out, "4572011", "Wasm V8 ML-KEM NTT mismatch");
        }
    }

    #[test]
    fn emits_real_recursive_openqasm3_subcircuits_with_computed_angles() {
        let src = r#"
            fn bell_rotate(theta: f64, inout q0: ~Qubit, inout q1: ~Qubit) {
                h_gate(inout q0)
                cnot_gate(inout q0, inout q1)
                rz_gate(theta * 2.0, inout q1)
                cz_gate(inout q0, inout q1)
            }
            fn main() -> f64 {
                q0 := alloc_zero_qubit()
                q1 := alloc_zero_qubit()
                bell_rotate(0.75, inout q0, inout q1)
                e := measure_z_expectation(take q0)
                _e2 := measure_z_expectation(take q1)
                return e
            }
        "#;
        let (ast, _) = check_source(src).expect("qasm check ok");
        let ir = lower_module(&ast);
        let qasm_bytes = emit_target_binary(&ir, Target::OpenQasm3).expect("qasm emit ok");
        let qasm = String::from_utf8(qasm_bytes).expect("utf8");
        assert!(qasm.contains("OPENQASM 3.0;"), "got:\n{qasm}");
        assert!(qasm.contains("qubit[2] q;"), "got:\n{qasm}");
        assert!(qasm.contains("h q[0];"), "got:\n{qasm}");
        assert!(qasm.contains("cx q[0], q[1];"), "got:\n{qasm}");
        assert!(qasm.contains("rz(1.50000000) q[1];"), "got:\n{qasm}");
        assert!(qasm.contains("cz q[0], q[1];"), "got:\n{qasm}");
        assert!(qasm.contains("c[0] = measure q[0];"), "got:\n{qasm}");
        assert!(qasm.contains("c[1] = measure q[1];"), "got:\n{qasm}");
    }

    #[test]
    fn executes_bounded_chan_select2_cancel_and_race_across_all_six_targets() {
        use std::os::unix::fs::PermissionsExt;

        let src = r#"
            fn double_val(x: i64) -> i64 {
                task_yield()
                return x * 2
            }
            fn run_all() -> i64 {
                c1 := chan_bounded(2)
                c2 := chan_bounded(2)
                ok1 := chan_try_send(inout c1, 10)
                ok2 := chan_try_send(inout c1, 20)
                full := chan_try_send(inout c1, 30)
                n1 := chan_len(c1)
                sel_a := chan_select2(inout c1, inout c2)
                v1 := chan_recv(inout c1)
                v2 := chan_recv(inout c1)
                _ok3 := chan_try_send(inout c2, 50)
                sel_b := chan_select2(inout c1, inout c2)
                v3 := chan_recv(inout c2)
                chan_close(take c1)
                chan_close(take c2)
                t_unused := task_spawn(double_val, 99)
                task_cancel(take t_unused)
                raced := task_race(double_val, 7, double_val, 7)
                mut score := v1 + v2 + v3 + raced + n1 + sel_a + sel_b
                if ok1 && ok2 && !full {
                    score = score + 100
                }
                return score
            }
            fn main() -> i64 with !IO {
                print_i64(run_all())
                return 0
            }
        "#;
        let (ast, _) = check_source(src).expect("check ok");
        let ir = lower_module(&ast);
        let expected = "199\n";

        // 1. VM (real OS threads + Condvar bounded channels)
        let mut vm = apsis_ir::Vm::new(&ir, apsis_ir::Timeline::new_live());
        let (ret, _) = vm.call_fn("main", vec![]).expect("vm run");
        assert_eq!(ret, apsis_ir::Val::Int(0));
        assert_eq!(vm.timeline.stdout_log.join("\n") + "\n", expected);

        // 2. macOS ARM64 native
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let macho = emit_target_binary(&ir, Target::MacosArm64).expect("macho emit");
            let bin = std::env::temp_dir().join(format!("apsis_sel_mac_{}", std::process::id()));
            std::fs::write(&bin, &macho).unwrap();
            std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
            let out = std::process::Command::new(&bin)
                .output()
                .expect("run macos-arm64");
            let _ = std::fs::remove_file(&bin);
            assert_eq!(out.status.code(), Some(0));
            assert_eq!(String::from_utf8_lossy(&out.stdout), expected);
        }

        // 3 & 4. Linux ARM64 + Linux x86_64 via Colima
        let colima_ok = std::process::Command::new("colima")
            .args(["ssh", "--", "true"])
            .output()
            .is_ok_and(|o| o.status.success());
        if colima_ok {
            let dir = workspace_root().join("target/lnx");
            let _ = std::fs::create_dir_all(&dir);
            for (name, target) in [
                ("linux_arm64", Target::LinuxArm64),
                ("linux_x86_64", Target::LinuxX86_64),
            ] {
                let elf = emit_target_binary(&ir, target).expect("elf emit");
                let bin = dir.join(format!("sel_{name}_{}", std::process::id()));
                std::fs::write(&bin, &elf).unwrap();
                std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
                let out = std::process::Command::new("colima")
                    .args(["ssh", "--"])
                    .arg(&bin)
                    .output()
                    .expect("run linux elf via colima");
                let _ = std::fs::remove_file(&bin);
                assert_eq!(out.status.code(), Some(0), "{name} non-zero exit");
                assert_eq!(String::from_utf8_lossy(&out.stdout), expected);
            }
        }

        // 5. Linux RISC-V 64 ELF64
        let rv_elf = emit_target_binary(&ir, Target::LinuxRiscv64).expect("rv64 elf emit");
        let mut rv_emu = rv64_emu::Rv64Emu::from_elf(&rv_elf, 1 << 20).expect("load rv64 elf");
        assert_eq!(rv_emu.run(5_000_000).expect("run rv64 elf"), 0);
        assert_eq!(String::from_utf8_lossy(&rv_emu.stdout), expected);

        // 6. WebAssembly (V8)
        let pure_src = src.replace(
            "fn main() -> i64 with !IO {\n                print_i64(run_all())\n                return 0\n            }",
            "fn main() -> i64 { return run_all() }",
        );
        let (past, _) = check_source(&pure_src).expect("pure check ok");
        let pir = lower_module(&past);
        let wasm = emit_target_binary(&pir, Target::Wasm32).expect("wasm emit");
        if let Some(out) = run_wasm_in_node(&wasm, "console.log(e.main().toString());") {
            assert_eq!(out, "199", "Wasm V8 bounded chan/select2 mismatch");
        }
    }

    #[test]
    fn executes_zig_defer_lifo_and_elixir_pipe_across_all_six_targets() {
        use std::os::unix::fs::PermissionsExt;

        let src = r#"
            fn double(x: i64) -> i64 { return x * 2 }
            fn add_k(x: i64, k: i64) -> i64 { return x + k }
            fn run_pipeline(seed: i64, early: bool) -> i64 {
                a := arena_new(4)
                defer arena_free(take a)
                sb := secret_buf_new(2)
                defer secret_buf_zeroize(take sb)
                _0 := arena_push(inout a, seed)
                _1 := secret_buf_push(inout sb, secret(seed))
                if early {
                    return arena_get(a, 0) |> double |> add_k(5)
                }
                return arena_get(a, 0) |> double |> add_k(10) |> double
            }
            fn main() -> i64 with !IO {
                // 25 + 60 = 85
                print_i64(run_pipeline(10, true) + run_pipeline(10, false))
                return 0
            }
        "#;
        let (ast, _) = check_source(src).expect("check ok");
        let ir = lower_module(&ast);
        let expected = "85\n";

        // 1. VM
        let mut vm = apsis_ir::Vm::new(&ir, apsis_ir::Timeline::new_live());
        let (ret, _) = vm.call_fn("main", vec![]).expect("vm run");
        assert_eq!(ret, apsis_ir::Val::Int(0));
        assert_eq!(vm.timeline.stdout_log.join("\n") + "\n", expected);

        // 2. macOS ARM64 native
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let macho = emit_target_binary(&ir, Target::MacosArm64).expect("macho emit");
            let bin = std::env::temp_dir().join(format!("apsis_defer_mac_{}", std::process::id()));
            std::fs::write(&bin, &macho).unwrap();
            std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
            let out = std::process::Command::new(&bin)
                .output()
                .expect("run macos-arm64");
            let _ = std::fs::remove_file(&bin);
            assert_eq!(out.status.code(), Some(0));
            assert_eq!(String::from_utf8_lossy(&out.stdout), expected);
        }

        // 3 & 4. Linux ARM64 + Linux x86_64 via Colima
        let colima_ok = std::process::Command::new("colima")
            .args(["ssh", "--", "true"])
            .output()
            .is_ok_and(|o| o.status.success());
        if colima_ok {
            let dir = workspace_root().join("target/lnx");
            let _ = std::fs::create_dir_all(&dir);
            for (name, target) in [
                ("linux_arm64", Target::LinuxArm64),
                ("linux_x86_64", Target::LinuxX86_64),
            ] {
                let elf = emit_target_binary(&ir, target).expect("elf emit");
                let bin = dir.join(format!("defer_{name}_{}", std::process::id()));
                std::fs::write(&bin, &elf).unwrap();
                std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
                let out = std::process::Command::new("colima")
                    .args(["ssh", "--"])
                    .arg(&bin)
                    .output()
                    .expect("run linux elf via colima");
                let _ = std::fs::remove_file(&bin);
                assert_eq!(out.status.code(), Some(0), "{name} non-zero exit");
                assert_eq!(String::from_utf8_lossy(&out.stdout), expected);
            }
        }

        // 5. Linux RISC-V 64 ELF64
        let rv_elf = emit_target_binary(&ir, Target::LinuxRiscv64).expect("rv64 elf emit");
        let mut rv_emu = rv64_emu::Rv64Emu::from_elf(&rv_elf, 1 << 20).expect("load rv64 elf");
        assert_eq!(rv_emu.run(5_000_000).expect("run rv64 elf"), 0);
        assert_eq!(String::from_utf8_lossy(&rv_emu.stdout), expected);

        // 6. WebAssembly (V8)
        let pure_src = src.replace(
            "fn main() -> i64 with !IO {\n                // 25 + 60 = 85\n                print_i64(run_pipeline(10, true) + run_pipeline(10, false))\n                return 0\n            }",
            "fn main() -> i64 { return run_pipeline(10, true) + run_pipeline(10, false) }",
        );
        let (past, _) = check_source(&pure_src).expect("pure check ok");
        let pir = lower_module(&past);
        let wasm = emit_target_binary(&pir, Target::Wasm32).expect("wasm emit");
        if let Some(out) = run_wasm_in_node(&wasm, "console.log(e.main().toString());") {
            assert_eq!(out, "85", "Wasm V8 defer/pipe mismatch");
        }
    }

    #[test]
    fn executes_result_option_try_distinct_and_unit_enum_across_all_six_targets() {
        use std::os::unix::fs::PermissionsExt;

        let core_src = std::fs::read_to_string(
            workspace_root().join("examples/17_result_option_distinct.apsis"),
        )
        .expect("read example 17");
        let io_src = core_src.replace(
            "fn main() -> i64 {\n    return test_result_option_distinct()\n}",
            "fn main() -> i64 with !IO {\n    print_i64(test_result_option_distinct())\n    return 0\n}",
        );
        let (ast, _) = check_source(&io_src).expect("check example 17 io");
        let ir = lower_module(&ast);
        let expected = "68\n";

        // 1. VM
        let mut vm = apsis_ir::Vm::new(&ir, apsis_ir::Timeline::new_live());
        let (ret, _) = vm.call_fn("main", vec![]).expect("vm run");
        assert_eq!(ret, apsis_ir::Val::Int(0));
        assert_eq!(vm.timeline.stdout_log.join("\n") + "\n", expected);

        // 2. macOS ARM64 native
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let macho = emit_target_binary(&ir, Target::MacosArm64).expect("macho emit");
            let bin = std::env::temp_dir().join(format!("apsis_res_mac_{}", std::process::id()));
            std::fs::write(&bin, &macho).unwrap();
            std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
            let out = std::process::Command::new(&bin)
                .output()
                .expect("run macos-arm64");
            let _ = std::fs::remove_file(&bin);
            assert_eq!(out.status.code(), Some(0));
            assert_eq!(String::from_utf8_lossy(&out.stdout), expected);
        }

        // 3 & 4. Linux ARM64 + Linux x86_64 via Colima
        let colima_ok = std::process::Command::new("colima")
            .args(["ssh", "--", "true"])
            .output()
            .is_ok_and(|o| o.status.success());
        if colima_ok {
            let dir = workspace_root().join("target/lnx");
            let _ = std::fs::create_dir_all(&dir);
            for (name, target) in [
                ("linux_arm64", Target::LinuxArm64),
                ("linux_x86_64", Target::LinuxX86_64),
            ] {
                let elf = emit_target_binary(&ir, target).expect("elf emit");
                let bin = dir.join(format!("res_{name}_{}", std::process::id()));
                std::fs::write(&bin, &elf).unwrap();
                std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
                let out = std::process::Command::new("colima")
                    .args(["ssh", "--"])
                    .arg(&bin)
                    .output()
                    .expect("run linux elf via colima");
                let _ = std::fs::remove_file(&bin);
                assert_eq!(out.status.code(), Some(0), "{name} non-zero exit");
                assert_eq!(String::from_utf8_lossy(&out.stdout), expected);
            }
        }

        // 5. Linux RISC-V 64 ELF64
        let rv_elf = emit_target_binary(&ir, Target::LinuxRiscv64).expect("rv64 elf emit");
        let mut rv_emu = rv64_emu::Rv64Emu::from_elf(&rv_elf, 1 << 20).expect("load rv64 elf");
        assert_eq!(rv_emu.run(5_000_000).expect("run rv64 elf"), 0);
        assert_eq!(String::from_utf8_lossy(&rv_emu.stdout), expected);

        // 6. WebAssembly (V8)
        let (past, _) = check_source(&core_src).expect("pure check ok");
        let pir = lower_module(&past);
        let wasm = emit_target_binary(&pir, Target::Wasm32).expect("wasm emit");
        if let Some(out) = run_wasm_in_node(&wasm, "console.log(e.main().toString());") {
            assert_eq!(out, "68", "Wasm V8 result/option/distinct/enum mismatch");
        }
    }

    #[test]
    fn emits_webgpu_wgsl_for_straight_line_and_multi_block_bitwise_kernels() {
        // 1. Straight-line autodiff shader (example 08)
        let ex08 =
            std::fs::read_to_string(workspace_root().join("examples/08_gpu_shader_kernel.apsis"))
                .expect("read example 08");
        let (ast08, _) = check_source(&ex08).expect("check ex08");
        let ir08 = lower_module(&ast08);
        let wgsl08 =
            String::from_utf8(emit_target_binary(&ir08, Target::WebGpuWgsl).expect("wgsl ex08"))
                .expect("utf8 wgsl");
        assert!(wgsl08.contains("@group(0) @binding(0) var<storage, read>"));
        assert!(wgsl08.contains("var<storage, read_write> spring_force_kernel_out: array<f32>"));
        assert!(wgsl08.contains("@compute @workgroup_size(64)"));
        assert!(wgsl08
            .contains("fn spring_force_kernel(@builtin(global_invocation_id) gid: vec3<u32>)"));
        assert!(wgsl08.contains("fn grad_energy_term("));

        // 2. Multi-block control-flow + bitwise + verify_or kernel
        let cfg_src = r#"
            @shader
            fn guarded_loop_shift(n: i64, mask: i64) -> i64 {
                mut i: i64 = n
                mut acc: i64 = 0
                while i > 0 {
                    acc = (acc + ((i & mask) ^ (i >> 1)))
                    i -= 1
                }
                c := claim(acc)
                return c.verify_or(|v| v >= 0, 0)
            }
        "#;
        let (ast_cfg, _) = check_source(cfg_src).expect("check cfg wgsl");
        let ir_cfg = lower_module(&ast_cfg);
        let wgsl_cfg =
            String::from_utf8(emit_target_binary(&ir_cfg, Target::WebGpuWgsl).expect("wgsl cfg"))
                .expect("utf8 wgsl cfg");
        assert!(wgsl_cfg.contains("loop {\n        switch (_bb) {"));
        assert!(wgsl_cfg.contains("bitcast<u32>"));
        assert!(wgsl_cfg.contains("select("));
        assert!(wgsl_cfg.contains("guarded_loop_shift_out[tid]"));
    }

    #[test]
    fn executes_refinement_subtypes_across_all_six_targets() {
        use std::os::unix::fs::PermissionsExt;

        let core_src =
            std::fs::read_to_string(workspace_root().join("examples/19_refinement_subtypes.apsis"))
                .expect("read example 19");
        let io_src = core_src.replace(
            "fn main() -> i64 {\n    return test_refinement_subtypes()\n}",
            "fn main() -> i64 with !IO {\n    print_i64(test_refinement_subtypes())\n    return 0\n}",
        );
        let (ast, _) = check_source(&io_src).expect("check example 19 io");
        let ir = lower_module(&ast);
        let expected = "125\n";

        // 1. VM
        let mut vm = apsis_ir::Vm::new(&ir, apsis_ir::Timeline::new_live());
        let (ret, _) = vm.call_fn("main", vec![]).expect("vm run");
        assert_eq!(ret, apsis_ir::Val::Int(0));
        assert_eq!(vm.timeline.stdout_log.join("\n") + "\n", expected);

        // 2. macOS ARM64 native
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let macho = emit_target_binary(&ir, Target::MacosArm64).expect("macho emit");
            let bin = std::env::temp_dir().join(format!("apsis_ref_mac_{}", std::process::id()));
            std::fs::write(&bin, &macho).unwrap();
            std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
            let out = std::process::Command::new(&bin)
                .output()
                .expect("run macos-arm64");
            let _ = std::fs::remove_file(&bin);
            assert_eq!(out.status.code(), Some(0));
            assert_eq!(String::from_utf8_lossy(&out.stdout), expected);
        }

        // 3 & 4. Linux ARM64 + Linux x86_64 via Colima
        let colima_ok = std::process::Command::new("colima")
            .args(["ssh", "--", "true"])
            .output()
            .is_ok_and(|o| o.status.success());
        if colima_ok {
            let dir = workspace_root().join("target/lnx");
            let _ = std::fs::create_dir_all(&dir);
            for (name, target) in [
                ("linux_arm64", Target::LinuxArm64),
                ("linux_x86_64", Target::LinuxX86_64),
            ] {
                let elf = emit_target_binary(&ir, target).expect("elf emit");
                let bin = dir.join(format!("ref_{name}_{}", std::process::id()));
                std::fs::write(&bin, &elf).unwrap();
                std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
                let out = std::process::Command::new("colima")
                    .args(["ssh", "--"])
                    .arg(&bin)
                    .output()
                    .expect("run linux elf via colima");
                let _ = std::fs::remove_file(&bin);
                assert_eq!(out.status.code(), Some(0), "{name} non-zero exit");
                assert_eq!(String::from_utf8_lossy(&out.stdout), expected);
            }
        }

        // 5. Linux RISC-V 64 ELF64
        let rv_elf = emit_target_binary(&ir, Target::LinuxRiscv64).expect("rv64 elf emit");
        let mut rv_emu = rv64_emu::Rv64Emu::from_elf(&rv_elf, 1 << 20).expect("load rv64 elf");
        assert_eq!(rv_emu.run(5_000_000).expect("run rv64 elf"), 0);
        assert_eq!(String::from_utf8_lossy(&rv_emu.stdout), expected);

        // 6. WebAssembly (V8)
        let (past, _) = check_source(&core_src).expect("pure check ok");
        let pir = lower_module(&past);
        let wasm = emit_target_binary(&pir, Target::Wasm32).expect("wasm emit");
        if let Some(out) = run_wasm_in_node(&wasm, "console.log(e.main().toString());") {
            assert_eq!(out, "125", "Wasm V8 refinement subtypes mismatch");
        }
    }

    #[test]
    fn executes_const_std_fin_and_std_bio_across_all_six_targets() {
        use std::os::unix::fs::PermissionsExt;

        let core_src =
            std::fs::read_to_string(workspace_root().join("examples/20_const_fin_bio.apsis"))
                .expect("read example 20");
        let io_src = core_src.replace(
            "fn main() -> i64 {\n    return test_const_fin_and_bio()\n}",
            "fn main() -> i64 with !IO {\n    print_i64(test_const_fin_and_bio())\n    return 0\n}",
        );
        let (ast, _) = check_source(&io_src).expect("check example 20 io");
        let ir = lower_module(&ast);
        let expected = "110782\n";

        // 1. VM
        let mut vm = apsis_ir::Vm::new(&ir, apsis_ir::Timeline::new_live());
        let (ret, _) = vm.call_fn("main", vec![]).expect("vm run");
        assert_eq!(ret, apsis_ir::Val::Int(0));
        assert_eq!(vm.timeline.stdout_log.join("\n") + "\n", expected);

        // 2. macOS ARM64 native
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let macho = emit_target_binary(&ir, Target::MacosArm64).expect("macho emit");
            let bin = std::env::temp_dir().join(format!("apsis_finbio_mac_{}", std::process::id()));
            std::fs::write(&bin, &macho).unwrap();
            std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
            let out = std::process::Command::new(&bin)
                .output()
                .expect("run macos-arm64");
            let _ = std::fs::remove_file(&bin);
            assert_eq!(out.status.code(), Some(0));
            assert_eq!(String::from_utf8_lossy(&out.stdout), expected);
        }

        // 3 & 4. Linux ARM64 + Linux x86_64 via Colima
        let colima_ok = std::process::Command::new("colima")
            .args(["ssh", "--", "true"])
            .output()
            .is_ok_and(|o| o.status.success());
        if colima_ok {
            let dir = workspace_root().join("target/lnx");
            let _ = std::fs::create_dir_all(&dir);
            for (name, target) in [
                ("linux_arm64", Target::LinuxArm64),
                ("linux_x86_64", Target::LinuxX86_64),
            ] {
                let elf = emit_target_binary(&ir, target).expect("elf emit");
                let bin = dir.join(format!("finbio_{name}_{}", std::process::id()));
                std::fs::write(&bin, &elf).unwrap();
                std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
                let out = std::process::Command::new("colima")
                    .args(["ssh", "--"])
                    .arg(&bin)
                    .output()
                    .expect("run linux elf via colima");
                let _ = std::fs::remove_file(&bin);
                assert_eq!(out.status.code(), Some(0), "{name} non-zero exit");
                assert_eq!(String::from_utf8_lossy(&out.stdout), expected);
            }
        }

        // 5. Linux RISC-V 64 ELF64
        let rv_elf = emit_target_binary(&ir, Target::LinuxRiscv64).expect("rv64 elf emit");
        let mut rv_emu = rv64_emu::Rv64Emu::from_elf(&rv_elf, 1 << 20).expect("load rv64 elf");
        assert_eq!(rv_emu.run(5_000_000).expect("run rv64 elf"), 0);
        assert_eq!(String::from_utf8_lossy(&rv_emu.stdout), expected);

        // 6. WebAssembly (V8)
        let (past, _) = check_source(&core_src).expect("pure check ok");
        let pir = lower_module(&past);
        let wasm = emit_target_binary(&pir, Target::Wasm32).expect("wasm emit");
        if let Some(out) = run_wasm_in_node(&wasm, "console.log(e.main().toString());") {
            assert_eq!(out, "110782", "Wasm V8 const/fin/bio mismatch");
        }
    }

    #[test]
    fn executes_scalarized_structs_and_inout_field_mutation_across_all_six_targets() {
        use std::os::unix::fs::PermissionsExt;

        let core_src =
            std::fs::read_to_string(workspace_root().join("examples/21_scalarized_structs.apsis"))
                .expect("read example 21");
        let io_src = core_src.replace(
            "fn main() -> i64 {\n    return test_scalarized_structs()\n}",
            "fn main() -> i64 with !IO {\n    print_i64(test_scalarized_structs())\n    return 0\n}",
        );
        let (ast, _) = check_source(&io_src).expect("check example 21 io");
        let ir = lower_module(&ast);
        let expected = "91\n";

        // 1. VM
        let mut vm = apsis_ir::Vm::new(&ir, apsis_ir::Timeline::new_live());
        let (ret, _) = vm.call_fn("main", vec![]).expect("vm run");
        assert_eq!(ret, apsis_ir::Val::Int(0));
        assert_eq!(vm.timeline.stdout_log.join("\n") + "\n", expected);

        // 2. macOS ARM64 native
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let macho = emit_target_binary(&ir, Target::MacosArm64).expect("macho emit");
            let bin = std::env::temp_dir().join(format!("apsis_sroa_mac_{}", std::process::id()));
            std::fs::write(&bin, &macho).unwrap();
            std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
            let out = std::process::Command::new(&bin)
                .output()
                .expect("run macos-arm64");
            let _ = std::fs::remove_file(&bin);
            assert_eq!(out.status.code(), Some(0));
            assert_eq!(String::from_utf8_lossy(&out.stdout), expected);
        }

        // 3 & 4. Linux ARM64 + Linux x86_64 via Colima
        let colima_ok = std::process::Command::new("colima")
            .args(["ssh", "--", "true"])
            .output()
            .is_ok_and(|o| o.status.success());
        if colima_ok {
            let dir = workspace_root().join("target/lnx");
            let _ = std::fs::create_dir_all(&dir);
            for (name, target) in [
                ("linux_arm64", Target::LinuxArm64),
                ("linux_x86_64", Target::LinuxX86_64),
            ] {
                let elf = emit_target_binary(&ir, target).expect("elf emit");
                let bin = dir.join(format!("sroa_{name}_{}", std::process::id()));
                std::fs::write(&bin, &elf).unwrap();
                std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
                let out = std::process::Command::new("colima")
                    .args(["ssh", "--"])
                    .arg(&bin)
                    .output()
                    .expect("run linux elf via colima");
                let _ = std::fs::remove_file(&bin);
                assert_eq!(out.status.code(), Some(0), "{name} non-zero exit");
                assert_eq!(String::from_utf8_lossy(&out.stdout), expected);
            }
        }

        // 5. Linux RISC-V 64 ELF64
        let rv_elf = emit_target_binary(&ir, Target::LinuxRiscv64).expect("rv64 elf emit");
        let mut rv_emu = rv64_emu::Rv64Emu::from_elf(&rv_elf, 1 << 20).expect("load rv64 elf");
        assert_eq!(rv_emu.run(5_000_000).expect("run rv64 elf"), 0);
        assert_eq!(String::from_utf8_lossy(&rv_emu.stdout), expected);

        // 6. WebAssembly (V8)
        let (past, _) = check_source(&core_src).expect("pure check ok");
        let pir = lower_module(&past);
        let wasm = emit_target_binary(&pir, Target::Wasm32).expect("wasm emit");
        if let Some(out) = run_wasm_in_node(&wasm, "console.log(e.main().toString());") {
            assert_eq!(out, "91", "Wasm V8 scalarized structs mismatch");
        }
    }

    #[test]
    fn executes_traits_and_impl_methods_across_all_six_targets() {
        use std::os::unix::fs::PermissionsExt;

        let core_src =
            std::fs::read_to_string(workspace_root().join("examples/22_traits_and_impls.apsis"))
                .expect("read example 22");
        let io_src = core_src.replace(
            "fn main() -> i64 {\n    return test_traits_and_impls()\n}",
            "fn main() -> i64 with !IO {\n    print_i64(test_traits_and_impls())\n    return 0\n}",
        );
        let (ast, _) = check_source(&io_src).expect("check example 22 io");
        let ir = lower_module(&ast);
        let expected = "491\n";

        // 1. VM
        let mut vm = apsis_ir::Vm::new(&ir, apsis_ir::Timeline::new_live());
        let (ret, _) = vm.call_fn("main", vec![]).expect("vm run");
        assert_eq!(ret, apsis_ir::Val::Int(0));
        assert_eq!(vm.timeline.stdout_log.join("\n") + "\n", expected);

        // 2. macOS ARM64 native
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let macho = emit_target_binary(&ir, Target::MacosArm64).expect("macho emit");
            let bin = std::env::temp_dir().join(format!("apsis_impl_mac_{}", std::process::id()));
            std::fs::write(&bin, &macho).unwrap();
            std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
            let out = std::process::Command::new(&bin)
                .output()
                .expect("run macos-arm64");
            let _ = std::fs::remove_file(&bin);
            assert_eq!(out.status.code(), Some(0));
            assert_eq!(String::from_utf8_lossy(&out.stdout), expected);
        }

        // 3 & 4. Linux ARM64 + Linux x86_64 via Colima
        let colima_ok = std::process::Command::new("colima")
            .args(["ssh", "--", "true"])
            .output()
            .is_ok_and(|o| o.status.success());
        if colima_ok {
            let dir = workspace_root().join("target/lnx");
            let _ = std::fs::create_dir_all(&dir);
            for (name, target) in [
                ("linux_arm64", Target::LinuxArm64),
                ("linux_x86_64", Target::LinuxX86_64),
            ] {
                let elf = emit_target_binary(&ir, target).expect("elf emit");
                let bin = dir.join(format!("impl_{name}_{}", std::process::id()));
                std::fs::write(&bin, &elf).unwrap();
                std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
                let out = std::process::Command::new("colima")
                    .args(["ssh", "--"])
                    .arg(&bin)
                    .output()
                    .expect("run linux elf via colima");
                let _ = std::fs::remove_file(&bin);
                assert_eq!(out.status.code(), Some(0), "{name} non-zero exit");
                assert_eq!(String::from_utf8_lossy(&out.stdout), expected);
            }
        }

        // 5. Linux RISC-V 64 ELF64
        let rv_elf = emit_target_binary(&ir, Target::LinuxRiscv64).expect("rv64 elf emit");
        let mut rv_emu = rv64_emu::Rv64Emu::from_elf(&rv_elf, 1 << 20).expect("load rv64 elf");
        assert_eq!(rv_emu.run(5_000_000).expect("run rv64 elf"), 0);
        assert_eq!(String::from_utf8_lossy(&rv_emu.stdout), expected);

        // 6. WebAssembly (V8)
        let (past, _) = check_source(&core_src).expect("pure check ok");
        let pir = lower_module(&past);
        let wasm = emit_target_binary(&pir, Target::Wasm32).expect("wasm emit");
        if let Some(out) = run_wasm_in_node(&wasm, "console.log(e.main().toString());") {
            assert_eq!(out, "491", "Wasm V8 traits/impls mismatch");
        }
    }

    #[test]
    fn executes_for_range_and_mutable_indexed_arrays_across_all_six_targets() {
        use std::os::unix::fs::PermissionsExt;

        let core_src =
            std::fs::read_to_string(workspace_root().join("examples/23_for_and_arrays.apsis"))
                .expect("read example 23");
        let io_src = core_src.replace(
            "fn main() -> i64 {\n    return test_for_and_mutable_arrays()\n}",
            "fn main() -> i64 with !IO {\n    print_i64(test_for_and_mutable_arrays())\n    return 0\n}",
        );
        let (ast, _) = check_source(&io_src).expect("check example 23 io");
        let ir = lower_module(&ast);
        let expected = "266\n";

        // 1. VM
        let mut vm = apsis_ir::Vm::new(&ir, apsis_ir::Timeline::new_live());
        let (ret, _) = vm.call_fn("main", vec![]).expect("vm run");
        assert_eq!(ret, apsis_ir::Val::Int(0));
        assert_eq!(vm.timeline.stdout_log.join("\n") + "\n", expected);

        // 2. macOS ARM64 native
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let macho = emit_target_binary(&ir, Target::MacosArm64).expect("macho emit");
            let bin = std::env::temp_dir().join(format!("apsis_for_mac_{}", std::process::id()));
            std::fs::write(&bin, &macho).unwrap();
            std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
            let out = std::process::Command::new(&bin)
                .output()
                .expect("run macos-arm64");
            let _ = std::fs::remove_file(&bin);
            assert_eq!(out.status.code(), Some(0));
            assert_eq!(String::from_utf8_lossy(&out.stdout), expected);
        }

        // 3 & 4. Linux ARM64 + Linux x86_64 via Colima
        let colima_ok = std::process::Command::new("colima")
            .args(["ssh", "--", "true"])
            .output()
            .is_ok_and(|o| o.status.success());
        if colima_ok {
            let dir = workspace_root().join("target/lnx");
            let _ = std::fs::create_dir_all(&dir);
            for (name, target) in [
                ("linux_arm64", Target::LinuxArm64),
                ("linux_x86_64", Target::LinuxX86_64),
            ] {
                let elf = emit_target_binary(&ir, target).expect("elf emit");
                let bin = dir.join(format!("for_{name}_{}", std::process::id()));
                std::fs::write(&bin, &elf).unwrap();
                std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
                let out = std::process::Command::new("colima")
                    .args(["ssh", "--"])
                    .arg(&bin)
                    .output()
                    .expect("run linux elf via colima");
                let _ = std::fs::remove_file(&bin);
                assert_eq!(out.status.code(), Some(0), "{name} non-zero exit");
                assert_eq!(String::from_utf8_lossy(&out.stdout), expected);
            }
        }

        // 5. Linux RISC-V 64 ELF64
        let rv_elf = emit_target_binary(&ir, Target::LinuxRiscv64).expect("rv64 elf emit");
        let mut rv_emu = rv64_emu::Rv64Emu::from_elf(&rv_elf, 1 << 20).expect("load rv64 elf");
        assert_eq!(rv_emu.run(5_000_000).expect("run rv64 elf"), 0);
        assert_eq!(String::from_utf8_lossy(&rv_emu.stdout), expected);

        // 6. WebAssembly (V8)
        let (past, _) = check_source(&core_src).expect("pure check ok");
        let pir = lower_module(&past);
        let wasm = emit_target_binary(&pir, Target::Wasm32).expect("wasm emit");
        if let Some(out) = run_wasm_in_node(&wasm, "console.log(e.main().toString());") {
            assert_eq!(out, "266", "Wasm V8 for/arrays mismatch");
        }
    }

    #[test]
    fn executes_monomorphized_generics_across_all_six_targets() {
        use std::os::unix::fs::PermissionsExt;

        let core_src =
            std::fs::read_to_string(workspace_root().join("examples/24_generics_monomorph.apsis"))
                .expect("read example 24");
        let io_src = core_src.replace(
            "fn main() -> i64 {\n    return test_generics_monomorph()\n}",
            "fn main() -> i64 with !IO {\n    print_i64(test_generics_monomorph())\n    return 0\n}",
        );
        let (ast, _) = check_source(&io_src).expect("check example 24 io");
        let ir = lower_module(&ast);
        let expected = "143\n";

        // 1. VM
        let mut vm = apsis_ir::Vm::new(&ir, apsis_ir::Timeline::new_live());
        let (ret, _) = vm.call_fn("main", vec![]).expect("vm run");
        assert_eq!(ret, apsis_ir::Val::Int(0));
        assert_eq!(vm.timeline.stdout_log.join("\n") + "\n", expected);

        // 2. macOS ARM64 native
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let macho = emit_target_binary(&ir, Target::MacosArm64).expect("macho emit");
            let bin = std::env::temp_dir().join(format!("apsis_mono_mac_{}", std::process::id()));
            std::fs::write(&bin, &macho).unwrap();
            std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
            let out = std::process::Command::new(&bin)
                .output()
                .expect("run macos-arm64");
            let _ = std::fs::remove_file(&bin);
            assert_eq!(out.status.code(), Some(0));
            assert_eq!(String::from_utf8_lossy(&out.stdout), expected);
        }

        // 3 & 4. Linux ARM64 + Linux x86_64 via Colima
        let colima_ok = std::process::Command::new("colima")
            .args(["ssh", "--", "true"])
            .output()
            .is_ok_and(|o| o.status.success());
        if colima_ok {
            let dir = workspace_root().join("target/lnx");
            let _ = std::fs::create_dir_all(&dir);
            for (name, target) in [
                ("linux_arm64", Target::LinuxArm64),
                ("linux_x86_64", Target::LinuxX86_64),
            ] {
                let elf = emit_target_binary(&ir, target).expect("elf emit");
                let bin = dir.join(format!("mono_{name}_{}", std::process::id()));
                std::fs::write(&bin, &elf).unwrap();
                std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
                let out = std::process::Command::new("colima")
                    .args(["ssh", "--"])
                    .arg(&bin)
                    .output()
                    .expect("run linux elf via colima");
                let _ = std::fs::remove_file(&bin);
                assert_eq!(out.status.code(), Some(0), "{name} non-zero exit");
                assert_eq!(String::from_utf8_lossy(&out.stdout), expected);
            }
        }

        // 5. Linux RISC-V 64 ELF64
        let rv_elf = emit_target_binary(&ir, Target::LinuxRiscv64).expect("rv64 elf emit");
        let mut rv_emu = rv64_emu::Rv64Emu::from_elf(&rv_elf, 1 << 20).expect("load rv64 elf");
        assert_eq!(rv_emu.run(5_000_000).expect("run rv64 elf"), 0);
        assert_eq!(String::from_utf8_lossy(&rv_emu.stdout), expected);

        // 6. WebAssembly (V8)
        let (past, _) = check_source(&core_src).expect("pure check ok");
        let pir = lower_module(&past);
        let wasm = emit_target_binary(&pir, Target::Wasm32).expect("wasm emit");
        if let Some(out) = run_wasm_in_node(&wasm, "console.log(e.main().toString());") {
            assert_eq!(out, "143", "Wasm V8 monomorphized generics mismatch");
        }
    }

    #[test]
    fn executes_stage1_mini_compiler_in_apsis_across_all_six_targets() {
        use std::os::unix::fs::PermissionsExt;

        let core_src = std::fs::read_to_string(
            workspace_root().join("examples/25_stage1_mini_compiler.apsis"),
        )
        .expect("read example 25");
        let io_src = core_src.replace(
            "fn main() -> i64 {\n    return test_stage1_mini_compiler()\n}",
            "fn main() -> i64 with !IO {\n    print_i64(test_stage1_mini_compiler())\n    return 0\n}",
        );
        let (ast, _) = check_source(&io_src).expect("check example 25 io");
        let ir = lower_module(&ast);
        let expected = "94\n";

        // 1. VM
        let mut vm = apsis_ir::Vm::new(&ir, apsis_ir::Timeline::new_live());
        let (ret, _) = vm.call_fn("main", vec![]).expect("vm run");
        assert_eq!(ret, apsis_ir::Val::Int(0));
        assert_eq!(vm.timeline.stdout_log.join("\n") + "\n", expected);

        // 2. macOS ARM64 native
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let macho = emit_target_binary(&ir, Target::MacosArm64).expect("macho emit");
            let bin = std::env::temp_dir().join(format!("apsis_s1_mac_{}", std::process::id()));
            std::fs::write(&bin, &macho).unwrap();
            std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
            let out = std::process::Command::new(&bin)
                .output()
                .expect("run macos-arm64");
            let _ = std::fs::remove_file(&bin);
            assert_eq!(out.status.code(), Some(0));
            assert_eq!(String::from_utf8_lossy(&out.stdout), expected);
        }

        // 3 & 4. Linux ARM64 + Linux x86_64 via Colima
        let colima_ok = std::process::Command::new("colima")
            .args(["ssh", "--", "true"])
            .output()
            .is_ok_and(|o| o.status.success());
        if colima_ok {
            let dir = workspace_root().join("target/lnx");
            let _ = std::fs::create_dir_all(&dir);
            for (name, target) in [
                ("linux_arm64", Target::LinuxArm64),
                ("linux_x86_64", Target::LinuxX86_64),
            ] {
                let elf = emit_target_binary(&ir, target).expect("elf emit");
                let bin = dir.join(format!("s1_{name}_{}", std::process::id()));
                std::fs::write(&bin, &elf).unwrap();
                std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
                let out = std::process::Command::new("colima")
                    .args(["ssh", "--"])
                    .arg(&bin)
                    .output()
                    .expect("run linux elf via colima");
                let _ = std::fs::remove_file(&bin);
                assert_eq!(out.status.code(), Some(0), "{name} non-zero exit");
                assert_eq!(String::from_utf8_lossy(&out.stdout), expected);
            }
        }

        // 5. Linux RISC-V 64 ELF64
        let rv_elf = emit_target_binary(&ir, Target::LinuxRiscv64).expect("rv64 elf emit");
        let mut rv_emu = rv64_emu::Rv64Emu::from_elf(&rv_elf, 1 << 20).expect("load rv64 elf");
        assert_eq!(rv_emu.run(5_000_000).expect("run rv64 elf"), 0);
        assert_eq!(String::from_utf8_lossy(&rv_emu.stdout), expected);

        // 6. WebAssembly (V8)
        let (past, _) = check_source(&core_src).expect("pure check ok");
        let pir = lower_module(&past);
        let wasm = emit_target_binary(&pir, Target::Wasm32).expect("wasm emit");
        if let Some(out) = run_wasm_in_node(&wasm, "console.log(e.main().toString());") {
            assert_eq!(out, "94", "Wasm V8 stage1 mini-compiler mismatch");
        }
    }

    #[test]
    fn emits_and_verifies_zk_r1cs_circuit_and_rejects_tampered_witness() {
        let src =
            std::fs::read_to_string(workspace_root().join("examples/26_zk_r1cs_circuit.apsis"))
                .expect("read example 26");
        let (ast, _) = check_source(&src).expect("check ex26");
        let ir = lower_module(&ast);
        let json = String::from_utf8(emit_target_binary(&ir, Target::ZkR1cs).expect("r1cs emit"))
            .expect("utf8 r1cs");
        assert!(json.contains("\"format\": \"apsis-r1cs-v1\""));
        assert!(json.contains("\"function\": \"cubic_zk_gadget\""));

        let f = ir
            .functions
            .iter()
            .find(|f| f.name == "cubic_zk_gadget")
            .unwrap();
        let circuit = r1cs::compile_fn_to_r1cs(f).expect("compile r1cs");
        // 3 multiplication gates (x*x, x2*x, y*y) + 1 public_out binding = 4 constraints!
        assert_eq!(circuit.constraints.len(), 4);

        let mut witness = circuit.compute_witness(&[3, 4]).expect("valid witness");
        assert_eq!(witness[1], 51); // public output = 3^3 + 3 + 4^2 + 5 = 51
        circuit
            .verify_witness(&witness)
            .expect("verify valid witness");

        // Tamper with public output wire: 51 -> 52 must fail R1CS verification!
        witness[1] = 52;
        assert!(circuit.verify_witness(&witness).is_err());
    }

    #[test]
    fn executes_second_order_autodiff_grad2_across_all_six_targets() {
        use std::os::unix::fs::PermissionsExt;

        let core_src = std::fs::read_to_string(
            workspace_root().join("examples/28_second_order_autodiff.apsis"),
        )
        .expect("read example 28");
        let io_src = core_src.replace(
            "fn main() -> i64 {\n    return test_second_order_autodiff()\n}",
            "fn main() -> i64 with !IO {\n    print_i64(test_second_order_autodiff())\n    return 0\n}",
        );
        let (ast, _) = check_source(&io_src).expect("check example 28 io");
        let ir = lower_module(&ast);
        let expected = "56\n";

        // 1. VM
        let mut vm = apsis_ir::Vm::new(&ir, apsis_ir::Timeline::new_live());
        let (ret, _) = vm.call_fn("main", vec![]).expect("vm run");
        assert_eq!(ret, apsis_ir::Val::Int(0));
        assert_eq!(vm.timeline.stdout_log.join("\n") + "\n", expected);

        // 2. macOS ARM64 native
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let macho = emit_target_binary(&ir, Target::MacosArm64).expect("macho emit");
            let bin = std::env::temp_dir().join(format!("apsis_g2_mac_{}", std::process::id()));
            std::fs::write(&bin, &macho).unwrap();
            std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
            let out = std::process::Command::new(&bin)
                .output()
                .expect("run macos-arm64");
            let _ = std::fs::remove_file(&bin);
            assert_eq!(out.status.code(), Some(0));
            assert_eq!(String::from_utf8_lossy(&out.stdout), expected);
        }

        // 3 & 4. Linux ARM64 + Linux x86_64 via Colima
        let colima_ok = std::process::Command::new("colima")
            .args(["ssh", "--", "true"])
            .output()
            .is_ok_and(|o| o.status.success());
        if colima_ok {
            let dir = workspace_root().join("target/lnx");
            let _ = std::fs::create_dir_all(&dir);
            for (name, target) in [
                ("linux_arm64", Target::LinuxArm64),
                ("linux_x86_64", Target::LinuxX86_64),
            ] {
                let elf = emit_target_binary(&ir, target).expect("elf emit");
                let bin = dir.join(format!("g2_{name}_{}", std::process::id()));
                std::fs::write(&bin, &elf).unwrap();
                std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
                let out = std::process::Command::new("colima")
                    .args(["ssh", "--"])
                    .arg(&bin)
                    .output()
                    .expect("run linux elf via colima");
                let _ = std::fs::remove_file(&bin);
                assert_eq!(out.status.code(), Some(0), "{name} non-zero exit");
                assert_eq!(String::from_utf8_lossy(&out.stdout), expected);
            }
        }

        // 5. Linux RISC-V 64 ELF64
        let rv_elf = emit_target_binary(&ir, Target::LinuxRiscv64).expect("rv64 elf emit");
        let mut rv_emu = rv64_emu::Rv64Emu::from_elf(&rv_elf, 1 << 20).expect("load rv64 elf");
        assert_eq!(rv_emu.run(5_000_000).expect("run rv64 elf"), 0);
        assert_eq!(String::from_utf8_lossy(&rv_emu.stdout), expected);

        // 6. WebAssembly (V8)
        let (past, _) = check_source(&core_src).expect("pure check ok");
        let pir = lower_module(&past);
        let wasm = emit_target_binary(&pir, Target::Wasm32).expect("wasm emit");
        if let Some(out) = run_wasm_in_node(&wasm, "console.log(e.main().toString());") {
            assert_eq!(out, "56", "Wasm V8 grad2 mismatch");
        }
    }

    #[test]
    fn executes_differential_privacy_budget_and_rewrites_across_all_six_targets() {
        use std::os::unix::fs::PermissionsExt;

        let core_src = std::fs::read_to_string(
            workspace_root().join("examples/29_privacy_and_rewrites.apsis"),
        )
        .expect("read example 29");
        let io_src = core_src.replace(
            "fn main() -> i64 {\n    return test_privacy_budget_and_rewrites()\n}",
            "fn main() -> i64 with !IO {\n    print_i64(test_privacy_budget_and_rewrites())\n    return 0\n}",
        );
        let (ast, _) = check_source(&io_src).expect("check example 29 io");
        let ir = lower_module(&ast);
        let expected = "322\n";

        // Verify `double_fast` was algebraically strength-reduced (`x * 2` -> `Add`, zero `Mul` ops!)
        let df = ir
            .functions
            .iter()
            .find(|f| f.name == "double_fast")
            .unwrap();
        assert!(
            !df.ops.iter().any(|op| op.opcode == apsis_ir::OpCode::Mul),
            "expected active algebraic rewrite to eliminate Mul in double_fast"
        );

        // 1. VM
        let mut vm = apsis_ir::Vm::new(&ir, apsis_ir::Timeline::new_live());
        let (ret, _) = vm.call_fn("main", vec![]).expect("vm run");
        assert_eq!(ret, apsis_ir::Val::Int(0));
        assert_eq!(vm.timeline.stdout_log.join("\n") + "\n", expected);

        // 2. macOS ARM64 native
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let macho = emit_target_binary(&ir, Target::MacosArm64).expect("macho emit");
            let bin = std::env::temp_dir().join(format!("apsis_dp_mac_{}", std::process::id()));
            std::fs::write(&bin, &macho).unwrap();
            std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
            let out = std::process::Command::new(&bin)
                .output()
                .expect("run macos-arm64");
            let _ = std::fs::remove_file(&bin);
            assert_eq!(out.status.code(), Some(0));
            assert_eq!(String::from_utf8_lossy(&out.stdout), expected);
        }

        // 3 & 4. Linux ARM64 + Linux x86_64 via Colima
        let colima_ok = std::process::Command::new("colima")
            .args(["ssh", "--", "true"])
            .output()
            .is_ok_and(|o| o.status.success());
        if colima_ok {
            let dir = workspace_root().join("target/lnx");
            let _ = std::fs::create_dir_all(&dir);
            for (name, target) in [
                ("linux_arm64", Target::LinuxArm64),
                ("linux_x86_64", Target::LinuxX86_64),
            ] {
                let elf = emit_target_binary(&ir, target).expect("elf emit");
                let bin = dir.join(format!("dp_{name}_{}", std::process::id()));
                std::fs::write(&bin, &elf).unwrap();
                std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
                let out = std::process::Command::new("colima")
                    .args(["ssh", "--"])
                    .arg(&bin)
                    .output()
                    .expect("run linux elf via colima");
                let _ = std::fs::remove_file(&bin);
                assert_eq!(out.status.code(), Some(0), "{name} non-zero exit");
                assert_eq!(String::from_utf8_lossy(&out.stdout), expected);
            }
        }

        // 5. Linux RISC-V 64 ELF64
        let rv_elf = emit_target_binary(&ir, Target::LinuxRiscv64).expect("rv64 elf emit");
        let mut rv_emu = rv64_emu::Rv64Emu::from_elf(&rv_elf, 1 << 20).expect("load rv64 elf");
        assert_eq!(rv_emu.run(5_000_000).expect("run rv64 elf"), 0);
        assert_eq!(String::from_utf8_lossy(&rv_emu.stdout), expected);

        // 6. WebAssembly (V8)
        let (past, _) = check_source(&core_src).expect("pure check ok");
        let pir = lower_module(&past);
        let wasm = emit_target_binary(&pir, Target::Wasm32).expect("wasm emit");
        if let Some(out) = run_wasm_in_node(&wasm, "console.log(e.main().toString());") {
            assert_eq!(out, "322", "Wasm V8 dp/rewrite mismatch");
        }
    }

    #[test]
    fn executes_std_dist_raft_crdt_and_break_continue_across_all_six_targets() {
        use std::os::unix::fs::PermissionsExt;

        let core_src = std::fs::read_to_string(
            workspace_root().join("examples/30_dist_raft_break_continue.apsis"),
        )
        .expect("read example 30");
        let io_src = core_src.replace(
            "fn main() -> i64 {\n    return test_dist_raft_and_break_continue()\n}",
            "fn main() -> i64 with !IO {\n    print_i64(test_dist_raft_and_break_continue())\n    return 0\n}",
        );
        let (ast, _) = check_source(&io_src).expect("check example 30 io");
        let ir = lower_module(&ast);
        let expected = "748\n";

        // 1. VM
        let mut vm = apsis_ir::Vm::new(&ir, apsis_ir::Timeline::new_live());
        let (ret, _) = vm.call_fn("main", vec![]).expect("vm run");
        assert_eq!(ret, apsis_ir::Val::Int(0));
        assert_eq!(vm.timeline.stdout_log.join("\n") + "\n", expected);

        // 2. macOS ARM64 native
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let macho = emit_target_binary(&ir, Target::MacosArm64).expect("macho emit");
            let bin = std::env::temp_dir().join(format!("apsis_dist_mac_{}", std::process::id()));
            std::fs::write(&bin, &macho).unwrap();
            std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
            let out = std::process::Command::new(&bin)
                .output()
                .expect("run macos-arm64");
            let _ = std::fs::remove_file(&bin);
            assert_eq!(out.status.code(), Some(0));
            assert_eq!(String::from_utf8_lossy(&out.stdout), expected);
        }

        // 3 & 4. Linux ARM64 + Linux x86_64 via Colima
        let colima_ok = std::process::Command::new("colima")
            .args(["ssh", "--", "true"])
            .output()
            .is_ok_and(|o| o.status.success());
        if colima_ok {
            let dir = workspace_root().join("target/lnx");
            let _ = std::fs::create_dir_all(&dir);
            for (name, target) in [
                ("linux_arm64", Target::LinuxArm64),
                ("linux_x86_64", Target::LinuxX86_64),
            ] {
                let elf = emit_target_binary(&ir, target).expect("elf emit");
                let bin = dir.join(format!("dist_{name}_{}", std::process::id()));
                std::fs::write(&bin, &elf).unwrap();
                std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
                let out = std::process::Command::new("colima")
                    .args(["ssh", "--"])
                    .arg(&bin)
                    .output()
                    .expect("run linux elf via colima");
                let _ = std::fs::remove_file(&bin);
                assert_eq!(out.status.code(), Some(0), "{name} non-zero exit");
                assert_eq!(String::from_utf8_lossy(&out.stdout), expected);
            }
        }

        // 5. Linux RISC-V 64 ELF64
        let rv_elf = emit_target_binary(&ir, Target::LinuxRiscv64).expect("rv64 elf emit");
        let mut rv_emu = rv64_emu::Rv64Emu::from_elf(&rv_elf, 1 << 20).expect("load rv64 elf");
        assert_eq!(rv_emu.run(5_000_000).expect("run rv64 elf"), 0);
        assert_eq!(String::from_utf8_lossy(&rv_emu.stdout), expected);

        // 6. WebAssembly (V8)
        let (past, _) = check_source(&core_src).expect("pure check ok");
        let pir = lower_module(&past);
        let wasm = emit_target_binary(&pir, Target::Wasm32).expect("wasm emit");
        if let Some(out) = run_wasm_in_node(&wasm, "console.log(e.main().toString());") {
            assert_eq!(out, "748", "Wasm V8 dist/break/continue mismatch");
        }
    }

    #[test]
    fn executes_safety_medical_rail_space_and_mobile_gui_targets() {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        use std::os::unix::fs::PermissionsExt;

        // 1. Example 31 (Medical IEC 62304, Rail EN 50128, Industrial IEC 61508, Space TMR+ECC)
        let s31 = std::fs::read_to_string(
            workspace_root().join("examples/31_safety_medical_rail_space.apsis"),
        )
        .expect("read example 31");
        let s31_io = s31.replace(
            "fn main() -> i64 {\n    return test_safety_medical_rail_space()\n}",
            "fn main() -> i64 with !IO {\n    print_i64(test_safety_medical_rail_space())\n    return 0\n}",
        );
        let (ast31, _) = check_source(&s31_io).expect("check ex31");
        let ir31 = lower_module(&ast31);
        let mut vm = apsis_ir::Vm::new(&ir31, apsis_ir::Timeline::new_live());
        let (ret, _) = vm.call_fn("main", vec![]).expect("vm ex31");
        assert_eq!(ret, apsis_ir::Val::Int(0));
        assert_eq!(vm.timeline.stdout_log.join("\n") + "\n", "1402\n");

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let macho = emit_target_binary(&ir31, Target::MacosArm64).expect("macho ex31");
            let bin = std::env::temp_dir().join(format!("apsis_s31_mac_{}", std::process::id()));
            std::fs::write(&bin, &macho).unwrap();
            std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
            let out = std::process::Command::new(&bin)
                .output()
                .expect("run ex31 mac");
            let _ = std::fs::remove_file(&bin);
            assert_eq!(out.status.code(), Some(0));
            assert_eq!(String::from_utf8_lossy(&out.stdout), "1402\n");
        }

        let rv31 = emit_target_binary(&ir31, Target::LinuxRiscv64).expect("rv64 ex31");
        let mut rv_emu = rv64_emu::Rv64Emu::from_elf(&rv31, 1 << 20).expect("load rv64 ex31");
        assert_eq!(rv_emu.run(5_000_000).expect("run rv64 ex31"), 0);
        assert_eq!(String::from_utf8_lossy(&rv_emu.stdout), "1402\n");

        // 2. Example 32 (Native OS GUI + iOS ARM64 Mach-O + Android ARM64 ELF64 + WGSL/Metal SDF)
        let s32 = std::fs::read_to_string(
            workspace_root().join("examples/32_native_gui_and_mobile.apsis"),
        )
        .expect("read example 32");
        let (ast32, _) = check_source(&s32).expect("check ex32");
        let ir32 = lower_module(&ast32);

        // Verify iOS ARM64 Mach-O magic (`0xFEEDFACF`) and `LC_BUILD_VERSION` `PLATFORM_IOS = 2`
        let ios_bin = emit_target_binary(&ir32, Target::IosArm64).expect("ios-arm64 emit");
        assert_eq!(&ios_bin[0..4], &0xFEED_FACFu32.to_le_bytes());
        // Search for LC_BUILD_VERSION (0x32, 24, platform=2)
        let has_ios_platform = ios_bin
            .windows(12)
            .any(|w| w == [0x32, 0, 0, 0, 24, 0, 0, 0, 2, 0, 0, 0]);
        assert!(
            has_ios_platform,
            "expected LC_BUILD_VERSION PLATFORM_IOS=2 in ios-arm64 Mach-O"
        );

        // Verify Android ARM64 ELF64 (`\x7fELF`, EM_AARCH64 = 183)
        let and_bin = emit_target_binary(&ir32, Target::AndroidArm64).expect("android-arm64 emit");
        assert_eq!(&and_bin[0..4], b"\x7fELF");
        assert_eq!(u16::from_le_bytes([and_bin[18], and_bin[19]]), 183);

        // Verify WebGPU WGSL & Apple Metal SDF shader output
        let wgsl =
            String::from_utf8(emit_target_binary(&ir32, Target::WebGpuWgsl).expect("wgsl ex32"))
                .unwrap();
        assert!(wgsl.contains("fn sdf_button_kernel"));
        let metal =
            String::from_utf8(emit_target_binary(&ir32, Target::AppleMetal).expect("metal ex32"))
                .unwrap();
        assert!(metal.contains("kernel void sdf_button_kernel"));

        // Verify Wasm32 execution of GUI layout + RGBA blending
        let wasm32 = emit_target_binary(&ir32, Target::Wasm32).expect("wasm ex32");
        if let Some(out) = run_wasm_in_node(&wasm32, "console.log(e.main().toString());") {
            assert_eq!(out, "485", "Wasm V8 GUI layout/RGBA mismatch");
        }
    }

    #[test]
    fn executes_satellite_ccsds_orbit_and_emits_windows_pe64() {
        let s33 = std::fs::read_to_string(
            workspace_root().join("examples/33_satellite_orbit_ccsds.apsis"),
        )
        .expect("read example 33");
        let (ast33, _) = check_source(&s33).expect("check ex33");
        let ir33 = lower_module(&ast33);

        // 1. VM execution
        let mut vm = apsis_ir::Vm::new(&ir33, apsis_ir::Timeline::new_live());
        let (ret, _) = vm.call_fn("main", vec![]).expect("vm ex33");
        assert_eq!(ret, apsis_ir::Val::Int(18585));

        // 2. Wasm32 V8 execution
        let wasm33 = emit_target_binary(&ir33, Target::Wasm32).expect("wasm ex33");
        if let Some(out) = run_wasm_in_node(&wasm33, "console.log(e.main().toString());") {
            assert_eq!(out, "18585", "Wasm V8 satellite mismatch");
        }

        // 3. Windows PE32+ x86_64 executable header verification
        let pe = emit_target_binary(&ir33, Target::WindowsX86_64).expect("pe64 emit");
        assert_eq!(&pe[0..2], b"MZ");
        let pe_off = u32::from_le_bytes([pe[0x3C], pe[0x3D], pe[0x3E], pe[0x3F]]) as usize;
        assert_eq!(&pe[pe_off..pe_off + 4], b"PE\0\0");
        assert_eq!(u16::from_le_bytes([pe[pe_off + 4], pe[pe_off + 5]]), 0x8664); // AMD64
        assert_eq!(
            u16::from_le_bytes([pe[pe_off + 24], pe[pe_off + 25]]),
            0x020B
        ); // PE32+
    }

    #[test]
    fn executes_ghost_erased_tagged_payload_enums_across_rv64_and_wasm32() {
        let s34 = std::fs::read_to_string(
            workspace_root().join("examples/34_ghost_proofs_and_adts.apsis"),
        )
        .expect("read example 34");
        let (ast34, _) = check_source(&s34).expect("check ex34");
        let ir34 = lower_module(&ast34);

        // 1. RISC-V RV64IMFD emulator execution (zero-heap bit-packed payload enum + erased ghost)
        assert_eq!(compile_and_emulate_rv64(&s34).unwrap(), 722);

        // 2. Wasm32 V8 execution
        let wasm34 = emit_target_binary(&ir34, Target::Wasm32).expect("wasm ex34");
        if let Some(out) = run_wasm_in_node(&wasm34, "console.log(e.main().toString());") {
            assert_eq!(out, "722", "Wasm V8 tagged-scalar ADT mismatch");
        }

        // 3. std.os + @isr ring buffer & EDF scheduler on RV64IMFD and Wasm32
        let s35 =
            std::fs::read_to_string(workspace_root().join("examples/35_os_optim_world.apsis"))
                .expect("read example 35");
        let (ast35, _) = check_source(&s35).expect("check ex35");
        let ir35 = lower_module(&ast35);
        assert_eq!(compile_and_emulate_rv64(&s35).unwrap(), 8196);
        let wasm35 = emit_target_binary(&ir35, Target::Wasm32).expect("wasm ex35");
        if let Some(out) = run_wasm_in_node(&wasm35, "console.log(e.main().toString());") {
            assert_eq!(out, "8196", "Wasm V8 std.os mismatch");
        }

        // 4. First-class `match` expressions + `std.db` + `std.arrow` on VM, RV64IMFD, and Wasm32
        let s36 = std::fs::read_to_string(
            workspace_root().join("examples/36_match_expr_soa_shard_db.apsis"),
        )
        .expect("read example 36");
        let (ast36, _) = check_source(&s36).expect("check ex36");
        let ir36 = lower_module(&ast36);
        let mut vm36 = apsis_ir::Vm::new(&ir36, apsis_ir::Timeline::new_live());
        let (ret36, _) = vm36.call_fn("main", vec![]).expect("vm ex36");
        assert_eq!(ret36, apsis_ir::Val::Int(218));
        assert_eq!(compile_and_emulate_rv64(&s36).unwrap(), 218);
        let wasm36 = emit_target_binary(&ir36, Target::Wasm32).expect("wasm ex36");
        if let Some(out) = run_wasm_in_node(&wasm36, "console.log(e.main().toString());") {
            assert_eq!(out, "218", "Wasm V8 match expr + std.db/arrow mismatch");
        }

        // 5. Example 37 (`std.core` + `std.chem` + `std.nn` i4/i2 quantization + verified match expr)
        //    across VM, RV64IMFD emulator, Wasm32 V8, and native macOS ARM64 hardware!
        let s37 = std::fs::read_to_string(
            workspace_root().join("examples/37_chem_regex_quant_core.apsis"),
        )
        .expect("read example 37");
        let (ast37, _) = check_source(&s37).expect("check ex37");
        let ir37 = lower_module(&ast37);
        let mut vm37 = apsis_ir::Vm::new(&ir37, apsis_ir::Timeline::new_live());
        let (ret37, _) = vm37.call_fn("main", vec![]).expect("vm ex37");
        assert_eq!(ret37, apsis_ir::Val::Int(48));
        assert_eq!(compile_and_emulate_rv64(&s37).unwrap(), 48);
        let wasm37 = emit_target_binary(&ir37, Target::Wasm32).expect("wasm ex37");
        if let Some(out) = run_wasm_in_node(&wasm37, "console.log(e.main().toString());") {
            assert_eq!(out, "48", "Wasm V8 ex37 mismatch");
        }

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            use std::os::unix::fs::PermissionsExt;
            for (tag, ir, expected_code) in [("ex36", &ir36, 218), ("ex37", &ir37, 48)] {
                let macho = emit_target_binary(ir, Target::MacosArm64).expect("macho emit");
                let bin =
                    std::env::temp_dir().join(format!("apsis_native_{tag}_{}", std::process::id()));
                std::fs::write(&bin, &macho).unwrap();
                std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
                let out = std::process::Command::new(&bin)
                    .output()
                    .expect("run native macos-arm64");
                let _ = std::fs::remove_file(&bin);
                assert_eq!(
                    out.status.code(),
                    Some(expected_code),
                    "native macos-arm64 mismatch on {tag}"
                );
            }
        }
    }

    #[test]
    fn executes_freestanding_arm64_in_baremetal_emulator() {
        let run_arm64 = |src: &str| -> i64 {
            let (ast, _) = check_source(src).expect("check ok");
            let ir = lower_module(&ast);
            let img = emit_target_binary(&ir, Target::FreestandingArm64)
                .expect("freestanding-arm64 emit");
            arm64_emu::execute_freestanding_arm64(&img, 500_000).expect("arm64_emu ok")
        };

        // 1. Recursive Fibonacci on bare-metal AArch64
        let fib_src = r#"
            fn fib(n: i64) -> i64 {
                if n <= 1 { return n }
                return fib(n - 1) + fib(n - 2)
            }
            fn main() -> i64 { return fib(10) }
        "#;
        assert_eq!(run_arm64(fib_src), 55);

        // 2. IEEE-754 FP64 reverse-mode autodiff + NaN-safe comparisons + i64<->f64 on bare-metal AArch64
        let fp_src = r#"
            fn sq_loss(w: f64, x: f64, target: f64) -> f64 {
                err := w * x - target
                return err * err
            }
            fn main() -> i64 {
                g := grad_sq_loss(3.0, 4.0, 10.0)
                z := 0.0
                nan := z / z
                n_eq := if nan == nan { 1 } else { 0 }
                n_ne := if nan != nan { 1 } else { 0 }
                b := i64_to_f64(5) * 2.0
                // g=16, b=10 => 26; n_eq=0, n_ne=1 => 2601
                return f64_to_i64(g + b) * 100 + n_eq * 10 + n_ne
            }
        "#;
        assert_eq!(run_arm64(fp_src), 2601);

        // 3. Zero-heap `~Arena` + `~Budget` on bare-metal AArch64
        let res_src = r#"
            fn main() -> i64 {
                a := arena_new(4)
                arena_push(inout a, 10)
                arena_push(inout a, 32)
                s := arena_get(a, 0) + arena_get(a, 1)
                arena_free(take a)
                b := budget_new(100)
                ok := budget_try_spend(inout b, 30)
                rem := budget_remaining(b)
                budget_close(take b)
                if ok { return s + rem }
                return 0
            }
        "#;
        assert_eq!(run_arm64(res_src), 112);

        // 4. Real golden examples 34 (ghost + tagged ADTs), 36 (match expr + std.db/arrow),
        //    and 38 (@profile(freestanding) + std.sync + std.arena + std.io) on bare-metal AArch64!
        let s34 = std::fs::read_to_string(
            workspace_root().join("examples/34_ghost_proofs_and_adts.apsis"),
        )
        .unwrap();
        assert_eq!(run_arm64(&s34), 722);

        let s36 = std::fs::read_to_string(
            workspace_root().join("examples/36_match_expr_soa_shard_db.apsis"),
        )
        .unwrap();
        assert_eq!(run_arm64(&s36), 218);

        let s38 = std::fs::read_to_string(
            workspace_root().join("examples/38_baremetal_arm64_sync_arena_io.apsis"),
        )
        .unwrap();
        assert_eq!(run_arm64(&s38), 122);
        assert_eq!(compile_and_emulate_rv64(&s38).unwrap(), 122);

        let s39 =
            std::fs::read_to_string(workspace_root().join("examples/39_dsp_net_and_ir_opt.apsis"))
                .unwrap();
        assert_eq!(run_arm64(&s39), 113);
        assert_eq!(compile_and_emulate_rv64(&s39).unwrap(), 113);
    }

    #[test]
    fn executes_linux_and_windows_x86_64_in_emulator_with_guards_invariants_and_sse2() {
        let run_linux_x64 = |src: &str| -> x86_64_emu::X86RunResult {
            let (ast, _) = apsis_core::check_source(src).expect("check ok");
            let mut ir = apsis_ir::lower_module(&ast);
            apsis_ir::opt::optimize_module(&mut ir);
            let elf = emit_target_binary(&ir, Target::LinuxX86_64).expect("linux-x86_64 emit");
            x86_64_emu::run_linux_x86_64_elf(&elf, 500_000).expect("linux-x86_64 emu ok")
        };
        let run_win_x64 = |src: &str| -> i64 {
            let (ast, _) = apsis_core::check_source(src).expect("check ok");
            let mut ir = apsis_ir::lower_module(&ast);
            apsis_ir::opt::optimize_module(&mut ir);
            let pe = emit_target_binary(&ir, Target::WindowsX86_64).expect("windows-x86_64 emit");
            x86_64_emu::run_windows_x86_64_pe(&pe, 500_000)
                .expect("windows-x86_64 emu ok")
                .exit_code
        };

        // 1. Golden example 40: guarded match, while invariant, ghost { ... } block, constant-folded CFG
        //    Verified identically across VM, Linux x86_64 ELF64, Windows x86_64 PE32+,
        //    Freestanding ARM64, and Freestanding RV64IMFD!
        let s40 = std::fs::read_to_string(
            workspace_root().join("examples/40_match_guards_loop_invariants_ghost_blocks.apsis"),
        )
        .unwrap();
        let (ast40, _) = apsis_core::check_source(&s40).expect("example 40 check");
        let mut ir40 = apsis_ir::lower_module(&ast40);
        apsis_ir::opt::optimize_module(&mut ir40);
        let mut vm = apsis_ir::vm::Vm::new(&ir40, apsis_ir::vm::Timeline::new_live());
        let (vm_val, _) = vm.call_fn("main", vec![]).expect("vm ok");
        assert_eq!(vm_val, apsis_ir::vm::Val::Int(82));
        assert_eq!(run_linux_x64(&s40).exit_code, 82);
        assert_eq!(run_win_x64(&s40), 82);
        assert_eq!(compile_and_emulate_rv64(&s40).unwrap(), 82);
        let arm64_img = emit_target_binary(&ir40, Target::FreestandingArm64).unwrap();
        assert_eq!(
            arm64_emu::execute_freestanding_arm64(&arm64_img, 200_000).unwrap(),
            82
        );

        // 2. SSE2 IEEE-754 f64 autodiff + NaN-safe comparison on both Linux x86_64 & Windows PE32+
        let fp_src = r#"
            fn poly(x: f64) -> f64 {
                return x * x * 3.0 + 2.0 * x + 1.0
            }
            fn main() -> i64 {
                g := grad_poly(5.0)
                nan := 0.0 / 0.0
                mut ok: i64 = 0
                if !(nan == nan) && (nan != nan) && !(nan < 1.0) && !(nan > 1.0) {
                    ok = 1
                }
                return f64_to_i64(g) * 10 + ok
            }
        "#;
        // poly'(5) = 6*5 + 2 = 32 -> 32 * 10 + 1 = 321
        assert_eq!(run_linux_x64(fp_src).exit_code, 321);
        assert_eq!(run_win_x64(fp_src), 321);

        // 3. Linux x86_64 ELF64 stdout (`print_str` + `print_i64` via SYS_write) + ~Arena + ~Budget
        let io_src = r#"
            fn main() -> i64 {
                a := arena_new(4)
                arena_push(inout a, 19)
                arena_push(inout a, 23)
                s := arena_get(a, 0) + arena_get(a, 1)
                arena_free(take a)
                print_str("apsis-x64")
                print_i64(s)
                print_i64(-7)
                return s
            }
        "#;
        let res = run_linux_x64(io_src);
        assert_eq!(res.exit_code, 42);
        assert_eq!(res.stdout, "apsis-x64\n42\n-7\n");

        // 4. Windows PE32+ execution of golden example 33 (satellite orbit + CCSDS + CRC-16)
        let s33 = std::fs::read_to_string(
            workspace_root().join("examples/33_satellite_orbit_ccsds.apsis"),
        )
        .unwrap();
        assert_eq!(run_win_x64(&s33), 18585);
        assert_eq!(run_linux_x64(&s33).exit_code, 18585);

        // 5. Golden example 41: `for x in arr`, `len(arr)`, leaf inlining, `std.space` + `std.quantum`
        //    Verified identically across VM, Linux x86_64, Windows PE32+, ARM64, and RV64IMFD!
        let s41 = std::fs::read_to_string(
            workspace_root().join("examples/41_for_in_arrays_inlining_space_quantum.apsis"),
        )
        .unwrap();
        let (ast41, _) = apsis_core::check_source(&s41).expect("example 41 check");
        let ir41 = apsis_ir::lower_module(&ast41);
        let mut vm41 = apsis_ir::vm::Vm::new(&ir41, apsis_ir::vm::Timeline::new_live());
        let (v41, _) = vm41.call_fn("main", vec![]).expect("vm 41 ok");
        assert_eq!(v41, apsis_ir::vm::Val::Int(135));
        assert_eq!(run_linux_x64(&s41).exit_code, 135);
        assert_eq!(run_win_x64(&s41), 135);
        assert_eq!(compile_and_emulate_rv64(&s41).unwrap(), 135);
        let arm64_41 = emit_target_binary(&ir41, Target::FreestandingArm64).unwrap();
        assert_eq!(
            arm64_emu::execute_freestanding_arm64(&arm64_41, 200_000).unwrap(),
            135
        );

        // 6. Golden example 42: SROA tuples, destructuring, compound bitwise/shift assign
        let s42 = std::fs::read_to_string(
            workspace_root().join("examples/42_tuples_bitwise_assign_and_sroa.apsis"),
        )
        .unwrap();
        let (ast42, _) = apsis_core::check_source(&s42).expect("example 42 check");
        let ir42 = apsis_ir::lower_module(&ast42);
        let mut vm42 = apsis_ir::vm::Vm::new(&ir42, apsis_ir::vm::Timeline::new_live());
        let (v42, _) = vm42.call_fn("main", vec![]).expect("vm 42 ok");
        assert_eq!(v42, apsis_ir::vm::Val::Int(133));
        assert_eq!(run_linux_x64(&s42).exit_code, 133);
        assert_eq!(run_win_x64(&s42), 133);
        assert_eq!(compile_and_emulate_rv64(&s42).unwrap(), 133);
        let arm64_42 = emit_target_binary(&ir42, Target::FreestandingArm64).unwrap();
        assert_eq!(
            arm64_emu::execute_freestanding_arm64(&arm64_42, 200_000).unwrap(),
            133
        );

        // 7. Golden example 43: SROA tuple-returning functions, char/octal literals, std.units
        let s43 = std::fs::read_to_string(
            workspace_root().join("examples/43_tuple_returns_char_octal_and_dse.apsis"),
        )
        .unwrap();
        let (ast43, _) = apsis_core::check_source(&s43).expect("example 43 check");
        let ir43 = apsis_ir::lower_module(&ast43);
        let mut vm43 = apsis_ir::vm::Vm::new(&ir43, apsis_ir::vm::Timeline::new_live());
        let (v43, _) = vm43.call_fn("main", vec![]).expect("vm 43 ok");
        assert_eq!(v43, apsis_ir::vm::Val::Int(478));
        assert_eq!(run_linux_x64(&s43).exit_code, 478);
        assert_eq!(run_win_x64(&s43), 478);
        assert_eq!(compile_and_emulate_rv64(&s43).unwrap(), 478);
        let arm64_43 = emit_target_binary(&ir43, Target::FreestandingArm64).unwrap();
        assert_eq!(
            arm64_emu::execute_freestanding_arm64(&arm64_43, 200_000).unwrap(),
            478
        );

        // 8. Golden example 44: default params, named/reordered args, unary bitwise NOT `~x`
        let s44 = std::fs::read_to_string(
            workspace_root().join("examples/44_named_args_defaults_bitnot.apsis"),
        )
        .unwrap();
        let (ast44, _) = apsis_core::check_source(&s44).expect("example 44 check");
        let ir44 = apsis_ir::lower_module(&ast44);
        let mut vm44 = apsis_ir::vm::Vm::new(&ir44, apsis_ir::vm::Timeline::new_live());
        let (v44, _) = vm44.call_fn("main", vec![]).expect("vm 44 ok");
        assert_eq!(v44, apsis_ir::vm::Val::Int(117));
        assert_eq!(run_linux_x64(&s44).exit_code, 117);
        assert_eq!(run_win_x64(&s44), 117);
        assert_eq!(compile_and_emulate_rv64(&s44).unwrap(), 117);
        let arm64_44 = emit_target_binary(&ir44, Target::FreestandingArm64).unwrap();
        assert_eq!(
            arm64_emu::execute_freestanding_arm64(&arm64_44, 200_000).unwrap(),
            117
        );
    }

    #[test]
    fn executes_native_arm64_fs_syscalls_and_neon_2d_fmadd() {
        let src = r#"
            fn neon_vec_test(a0: f64, b0: f64, a1: f64, b1: f64, c: f64) -> i64 {
                // Consecutive independent f64 muls -> NEON `FMUL.2D`, followed by `FMADD`
                p0 := a0 * b0
                p1 := a1 * b1
                s := p0 + p1
                fma_v := a0 * b0 + c
                return f64_to_i64(s + fma_v)
            }

            fn main() -> i64 with !FS {
                path := "/tmp/apsis_native_arm64_fs_test.txt"
                w := fs_write_str(path, "ABCDE")
                if w != 5 { return 1 }
                if fs_exists(path) != 1 { return 2 }
                if fs_read_len(path) != 5 { return 3 }
                b0 := fs_read_byte(path, 0) // 65 ('A')
                b4 := fs_read_byte(path, 4) // 69 ('E')
                if b0 != 65 || b4 != 69 { return 4 }
                // neon_vec_test(3, 4, 5, 6, 10) = (12 + 30) + (12 + 10) = 64
                nv := neon_vec_test(3.0, 4.0, 5.0, 6.0, 10.0)
                return nv
            }
        "#;
        let (ast, _) = apsis_core::check_source(src).expect("check ok");
        let ir = apsis_ir::lower_module(&ast);
        let mut vm = apsis_ir::vm::Vm::new(&ir, apsis_ir::vm::Timeline::new_live());
        let (vm_res, _) = vm.call_fn("main", vec![]).expect("vm ok");
        assert_eq!(vm_res, apsis_ir::vm::Val::Int(64));

        // Emit native macOS ARM64 Mach-O binary & verify NEON/FMADD + execute on Apple Silicon
        let macho = emit_target_binary(&ir, Target::MacosArm64).expect("macho emit");
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            use std::os::unix::fs::PermissionsExt;
            let bin = std::env::temp_dir().join("apsis_test_native_fs_neon");
            std::fs::write(&bin, &macho).unwrap();
            std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
            let status = std::process::Command::new(&bin)
                .status()
                .expect("run native arm64 fs+neon binary");
            let _ = std::fs::remove_file(&bin);
            let _ = std::fs::remove_file("/tmp/apsis_native_arm64_fs_test.txt");
            assert_eq!(status.code(), Some(64), "native arm64 fs+neon must exit 64");
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        {
            assert!(macho.len() > 4096);
        }
    }

    #[test]
    fn executes_native_arm64_file_to_binary_compiler_and_x64_cmov() {
        // 1. Verify branchless `CMOVcc` diamond if-conversion on Linux & Windows x86_64
        let cmov_src = r#"
            fn main() -> i64 {
                mut acc := 0
                for i in 0..10 {
                    mut d := 0
                    if (i & 1) == 0 {
                        d = 10
                    } else {
                        d = 3
                    }
                    acc += d
                }
                return acc
            }
        "#;
        let (ast_c, _) = apsis_core::check_source(cmov_src).expect("cmov check");
        let ir_c = apsis_ir::lower_module(&ast_c);
        let elf_c = emit_target_binary(&ir_c, Target::LinuxX86_64).expect("linux x64 emit");
        assert_eq!(
            x86_64_emu::run_linux_x86_64_elf(&elf_c, 200_000)
                .expect("linux x64 emu")
                .exit_code,
            65
        );
        let pe_c = emit_target_binary(&ir_c, Target::WindowsX86_64).expect("win x64 emit");
        assert_eq!(
            x86_64_emu::run_windows_x86_64_pe(&pe_c, 200_000)
                .expect("win x64 emu")
                .exit_code,
            65
        );

        // 2. Verify native macOS ARM64 Mach-O file-to-binary (`fs_read_arena_u8` + `fs_write_arena_u32`)
        let fs_bin_src = r#"
            fn main() -> i64 with !FS {
                src_path := "/tmp/apsis_native_ex55_src.txt"
                bin_path := "/tmp/apsis_native_ex55_out.bin"
                if fs_write_str(src_path, "7") != 1 { return 1 }
                mut bytes := arena_new(16)
                defer arena_free(take bytes)
                n := fs_read_arena_u8(src_path, inout bytes)
                if n != 1 { return 2 }
                val := arena_get(bytes, 0) - 48
                mut words := arena_new(4)
                defer arena_free(take words)
                arena_push(inout words, 0xD65F03C0) // ARM64 RET
                if fs_write_arena_u32(bin_path, inout words) != 4 { return 3 }
                if fs_read_byte(bin_path, 0) != 0xC0 { return 4 }
                if fs_read_byte(bin_path, 3) != 0xD6 { return 5 }
                return val + 35 // 7 + 35 = 42
            }
        "#;
        let (ast, _) = apsis_core::check_source(fs_bin_src).expect("check ok");
        let ir = apsis_ir::lower_module(&ast);
        let macho = emit_target_binary(&ir, Target::MacosArm64).expect("macho emit");
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            use std::os::unix::fs::PermissionsExt;
            let bin = std::env::temp_dir().join("apsis_test_native_file_to_bin");
            std::fs::write(&bin, &macho).unwrap();
            std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
            let status = std::process::Command::new(&bin)
                .status()
                .expect("run native arm64 file-to-binary compiler");
            let _ = std::fs::remove_file(&bin);
            let _ = std::fs::remove_file("/tmp/apsis_native_ex55_src.txt");
            let _ = std::fs::remove_file("/tmp/apsis_native_ex55_out.bin");
            assert_eq!(status.code(), Some(42), "native file-to-bin must exit 42");
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        {
            assert!(macho.len() > 4096);
        }
    }

    #[test]
    fn executes_linux_x86_64_fs_syscalls_and_rv64d_fmadd() {
        // 1. Native Linux x86_64 ELF64 `!FS` POSIX syscalls (`SYS_open`/`write`/`read`/`close`/`access`)
        let fs_src = r#"
            fn main() -> i64 with !FS {
                p := "/tmp/apsis_linux_x64_fs_test.txt"
                if fs_write_str(p, "LINUX64") != 7 { return 1 }
                if fs_exists(p) != 1 { return 2 }
                if fs_read_len(p) != 7 { return 3 }
                b0 := fs_read_byte(p, 0) // 'L' = 76
                b6 := fs_read_byte(p, 6) // '4' = 52
                if b0 != 76 || b6 != 52 { return 4 }
                return 42
            }
        "#;
        let (ast, _) = apsis_core::check_source(fs_src).expect("check ok");
        let ir = apsis_ir::lower_module(&ast);
        let elf = emit_target_binary(&ir, Target::LinuxX86_64).expect("linux x64 emit");
        let res = x86_64_emu::run_linux_x86_64_elf(&elf, 200_000).expect("linux x64 emu");
        let _ = std::fs::remove_file("/tmp/apsis_linux_x64_fs_test.txt");
        assert_eq!(res.exit_code, 42, "linux x64 !FS syscalls must exit 42");

        // 1b. Native Linux x86_64 ELF64 binary arena `!FS` (`fs_read_arena_u8` + `fs_write_arena_u32`)
        let bin_fs_src = r#"
            fn main() -> i64 with !FS {
                sp := "/tmp/apsis_linux_x64_bin_src.txt"
                bp := "/tmp/apsis_linux_x64_bin_out.bin"
                if fs_write_str(sp, "9") != 1 { return 1 }
                mut src := arena_new(16)
                defer arena_free(take src)
                if fs_read_arena_u8(sp, inout src) != 1 { return 2 }
                digit := arena_get(src, 0) - 48
                mut words := arena_new(4)
                defer arena_free(take words)
                arena_push(inout words, 0xD65F03C0)
                if fs_write_arena_u32(bp, inout words) != 4 { return 3 }
                if fs_read_byte(bp, 0) != 0xC0 { return 4 }
                if fs_read_byte(bp, 3) != 0xD6 { return 5 }
                return digit + 33 // 9 + 33 = 42
            }
        "#;
        let (ast_b, _) = apsis_core::check_source(bin_fs_src).expect("check ok");
        let ir_b = apsis_ir::lower_module(&ast_b);
        let elf_b = emit_target_binary(&ir_b, Target::LinuxX86_64).expect("linux x64 bin fs emit");
        let res_b =
            x86_64_emu::run_linux_x86_64_elf(&elf_b, 200_000).expect("linux x64 bin fs emu");
        let _ = std::fs::remove_file("/tmp/apsis_linux_x64_bin_src.txt");
        let _ = std::fs::remove_file("/tmp/apsis_linux_x64_bin_out.bin");
        assert_eq!(
            res_b.exit_code, 42,
            "linux x64 binary arena !FS must exit 42"
        );

        // 2. RISC-V RV64D hardware `FMADD.D` fusion (`a * b + c`)
        let fma_src = r#"
            fn fma_step(a: f64, b: f64, c: f64) -> f64 {
                return a * b + c
            }
            fn main() -> i64 {
                return f64_to_i64(fma_step(3.5, 4.0, 28.0))
            }
        "#;
        let (ast_f, _) = apsis_core::check_source(fma_src).expect("check ok");
        let ir_f = apsis_ir::lower_module(&ast_f);
        let rv_elf = emit_target_binary(&ir_f, Target::FreestandingRiscv64).expect("rv64 emit");
        assert_eq!(
            rv64_emu::Rv64Emu::new(&rv_elf, 64 * 1024)
                .run(100_000)
                .expect("rv64 emu"),
            42
        );
    }

    #[test]
    fn emits_qir_base_profile_with_subcircuits_and_adjoint() {
        let src = r#"
            @quantum
            fn entangle(inout a: ~Qubit, inout b: ~Qubit, theta: f64) with !QPU {
                h_gate(inout a)
                ry_gate(theta, inout a)
                cnot_gate(inout a, inout b)
            }

            @quantum
            fn vqe_bell() -> f64 with !QPU {
                mut q0: ~Qubit = alloc_zero_qubit()
                mut q1: ~Qubit = alloc_zero_qubit()
                entangle(inout q0, inout q1, 0.78539816)
                e0 := measure_z_expectation(take q0)
                e1 := measure_z_expectation(take q1)
                return e0 + e1
            }
        "#;
        let (ast, _) = apsis_core::check_source(src).expect("qir check ok");
        let ir = apsis_ir::lower_module(&ast);
        let qir_bytes = emit_target_binary(&ir, Target::Qir).expect("qir emit");
        let qir_str = String::from_utf8(qir_bytes).expect("utf8 qir");
        assert!(
            qir_str.contains("%Qubit = type opaque"),
            "missing %Qubit:\n{qir_str}"
        );
        assert!(
            qir_str.contains("define void @vqe_bell() #0"),
            "missing entry:\n{qir_str}"
        );
        assert!(
            qir_str.contains("@__quantum__qis__h__body(%Qubit* null)"),
            "missing H:\n{qir_str}"
        );
        assert!(
            qir_str.contains("@__quantum__qis__ry__body(double "),
            "missing RY:\n{qir_str}"
        );
        assert!(
            qir_str.contains(
                "@__quantum__qis__cnot__body(%Qubit* null, %Qubit* inttoptr (i64 1 to %Qubit*))"
            ),
            "missing CNOT:\n{qir_str}"
        );
        assert!(
            qir_str.contains("@__quantum__qis__mz__body("),
            "missing MZ:\n{qir_str}"
        );
        assert!(
            qir_str.contains("@__quantum__rt__result_record_output("),
            "missing record:\n{qir_str}"
        );
        assert!(
            qir_str.contains("\"qir_profiles\"=\"base_profile\""),
            "missing profile:\n{qir_str}"
        );
        assert!(
            qir_str.contains("\"required_num_qubits\"=\"2\""),
            "missing qubit count:\n{qir_str}"
        );
        assert!(
            qir_str.contains("\"required_num_results\"=\"2\""),
            "missing result count:\n{qir_str}"
        );
        assert!(
            qir_str.contains("!\"qir_major_version\", i32 1"),
            "missing flags:\n{qir_str}"
        );
    }

    #[test]
    fn lifts_macho_arm64_and_elf64_binaries_and_proves_equivalence() {
        // 1. Straight-line arithmetic across Mach-O ARM64, ELF64 ARM64, and ELF64 x86_64
        let straight_src = r#"
            fn main() -> i64 {
                a := 13
                b := 29
                return a + b
            }
        "#;
        let (ast, _) = apsis_core::check_source(straight_src).expect("check ok");
        let ir = apsis_ir::lower_module(&ast);

        for target in [Target::MacosArm64, Target::LinuxArm64, Target::LinuxX86_64] {
            let bin = emit_target_binary(&ir, target).expect("emit bin");
            assert!(bin_lift::is_binary_executable(&bin));
            let lifted = bin_lift::lift_binary_to_apsis(&bin)
                .unwrap_or_else(|e| panic!("lift {target:?} failed: {e}"));
            let verified =
                bin_lift::verify_binary_lift_equivalence(&bin, &lifted).unwrap_or_else(|e| {
                    panic!("verify {target:?} failed: {e}\n{}", lifted.apsis_source)
                });
            assert_eq!(verified, 42, "{target:?} lifted value mismatch");
        }

        // 2. Branching + loop control flow on Mach-O ARM64, ELF64 ARM64, AND ELF64 x86_64
        let loop_src = r#"
            fn main() -> i64 {
                mut acc := 0
                mut i := 1
                while i <= 10 {
                    acc += i
                    i += 1
                }
                return acc
            }
        "#;
        let (ast_l, _) = apsis_core::check_source(loop_src).expect("loop check ok");
        let ir_l = apsis_ir::lower_module(&ast_l);
        for target in [Target::MacosArm64, Target::LinuxArm64, Target::LinuxX86_64] {
            let bin = emit_target_binary(&ir_l, target).expect("emit loop bin");
            let lifted = bin_lift::lift_binary_to_apsis(&bin)
                .unwrap_or_else(|e| panic!("loop lift {target:?} failed: {e}"));
            let verified =
                bin_lift::verify_binary_lift_equivalence(&bin, &lifted).unwrap_or_else(|e| {
                    panic!(
                        "loop verify {target:?} failed: {e}\n{}",
                        lifted.apsis_source
                    )
                });
            assert_eq!(verified, 55, "{target:?} loop lifted value mismatch");
        }

        // 3. Multi-function ARM64 `bl` call-graph lifting (`fib(8) == 21`)
        let call_src = r#"
            fn fib(n: i64) -> i64 {
                if n <= 1 { return n }
                return fib(n - 1) + fib(n - 2)
            }
            fn main() -> i64 {
                return fib(8)
            }
        "#;
        let (ast_c, _) = apsis_core::check_source(call_src).expect("call check ok");
        let ir_c = apsis_ir::lower_module(&ast_c);
        for target in [Target::MacosArm64, Target::LinuxArm64] {
            let bin = emit_target_binary(&ir_c, target).expect("emit call bin");
            let lifted = bin_lift::lift_binary_to_apsis(&bin)
                .unwrap_or_else(|e| panic!("call lift {target:?} failed: {e}"));
            assert!(
                lifted.fn_count >= 2,
                "expected >= 2 lifted fns, got {}",
                lifted.fn_count
            );
            let verified =
                bin_lift::verify_binary_lift_equivalence(&bin, &lifted).unwrap_or_else(|e| {
                    panic!(
                        "call verify {target:?} failed: {e}\n{}",
                        lifted.apsis_source
                    )
                });
            assert_eq!(
                verified, 21,
                "{target:?} recursive fib lifted value mismatch"
            );
        }
    }

    #[test]
    fn executes_with_ancilla_uncomputation_across_sim_qasm_and_qir() {
        let src = r#"
            @quantum
            fn main() -> f64 with !QPU {
                mut q: ~Qubit = alloc_zero_qubit()
                h_gate(inout q)
                with_ancilla(|inout anc| {
                    cnot_gate(inout q, inout anc)
                    rz_gate(0.5, inout anc)
                })
                return measure_z_expectation(take q)
            }
        "#;
        let (ast, _) = apsis_core::check_source(src).expect("check ok");
        let ir = apsis_ir::lower_module(&ast);

        // 1. 2^n state-vector simulator verifies ancilla is disentangled back to |0>
        let mut vm = apsis_ir::vm::Vm::new(&ir, apsis_ir::vm::Timeline::new_live());
        let (val, _) = vm.call_fn("main", vec![]).expect("quantum vm ok");
        assert!(
            val.as_f64().abs() < 1e-9,
            "expected <Z>=0.0, got {}",
            val.as_f64()
        );

        // 2. OpenQASM 3.0 contains both forward `rz(0.5...)` and adjoint `rz(-0.5...)`
        let qasm = String::from_utf8(emit_target_binary(&ir, Target::OpenQasm3).unwrap()).unwrap();
        assert!(
            qasm.contains("rz(0.50000000) q[1];"),
            "missing forward rz:\n{qasm}"
        );
        assert!(
            qasm.contains("rz(-0.50000000) q[1];"),
            "missing adjoint rz:\n{qasm}"
        );
        assert!(
            qasm.contains("verified disentangled back to |0>"),
            "missing uncompute:\n{qasm}"
        );

        // 3. QIR 1.0 Base Profile contains both forward and adjoint `rz` + 2 qubits
        let qir = String::from_utf8(emit_target_binary(&ir, Target::Qir).unwrap()).unwrap();
        assert!(
            qir.contains("5.00000000e-1"),
            "missing forward QIR rz:\n{qir}"
        );
        assert!(
            qir.contains("-5.00000000e-1"),
            "missing adjoint QIR rz:\n{qir}"
        );
        assert!(
            qir.contains("\"required_num_qubits\"=\"2\""),
            "missing 2 qubits:\n{qir}"
        );
    }

    #[test]
    fn executes_stage1_selfhost_compiler_and_runs_emitted_arm64_elf() {
        let compiler_path = workspace_root().join("selfhost/compiler.apsis");
        let (_, ast) = apsis_core::loader::load_and_resolve_file(&compiler_path)
            .expect("load selfhost/compiler.apsis");
        let mut checker = apsis_core::checker::Checker::new();
        let _ = checker.check_module(&ast);
        assert!(
            checker.diagnostics.is_empty(),
            "selfhost compiler diagnostics: {:?}",
            checker.diagnostics
        );
        let ir = lower_module(&ast);

        // Execute Stage-1 compiler in VM to compile a real `.apsis` program into an ELF64 ARM64 binary.
        let mut vm = apsis_ir::vm::Vm::new(&ir, apsis_ir::vm::Timeline::new_live());
        let (ret, _) = vm
            .call_fn("test_stage1_selfhost_compiler_end_to_end", vec![])
            .expect("stage1 compiler run");
        assert_eq!(ret.as_i64(), 0, "stage1 self-test must return 0");

        // Retrieve the ELF64 binary emitted by Stage-1 from disk or virtual FS and execute its
        // ARM64 machine code directly in `arm64_emu`, proving `(10 + 4) * 3 | 0x0 == 42`!
        let elf_bytes = std::fs::read("/tmp/apsis_stage1_output.elf").expect("read stage1 elf");
        let _ = std::fs::remove_file("/tmp/apsis_stage1_input.apsis");
        let _ = std::fs::remove_file("/tmp/apsis_stage1_output.elf");
        assert!(bin_lift::is_binary_executable(&elf_bytes));
        assert_eq!(&elf_bytes[0..4], b"\x7FELF");
        // Verify via Stage-0's binary lifter + ARM64 emulator: lifted & emulated `main() == 42`!
        let lifted = bin_lift::lift_binary_to_apsis(&elf_bytes).expect("lift stage1 elf");
        let verified = bin_lift::verify_binary_lift_equivalence(&elf_bytes, &lifted)
            .expect("verify stage1 elf");
        assert_eq!(
            verified, 42,
            "Stage-1 self-hosted compiler emitted ARM64 ELF64 must evaluate to 42!"
        );

        // 2. Stage-2 Turing-complete multi-function (`fib` recursion + `while` loop + `if/else`) compilation
        let (ret2, _) = vm
            .call_fn("test_stage2_multi_fn_recursion_loops_and_branches", vec![])
            .expect("stage2 vm compiler run");
        assert_eq!(ret2.as_i64(), 0, "stage2 multi-fn self-test must return 0");
        let vm_stage2_elf =
            std::fs::read("/tmp/apsis_stage2_output.elf").expect("read stage2 vm elf");
        let lifted2 =
            bin_lift::lift_binary_to_apsis(&vm_stage2_elf).expect("lift stage2 multi-fn elf");
        let verified2 = bin_lift::verify_binary_lift_equivalence(&vm_stage2_elf, &lifted2)
            .expect("verify stage2 multi-fn elf");
        assert_eq!(
            verified2, 42,
            "Stage-2 recursive `fib(8) + tri_sum(5) + 6` ARM64 ELF64 must evaluate to 42!"
        );

        // 3. Native Stage-2 Bootstrap Fixed-Point on Apple Silicon:
        // Compile `selfhost/compiler.apsis` itself to a standalone Zero-LLVM Mach-O ARM64 binary,
        // execute that native self-hosted compiler on bare OS syscalls, and verify that the
        // ELF64 binary it emits has the EXACT SAME SHA-256 as Stage-1 (`vm_stage2_elf`)!
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::remove_file("/tmp/apsis_stage2_output.elf");
            let native_compiler =
                emit_target_binary(&ir, Target::MacosArm64).expect("emit native stage2 apsisc");
            let bin_path =
                std::env::temp_dir().join(format!("apsisc_stage2_{}", std::process::id()));
            std::fs::write(&bin_path, &native_compiler).expect("write native apsisc");
            std::fs::set_permissions(&bin_path, std::fs::Permissions::from_mode(0o755)).unwrap();
            let status = std::process::Command::new(&bin_path)
                .status()
                .expect("run native stage2 apsisc");
            let _ = std::fs::remove_file(&bin_path);
            assert_eq!(status.code(), Some(0), "native stage2 apsisc must exit 0");

            let native_stage2_elf =
                std::fs::read("/tmp/apsis_stage2_output.elf").expect("read native stage2 elf");
            assert_eq!(
                sha256::sha256(&vm_stage2_elf),
                sha256::sha256(&native_stage2_elf),
                "Stage-1 (VM) vs Stage-2 (Native ARM64 apsisc) ELF64 fixed-point SHA-256 mismatch!"
            );
        }

        let _ = std::fs::remove_file("/tmp/apsis_stage1_input.apsis");
        let _ = std::fs::remove_file("/tmp/apsis_stage1_output.elf");
        let _ = std::fs::remove_file("/tmp/apsis_stage2_input.apsis");
        let _ = std::fs::remove_file("/tmp/apsis_stage2_output.elf");
    }

    #[test]
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn proves_stage2_stage3_selfhost_fixed_point_all_25_targets_and_prover() {
        use std::os::unix::fs::PermissionsExt;

        let compiler_path = workspace_root().join("selfhost/compiler.apsis");
        let (_, ast) = apsis_core::loader::load_and_resolve_file(&compiler_path)
            .expect("load selfhost/compiler.apsis");
        let mut checker = apsis_core::checker::Checker::new();
        let _ = checker.check_module(&ast);
        assert!(
            checker.diagnostics.is_empty(),
            "selfhost compiler diagnostics: {:?}",
            checker.diagnostics
        );
        let ir = lower_module(&ast);

        let work_dir =
            std::env::temp_dir().join(format!("apsis_stage2_stage3_proof_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&work_dir);
        std::fs::create_dir_all(&work_dir).expect("create stage2 proof temp dir");

        let stage1_bin = work_dir.join("apsisc_stage1");
        let stage2_bin = work_dir.join("apsisc_stage2");
        let stage3_bin = work_dir.join("apsisc_stage3");

        // 1. Stage-0 emits standalone Zero-LLVM Mach-O ARM64 `apsisc_stage1`.
        let stage1_bytes = emit_target_binary(&ir, Target::MacosArm64).expect("emit apsisc_stage1");
        std::fs::write(&stage1_bin, &stage1_bytes).expect("write apsisc_stage1");
        std::fs::set_permissions(&stage1_bin, std::fs::Permissions::from_mode(0o755)).unwrap();

        // `apsisc_stage1` formally checks all 10 `selfhost/*.apsis` compiler modules itself.
        let s1_chk = std::process::Command::new(&stage1_bin)
            .arg("check")
            .arg(&compiler_path)
            .output()
            .expect("run stage1 self-check");
        assert!(
            s1_chk.status.success() && String::from_utf8_lossy(&s1_chk.stdout).trim() == "OK",
            "Stage-1 self-check failed: {:?}",
            String::from_utf8_lossy(&s1_chk.stdout)
        );

        // 2. `apsisc_stage1` compiles all 10 pure-Apsis modules -> `apsisc_stage2` (zero Rust executed).
        let s1_build = std::process::Command::new(&stage1_bin)
            .arg("build")
            .arg(&compiler_path)
            .arg("--target")
            .arg("macos-arm64")
            .arg("-o")
            .arg(&stage2_bin)
            .output()
            .expect("stage1 -> stage2 build");
        assert!(
            s1_build.status.success(),
            "Stage-1 -> Stage-2 compilation failed: {}",
            String::from_utf8_lossy(&s1_build.stdout)
        );
        std::fs::set_permissions(&stage2_bin, std::fs::Permissions::from_mode(0o755)).unwrap();

        // 3. `apsisc_stage2` compiles itself -> `apsisc_stage3`; assert byte-identical SHA-256 fixed point!
        let s2_build = std::process::Command::new(&stage2_bin)
            .arg("build")
            .arg(&compiler_path)
            .arg("--target")
            .arg("macos-arm64")
            .arg("-o")
            .arg(&stage3_bin)
            .output()
            .expect("stage2 -> stage3 build");
        assert!(
            s2_build.status.success(),
            "Stage-2 -> Stage-3 self-compilation failed: {}",
            String::from_utf8_lossy(&s2_build.stdout)
        );
        let stage2_bytes = std::fs::read(&stage2_bin).expect("read apsisc_stage2");
        let stage3_bytes = std::fs::read(&stage3_bin).expect("read apsisc_stage3");
        assert!(stage2_bytes.len() > 500_000);
        assert_eq!(
            sha256::sha256(&stage2_bytes),
            sha256::sha256(&stage3_bytes),
            "Stage-2 vs Stage-3 pure-Apsis self-hosted SHA-256 fixed-point mismatch!"
        );

        // 4. Drive all 25 compilation targets directly through pure-Apsis `apsisc_stage2` and execute/verify!
        let cpu_src = work_dir.join("cpu_rec.apsis");
        std::fs::write(
            &cpu_src,
            r#"fn fib(n: i64) -> i64 {
    if n <= 1 { return n }
    return fib(n - 1) + fib(n - 2)
}
fn tri_sum(limit: i64) -> i64 {
    mut acc := 0
    mut i := 1
    while i <= limit { acc += i; i += 1 }
    return acc
}
pub fn quote_add(x: i64) -> i64 {
    return x + 7
}
pub fn main() -> i64 {
    return fib(8) + tri_sum(5) + 6
}
"#,
        )
        .unwrap();

        let chain_src = work_dir.join("chain_norec.apsis");
        std::fs::write(
            &chain_src,
            r#"fn tri_sum(limit: i64) -> i64 {
    mut acc := 0
    mut i := 1
    while i <= limit { acc += i; i += 1 }
    return acc
}
pub fn quote_add(x: i64) -> i64 {
    return x + 7
}
pub fn main() -> i64 {
    return tri_sum(8) + 6
}
"#,
        )
        .unwrap();

        let shader_src = work_dir.join("shader.apsis");
        std::fs::write(
            &shader_src,
            "@shader\nfn saxpy(a: i64, x: i64, y: i64) -> i64 {\n    return a * x + y\n}\n",
        )
        .unwrap();

        let qpu_src = work_dir.join("quantum_bell.apsis");
        std::fs::write(
            &qpu_src,
            r#"import std.quantum
fn bell() -> f64 with !QPU {
    mut q0 := alloc_zero_qubit()
    mut q1 := alloc_zero_qubit()
    h_gate(inout q0)
    cnot_gate(inout q0, inout q1)
    m0 := measure_z_expectation(take q0)
    m1 := measure_z_expectation(take q1)
    return m0 + m1
}
"#,
        )
        .unwrap();

        let r1cs_src = work_dir.join("zk_circuit.apsis");
        std::fs::write(
            &r1cs_src,
            "fn circuit(x: i64, y: i64) -> i64 {\n    z := x * y\n    return z + 5\n}\n",
        )
        .unwrap();

        let build_with_stage2 = |src: &std::path::Path, target: &str| -> Vec<u8> {
            let out_p = work_dir.join(format!("out_{target}"));
            let res = std::process::Command::new(&stage2_bin)
                .arg("build")
                .arg(src)
                .arg("--target")
                .arg(target)
                .arg("-o")
                .arg(&out_p)
                .output()
                .unwrap_or_else(|e| panic!("stage2 build {target}: {e}"));
            assert!(
                res.status.success(),
                "Stage-2 build failed for target `{target}`: {}",
                String::from_utf8_lossy(&res.stdout)
            );
            std::fs::read(&out_p).unwrap_or_else(|e| panic!("read {target} artifact: {e}"))
        };

        // Targets 0..4: ARM64 family (`macos-arm64`, `ios-arm64`, `android-arm64`, `linux-arm64`, `freestanding-arm64`)
        let mac_bin = build_with_stage2(&cpu_src, "macos-arm64");
        let mac_exe = work_dir.join("run_macos_arm64");
        std::fs::write(&mac_exe, &mac_bin).unwrap();
        std::fs::set_permissions(&mac_exe, std::fs::Permissions::from_mode(0o755)).unwrap();
        let mac_status = std::process::Command::new(&mac_exe)
            .status()
            .expect("run stage2 macos-arm64 binary");
        assert_eq!(mac_status.code(), Some(42), "stage2 macos-arm64 exit != 42");

        let ios_bin = build_with_stage2(&cpu_src, "ios-arm64");
        assert_eq!(&ios_bin[0..4], &0xFEED_FACFu32.to_le_bytes());
        assert!(
            ios_bin
                .windows(12)
                .any(|w| w[0..4] == 0x32u32.to_le_bytes() && w[8..12] == 2u32.to_le_bytes()),
            "ios-arm64 missing LC_BUILD_VERSION PLATFORM_IOS=2"
        );
        assert!(
            ios_bin
                .windows(4)
                .any(|w| w == 0xFADE_0CC0u32.to_be_bytes()),
            "ios-arm64 missing CSMAGIC_EMBEDDED_SIGNATURE superblob"
        );

        for arm_elf_t in ["android-arm64", "linux-arm64"] {
            let elf = build_with_stage2(&cpu_src, arm_elf_t);
            assert_eq!(&elf[0..4], b"\x7FELF");
            assert_eq!(u16::from_le_bytes([elf[18], elf[19]]), 183);
            let lifted = bin_lift::lift_binary_to_apsis(&elf).expect("lift stage2 arm64 elf");
            let ret = bin_lift::verify_binary_lift_equivalence(&elf, &lifted)
                .expect("verify stage2 arm64 elf");
            assert_eq!(ret, 42, "stage2 {arm_elf_t} != 42");
        }

        let free_arm = build_with_stage2(&cpu_src, "freestanding-arm64");
        assert_eq!(
            arm64_emu::execute_freestanding_arm64(&free_arm, 2_000_000)
                .expect("emulate stage2 freestanding-arm64"),
            42
        );

        let win_arm = build_with_stage2(&cpu_src, "windows-arm64");
        assert_eq!(
            arm64_emu::execute_windows_arm64_pe(&win_arm, 2_000_000).unwrap(),
            42
        );
        let free_x86 = build_with_stage2(&cpu_src, "freestanding-x86_64");
        assert_eq!(
            x86_64_emu::execute_freestanding_x86_64(&free_x86, 2_000_000).unwrap(),
            42
        );

        // Targets 5..9: x86_64 & RISC-V 64 (`linux-x86_64`, `windows-x86_64`, `linux-riscv64`, `freestanding-riscv64`, `zkvm-rv64`)
        let lx86 = build_with_stage2(&cpu_src, "linux-x86_64");
        assert_eq!(
            x86_64_emu::run_linux_x86_64_elf(&lx86, 2_000_000)
                .expect("emulate stage2 linux-x86_64")
                .exit_code,
            42
        );

        let win_pe = build_with_stage2(&cpu_src, "windows-x86_64");
        assert_eq!(&win_pe[0..2], b"MZ");
        assert_eq!(
            x86_64_emu::run_windows_x86_64_pe(&win_pe, 2_000_000)
                .expect("emulate stage2 windows-x86_64")
                .exit_code,
            42
        );

        let lrv = build_with_stage2(&cpu_src, "linux-riscv64");
        let mut lrv_cpu =
            rv64_emu::Rv64Emu::from_elf(&lrv, 512 * 1024).expect("load stage2 linux-riscv64");
        assert_eq!(
            lrv_cpu.run(2_000_000).expect("run stage2 linux-riscv64"),
            42
        );

        let frv = build_with_stage2(&cpu_src, "freestanding-riscv64");
        let mut frv_cpu = rv64_emu::Rv64Emu::new(&frv, 512 * 1024);
        assert_eq!(
            frv_cpu
                .run(2_000_000)
                .expect("run stage2 freestanding-riscv64"),
            42
        );

        let zk_rv = build_with_stage2(&cpu_src, "zkvm-rv64");
        assert_eq!(
            &zk_rv[48..52],
            &[0, 0, 0, 0],
            "zkvm-rv64 float ABI flags must be 0"
        );
        let mut zk_cpu =
            rv64_emu::Rv64Emu::from_elf(&zk_rv, 512 * 1024).expect("load stage2 zkvm-rv64");
        assert_eq!(zk_cpu.run(2_000_000).expect("run stage2 zkvm-rv64"), 42);

        // Targets 10..15: Wasm & Verifiable On-Chain / Kernel VMs (`wasm32`, `wasip1`, `wasm-contract`, `solana-sbpf`, `ebpf`, `evm`)
        let wasm32_bin = build_with_stage2(&cpu_src, "wasm32");
        assert_eq!(&wasm32_bin[0..4], b"\0asm");
        if let Some(out) = run_wasm_in_node(
            &wasm32_bin,
            "console.log(e.main().toString() + ',' + e.quote_add(35n).toString());",
        ) {
            assert_eq!(out.trim(), "42,42", "stage2 wasm32 V8 mismatch");
        }

        let wasi_bin = build_with_stage2(&cpu_src, "wasip1");
        assert_eq!(&wasi_bin[0..4], b"\0asm");
        assert!(wasi_bin
            .windows(b"wasi_snapshot_preview1".len())
            .any(|w| w == b"wasi_snapshot_preview1"));

        let wc_bin = build_with_stage2(&cpu_src, "wasm-contract");
        assert!(
            wc_bin
                .windows(b"contractmetav0".len())
                .any(|w| w == b"contractmetav0"),
            "stage2 wasm-contract missing contractmetav0 section"
        );
        assert!(
            wc_bin.windows(5).any(|w| w == b"sha3="),
            "stage2 wasm-contract missing SHA3-256 manifest"
        );
        if let Some(out) = run_wasm_in_node(&wc_bin, "console.log(e.main().toString());") {
            assert_eq!(out.trim(), "42", "stage2 wasm-contract V8 mismatch");
        }

        let sbpf_bin = build_with_stage2(&chain_src, "solana-sbpf");
        let sbpf_res = bpf::execute_solana_sbpf_elf(&sbpf_bin, &[], 1_400_000)
            .expect("execute stage2 solana-sbpf");
        assert_eq!(sbpf_res.return_code, 42);
        assert!(sbpf_res.max_frame_bytes <= bpf::SOLANA_MAX_FRAME_BYTES);

        let ebpf_bin = build_with_stage2(&chain_src, "ebpf");
        let ebpf_res =
            bpf::execute_linux_ebpf_obj(&ebpf_bin, &[], 500_000).expect("execute stage2 ebpf");
        assert_eq!(ebpf_res.return_code, 42);
        assert!(ebpf_res.max_frame_bytes <= bpf::LINUX_EBPF_MAX_STACK_BYTES);

        let evm_bin = build_with_stage2(&chain_src, "evm");
        assert_eq!(
            evm::execute_evm_bytecode(&evm_bin, &[], 5_000_000)
                .expect("execute stage2 evm main")
                .return_code,
            42
        );
        let evm_cd = evm::encode_evm_call("quote_add(int256)", &[35]);
        assert_eq!(
            evm::execute_evm_bytecode(&evm_bin, &evm_cd, 5_000_000)
                .expect("execute stage2 evm Keccak-256 ABI selector")
                .return_code,
            42
        );
        assert!(evm::execute_evm_bytecode(&evm_bin, &[0xDE, 0xAD, 0xBE, 0xEF], 500_000).is_err());

        // Targets 16..22: GPU, Quantum & ZK (`ptx`, `metal`, `spirv`, `wgsl`, `qasm3`, `qir`, `r1cs`)
        let ptx_txt = String::from_utf8(build_with_stage2(&shader_src, "ptx")).unwrap();
        assert!(ptx_txt.contains(".version 8.0") && ptx_txt.contains(".visible .entry saxpy"));

        let metal_txt = String::from_utf8(build_with_stage2(&shader_src, "metal")).unwrap();
        assert!(
            metal_txt.contains("#include <metal_stdlib>")
                && metal_txt.contains("kernel void saxpy")
        );

        let spv_bin = build_with_stage2(&shader_src, "spirv");
        assert_eq!(spv_bin.len() % 4, 0);
        assert_eq!(&spv_bin[0..4], &0x0723_0203u32.to_le_bytes());
        assert_eq!(&spv_bin[4..8], &0x0001_0600u32.to_le_bytes());

        let wgsl_txt = String::from_utf8(build_with_stage2(&shader_src, "wgsl")).unwrap();
        assert!(wgsl_txt.contains("@compute @workgroup_size(64)") && wgsl_txt.contains("fn saxpy"));

        let qasm_txt = String::from_utf8(build_with_stage2(&qpu_src, "qasm3")).unwrap();
        assert!(
            qasm_txt.contains("OPENQASM 3.0;")
                && qasm_txt.contains("qubit[2] q;")
                && qasm_txt.contains("h q[0];")
                && qasm_txt.contains("cx q[0], q[1];")
                && qasm_txt.contains("c[0] = measure q[0];")
        );

        let qir_txt = String::from_utf8(build_with_stage2(&qpu_src, "qir")).unwrap();
        assert!(
            qir_txt.contains("@__quantum__qis__h__body")
                && qir_txt.contains("@__quantum__qis__cnot__body")
                && qir_txt.contains("@__quantum__qis__mz__body")
                && qir_txt.contains("\"required_num_qubits\"=\"2\"")
        );

        let r1cs_txt = String::from_utf8(build_with_stage2(&r1cs_src, "r1cs")).unwrap();
        assert!(
            r1cs_txt.contains("\"format\": \"apsis-r1cs-v1\"")
                && r1cs_txt.contains("\"function\": \"circuit\"")
                && r1cs_txt.contains("\"label\": \"mul\"")
        );

        // 5. Drive Tier-1 SI unit/frame/shape/linear/MVS/effect unifier & `omega`/`cc`/`grind`/`ghost calc` prover through `apsisc_stage2`!
        let check_with_stage2 = |name: &str, src: &str| -> i64 {
            let p = work_dir.join(format!("chk_{name}.apsis"));
            std::fs::write(&p, src).unwrap();
            let out = std::process::Command::new(&stage2_bin)
                .arg("check")
                .arg(&p)
                .output()
                .expect("stage2 check");
            let txt = String::from_utf8_lossy(&out.stdout);
            let lines: Vec<&str> = txt.trim().lines().collect();
            if out.status.success() && lines == ["OK"] {
                0
            } else {
                lines
                    .last()
                    .and_then(|s| s.parse::<i64>().ok())
                    .unwrap_or(-1)
            }
        };

        assert_eq!(
            check_with_stage2(
                "pos_full",
                r#"import std.units
import std.space
@lemma
fn sq_nonneg(k: i64) -> i64 ensures |r| r >= 0 { return k * k }
@total
fn sum_n(n: i64) -> i64 requires n >= 0 ensures |r| r >= 0 {
    mut i := 0
    mut acc := 0
    while i < n invariant i >= 0 && i <= n && acc >= 0 decreases n - i {
        acc += i
        i += 1
    }
    ghost calc {
        acc + 1
        >= { acc >= 0 }
        1
    }
    return acc
}
fn physics_pose(
    d: f64[m],
    t: f64[s],
    p_cb: Pose[Camera -> Body, m],
    p_bw: Pose[Body -> World, m],
    pt_c: Point3[Camera, m],
    a: Tensor[f32, 4, 8],
    b: Tensor[f32, 8, 16],
) -> f64[m / s] {
    p_cw: Pose[Camera -> World, m] = p_bw * p_cb
    _pw: Point3[World, m] = p_cw * pt_c
    _c: Tensor[f32, 4, 16] = matmul(a, b)
    return d / t
}
"#
            ),
            0
        );
        assert_eq!(
            check_with_stage2(
                "e0204",
                "import std.units\nfn bad(d: f64[m], t: f64[s]) -> f64[m] { return d + t }\n"
            ),
            204
        );
        assert_eq!(
            check_with_stage2(
                "e0205",
                "import std.units\nimport std.space\nfn bad(a: Pose[Camera -> Body, m], b: Pose[World -> Body, m]) -> Pose[Camera -> World, m] { return a * b }\n"
            ),
            205
        );
        assert_eq!(
            check_with_stage2(
                "e0211",
                "fn bad(a: Tensor[f32, 4, 8], b: Tensor[f32, 9, 16]) -> Tensor[f32, 4, 16] { return matmul(a, b) }\n"
            ),
            211
        );
        assert_eq!(
            check_with_stage2(
                "e0302",
                "linear type Coin = { v: i64 }\nfn leak() -> i64 { c := Coin { v: 10 }\n return 0 }\n"
            ),
            302
        );
        assert_eq!(
            check_with_stage2(
                "e0304",
                "fn swap(inout a: i64, inout b: i64) { t := a; a = b; b = t }\nfn bad() { mut x := 1; swap(inout x, inout x) }\n"
            ),
            304
        );
        assert_eq!(
            check_with_stage2(
                "e0401",
                "fn log() with !IO { print_i64(1) }\nfn pure_caller() -> i64 { log(); return 0 }\n"
            ),
            401
        );
        assert_eq!(
            check_with_stage2(
                "e0501",
                "fn bad(x: i64) -> i64 requires x >= 0 ensures |r| r > x { return x }\n"
            ),
            501
        );
        assert_eq!(
            check_with_stage2(
                "e0506",
                "fn bad(n: i64) -> i64 requires n >= 1 { mut i := 0\n while i < n invariant i < 0 { i += 1 }\n return i }\n"
            ),
            506
        );
        assert_eq!(
            check_with_stage2(
                "e0507",
                "fn need_pos(x: i64) -> i64 requires x > 0 { return x }\n@total\nfn caller(y: i64) -> i64 { return need_pos(y) }\n"
            ),
            507
        );
        assert_eq!(
            check_with_stage2(
                "e0508",
                "fn bad() -> i64 { xs := [10, 20, 30]\n return xs[3] }\n"
            ),
            508
        );
        assert_eq!(
            check_with_stage2("e0509", "fn bad(x: i64) -> i64 { z := 0\n return x / z }\n"),
            509
        );
        assert_eq!(
            check_with_stage2(
                "e0512",
                "@total\nfn bad(n: i64) -> i64 requires n >= 0 { mut i := 0\n while i < n { i += 1 }\n return i }\n"
            ),
            512
        );
        assert_eq!(
            check_with_stage2(
                "e0519",
                "fn bad(x: i64) -> i64 requires x >= 0 { ghost calc { x\n > { }\n x + 1 }\n return x }\n"
            ),
            519
        );

        // Deterministic target floating-point rejection (`E0433`) via pure-Apsis `apsisc_stage2`
        let flt_p = work_dir.join("flt_reject.apsis");
        std::fs::write(
            &flt_p,
            "fn main() -> i64 { x := 1.5 + 2.5\n return f64_to_i64(x) }\n",
        )
        .unwrap();
        for det_t in ["solana-sbpf", "ebpf", "evm", "zkvm-rv64", "wasm-contract"] {
            let out = std::process::Command::new(&stage2_bin)
                .arg("build")
                .arg(&flt_p)
                .arg("--target")
                .arg(det_t)
                .arg("-o")
                .arg(work_dir.join("flt_never.out"))
                .output()
                .expect("stage2 float reject");
            assert!(!out.status.success());
            let code = String::from_utf8_lossy(&out.stdout)
                .trim()
                .lines()
                .last()
                .and_then(|s| s.parse::<i64>().ok());
            assert_eq!(code, Some(433), "expected E0433 on {det_t}");
        }

        // 6. Stage-3 static checks (`E0424`, `E0427`, `E0428`) and pure-Apsis runtime (`perceive`, `shard`, `daemon`) via `apsisc_stage2`!
        assert_eq!(
            check_with_stage2(
                "e0428_missing_eff",
                "@perceive(source: \"csi_cam0\")\nfn bad_cam(x: i64) -> Claim[i64] { return Claim(x) }\n"
            ),
            428
        );
        assert_eq!(
            check_with_stage2(
                "e0428_missing_claim",
                "@perceive(source: \"csi_cam0\")\nfn bad_cam2(x: i64) -> i64 with !Sensor { return x }\n"
            ),
            428
        );
        assert_eq!(
            check_with_stage2(
                "e0424_non_pow2",
                "@shard(tp: 3, dp: 4)\nfn bad_shard(x: Tensor[bf16, [8, 12]]) -> Tensor[bf16, [8, 12]] { return x }\n"
            ),
            424
        );
        assert_eq!(
            check_with_stage2(
                "e0424_bad_dim",
                "@shard(tp: 8, dp: 2)\nfn bad_shard_dim(x: Tensor[bf16, [8, 12]]) -> Tensor[bf16, [8, 12]] { return x }\n"
            ),
            424
        );
        assert_eq!(
            check_with_stage2(
                "e0427_bad_isr",
                "@isr(irq: 4)\nfn bad_isr() with !IO { print_i64(1) }\n"
            ),
            427
        );

        let s3_prog = work_dir.join("stage3_mod.apsis");
        std::fs::write(
            &s3_prog,
            r#"@perceive(source: "csi_cam0", dma: "unified")
fn sample_cam(raw: i64) -> Claim[i64] with !Sensor {
    return Claim(raw)
}

@perceive(source: "lidar0", dma: "unified")
fn sample_lidar(raw: i64) -> Claim[i64] with !DMA {
    return Claim(raw)
}

@shard(tp: 4, dp: 8)
fn sharded_proj(x: Tensor[bf16, [8, 16]]) -> Tensor[bf16, [8, 16]] {
    return x
}

@crystallize(min_traces: 64)
fn thrust_curve(x: i64) -> i64 {
    return x * 2 + 1
}
"#,
        )
        .unwrap();

        for (subcmd, arg, needle) in [
            (
                "perceive",
                s3_prog.to_str().unwrap(),
                "\"fn\":\"sample_cam\",\"frames\":6,\"verified\":6",
            ),
            (
                "shard",
                s3_prog.to_str().unwrap(),
                "\"fn\":\"sharded_proj\",\"tp\":4,\"dp\":8,\"ranks\":32",
            ),
            (
                "daemon",
                "demo",
                "\"daemon\":\"apsisd-selfhost\",\"promotions\":2,\"demotions\":1",
            ),
        ] {
            let rep_p = work_dir.join(format!("stage3_{subcmd}.json"));
            let out = std::process::Command::new(&stage2_bin)
                .arg(subcmd)
                .arg(arg)
                .arg("-o")
                .arg(&rep_p)
                .output()
                .unwrap_or_else(|e| panic!("stage2 {subcmd}: {e}"));
            assert!(
                out.status.success() && String::from_utf8_lossy(&out.stdout).trim() == "OK",
                "apsisc_stage2 {subcmd} failed: {}",
                String::from_utf8_lossy(&out.stdout)
            );
            let rep_json = std::fs::read_to_string(&rep_p).expect("read stage3 report");
            assert!(
                rep_json.contains(needle),
                "unexpected apsisc_stage2 {subcmd} report: {rep_json}"
            );
        }

        // 7. Pure-Apsis `apsisc_stage2` checks, proves (emitting `.apc` certificate verified by
        //    `apsis_core::prove::kernel`), and natively compiles bounded `forall`/`exists`,
        //    recursive `decreases`, zero-vtable `@multimethod`, and `@profile(enterprise_eft)`!
        assert_eq!(
            check_with_stage2(
                "eft_no_float_e0433",
                "@profile(enterprise_eft)\nfn bad_eft(x: f64) -> f64 { return x * 1.05 }\n"
            ),
            433
        );
        assert_eq!(
            check_with_stage2(
                "circular_lemma_e0512",
                "@lemma\nfn bogus(n: i64) -> i64 ensures 0 == 1 { return bogus(n) }\n"
            ),
            512
        );
        assert_eq!(
            check_with_stage2(
                "bad_rec_decreases_e0512",
                "@verified\nfn stuck(n: i64) -> i64 requires n >= 0 decreases n { if n == 0 { return 0 }\n return stuck(n) }\n"
            ),
            512
        );
        assert_eq!(
            check_with_stage2(
                "missing_multimethod_e0215",
                "type A = { v: i64 }\ntype B = { v: i64 }\n@multimethod\nfn hit(x: A, y: A) -> i64 { return x.v + y.v }\nfn bad(a: A, b: B) -> i64 { return hit(a, b) }\n"
            ),
            215
        );
        assert_eq!(
            check_with_stage2(
                "bad_forall_e0501",
                "@verified\nfn wrong_max(a: [4]i64) -> i64 ensures |r| forall(0, 4, |k| a[k] <= r) { return a[0] }\n"
            ),
            501
        );

        let beyond_src = r#"type Circle = { r: i64 }
type Box2D = { w: i64, h: i64 }

@multimethod
@verified
fn pair_span(a: Circle, b: Circle) -> i64
    requires a.r >= 0 && b.r >= 0
    ensures |res| res >= 0
{
    return a.r + b.r
}

@multimethod
@verified
fn pair_span(a: Circle, b: Box2D) -> i64
    requires a.r >= 0 && b.w >= 0 && b.h >= 0
    ensures |res| res >= 0
{
    return a.r + b.w + b.h
}

@verified
fn rec_down(n: i64) -> i64
    requires n >= 0
    decreases n
{
    if n <= 0 {
        return 0
    }
    return 1 + rec_down(n - 1)
}

@verified
fn sorted4_max(a: [4]i64) -> i64
    requires forall(0, 3, |i| a[i] <= a[i + 1])
    ensures |r| forall(0, 4, |k| a[k] <= r) && exists(0, 4, |k| a[k] == r)
{
    return a[3]
}

@profile(enterprise_eft)
fn eft_net_cents(gross: i64, fee: i64) -> i64
    requires gross >= fee && fee >= 0
    ensures |net| net >= 0
{
    return gross - fee
}

fn main() -> i64 {
    c := Circle { r: 5 }
    bx := Box2D { w: 7, h: 8 }
    s1 := pair_span(c, c)
    s2 := pair_span(c, bx)
    cnt := rec_down(4)
    arr := [2, 5, 9, 12]
    mx := sorted4_max(arr)
    q_ok := forall(0, 4, |i| arr[i] >= 2) && exists(0, 4, |i| arr[i] == 9)
    net := eft_net_cents(100, 94)
    if q_ok && mx == 12 {
        return s1 + s2 + cnt + net + 2
    }
    return 0
}
"#;
        let beyond_p = work_dir.join("beyond_selfhost.apsis");
        let beyond_apc = work_dir.join("beyond_selfhost.apc");
        std::fs::write(&beyond_p, beyond_src).unwrap();
        let prove_out = std::process::Command::new(&stage2_bin)
            .arg("prove")
            .arg(&beyond_p)
            .arg("-o")
            .arg(&beyond_apc)
            .output()
            .expect("stage2 prove beyond");
        assert!(
            prove_out.status.success() && String::from_utf8_lossy(&prove_out.stdout).trim() == "OK",
            "apsisc_stage2 prove failed: {}",
            String::from_utf8_lossy(&prove_out.stdout)
        );
        let apc_text = std::fs::read_to_string(&beyond_apc).expect("read stage2 .apc");
        let k_res = apsis_core::prove::kernel::check_certificate(&apc_text)
            .expect("Rust proof kernel verifies apsisc_stage2 .apc certificate");
        assert_eq!(k_res.proved_checked, 6);

        let beyond_elf = build_with_stage2(&beyond_p, "linux-x86_64");
        let beyond_exec = x86_64_emu::run_linux_x86_64_elf(&beyond_elf, 1_000_000)
            .expect("execute stage2-compiled multimethod/forall/decreases ELF");
        assert_eq!(beyond_exec.exit_code, 42);

        // 8. Pure-Apsis 5-domain concurrent retry model checker (`selfhost/protocol_model.apsis`)!
        let pm_src =
            std::fs::read_to_string(workspace_root().join("selfhost/protocol_model.apsis"))
                .expect("read protocol_model.apsis");
        let (pm_ast, _) = apsis_core::check_source(&pm_src).expect("check protocol_model.apsis");
        let pm_ir = lower_module(&pm_ast);
        let pm_elf = emit_target_binary(&pm_ir, Target::LinuxX86_64).expect("emit protocol_model");
        let pm_run = x86_64_emu::run_linux_x86_64_elf(&pm_elf, 15_000_000)
            .expect("execute protocol_model.apsis");
        assert_eq!(
            pm_run.exit_code, 0,
            "protocol_model.apsis failed: {}",
            pm_run.stdout
        );
        assert!(
            pm_run.stdout.contains("5-domain retry model checker"),
            "unexpected protocol_model stdout: {}",
            pm_run.stdout
        );

        let _ = std::fs::remove_dir_all(&work_dir);
    }

    #[test]
    fn proves_example64_deterministic_o3_and_multi_isa_equivalence() {
        let src = std::fs::read_to_string(
            workspace_root().join("examples/64_omega_grind_cc_lemmas.apsis"),
        )
        .expect("read example 64");
        let (ast, _) = apsis_core::check_source(&src).expect("check example 64");
        let ir = lower_module(&ast);

        let mut vm = apsis_ir::vm::Vm::new(&ir, apsis_ir::vm::Timeline::new_live());
        let (vm_ret, _) = vm.call_fn("main", vec![]).expect("vm run example 64");
        assert_eq!(vm_ret.as_i64(), 42);

        for target in [
            Target::LinuxX86_64,
            Target::FreestandingArm64,
            Target::FreestandingRiscv64,
        ] {
            let b1 = emit_target_binary(&ir, target).expect("emit 1");
            let b2 = emit_target_binary(&ir, target).expect("emit 2");
            assert_eq!(b1, b2, "non-deterministic codegen for {target:?}");
        }

        let elf_x86 = emit_target_binary(&ir, Target::LinuxX86_64).unwrap();
        let x86_res = x86_64_emu::run_linux_x86_64_elf(&elf_x86, 1_000_000).expect("x86_64 emu");
        assert_eq!(x86_res.exit_code, 42);

        let arm_bin = emit_target_binary(&ir, Target::FreestandingArm64).unwrap();
        let arm_ret =
            arm64_emu::execute_freestanding_arm64(&arm_bin, 1_000_000).expect("arm64 emu");
        assert_eq!(arm_ret, 42);

        let rv_bin = emit_target_binary(&ir, Target::FreestandingRiscv64).unwrap();
        let mut rv_cpu = rv64_emu::Rv64Emu::new(&rv_bin, 256 * 1024);
        let rv_ret = rv_cpu.run(1_000_000).expect("rv64 emu");
        assert_eq!(rv_ret, 42);
    }

    #[test]
    fn proves_example65_clojure_and_polyglot_ten_across_all_five_isas() {
        let src = std::fs::read_to_string(
            workspace_root().join("examples/65_clojure_and_polyglot_ten.apsis"),
        )
        .expect("read example 65");
        let (ast, _) = apsis_core::check_source(&src).expect("check example 65");
        let ir = lower_module(&ast);

        // 1. ApsisVM (including all @test functions + main)
        for test_fn in [
            "test_transducers_and_pipe_placeholders",
            "test_struct_spread_freeze_destructuring_and_cond",
            "test_enum_arrays_bitstrings_ufcs_broadcast_calc_and_simd",
        ] {
            let mut vm = apsis_ir::vm::Vm::new(&ir, apsis_ir::vm::Timeline::new_live());
            vm.call_fn(test_fn, vec![])
                .unwrap_or_else(|e| panic!("VM @test {test_fn} failed: {e}"));
        }
        let mut vm = apsis_ir::vm::Vm::new(&ir, apsis_ir::vm::Timeline::new_live());
        let (vm_ret, _) = vm.call_fn("main", vec![]).expect("vm run example 65");
        assert_eq!(vm_ret.as_i64(), 42);

        // 2. Linux x86_64 ELF64
        let elf_x86 = emit_target_binary(&ir, Target::LinuxX86_64).expect("x86_64 emit");
        let x86_res = x86_64_emu::run_linux_x86_64_elf(&elf_x86, 2_000_000).expect("x86_64 emu");
        assert_eq!(x86_res.exit_code, 42, "x86_64 Example 65 mismatch");

        // 3. Freestanding ARM64
        let arm_bin = emit_target_binary(&ir, Target::FreestandingArm64).expect("arm64 emit");
        let arm_ret =
            arm64_emu::execute_freestanding_arm64(&arm_bin, 2_000_000).expect("arm64 emu");
        assert_eq!(arm_ret, 42, "ARM64 Example 65 mismatch");

        // 4. Freestanding RISC-V 64
        let rv_bin = emit_target_binary(&ir, Target::FreestandingRiscv64).expect("rv64 emit");
        let mut rv_cpu = rv64_emu::Rv64Emu::new(&rv_bin, 256 * 1024);
        let rv_ret = rv_cpu.run(2_000_000).expect("rv64 emu");
        assert_eq!(rv_ret, 42, "RISC-V Example 65 mismatch");

        // 5. WebAssembly (Wasm32 in V8 / Node)
        let wasm_bin = emit_target_binary(&ir, Target::Wasm32).expect("wasm32 emit");
        if let Some(out) = run_wasm_in_node(&wasm_bin, "console.log(e.main().toString());") {
            assert_eq!(out.trim(), "42", "Wasm32 Example 65 mismatch");
        }
    }

    #[test]
    fn proves_example67_dlang_and_delphi_seven_across_all_targets() {
        let src = std::fs::read_to_string(
            workspace_root().join("examples/67_dlang_and_delphi_seven.apsis"),
        )
        .expect("read example 67");
        let (ast, _) = apsis_core::check_source(&src).expect("check example 67");
        let ir = lower_module(&ast);

        // 1. ApsisVM (all @test functions + main)
        for test_fn in [
            "test_bitset_and_ordinals",
            "test_okdefer_and_introspection",
            "test_dollar_properties_and_invariants",
        ] {
            let mut vm = apsis_ir::vm::Vm::new(&ir, apsis_ir::vm::Timeline::new_live());
            let (tret, _) = vm
                .call_fn(test_fn, vec![])
                .unwrap_or_else(|e| panic!("VM @test {test_fn} failed: {e}"));
            assert_eq!(
                tret,
                apsis_ir::Val::Bool(true),
                "@test {test_fn} returned false"
            );
        }
        let mut vm = apsis_ir::vm::Vm::new(&ir, apsis_ir::vm::Timeline::new_live());
        let (vm_ret, _) = vm.call_fn("main", vec![]).expect("vm run example 67");
        assert_eq!(vm_ret.as_i64(), 42);

        // 2. Linux x86_64 ELF64
        let elf_x86 = emit_target_binary(&ir, Target::LinuxX86_64).expect("x86_64 emit");
        let x86_res = x86_64_emu::run_linux_x86_64_elf(&elf_x86, 2_000_000).expect("x86_64 emu");
        assert_eq!(x86_res.exit_code, 42, "x86_64 Example 67 mismatch");

        // 3. Windows x86_64 PE32+
        let pe_x86 = emit_target_binary(&ir, Target::WindowsX86_64).expect("pe32+ emit");
        let pe_res = x86_64_emu::run_windows_x86_64_pe(&pe_x86, 2_000_000).expect("pe32+ emu");
        assert_eq!(pe_res.exit_code, 42, "Windows PE32+ Example 67 mismatch");

        // 4. Freestanding ARM64
        let arm_bin = emit_target_binary(&ir, Target::FreestandingArm64).expect("arm64 emit");
        let arm_ret =
            arm64_emu::execute_freestanding_arm64(&arm_bin, 2_000_000).expect("arm64 emu");
        assert_eq!(arm_ret, 42, "ARM64 Example 67 mismatch");

        // 5. Freestanding RISC-V 64
        let rv_bin = emit_target_binary(&ir, Target::FreestandingRiscv64).expect("rv64 emit");
        let mut rv_cpu = rv64_emu::Rv64Emu::new(&rv_bin, 256 * 1024);
        let rv_ret = rv_cpu.run(2_000_000).expect("rv64 emu");
        assert_eq!(rv_ret, 42, "RISC-V Example 67 mismatch");

        // 6. WebAssembly (Wasm32 in V8 / Node)
        let wasm_bin = emit_target_binary(&ir, Target::Wasm32).expect("wasm32 emit");
        if let Some(out) = run_wasm_in_node(&wasm_bin, "console.log(e.main().toString());") {
            assert_eq!(out.trim(), "42", "Wasm32 Example 67 mismatch");
        }
    }

    #[test]
    fn proves_example68_twelve_types_and_features_across_all_targets() {
        let src = std::fs::read_to_string(
            workspace_root().join("examples/68_twelve_types_and_features.apsis"),
        )
        .expect("read example 68");
        let (ast, _) = apsis_core::check_source(&src).expect("check example 68");
        let ir = lower_module(&ast);

        // 1. ApsisVM (all @test functions + main)
        for test_fn in [
            "test_category_1_scalars",
            "test_category_2_compounds",
            "test_category_3_verification",
        ] {
            let mut vm = apsis_ir::vm::Vm::new(&ir, apsis_ir::vm::Timeline::new_live());
            let (tret, _) = vm
                .call_fn(test_fn, vec![])
                .unwrap_or_else(|e| panic!("VM @test {test_fn} failed: {e}"));
            assert_eq!(
                tret,
                apsis_ir::Val::Bool(true),
                "@test {test_fn} returned false"
            );
        }
        let mut vm = apsis_ir::vm::Vm::new(&ir, apsis_ir::vm::Timeline::new_live());
        let (vm_ret, _) = vm.call_fn("main", vec![]).expect("vm run example 68");
        assert_eq!(vm_ret.as_i64(), 42);

        // 2. Linux x86_64 ELF64
        let elf_x86 = emit_target_binary(&ir, Target::LinuxX86_64).expect("x86_64 emit");
        let x86_res = x86_64_emu::run_linux_x86_64_elf(&elf_x86, 2_000_000).expect("x86_64 emu");
        assert_eq!(x86_res.exit_code, 42, "x86_64 Example 68 mismatch");

        // 3. Windows x86_64 PE32+
        let pe_x86 = emit_target_binary(&ir, Target::WindowsX86_64).expect("pe32+ emit");
        let pe_res = x86_64_emu::run_windows_x86_64_pe(&pe_x86, 2_000_000).expect("pe32+ emu");
        assert_eq!(pe_res.exit_code, 42, "Windows PE32+ Example 68 mismatch");

        // 4. Freestanding ARM64
        let arm_bin = emit_target_binary(&ir, Target::FreestandingArm64).expect("arm64 emit");
        let arm_ret =
            arm64_emu::execute_freestanding_arm64(&arm_bin, 2_000_000).expect("arm64 emu");
        assert_eq!(arm_ret, 42, "ARM64 Example 68 mismatch");

        // 5. Freestanding RISC-V 64
        let rv_bin = emit_target_binary(&ir, Target::FreestandingRiscv64).expect("rv64 emit");
        let mut rv_cpu = rv64_emu::Rv64Emu::new(&rv_bin, 256 * 1024);
        let rv_ret = rv_cpu.run(2_000_000).expect("rv64 emu");
        assert_eq!(rv_ret, 42, "RISC-V Example 68 mismatch");

        // 6. WebAssembly (Wasm32 in V8 / Node)
        let wasm_bin = emit_target_binary(&ir, Target::Wasm32).expect("wasm32 emit");
        if let Some(out) = run_wasm_in_node(&wasm_bin, "console.log(e.main().toString());") {
            assert_eq!(out.trim(), "42", "Wasm32 Example 68 mismatch");
        }
    }

    #[test]
    fn proves_example69_and_enforces_backend_max_stack_envelope() {
        let src = std::fs::read_to_string(
            workspace_root().join("examples/69_rattle_totality_stack_and_at.apsis"),
        )
        .expect("read example 69");
        let (ast, _) = apsis_core::check_source(&src).expect("check example 69");
        let ir = lower_module(&ast);

        // 1. ApsisVM (all @test functions + main)
        for test_fn in [
            "test_rattle_slice_and_telemetry_at",
            "test_totality_loop_and_stack_envelope",
        ] {
            let mut vm = apsis_ir::vm::Vm::new(&ir, apsis_ir::vm::Timeline::new_live());
            let (tret, _) = vm
                .call_fn(test_fn, vec![])
                .unwrap_or_else(|e| panic!("VM @test {test_fn} failed: {e}"));
            assert_eq!(
                tret,
                apsis_ir::Val::Bool(true),
                "@test {test_fn} returned false"
            );
        }
        let mut vm = apsis_ir::vm::Vm::new(&ir, apsis_ir::vm::Timeline::new_live());
        let (vm_ret, _) = vm.call_fn("main", vec![]).expect("vm run example 69");
        assert_eq!(vm_ret.as_i64(), 42);

        // 2. Linux x86_64 ELF64
        let elf_x86 = emit_target_binary(&ir, Target::LinuxX86_64).expect("x86_64 emit");
        let x86_res = x86_64_emu::run_linux_x86_64_elf(&elf_x86, 2_000_000).expect("x86_64 emu");
        assert_eq!(x86_res.exit_code, 42, "x86_64 Example 69 mismatch");

        // 3. Windows x86_64 PE32+
        let pe_x86 = emit_target_binary(&ir, Target::WindowsX86_64).expect("pe32+ emit");
        let pe_res = x86_64_emu::run_windows_x86_64_pe(&pe_x86, 2_000_000).expect("pe32+ emu");
        assert_eq!(pe_res.exit_code, 42, "Windows PE32+ Example 69 mismatch");

        // 4. Freestanding ARM64
        let arm_bin = emit_target_binary(&ir, Target::FreestandingArm64).expect("arm64 emit");
        let arm_ret =
            arm64_emu::execute_freestanding_arm64(&arm_bin, 2_000_000).expect("arm64 emu");
        assert_eq!(arm_ret, 42, "ARM64 Example 69 mismatch");

        // 5. Freestanding RISC-V 64
        let rv_bin = emit_target_binary(&ir, Target::FreestandingRiscv64).expect("rv64 emit");
        let mut rv_cpu = rv64_emu::Rv64Emu::new(&rv_bin, 256 * 1024);
        let rv_ret = rv_cpu.run(2_000_000).expect("rv64 emu");
        assert_eq!(rv_ret, 42, "RISC-V Example 69 mismatch");

        // 6. WebAssembly (Wasm32 in V8 / Node)
        let wasm_bin = emit_target_binary(&ir, Target::Wasm32).expect("wasm32 emit");
        if let Some(out) = run_wasm_in_node(&wasm_bin, "console.log(e.main().toString());") {
            assert_eq!(out.trim(), "42", "Wasm32 Example 69 mismatch");
        }

        // 7. Backend `@envelope(max_stack: 32_B)` rejects transitive call-graph prologue overflow (`[E0414]`)
        let stack_overflow_src = r#"
            fn heavy_callee(n: i64) -> i64 {
                mut i := 0
                mut a := n
                mut b := n + 1
                while i < 4 {
                    a = a * 3 + b
                    b = b ^ a
                    i += 1
                }
                return a + b
            }

            @envelope(max_stack: 32_B)
            fn tight_caller(x: i64) -> i64 {
                return heavy_callee(x) + heavy_callee(x + 1)
            }

            fn main() -> i64 {
                return tight_caller(5)
            }
        "#;
        let (s_ast, _) = apsis_core::check_source(stack_overflow_src).expect("frontend check ok");
        let s_ir = lower_module(&s_ast);
        for target in [
            Target::LinuxX86_64,
            Target::FreestandingArm64,
            Target::FreestandingRiscv64,
        ] {
            let err = emit_target_binary(&s_ir, target)
                .expect_err("expected backend E0414 max_stack violation");
            assert!(
                err.contains("[E0414]"),
                "expected [E0414] on {target:?}, got: {err}"
            );
        }
    }

    #[test]
    fn proves_example70_across_solana_sbpf_ebpf_evm_zkvm_wasm_contract_and_cpus() {
        let src = std::fs::read_to_string(
            workspace_root().join("examples/70_solana_ebpf_evm_and_chain.apsis"),
        )
        .expect("read example 70");
        let (_, ast, _) = apsis_core::check_file(
            &workspace_root().join("examples/70_solana_ebpf_evm_and_chain.apsis"),
        )
        .expect("check example 70");
        let _ = src;
        let ir = lower_module(&ast);

        // 1. ApsisVM (@test functions + main)
        for test_fn in [
            "test_solana_lamports_conservation_and_amm",
            "test_linux_ebpf_xdp_and_full_suite",
        ] {
            let mut vm = apsis_ir::vm::Vm::new(&ir, apsis_ir::vm::Timeline::new_live());
            let (tret, _) = vm.call_fn(test_fn, vec![]).expect("vm @test");
            assert_eq!(tret, apsis_ir::Val::Bool(true));
        }
        let mut vm = apsis_ir::vm::Vm::new(&ir, apsis_ir::vm::Timeline::new_live());
        let (vm_ret, _) = vm.call_fn("main", vec![]).expect("vm main");
        assert_eq!(vm_ret.as_i64(), 42);

        // 2. Solana sBPF (.so ELF64 `EM_SBPF = 0x0107`)
        let sbpf_so = emit_target_binary(&ir, Target::SolanaSbpf).expect("solana-sbpf emit");
        let sbpf_res =
            bpf::execute_solana_sbpf_elf(&sbpf_so, &[], 1_400_000).expect("solana-sbpf run");
        assert_eq!(sbpf_res.return_code, 42, "Solana sBPF mismatch");
        assert!(
            sbpf_res.max_frame_bytes <= bpf::SOLANA_MAX_FRAME_BYTES,
            "Solana frame exceeded 4096 B"
        );
        assert!(sbpf_res.compute_units > 0 && sbpf_res.compute_units < 50_000);

        // 3. Linux Kernel eBPF (.o relocatable ELF64 `EM_BPF = 247`)
        let ebpf_obj = emit_target_binary(&ir, Target::LinuxEbpf).expect("linux-ebpf emit");
        let ebpf_res =
            bpf::execute_linux_ebpf_obj(&ebpf_obj, &[], 500_000).expect("linux-ebpf run");
        assert_eq!(ebpf_res.return_code, 42, "Linux eBPF mismatch");
        assert!(ebpf_res.max_frame_bytes <= bpf::LINUX_EBPF_MAX_STACK_BYTES);

        // 4. Ethereum EVM (256-bit runtime bytecode + Keccak-256 4-byte ABI selector call)
        let evm_bin = emit_target_binary(&ir, Target::Evm).expect("evm emit");
        let evm_main = evm::execute_evm_bytecode(&evm_bin, &[], 5_000_000).expect("evm main");
        assert_eq!(evm_main.return_code, 42, "EVM main() mismatch");

        let swap_cd = evm::encode_evm_call("quote_amm_swap(int256)", &[500]);
        let evm_swap =
            evm::execute_evm_bytecode(&evm_bin, &swap_cd, 5_000_000).expect("evm ABI call");
        assert_eq!(
            evm_swap.return_code, 474,
            "EVM Keccak-256 selector call mismatch"
        );

        // Unknown 4-byte selector must cleanly `REVERT`
        assert!(
            evm::execute_evm_bytecode(&evm_bin, &[0xDE, 0xAD, 0xBE, 0xEF], 500_000).is_err(),
            "unknown EVM selector must revert"
        );
        let abi_json = evm::emit_evm_abi_json(&ir);
        assert!(abi_json.contains("\"name\":\"quote_amm_swap\""));

        // 5. PolkaVM / SP1 / RISC Zero zkVM (`RV64IM` ELF64)
        let zkvm_elf = emit_target_binary(&ir, Target::ZkvmRiscv64).expect("zkvm-rv64 emit");
        assert_eq!(
            &zkvm_elf[48..52],
            &[0, 0, 0, 0],
            "zkvm-rv64 must clear float ABI flag"
        );
        let mut zk_cpu = rv64_emu::Rv64Emu::from_elf(&zkvm_elf, 256 * 1024).expect("load zkvm");
        assert_eq!(zk_cpu.run(2_000_000).expect("run zkvm"), 42);

        // 6. Soroban / CosmWasm / NEAR (`wasm-contract` with `contractmetav0` custom section)
        let wc_bin = emit_target_binary(&ir, Target::WasmContract).expect("wasm-contract emit");
        assert!(
            wc_bin
                .windows(b"contractmetav0".len())
                .any(|w| w == b"contractmetav0"),
            "missing contractmetav0 section"
        );
        if let Some(out) = run_wasm_in_node(&wc_bin, "console.log(e.main().toString());") {
            assert_eq!(out.trim(), "42", "WasmContract V8 mismatch");
        }

        // 7–10. Native x86_64 ELF64, Windows PE32+, Bare-Metal ARM64, Bare-Metal RV64
        let elf_x86 = emit_target_binary(&ir, Target::LinuxX86_64).expect("x86_64 emit");
        assert_eq!(
            x86_64_emu::run_linux_x86_64_elf(&elf_x86, 2_000_000)
                .unwrap()
                .exit_code,
            42
        );
        let pe_x86 = emit_target_binary(&ir, Target::WindowsX86_64).expect("pe32+ emit");
        assert_eq!(
            x86_64_emu::run_windows_x86_64_pe(&pe_x86, 2_000_000)
                .unwrap()
                .exit_code,
            42
        );
        let arm_bin = emit_target_binary(&ir, Target::FreestandingArm64).expect("arm64 emit");
        assert_eq!(
            arm64_emu::execute_freestanding_arm64(&arm_bin, 2_000_000).unwrap(),
            42
        );
        let rv_bin = emit_target_binary(&ir, Target::FreestandingRiscv64).expect("rv64 emit");
        let mut rv_cpu = rv64_emu::Rv64Emu::new(&rv_bin, 256 * 1024);
        assert_eq!(rv_cpu.run(2_000_000).unwrap(), 42);

        // 11. Floating-point rejection (`[E0433]`) on all 5 deterministic contract/kernel targets
        let float_src = "fn main() -> i64 { x := 1.5 + 2.5\n return f64_to_i64(x) }\n";
        let (f_ast, _) = apsis_core::check_source(float_src).unwrap();
        let f_ir = lower_module(&f_ast);
        for t in [
            Target::SolanaSbpf,
            Target::LinuxEbpf,
            Target::Evm,
            Target::ZkvmRiscv64,
            Target::WasmContract,
        ] {
            let err = emit_target_binary(&f_ir, t).expect_err("expected E0433 float rejection");
            assert!(
                err.contains("[E0433]"),
                "expected [E0433] on {t:?}, got: {err}"
            );
        }

        // 12. Linux Kernel eBPF 512-byte stack ceiling enforcement (`[E0414]`)
        let big_ebpf_src = "fn main() -> i64 {\n a := arena_new(80)\n _0 := arena_push(inout a, 1)\n r := arena_len(a)\n arena_free(take a)\n return r\n}\n";
        let (b_ast, _) = apsis_core::check_source(big_ebpf_src).unwrap();
        let b_ir = lower_module(&b_ast);
        let ebpf_err =
            emit_target_binary(&b_ir, Target::LinuxEbpf).expect_err("expected eBPF 512 B E0414");
        assert!(ebpf_err.contains("[E0414]"), "got: {ebpf_err}");
    }
}
