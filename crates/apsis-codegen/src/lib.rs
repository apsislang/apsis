pub mod arm64;
pub mod elf;
pub mod gpu;
pub mod macho;
pub mod qasm;
pub mod riscv64;
#[cfg(test)]
mod rv64_emu;
pub mod sha256;
pub mod wasm;
pub mod x86_64;

use apsis_ir::IrModule;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Target {
    MacosArm64,
    LinuxArm64,
    LinuxX86_64,
    LinuxRiscv64,
    FreestandingArm64,
    FreestandingRiscv64,
    Wasm32,
    NvidiaPtx,
    AppleMetal,
    VulkanSpirv,
    OpenQasm3,
}

impl Target {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "macos-arm64" | "aarch64-apple-darwin" | "native" => Some(Self::MacosArm64),
            "linux-arm64" | "aarch64-unknown-linux" | "elf-arm64" => Some(Self::LinuxArm64),
            "linux-x86_64" | "x86_64-unknown-linux" | "elf-x86_64" => Some(Self::LinuxX86_64),
            "linux-riscv64" | "riscv64-unknown-linux" | "elf-riscv64" => Some(Self::LinuxRiscv64),
            "freestanding-arm64" | "aarch64-none" => Some(Self::FreestandingArm64),
            "freestanding-riscv64" | "riscv64-none" => Some(Self::FreestandingRiscv64),
            "wasm32" | "wasm" => Some(Self::Wasm32),
            "ptx" | "cuda" | "nvidia-ptx" => Some(Self::NvidiaPtx),
            "metal" | "msl" | "apple-metal" => Some(Self::AppleMetal),
            "spirv" | "spv" | "vulkan-spirv" => Some(Self::VulkanSpirv),
            "qasm3" | "qasm" | "openqasm" => Some(Self::OpenQasm3),
            _ => None,
        }
    }

    pub fn host_default() -> Self {
        if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            Self::MacosArm64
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
            Self::MacosArm64 | Self::LinuxArm64 | Self::LinuxX86_64 | Self::LinuxRiscv64 => "",
            Self::FreestandingArm64 | Self::FreestandingRiscv64 => "bin",
            Self::Wasm32 => "wasm",
            Self::NvidiaPtx => "ptx",
            Self::AppleMetal => "metal",
            Self::VulkanSpirv => "spv",
            Self::OpenQasm3 => "qasm",
        }
    }

    pub fn is_host_executable(self) -> bool {
        matches!(
            self,
            Self::MacosArm64 | Self::LinuxArm64 | Self::LinuxX86_64 | Self::LinuxRiscv64
        )
    }
}

pub fn emit_target_binary(module: &IrModule, target: Target) -> Result<Vec<u8>, String> {
    match target {
        Target::MacosArm64 => macho::emit_macos_arm64_macho(module),
        Target::LinuxArm64 => elf::emit_linux_arm64_elf(module),
        Target::LinuxX86_64 => x86_64::emit_linux_x86_64_elf(module),
        Target::LinuxRiscv64 => riscv64::emit_linux_riscv64_elf(module),
        Target::FreestandingArm64 => arm64::emit_freestanding_arm64(module),
        Target::FreestandingRiscv64 => riscv64::emit_freestanding_riscv64(module),
        Target::Wasm32 => wasm::emit_wasm_module(module),
        Target::NvidiaPtx => gpu::emit_nvidia_ptx(module).map(String::into_bytes),
        Target::AppleMetal => gpu::emit_apple_metal(module).map(String::into_bytes),
        Target::VulkanSpirv => gpu::emit_vulkan_spirv(module),
        Target::OpenQasm3 => Ok(qasm::emit_openqasm3(module).into_bytes()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use apsis_core::check_source;
    use apsis_ir::lower_module;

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

    /// Executes emitted `.wasm` in Node's V8 engine when `node` is available (skips otherwise).
    fn run_wasm_in_node(wasm: &[u8], js_body: &str) -> Option<String> {
        let probe = std::process::Command::new("node").arg("--version").output().ok()?;
        if !probe.status.success() {
            return None;
        }
        let path = std::env::temp_dir().join(format!("apsis_wasm_test_{}.wasm", std::process::id()));
        std::fs::write(&path, wasm).ok()?;
        let script = format!(
            "const fs=require('fs');WebAssembly.instantiate(fs.readFileSync({:?}),{{}}).then(({{instance}})=>{{const e=instance.exports;{js_body}}}).catch(err=>{{console.log('ERR:'+err.message);}});",
            path.to_string_lossy()
        );
        let out = std::process::Command::new("node").arg("-e").arg(script).output().ok()?;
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
            fn main() -> f64 {
                return grad_sq_loss(3.0, 4.0, 10.0)
            }
        "#;
        let (ast, _) = check_source(src).expect("check ok");
        let ir = lower_module(&ast);
        let wasm = emit_target_binary(&ir, Target::Wasm32).expect("wasm emit");

        let js = "console.log([e.sq_loss(3,4,10), e.grad_sq_loss(3,4,10), e.sum_odd_squares(9n), e.fib(20n), e.main()].join(','));";
        match run_wasm_in_node(&wasm, js) {
            None => eprintln!("skipping Wasm execution test: `node` not on PATH"),
            Some(out) => {
                // 1+9+25+49+81 = 165 ; fib(20) = 6765 ; dL/dw = 2*(12-10)*4 = 16
                assert_eq!(out, "4,16,165,6765,16", "V8 execution mismatch");
            }
        }
    }

    /// Syntax-checks emitted Metal source with clang++ (C++ front end + Metal keyword shim).
    /// Skips when clang++ is unavailable. Catches undefined values, call ordering & type errors.
    #[test]
    fn metal_output_passes_clang_syntax_check_with_calls_into_autodiff() {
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

        // Callees must be defined before the kernel uses them.
        let k_pos = msl.find("kernel void spring_force_kernel").unwrap();
        assert!(msl.find("grad_energy_term(").unwrap() < k_pos);
        assert!(msl.find("inline float scale(").unwrap() < k_pos);

        let shim = "#define kernel\n#define device\ntypedef unsigned int uint;\nnamespace metal {}\n";
        let body = msl.replace("#include <metal_stdlib>", "");
        let path = std::env::temp_dir().join(format!("apsis_msl_{}.cpp", std::process::id()));
        std::fs::write(&path, format!("{shim}{body}")).unwrap();
        let out = std::process::Command::new("clang++")
            .args(["-fsyntax-only", "-std=c++17", "-Wno-unknown-attributes", "-Werror"])
            .arg(&path)
            .output();
        let _ = std::fs::remove_file(&path);
        match out {
            Err(_) => eprintln!("skipping Metal syntax check: clang++ not available"),
            Ok(o) => assert!(
                o.status.success(),
                "generated Metal failed syntax check:\n{}\n---\n{msl}",
                String::from_utf8_lossy(&o.stderr)
            ),
        }

        // The same module must also lower to PTX and SPIR-V without errors.
        let ptx = gpu::emit_nvidia_ptx(&ir).expect("ptx emit");
        assert!(ptx.contains("call.uni"), "PTX must contain real calls: {ptx}");
        assert!(ptx.find(".func (.param .f64 scale_ret) scale(").unwrap() < ptx.find(".visible .entry").unwrap());
        let spv = gpu::emit_vulkan_spirv(&ir).expect("spirv emit");
        assert_eq!(spv.len() % 4, 0);
    }

    #[test]
    fn gpu_backends_reject_unsupported_control_flow_clearly() {
        let src = r#"
            @shader
            fn branchy(x: f64) -> f64 {
                if x > 0.0 { return x } else { return 0.0 - x }
            }
        "#;
        let (ast, _) = check_source(src).expect("check ok");
        let ir = lower_module(&ast);
        let err = gpu::emit_apple_metal(&ir).unwrap_err();
        assert!(err.contains("control flow"), "got: {err}");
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
        assert!(ptx.contains("st.global.f64"), "kernel must write its result: {ptx}");

        let msl = String::from_utf8(emit_target_binary(&ir, Target::AppleMetal).unwrap()).unwrap();
        assert!(msl.contains("kernel void saxpy_kernel") && msl.contains("out[tid] ="));
        assert!(!msl.contains(" main("), "host `main` must not be emitted to GPU");

        let spv = emit_target_binary(&ir, Target::VulkanSpirv).unwrap();
        assert_eq!(u32::from_le_bytes([spv[0], spv[1], spv[2], spv[3]]), 0x0723_0203);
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
}
