pub mod arm64;
pub mod elf;
pub mod gpu;
pub mod macho;
pub mod qasm;
pub mod riscv64;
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
        Target::NvidiaPtx => Ok(gpu::emit_nvidia_ptx(module).into_bytes()),
        Target::AppleMetal => Ok(gpu::emit_apple_metal(module).into_bytes()),
        Target::VulkanSpirv => Ok(gpu::emit_vulkan_spirv(module)),
        Target::OpenQasm3 => Ok(qasm::emit_openqasm3(module).into_bytes()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use apsis_core::check_source;
    use apsis_ir::lower_module;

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

        let msl = String::from_utf8(emit_target_binary(&ir, Target::AppleMetal).unwrap()).unwrap();
        assert!(msl.contains("kernel void saxpy_kernel"));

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
