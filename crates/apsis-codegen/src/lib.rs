pub mod arm64;
pub mod elf;
pub mod macho;
pub mod sha256;
pub mod wasm;

use apsis_ir::IrModule;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Target {
    MacosArm64,
    LinuxArm64,
    Wasm32,
}

impl Target {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "macos-arm64" | "aarch64-apple-darwin" | "native" => Some(Self::MacosArm64),
            "linux-arm64" | "aarch64-unknown-linux" | "elf-arm64" => Some(Self::LinuxArm64),
            "wasm32" | "wasm" => Some(Self::Wasm32),
            _ => None,
        }
    }

    pub fn host_default() -> Self {
        if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            Self::MacosArm64
        } else if cfg!(all(target_os = "linux", target_arch = "aarch64")) {
            Self::LinuxArm64
        } else {
            Self::Wasm32
        }
    }
}

pub fn emit_target_binary(module: &IrModule, target: Target) -> Result<Vec<u8>, String> {
    match target {
        Target::MacosArm64 => macho::emit_macos_arm64_macho(module),
        Target::LinuxArm64 => elf::emit_linux_arm64_elf(module),
        Target::Wasm32 => wasm::emit_wasm_module(module),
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
    fn emits_valid_wasm32_and_linux_elf64_binaries() {
        let src = r#"
            fn fib(n: i64) -> i64 {
                if n <= 1 {
                    return n
                } else {
                    return fib(n - 1) + fib(n - 2)
                }
            }
            fn main() -> i64 {
                return fib(10)
            }
        "#;
        let (ast, _) = check_source(src).expect("check ok");
        let ir = lower_module(&ast);

        let wasm_bytes = emit_target_binary(&ir, Target::Wasm32).expect("wasm emit ok");
        assert_eq!(&wasm_bytes[0..8], b"\0asm\x01\x00\x00\x00");

        let elf_bytes = emit_target_binary(&ir, Target::LinuxArm64).expect("elf emit ok");
        assert_eq!(&elf_bytes[0..4], b"\x7FELF");
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn executes_zero_llvm_native_macos_arm64_binary_on_silicon() {
        use std::os::unix::fs::PermissionsExt;

        let src = r#"
            fn fib(n: i64) -> i64 {
                if n <= 1 {
                    return n
                } else {
                    return fib(n - 1) + fib(n - 2)
                }
            }
            fn main() -> i64 {
                // fib(10) = 55 — verify OS process exit status == 55!
                return fib(10)
            }
        "#;
        let (ast, _) = check_source(src).expect("check ok");
        let ir = lower_module(&ast);
        let macho = emit_target_binary(&ir, Target::MacosArm64).expect("macho emit ok");

        let bin_path = std::env::temp_dir().join("apsis_zero_llvm_fib_test");
        std::fs::write(&bin_path, &macho).expect("write binary");
        std::fs::set_permissions(&bin_path, std::fs::Permissions::from_mode(0o755))
            .expect("chmod +x");

        let status = std::process::Command::new(&bin_path)
            .status()
            .expect("spawn native arm64 binary");
        let _ = std::fs::remove_file(&bin_path);

        assert_eq!(status.code(), Some(55), "native arm64 binary exit status mismatch!");
    }
}
