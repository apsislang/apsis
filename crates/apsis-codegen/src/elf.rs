//! Self-contained static `ELF64` (`linux-aarch64`) executable linker.
//! Zero `ld` / `lld` dependency — directly emits a runnable static Linux ARM64 binary.

use crate::arm64::{compile_module_arm64, Arm64Abi};
use apsis_ir::IrModule;

pub fn emit_linux_arm64_elf(module: &IrModule) -> Result<Vec<u8>, String> {
    let compiled = compile_module_arm64(module, Arm64Abi::Linux)?;
    let Some(&main_off) = compiled.fn_offsets.get("main") else {
        return Err("module has no `main` function for executable entrypoint".to_string());
    };

    // Prepend a 12-byte `_start` stub that calls `main` and invokes Linux `SYS_exit` (#93):
    //   bl main        (patched offset)
    //   mov x8, #93    (0xD280_0BA8)
    //   svc #0         (0xD400_0001)
    let stub_words = 3usize;
    let bl_delta = ((stub_words * 4 + main_off) / 4) as u32;
    let mut text = Vec::with_capacity(12 + compiled.code.len());
    text.extend_from_slice(&(0x9400_0000 | (bl_delta & 0x03FF_FFFF)).to_le_bytes());
    text.extend_from_slice(&0xD280_0BA8u32.to_le_bytes()); // mov x8, #93
    text.extend_from_slice(&0xD400_0001u32.to_le_bytes()); // svc #0
    text.extend_from_slice(&compiled.code);

    let base_vaddr: u64 = 0x0040_0000;
    let ehdr_size: u64 = 64;
    let phdr_size: u64 = 56;
    let code_offset: u64 = ehdr_size + phdr_size; // 120 bytes
    let entry_vaddr: u64 = base_vaddr + code_offset;
    let total_size: u64 = code_offset + (text.len() as u64);

    let mut elf = Vec::with_capacity(total_size as usize);

    // ELF64 Header (64 bytes)
    elf.extend_from_slice(b"\x7FELF");
    elf.push(2); // EI_CLASS = ELFCLASS64
    elf.push(1); // EI_DATA = ELFDATA2LSB
    elf.push(1); // EI_VERSION = EV_CURRENT
    elf.push(0); // EI_OSABI = SYSV
    elf.extend_from_slice(&[0u8; 8]); // padding
    elf.extend_from_slice(&2u16.to_le_bytes()); // e_type = ET_EXEC
    elf.extend_from_slice(&183u16.to_le_bytes()); // e_machine = EM_AARCH64 (183)
    elf.extend_from_slice(&1u32.to_le_bytes()); // e_version
    elf.extend_from_slice(&entry_vaddr.to_le_bytes()); // e_entry
    elf.extend_from_slice(&ehdr_size.to_le_bytes()); // e_phoff
    elf.extend_from_slice(&0u64.to_le_bytes()); // e_shoff
    elf.extend_from_slice(&0u32.to_le_bytes()); // e_flags
    elf.extend_from_slice(&(ehdr_size as u16).to_le_bytes()); // e_ehsize
    elf.extend_from_slice(&(phdr_size as u16).to_le_bytes()); // e_phentsize
    elf.extend_from_slice(&1u16.to_le_bytes()); // e_phnum = 1
    elf.extend_from_slice(&0u16.to_le_bytes()); // e_shentsize
    elf.extend_from_slice(&0u16.to_le_bytes()); // e_shnum
    elf.extend_from_slice(&0u16.to_le_bytes()); // e_shstrndx

    // Program Header PT_LOAD (56 bytes)
    let needs_rw = module.functions.iter().any(|f| {
        f.calls
            .iter()
            .any(|c| matches!(c.callee.as_str(), "cli_argc" | "cli_arg_arena_u8"))
    });
    let pt_flags: u32 = if needs_rw { 7 } else { 5 }; // PF_R | PF_W | PF_X when saving argc/argv
    elf.extend_from_slice(&1u32.to_le_bytes()); // p_type = PT_LOAD
    elf.extend_from_slice(&pt_flags.to_le_bytes()); // p_flags
    elf.extend_from_slice(&0u64.to_le_bytes()); // p_offset
    elf.extend_from_slice(&base_vaddr.to_le_bytes()); // p_vaddr
    elf.extend_from_slice(&base_vaddr.to_le_bytes()); // p_paddr
    elf.extend_from_slice(&total_size.to_le_bytes()); // p_filesz
    elf.extend_from_slice(&total_size.to_le_bytes()); // p_memsz
    elf.extend_from_slice(&0x10000u64.to_le_bytes()); // p_align = 64KB

    elf.extend_from_slice(&text);
    Ok(elf)
}
