//! Self-contained `macOS arm64` (`aarch64-apple-darwin`) Mach-O executable emitter + ad-hoc signer.
//! Binds `_write` from `libSystem.B.dylib` via `LC_DYLD_CHAINED_FIXUPS` (`__DATA_CONST,__got`)
//! so `print_str` and `print_i64` write directly to `stdout` with zero LLVM, `ld`, or `codesign`.

use crate::arm64::{compile_module_arm64, Arm64Abi};
use crate::sha256::sha256;
use apsis_ir::IrModule;

const PAGE_SIZE_ARM64: usize = 0x4000; // 16 KB VM page alignment on Apple Silicon
const TEXT_OFFSET: usize = 0x800; // Machine code offset inside `__TEXT`

pub fn emit_macos_arm64_macho(module: &IrModule) -> Result<Vec<u8>, String> {
    emit_apple_arm64_macho(module, 1, 0x000E_0000) // PLATFORM_MACOS = 1, macOS 14.0
}

pub fn emit_ios_arm64_macho(module: &IrModule) -> Result<Vec<u8>, String> {
    emit_apple_arm64_macho(module, 2, 0x0011_0000) // PLATFORM_IOS = 2, iOS 17.0
}

fn emit_apple_arm64_macho(module: &IrModule, platform: u32, minos: u32) -> Result<Vec<u8>, String> {
    // First pass determines code size so `__TEXT` scales dynamically across N x 16KB pages
    let probe = compile_module_arm64(
        module,
        Arm64Abi::Macos {
            text_offset: TEXT_OFFSET,
            got_vaddr_off: PAGE_SIZE_ARM64,
        },
    )?;
    let text_vmsz = (TEXT_OFFSET + probe.code.len())
        .max(PAGE_SIZE_ARM64)
        .div_ceil(PAGE_SIZE_ARM64)
        * PAGE_SIZE_ARM64;
    let data_const_off = text_vmsz;
    let linkedit_off = data_const_off + PAGE_SIZE_ARM64;

    let compiled = if data_const_off == PAGE_SIZE_ARM64 {
        probe
    } else {
        compile_module_arm64(
            module,
            Arm64Abi::Macos {
                text_offset: TEXT_OFFSET,
                got_vaddr_off: data_const_off,
            },
        )?
    };
    let Some(&main_off) = compiled.fn_offsets.get("main") else {
        return Err("module has no `main` function for executable entrypoint".to_string());
    };

    let fixups_off = linkedit_off;
    let fixups_size = 96usize;
    let trie_off = fixups_off + fixups_size;
    let trie_size = 0usize;
    let strtab_off = trie_off + 8;
    let strtab_size = 8usize;
    let codesig_off = (strtab_off + strtab_size + 15) & !15;

    let ident = b"apsis.out\0";
    let n_code_slots = codesig_off.div_ceil(4096);
    let cd_header_len = 88usize;
    let hashes_off_in_cd = (cd_header_len + ident.len() + 7) & !7;
    let cd_len = hashes_off_in_cd + n_code_slots * 32;
    let superblob_len = 12 + 8 + cd_len;

    let linkedit_filesz = (codesig_off + superblob_len) - linkedit_off;
    let linkedit_vmsz = linkedit_filesz.div_ceil(PAGE_SIZE_ARM64) * PAGE_SIZE_ARM64;

    let mut cmds = Vec::new();
    let mut ncmds = 0u32;

    // 1. LC_SEGMENT_64 __PAGEZERO
    push_segment_64(&mut cmds, b"__PAGEZERO", 0, 0x1_0000_0000, 0, 0, 0, 0, &[]);
    ncmds += 1;

    // 2. LC_SEGMENT_64 __TEXT + `__text`
    let text_sec = Section64 {
        sectname: *b"__text\0\0\0\0\0\0\0\0\0\0",
        segname: *b"__TEXT\0\0\0\0\0\0\0\0\0\0",
        addr: 0x1_0000_0000 + (TEXT_OFFSET as u64),
        size: compiled.code.len() as u64,
        offset: TEXT_OFFSET as u32,
        align: 2,
        flags: 0x8000_0400,
    };
    push_segment_64(
        &mut cmds,
        b"__TEXT",
        0x1_0000_0000,
        text_vmsz as u64,
        0,
        text_vmsz as u64,
        5,
        5,
        &[text_sec],
    );
    ncmds += 1;

    // 3. LC_SEGMENT_64 __DATA + `__got` (holds 8-byte `_write` pointer fixed up by `dyld` + runtime argc/argv slots)
    let got_sec = Section64 {
        sectname: *b"__got\0\0\0\0\0\0\0\0\0\0\0",
        segname: *b"__DATA\0\0\0\0\0\0\0\0\0\0",
        addr: 0x1_0000_0000 + (data_const_off as u64),
        size: 8,
        offset: data_const_off as u32,
        align: 3,    // 8-byte aligned
        flags: 0x06, // S_NON_LAZY_SYMBOL_POINTERS
    };
    push_segment_64(
        &mut cmds,
        b"__DATA",
        0x1_0000_0000 + (data_const_off as u64),
        PAGE_SIZE_ARM64 as u64,
        data_const_off as u64,
        PAGE_SIZE_ARM64 as u64,
        3, // VM_PROT_READ | VM_PROT_WRITE
        3,
        &[got_sec],
    );
    ncmds += 1;

    // 4. LC_SEGMENT_64 __LINKEDIT
    push_segment_64(
        &mut cmds,
        b"__LINKEDIT",
        0x1_0000_0000 + (linkedit_off as u64),
        linkedit_vmsz as u64,
        linkedit_off as u64,
        linkedit_filesz as u64,
        1,
        1,
        &[],
    );
    ncmds += 1;

    // 5. LC_DYLD_CHAINED_FIXUPS
    push_linkedit_data_cmd(
        &mut cmds,
        0x8000_0034,
        fixups_off as u32,
        fixups_size as u32,
    );
    ncmds += 1;

    // 6. LC_DYLD_EXPORTS_TRIE
    push_linkedit_data_cmd(&mut cmds, 0x8000_0033, trie_off as u32, trie_size as u32);
    ncmds += 1;

    // 7. LC_SYMTAB
    cmds.extend_from_slice(&0x02u32.to_le_bytes());
    cmds.extend_from_slice(&24u32.to_le_bytes());
    cmds.extend_from_slice(&0u32.to_le_bytes());
    cmds.extend_from_slice(&0u32.to_le_bytes());
    cmds.extend_from_slice(&(strtab_off as u32).to_le_bytes());
    cmds.extend_from_slice(&(strtab_size as u32).to_le_bytes());
    ncmds += 1;

    // 8. LC_DYSYMTAB
    cmds.extend_from_slice(&0x0Bu32.to_le_bytes());
    cmds.extend_from_slice(&80u32.to_le_bytes());
    cmds.extend_from_slice(&[0u8; 72]);
    ncmds += 1;

    // 9. LC_LOAD_DYLINKER
    push_str_cmd(&mut cmds, 0x0E, 12, b"/usr/lib/dyld\0", &[]);
    ncmds += 1;

    // 10. LC_BUILD_VERSION (PLATFORM_MACOS = 1, PLATFORM_IOS = 2)
    cmds.extend_from_slice(&0x32u32.to_le_bytes());
    cmds.extend_from_slice(&24u32.to_le_bytes());
    cmds.extend_from_slice(&platform.to_le_bytes());
    cmds.extend_from_slice(&minos.to_le_bytes());
    cmds.extend_from_slice(&minos.to_le_bytes());
    cmds.extend_from_slice(&0u32.to_le_bytes());
    ncmds += 1;

    // 11. LC_MAIN (256 MB main-thread stack ceiling for large zero-heap `~Arena` toolchains)
    let entry_off = (TEXT_OFFSET + main_off) as u64;
    cmds.extend_from_slice(&0x8000_0028u32.to_le_bytes());
    cmds.extend_from_slice(&24u32.to_le_bytes());
    cmds.extend_from_slice(&entry_off.to_le_bytes());
    cmds.extend_from_slice(&0x1000_0000u64.to_le_bytes());
    ncmds += 1;

    // 12. LC_LOAD_DYLIB (`libSystem.B.dylib`, ordinal = 1)
    let mut dylib_extra = Vec::new();
    dylib_extra.extend_from_slice(&2u32.to_le_bytes());
    dylib_extra.extend_from_slice(&0x0548_0000u32.to_le_bytes());
    dylib_extra.extend_from_slice(&0x0001_0000u32.to_le_bytes());
    push_str_cmd(
        &mut cmds,
        0x0C,
        24,
        b"/usr/lib/libSystem.B.dylib\0",
        &dylib_extra,
    );
    ncmds += 1;

    // 13. LC_UUID
    cmds.extend_from_slice(&0x1Bu32.to_le_bytes());
    cmds.extend_from_slice(&24u32.to_le_bytes());
    cmds.extend_from_slice(b"APSIS-SOVEREIGN!");
    ncmds += 1;

    // 14. LC_CODE_SIGNATURE
    push_linkedit_data_cmd(&mut cmds, 0x1D, codesig_off as u32, superblob_len as u32);
    ncmds += 1;

    let mut bin = vec![0u8; codesig_off + superblob_len];

    // Mach-O Header
    bin[0..4].copy_from_slice(&0xFEED_FACFu32.to_le_bytes());
    bin[4..8].copy_from_slice(&0x0100_000Cu32.to_le_bytes());
    bin[8..12].copy_from_slice(&0x0000_0000u32.to_le_bytes());
    bin[12..16].copy_from_slice(&2u32.to_le_bytes());
    bin[16..20].copy_from_slice(&ncmds.to_le_bytes());
    bin[20..24].copy_from_slice(&(cmds.len() as u32).to_le_bytes());
    bin[24..28].copy_from_slice(&0x0020_0085u32.to_le_bytes());

    bin[32..32 + cmds.len()].copy_from_slice(&cmds);
    bin[TEXT_OFFSET..TEXT_OFFSET + compiled.code.len()].copy_from_slice(&compiled.code);

    // `__DATA_CONST,__got[0]`: `dyld_chained_ptr_64_bind` (bit 63 = 1, ordinal = 0, next = 0)
    bin[data_const_off..data_const_off + 8]
        .copy_from_slice(&0x8000_0000_0000_0000u64.to_le_bytes());

    // Populate `dyld_chained_fixups` at `fixups_off`:
    //   +0..28  : dyld_chained_fixups_header
    //   +32..56 : dyld_chained_starts_in_image (seg_count = 4, seg[2] = 24 -> +56)
    //   +56..80 : dyld_chained_starts_in_segment (DYLD_CHAINED_PTR_64_OFFSET = 6, seg_off = 0x4000, page_start[0] = 0)
    //   +80..84 : dyld_chained_import (lib_ordinal = 1, name_offset = 1 -> "_write")
    //   +84..92 : "\0_write\0"
    let fx = &mut bin[fixups_off..fixups_off + fixups_size];
    fx[0..4].copy_from_slice(&0u32.to_le_bytes()); // fixups_version = 0
    fx[4..8].copy_from_slice(&32u32.to_le_bytes()); // starts_offset = 32
    fx[8..12].copy_from_slice(&80u32.to_le_bytes()); // imports_offset = 80
    fx[12..16].copy_from_slice(&84u32.to_le_bytes()); // symbols_offset = 84
    fx[16..20].copy_from_slice(&1u32.to_le_bytes()); // imports_count = 1
    fx[20..24].copy_from_slice(&1u32.to_le_bytes()); // imports_format = DYLD_CHAINED_IMPORT
    fx[24..28].copy_from_slice(&0u32.to_le_bytes()); // symbols_format = 0

    // starts_in_image at +32
    fx[32..36].copy_from_slice(&4u32.to_le_bytes()); // seg_count = 4
    fx[36..40].copy_from_slice(&0u32.to_le_bytes()); // seg 0 (__PAGEZERO)
    fx[40..44].copy_from_slice(&0u32.to_le_bytes()); // seg 1 (__TEXT)
    fx[44..48].copy_from_slice(&24u32.to_le_bytes()); // seg 2 (__DATA_CONST -> 32 + 24 = 56)
    fx[48..52].copy_from_slice(&0u32.to_le_bytes()); // seg 3 (__LINKEDIT)

    // starts_in_segment at +56 (24 bytes)
    fx[56..60].copy_from_slice(&24u32.to_le_bytes()); // size = 24
    fx[60..62].copy_from_slice(&(PAGE_SIZE_ARM64 as u16).to_le_bytes()); // page_size = 0x4000
    fx[62..64].copy_from_slice(&6u16.to_le_bytes()); // pointer_format = DYLD_CHAINED_PTR_64_OFFSET (6)
    fx[64..72].copy_from_slice(&(data_const_off as u64).to_le_bytes()); // segment_offset
    fx[72..76].copy_from_slice(&0u32.to_le_bytes()); // max_valid_pointer = 0
    fx[76..78].copy_from_slice(&1u16.to_le_bytes()); // page_count = 1
    fx[78..80].copy_from_slice(&0u16.to_le_bytes()); // page_start[0] = 0

    // import[0] at +80: lib_ordinal=1 (bits 0..8), weak=0 (bit 8), name_offset=1 (bits 9..32)
    let imp0: u32 = 1 | (1 << 9);
    fx[80..84].copy_from_slice(&imp0.to_le_bytes());
    fx[84..92].copy_from_slice(b"\0_write\0");

    // Ad-hoc SHA-256 CodeSignature SuperBlob
    let mut sig = vec![0u8; superblob_len];
    sig[0..4].copy_from_slice(&0xFADE_0CC0u32.to_be_bytes());
    sig[4..8].copy_from_slice(&(superblob_len as u32).to_be_bytes());
    sig[8..12].copy_from_slice(&1u32.to_be_bytes());
    sig[12..16].copy_from_slice(&0u32.to_be_bytes());
    sig[16..20].copy_from_slice(&20u32.to_be_bytes());

    let cd = &mut sig[20..];
    cd[0..4].copy_from_slice(&0xFADE_0C02u32.to_be_bytes());
    cd[4..8].copy_from_slice(&(cd_len as u32).to_be_bytes());
    cd[8..12].copy_from_slice(&0x0002_0400u32.to_be_bytes());
    cd[12..16].copy_from_slice(&0x0002_0002u32.to_be_bytes());
    cd[16..20].copy_from_slice(&(hashes_off_in_cd as u32).to_be_bytes());
    cd[20..24].copy_from_slice(&(cd_header_len as u32).to_be_bytes());
    cd[24..28].copy_from_slice(&0u32.to_be_bytes());
    cd[28..32].copy_from_slice(&(n_code_slots as u32).to_be_bytes());
    cd[32..36].copy_from_slice(&(codesig_off as u32).to_be_bytes());
    cd[36] = 32;
    cd[37] = 2;
    cd[38] = 0;
    cd[39] = 12;
    cd[64..72].copy_from_slice(&0u64.to_be_bytes());
    cd[72..80].copy_from_slice(&(text_vmsz as u64).to_be_bytes());
    cd[80..88].copy_from_slice(&1u64.to_be_bytes());
    cd[cd_header_len..cd_header_len + ident.len()].copy_from_slice(ident);

    for slot in 0..n_code_slots {
        let p_start = slot * 4096;
        let p_end = ((slot + 1) * 4096).min(codesig_off);
        let digest = sha256(&bin[p_start..p_end]);
        let dst = hashes_off_in_cd + slot * 32;
        cd[dst..dst + 32].copy_from_slice(&digest);
    }

    bin[codesig_off..codesig_off + superblob_len].copy_from_slice(&sig);
    Ok(bin)
}

struct Section64 {
    sectname: [u8; 16],
    segname: [u8; 16],
    addr: u64,
    size: u64,
    offset: u32,
    align: u32,
    flags: u32,
}

#[allow(clippy::too_many_arguments)]
fn push_segment_64(
    out: &mut Vec<u8>,
    name: &[u8],
    vmaddr: u64,
    vmsize: u64,
    fileoff: u64,
    filesize: u64,
    maxprot: u32,
    initprot: u32,
    sections: &[Section64],
) {
    let cmdsize = 72 + (sections.len() as u32) * 80;
    out.extend_from_slice(&0x19u32.to_le_bytes());
    out.extend_from_slice(&cmdsize.to_le_bytes());
    let mut segname = [0u8; 16];
    segname[..name.len()].copy_from_slice(name);
    out.extend_from_slice(&segname);
    out.extend_from_slice(&vmaddr.to_le_bytes());
    out.extend_from_slice(&vmsize.to_le_bytes());
    out.extend_from_slice(&fileoff.to_le_bytes());
    out.extend_from_slice(&filesize.to_le_bytes());
    out.extend_from_slice(&maxprot.to_le_bytes());
    out.extend_from_slice(&initprot.to_le_bytes());
    out.extend_from_slice(&(sections.len() as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());

    for s in sections {
        out.extend_from_slice(&s.sectname);
        out.extend_from_slice(&s.segname);
        out.extend_from_slice(&s.addr.to_le_bytes());
        out.extend_from_slice(&s.size.to_le_bytes());
        out.extend_from_slice(&s.offset.to_le_bytes());
        out.extend_from_slice(&s.align.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&s.flags.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
    }
}

fn push_linkedit_data_cmd(out: &mut Vec<u8>, cmd: u32, dataoff: u32, datasize: u32) {
    out.extend_from_slice(&cmd.to_le_bytes());
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&dataoff.to_le_bytes());
    out.extend_from_slice(&datasize.to_le_bytes());
}

fn push_str_cmd(out: &mut Vec<u8>, cmd: u32, str_offset: u32, s: &[u8], extra_hdr: &[u8]) {
    let raw_len = 8 + 4 + extra_hdr.len() + s.len();
    let padded_len = (raw_len + 7) & !7;
    out.extend_from_slice(&cmd.to_le_bytes());
    out.extend_from_slice(&(padded_len as u32).to_le_bytes());
    out.extend_from_slice(&str_offset.to_le_bytes());
    out.extend_from_slice(extra_hdr);
    out.extend_from_slice(s);
    out.resize(out.len() + (padded_len - raw_len), 0);
}
