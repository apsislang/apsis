//! Self-contained `macOS arm64` (`aarch64-apple-darwin`) Mach-O executable emitter + ad-hoc signer.
//! Zero LLVM, zero `ld`, zero `codesign` subprocess — writes a directly runnable Apple Silicon binary.

use apsis_ir::IrModule;
use crate::arm64::compile_module_arm64;
use crate::sha256::sha256;

const PAGE_SIZE_ARM64: usize = 0x4000; // 16 KB VM page alignment on Apple Silicon
const TEXT_OFFSET: usize = 0x800;      // Machine code offset inside `__TEXT`

pub fn emit_macos_arm64_macho(module: &IrModule) -> Result<Vec<u8>, String> {
    let compiled = compile_module_arm64(module)?;
    let Some(&main_off) = compiled.fn_offsets.get("main") else {
        return Err("module has no `main` function for executable entrypoint".to_string());
    };
    if TEXT_OFFSET + compiled.code.len() > PAGE_SIZE_ARM64 {
        return Err("Stage-0 single-page `__TEXT` capacity exceeded".to_string());
    }

    // `__LINKEDIT` layout starting at file offset 0x4000:
    //   +0x00..0x20: dyld_chained_fixups_header (28 bytes padded to 32)
    //   +0x20..0x28: empty exports trie (8 bytes)
    //   +0x28..0x30: string table ("\0\0" padded to 8 bytes)
    //   +0x30..    : LC_CODE_SIGNATURE SuperBlob (16-byte aligned)
    let linkedit_off: usize = PAGE_SIZE_ARM64;
    let fixups_off = linkedit_off;
    let fixups_size = 32usize;
    let trie_off = fixups_off + fixups_size;
    let trie_size = 0usize;
    let strtab_off = trie_off + 8;
    let strtab_size = 8usize;
    let codesig_off = (strtab_off + strtab_size + 15) & !15;

    // Pre-compute CodeSignature size for `codesig_off` bytes (= 4 x 4KB pages for 16KB + 48B)
    let ident = b"apsis.out\0";
    let n_code_slots = codesig_off.div_ceil(4096); // 4096B hash pages
    let cd_header_len = 88usize; // version 0x20400 CodeDirectory header
    let hashes_off_in_cd = (cd_header_len + ident.len() + 7) & !7;
    let cd_len = hashes_off_in_cd + n_code_slots * 32;
    let superblob_len = 12 + 8 + cd_len; // SuperBlob hdr (12) + 1 BlobIndex (8) + CodeDirectory

    let linkedit_filesz = (codesig_off + superblob_len) - linkedit_off;
    let linkedit_vmsz = linkedit_filesz.div_ceil(PAGE_SIZE_ARM64) * PAGE_SIZE_ARM64;

    // Build all load commands first so we know exact `sizeofcmds`
    let mut cmds = Vec::new();
    let mut ncmds = 0u32;

    // 1. LC_SEGMENT_64 __PAGEZERO (72 bytes)
    push_segment_64(&mut cmds, b"__PAGEZERO", 0, 0x1_0000_0000, 0, 0, 0, 0, &[]);
    ncmds += 1;

    // 2. LC_SEGMENT_64 __TEXT + section `__text` (72 + 80 = 152 bytes)
    let text_sec = Section64 {
        sectname: *b"__text\0\0\0\0\0\0\0\0\0\0",
        segname: *b"__TEXT\0\0\0\0\0\0\0\0\0\0",
        addr: 0x1_0000_0000 + (TEXT_OFFSET as u64),
        size: compiled.code.len() as u64,
        offset: TEXT_OFFSET as u32,
        align: 2, // 2^2 = 4-byte ARM64 alignment
        flags: 0x8000_0400, // S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS
    };
    push_segment_64(
        &mut cmds,
        b"__TEXT",
        0x1_0000_0000,
        PAGE_SIZE_ARM64 as u64,
        0,
        PAGE_SIZE_ARM64 as u64,
        5, // VM_PROT_READ | VM_PROT_EXECUTE
        5,
        &[text_sec],
    );
    ncmds += 1;

    // 3. LC_SEGMENT_64 __LINKEDIT (72 bytes)
    push_segment_64(
        &mut cmds,
        b"__LINKEDIT",
        0x1_0000_0000 + (PAGE_SIZE_ARM64 as u64),
        linkedit_vmsz as u64,
        linkedit_off as u64,
        linkedit_filesz as u64,
        1, // VM_PROT_READ
        1,
        &[],
    );
    ncmds += 1;

    // 4. LC_DYLD_CHAINED_FIXUPS (0x80000034, 16 bytes)
    push_linkedit_data_cmd(&mut cmds, 0x8000_0034, fixups_off as u32, fixups_size as u32);
    ncmds += 1;

    // 5. LC_DYLD_EXPORTS_TRIE (0x80000033, 16 bytes)
    push_linkedit_data_cmd(&mut cmds, 0x8000_0033, trie_off as u32, trie_size as u32);
    ncmds += 1;

    // 6. LC_SYMTAB (0x02, 24 bytes)
    cmds.extend_from_slice(&0x02u32.to_le_bytes());
    cmds.extend_from_slice(&24u32.to_le_bytes());
    cmds.extend_from_slice(&0u32.to_le_bytes()); // symoff
    cmds.extend_from_slice(&0u32.to_le_bytes()); // nsyms
    cmds.extend_from_slice(&(strtab_off as u32).to_le_bytes());
    cmds.extend_from_slice(&(strtab_size as u32).to_le_bytes());
    ncmds += 1;

    // 7. LC_DYSYMTAB (0x0B, 80 bytes)
    cmds.extend_from_slice(&0x0Bu32.to_le_bytes());
    cmds.extend_from_slice(&80u32.to_le_bytes());
    cmds.extend_from_slice(&[0u8; 72]);
    ncmds += 1;

    // 8. LC_LOAD_DYLINKER (0x0E, "/usr/lib/dyld\0")
    push_str_cmd(&mut cmds, 0x0E, 12, b"/usr/lib/dyld\0", &[]);
    ncmds += 1;

    // 9. LC_BUILD_VERSION (0x32, 24 bytes — macOS 14.0 arm64)
    cmds.extend_from_slice(&0x32u32.to_le_bytes());
    cmds.extend_from_slice(&24u32.to_le_bytes());
    cmds.extend_from_slice(&1u32.to_le_bytes()); // PLATFORM_MACOS
    cmds.extend_from_slice(&0x000E_0000u32.to_le_bytes()); // minos 14.0
    cmds.extend_from_slice(&0x000E_0000u32.to_le_bytes()); // sdk 14.0
    cmds.extend_from_slice(&0u32.to_le_bytes()); // ntools = 0
    ncmds += 1;

    // 10. LC_MAIN (0x80000028, 24 bytes)
    let entry_off = (TEXT_OFFSET + main_off) as u64;
    cmds.extend_from_slice(&0x8000_0028u32.to_le_bytes());
    cmds.extend_from_slice(&24u32.to_le_bytes());
    cmds.extend_from_slice(&entry_off.to_le_bytes());
    cmds.extend_from_slice(&0u64.to_le_bytes()); // default stacksize
    ncmds += 1;

    // 11. LC_LOAD_DYLIB (0x0C, "/usr/lib/libSystem.B.dylib\0")
    let mut dylib_extra = Vec::new();
    dylib_extra.extend_from_slice(&2u32.to_le_bytes()); // timestamp
    dylib_extra.extend_from_slice(&0x0548_0000u32.to_le_bytes()); // current_version
    dylib_extra.extend_from_slice(&0x0001_0000u32.to_le_bytes()); // compatibility_version
    push_str_cmd(
        &mut cmds,
        0x0C,
        24,
        b"/usr/lib/libSystem.B.dylib\0",
        &dylib_extra,
    );
    ncmds += 1;

    // 11b. LC_UUID (0x1B, 24 bytes)
    cmds.extend_from_slice(&0x1Bu32.to_le_bytes());
    cmds.extend_from_slice(&24u32.to_le_bytes());
    cmds.extend_from_slice(b"APSIS-SOVEREIGN!");
    ncmds += 1;

    // 12. LC_CODE_SIGNATURE (0x1D, 16 bytes)
    push_linkedit_data_cmd(&mut cmds, 0x1D, codesig_off as u32, superblob_len as u32);
    ncmds += 1;

    // Assemble full image up to `codesig_off`
    let mut bin = vec![0u8; codesig_off + superblob_len];

    // Mach-O 64-bit Header (32 bytes)
    bin[0..4].copy_from_slice(&0xFEED_FACFu32.to_le_bytes()); // MH_MAGIC_64
    bin[4..8].copy_from_slice(&0x0100_000Cu32.to_le_bytes()); // CPU_TYPE_ARM64
    bin[8..12].copy_from_slice(&0x0000_0000u32.to_le_bytes()); // CPU_SUBTYPE_ARM64_ALL
    bin[12..16].copy_from_slice(&2u32.to_le_bytes()); // MH_EXECUTE
    bin[16..20].copy_from_slice(&ncmds.to_le_bytes());
    bin[20..24].copy_from_slice(&(cmds.len() as u32).to_le_bytes());
    // MH_NOUNDEFS (0x1) | MH_DYLDLINK (0x4) | MH_TWOLEVEL (0x80) | MH_PIE (0x200000)
    bin[24..28].copy_from_slice(&0x0020_0085u32.to_le_bytes());
    bin[28..32].copy_from_slice(&0u32.to_le_bytes()); // reserved

    bin[32..32 + cmds.len()].copy_from_slice(&cmds);
    bin[TEXT_OFFSET..TEXT_OFFSET + compiled.code.len()].copy_from_slice(&compiled.code);

    // Valid `dyld_chained_fixups_header` (28B) + `dyld_chained_starts_in_image { seg_count: 0 }` (4B):
    //   +0: fixups_version = 0
    //   +4: starts_offset  = 28 (points to `seg_count = 0` at +28)
    //   +8: imports_offset = 32
    //  +12: symbols_offset = 32
    //  +16: imports_count  = 0
    //  +20: imports_format = 1 (DYLD_CHAINED_IMPORT)
    //  +24: symbols_format = 0
    //  +28: seg_count      = 0
    bin[fixups_off + 4..fixups_off + 8].copy_from_slice(&28u32.to_le_bytes());
    bin[fixups_off + 8..fixups_off + 12].copy_from_slice(&32u32.to_le_bytes());
    bin[fixups_off + 12..fixups_off + 16].copy_from_slice(&32u32.to_le_bytes());
    bin[fixups_off + 20..fixups_off + 24].copy_from_slice(&1u32.to_le_bytes());

    // Build ad-hoc SHA-256 `CS_SuperBlob` (Big-Endian per Apple CodeSigning ABI!)
    let mut sig = vec![0u8; superblob_len];
    // SuperBlob header
    sig[0..4].copy_from_slice(&0xFADE_0CC0u32.to_be_bytes()); // CSMAGIC_EMBEDDED_SIGNATURE
    sig[4..8].copy_from_slice(&(superblob_len as u32).to_be_bytes());
    sig[8..12].copy_from_slice(&1u32.to_be_bytes()); // count = 1
    // BlobIndex[0]: CSSLOT_CODEDIRECTORY (type=0, offset=20)
    sig[12..16].copy_from_slice(&0u32.to_be_bytes());
    sig[16..20].copy_from_slice(&20u32.to_be_bytes());

    // CodeDirectory at sig[20..]
    let cd = &mut sig[20..];
    cd[0..4].copy_from_slice(&0xFADE_0C02u32.to_be_bytes()); // CSMAGIC_CODEDIRECTORY
    cd[4..8].copy_from_slice(&(cd_len as u32).to_be_bytes());
    cd[8..12].copy_from_slice(&0x0002_0400u32.to_be_bytes()); // version 2.4 (execSeg support)
    cd[12..16].copy_from_slice(&0x0002_0002u32.to_be_bytes()); // CS_ADHOC | CS_LINKER_SIGNED
    cd[16..20].copy_from_slice(&(hashes_off_in_cd as u32).to_be_bytes()); // hashOffset
    cd[20..24].copy_from_slice(&(cd_header_len as u32).to_be_bytes()); // identOffset
    cd[24..28].copy_from_slice(&0u32.to_be_bytes()); // nSpecialSlots
    cd[28..32].copy_from_slice(&(n_code_slots as u32).to_be_bytes()); // nCodeSlots
    cd[32..36].copy_from_slice(&(codesig_off as u32).to_be_bytes()); // codeLimit
    cd[36] = 32; // hashSize = 32 (SHA-256)
    cd[37] = 2;  // hashType = CS_HASHTYPE_SHA256
    cd[38] = 0;  // platform
    cd[39] = 12; // pageSize = log2(4096) = 12
    cd[40..44].copy_from_slice(&0u32.to_be_bytes()); // spare2
    cd[44..48].copy_from_slice(&0u32.to_be_bytes()); // scatterOffset
    cd[48..52].copy_from_slice(&0u32.to_be_bytes()); // teamOffset
    cd[52..56].copy_from_slice(&0u32.to_be_bytes()); // spare3
    cd[56..64].copy_from_slice(&0u64.to_be_bytes()); // codeLimit64
    cd[64..72].copy_from_slice(&0u64.to_be_bytes()); // execSegBase (__TEXT fileoff = 0)
    cd[72..80].copy_from_slice(&(PAGE_SIZE_ARM64 as u64).to_be_bytes()); // execSegLimit
    cd[80..88].copy_from_slice(&1u64.to_be_bytes()); // execSegFlags = CS_EXECSEG_MAIN_BINARY

    cd[cd_header_len..cd_header_len + ident.len()].copy_from_slice(ident);

    // Compute SHA-256 over every 4096-byte page up to `codesig_off`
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
    out.extend_from_slice(&0x19u32.to_le_bytes()); // LC_SEGMENT_64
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
    out.extend_from_slice(&0u32.to_le_bytes()); // flags

    for s in sections {
        out.extend_from_slice(&s.sectname);
        out.extend_from_slice(&s.segname);
        out.extend_from_slice(&s.addr.to_le_bytes());
        out.extend_from_slice(&s.size.to_le_bytes());
        out.extend_from_slice(&s.offset.to_le_bytes());
        out.extend_from_slice(&s.align.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // reloff
        out.extend_from_slice(&0u32.to_le_bytes()); // nreloc
        out.extend_from_slice(&s.flags.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // reserved1
        out.extend_from_slice(&0u32.to_le_bytes()); // reserved2
        out.extend_from_slice(&0u32.to_le_bytes()); // reserved3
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
