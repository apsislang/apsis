//! Apsis single-section Windows PE32+ console images.
pub(crate) const AMD64: u16 = 0x8664;
pub(crate) const ARM64: u16 = 0xaa64;

pub(crate) fn emit(text: &[u8], machine: u16) -> Vec<u8> {
    let file_align: u32 = 0x200;
    let sect_align: u32 = 0x1000;
    let raw_code_size = ((text.len() as u32).div_ceil(file_align)).max(1) * file_align;
    let virt_code_size = text.len() as u32;
    let image_size = sect_align + ((virt_code_size.div_ceil(sect_align)).max(1) * sect_align);

    let mut pe = vec![0u8; (file_align + raw_code_size) as usize];
    // 1. DOS Header ("MZ" + e_lfanew = 0x80)
    pe[0] = b'M';
    pe[1] = b'Z';
    pe[0x3C..0x40].copy_from_slice(&0x80u32.to_le_bytes());

    // 2. PE Signature + COFF File Header at 0x80
    let mut off = 0x80usize;
    pe[off..off + 4].copy_from_slice(b"PE\0\0");
    off += 4;
    pe[off..off + 2].copy_from_slice(&machine.to_le_bytes());
    pe[off + 2..off + 4].copy_from_slice(&1u16.to_le_bytes()); // NumberOfSections = 1
    pe[off + 16..off + 18].copy_from_slice(&240u16.to_le_bytes()); // SizeOfOptionalHeader (PE32+)
    pe[off + 18..off + 20].copy_from_slice(&0x0022u16.to_le_bytes()); // EXECUTABLE_IMAGE | LARGE_ADDRESS_AWARE
    off += 20;

    // 3. PE32+ Optional Header (240 bytes)
    pe[off..off + 2].copy_from_slice(&0x020Bu16.to_le_bytes()); // Magic = PE32+
    pe[off + 4..off + 8].copy_from_slice(&raw_code_size.to_le_bytes()); // SizeOfCode
    pe[off + 16..off + 20].copy_from_slice(&sect_align.to_le_bytes()); // AddressOfEntryPoint = 0x1000
    pe[off + 20..off + 24].copy_from_slice(&sect_align.to_le_bytes()); // BaseOfCode = 0x1000
    pe[off + 24..off + 32].copy_from_slice(&0x0000_0001_4000_0000u64.to_le_bytes()); // ImageBase
    pe[off + 32..off + 36].copy_from_slice(&sect_align.to_le_bytes()); // SectionAlignment
    pe[off + 36..off + 40].copy_from_slice(&file_align.to_le_bytes()); // FileAlignment
    pe[off + 40..off + 42].copy_from_slice(&6u16.to_le_bytes()); // MajorOperatingSystemVersion
    pe[off + 48..off + 50].copy_from_slice(&6u16.to_le_bytes()); // MajorSubsystemVersion
    pe[off + 56..off + 60].copy_from_slice(&image_size.to_le_bytes()); // SizeOfImage
    pe[off + 60..off + 64].copy_from_slice(&file_align.to_le_bytes()); // SizeOfHeaders
    pe[off + 68..off + 70].copy_from_slice(&3u16.to_le_bytes()); // Subsystem = IMAGE_SUBSYSTEM_WINDOWS_CUI
    if machine == ARM64 {
        // The ARM64 image is position independent and contains no absolute addresses.
        pe[off + 70..off + 72].copy_from_slice(&0x0160u16.to_le_bytes()); // NX, DYNAMIC_BASE, HIGH_ENTROPY_VA
    }
    pe[off + 72..off + 80].copy_from_slice(&0x10_0000u64.to_le_bytes()); // SizeOfStackReserve (1 MB)
                                                                         // ARM64 can allocate a large stack frame in one instruction without probing pages.
    let commit = if machine == ARM64 {
        0x10_0000u64
    } else {
        0x1000
    };
    pe[off + 80..off + 88].copy_from_slice(&commit.to_le_bytes()); // SizeOfStackCommit
    pe[off + 88..off + 96].copy_from_slice(&0x10_0000u64.to_le_bytes()); // SizeOfHeapReserve
    pe[off + 96..off + 104].copy_from_slice(&0x1000u64.to_le_bytes()); // SizeOfHeapCommit
    pe[off + 108..off + 112].copy_from_slice(&16u32.to_le_bytes()); // NumberOfRvaAndSizes = 16
    off += 240;

    // 4. `.text` Section Header (40 bytes)
    pe[off..off + 8].copy_from_slice(b".text\0\0\0");
    pe[off + 8..off + 12].copy_from_slice(&virt_code_size.to_le_bytes()); // VirtualSize
    pe[off + 12..off + 16].copy_from_slice(&sect_align.to_le_bytes()); // VirtualAddress = 0x1000
    pe[off + 16..off + 20].copy_from_slice(&raw_code_size.to_le_bytes()); // SizeOfRawData
    pe[off + 20..off + 24].copy_from_slice(&file_align.to_le_bytes()); // PointerToRawData = 0x200
    pe[off + 36..off + 40].copy_from_slice(&0x6000_0020u32.to_le_bytes()); // CODE | EXECUTE | READ

    // 5. Copy `.text` machine code at file offset 0x200
    pe[file_align as usize..file_align as usize + text.len()].copy_from_slice(text);
    pe
}

/// Return the loaded text, its virtual address and the entry offset within it.
pub(crate) fn load(pe: &[u8], expected: u16) -> Result<(&[u8], u64, usize), String> {
    if pe.len() < 0x200 || &pe[0..2] != b"MZ" {
        return Err("invalid PE32+ DOS header".into());
    }
    let pe_off = u32::from_le_bytes(pe[0x3C..0x40].try_into().unwrap()) as usize;
    if pe_off > pe.len() - (24 + 240 + 40) || &pe[pe_off..pe_off + 4] != b"PE\0\0" {
        return Err("invalid PE signature".into());
    }
    let machine = u16::from_le_bytes([pe[pe_off + 4], pe[pe_off + 5]]);
    if machine != expected {
        return Err(format!(
            "expected machine 0x{expected:04X}, got 0x{machine:04X}"
        ));
    }
    let opt = pe_off + 24;
    let magic = u16::from_le_bytes([pe[opt], pe[opt + 1]]);
    if magic != 0x020B {
        return Err(format!("expected PE32+ magic (0x020B), got 0x{magic:04X}"));
    }
    let entry_rva = u32::from_le_bytes(pe[opt + 16..opt + 20].try_into().unwrap()) as u64;
    let image_base = u64::from_le_bytes(pe[opt + 24..opt + 32].try_into().unwrap());
    let sect = opt + 240;
    let virt_addr = u32::from_le_bytes(pe[sect + 12..sect + 16].try_into().unwrap()) as u64;
    let raw_size = u32::from_le_bytes(pe[sect + 16..sect + 20].try_into().unwrap()) as usize;
    let raw_ptr = u32::from_le_bytes(pe[sect + 20..sect + 24].try_into().unwrap()) as usize;
    if raw_ptr
        .checked_add(raw_size)
        .is_none_or(|end| end > pe.len())
    {
        return Err("PE32+ .text section out of bounds".into());
    }
    let entry = entry_rva
        .checked_sub(virt_addr)
        .filter(|&off| off < raw_size as u64)
        .ok_or("PE32+ entry outside .text")?;
    let base = image_base
        .checked_add(virt_addr)
        .filter(|addr| addr.checked_add(raw_size as u64).is_some())
        .ok_or("invalid PE32+ image base")?;
    Ok((&pe[raw_ptr..raw_ptr + raw_size], base, entry as usize))
}
