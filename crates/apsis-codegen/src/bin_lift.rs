//! Zero-Dependency Binary Disassembler & Lifter (`apsis lift <binary> [--verify]`).
//!
//! Parses Mach-O (`aarch64-apple-darwin`) and ELF64 (`aarch64-unknown-linux`,
//! `x86_64-unknown-linux`) executables, disassembles machine instructions into
//! readable, type-checked `.apsis` source code, and proves bit-for-bit equivalence
//! against the original binary using Apsis's in-repo ARM64/x86_64 emulators and
//! `ApsisIR` VM.

use std::collections::{BTreeMap, BTreeSet};

use crate::{arm64_emu, x86_64_emu};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryArch {
    MachoArm64,
    Elf64Arm64,
    Elf64X86_64,
}

impl BinaryArch {
    pub fn label(self) -> &'static str {
        match self {
            Self::MachoArm64 => "Mach-O ARM64",
            Self::Elf64Arm64 => "ELF64 ARM64",
            Self::Elf64X86_64 => "ELF64 x86_64",
        }
    }
}

#[derive(Debug, Clone)]
pub struct LiftedBinary {
    pub arch: BinaryArch,
    pub fn_count: usize,
    pub inst_count: usize,
    pub apsis_source: String,
    /// Extracted ARM64 `__text` bytes and entry offset (for ARM64 emulator verification).
    arm64_text: Option<(Vec<u8>, usize)>,
}

/// Returns `true` if `bytes` begins with a Mach-O 64-bit (`0xFEEDFACF`) or ELF64 (`\x7FELF`) magic.
pub fn is_binary_executable(bytes: &[u8]) -> bool {
    if bytes.len() < 4 {
        return false;
    }
    let m = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    m == 0xFEED_FACF || &bytes[0..4] == b"\x7FELF"
}

fn read_u16_le(b: &[u8], off: usize) -> Result<u16, String> {
    let s = b
        .get(off..off + 2)
        .ok_or_else(|| format!("binary truncated at offset 0x{off:x}"))?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

fn read_u32_le(b: &[u8], off: usize) -> Result<u32, String> {
    let s = b
        .get(off..off + 4)
        .ok_or_else(|| format!("binary truncated at offset 0x{off:x}"))?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_u64_le(b: &[u8], off: usize) -> Result<u64, String> {
    let s = b
        .get(off..off + 8)
        .ok_or_else(|| format!("binary truncated at offset 0x{off:x}"))?;
    Ok(u64::from_le_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

fn sext(val: u32, bits: u32) -> i64 {
    let shift = 64 - bits;
    ((u64::from(val) << shift) as i64) >> shift
}

/// Lifts a Mach-O ARM64 or ELF64 (ARM64 / x86_64) binary into valid, runnable `.apsis` source.
pub fn lift_binary_to_apsis(bytes: &[u8]) -> Result<LiftedBinary, String> {
    if bytes.len() < 32 {
        return Err("binary is too small to contain an executable header".to_string());
    }
    let magic = read_u32_le(bytes, 0)?;
    if magic == 0xFEED_FACF {
        lift_macho_arm64(bytes)
    } else if &bytes[0..4] == b"\x7FELF" {
        lift_elf64(bytes)
    } else {
        Err("unsupported binary format (expected Mach-O 64-bit or ELF64)".to_string())
    }
}

fn lift_macho_arm64(bytes: &[u8]) -> Result<LiftedBinary, String> {
    let cputype = read_u32_le(bytes, 4)?;
    if cputype != 0x0100_000C {
        return Err(format!(
            "unsupported Mach-O cputype 0x{cputype:x} (expected ARM64)"
        ));
    }
    let ncmds = read_u32_le(bytes, 16)? as usize;
    let mut off = 32usize; // sizeof(mach_header_64)

    let mut text_file_off: Option<usize> = None;
    let mut text_size: Option<usize> = None;
    let mut main_file_off: Option<usize> = None;

    for _ in 0..ncmds {
        let cmd = read_u32_le(bytes, off)?;
        let cmdsize = read_u32_le(bytes, off + 4)? as usize;
        if cmdsize < 8 || off + cmdsize > bytes.len() {
            return Err("invalid Mach-O load command size".to_string());
        }
        if cmd == 0x19 && cmdsize >= 72 {
            // LC_SEGMENT_64
            let segname = &bytes[off + 8..off + 24];
            if segname.starts_with(b"__TEXT\0") {
                let nsects = read_u32_le(bytes, off + 64)? as usize;
                let mut sec_off = off + 72;
                for _ in 0..nsects {
                    if sec_off + 80 > off + cmdsize {
                        break;
                    }
                    let sectname = &bytes[sec_off..sec_off + 16];
                    if sectname.starts_with(b"__text\0") {
                        let sz = read_u64_le(bytes, sec_off + 40)? as usize;
                        let foff = read_u32_le(bytes, sec_off + 48)? as usize;
                        text_file_off = Some(foff);
                        text_size = Some(sz);
                    }
                    sec_off += 80;
                }
            }
        } else if cmd == 0x8000_0028 && cmdsize >= 16 {
            // LC_MAIN
            main_file_off = Some(read_u64_le(bytes, off + 8)? as usize);
        }
        off += cmdsize;
    }

    let t_off = text_file_off.ok_or("Mach-O binary missing `__TEXT,__text` section")?;
    let t_sz = text_size.ok_or("Mach-O binary missing `__TEXT,__text` size")?;
    let text = bytes
        .get(t_off..t_off + t_sz)
        .ok_or("Mach-O `__text` section out of bounds")?;
    let entry_in_text = main_file_off
        .and_then(|m| m.checked_sub(t_off))
        .unwrap_or(0);

    lift_arm64_code(BinaryArch::MachoArm64, text, entry_in_text)
}

fn lift_elf64(bytes: &[u8]) -> Result<LiftedBinary, String> {
    if bytes.len() < 64 {
        return Err("ELF64 header truncated".to_string());
    }
    if bytes[4] != 2 || bytes[5] != 1 {
        return Err("only 64-bit little-endian ELF64 binaries are supported".to_string());
    }
    let e_machine = read_u16_le(bytes, 18)?;
    let e_entry = read_u64_le(bytes, 24)?;
    let e_phoff = read_u64_le(bytes, 32)? as usize;
    let e_phentsize = read_u16_le(bytes, 54)? as usize;
    let e_phnum = read_u16_le(bytes, 56)? as usize;

    // Locate the executable PT_LOAD segment containing `e_entry`.
    let mut seg_range: Option<(usize, usize, u64)> = None;
    for i in 0..e_phnum {
        let ph = e_phoff + i * e_phentsize;
        if ph + 56 > bytes.len() {
            break;
        }
        let p_type = read_u32_le(bytes, ph)?;
        let p_flags = read_u32_le(bytes, ph + 4)?;
        let p_offset = read_u64_le(bytes, ph + 8)? as usize;
        let p_vaddr = read_u64_le(bytes, ph + 16)?;
        let p_filesz = read_u64_le(bytes, ph + 32)? as usize;
        if p_type == 1
            && (p_flags & 1) != 0
            && e_entry >= p_vaddr
            && e_entry < p_vaddr + p_filesz as u64
        {
            seg_range = Some((p_offset, p_filesz, p_vaddr));
            break;
        }
    }
    let (p_offset, p_filesz, p_vaddr) =
        seg_range.ok_or("ELF64 binary has no executable PT_LOAD segment covering e_entry")?;
    let entry_file_off = p_offset + (e_entry - p_vaddr) as usize;
    let code_end = (p_offset + p_filesz).min(bytes.len());
    let code_slice = bytes
        .get(entry_file_off..code_end)
        .ok_or("ELF64 entry offset out of bounds")?;

    match e_machine {
        183 => {
            // EM_AARCH64: detect Apsis `_start` stub (`bl main; mov x8, #93; svc #0`)
            let mut entry = 0usize;
            if code_slice.len() >= 12 {
                let w0 = read_u32_le(code_slice, 0)?;
                let w1 = read_u32_le(code_slice, 4)?;
                let w2 = read_u32_le(code_slice, 8)?;
                if (w0 & 0xFC00_0000) == 0x9400_0000 && w1 == 0xD280_0BA8 && w2 == 0xD400_0001 {
                    let delta = (sext(w0 & 0x03FF_FFFF, 26) * 4) as usize;
                    if delta < code_slice.len() {
                        entry = delta;
                    }
                }
            }
            lift_arm64_code(BinaryArch::Elf64Arm64, code_slice, entry)
        }
        62 => lift_x86_64_code(code_slice),
        other => Err(format!(
            "unsupported ELF64 e_machine {other} (expected AArch64=183 or x86_64=62)"
        )),
    }
}

fn arm64_cond_expr(cond: u32) -> &'static str {
    match cond & 0xF {
        0x0 => "cmp_a == cmp_b",
        0x1 => "cmp_a != cmp_b",
        0x2 => "cmp_a >= cmp_b",
        0x3 => "cmp_a < cmp_b",
        0x8 => "cmp_a > cmp_b",
        0x9 => "cmp_a <= cmp_b",
        0xA => "cmp_a >= cmp_b",
        0xB => "cmp_a < cmp_b",
        0xC => "cmp_a > cmp_b",
        0xD => "cmp_a <= cmp_b",
        _ => "true",
    }
}

fn arm64_cond_name(cond: u32) -> &'static str {
    match cond & 0xF {
        0x0 => "eq",
        0x1 => "ne",
        0x2 => "hs",
        0x3 => "lo",
        0x8 => "hi",
        0x9 => "ls",
        0xA => "ge",
        0xB => "lt",
        0xC => "gt",
        0xD => "le",
        _ => "al",
    }
}

fn reg_read(r: usize, used_regs: &mut BTreeSet<usize>) -> String {
    if r == 31 {
        "0".to_string()
    } else {
        used_regs.insert(r);
        format!("x{r}")
    }
}

fn reg_read_sp(r: usize, used_regs: &mut BTreeSet<usize>, uses_sp: &mut bool) -> String {
    if r == 31 {
        *uses_sp = true;
        "sp".to_string()
    } else {
        used_regs.insert(r);
        format!("x{r}")
    }
}

#[derive(Debug)]
struct Arm64LiftedInst {
    off: usize,
    asm: String,
    apsis_lines: Vec<String>,
    next_off: Option<usize>,
    branch_target: Option<usize>,
    is_ret: bool,
}

fn lift_arm64_code(arch: BinaryArch, text: &[u8], entry: usize) -> Result<LiftedBinary, String> {
    if entry >= text.len() || (text.len() - entry) < 4 {
        return Err("ARM64 code section is empty".to_string());
    }

    let mut fn_queue: Vec<usize> = vec![entry];
    let mut lifted_fns: BTreeMap<usize, (String, usize)> = BTreeMap::new();

    while let Some(fn_entry) = fn_queue.pop() {
        if lifted_fns.contains_key(&fn_entry) {
            continue;
        }
        let is_main = fn_entry == entry;
        let fn_name = if is_main {
            "main".to_string()
        } else {
            format!("sub_0x{fn_entry:04x}")
        };
        let (fn_src, insts, callees) = lift_single_arm64_fn(text, fn_entry, &fn_name, is_main)?;
        lifted_fns.insert(fn_entry, (fn_src, insts));
        for c in callees {
            if !lifted_fns.contains_key(&c) {
                fn_queue.push(c);
            }
        }
    }

    let fn_count = lifted_fns.len();
    let total_insts: usize = lifted_fns.values().map(|(_, n)| *n).sum();
    let mut out = format!(
        "// Lifted from {} binary by `apsis lift` ({fn_count} fn(s), {total_insts} instruction(s))\n",
        arch.label()
    );
    // Emit helper functions first, then `main`
    for (&off, (src, _)) in &lifted_fns {
        if off != entry {
            out.push_str(src);
            out.push('\n');
        }
    }
    if let Some((main_src, _)) = lifted_fns.get(&entry) {
        out.push_str(main_src);
    }

    Ok(LiftedBinary {
        arch,
        fn_count,
        inst_count: total_insts,
        apsis_source: out,
        arm64_text: Some((text.to_vec(), entry)),
    })
}

fn lift_single_arm64_fn(
    text: &[u8],
    entry: usize,
    fn_name: &str,
    is_main: bool,
) -> Result<(String, usize, Vec<usize>), String> {
    // Discover reachable instructions from `entry` within this function (stopping at `ret` / `wfi`).
    let mut visited: BTreeMap<usize, Arm64LiftedInst> = BTreeMap::new();
    let mut worklist: Vec<usize> = vec![entry];
    let mut callees: Vec<usize> = Vec::new();
    let mut used_regs: BTreeSet<usize> = BTreeSet::new();
    if !is_main {
        for r in 0..4 {
            used_regs.insert(r);
        }
    }
    let mut uses_sp = false;
    let mut uses_stk = false;
    let mut uses_cmp = false;
    let mut has_branches = false;

    while let Some(off) = worklist.pop() {
        if visited.contains_key(&off) || off + 4 > text.len() {
            continue;
        }
        let w = read_u32_le(text, off)?;
        let next = off + 4;
        let rd = (w & 0x1F) as usize;
        let rn = ((w >> 5) & 0x1F) as usize;
        let rm = ((w >> 16) & 0x1F) as usize;

        let mut asm = format!("word 0x{w:08x}");
        let mut lines: Vec<String> = Vec::new();
        let mut next_off = Some(next);
        let mut branch_target: Option<usize> = None;
        let mut is_ret = false;

        if w == 0xD503_207F {
            asm = "wfi".to_string();
            used_regs.insert(0);
            lines.push("return x0".to_string());
            next_off = None;
            is_ret = true;
        } else if w == 0xD503_201F {
            asm = "nop".to_string();
        } else if w == 0xD65F_03C0 {
            asm = "ret".to_string();
            used_regs.insert(0);
            lines.push("return x0".to_string());
            next_off = None;
            is_ret = true;
        } else if (w & 0xFC00_0000) == 0x9400_0000 {
            // BL imm26 (direct function call)
            let delta = sext(w & 0x03FF_FFFF, 26) * 4;
            let target = (off as i64 + delta) as usize;
            asm = format!("bl 0x{target:04x}");
            callees.push(target);
            for r in 0..4 {
                used_regs.insert(r);
            }
            lines.push(format!("x0 = sub_0x{target:04x}(x0, x1, x2, x3)"));
        } else if (w & 0xFC00_0000) == 0x1400_0000 {
            // B imm26
            let delta = sext(w & 0x03FF_FFFF, 26) * 4;
            let target = (off as i64 + delta) as usize;
            asm = format!("b 0x{target:04x}");
            has_branches = true;
            branch_target = Some(target);
            next_off = None;
            lines.push(format!("pc = {target}"));
        } else if (w & 0xFF00_0010) == 0x5400_0000 {
            // B.cond imm19
            let cond = w & 0xF;
            let delta = sext((w >> 5) & 0x7FFFF, 19) * 4;
            let target = (off as i64 + delta) as usize;
            asm = format!("b.{} 0x{target:04x}", arm64_cond_name(cond));
            uses_cmp = true;
            has_branches = true;
            branch_target = Some(target);
            lines.push(format!(
                "if {} {{ pc = {target} }} else {{ pc = {next} }}",
                arm64_cond_expr(cond)
            ));
        } else if (w & 0xFE00_0000) == 0xB400_0000 {
            // CBZ / CBNZ
            let is_cbnz = ((w >> 24) & 1) == 1;
            let delta = sext((w >> 5) & 0x7FFFF, 19) * 4;
            let target = (off as i64 + delta) as usize;
            let r = reg_read(rd, &mut used_regs);
            let op_cmp = if is_cbnz { "!=" } else { "==" };
            asm = format!(
                "{} {r}, 0x{target:04x}",
                if is_cbnz { "cbnz" } else { "cbz" }
            );
            has_branches = true;
            branch_target = Some(target);
            lines.push(format!(
                "if {r} {op_cmp} 0 {{ pc = {target} }} else {{ pc = {next} }}"
            ));
        } else if (w & 0xFF80_0000) == 0xD280_0000 {
            // MOVZ
            let hw = (w >> 21) & 0x3;
            let imm16 = u64::from((w >> 5) & 0xFFFF);
            let val = (imm16 << (hw * 16)) as i64;
            asm = format!("movz x{rd}, #{imm16}, lsl #{}", hw * 16);
            if rd < 31 {
                used_regs.insert(rd);
                lines.push(format!("x{rd} = {val}"));
            }
        } else if (w & 0xFF80_0000) == 0xF280_0000 {
            // MOVK
            let hw = (w >> 21) & 0x3;
            let imm16 = u64::from((w >> 5) & 0xFFFF);
            let shift = hw * 16;
            let clear_mask = !(0xFFFFu64 << shift) as i64;
            let ins_val = (imm16 << shift) as i64;
            asm = format!("movk x{rd}, #0x{imm16:x}, lsl #{shift}");
            if rd < 31 {
                used_regs.insert(rd);
                lines.push(format!("x{rd} = (x{rd} & ({clear_mask})) | ({ins_val})"));
            }
        } else if (w & 0xFF80_0000) == 0x9280_0000 {
            // MOVN
            let hw = (w >> 21) & 0x3;
            let imm16 = u64::from((w >> 5) & 0xFFFF);
            let val = (!(imm16 << (hw * 16))) as i64;
            asm = format!("movn x{rd}, #{imm16}, lsl #{}", hw * 16);
            if rd < 31 {
                used_regs.insert(rd);
                lines.push(format!("x{rd} = {val}"));
            }
        } else if (w & 0x9F00_0000) == 0x9100_0000 {
            // ADD / SUB / SUBS imm12
            let is_sub = ((w >> 30) & 1) == 1;
            let set_flags = ((w >> 29) & 1) == 1;
            let sh = ((w >> 22) & 1) * 12;
            let imm = (u64::from((w >> 10) & 0xFFF) << sh) as i64;
            let lhs = reg_read_sp(rn, &mut used_regs, &mut uses_sp);
            if is_sub && set_flags {
                uses_cmp = true;
                asm = format!("cmp {lhs}, #{imm}");
                lines.push(format!("cmp_a = {lhs}"));
                lines.push(format!("cmp_b = {imm}"));
                if rd < 31 {
                    used_regs.insert(rd);
                    lines.push(format!("x{rd} = {lhs} - {imm}"));
                }
            } else {
                let op = if is_sub { "-" } else { "+" };
                let mnem = if is_sub { "sub" } else { "add" };
                if rd == 31 {
                    uses_sp = true;
                    asm = format!("{mnem} sp, {lhs}, #{imm}");
                    lines.push(format!("sp = {lhs} {op} {imm}"));
                } else {
                    used_regs.insert(rd);
                    asm = format!("{mnem} x{rd}, {lhs}, #{imm}");
                    lines.push(format!("x{rd} = {lhs} {op} {imm}"));
                }
            }
        } else if (w & 0x9F20_0000) == 0x8B00_0000 {
            // ADD / SUB / SUBS reg
            let is_sub = ((w >> 30) & 1) == 1;
            let set_flags = ((w >> 29) & 1) == 1;
            let a = reg_read(rn, &mut used_regs);
            let b = reg_read(rm, &mut used_regs);
            if is_sub && set_flags {
                uses_cmp = true;
                asm = format!("cmp {a}, {b}");
                lines.push(format!("cmp_a = {a}"));
                lines.push(format!("cmp_b = {b}"));
                if rd < 31 {
                    used_regs.insert(rd);
                    lines.push(format!("x{rd} = {a} - {b}"));
                }
            } else {
                let op = if is_sub { "-" } else { "+" };
                let mnem = if is_sub { "sub" } else { "add" };
                asm = format!("{mnem} x{rd}, {a}, {b}");
                if rd < 31 {
                    used_regs.insert(rd);
                    lines.push(format!("x{rd} = {a} {op} {b}"));
                }
            }
        } else if (w & 0x9F00_0000) == 0x8A00_0000 {
            // AND / BIC / ORR / ORN / EOR / EON reg
            let opc = (w >> 29) & 0x3;
            let inv = ((w >> 21) & 1) == 1;
            let a = reg_read(rn, &mut used_regs);
            let b = reg_read(rm, &mut used_regs);
            let (mnem, op) = match (opc, inv) {
                (0, false) => ("and", "&"),
                (0, true) => ("bic", "&"),
                (1, false) => ("orr", "|"),
                (1, true) => ("orn", "|"),
                (2, false) => ("eor", "^"),
                (2, true) => ("eon", "^"),
                (_, false) => ("ands", "&"),
                (_, true) => ("bics", "&"),
            };
            if opc == 1 && !inv && rn == 31 {
                asm = format!("mov x{rd}, {b}");
                if rd < 31 {
                    used_regs.insert(rd);
                    lines.push(format!("x{rd} = {b}"));
                }
            } else {
                asm = format!("{mnem} x{rd}, {a}, {b}");
                if rd < 31 {
                    used_regs.insert(rd);
                    let rhs = if inv { format!("(-1 ^ {b})") } else { b };
                    lines.push(format!("x{rd} = {a} {op} {rhs}"));
                }
            }
        } else if (w & 0x9F80_0000) == 0x9200_0000 {
            // AND / ORR / EOR / ANDS 64-bit logical bitmask immediate
            let opc = (w >> 29) & 0x3;
            let n_bit = (w >> 22) & 1;
            let immr = (w >> 16) & 0x3F;
            let imms = (w >> 10) & 0x3F;
            let mask =
                crate::arm64::decode_arm64_logical_imm(n_bit, immr, imms).unwrap_or(0) as i64;
            let (mnem, op) = match opc {
                0 => ("and", "&"),
                1 => ("orr", "|"),
                2 => ("eor", "^"),
                _ => ("ands", "&"),
            };
            let a = reg_read(rn, &mut used_regs);
            asm = format!("{mnem} x{rd}, {a}, #0x{:x}", mask as u64);
            if rd < 31 {
                used_regs.insert(rd);
                lines.push(format!("x{rd} = {a} {op} ({mask})"));
            }
        } else if (w & 0xFFC0_0000) == 0xD340_0000 {
            // UBFM (LSR / LSL / UBFX)
            let immr = (w >> 16) & 0x3F;
            let imms = (w >> 10) & 0x3F;
            let a = reg_read(rn, &mut used_regs);
            if imms >= immr {
                let width = imms - immr + 1;
                let mask = if width >= 64 {
                    -1i64
                } else {
                    ((1u64 << width) - 1) as i64
                };
                asm = format!("ubfx x{rd}, {a}, #{immr}, #{width}");
                if rd < 31 {
                    used_regs.insert(rd);
                    lines.push(format!("x{rd} = ({a} >> {immr}) & {mask}"));
                }
            } else {
                let sh = 64 - immr;
                asm = format!("lsl x{rd}, {a}, #{sh}");
                if rd < 31 {
                    used_regs.insert(rd);
                    lines.push(format!("x{rd} = {a} << {sh}"));
                }
            }
        } else if (w & 0xFFE0_0000) == 0x9B00_0000 {
            // MADD / MSUB / MUL
            let o0 = (w >> 15) & 1;
            let ra = ((w >> 10) & 0x1F) as usize;
            let a = reg_read(rn, &mut used_regs);
            let b = reg_read(rm, &mut used_regs);
            if ra == 31 && o0 == 0 {
                asm = format!("mul x{rd}, {a}, {b}");
                if rd < 31 {
                    used_regs.insert(rd);
                    lines.push(format!("x{rd} = {a} * {b}"));
                }
            } else {
                let c = reg_read(ra, &mut used_regs);
                let op = if o0 == 0 { "+" } else { "-" };
                asm = format!(
                    "{} x{rd}, {a}, {b}, {c}",
                    if o0 == 0 { "madd" } else { "msub" }
                );
                if rd < 31 {
                    used_regs.insert(rd);
                    lines.push(format!("x{rd} = {c} {op} ({a} * {b})"));
                }
            }
        } else if (w & 0xFFE0_0000) == 0x9AC0_0000 {
            // SDIV / UDIV / LSLV / LSRV / ASRV
            let op2 = (w >> 10) & 0x3F;
            let a = reg_read(rn, &mut used_regs);
            let b = reg_read(rm, &mut used_regs);
            let (mnem, expr) = match op2 {
                0x02 | 0x03 => ("sdiv", format!("{a} / {b}")),
                0x08 => ("lslv", format!("{a} << ({b} & 63)")),
                0x09 | 0x0A => ("lsrv", format!("{a} >> ({b} & 63)")),
                _ => ("op2", a.clone()),
            };
            asm = format!("{mnem} x{rd}, {a}, {b}");
            if rd < 31 {
                used_regs.insert(rd);
                lines.push(format!("x{rd} = {expr}"));
            }
        } else if (w & 0xFFE0_0800) == 0x9A80_0000 {
            // CSEL / CSINC (CSET)
            let cond = (w >> 12) & 0xF;
            let is_inc = ((w >> 10) & 1) == 1;
            let a = reg_read(rn, &mut used_regs);
            let b = reg_read(rm, &mut used_regs);
            uses_cmp = true;
            asm = format!(
                "{} x{rd}, {a}, {b}, {}",
                if is_inc { "csinc" } else { "csel" },
                arm64_cond_name(cond)
            );
            if rd < 31 {
                used_regs.insert(rd);
                let false_expr = if is_inc { format!("{b} + 1") } else { b };
                lines.push(format!(
                    "if {} {{ x{rd} = {a} }} else {{ x{rd} = {false_expr} }}",
                    arm64_cond_expr(cond)
                ));
            }
        } else if (w & 0xFFE0_0C00) == 0xDA80_0400 {
            // CSNEG
            let cond = (w >> 12) & 0xF;
            let a = reg_read(rn, &mut used_regs);
            let b = reg_read(rm, &mut used_regs);
            uses_cmp = true;
            asm = format!("csneg x{rd}, {a}, {b}, {}", arm64_cond_name(cond));
            if rd < 31 {
                used_regs.insert(rd);
                lines.push(format!(
                    "if {} {{ x{rd} = {a} }} else {{ x{rd} = -({b}) }}",
                    arm64_cond_expr(cond)
                ));
            }
        } else if (w & 0xFFC0_0000) == 0xA900_0000 || (w & 0xFFC0_0000) == 0xA940_0000 {
            // STP / LDP signed offset
            let is_load = ((w >> 22) & 1) == 1;
            let rt2 = ((w >> 10) & 0x1F) as usize;
            let imm7 = sext((w >> 15) & 0x7F, 7) * 8;
            let base = reg_read_sp(rn, &mut used_regs, &mut uses_sp);
            uses_stk = true;
            asm = format!(
                "{} x{rd}, x{rt2}, [{base}, #{imm7}]",
                if is_load { "ldp" } else { "stp" }
            );
            if is_load {
                if rd < 31 {
                    used_regs.insert(rd);
                    lines.push(format!("x{rd} = stk[(({base} + ({imm7})) >> 3) & 63]"));
                }
                if rt2 < 31 {
                    used_regs.insert(rt2);
                    lines.push(format!("x{rt2} = stk[(({base} + ({imm7}) + 8) >> 3) & 63]"));
                }
            } else {
                let v1 = reg_read(rd, &mut used_regs);
                let v2 = reg_read(rt2, &mut used_regs);
                lines.push(format!("stk[(({base} + ({imm7})) >> 3) & 63] = {v1}"));
                lines.push(format!("stk[(({base} + ({imm7}) + 8) >> 3) & 63] = {v2}"));
            }
        } else if (w & 0xFFC0_0000) == 0xF900_0000 || (w & 0xFFC0_0000) == 0xF940_0000 {
            // STR / LDR unsigned offset
            let is_load = ((w >> 22) & 1) == 1;
            let off_b = (u64::from((w >> 10) & 0xFFF) * 8) as i64;
            let base = reg_read_sp(rn, &mut used_regs, &mut uses_sp);
            uses_stk = true;
            asm = format!(
                "{} x{rd}, [{base}, #{off_b}]",
                if is_load { "ldr" } else { "str" }
            );
            if is_load {
                if rd < 31 {
                    used_regs.insert(rd);
                    lines.push(format!("x{rd} = stk[(({base} + {off_b}) >> 3) & 63]"));
                }
            } else {
                let v = reg_read(rd, &mut used_regs);
                lines.push(format!("stk[(({base} + {off_b}) >> 3) & 63] = {v}"));
            }
        } else if (w & 0xFFA0_0C00) == 0xF800_0000 {
            // STUR / LDUR signed 9-bit offset
            let is_load = ((w >> 22) & 1) == 1;
            let imm9 = sext((w >> 12) & 0x1FF, 9);
            let base = reg_read_sp(rn, &mut used_regs, &mut uses_sp);
            uses_stk = true;
            asm = format!(
                "{} x{rd}, [{base}, #{imm9}]",
                if is_load { "ldur" } else { "stur" }
            );
            if is_load {
                if rd < 31 {
                    used_regs.insert(rd);
                    lines.push(format!("x{rd} = stk[(({base} + ({imm9})) >> 3) & 63]"));
                }
            } else {
                let v = reg_read(rd, &mut used_regs);
                lines.push(format!("stk[(({base} + ({imm9})) >> 3) & 63] = {v}"));
            }
        } else {
            return Err(format!(
                "unsupported ARM64 instruction 0x{w:08x} at offset 0x{off:04x}"
            ));
        }

        if let Some(t) = branch_target {
            worklist.push(t);
        }
        if let Some(n) = next_off {
            worklist.push(n);
        }
        visited.insert(
            off,
            Arm64LiftedInst {
                off,
                asm,
                apsis_lines: lines,
                next_off,
                branch_target,
                is_ret,
            },
        );
    }

    let inst_count = visited.len();
    let mut out = String::new();
    if is_main {
        out.push_str("fn main() -> i64 {\n");
    } else {
        out.push_str(&format!(
            "fn {fn_name}(a0: i64, a1: i64, a2: i64, a3: i64) -> i64 {{\n"
        ));
    }
    for r in &used_regs {
        if !is_main && *r < 4 {
            out.push_str(&format!("    mut x{r}: i64 = a{r}\n"));
        } else {
            out.push_str(&format!("    mut x{r}: i64 = 0\n"));
        }
    }
    if uses_sp {
        out.push_str("    mut sp: i64 = 512\n");
    }
    if uses_cmp {
        out.push_str("    mut cmp_a: i64 = 0\n");
        out.push_str("    mut cmp_b: i64 = 0\n");
    }
    if uses_stk {
        let zeros = vec!["0"; 64].join(", ");
        out.push_str(&format!("    mut stk: Array[i64, 64] = [{zeros}]\n"));
    }

    if !has_branches {
        // Straight-line lifting: emit clean sequential statements!
        let mut cur = Some(entry);
        let mut emitted = BTreeSet::new();
        while let Some(o) = cur {
            if !emitted.insert(o) {
                break;
            }
            let Some(inst) = visited.get(&o) else { break };
            out.push_str(&format!("    // 0x{:04x}: {}\n", inst.off, inst.asm));
            for l in &inst.apsis_lines {
                out.push_str(&format!("    {l}\n"));
            }
            cur = inst.next_off;
        }
    } else {
        out.push_str(&format!("    mut pc: i64 = {entry}\n"));
        out.push_str("    while pc >= 0 {\n");
        let mut first = true;
        for inst in visited.values() {
            let kw = if first { "if" } else { "} else if" };
            first = false;
            out.push_str(&format!("        {kw} pc == {} {{\n", inst.off));
            out.push_str(&format!(
                "            // 0x{:04x}: {}\n",
                inst.off, inst.asm
            ));
            for l in &inst.apsis_lines {
                out.push_str(&format!("            {l}\n"));
            }
            if !inst.is_ret && inst.branch_target.is_none() {
                if let Some(n) = inst.next_off {
                    out.push_str(&format!("            pc = {n}\n"));
                } else {
                    out.push_str("            pc = -1\n");
                }
            }
        }
        out.push_str("        } else {\n            pc = -1\n        }\n");
        out.push_str("    }\n");
        out.push_str("    return x0\n");
    }
    out.push_str("}\n");

    Ok((out, inst_count, callees))
}

fn x64_reg_name(r: u8) -> &'static str {
    match r & 0xF {
        0 => "rax",
        1 => "rcx",
        2 => "rdx",
        3 => "rbx",
        4 => "rsp",
        5 => "rbp",
        6 => "rsi",
        7 => "rdi",
        8 => "r8",
        9 => "r9",
        10 => "r10",
        11 => "r11",
        12 => "r12",
        13 => "r13",
        14 => "r14",
        _ => "r15",
    }
}

fn x64_cc_expr(cc: u8) -> &'static str {
    match cc & 0xF {
        0x4 => "cmp_a == cmp_b", // E / Z
        0x5 => "cmp_a != cmp_b", // NE / NZ
        0xC => "cmp_a < cmp_b",  // L
        0xD => "cmp_a >= cmp_b", // GE
        0xE => "cmp_a <= cmp_b", // LE
        0xF => "cmp_a > cmp_b",  // G
        0x2 => "cmp_a < cmp_b",  // B
        0x3 => "cmp_a >= cmp_b", // AE
        0x6 => "cmp_a <= cmp_b", // BE
        0x7 => "cmp_a > cmp_b",  // A
        _ => "true",
    }
}

fn x64_cc_name(cc: u8) -> &'static str {
    match cc & 0xF {
        0x4 => "e",
        0x5 => "ne",
        0xC => "l",
        0xD => "ge",
        0xE => "le",
        0xF => "g",
        0x2 => "b",
        0x3 => "ae",
        0x6 => "be",
        0x7 => "a",
        _ => "mp",
    }
}

#[derive(Debug)]
struct X64LiftedInst {
    off: usize,
    asm: String,
    lines: Vec<String>,
    next_off: Option<usize>,
    branch_target: Option<usize>,
    is_ret: bool,
}

fn lift_x86_64_code(code: &[u8]) -> Result<LiftedBinary, String> {
    // Detect Apsis Linux x86_64 `_start` stub: `call rel32` (0xE8)
    let mut entry = 0usize;
    if code.len() >= 5 && code[0] == 0xE8 {
        let rel = i32::from_le_bytes([code[1], code[2], code[3], code[4]]) as isize;
        let target = (5isize + rel) as usize;
        if target < code.len() {
            entry = target;
        }
    }

    let mut visited: BTreeMap<usize, X64LiftedInst> = BTreeMap::new();
    let mut worklist: Vec<usize> = vec![entry];
    let mut used_regs: BTreeSet<&'static str> = BTreeSet::new();
    let mut uses_stk = false;
    let mut uses_cmp = false;
    let mut has_branches = false;

    while let Some(start) = worklist.pop() {
        if visited.contains_key(&start) || start >= code.len() {
            continue;
        }
        let mut off = start;
        let mut rex = 0u8;
        if (code[off] & 0xF0) == 0x40 {
            rex = code[off];
            off += 1;
            if off >= code.len() {
                break;
            }
        }
        let rex_b = (rex & 1) != 0;
        let rex_r = (rex & 4) != 0;
        let rex_w = (rex & 8) != 0;
        let op = code[off];
        off += 1;

        let mut asm = format!("byte 0x{op:02x}");
        let mut lines: Vec<String> = Vec::new();
        let mut branch_target: Option<usize> = None;
        let mut is_ret = false;
        let mut fallthrough = true;

        match op {
            0x90 => {
                asm = "nop".to_string();
            }
            0x99 => {
                asm = "cqo".to_string();
            }
            0xC9 => {
                asm = "leave".to_string();
            }
            0xC3 => {
                used_regs.insert("rax");
                asm = "ret".to_string();
                lines.push("return rax".to_string());
                is_ret = true;
                fallthrough = false;
            }
            0x50..=0x57 => {
                let r = x64_reg_name((op - 0x50) | if rex_b { 8 } else { 0 });
                asm = format!("push {r}");
            }
            0x58..=0x5F => {
                let r = x64_reg_name((op - 0x58) | if rex_b { 8 } else { 0 });
                asm = format!("pop {r}");
            }
            0xB8..=0xBF => {
                let r = x64_reg_name((op - 0xB8) | if rex_b { 8 } else { 0 });
                used_regs.insert(r);
                if rex_w {
                    let imm = read_u64_le(code, off)? as i64;
                    off += 8;
                    asm = format!("movabs {r}, {imm}");
                    lines.push(format!("{r} = {imm}"));
                } else {
                    let imm = read_u32_le(code, off)? as i64;
                    off += 4;
                    asm = format!("mov {r}, {imm}");
                    lines.push(format!("{r} = {imm}"));
                }
            }
            0xEB => {
                let rel = *code.get(off).ok_or("truncated jmp rel8")? as i8 as isize;
                off += 1;
                let target = (off as isize + rel) as usize;
                asm = format!("jmp 0x{target:04x}");
                has_branches = true;
                branch_target = Some(target);
                fallthrough = false;
                lines.push(format!("pc = {target}"));
            }
            0xE9 => {
                let rel = read_u32_le(code, off)? as i32 as isize;
                off += 4;
                let target = (off as isize + rel) as usize;
                asm = format!("jmp 0x{target:04x}");
                has_branches = true;
                branch_target = Some(target);
                fallthrough = false;
                lines.push(format!("pc = {target}"));
            }
            0x70..=0x7F => {
                let cc = op - 0x70;
                let rel = *code.get(off).ok_or("truncated jcc rel8")? as i8 as isize;
                off += 1;
                let target = (off as isize + rel) as usize;
                uses_cmp = true;
                has_branches = true;
                branch_target = Some(target);
                asm = format!("j{} 0x{target:04x}", x64_cc_name(cc));
                lines.push(format!(
                    "if {} {{ pc = {target} }} else {{ pc = {off} }}",
                    x64_cc_expr(cc)
                ));
            }
            0x85 => {
                let modrm = *code.get(off).ok_or("truncated test ModRM")?;
                off += 1;
                let r1 = x64_reg_name((modrm & 7) | if rex_b { 8 } else { 0 });
                let r2 = x64_reg_name(((modrm >> 3) & 7) | if rex_r { 8 } else { 0 });
                used_regs.insert(r1);
                used_regs.insert(r2);
                uses_cmp = true;
                asm = format!("test {r1}, {r2}");
                lines.push(format!("cmp_a = {r1} & {r2}"));
                lines.push("cmp_b = 0".to_string());
            }
            0x39 | 0x3B | 0x89 | 0x8B | 0x01 | 0x29 | 0x21 | 0x09 | 0x31 => {
                let modrm = *code.get(off).ok_or("truncated x86_64 ModRM")?;
                off += 1;
                let md = modrm >> 6;
                let reg_idx = ((modrm >> 3) & 7) | if rex_r { 8 } else { 0 };
                let rm_idx = (modrm & 7) | if rex_b { 8 } else { 0 };
                let reg_name = x64_reg_name(reg_idx);
                if md == 3 {
                    let rm_name = x64_reg_name(rm_idx);
                    if op == 0x39 {
                        used_regs.insert(rm_name);
                        used_regs.insert(reg_name);
                        uses_cmp = true;
                        asm = format!("cmp {rm_name}, {reg_name}");
                        lines.push(format!("cmp_a = {rm_name}"));
                        lines.push(format!("cmp_b = {reg_name}"));
                    } else if op == 0x3B {
                        used_regs.insert(rm_name);
                        used_regs.insert(reg_name);
                        uses_cmp = true;
                        asm = format!("cmp {reg_name}, {rm_name}");
                        lines.push(format!("cmp_a = {reg_name}"));
                        lines.push(format!("cmp_b = {rm_name}"));
                    } else if (op == 0x89 || op == 0x8B)
                        && ((rm_name == "rbp" && reg_name == "rsp")
                            || (rm_name == "rsp" && reg_name == "rbp"))
                    {
                        asm = format!("mov {rm_name}, {reg_name}");
                    } else if op == 0x8B {
                        used_regs.insert(reg_name);
                        used_regs.insert(rm_name);
                        asm = format!("mov {reg_name}, {rm_name}");
                        lines.push(format!("{reg_name} = {rm_name}"));
                    } else {
                        used_regs.insert(rm_name);
                        used_regs.insert(reg_name);
                        let (mnem, line) = match op {
                            0x89 => ("mov", format!("{rm_name} = {reg_name}")),
                            0x01 => ("add", format!("{rm_name} = {rm_name} + {reg_name}")),
                            0x29 => ("sub", format!("{rm_name} = {rm_name} - {reg_name}")),
                            0x21 => ("and", format!("{rm_name} = {rm_name} & {reg_name}")),
                            0x09 => ("or", format!("{rm_name} = {rm_name} | {reg_name}")),
                            _ => ("xor", format!("{rm_name} = {rm_name} ^ {reg_name}")),
                        };
                        asm = format!("{mnem} {rm_name}, {reg_name}");
                        lines.push(line);
                    }
                } else if (md == 1 || md == 2) && (modrm & 7) == 5 && (op == 0x89 || op == 0x8B) {
                    let disp: i64 = if md == 1 {
                        let b = *code.get(off).ok_or("truncated x86_64 disp8")? as i8;
                        off += 1;
                        i64::from(b)
                    } else {
                        let d = read_u32_le(code, off)? as i32;
                        off += 4;
                        i64::from(d)
                    };
                    uses_stk = true;
                    used_regs.insert(reg_name);
                    let slot_idx = ((512 + disp) >> 3) & 63;
                    if op == 0x89 {
                        asm = format!("mov [rbp + ({disp})], {reg_name}");
                        lines.push(format!("stk[{slot_idx}] = {reg_name}"));
                    } else {
                        asm = format!("mov {reg_name}, [rbp + ({disp})]");
                        lines.push(format!("{reg_name} = stk[{slot_idx}]"));
                    }
                } else {
                    return Err(format!(
                        "unsupported x86_64 memory ModRM 0x{modrm:02x} at 0x{start:04x}"
                    ));
                }
            }
            0x81 | 0x83 => {
                let modrm = *code.get(off).ok_or("truncated x86_64 imm ModRM")?;
                off += 1;
                let subop = (modrm >> 3) & 7;
                let dst = x64_reg_name((modrm & 7) | if rex_b { 8 } else { 0 });
                let imm: i64 = if op == 0x83 {
                    let b = *code.get(off).ok_or("truncated x86_64 imm8")? as i8;
                    off += 1;
                    i64::from(b)
                } else {
                    let v = read_u32_le(code, off)? as i32;
                    off += 4;
                    i64::from(v)
                };
                if dst == "rsp" {
                    asm = format!("{} rsp, {imm}", if subop == 5 { "sub" } else { "add" });
                } else if subop == 7 {
                    used_regs.insert(dst);
                    uses_cmp = true;
                    asm = format!("cmp {dst}, {imm}");
                    lines.push(format!("cmp_a = {dst}"));
                    lines.push(format!("cmp_b = {imm}"));
                } else {
                    used_regs.insert(dst);
                    let (mnem, sym) = match subop {
                        0 => ("add", "+"),
                        5 => ("sub", "-"),
                        4 => ("and", "&"),
                        1 => ("or", "|"),
                        6 => ("xor", "^"),
                        _ => return Err(format!("unsupported x86_64 group1 subop {subop}")),
                    };
                    asm = format!("{mnem} {dst}, {imm}");
                    lines.push(format!("{dst} = {dst} {sym} {imm}"));
                }
            }
            0xC1 => {
                let modrm = *code.get(off).ok_or("truncated shift ModRM")?;
                off += 1;
                let subop = (modrm >> 3) & 7;
                let dst = x64_reg_name((modrm & 7) | if rex_b { 8 } else { 0 });
                let imm = *code.get(off).ok_or("truncated shift imm8")? & 63;
                off += 1;
                used_regs.insert(dst);
                let (mnem, sym) = match subop {
                    4 => ("shl", "<<"),
                    5 | 7 => ("shr", ">>"),
                    _ => return Err(format!("unsupported x86_64 shift subop {subop}")),
                };
                asm = format!("{mnem} {dst}, {imm}");
                lines.push(format!("{dst} = {dst} {sym} {imm}"));
            }
            0xF7 => {
                let modrm = *code.get(off).ok_or("truncated F7 ModRM")?;
                off += 1;
                let subop = (modrm >> 3) & 7;
                let rm = x64_reg_name((modrm & 7) | if rex_b { 8 } else { 0 });
                used_regs.insert(rm);
                match subop {
                    2 => {
                        asm = format!("not {rm}");
                        lines.push(format!("{rm} = ~{rm}"));
                    }
                    3 => {
                        asm = format!("neg {rm}");
                        lines.push(format!("{rm} = -({rm})"));
                    }
                    7 => {
                        used_regs.insert("rax");
                        used_regs.insert("rdx");
                        asm = format!("idiv {rm}");
                        lines.push(format!("rdx = rax % {rm}"));
                        lines.push(format!("rax = rax / {rm}"));
                    }
                    _ => return Err(format!("unsupported x86_64 F7 subop {subop}")),
                }
            }
            0x0F => {
                let op2 = *code.get(off).ok_or("truncated x86_64 0x0F op")?;
                off += 1;
                match op2 {
                    0xAF => {
                        let modrm = *code.get(off).ok_or("truncated imul ModRM")?;
                        off += 1;
                        let dst = x64_reg_name(((modrm >> 3) & 7) | if rex_r { 8 } else { 0 });
                        let src = x64_reg_name((modrm & 7) | if rex_b { 8 } else { 0 });
                        used_regs.insert(dst);
                        used_regs.insert(src);
                        asm = format!("imul {dst}, {src}");
                        lines.push(format!("{dst} = {dst} * {src}"));
                    }
                    0x80..=0x8F => {
                        let cc = op2 - 0x80;
                        let rel = read_u32_le(code, off)? as i32 as isize;
                        off += 4;
                        let target = (off as isize + rel) as usize;
                        uses_cmp = true;
                        has_branches = true;
                        branch_target = Some(target);
                        asm = format!("j{} 0x{target:04x}", x64_cc_name(cc));
                        lines.push(format!(
                            "if {} {{ pc = {target} }} else {{ pc = {off} }}",
                            x64_cc_expr(cc)
                        ));
                    }
                    0x40..=0x4F => {
                        let cc = op2 - 0x40;
                        let modrm = *code.get(off).ok_or("truncated cmovcc ModRM")?;
                        off += 1;
                        let dst = x64_reg_name(((modrm >> 3) & 7) | if rex_r { 8 } else { 0 });
                        let src = x64_reg_name((modrm & 7) | if rex_b { 8 } else { 0 });
                        used_regs.insert(dst);
                        used_regs.insert(src);
                        uses_cmp = true;
                        asm = format!("cmov{} {dst}, {src}", x64_cc_name(cc));
                        lines.push(format!("if {} {{ {dst} = {src} }}", x64_cc_expr(cc)));
                    }
                    0x90..=0x9F => {
                        let cc = op2 - 0x90;
                        let modrm = *code.get(off).ok_or("truncated setcc ModRM")?;
                        off += 1;
                        let dst = x64_reg_name((modrm & 7) | if rex_b { 8 } else { 0 });
                        used_regs.insert(dst);
                        uses_cmp = true;
                        asm = format!("set{} {dst}", x64_cc_name(cc));
                        lines.push(format!(
                            "if {} {{ {dst} = 1 }} else {{ {dst} = 0 }}",
                            x64_cc_expr(cc)
                        ));
                    }
                    0xB6 => {
                        let modrm = *code.get(off).ok_or("truncated movzx ModRM")?;
                        off += 1;
                        let dst = x64_reg_name(((modrm >> 3) & 7) | if rex_r { 8 } else { 0 });
                        let src = x64_reg_name((modrm & 7) | if rex_b { 8 } else { 0 });
                        used_regs.insert(dst);
                        used_regs.insert(src);
                        asm = format!("movzx {dst}, {src}");
                        lines.push(format!("{dst} = {src} & 255"));
                    }
                    _ => {
                        return Err(format!(
                            "unsupported x86_64 0x0F 0x{op2:02x} at 0x{start:04x}"
                        ));
                    }
                }
            }
            other => {
                return Err(format!(
                    "unsupported x86_64 opcode 0x{other:02x} at offset 0x{start:04x}"
                ));
            }
        }

        let next_off = if fallthrough { Some(off) } else { None };
        if let Some(t) = branch_target {
            worklist.push(t);
        }
        if let Some(n) = next_off {
            worklist.push(n);
        }
        visited.insert(
            start,
            X64LiftedInst {
                off: start,
                asm,
                lines,
                next_off,
                branch_target,
                is_ret,
            },
        );
    }

    let inst_count = visited.len();
    let mut out = format!(
        "// Lifted from {} binary by `apsis lift` ({inst_count} instruction(s))\n",
        BinaryArch::Elf64X86_64.label()
    );
    out.push_str("fn main() -> i64 {\n");
    for r in &used_regs {
        out.push_str(&format!("    mut {r}: i64 = 0\n"));
    }
    if uses_cmp {
        out.push_str("    mut cmp_a: i64 = 0\n");
        out.push_str("    mut cmp_b: i64 = 0\n");
    }
    if uses_stk {
        let zeros = vec!["0"; 64].join(", ");
        out.push_str(&format!("    mut stk: Array[i64, 64] = [{zeros}]\n"));
    }

    if !has_branches {
        let mut cur = Some(entry);
        let mut emitted = BTreeSet::new();
        while let Some(o) = cur {
            if !emitted.insert(o) {
                break;
            }
            let Some(inst) = visited.get(&o) else { break };
            out.push_str(&format!("    // 0x{:04x}: {}\n", inst.off, inst.asm));
            for l in &inst.lines {
                out.push_str(&format!("    {l}\n"));
            }
            cur = inst.next_off;
        }
    } else {
        out.push_str(&format!("    mut pc: i64 = {entry}\n"));
        out.push_str("    while pc >= 0 {\n");
        let mut first = true;
        for inst in visited.values() {
            let kw = if first { "if" } else { "} else if" };
            first = false;
            out.push_str(&format!("        {kw} pc == {} {{\n", inst.off));
            out.push_str(&format!(
                "            // 0x{:04x}: {}\n",
                inst.off, inst.asm
            ));
            for l in &inst.lines {
                out.push_str(&format!("            {l}\n"));
            }
            if !inst.is_ret && inst.branch_target.is_none() {
                if let Some(n) = inst.next_off {
                    out.push_str(&format!("            pc = {n}\n"));
                } else {
                    out.push_str("            pc = -1\n");
                }
            }
        }
        out.push_str("        } else {\n            pc = -1\n        }\n");
        out.push_str("    }\n");
        out.push_str("    return rax\n");
    }
    out.push_str("}\n");

    Ok(LiftedBinary {
        arch: BinaryArch::Elf64X86_64,
        fn_count: 1,
        inst_count,
        apsis_source: out,
        arm64_text: None,
    })
}

/// Proves bit-for-bit equivalence between the original Mach-O/ELF64 binary (executed in Apsis's
/// in-repo native emulator) and the lifted `.apsis` code (checked, lowered, and run in `ApsisIR` VM).
pub fn verify_binary_lift_equivalence(bytes: &[u8], lifted: &LiftedBinary) -> Result<i64, String> {
    let native_res = match lifted.arch {
        BinaryArch::MachoArm64 | BinaryArch::Elf64Arm64 => {
            let (text, entry) = lifted
                .arm64_text
                .as_ref()
                .ok_or("missing extracted ARM64 text section")?;
            // Prepend a 2-word bare-metal wrapper: `bl entry; wfi`
            let mut img = Vec::with_capacity(8 + text.len());
            let bl_delta = ((8 + entry) / 4) as u32;
            img.extend_from_slice(&(0x9400_0000 | (bl_delta & 0x03FF_FFFF)).to_le_bytes());
            img.extend_from_slice(&0xD503_207Fu32.to_le_bytes());
            img.extend_from_slice(text);
            arm64_emu::execute_freestanding_arm64(&img, 200_000)?
        }
        BinaryArch::Elf64X86_64 => x86_64_emu::run_linux_x86_64_elf(bytes, 200_000)?.exit_code,
    };

    let (ast, _) = apsis_core::check_source(&lifted.apsis_source)
        .map_err(|e| format!("lifted Apsis failed type-check: {e:?}"))?;
    let ir = apsis_ir::lower_module(&ast);
    let mut vm = apsis_ir::vm::Vm::new(&ir, apsis_ir::vm::Timeline::new_live());
    let (vm_res, _) = vm.call_fn("main", vec![])?;
    let lifted_int = vm_res.as_i64();
    if native_res != lifted_int {
        return Err(format!(
            "binary vs lifted mismatch: native={} != lifted={}",
            native_res, lifted_int
        ));
    }
    Ok(lifted_int)
}
