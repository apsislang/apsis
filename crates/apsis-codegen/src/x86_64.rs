//! Native `x86_64` (AMD64 System V) machine code encoder & static `ELF64` (`linux-x86_64`) linker.
//! Zero LLVM, zero `ld` — directly emits x86_64 machine code and a static ELF64 executable.
//!
//! Supported: i64 and IEEE-754 f64 (SSE2) arithmetic, NaN-correct float comparisons, calls,
//! branches/loops, stack arrays, `verify_or` epistemic gates, `print_str` / `print_i64`
//! (Linux `write` syscall) and `f64_to_i64`. Unsupported IR (records, effects other than
//! printing) is rejected with an error instead of being silently miscompiled.

use apsis_ir::{BlockId, IrFunction, IrModule, IrType, OpCode, ValueId};
use std::collections::BTreeMap;

struct Rel32Patch {
    disp32_off: usize,
    next_rip: usize,
    target: PatchTarget,
}

enum PatchTarget {
    Func(String),
    Rodata(usize),
}

struct BranchPatch {
    disp32_off: usize,
    next_rip: usize,
    target_bb: BlockId,
}

const PRINT_I64: &str = "__apsis_print_i64";

pub fn emit_windows_x86_64_pe(module: &IrModule) -> Result<Vec<u8>, String> {
    if let Some(e) = module.lowering_errors.first() {
        return Err(e.clone());
    }
    // Prune unreachable/inlined helpers before emitting PE32+ executable
    let mut pruned = module.clone();
    let _ = apsis_ir::prune_unreachable_functions(&mut pruned, &["main"]);
    let module = &pruned;
    let mut text = Vec::new();
    let mut fn_offsets: BTreeMap<String, usize> = BTreeMap::new();
    let mut patches: Vec<Rel32Patch> = Vec::new();
    let mut rodata: Vec<u8> = Vec::new();

    // Windows x64 entry stub: sub rsp, 40 ; call main ; add rsp, 40 ; ret
    text.extend_from_slice(&[0x48, 0x83, 0xEC, 0x28]); // sub rsp, 40 (32B shadow + 16B align)
    text.push(0xE8);
    let d = text.len();
    text.extend_from_slice(&0i32.to_le_bytes());
    patches.push(Rel32Patch {
        disp32_off: d,
        next_rip: text.len(),
        target: PatchTarget::Func("main".into()),
    });
    text.extend_from_slice(&[0x48, 0x83, 0xC4, 0x28]); // add rsp, 40
    text.push(0xC3); // ret (returns EAX exit code)

    if module
        .functions
        .iter()
        .any(|f| f.calls.iter().any(|c| c.callee == "print_i64"))
    {
        fn_offsets.insert(PRINT_I64.to_string(), text.len());
        emit_print_i64_helper(&mut text);
    }

    for f in &module.functions {
        fn_offsets.insert(f.name.clone(), text.len());
        compile_fn_x86_64(f, &mut text, &mut patches, &mut rodata)?;
    }
    if !fn_offsets.contains_key("main") {
        return Err("module has no `main` function for Windows PE entrypoint".to_string());
    }

    let rodata_base = text.len();
    text.extend_from_slice(&rodata);
    for p in patches {
        let target = match &p.target {
            PatchTarget::Func(name) => *fn_offsets
                .get(name)
                .ok_or_else(|| format!("undefined x86_64 symbol `{name}`"))?,
            PatchTarget::Rodata(off) => rodata_base + off,
        };
        let rel = (target as i64) - (p.next_rip as i64);
        text[p.disp32_off..p.disp32_off + 4].copy_from_slice(&(rel as i32).to_le_bytes());
    }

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
    pe[off..off + 2].copy_from_slice(&0x8664u16.to_le_bytes()); // IMAGE_FILE_MACHINE_AMD64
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
    pe[off + 72..off + 80].copy_from_slice(&0x10_0000u64.to_le_bytes()); // SizeOfStackReserve (1 MB)
    pe[off + 80..off + 88].copy_from_slice(&0x1000u64.to_le_bytes()); // SizeOfStackCommit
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
    pe[file_align as usize..file_align as usize + text.len()].copy_from_slice(&text);
    Ok(pe)
}

pub fn emit_linux_x86_64_elf(module: &IrModule) -> Result<Vec<u8>, String> {
    if let Some(e) = module.lowering_errors.first() {
        return Err(e.clone());
    }
    // Prune unreachable/inlined helpers before emitting PE32+ executable
    let mut pruned = module.clone();
    let _ = apsis_ir::prune_unreachable_functions(&mut pruned, &["main"]);
    let module = &pruned;
    let mut text = Vec::new();
    let mut fn_offsets: BTreeMap<String, usize> = BTreeMap::new();
    let mut patches: Vec<Rel32Patch> = Vec::new();
    let mut rodata: Vec<u8> = Vec::new();

    // `_start`: call main ; mov rdi, rax ; mov eax, 60 (SYS_exit) ; syscall
    text.push(0xE8);
    let d = text.len();
    text.extend_from_slice(&0i32.to_le_bytes());
    patches.push(Rel32Patch {
        disp32_off: d,
        next_rip: text.len(),
        target: PatchTarget::Func("main".into()),
    });
    text.extend_from_slice(&[0x48, 0x89, 0xC7]);
    text.push(0xB8);
    text.extend_from_slice(&60u32.to_le_bytes());
    text.extend_from_slice(&[0x0F, 0x05]);

    if module
        .functions
        .iter()
        .any(|f| f.calls.iter().any(|c| c.callee == "print_i64"))
    {
        fn_offsets.insert(PRINT_I64.to_string(), text.len());
        emit_print_i64_helper(&mut text);
    }

    for f in &module.functions {
        fn_offsets.insert(f.name.clone(), text.len());
        compile_fn_x86_64(f, &mut text, &mut patches, &mut rodata)?;
    }
    if !fn_offsets.contains_key("main") {
        return Err("module has no `main` function for executable entrypoint".to_string());
    }

    let rodata_base = text.len();
    text.extend_from_slice(&rodata);

    for p in patches {
        let target = match &p.target {
            PatchTarget::Func(name) => *fn_offsets
                .get(name)
                .ok_or_else(|| format!("undefined x86_64 symbol `{name}`"))?,
            PatchTarget::Rodata(off) => rodata_base + off,
        };
        let rel = (target as i64) - (p.next_rip as i64);
        text[p.disp32_off..p.disp32_off + 4].copy_from_slice(&(rel as i32).to_le_bytes());
    }

    let base_vaddr: u64 = 0x0040_0000;
    let ehdr_size: u64 = 64;
    let phdr_size: u64 = 56;
    let code_offset: u64 = ehdr_size + phdr_size;
    let entry_vaddr: u64 = base_vaddr + code_offset;
    let total_size: u64 = code_offset + (text.len() as u64);

    let mut elf = Vec::with_capacity(total_size as usize);
    elf.extend_from_slice(b"\x7FELF");
    elf.extend_from_slice(&[2, 1, 1, 0]);
    elf.extend_from_slice(&[0u8; 8]);
    elf.extend_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    elf.extend_from_slice(&62u16.to_le_bytes()); // EM_X86_64
    elf.extend_from_slice(&1u32.to_le_bytes());
    elf.extend_from_slice(&entry_vaddr.to_le_bytes());
    elf.extend_from_slice(&ehdr_size.to_le_bytes());
    elf.extend_from_slice(&0u64.to_le_bytes());
    elf.extend_from_slice(&0u32.to_le_bytes());
    elf.extend_from_slice(&(ehdr_size as u16).to_le_bytes());
    elf.extend_from_slice(&(phdr_size as u16).to_le_bytes());
    elf.extend_from_slice(&1u16.to_le_bytes());
    elf.extend_from_slice(&[0u8; 6]);

    elf.extend_from_slice(&1u32.to_le_bytes()); // PT_LOAD
    elf.extend_from_slice(&5u32.to_le_bytes()); // PF_R | PF_X
    elf.extend_from_slice(&0u64.to_le_bytes());
    elf.extend_from_slice(&base_vaddr.to_le_bytes());
    elf.extend_from_slice(&base_vaddr.to_le_bytes());
    elf.extend_from_slice(&total_size.to_le_bytes());
    elf.extend_from_slice(&total_size.to_le_bytes());
    elf.extend_from_slice(&0x1000u64.to_le_bytes());

    elf.extend_from_slice(&text);
    Ok(elf)
}

/// `__apsis_print_i64(rdi)`: prints a signed decimal + '\n' via `write(1, ...)`.
fn emit_print_i64_helper(c: &mut Vec<u8>) {
    c.extend_from_slice(&[0x55, 0x48, 0x89, 0xE5, 0x48, 0x83, 0xEC, 0x30]); // push rbp; mov rbp,rsp; sub rsp,48
    c.extend_from_slice(&[0x48, 0x8D, 0x75, 0xFF]); // lea rsi,[rbp-1]
    c.extend_from_slice(&[0xC6, 0x06, 0x0A]); // mov byte [rsi],'\n'
    c.extend_from_slice(&[0x48, 0x89, 0xF8]); // mov rax,rdi
    c.extend_from_slice(&[0x45, 0x31, 0xC0]); // xor r8d,r8d
    c.extend_from_slice(&[0x48, 0x85, 0xC0]); // test rax,rax
    c.extend_from_slice(&[0x79, 0x09]); // jns +9
    c.extend_from_slice(&[0x48, 0xF7, 0xD8]); // neg rax
    c.extend_from_slice(&[0x41, 0xB8, 0x01, 0, 0, 0]); // mov r8d,1
    c.extend_from_slice(&[0x48, 0xC7, 0xC1, 0x0A, 0, 0, 0]); // mov rcx,10
                                                             // loop (18 bytes)
    c.extend_from_slice(&[0x31, 0xD2]); // xor edx,edx
    c.extend_from_slice(&[0x48, 0xF7, 0xF1]); // div rcx
    c.extend_from_slice(&[0x80, 0xC2, 0x30]); // add dl,'0'
    c.extend_from_slice(&[0x48, 0xFF, 0xCE]); // dec rsi
    c.extend_from_slice(&[0x88, 0x16]); // mov [rsi],dl
    c.extend_from_slice(&[0x48, 0x85, 0xC0]); // test rax,rax
    c.extend_from_slice(&[0x75, 0xEE]); // jnz -18
    c.extend_from_slice(&[0x45, 0x85, 0xC0]); // test r8d,r8d
    c.extend_from_slice(&[0x74, 0x06]); // jz +6
    c.extend_from_slice(&[0x48, 0xFF, 0xCE]); // dec rsi
    c.extend_from_slice(&[0xC6, 0x06, 0x2D]); // mov byte [rsi],'-'
    c.extend_from_slice(&[0x48, 0x8D, 0x55, 0x00]); // lea rdx,[rbp]
    c.extend_from_slice(&[0x48, 0x29, 0xF2]); // sub rdx,rsi
    c.extend_from_slice(&[0xBF, 0x01, 0, 0, 0]); // mov edi,1
    c.extend_from_slice(&[0xB8, 0x01, 0, 0, 0]); // mov eax,1 (SYS_write)
    c.extend_from_slice(&[0x0F, 0x05, 0xC9, 0xC3]); // syscall; leave; ret
}

fn compile_fn_x86_64(
    f: &IrFunction,
    code: &mut Vec<u8>,
    patches: &mut Vec<Rel32Patch>,
    rodata: &mut Vec<u8>,
) -> Result<(), String> {
    let regalloc = crate::regalloc::allocate_registers(f, &[3, 12, 13, 14, 15]);
    let saved_regs = regalloc.used_regs.len();
    let mut spill_map = vec![0u32; f.ops.len()];
    let mut num_spills = 0usize;
    for (idx, op) in f.ops.iter().enumerate() {
        let vid = idx as ValueId;
        if regalloc.reg_of(vid).is_none()
            && !matches!(
                op.opcode,
                OpCode::Nop | OpCode::Jump | OpCode::BranchIf | OpCode::Ret | OpCode::RetVoid
            )
        {
            spill_map[idx] = num_spills as u32;
            num_spills += 1;
        }
    }
    let k0 = saved_regs + (f.num_locals as usize) + num_spills;
    let arr_elems: usize = f.arrays.iter().map(Vec::len).sum();
    let mut arena_qwords: usize = 0;
    for op in &f.ops {
        if matches!(op.opcode, OpCode::Call | OpCode::EffectCall) {
            let c = &f.calls[op.a as usize];
            if matches!(c.callee.as_str(), "arena_new" | "place_sram" | "place_dram")
                && c.args.len() == 1
            {
                let cap_op = f.ops[c.args[0] as usize];
                if cap_op.opcode != OpCode::ConstInt {
                    return Err(format!(
                        "`arena_new` in `{}` requires a compile-time constant capacity on x86_64",
                        f.name
                    ));
                }
                let cap = f.int_pool[cap_op.a as usize].max(0) as usize;
                arena_qwords += 2 + cap;
            } else if c.callee == "budget_new" && c.args.len() == 1 {
                arena_qwords += 1;
            }
        }
    }
    let total_qwords = (k0 + arr_elems + arena_qwords).div_ceil(2) * 2;
    let frame_bytes = (total_qwords * 8) as i32;

    let slot_disp = |s: u32| -> i32 { -(((saved_regs + (s as usize) + 1) * 8) as i32) };
    let val_disp = |v: ValueId| -> i32 {
        -(((saved_regs + ((f.num_locals + spill_map[v as usize]) as usize) + 1) * 8) as i32)
    };
    let mut arr_cursor = 0usize;
    let mut arena_cursor = arr_elems;

    let load_val_reg = |code: &mut Vec<u8>, dst_reg: u8, v: ValueId| {
        if let Some(reg) = regalloc.reg_of(v) {
            if dst_reg != reg {
                mov_r64_r64(code, dst_reg, reg);
            }
        } else {
            load_rbp(code, dst_reg >> 3, dst_reg & 7, val_disp(v));
        }
    };
    let store_val_reg = |code: &mut Vec<u8>, src_reg: u8, v: ValueId| {
        if let Some(reg) = regalloc.reg_of(v) {
            if reg != src_reg {
                mov_r64_r64(code, reg, src_reg);
            }
        } else {
            store_rbp(code, src_reg >> 3, src_reg & 7, val_disp(v));
        }
    };
    let load_val_rax = |code: &mut Vec<u8>, v: ValueId| load_val_reg(code, 0, v);
    let load_val_rcx = |code: &mut Vec<u8>, v: ValueId| load_val_reg(code, 1, v);
    let store_val_rax = |code: &mut Vec<u8>, v: ValueId| store_val_reg(code, 0, v);

    code.push(0x55); // push rbp
    code.extend_from_slice(&[0x48, 0x89, 0xE5]); // mov rbp, rsp
    code.extend_from_slice(&[0x48, 0x81, 0xEC]); // sub rsp, imm32
    code.extend_from_slice(&frame_bytes.to_le_bytes());
    for (idx, &reg) in regalloc.used_regs.iter().enumerate() {
        store_rbp(code, reg >> 3, reg & 7, -(((idx + 1) * 8) as i32));
    }

    // System V integer arg registers: rdi, rsi, rdx, rcx, r8, r9 as (rex_r, reg_bits)
    let arg_regs: [(u8, u8); 6] = [(0, 7), (0, 6), (0, 2), (0, 1), (1, 0), (1, 1)];
    for &vid in &f.blocks[0].insts {
        let op = f.ops[vid as usize];
        if op.opcode == OpCode::Param {
            let (rr, rb) = *arg_regs.get(op.a as usize).ok_or_else(|| {
                format!(
                    "`{}` has more than 6 parameters (x86_64 backend limit)",
                    f.name
                )
            })?;
            store_val_reg(code, (rr << 3) | rb, vid);
        }
    }

    let mut bb_starts: BTreeMap<BlockId, usize> = BTreeMap::new();
    let mut br_patches: Vec<BranchPatch> = Vec::new();
    let mut str_vals: BTreeMap<ValueId, (usize, usize)> = BTreeMap::new();
    let mut raw_str_vals: BTreeMap<ValueId, String> = BTreeMap::new();
    let mut slot_raw_strs: BTreeMap<u32, String> = BTreeMap::new();
    let is_f64 = |v: ValueId| f.ops[v as usize].ty == IrType::F64;
    let const_i64 = |v: ValueId| -> Option<i64> {
        let op = f.ops[v as usize];
        if op.opcode == OpCode::ConstInt {
            Some(f.int_pool[op.a as usize])
        } else {
            None
        }
    };

    // Detect single-use integer `Cmp + BranchIf` pairs for fused `CMP + Jcc` lowering.
    let mut use_counts: Vec<u32> = vec![0; f.ops.len()];
    for bb in &f.blocks {
        for &vid in &bb.insts {
            let op = f.ops[vid as usize];
            let mut mark = |u: ValueId| {
                if (u as usize) < use_counts.len() {
                    use_counts[u as usize] += 1;
                }
            };
            match op.opcode {
                OpCode::Move if op.flags == 0 => mark(op.b),
                OpCode::Neg | OpCode::Not | OpCode::Ret | OpCode::ClaimWrap => mark(op.a),
                OpCode::Add
                | OpCode::Sub
                | OpCode::Mul
                | OpCode::Div
                | OpCode::Rem
                | OpCode::BitAnd
                | OpCode::BitOr
                | OpCode::BitXor
                | OpCode::Shl
                | OpCode::Shr
                | OpCode::Eq
                | OpCode::NotEq
                | OpCode::Lt
                | OpCode::LtEq
                | OpCode::Gt
                | OpCode::GtEq
                | OpCode::And
                | OpCode::Or
                | OpCode::ArrayGet => {
                    mark(op.a);
                    mark(op.b);
                }
                OpCode::BranchIf => mark(f.branches[op.a as usize].cond),
                OpCode::Call | OpCode::EffectCall => {
                    for &a in &f.calls[op.a as usize].args {
                        mark(a);
                    }
                }
                OpCode::ArrayLit => {
                    for &e in &f.arrays[op.a as usize] {
                        mark(e);
                    }
                }
                OpCode::VerifyOr => {
                    let v = &f.verifies[op.a as usize];
                    mark(v.claim);
                    mark(v.fallback);
                    for &c in &v.captures {
                        mark(c);
                    }
                }
                _ => {}
            }
        }
    }
    let mut fused_cmps: std::collections::BTreeSet<ValueId> = std::collections::BTreeSet::new();
    for bb in &f.blocks {
        if bb.insts.len() >= 2 {
            let cv = bb.insts[bb.insts.len() - 2];
            let bv = bb.insts[bb.insts.len() - 1];
            let cop = f.ops[cv as usize];
            let bop = f.ops[bv as usize];
            if bop.opcode == OpCode::BranchIf
                && f.branches[bop.a as usize].cond == cv
                && use_counts[cv as usize] == 1
                && matches!(
                    cop.opcode,
                    OpCode::Eq
                        | OpCode::NotEq
                        | OpCode::Lt
                        | OpCode::LtEq
                        | OpCode::Gt
                        | OpCode::GtEq
                )
                && !is_f64(cop.a)
                && !is_f64(cop.b)
            {
                fused_cmps.insert(cv);
            }
        }
    }

    // Branchless `CMOVcc` diamond if-conversion: detect `BranchIf(cond, then_bb, else_bb)` where
    // both arms store a pure value (constant or existing local/SSA value) to the same slot and jump
    // to `merge_bb`, converting the diamond into `CMOV<inv_cc> rax, rcx` + store + jump `merge_bb`.
    let mut pred_counts: BTreeMap<BlockId, usize> = BTreeMap::new();
    for bb in &f.blocks {
        for &vid in &bb.insts {
            let op = f.ops[vid as usize];
            if op.opcode == OpCode::Jump {
                *pred_counts.entry(op.a).or_insert(0) += 1;
            } else if op.opcode == OpCode::BranchIf {
                let br = &f.branches[op.a as usize];
                *pred_counts.entry(br.then_bb).or_insert(0) += 1;
                *pred_counts.entry(br.else_bb).or_insert(0) += 1;
            }
        }
    }
    // Map `branch_vid -> (slot, then_val_or_const, else_val_or_const, merge_bb)`
    enum CmovArm {
        Const(i64),
        Slot(u32),
        Val(ValueId),
    }
    let parse_cmov_arm = |bb_id: BlockId| -> Option<(u32, CmovArm, BlockId)> {
        if pred_counts.get(&bb_id).copied().unwrap_or(0) != 1 {
            return None;
        }
        let bb = f.blocks.get(bb_id as usize)?;
        if bb.insts.len() == 2 {
            let m = f.ops[bb.insts[0] as usize];
            let j = f.ops[bb.insts[1] as usize];
            if m.opcode == OpCode::Move && m.flags == 0 && j.opcode == OpCode::Jump {
                return Some((m.a, CmovArm::Val(m.b), j.a));
            }
        } else if bb.insts.len() == 3 {
            let p = f.ops[bb.insts[0] as usize];
            let m = f.ops[bb.insts[1] as usize];
            let j = f.ops[bb.insts[2] as usize];
            if m.opcode == OpCode::Move
                && m.flags == 0
                && m.b == bb.insts[0]
                && j.opcode == OpCode::Jump
            {
                if p.opcode == OpCode::ConstInt {
                    return Some((m.a, CmovArm::Const(f.int_pool[p.a as usize]), j.a));
                }
                if p.opcode == OpCode::Move && p.flags == 1 {
                    return Some((m.a, CmovArm::Slot(p.a), j.a));
                }
            }
        }
        None
    };
    let mut cmov_diamonds: BTreeMap<ValueId, (u32, CmovArm, CmovArm, BlockId)> = BTreeMap::new();
    let mut cmov_skipped_bbs: std::collections::BTreeSet<BlockId> =
        std::collections::BTreeSet::new();
    for bb in &f.blocks {
        if let Some(&bv) = bb.insts.last() {
            let bop = f.ops[bv as usize];
            if bop.opcode == OpCode::BranchIf {
                let br = &f.branches[bop.a as usize];
                if br.then_bb != br.else_bb {
                    if let (Some((ts, tv, tm)), Some((es, ev, em))) =
                        (parse_cmov_arm(br.then_bb), parse_cmov_arm(br.else_bb))
                    {
                        if ts == es && tm == em {
                            cmov_diamonds.insert(bv, (ts, tv, ev, tm));
                            cmov_skipped_bbs.insert(br.then_bb);
                            cmov_skipped_bbs.insert(br.else_bb);
                        }
                    }
                }
            }
        }
    }

    for (bi, bb) in f.blocks.iter().enumerate() {
        if cmov_skipped_bbs.contains(&bb.id) {
            continue;
        }
        let next_bb_id = f
            .blocks
            .get(bi + 1..)
            .and_then(|rest| rest.iter().find(|nb| !cmov_skipped_bbs.contains(&nb.id)))
            .map(|nb| nb.id);
        bb_starts.insert(bb.id, code.len());
        for &vid in &bb.insts {
            if fused_cmps.contains(&vid) {
                continue;
            }
            let op = f.ops[vid as usize];
            match op.opcode {
                OpCode::Nop | OpCode::Param => {}
                OpCode::ConstInt => {
                    movabs_rax(code, f.int_pool[op.a as usize] as u64);
                    store_val_rax(code, vid);
                }
                OpCode::ConstBool => {
                    movabs_rax(code, u64::from(op.a != 0));
                    store_val_rax(code, vid);
                }
                OpCode::ConstFloat => {
                    movabs_rax(code, f.float_pool[op.a as usize].to_bits());
                    store_val_rax(code, vid);
                }
                OpCode::ConstStr => {
                    let s = &f.str_pool[op.a as usize];
                    let off = rodata.len();
                    rodata.extend_from_slice(s.as_bytes());
                    rodata.push(b'\n');
                    str_vals.insert(vid, (off, rodata.len() - off));
                    raw_str_vals.insert(vid, s.clone());
                }
                OpCode::Move => {
                    if op.flags == 0 {
                        if let Some(&s) = str_vals.get(&op.b) {
                            str_vals.insert(vid, s);
                        }
                        if let Some(rs) = raw_str_vals.get(&op.b).cloned() {
                            slot_raw_strs.insert(op.a, rs.clone());
                            raw_str_vals.insert(vid, rs);
                        }
                        if let Some(sreg) = regalloc.slot_reg_of(op.a) {
                            load_val_reg(code, sreg, op.b);
                            store_val_reg(code, sreg, vid);
                        } else {
                            load_val_rax(code, op.b);
                            store_rax(code, slot_disp(op.a));
                            store_val_rax(code, vid);
                        }
                    } else {
                        if let Some(rs) = slot_raw_strs.get(&op.a).cloned() {
                            raw_str_vals.insert(vid, rs);
                        }
                        if let Some(sreg) = regalloc.slot_reg_of(op.a) {
                            store_val_reg(code, sreg, vid);
                        } else {
                            load_rax(code, slot_disp(op.a));
                            store_val_rax(code, vid);
                        }
                    }
                }
                OpCode::Neg => {
                    load_val_rax(code, op.a);
                    if op.ty == IrType::F64 {
                        code.extend_from_slice(&[0x48, 0xB9]); // movabs rcx, sign bit
                        code.extend_from_slice(&0x8000_0000_0000_0000u64.to_le_bytes());
                        code.extend_from_slice(&[0x48, 0x31, 0xC8]); // xor rax, rcx
                    } else {
                        code.extend_from_slice(&[0x48, 0xF7, 0xD8]); // neg rax
                    }
                    store_val_rax(code, vid);
                }
                OpCode::Not => {
                    load_val_rax(code, op.a);
                    code.extend_from_slice(&[
                        0x48, 0x85, 0xC0, 0x0F, 0x94, 0xC0, 0x48, 0x0F, 0xB6, 0xC0,
                    ]);
                    store_val_rax(code, vid);
                }
                OpCode::Add | OpCode::Sub | OpCode::Mul | OpCode::Div | OpCode::Rem => {
                    if op.ty == IrType::F64 {
                        load_val_rax(code, op.a);
                        load_val_rcx(code, op.b);
                        let sse = match op.opcode {
                            OpCode::Add => 0x58,
                            OpCode::Sub => 0x5C,
                            OpCode::Mul => 0x59,
                            OpCode::Div => 0x5E,
                            _ => {
                                return Err(format!(
                                    "`%` on f64 is not supported on x86_64 (in `{}`)",
                                    f.name
                                ))
                            }
                        };
                        movq_xmm0_rax(code);
                        code.extend_from_slice(&[0x66, 0x48, 0x0F, 0x6E, 0xC9]); // movq xmm1, rcx
                        code.extend_from_slice(&[0xF2, 0x0F, sse, 0xC1]); // op xmm0, xmm1
                        code.extend_from_slice(&[0x66, 0x48, 0x0F, 0x7E, 0xC0]);
                    // movq rax, xmm0
                    } else if matches!(op.opcode, OpCode::Add | OpCode::Sub)
                        && const_i64(op.b).is_some_and(|v| i32::try_from(v).is_ok())
                    {
                        load_val_rax(code, op.a);
                        let imm = const_i64(op.b).unwrap();
                        let ext = if op.opcode == OpCode::Add { 0xC0 } else { 0xE8 };
                        if let Ok(imm8) = i8::try_from(imm) {
                            code.extend_from_slice(&[0x48, 0x83, ext, imm8 as u8]);
                        } else {
                            code.extend_from_slice(&[0x48, 0x81, ext]);
                            code.extend_from_slice(&(imm as i32).to_le_bytes());
                        }
                    } else {
                        load_val_rax(code, op.a);
                        load_val_rcx(code, op.b);
                        match op.opcode {
                            OpCode::Add => code.extend_from_slice(&[0x48, 0x01, 0xC8]),
                            OpCode::Sub => code.extend_from_slice(&[0x48, 0x29, 0xC8]),
                            OpCode::Mul => code.extend_from_slice(&[0x48, 0x0F, 0xAF, 0xC1]),
                            OpCode::Div => code.extend_from_slice(&[0x48, 0x99, 0x48, 0xF7, 0xF9]),
                            _ => code.extend_from_slice(&[
                                0x48, 0x99, 0x48, 0xF7, 0xF9, 0x48, 0x89, 0xD0,
                            ]),
                        }
                    }
                    store_val_rax(code, vid);
                }
                OpCode::And
                | OpCode::Or
                | OpCode::BitAnd
                | OpCode::BitOr
                | OpCode::BitXor
                | OpCode::Shl
                | OpCode::Shr => {
                    load_val_rax(code, op.a);
                    load_val_rcx(code, op.b);
                    match op.opcode {
                        OpCode::And | OpCode::BitAnd => code.extend_from_slice(&[0x48, 0x21, 0xC8]),
                        OpCode::Or | OpCode::BitOr => code.extend_from_slice(&[0x48, 0x09, 0xC8]),
                        OpCode::BitXor => code.extend_from_slice(&[0x48, 0x31, 0xC8]), // xor rax, rcx
                        OpCode::Shl => code.extend_from_slice(&[0x48, 0xD3, 0xE0]), // shl rax, cl
                        _ => code.extend_from_slice(&[0x48, 0xD3, 0xE8]),           // shr rax, cl
                    }
                    store_val_rax(code, vid);
                }
                OpCode::Eq
                | OpCode::NotEq
                | OpCode::Lt
                | OpCode::LtEq
                | OpCode::Gt
                | OpCode::GtEq => {
                    load_val_rax(code, op.a);
                    load_val_rcx(code, op.b);
                    if is_f64(op.a) || is_f64(op.b) {
                        movq_xmm0_rax(code);
                        code.extend_from_slice(&[0x66, 0x48, 0x0F, 0x6E, 0xC9]); // movq xmm1, rcx
                                                                                 // Ordered compares are false for NaN; `!=` is true for NaN.
                        match op.opcode {
                            OpCode::Gt | OpCode::GtEq => {
                                code.extend_from_slice(&[0x66, 0x0F, 0x2E, 0xC1]); // ucomisd xmm0, xmm1
                                let cc = if op.opcode == OpCode::Gt { 0x97 } else { 0x93 }; // seta/setae
                                code.extend_from_slice(&[0x0F, cc, 0xC0]);
                            }
                            OpCode::Lt | OpCode::LtEq => {
                                code.extend_from_slice(&[0x66, 0x0F, 0x2E, 0xC8]); // ucomisd xmm1, xmm0
                                let cc = if op.opcode == OpCode::Lt { 0x97 } else { 0x93 };
                                code.extend_from_slice(&[0x0F, cc, 0xC0]);
                            }
                            OpCode::Eq => {
                                code.extend_from_slice(&[0x66, 0x0F, 0x2E, 0xC1]);
                                code.extend_from_slice(&[
                                    0x0F, 0x94, 0xC0, 0x0F, 0x9B, 0xC1, 0x20, 0xC8,
                                ]); // sete al; setnp cl; and al,cl
                            }
                            _ => {
                                code.extend_from_slice(&[0x66, 0x0F, 0x2E, 0xC1]);
                                code.extend_from_slice(&[
                                    0x0F, 0x95, 0xC0, 0x0F, 0x9A, 0xC1, 0x08, 0xC8,
                                ]); // setne al; setp cl; or al,cl
                            }
                        }
                    } else {
                        code.extend_from_slice(&[0x48, 0x39, 0xC8]); // cmp rax, rcx
                        let cc = match op.opcode {
                            OpCode::Eq => 0x94,
                            OpCode::NotEq => 0x95,
                            OpCode::Lt => 0x9C,
                            OpCode::GtEq => 0x9D,
                            OpCode::LtEq => 0x9E,
                            _ => 0x9F,
                        };
                        code.extend_from_slice(&[0x0F, cc, 0xC0]);
                    }
                    code.extend_from_slice(&[0x48, 0x0F, 0xB6, 0xC0]); // movzx rax, al
                    store_val_rax(code, vid);
                }
                OpCode::ClaimWrap => {
                    load_val_rax(code, op.a);
                    store_val_rax(code, vid);
                }
                OpCode::VerifyOr => {
                    let v = &f.verifies[op.a as usize];
                    if 1 + v.captures.len() > 6 {
                        return Err(format!(
                            "verify_or predicate `{}` has more than 5 captures (x86_64 backend limit)",
                            v.pred_fn
                        ));
                    }
                    load_val_reg(code, 7, v.claim); // mov rdi, claim
                    for (i, &cid) in v.captures.iter().enumerate() {
                        let (rr, rb) = arg_regs[1 + i];
                        load_val_reg(code, ((rr) << 3) | (rb), cid);
                    }
                    call_rel32(code, patches, PatchTarget::Func(v.pred_fn.clone()));
                    load_val_rcx(code, v.fallback);
                    load_val_reg(code, 2, v.claim); // mov rdx, claim
                    code.extend_from_slice(&[0x48, 0x85, 0xC0]); // test rax, rax
                    code.extend_from_slice(&[0x48, 0x0F, 0x44, 0xD1]); // cmovz rdx, rcx
                    code.extend_from_slice(&[0x48, 0x89, 0xD0]); // mov rax, rdx
                    store_val_rax(code, vid);
                }
                OpCode::ArrayLit => {
                    let elems = &f.arrays[op.a as usize];
                    let n = elems.len();
                    for (i, &e) in elems.iter().enumerate() {
                        load_val_rax(code, e);
                        store_rax(code, -(((k0 + arr_cursor + n - i) * 8) as i32));
                    }
                    let base = -(((k0 + arr_cursor + n) * 8) as i32);
                    arr_cursor += n;
                    code.extend_from_slice(&[0x48, 0x8D, 0x85]); // lea rax, [rbp+disp32]
                    code.extend_from_slice(&base.to_le_bytes());
                    store_val_rax(code, vid);
                }
                OpCode::ArrayGet => {
                    load_val_rax(code, op.a);
                    load_val_rcx(code, op.b);
                    code.extend_from_slice(&[0x48, 0x8B, 0x04, 0xC8]); // mov rax, [rax+rcx*8]
                    store_val_rax(code, vid);
                }
                OpCode::Call | OpCode::EffectCall => {
                    let c = &f.calls[op.a as usize];
                    match c.callee.as_str() {
                        "arena_new" | "place_sram" | "place_dram" if c.args.len() == 1 => {
                            let cap_op = f.ops[c.args[0] as usize];
                            let cap = f.int_pool[cap_op.a as usize].max(0) as usize;
                            let n = 2 + cap;
                            let base = -(((k0 + arena_cursor + n) * 8) as i32);
                            arena_cursor += n;
                            code.extend_from_slice(&[0x48, 0x8D, 0x85]); // lea rax, [rbp+disp32]
                            code.extend_from_slice(&base.to_le_bytes());
                            code.extend_from_slice(&[0x48, 0xC7, 0x00, 0, 0, 0, 0]); // mov qword [rax], 0
                            load_val_rcx(code, c.args[0]);
                            code.extend_from_slice(&[0x48, 0x89, 0x48, 0x08]); // mov [rax+8], rcx
                            store_val_rax(code, vid);
                        }
                        "arena_push" | "place_push" if c.args.len() == 2 => {
                            load_val_rax(code, c.args[0]);
                            load_val_rcx(code, c.args[1]);
                            code.extend_from_slice(&[0x48, 0x8B, 0x10]); // mov rdx, [rax]
                            code.extend_from_slice(&[0x48, 0x89, 0x4C, 0xD0, 0x10]); // mov [rax+rdx*8+16], rcx
                            code.extend_from_slice(&[0x48, 0x8D, 0x4A, 0x01]); // lea rcx, [rdx+1]
                            code.extend_from_slice(&[0x48, 0x89, 0x08]); // mov [rax], rcx
                            code.extend_from_slice(&[0x48, 0x89, 0xD0]); // mov rax, rdx
                            store_val_rax(code, vid);
                        }
                        "arena_get" | "place_get" if c.args.len() == 2 => {
                            load_val_rax(code, c.args[0]);
                            load_val_rcx(code, c.args[1]);
                            code.extend_from_slice(&[0x48, 0x8B, 0x44, 0xC8, 0x10]); // mov rax, [rax+rcx*8+16]
                            store_val_rax(code, vid);
                        }
                        "arena_set" | "place_set" if c.args.len() == 3 => {
                            load_val_rax(code, c.args[0]);
                            load_val_rcx(code, c.args[1]);
                            load_val_reg(code, 2, c.args[2]); // mov rdx, val
                            code.extend_from_slice(&[0x48, 0x89, 0x54, 0xC8, 0x10]);
                            // mov [rax+rcx*8+16], rdx
                        }
                        "arena_len" | "place_len" if c.args.len() == 1 => {
                            load_val_rax(code, c.args[0]);
                            code.extend_from_slice(&[0x48, 0x8B, 0x00]); // mov rax, [rax]
                            store_val_rax(code, vid);
                        }
                        "arena_cap" | "place_cap" if c.args.len() == 1 => {
                            load_val_rax(code, c.args[0]);
                            code.extend_from_slice(&[0x48, 0x8B, 0x40, 0x08]); // mov rax, [rax+8]
                            store_val_rax(code, vid);
                        }
                        "arena_reset" | "place_reset" if c.args.len() == 1 => {
                            load_val_rax(code, c.args[0]);
                            code.extend_from_slice(&[0x48, 0xC7, 0x00, 0, 0, 0, 0]);
                            // mov qword [rax], 0
                        }
                        "place_dma_copy" if c.args.len() == 2 => {
                            load_val_reg(code, 8, c.args[0]); // mov r8, dst
                            load_val_reg(code, 9, c.args[1]); // mov r9, src
                            code.extend_from_slice(&[0x49, 0x8B, 0x09]); // mov rcx, [r9] (src.len)
                            code.extend_from_slice(&[0x49, 0x8B, 0x50, 0x08]); // mov rdx, [r8+8] (dst.cap)
                            code.extend_from_slice(&[0x48, 0x39, 0xD1]); // cmp rcx, rdx
                            code.extend_from_slice(&[0x48, 0x0F, 0x47, 0xCA]); // cmova rcx, rdx (count)
                            code.extend_from_slice(&[0x49, 0x89, 0x08]); // mov [r8], rcx
                            code.extend_from_slice(&[0x48, 0x89, 0xC8]); // mov rax, rcx
                            code.extend_from_slice(&[0x49, 0x8D, 0x78, 0x10]); // lea rdi, [r8+16]
                            code.extend_from_slice(&[0x49, 0x8D, 0x71, 0x10]); // lea rsi, [r9+16]
                            code.extend_from_slice(&[0xFC, 0xF3, 0x48, 0xA5]); // cld; rep movsq
                            store_val_rax(code, vid);
                        }
                        "arena_free" | "place_free" if c.args.len() == 1 => {}
                        "budget_new" if c.args.len() == 1 => {
                            let base = -(((k0 + arena_cursor + 1) * 8) as i32);
                            arena_cursor += 1;
                            code.extend_from_slice(&[0x48, 0x8D, 0x85]); // lea rax, [rbp+disp32]
                            code.extend_from_slice(&base.to_le_bytes());
                            load_val_rcx(code, c.args[0]);
                            code.extend_from_slice(&[0x48, 0x89, 0x08]); // mov [rax], rcx
                            store_val_rax(code, vid);
                        }
                        "budget_remaining" if c.args.len() == 1 => {
                            load_val_rax(code, c.args[0]);
                            code.extend_from_slice(&[0x48, 0x8B, 0x00]); // mov rax, [rax]
                            store_val_rax(code, vid);
                        }
                        "budget_try_spend" if c.args.len() == 2 => {
                            // r8 = ptr, rcx = cost, rdx = rem
                            load_val_reg(code, 8, c.args[0]); // mov r8, ptr
                            load_val_rcx(code, c.args[1]); // mov rcx, cost
                            code.extend_from_slice(&[0x49, 0x8B, 0x10]); // mov rdx, [r8]
                            code.extend_from_slice(&[0x48, 0x89, 0xD0]); // mov rax, rdx
                            code.extend_from_slice(&[0x48, 0x29, 0xC8]); // sub rax, rcx (rem - cost)
                            code.extend_from_slice(&[0x48, 0x39, 0xD1]); // cmp rcx, rdx (cost vs rem)
                            code.extend_from_slice(&[0x48, 0x0F, 0x4F, 0xC2]); // cmovg rax, rdx
                            code.extend_from_slice(&[0x49, 0x89, 0x00]); // mov [r8], rax
                            code.extend_from_slice(&[0x0F, 0x9E, 0xC0]); // setle al
                            code.extend_from_slice(&[0x48, 0x0F, 0xB6, 0xC0]); // movzx rax, al
                            store_val_rax(code, vid);
                        }
                        "budget_close" if c.args.len() == 1 => {}
                        "i64_to_f64" if c.args.len() == 1 => {
                            load_val_rax(code, c.args[0]);
                            code.extend_from_slice(&[0xF2, 0x48, 0x0F, 0x2A, 0xC0]); // cvtsi2sd xmm0, rax
                            code.extend_from_slice(&[0x66, 0x48, 0x0F, 0x7E, 0xC0]); // movq rax, xmm0
                            store_val_rax(code, vid);
                        }
                        "f64_to_i64" if c.args.len() == 1 => {
                            load_val_rax(code, c.args[0]);
                            movq_xmm0_rax(code);
                            code.extend_from_slice(&[0xF2, 0x48, 0x0F, 0x2C, 0xC0]); // cvttsd2si rax, xmm0
                            store_val_rax(code, vid);
                        }
                        "print_i64" if c.args.len() == 1 => {
                            load_val_reg(code, 7, c.args[0]);
                            call_rel32(code, patches, PatchTarget::Func(PRINT_I64.into()));
                        }
                        "print_str" if c.args.len() == 1 => {
                            let (off, len) = *str_vals.get(&c.args[0]).ok_or_else(|| {
                                format!(
                                    "`print_str` in `{}` needs a string literal argument",
                                    f.name
                                )
                            })?;
                            code.extend_from_slice(&[0xBF, 1, 0, 0, 0]); // mov edi, 1
                            code.extend_from_slice(&[0x48, 0x8D, 0x35]); // lea rsi, [rip+disp32]
                            let d = code.len();
                            code.extend_from_slice(&0i32.to_le_bytes());
                            patches.push(Rel32Patch {
                                disp32_off: d,
                                next_rip: code.len(),
                                target: PatchTarget::Rodata(off),
                            });
                            code.push(0xBA); // mov edx, len
                            code.extend_from_slice(&(len as u32).to_le_bytes());
                            code.extend_from_slice(&[0xB8, 1, 0, 0, 0, 0x0F, 0x05]);
                            // mov eax,1; syscall
                        }
                        "fs_exists" | "fs_write_str" | "fs_read_len" | "fs_read_byte"
                        | "fs_read_arena_u8" | "fs_write_arena_u32" => {
                            // Native Linux x86_64 POSIX `!FS` syscalls (`0x0F 0x05`, zero libc!)
                            let resolve_str = |v: ValueId| -> Option<String> {
                                if let Some(s) = raw_str_vals.get(&v) {
                                    return Some(s.clone());
                                }
                                let sop = f.ops[v as usize];
                                if sop.opcode == OpCode::ConstStr {
                                    return Some(f.str_pool[sop.a as usize].clone());
                                }
                                if sop.opcode == OpCode::Move && sop.flags == 1 {
                                    return slot_raw_strs.get(&sop.a).cloned();
                                }
                                None
                            };
                            let intern_cstr = |rodata: &mut Vec<u8>, s: &str| -> (usize, usize) {
                                let off = rodata.len();
                                rodata.extend_from_slice(s.as_bytes());
                                rodata.push(0);
                                (off, s.len())
                            };
                            match c.callee.as_str() {
                                "fs_exists" if c.args.len() == 1 => {
                                    if let Some(path) = resolve_str(c.args[0]) {
                                        let (poff, _) = intern_cstr(rodata, &path);
                                        code.extend_from_slice(&[0x48, 0x8D, 0x3D]); // lea rdi, [rip+disp32]
                                        let d = code.len();
                                        code.extend_from_slice(&0i32.to_le_bytes());
                                        patches.push(Rel32Patch {
                                            disp32_off: d,
                                            next_rip: code.len(),
                                            target: PatchTarget::Rodata(poff),
                                        });
                                        code.extend_from_slice(&[0xBE, 0, 0, 0, 0]); // mov esi, 0 (F_OK)
                                        code.extend_from_slice(&[0xB8, 21, 0, 0, 0, 0x0F, 0x05]); // SYS_access
                                        code.extend_from_slice(&[
                                            0x48, 0x85, 0xC0, 0x0F, 0x94, 0xC0, 0x48, 0x0F, 0xB6,
                                            0xC0,
                                        ]); // rax = (rax == 0)
                                    } else {
                                        movabs_rax(code, 0);
                                    }
                                    store_val_rax(code, vid);
                                }
                                "fs_write_str" if c.args.len() == 2 => {
                                    if let (Some(path), Some(content)) =
                                        (resolve_str(c.args[0]), resolve_str(c.args[1]))
                                    {
                                        let (poff, _) = intern_cstr(rodata, &path);
                                        let (coff, clen) = intern_cstr(rodata, &content);
                                        code.extend_from_slice(&[0x48, 0x8D, 0x3D]); // lea rdi, [rip+disp32]
                                        let dp = code.len();
                                        code.extend_from_slice(&0i32.to_le_bytes());
                                        patches.push(Rel32Patch {
                                            disp32_off: dp,
                                            next_rip: code.len(),
                                            target: PatchTarget::Rodata(poff),
                                        });
                                        // Linux O_WRONLY|O_CREAT|O_TRUNC = 1 | 64 | 512 = 577 (0x241)
                                        code.push(0xBE);
                                        code.extend_from_slice(&577u32.to_le_bytes());
                                        code.push(0xBA);
                                        code.extend_from_slice(&0o644u32.to_le_bytes());
                                        code.extend_from_slice(&[0xB8, 2, 0, 0, 0, 0x0F, 0x05]); // SYS_open
                                                                                                 // test rax, rax; js err
                                        code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x88]);
                                        let js_err = code.len();
                                        code.extend_from_slice(&0i32.to_le_bytes());
                                        code.extend_from_slice(&[0x49, 0x89, 0xC0]); // mov r8, rax (fd)
                                        code.extend_from_slice(&[0x4C, 0x89, 0xC7]); // mov rdi, r8
                                        code.extend_from_slice(&[0x48, 0x8D, 0x35]); // lea rsi, [rip+disp32]
                                        let dc = code.len();
                                        code.extend_from_slice(&0i32.to_le_bytes());
                                        patches.push(Rel32Patch {
                                            disp32_off: dc,
                                            next_rip: code.len(),
                                            target: PatchTarget::Rodata(coff),
                                        });
                                        code.push(0xBA);
                                        code.extend_from_slice(&(clen as u32).to_le_bytes());
                                        code.extend_from_slice(&[0xB8, 1, 0, 0, 0, 0x0F, 0x05]); // SYS_write
                                        code.extend_from_slice(&[0x49, 0x89, 0xC1]); // mov r9, rax (written)
                                        code.extend_from_slice(&[0x4C, 0x89, 0xC7]); // mov rdi, r8
                                        code.extend_from_slice(&[0xB8, 3, 0, 0, 0, 0x0F, 0x05]); // SYS_close
                                        code.extend_from_slice(&[0x4C, 0x89, 0xC8]); // mov rax, r9
                                        code.push(0xE9);
                                        let j_done = code.len();
                                        code.extend_from_slice(&0i32.to_le_bytes());
                                        let err_rip = code.len();
                                        let disp_e = (err_rip as i64 - (js_err as i64 + 4)) as i32;
                                        code[js_err..js_err + 4]
                                            .copy_from_slice(&disp_e.to_le_bytes());
                                        movabs_rax(code, (-1i64) as u64);
                                        let done_rip = code.len();
                                        let disp_d = (done_rip as i64 - (j_done as i64 + 4)) as i32;
                                        code[j_done..j_done + 4]
                                            .copy_from_slice(&disp_d.to_le_bytes());
                                    } else {
                                        movabs_rax(code, (-1i64) as u64);
                                    }
                                    store_val_rax(code, vid);
                                }
                                "fs_read_len" | "fs_read_byte" if !c.args.is_empty() => {
                                    let want_byte = c.callee == "fs_read_byte";
                                    if let Some(path) = resolve_str(c.args[0]) {
                                        if want_byte && c.args.len() >= 2 {
                                            load_val_rax(code, c.args[1]);
                                            code.extend_from_slice(&[0x49, 0x89, 0xC3]);
                                            // mov r11, rax (idx)
                                        }
                                        let (poff, _) = intern_cstr(rodata, &path);
                                        code.extend_from_slice(&[0x48, 0x8D, 0x3D]); // lea rdi, [rip+disp32]
                                        let dp = code.len();
                                        code.extend_from_slice(&0i32.to_le_bytes());
                                        patches.push(Rel32Patch {
                                            disp32_off: dp,
                                            next_rip: code.len(),
                                            target: PatchTarget::Rodata(poff),
                                        });
                                        code.extend_from_slice(&[0xBE, 0, 0, 0, 0]); // O_RDONLY
                                        code.extend_from_slice(&[0xBA, 0, 0, 0, 0]);
                                        code.extend_from_slice(&[0xB8, 2, 0, 0, 0, 0x0F, 0x05]); // SYS_open
                                        code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x88]);
                                        let js_err = code.len();
                                        code.extend_from_slice(&0i32.to_le_bytes());
                                        code.extend_from_slice(&[0x49, 0x89, 0xC0]); // mov r8, rax (fd)
                                                                                     // Reserve 4112-byte stack buffer
                                        code.extend_from_slice(&[0x48, 0x81, 0xEC]);
                                        code.extend_from_slice(&4112u32.to_le_bytes());
                                        code.extend_from_slice(&[0x4C, 0x89, 0xC7]); // mov rdi, r8
                                        code.extend_from_slice(&[0x48, 0x89, 0xE6]); // mov rsi, rsp
                                        code.push(0xBA);
                                        code.extend_from_slice(&4096u32.to_le_bytes());
                                        code.extend_from_slice(&[0xB8, 0, 0, 0, 0, 0x0F, 0x05]); // SYS_read
                                        code.extend_from_slice(&[0x49, 0x89, 0xC1]); // mov r9, rax (nread)
                                        if want_byte {
                                            movabs_rax(code, (-1i64) as u64);
                                            code.extend_from_slice(&[0x49, 0x83, 0xFB, 0]); // cmp r11, 0
                                            code.extend_from_slice(&[0x0F, 0x8C]); // jl skip
                                            let jl_skip = code.len();
                                            code.extend_from_slice(&0i32.to_le_bytes());
                                            code.extend_from_slice(&[0x4D, 0x39, 0xCB]); // cmp r11, r9
                                            code.extend_from_slice(&[0x0F, 0x8D]); // jge skip
                                            let jge_skip = code.len();
                                            code.extend_from_slice(&0i32.to_le_bytes());
                                            code.extend_from_slice(&[0x49, 0x89, 0xE2]); // mov r10, rsp
                                            code.extend_from_slice(&[0x4D, 0x01, 0xDA]); // add r10, r11
                                            code.extend_from_slice(&[0x49, 0x0F, 0xB6, 0x02]); // movzx rax, byte ptr [r10]
                                            let skip_rip = code.len();
                                            let d1 =
                                                (skip_rip as i64 - (jl_skip as i64 + 4)) as i32;
                                            let d2 =
                                                (skip_rip as i64 - (jge_skip as i64 + 4)) as i32;
                                            code[jl_skip..jl_skip + 4]
                                                .copy_from_slice(&d1.to_le_bytes());
                                            code[jge_skip..jge_skip + 4]
                                                .copy_from_slice(&d2.to_le_bytes());
                                            code.extend_from_slice(&[0x49, 0x89, 0xC1]);
                                            // mov r9, rax
                                        }
                                        code.extend_from_slice(&[0x48, 0x81, 0xC4]);
                                        code.extend_from_slice(&4112u32.to_le_bytes());
                                        code.extend_from_slice(&[0x4C, 0x89, 0xC7]); // mov rdi, r8
                                        code.extend_from_slice(&[0xB8, 3, 0, 0, 0, 0x0F, 0x05]); // SYS_close
                                        code.extend_from_slice(&[0x4C, 0x89, 0xC8]); // mov rax, r9
                                        code.push(0xE9);
                                        let j_done = code.len();
                                        code.extend_from_slice(&0i32.to_le_bytes());
                                        let err_rip = code.len();
                                        let disp_e = (err_rip as i64 - (js_err as i64 + 4)) as i32;
                                        code[js_err..js_err + 4]
                                            .copy_from_slice(&disp_e.to_le_bytes());
                                        movabs_rax(code, (-1i64) as u64);
                                        let done_rip = code.len();
                                        let disp_d = (done_rip as i64 - (j_done as i64 + 4)) as i32;
                                        code[j_done..j_done + 4]
                                            .copy_from_slice(&disp_d.to_le_bytes());
                                    } else {
                                        movabs_rax(code, (-1i64) as u64);
                                    }
                                    store_val_rax(code, vid);
                                }
                                "fs_read_arena_u8" if c.args.len() == 2 => {
                                    if let Some(path) = resolve_str(c.args[0]) {
                                        load_val_rax(code, c.args[1]);
                                        code.extend_from_slice(&[0x49, 0x89, 0xC3]); // mov r11, rax (arena ptr)
                                        let (poff, _) = intern_cstr(rodata, &path);
                                        code.extend_from_slice(&[0x48, 0x8D, 0x3D]); // lea rdi, [rip+disp32]
                                        let dp = code.len();
                                        code.extend_from_slice(&0i32.to_le_bytes());
                                        patches.push(Rel32Patch {
                                            disp32_off: dp,
                                            next_rip: code.len(),
                                            target: PatchTarget::Rodata(poff),
                                        });
                                        code.extend_from_slice(&[0xBE, 0, 0, 0, 0]); // O_RDONLY
                                        code.extend_from_slice(&[0xBA, 0, 0, 0, 0]);
                                        code.extend_from_slice(&[0xB8, 2, 0, 0, 0, 0x0F, 0x05]); // SYS_open
                                        code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x88]);
                                        let js_err = code.len();
                                        code.extend_from_slice(&0i32.to_le_bytes());
                                        code.extend_from_slice(&[0x49, 0x89, 0xC0]); // mov r8, rax (fd)
                                        code.extend_from_slice(&[0x48, 0x81, 0xEC]);
                                        code.extend_from_slice(&4112u32.to_le_bytes());
                                        code.extend_from_slice(&[0x4C, 0x89, 0xC7]); // mov rdi, r8
                                        code.extend_from_slice(&[0x48, 0x89, 0xE6]); // mov rsi, rsp
                                        code.push(0xBA);
                                        code.extend_from_slice(&4096u32.to_le_bytes());
                                        code.extend_from_slice(&[0xB8, 0, 0, 0, 0, 0x0F, 0x05]); // SYS_read
                                        code.extend_from_slice(&[0x49, 0x89, 0xC1]); // mov r9, rax (nread)
                                                                                     // Clamp r9 = min(r9, cap=[r11+8])
                                        code.extend_from_slice(&[0x49, 0x8B, 0x4B, 0x08]); // mov rcx, [r11+8]
                                        code.extend_from_slice(&[0x49, 0x39, 0xC9]); // cmp r9, rcx
                                        code.extend_from_slice(&[0x4C, 0x0F, 0x4F, 0xC9]); // cmovg r9, rcx
                                                                                           // Store new len: mov [r11], r9
                                        code.extend_from_slice(&[0x4D, 0x89, 0x0B]);
                                        // Loop rcx = 0..r9: byte from [rsp+rcx] -> [r11+rcx*8+16]
                                        code.extend_from_slice(&[0x48, 0x31, 0xC9]); // xor rcx, rcx
                                        let loop_hdr = code.len();
                                        code.extend_from_slice(&[0x4C, 0x39, 0xC9]); // cmp rcx, r9
                                        code.extend_from_slice(&[0x0F, 0x8D]); // jge loop_end
                                        let jge_end = code.len();
                                        code.extend_from_slice(&0i32.to_le_bytes());
                                        code.extend_from_slice(&[0x49, 0x89, 0xE2]); // mov r10, rsp
                                        code.extend_from_slice(&[0x49, 0x01, 0xCA]); // add r10, rcx
                                        code.extend_from_slice(&[0x49, 0x0F, 0xB6, 0x02]); // movzx rax, byte ptr [r10]
                                        code.extend_from_slice(&[0x49, 0x89, 0x44, 0xCB, 0x10]); // mov [r11+rcx*8+16], rax
                                        code.extend_from_slice(&[0x48, 0x83, 0xC1, 0x01]); // add rcx, 1
                                        code.push(0xE9);
                                        let back_off = code.len();
                                        let disp_b =
                                            (loop_hdr as i64 - (back_off as i64 + 4)) as i32;
                                        code.extend_from_slice(&disp_b.to_le_bytes());
                                        let loop_end = code.len();
                                        let disp_l =
                                            (loop_end as i64 - (jge_end as i64 + 4)) as i32;
                                        code[jge_end..jge_end + 4]
                                            .copy_from_slice(&disp_l.to_le_bytes());
                                        code.extend_from_slice(&[0x48, 0x81, 0xC4]);
                                        code.extend_from_slice(&4112u32.to_le_bytes());
                                        code.extend_from_slice(&[0x4C, 0x89, 0xC7]); // mov rdi, r8
                                        code.extend_from_slice(&[0xB8, 3, 0, 0, 0, 0x0F, 0x05]); // SYS_close
                                        code.extend_from_slice(&[0x4C, 0x89, 0xC8]); // mov rax, r9
                                        code.push(0xE9);
                                        let j_done = code.len();
                                        code.extend_from_slice(&0i32.to_le_bytes());
                                        let err_rip = code.len();
                                        let disp_e = (err_rip as i64 - (js_err as i64 + 4)) as i32;
                                        code[js_err..js_err + 4]
                                            .copy_from_slice(&disp_e.to_le_bytes());
                                        movabs_rax(code, (-1i64) as u64);
                                        let done_rip = code.len();
                                        let disp_d = (done_rip as i64 - (j_done as i64 + 4)) as i32;
                                        code[j_done..j_done + 4]
                                            .copy_from_slice(&disp_d.to_le_bytes());
                                    } else {
                                        movabs_rax(code, (-1i64) as u64);
                                    }
                                    store_val_rax(code, vid);
                                }
                                "fs_write_arena_u32" if c.args.len() == 2 => {
                                    if let Some(path) = resolve_str(c.args[0]) {
                                        load_val_rax(code, c.args[1]);
                                        code.extend_from_slice(&[0x49, 0x89, 0xC3]); // mov r11, rax (arena ptr)
                                        let (poff, _) = intern_cstr(rodata, &path);
                                        code.extend_from_slice(&[0x48, 0x8D, 0x3D]); // lea rdi, [rip+disp32]
                                        let dp = code.len();
                                        code.extend_from_slice(&0i32.to_le_bytes());
                                        patches.push(Rel32Patch {
                                            disp32_off: dp,
                                            next_rip: code.len(),
                                            target: PatchTarget::Rodata(poff),
                                        });
                                        code.push(0xBE);
                                        code.extend_from_slice(&577u32.to_le_bytes());
                                        code.push(0xBA);
                                        code.extend_from_slice(&0o644u32.to_le_bytes());
                                        code.extend_from_slice(&[0xB8, 2, 0, 0, 0, 0x0F, 0x05]); // SYS_open
                                        code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x88]);
                                        let js_err = code.len();
                                        code.extend_from_slice(&0i32.to_le_bytes());
                                        code.extend_from_slice(&[0x49, 0x89, 0xC0]); // mov r8, rax (fd)
                                                                                     // Load len=[r11], clamp to <= 1024
                                        code.extend_from_slice(&[0x4D, 0x8B, 0x0B]); // mov r9, [r11]
                                        movabs_rax(code, 1024);
                                        code.extend_from_slice(&[0x49, 0x39, 0xC1]); // cmp r9, rax
                                        code.extend_from_slice(&[0x4C, 0x0F, 0x4F, 0xC8]); // cmovg r9, rax
                                        code.extend_from_slice(&[0x48, 0x81, 0xEC]);
                                        code.extend_from_slice(&4112u32.to_le_bytes());
                                        // Pack u32 words into stack buffer [rsp + rcx*4]
                                        code.extend_from_slice(&[0x48, 0x31, 0xC9]); // xor rcx, rcx
                                        code.extend_from_slice(&[0x49, 0x89, 0xE2]); // mov r10, rsp
                                        let loop_hdr = code.len();
                                        code.extend_from_slice(&[0x4C, 0x39, 0xC9]); // cmp rcx, r9
                                        code.extend_from_slice(&[0x0F, 0x8D]); // jge loop_end
                                        let jge_end = code.len();
                                        code.extend_from_slice(&0i32.to_le_bytes());
                                        code.extend_from_slice(&[0x49, 0x8B, 0x44, 0xCB, 0x10]); // mov rax, [r11+rcx*8+16]
                                        code.extend_from_slice(&[0x49, 0x89, 0x02]); // mov [r10], rax (low 4 bytes kept)
                                        code.extend_from_slice(&[0x49, 0x83, 0xC2, 0x04]); // add r10, 4
                                        code.extend_from_slice(&[0x48, 0x83, 0xC1, 0x01]); // add rcx, 1
                                        code.push(0xE9);
                                        let back_off = code.len();
                                        let disp_b =
                                            (loop_hdr as i64 - (back_off as i64 + 4)) as i32;
                                        code.extend_from_slice(&disp_b.to_le_bytes());
                                        let loop_end = code.len();
                                        let disp_l =
                                            (loop_end as i64 - (jge_end as i64 + 4)) as i32;
                                        code[jge_end..jge_end + 4]
                                            .copy_from_slice(&disp_l.to_le_bytes());
                                        // SYS_write(r8, rsp, r9 * 4)
                                        code.extend_from_slice(&[0x4C, 0x89, 0xC7]); // mov rdi, r8
                                        code.extend_from_slice(&[0x48, 0x89, 0xE6]); // mov rsi, rsp
                                        code.extend_from_slice(&[0x4C, 0x89, 0xCA]); // mov rdx, r9
                                        code.extend_from_slice(&[0x48, 0xC1, 0xE2, 0x02]); // shl rdx, 2
                                        code.extend_from_slice(&[0xB8, 1, 0, 0, 0, 0x0F, 0x05]); // SYS_write
                                        code.extend_from_slice(&[0x49, 0x89, 0xC1]); // mov r9, rax
                                        code.extend_from_slice(&[0x48, 0x81, 0xC4]);
                                        code.extend_from_slice(&4112u32.to_le_bytes());
                                        code.extend_from_slice(&[0x4C, 0x89, 0xC7]); // mov rdi, r8
                                        code.extend_from_slice(&[0xB8, 3, 0, 0, 0, 0x0F, 0x05]); // SYS_close
                                        code.extend_from_slice(&[0x4C, 0x89, 0xC8]); // mov rax, r9
                                        code.push(0xE9);
                                        let j_done = code.len();
                                        code.extend_from_slice(&0i32.to_le_bytes());
                                        let err_rip = code.len();
                                        let disp_e = (err_rip as i64 - (js_err as i64 + 4)) as i32;
                                        code[js_err..js_err + 4]
                                            .copy_from_slice(&disp_e.to_le_bytes());
                                        movabs_rax(code, (-1i64) as u64);
                                        let done_rip = code.len();
                                        let disp_d = (done_rip as i64 - (j_done as i64 + 4)) as i32;
                                        code[j_done..j_done + 4]
                                            .copy_from_slice(&disp_d.to_le_bytes());
                                    } else {
                                        movabs_rax(code, (-1i64) as u64);
                                    }
                                    store_val_rax(code, vid);
                                }
                                _ => {}
                            }
                        }
                        callee => {
                            if c.args.len() > 6 {
                                return Err(format!("call to `{callee}` has more than 6 arguments (x86_64 backend limit)"));
                            }
                            for (i, &a) in c.args.iter().enumerate() {
                                let (rr, rb) = arg_regs[i];
                                load_val_reg(code, ((rr) << 3) | (rb), a);
                            }
                            call_rel32(code, patches, PatchTarget::Func(callee.to_string()));
                            store_val_rax(code, vid);
                        }
                    }
                }
                OpCode::Jump => {
                    if next_bb_id != Some(op.a) {
                        code.push(0xE9);
                        let d = code.len();
                        code.extend_from_slice(&0i32.to_le_bytes());
                        br_patches.push(BranchPatch {
                            disp32_off: d,
                            next_rip: code.len(),
                            target_bb: op.a,
                        });
                    }
                }
                OpCode::BranchIf => {
                    let br = &f.branches[op.a as usize];
                    if let Some((dst_slot, then_arm, else_arm, merge_bb)) = cmov_diamonds.get(&vid)
                    {
                        // Branchless `CMOV<inv_cc>` diamond if-conversion!
                        // Load `then` into r8, `else` into r9 so `rax`/`rcx` stay free for `CMP`.
                        let emit_arm_into_rax = |code: &mut Vec<u8>, arm: &CmovArm| match arm {
                            CmovArm::Const(c) => movabs_rax(code, *c as u64),
                            CmovArm::Slot(s) => {
                                if let Some(sreg) = regalloc.slot_reg_of(*s) {
                                    code.extend_from_slice(&[
                                        0x48 | ((sreg >> 3) << 2),
                                        0x89,
                                        0xC0 | ((sreg & 7) << 3),
                                    ]);
                                } else {
                                    load_rax(code, slot_disp(*s));
                                }
                            }
                            CmovArm::Val(v) => load_val_rax(code, *v),
                        };
                        emit_arm_into_rax(code, then_arm);
                        code.extend_from_slice(&[0x49, 0x89, 0xC0]); // mov r8, rax
                        emit_arm_into_rax(code, else_arm);
                        code.extend_from_slice(&[0x49, 0x89, 0xC1]); // mov r9, rax

                        let inv_cmov: u8 = if fused_cmps.contains(&br.cond) {
                            let cop = f.ops[br.cond as usize];
                            load_val_rax(code, cop.a);
                            if let Some(imm) =
                                const_i64(cop.b).filter(|v| i32::try_from(*v).is_ok())
                            {
                                if let Ok(imm8) = i8::try_from(imm) {
                                    code.extend_from_slice(&[0x48, 0x83, 0xF8, imm8 as u8]);
                                } else {
                                    code.extend_from_slice(&[0x48, 0x81, 0xF8]);
                                    code.extend_from_slice(&(imm as i32).to_le_bytes());
                                }
                            } else {
                                load_val_rcx(code, cop.b);
                                code.extend_from_slice(&[0x48, 0x39, 0xC8]); // cmp rax, rcx
                            }
                            match cop.opcode {
                                OpCode::Eq => 0x45,    // cmovne
                                OpCode::NotEq => 0x44, // cmove
                                OpCode::Lt => 0x4D,    // cmovge
                                OpCode::GtEq => 0x4C,  // cmovl
                                OpCode::LtEq => 0x4F,  // cmovg
                                _ => 0x4E,             // cmovle
                            }
                        } else {
                            load_val_rax(code, br.cond);
                            code.extend_from_slice(&[0x48, 0x85, 0xC0]); // test rax, rax
                            0x44 // cmove (if cond == 0, pick else)
                        };
                        // mov rax, r8 ; cmov<inv_cc> rax, r9
                        code.extend_from_slice(&[0x4C, 0x89, 0xC0]);
                        code.extend_from_slice(&[0x49, 0x0F, inv_cmov, 0xC1]);
                        if let Some(sreg) = regalloc.slot_reg_of(*dst_slot) {
                            code.extend_from_slice(&[0x48 | (sreg >> 3), 0x89, 0xC0 | (sreg & 7)]);
                        } else {
                            store_rax(code, slot_disp(*dst_slot));
                        }
                        if next_bb_id != Some(*merge_bb) {
                            code.push(0xE9);
                            let d = code.len();
                            code.extend_from_slice(&0i32.to_le_bytes());
                            br_patches.push(BranchPatch {
                                disp32_off: d,
                                next_rip: code.len(),
                                target_bb: *merge_bb,
                            });
                        }
                        continue;
                    }
                    if fused_cmps.contains(&br.cond) {
                        // Fused integer `CMP + J<inv_cc> else_bb`
                        let cop = f.ops[br.cond as usize];
                        load_val_rax(code, cop.a);
                        if let Some(imm) = const_i64(cop.b).filter(|v| i32::try_from(*v).is_ok()) {
                            if let Ok(imm8) = i8::try_from(imm) {
                                code.extend_from_slice(&[0x48, 0x83, 0xF8, imm8 as u8]);
                            // cmp rax, imm8
                            } else {
                                code.extend_from_slice(&[0x48, 0x81, 0xF8]); // cmp rax, imm32
                                code.extend_from_slice(&(imm as i32).to_le_bytes());
                            }
                        } else {
                            load_val_rcx(code, cop.b);
                            code.extend_from_slice(&[0x48, 0x39, 0xC8]); // cmp rax, rcx
                        }
                        let inv_jcc: u8 = match cop.opcode {
                            OpCode::Eq => 0x85,    // jne
                            OpCode::NotEq => 0x84, // je
                            OpCode::Lt => 0x8D,    // jge
                            OpCode::GtEq => 0x8C,  // jl
                            OpCode::LtEq => 0x8F,  // jg
                            _ => 0x8E,             // jle
                        };
                        code.extend_from_slice(&[0x0F, inv_jcc]);
                        let d = code.len();
                        code.extend_from_slice(&0i32.to_le_bytes());
                        br_patches.push(BranchPatch {
                            disp32_off: d,
                            next_rip: code.len(),
                            target_bb: br.else_bb,
                        });
                    } else {
                        load_val_rax(code, br.cond);
                        code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x84]); // test rax,rax; je rel32
                        let d = code.len();
                        code.extend_from_slice(&0i32.to_le_bytes());
                        br_patches.push(BranchPatch {
                            disp32_off: d,
                            next_rip: code.len(),
                            target_bb: br.else_bb,
                        });
                    }
                    if next_bb_id != Some(br.then_bb) {
                        code.push(0xE9);
                        let d2 = code.len();
                        code.extend_from_slice(&0i32.to_le_bytes());
                        br_patches.push(BranchPatch {
                            disp32_off: d2,
                            next_rip: code.len(),
                            target_bb: br.then_bb,
                        });
                    }
                }
                OpCode::Ret => {
                    load_val_rax(code, op.a);
                    for (idx, &reg) in regalloc.used_regs.iter().enumerate() {
                        load_rbp(code, reg >> 3, reg & 7, -(((idx + 1) * 8) as i32));
                    }
                    code.extend_from_slice(&[0xC9, 0xC3]); // leave; ret
                }
                OpCode::RetVoid => {
                    for (idx, &reg) in regalloc.used_regs.iter().enumerate() {
                        load_rbp(code, reg >> 3, reg & 7, -(((idx + 1) * 8) as i32));
                    }
                    code.extend_from_slice(&[0x48, 0x31, 0xC0, 0xC9, 0xC3]);
                }
                other => {
                    return Err(format!(
                        "native x86_64 codegen does not support `{other:?}` yet (in `{}`)",
                        f.name
                    ))
                }
            }
        }
    }

    for bp in br_patches {
        let rel = (bb_starts[&bp.target_bb] as i64) - (bp.next_rip as i64);
        code[bp.disp32_off..bp.disp32_off + 4].copy_from_slice(&(rel as i32).to_le_bytes());
    }
    Ok(())
}

fn call_rel32(code: &mut Vec<u8>, patches: &mut Vec<Rel32Patch>, target: PatchTarget) {
    code.push(0xE8);
    let d = code.len();
    code.extend_from_slice(&0i32.to_le_bytes());
    patches.push(Rel32Patch {
        disp32_off: d,
        next_rip: code.len(),
        target,
    });
}

fn movabs_rax(code: &mut Vec<u8>, imm: u64) {
    code.extend_from_slice(&[0x48, 0xB8]);
    code.extend_from_slice(&imm.to_le_bytes());
}

fn movq_xmm0_rax(code: &mut Vec<u8>) {
    code.extend_from_slice(&[0x66, 0x48, 0x0F, 0x6E, 0xC0]);
}

fn load_rax(code: &mut Vec<u8>, disp: i32) {
    load_rbp(code, 0, 0, disp);
}

fn store_rax(code: &mut Vec<u8>, disp: i32) {
    store_rbp(code, 0, 0, disp);
}

fn mov_r64_r64(code: &mut Vec<u8>, dst_reg: u8, src_reg: u8) {
    let rex = 0x48 | (((src_reg >> 3) & 1) << 2) | ((dst_reg >> 3) & 1);
    let modrm = 0xC0 | ((src_reg & 7) << 3) | (dst_reg & 7);
    code.extend_from_slice(&[rex, 0x89, modrm]);
}

fn load_rbp(code: &mut Vec<u8>, rex_r: u8, reg_bits: u8, disp: i32) {
    code.extend_from_slice(&[0x48 | (rex_r << 2), 0x8B, 0x85 | (reg_bits << 3)]);
    code.extend_from_slice(&disp.to_le_bytes());
}

fn store_rbp(code: &mut Vec<u8>, rex_r: u8, reg_bits: u8, disp: i32) {
    code.extend_from_slice(&[0x48 | (rex_r << 2), 0x89, 0x85 | (reg_bits << 3)]);
    code.extend_from_slice(&disp.to_le_bytes());
}
