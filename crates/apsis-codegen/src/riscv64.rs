//! Native 64-bit RISC-V (`RV64IM`) machine code generator, static `ELF64` (`linux-riscv64`),
//! and freestanding bare-metal firmware emitter (`freestanding-riscv64`).
//! Zero LLVM, zero `riscv64-unknown-elf-ld` — encodes 32-bit RV64IM words directly.

use apsis_ir::{BlockId, IrFunction, IrModule, IrType, OpCode, ValueId};
use std::collections::BTreeMap;

struct RvCallPatch {
    inst_idx: usize,
    target_fn: String,
}

struct RvBranchPatch {
    inst_idx: usize,
    target_bb: BlockId,
    is_beq_zero: bool,
}

pub fn emit_freestanding_riscv64(module: &IrModule) -> Result<Vec<u8>, String> {
    let (words, fn_words) = compile_rv64_words(module, None)?;
    let Some(&main_w) = fn_words.get("main") else {
        return Err("module has no `main` entrypoint".to_string());
    };

    // Bare-metal reset vector at offset 0x0:
    //   jal ra, main
    //   ebreak (0x0010_0073 — returns control to the built-in emulator with return value in `a0` / `x10`)
    let jal_byte_delta = ((2 + main_w) * 4) as i32;
    let mut out = Vec::with_capacity((2 + words.len()) * 4);
    out.extend_from_slice(&enc_jal(1, jal_byte_delta).to_le_bytes());
    out.extend_from_slice(&0x0010_0073u32.to_le_bytes());
    for w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    Ok(out)
}

/// QEMU virt loads a raw -bios image at the base of RAM (0x80000000).
/// Reserve the first MiB for text (JAL reach), then 7 MiB for the stack.
/// No OpenSBI, syscall handler or preinitialized registers are required.
pub fn emit_qemu_virt(module: &IrModule) -> Result<Vec<u8>, String> {
    emit_qemu_virt_with_rom(module, &[])
}

/// An optional, byte-addressable read-only data image starts one MiB after
/// reset. Keep the stack above it, without changing ordinary board binaries.
pub fn emit_qemu_virt_with_rom(module: &IrModule, rom: &[u8]) -> Result<Vec<u8>, String> {
    use crate::Target::FreestandingRiscv64;
    if rom.len() > 96 * 1024 * 1024 {
        return Err("qemu-virt ROM exceeds 96 MiB".into());
    }
    if let Some(e) = module.lowering_errors.first() {
        return Err(e.clone());
    }
    let mut m = crate::concurrency::lower_structured_concurrency(module)?;
    apsis_ir::prune_unreachable_functions(&mut m, &["main"]);
    crate::validate_standalone_entry(&m, FreestandingRiscv64)?;
    if m.find_fn("main").map(|f| f.ret_ty) != Some(IrType::I64) {
        return Err("qemu-virt requires fn main() -> i64".into());
    }
    let stack = crate::compute_target_stack_usage(&m, FreestandingRiscv64)?;
    if stack["main"].1 > 7 * 1024 * 1024 {
        return Err("qemu-virt requires a statically bounded stack of at most 7 MiB".into());
    }
    let (body, entries) = compile_rv64_words(&m, Some(rom.len()))?;
    let main = entries.get("main").ok_or("missing executable main")?;
    let mut words = vec![
        0xf140_22f3, // csrr t0, mhartid
        enc_beq(5, 0, 12),
        0x1050_0073, // wfi on secondary harts
        enc_jal(0, -4),
        0x0000_22b7, // lui t0, 2
        0x3002_a073, // csrs mstatus, t0 (enable floating-point state)
    ];
    emit_li_rv64(
        &mut words,
        2,
        0x8080_0000 + rom.len().next_multiple_of(16) as i64,
    );
    let call = words.len();
    words.push(0);
    emit_decimal_line(&mut words);
    // t0 points to the first character and the line ends at sp + 32.
    words.push(enc_addi(6, 2, 32));
    words.push(0x1000_03b7); // lui t2, 0x10000 (16550 UART)
    words.push(0x0053_ce03); // lbu t3, 5(t2), line status
    words.push(0x020e_7e13); // andi t3, t3, 32
    words.push(enc_beq(28, 0, -8));
    words.push(0x0002_ce03); // lbu t3, 0(t0)
    words.push(enc_sb(28, 7, 0));
    words.push(enc_addi(5, 5, 1));
    words.push(enc_bne(5, 6, -24));
    // Signal completion to the virt board's SiFive test device.
    words.push(0x0010_02b7); // lui t0, 0x100
    emit_li_rv64(&mut words, 6, 0x5555);
    words.push(0x0062_a023); // sw t1, 0(t0)
    words.push(enc_jal(0, 0));
    if words.len() + body.len() > (1 << 18) {
        return Err("qemu-virt image exceeds 1 MiB branch range".into());
    }
    words[call] = enc_jal(1, ((words.len() + main - call) * 4) as i32);
    words.extend(body);
    let mut image: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    if !rom.is_empty() {
        image.resize(1 << 20, 0);
        image.extend_from_slice(rom);
    }
    Ok(image)
}

/// Format signed a0 plus newline in a fresh 32-byte stack slot, starting at t0.
/// Unsigned division also handles the magnitude of i64::MIN.
fn emit_decimal_line(words: &mut Vec<u32>) {
    words.push(enc_addi(2, 2, -32)); // sp -= 32
    words.push(enc_addi(5, 2, 31)); // t0 = p = sp + 31
    words.push(enc_addi(6, 0, 10)); // t1 = '\n'
    words.push(enc_sb(6, 5, 0)); // *p = '\n'
    words.push(enc_addi(7, 0, 0)); // t2 = is_neg = 0
    words.push(enc_r(0x00, 0, 10, 2, 28, 0x33)); // slt t3, a0, x0
    words.push(enc_beq(28, 0, 12)); // beq t3, x0, +12 (skip 2 insts)
    words.push(enc_addi(7, 0, 1)); // is_neg = 1
    words.push(enc_r(0x20, 10, 0, 0, 10, 0x33)); // sub a0, x0, a0
    words.push(enc_addi(29, 0, 10)); // t4 = 10
                                     // loop:
    words.push(enc_r(0x01, 29, 10, 7, 30, 0x33)); // remu t5, a0, t4
    words.push(enc_r(0x01, 29, 10, 5, 10, 0x33)); // divu a0, a0, t4
    words.push(enc_addi(30, 30, 48)); // t5 += '0'
    words.push(enc_addi(5, 5, -1)); // p -= 1
    words.push(enc_sb(30, 5, 0)); // *p = digit
    words.push(enc_bne(10, 0, -20)); // bne a0, x0, loop
                                     // if is_neg:
    words.push(enc_beq(7, 0, 16)); // beq t2, x0, +16 (skip 3 insts)
    words.push(enc_addi(30, 0, 45)); // '-'
    words.push(enc_addi(5, 5, -1)); // p -= 1
    words.push(enc_sb(30, 5, 0)); // *p = '-'
}

pub fn emit_linux_riscv64_elf(module: &IrModule) -> Result<Vec<u8>, String> {
    let (words, fn_words) = compile_rv64_words(module, None)?;
    let Some(&main_w) = fn_words.get("main") else {
        return Err("module has no `main` entrypoint".to_string());
    };

    // Linux RV64 `_start` stub (3 instructions = 12 bytes):
    //   jal ra, main          (return value lands in `a0` = x10)
    //   addi a7, x0, 93       (Linux RV64 SYS_exit = 93, a7 = x17)
    //   ecall                 (0x0000_0073)
    let jal_byte_delta = ((3 + main_w) * 4) as i32;
    let mut text = Vec::with_capacity((3 + words.len()) * 4);
    text.extend_from_slice(&enc_jal(1, jal_byte_delta).to_le_bytes());
    text.extend_from_slice(&enc_addi(17, 0, 93).to_le_bytes());
    text.extend_from_slice(&0x0000_0073u32.to_le_bytes());
    for w in words {
        text.extend_from_slice(&w.to_le_bytes());
    }

    let base_vaddr: u64 = 0x0001_0000;
    let ehdr_size: u64 = 64;
    let phdr_size: u64 = 56;
    let code_offset: u64 = ehdr_size + phdr_size;
    let entry_vaddr: u64 = base_vaddr + code_offset;
    let total_size: u64 = code_offset + (text.len() as u64);

    let mut elf = Vec::with_capacity(total_size as usize);
    elf.extend_from_slice(b"\x7FELF");
    elf.push(2); // ELFCLASS64
    elf.push(1); // ELFDATA2LSB
    elf.push(1); // EV_CURRENT
    elf.push(0); // SYSV
    elf.extend_from_slice(&[0u8; 8]);
    elf.extend_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    elf.extend_from_slice(&243u16.to_le_bytes()); // EM_RISCV (243)
    elf.extend_from_slice(&1u32.to_le_bytes());
    elf.extend_from_slice(&entry_vaddr.to_le_bytes());
    elf.extend_from_slice(&ehdr_size.to_le_bytes());
    elf.extend_from_slice(&0u64.to_le_bytes());
    elf.extend_from_slice(&0x0004u32.to_le_bytes()); // EF_RISCV_FLOAT_ABI_DOUBLE
    elf.extend_from_slice(&(ehdr_size as u16).to_le_bytes());
    elf.extend_from_slice(&(phdr_size as u16).to_le_bytes());
    elf.extend_from_slice(&1u16.to_le_bytes());
    elf.extend_from_slice(&0u16.to_le_bytes());
    elf.extend_from_slice(&0u16.to_le_bytes());
    elf.extend_from_slice(&0u16.to_le_bytes());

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

/// Emits a deterministic, float-free `RV64IM` `ELF64` guest binary (`EM_RISCV = 243`, soft-float
/// `e_flags = 0x0`) suitable for Polkadot `PolkaVM` (JAM/Revive), Succinct `SP1`, and `RISC Zero` zkVMs.
pub fn emit_zkvm_riscv64_elf(module: &IrModule) -> Result<Vec<u8>, String> {
    crate::bpf::validate_no_floats(module, "zkvm-rv64")?;
    let mut elf = emit_linux_riscv64_elf(module)?;
    // Clear `EF_RISCV_FLOAT_ABI_DOUBLE` (`0x0004`) at `e_flags` (offset 48..52) for pure RV64IM guest ISA
    elf[48..52].copy_from_slice(&0u32.to_le_bytes());
    Ok(elf)
}

fn compile_rv64_words(
    module: &IrModule,
    board_rom: Option<usize>,
) -> Result<(Vec<u32>, BTreeMap<String, usize>), String> {
    let mut pruned;
    let module = if module.functions.iter().any(|f| f.name == "main") {
        pruned = module.clone();
        let _ = apsis_ir::prune_unreachable_functions(&mut pruned, &["main"]);
        &pruned
    } else {
        module
    };
    let mut words = Vec::new();
    let mut fn_words = BTreeMap::new();
    let mut call_patches = Vec::new();

    for f in &module.functions {
        if f.is_shader {
            continue;
        }
        fn_words.insert(f.name.clone(), words.len());
        compile_fn_rv64(f, &mut words, &mut call_patches, board_rom)?;
    }

    for cp in call_patches {
        let Some(&target_w) = fn_words.get(&cp.target_fn) else {
            return Err(format!("undefined RISC-V symbol `{}`", cp.target_fn));
        };
        let byte_delta = ((target_w as i64 - cp.inst_idx as i64) * 4) as i32;
        words[cp.inst_idx] = enc_jal(1, byte_delta); // jal ra, target
    }

    Ok((words, fn_words))
}

fn compile_fn_rv64(
    f: &IrFunction,
    words: &mut Vec<u32>,
    call_patches: &mut Vec<RvCallPatch>,
    board_rom: Option<usize>,
) -> Result<(), String> {
    // Registers: sp=x2, ra=x1, fp/s0=x8, a0..a7=x10..x17, t0=x5, t1=x6, t2=x7, t3=x28, t4=x29
    let mut extra_arena_qwords: usize = f.arrays.iter().map(Vec::len).sum();
    for op in &f.ops {
        if matches!(op.opcode, OpCode::Call | OpCode::EffectCall) {
            let c = &f.calls[op.a as usize];
            if matches!(c.callee.as_str(), "arena_new" | "place_sram" | "place_dram")
                && c.args.len() == 1
            {
                let cap_op = f.ops[c.args[0] as usize];
                if cap_op.opcode != OpCode::ConstInt {
                    return Err(format!(
                        "`arena_new` in `{}` requires a compile-time constant capacity on RISC-V",
                        f.name
                    ));
                }
                let cap = f.int_pool[cap_op.a as usize].max(0) as usize;
                extra_arena_qwords += 2 + cap;
            } else if c.callee == "budget_new" && c.args.len() == 1 {
                extra_arena_qwords += 1;
            }
        }
    }
    let regalloc =
        crate::regalloc::allocate_registers(f, &[9, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27]);
    let saved_reg_qwords = regalloc.used_regs.len();
    let (spill_map, num_spills) = crate::build_live_spill_map(f, &regalloc);
    let total_qwords =
        2 + saved_reg_qwords + (f.num_locals as usize) + num_spills + extra_arena_qwords;
    let frame_bytes = (total_qwords.div_ceil(2) * 16) as i32;

    let saved_reg_base = 16i32;
    let locals_base = saved_reg_base + (saved_reg_qwords as i32) * 8;
    let slot_off = |s: u32| -> i32 { locals_base + (s as i32) * 8 };
    let val_off =
        |v: ValueId| -> i32 { locals_base + ((f.num_locals + spill_map[v as usize]) as i32) * 8 };
    let mut cur_arena_off: i32 = locals_base + (((f.num_locals as usize) + num_spills) as i32) * 8;

    let load_val = |words: &mut Vec<u32>, rd: u8, v: ValueId| {
        if let Some(reg) = regalloc.reg_of(v) {
            if rd != reg {
                words.push(enc_addi(rd, reg, 0)); // mv rd, reg
            }
        } else {
            emit_ld_sp(words, rd, val_off(v));
        }
    };
    let store_val = |words: &mut Vec<u32>, rs: u8, v: ValueId| {
        if let Some(reg) = regalloc.reg_of(v) {
            if reg != rs {
                words.push(enc_addi(reg, rs, 0)); // mv reg, rs
            }
        } else {
            emit_sd_sp(words, rs, val_off(v));
        }
    };

    // Prologue: addi sp, sp, -frame; sd ra, 0(sp); sd s0, 8(sp); save callee-saved s1..s11
    emit_addi_sp(words, 2, -frame_bytes);
    words.push(enc_sd(1, 2, 0));
    words.push(enc_sd(8, 2, 8));
    for (idx, &reg) in regalloc.used_regs.iter().enumerate() {
        emit_sd_sp(words, reg, saved_reg_base + (idx as i32) * 8);
    }

    for &vid in &f.blocks[0].insts {
        let op = f.ops[vid as usize];
        if op.opcode == OpCode::Param && op.a < 8 {
            store_val(words, (10 + op.a) as u8, vid);
        }
    }

    let reg_of_val = |words: &mut Vec<u32>, v: ValueId, scratch: u8| -> u8 {
        if let Some(reg) = regalloc.reg_of(v) {
            return reg;
        }
        emit_ld_sp(words, scratch, val_off(v));
        scratch
    };
    let dst_of_val = |v: ValueId, scratch: u8| -> u8 { regalloc.reg_of(v).unwrap_or(scratch) };
    let commit_val = |words: &mut Vec<u32>, rs: u8, v: ValueId| {
        if let Some(reg) = regalloc.reg_of(v) {
            if rs != reg {
                words.push(enc_addi(reg, rs, 0));
            }
        } else {
            emit_sd_sp(words, rs, val_off(v));
        }
    };
    let const_i64 = |v: ValueId| -> Option<i64> {
        let op = f.ops[v as usize];
        if op.opcode == OpCode::ConstInt {
            Some(f.int_pool[op.a as usize])
        } else {
            None
        }
    };

    // Detect single-use `f64` `Mul + Add` pairs for hardware RV64D `FMADD.D` fusion!
    let mut use_counts = vec![0u32; f.ops.len()];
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
                OpCode::Call | OpCode::EffectCall => {
                    for &a in &f.calls[op.a as usize].args {
                        mark(a);
                    }
                }
                OpCode::BranchIf => mark(f.branches[op.a as usize].cond),
                OpCode::VerifyOr => {
                    let v = &f.verifies[op.a as usize];
                    mark(v.claim);
                    mark(v.fallback);
                    for &c in &v.captures {
                        mark(c);
                    }
                }
                OpCode::ArrayLit => {
                    for &e in &f.arrays[op.a as usize] {
                        mark(e);
                    }
                }
                _ => {}
            }
        }
    }
    let mut fmadd_fusion: BTreeMap<ValueId, (ValueId, ValueId, ValueId)> = BTreeMap::new();
    let mut skip_insts: std::collections::BTreeSet<ValueId> = std::collections::BTreeSet::new();
    for bb in &f.blocks {
        for win in bb.insts.windows(2) {
            let (v0, v1) = (win[0], win[1]);
            let (op0, op1) = (f.ops[v0 as usize], f.ops[v1 as usize]);
            if op0.opcode == OpCode::Mul
                && op0.ty == IrType::F64
                && op1.opcode == OpCode::Add
                && op1.ty == IrType::F64
                && use_counts[v0 as usize] == 1
                && (op1.a == v0 || op1.b == v0)
            {
                let acc = if op1.a == v0 { op1.b } else { op1.a };
                fmadd_fusion.insert(v1, (op0.a, op0.b, acc));
                skip_insts.insert(v0);
            }
        }
    }

    let mut bb_starts = BTreeMap::new();
    let mut br_patches = Vec::new();

    for (bi, bb) in f.blocks.iter().enumerate() {
        let next_bb_id = f.blocks.get(bi + 1).map(|nb| nb.id);
        bb_starts.insert(bb.id, words.len());
        for &vid in &bb.insts {
            if skip_insts.contains(&vid) {
                continue;
            }
            let op = f.ops[vid as usize];
            match op.opcode {
                OpCode::Nop | OpCode::Param => {}
                OpCode::ConstInt => {
                    let imm = f.int_pool[op.a as usize];
                    emit_li_rv64(words, 5, imm);
                    store_val(words, 5, vid);
                }
                OpCode::ConstFloat => {
                    let bits = f.float_pool[op.a as usize].to_bits() as i64;
                    emit_li_rv64(words, 5, bits);
                    store_val(words, 5, vid);
                }
                OpCode::ConstStr => {}
                OpCode::ConstBool => {
                    words.push(enc_addi(5, 0, i32::from(op.a != 0)));
                    store_val(words, 5, vid);
                }
                OpCode::Move => {
                    if op.flags == 0 {
                        if let Some(sreg) = regalloc.slot_reg_of(op.a) {
                            load_val(words, sreg, op.b);
                            store_val(words, sreg, vid);
                        } else {
                            load_val(words, 5, op.b);
                            emit_sd_sp(words, 5, slot_off(op.a));
                            store_val(words, 5, vid);
                        }
                    } else if let Some(sreg) = regalloc.slot_reg_of(op.a) {
                        store_val(words, sreg, vid);
                    } else {
                        emit_ld_sp(words, 5, slot_off(op.a));
                        store_val(words, 5, vid);
                    }
                }
                OpCode::Neg => {
                    load_val(words, 5, op.a);
                    if op.ty == IrType::F64 {
                        words.push(enc_r(0x79, 0, 5, 0, 0, 0x53)); // fmv.d.x f0, t0
                        words.push(enc_r(0x11, 0, 0, 1, 0, 0x53)); // fsgnjn.d f0, f0, f0
                        words.push(enc_r(0x71, 0, 0, 0, 5, 0x53)); // fmv.x.d t0, f0
                    } else {
                        words.push(enc_r(0x20, 5, 0, 0, 5, 0x33)); // sub t0, x0, t0
                    }
                    store_val(words, 5, vid);
                }
                OpCode::Add | OpCode::Sub | OpCode::Mul | OpCode::Div | OpCode::Rem => {
                    if op.ty == IrType::F64 {
                        if let Some(&(ma, mb, mc)) = fmadd_fusion.get(&vid) {
                            // Hardware RV64D `FMADD.D f0, f0, f1, f2` (single rounding)
                            load_val(words, 5, ma);
                            load_val(words, 6, mb);
                            load_val(words, 7, mc);
                            words.push(enc_r(0x79, 0, 5, 0, 0, 0x53)); // fmv.d.x f0, t0
                            words.push(enc_r(0x79, 0, 6, 0, 1, 0x53)); // fmv.d.x f1, t1
                            words.push(enc_r(0x79, 0, 7, 0, 2, 0x53)); // fmv.d.x f2, t2
                            words.push(
                                (2u32 << 27) | (1u32 << 25) | (1u32 << 20) | (7u32 << 12) | 0x43,
                            ); // fmadd.d f0, f0, f1, f2
                            words.push(enc_r(0x71, 0, 0, 0, 5, 0x53)); // fmv.x.d t0, f0
                            store_val(words, 5, vid);
                        } else {
                            load_val(words, 5, op.a);
                            load_val(words, 6, op.b);
                            let f7 = match op.opcode {
                                OpCode::Add => 0x01,
                                OpCode::Sub => 0x05,
                                OpCode::Mul => 0x09,
                                OpCode::Div => 0x0D,
                                _ => {
                                    return Err(format!(
                                        "`%` on f64 is not supported in RISC-V codegen (in `{}`)",
                                        f.name
                                    ))
                                }
                            };
                            words.push(enc_r(0x79, 0, 5, 0, 0, 0x53)); // fmv.d.x f0, t0
                            words.push(enc_r(0x79, 0, 6, 0, 1, 0x53)); // fmv.d.x f1, t1
                            words.push(enc_r(f7, 1, 0, 7, 0, 0x53)); // fop.d f0, f0, f1
                            words.push(enc_r(0x71, 0, 0, 0, 5, 0x53)); // fmv.x.d t0, f0
                            store_val(words, 5, vid);
                        }
                    } else {
                        let rd = dst_of_val(vid, 5);
                        if op.opcode == OpCode::Add
                            && const_i64(op.b).is_some_and(|v| (-2048..=2047).contains(&v))
                        {
                            let rs1 = reg_of_val(words, op.a, 5);
                            words.push(enc_addi(rd, rs1, const_i64(op.b).unwrap() as i32));
                        } else if op.opcode == OpCode::Sub
                            && const_i64(op.b).is_some_and(|v| (-2047..=2048).contains(&v))
                        {
                            let rs1 = reg_of_val(words, op.a, 5);
                            words.push(enc_addi(rd, rs1, -(const_i64(op.b).unwrap() as i32)));
                        } else {
                            let rs1 = reg_of_val(words, op.a, 5);
                            let rs2 = reg_of_val(words, op.b, 6);
                            let inst = match op.opcode {
                                OpCode::Add => enc_r(0x00, rs2, rs1, 0, rd, 0x33),
                                OpCode::Sub => enc_r(0x20, rs2, rs1, 0, rd, 0x33),
                                OpCode::Mul => enc_r(0x01, rs2, rs1, 0, rd, 0x33),
                                OpCode::Div => enc_r(0x01, rs2, rs1, 4, rd, 0x33),
                                OpCode::Rem => enc_r(0x01, rs2, rs1, 6, rd, 0x33),
                                _ => unreachable!(),
                            };
                            words.push(inst);
                        }
                        commit_val(words, rd, vid);
                    }
                }
                OpCode::Lt
                | OpCode::LtEq
                | OpCode::Gt
                | OpCode::GtEq
                | OpCode::Eq
                | OpCode::NotEq => {
                    load_val(words, 5, op.a);
                    load_val(words, 6, op.b);
                    if f.ops[op.a as usize].ty == IrType::F64
                        || f.ops[op.b as usize].ty == IrType::F64
                    {
                        words.push(enc_r(0x79, 0, 5, 0, 0, 0x53)); // fmv.d.x f0, t0
                        words.push(enc_r(0x79, 0, 6, 0, 1, 0x53)); // fmv.d.x f1, t1
                        match op.opcode {
                            OpCode::Eq => words.push(enc_r(0x51, 1, 0, 2, 5, 0x53)), // feq.d t0, f0, f1
                            OpCode::NotEq => {
                                words.push(enc_r(0x51, 1, 0, 2, 5, 0x53)); // feq.d
                                words.push(enc_xori(5, 5, 1)); // !(a == b), true for NaN
                            }
                            OpCode::Lt => words.push(enc_r(0x51, 1, 0, 1, 5, 0x53)), // flt.d t0, f0, f1
                            OpCode::LtEq => words.push(enc_r(0x51, 1, 0, 0, 5, 0x53)), // fle.d t0, f0, f1
                            OpCode::Gt => words.push(enc_r(0x51, 0, 1, 1, 5, 0x53)), // flt.d t0, f1, f0
                            OpCode::GtEq => words.push(enc_r(0x51, 0, 1, 0, 5, 0x53)), // fle.d t0, f1, f0
                            _ => unreachable!(),
                        }
                    } else {
                        match op.opcode {
                            OpCode::Lt => words.push(enc_r(0x00, 6, 5, 2, 5, 0x33)), // slt t0, t0, t1
                            OpCode::Gt => words.push(enc_r(0x00, 5, 6, 2, 5, 0x33)), // slt t0, t1, t0
                            OpCode::LtEq => {
                                words.push(enc_r(0x00, 5, 6, 2, 5, 0x33)); // t1 < t0
                                words.push(enc_xori(5, 5, 1));
                            }
                            OpCode::GtEq => {
                                words.push(enc_r(0x00, 6, 5, 2, 5, 0x33)); // t0 < t1
                                words.push(enc_xori(5, 5, 1));
                            }
                            OpCode::Eq => {
                                words.push(enc_r(0x20, 6, 5, 0, 5, 0x33)); // sub t0, t0, t1
                                words.push(0x0012_B293); // sltiu t0, t0, 1 (seqz)
                            }
                            OpCode::NotEq => {
                                words.push(enc_r(0x20, 6, 5, 0, 5, 0x33));
                                words.push(enc_r(0x00, 5, 0, 3, 5, 0x33)); // sltu t0, x0, t0 (snez)
                            }
                            _ => unreachable!(),
                        }
                    }
                    store_val(words, 5, vid);
                }
                OpCode::Not => {
                    load_val(words, 5, op.a);
                    words.push(0x0012_B293); // seqz t0, t0
                    store_val(words, 5, vid);
                }
                OpCode::And
                | OpCode::Or
                | OpCode::BitAnd
                | OpCode::BitOr
                | OpCode::BitXor
                | OpCode::Shl
                | OpCode::Shr => {
                    load_val(words, 5, op.a);
                    load_val(words, 6, op.b);
                    let f3 = match op.opcode {
                        OpCode::And | OpCode::BitAnd => 7, // and
                        OpCode::Or | OpCode::BitOr => 6,   // or
                        OpCode::BitXor => 4,               // xor
                        OpCode::Shl => 1,                  // sll
                        _ => 5,                            // srl
                    };
                    words.push(enc_r(0x00, 6, 5, f3, 5, 0x33));
                    store_val(words, 5, vid);
                }
                OpCode::ClaimWrap => {
                    load_val(words, 5, op.a);
                    store_val(words, 5, vid);
                }
                OpCode::VerifyOr => {
                    // result = pred(candidate, captures...) ? candidate : fallback
                    let v = &f.verifies[op.a as usize];
                    if 1 + v.captures.len() > 8 {
                        return Err(format!(
                            "verify_or predicate `{}` has more than 7 captures (RISC-V backend limit)",
                            v.pred_fn
                        ));
                    }
                    load_val(words, 10, v.claim);
                    for (i, &cid) in v.captures.iter().enumerate() {
                        load_val(words, (11 + i) as u8, cid);
                    }
                    let idx = words.len();
                    words.push(0x0000_00EF);
                    call_patches.push(RvCallPatch {
                        inst_idx: idx,
                        target_fn: v.pred_fn.clone(),
                    });
                    load_val(words, 6, v.fallback);
                    load_val(words, 5, v.claim);
                    words.push(0x0005_1463); // bne a0, x0, +8
                    words.push(enc_addi(5, 6, 0)); // mv t0, t1
                    store_val(words, 5, vid);
                }
                OpCode::ArrayLit => {
                    let elems = &f.arrays[op.a as usize];
                    let base_off = cur_arena_off;
                    for (i, &e) in elems.iter().enumerate() {
                        load_val(words, 6, e);
                        emit_sd_sp(words, 6, base_off + (i as i32) * 8);
                    }
                    emit_addi_sp(words, 5, base_off);
                    store_val(words, 5, vid);
                    cur_arena_off += (elems.len() * 8) as i32;
                }
                OpCode::ArrayGet => {
                    load_val(words, 5, op.a);
                    load_val(words, 6, op.b);
                    words.push(enc_addi(7, 0, 3));
                    words.push(enc_r(0x00, 7, 6, 1, 6, 0x33)); // sll t1, t1, 3
                    words.push(enc_r(0x00, 6, 5, 0, 5, 0x33)); // add t0, t0, t1
                    words.push(enc_ld(5, 5, 0));
                    store_val(words, 5, vid);
                }
                OpCode::Call | OpCode::EffectCall => {
                    let c = &f.calls[op.a as usize];
                    match c.callee.as_str() {
                        "arena_new" | "place_sram" | "place_dram" if c.args.len() == 1 => {
                            let cap_op = f.ops[c.args[0] as usize];
                            let cap = f.int_pool[cap_op.a as usize].max(0) as usize;
                            emit_addi_sp(words, 5, cur_arena_off); // t0 = sp + off
                            words.push(enc_sd(0, 5, 0)); // len = 0
                            load_val(words, 6, c.args[0]);
                            words.push(enc_sd(6, 5, 8)); // cap
                            store_val(words, 5, vid);
                            cur_arena_off += ((2 + cap) * 8) as i32;
                        }
                        "arena_push" | "place_push" if c.args.len() == 2 => {
                            load_val(words, 5, c.args[0]); // t0 = ptr
                            load_val(words, 6, c.args[1]); // t1 = val
                            words.push(enc_ld(7, 5, 0)); // t2 = idx = len
                            words.push(enc_addi(29, 0, 3)); // t4 = 3
                            words.push(enc_r(0x00, 29, 7, 1, 28, 0x33)); // sll t3, t2, t4
                            words.push(enc_r(0x00, 28, 5, 0, 28, 0x33)); // add t3, t0, t3
                            words.push(enc_sd(6, 28, 16)); // data[idx] = val
                            words.push(enc_addi(28, 7, 1)); // t3 = idx + 1
                            words.push(enc_sd(28, 5, 0)); // len = idx + 1
                            store_val(words, 7, vid); // ret idx
                        }
                        "rom_len" | "rom_byte" | "rom_f32_as_f64" => {
                            let len = board_rom
                                .filter(|n| *n > 0)
                                .ok_or("ROM access requires --board qemu-virt --rom <file>")?;
                            if c.callee == "rom_len" {
                                emit_li_rv64(words, 5, len as i64);
                            } else {
                                let float = c.callee == "rom_f32_as_f64";
                                load_val(words, 5, c.args[0]);
                                // Unsigned range check also excludes negative indices.
                                emit_li_rv64(words, 6, (if float { len / 4 } else { len }) as i64);
                                words.push(enc_r(0, 6, 5, 3, 7, 0x33)); // sltu t2,t0,t1
                                words.push(enc_bne(7, 0, 12));
                                words.push(enc_addi(5, 0, 0));
                                let skip = words.len();
                                words.push(0);
                                if float {
                                    words.push(0x0022_9293);
                                } // slli t0,t0,2
                                emit_li_rv64(words, 6, 0x8010_0000);
                                words.push(enc_r(0, 6, 5, 0, 5, 0x33));
                                if float {
                                    words.push(0x0002_a007); // flw f0,0(t0)
                                    words.push(0x4200_0053); // fcvt.d.s f0,f0
                                    words.push(enc_r(0x71, 0, 0, 0, 5, 0x53)); // fmv.x.d t0,f0
                                } else {
                                    words.push(0x0002_c283); // lbu t0,0(t0)
                                }
                                words[skip] = enc_jal(0, ((words.len() - skip) * 4) as i32);
                            }
                            store_val(words, 5, vid);
                        }
                        "uart_write_byte" if c.args.len() == 1 => {
                            if board_rom.is_none() {
                                return Err("uart_write_byte requires --board qemu-virt".into());
                            }
                            load_val(words, 5, c.args[0]);
                            words.push(0x1000_03b7);
                            words.push(0x0053_ce03);
                            words.push(0x020e_7e13);
                            words.push(enc_beq(28, 0, -8));
                            words.push(enc_sb(5, 7, 0));
                        }
                        "arena_get" | "place_get" if c.args.len() == 2 => {
                            load_val(words, 5, c.args[0]);
                            load_val(words, 6, c.args[1]);
                            words.push(enc_addi(7, 0, 3));
                            words.push(enc_r(0x00, 7, 6, 1, 6, 0x33)); // sll t1, t1, t2
                            words.push(enc_r(0x00, 6, 5, 0, 5, 0x33)); // add t0, t0, t1
                            words.push(enc_ld(5, 5, 16));
                            store_val(words, 5, vid);
                        }
                        "arena_set" | "place_set" if c.args.len() == 3 => {
                            load_val(words, 5, c.args[0]);
                            load_val(words, 6, c.args[1]);
                            words.push(enc_addi(7, 0, 3));
                            words.push(enc_r(0x00, 7, 6, 1, 6, 0x33));
                            words.push(enc_r(0x00, 6, 5, 0, 5, 0x33));
                            load_val(words, 7, c.args[2]);
                            words.push(enc_sd(7, 5, 16));
                        }
                        "arena_len" | "place_len" if c.args.len() == 1 => {
                            load_val(words, 5, c.args[0]);
                            words.push(enc_ld(5, 5, 0));
                            store_val(words, 5, vid);
                        }
                        "arena_cap" | "place_cap" if c.args.len() == 1 => {
                            load_val(words, 5, c.args[0]);
                            words.push(enc_ld(5, 5, 8));
                            store_val(words, 5, vid);
                        }
                        "arena_reset" | "place_reset" if c.args.len() == 1 => {
                            load_val(words, 5, c.args[0]);
                            words.push(enc_sd(0, 5, 0));
                        }
                        "place_dma_copy" if c.args.len() == 2 => {
                            load_val(words, 5, c.args[0]); // t0 = dst
                            load_val(words, 6, c.args[1]); // t1 = src
                            words.push(enc_ld(7, 6, 0)); // t2 = src.len
                            words.push(enc_ld(28, 5, 8)); // t3 = dst.cap
                            words.push(enc_r(0x00, 7, 28, 2, 29, 0x33)); // slt t4, t3, t2
                            words.push(0x000E_8463); // beq t4, x0, +8
                            words.push(enc_addi(7, 28, 0)); // t2 = dst.cap
                            words.push(enc_sd(7, 5, 0)); // dst.len = count
                            store_val(words, 7, vid); // ret count
                            words.push(enc_addi(28, 0, 0)); // t3 = i = 0
                            words.push(enc_addi(5, 5, 16)); // dst_data
                            words.push(enc_addi(6, 6, 16)); // src_data
                                                            // loop:
                            words.push(0x007E_0E63); // beq t3, t2, +28 (7 insts)
                            words.push(enc_ld(29, 6, 0));
                            words.push(enc_sd(29, 5, 0));
                            words.push(enc_addi(5, 5, 8));
                            words.push(enc_addi(6, 6, 8));
                            words.push(enc_addi(28, 28, 1));
                            words.push(enc_jal(0, -24));
                        }
                        "arena_free" | "place_free" if c.args.len() == 1 => {}
                        "budget_new" if c.args.len() == 1 => {
                            emit_addi_sp(words, 5, cur_arena_off); // t0 = sp + off
                            load_val(words, 6, c.args[0]);
                            words.push(enc_sd(6, 5, 0));
                            store_val(words, 5, vid);
                            cur_arena_off += 8;
                        }
                        "budget_remaining" if c.args.len() == 1 => {
                            load_val(words, 5, c.args[0]);
                            words.push(enc_ld(5, 5, 0));
                            store_val(words, 5, vid);
                        }
                        "budget_try_spend" if c.args.len() == 2 => {
                            // t0=ptr, t1=cost, t2=rem, t3=(rem < cost)
                            load_val(words, 5, c.args[0]);
                            load_val(words, 6, c.args[1]);
                            words.push(enc_ld(7, 5, 0));
                            words.push(enc_r(0x00, 6, 7, 2, 28, 0x33)); // slt t3, t2, t1 (rem < cost)
                            words.push(enc_xori(28, 28, 1)); // t3 = (cost <= rem)
                                                             // if t3 == 0 skip update (+8 bytes = 2 insts)
                            words.push(0x000E_0663); // beq t3, x0, +12
                            words.push(enc_r(0x20, 6, 7, 0, 7, 0x33)); // sub t2, t2, t1
                            words.push(enc_sd(7, 5, 0)); // sd t2, 0(t0)
                            store_val(words, 28, vid);
                        }
                        "budget_close" if c.args.len() == 1 => {}
                        "f64_to_i64" if c.args.len() == 1 => {
                            load_val(words, 5, c.args[0]);
                            words.push(enc_r(0x79, 0, 5, 0, 0, 0x53)); // fmv.d.x f0, t0
                            words.push(enc_r(0x61, 2, 0, 1, 5, 0x53)); // fcvt.l.d t0, f0, rtz
                            store_val(words, 5, vid);
                        }
                        "i64_to_f64" if c.args.len() == 1 => {
                            load_val(words, 5, c.args[0]);
                            words.push(enc_r(0x69, 2, 5, 0, 0, 0x53)); // fcvt.d.l f0, t0
                            words.push(enc_r(0x71, 0, 0, 0, 5, 0x53)); // fmv.x.d t0, f0
                            store_val(words, 5, vid);
                        }
                        "print_str" if c.args.len() == 1 => {
                            let sop = f.ops[c.args[0] as usize];
                            if sop.opcode == OpCode::ConstStr {
                                let mut bytes = f.str_pool[sop.a as usize].as_bytes().to_vec();
                                bytes.push(b'\n');
                                let raw_len = bytes.len();
                                while !bytes.len().is_multiple_of(4) {
                                    bytes.push(0);
                                }
                                // `jal a1, +(4 + bytes.len())` sets a1 = PC + 4 (string start) and jumps over data
                                words.push(enc_jal(11, (4 + bytes.len()) as i32));
                                for chunk in bytes.as_chunks::<4>().0 {
                                    words.push(u32::from_le_bytes(*chunk));
                                }
                                words.push(enc_addi(10, 0, 1)); // a0 = fd 1 (stdout)
                                emit_li_rv64(words, 12, raw_len as i64); // a2 = len
                                words.push(enc_addi(17, 0, 64)); // a7 = SYS_write (64)
                                words.push(0x0000_0073); // ecall
                            }
                        }
                        "print_i64" if c.args.len() == 1 => {
                            // Convert signed i64 in a0 to ASCII decimal + '\n' on stack & SYS_write
                            load_val(words, 10, c.args[0]); // a0 = val
                            emit_decimal_line(words);
                            // write(1, p, (sp + 32) - p)
                            words.push(enc_addi(12, 2, 32)); // a2 = sp + 32
                            words.push(enc_r(0x20, 5, 12, 0, 12, 0x33)); // a2 -= p
                            words.push(enc_addi(11, 5, 0)); // a1 = p
                            words.push(enc_addi(10, 0, 1)); // a0 = 1
                            words.push(enc_addi(17, 0, 64)); // a7 = SYS_write
                            words.push(0x0000_0073); // ecall
                            words.push(enc_addi(2, 2, 32)); // sp += 32
                        }
                        _ => {
                            for (i, &avid) in c.args.iter().take(8).enumerate() {
                                load_val(words, (10 + i) as u8, avid);
                            }
                            let idx = words.len();
                            words.push(0x0000_00EF); // patched jal ra
                            call_patches.push(RvCallPatch {
                                inst_idx: idx,
                                target_fn: c.callee.clone(),
                            });
                            store_val(words, 10, vid);
                        }
                    }
                }
                OpCode::Jump => {
                    if next_bb_id != Some(op.a) {
                        let idx = words.len();
                        words.push(0x0000_006F);
                        br_patches.push(RvBranchPatch {
                            inst_idx: idx,
                            target_bb: op.a,
                            is_beq_zero: false,
                        });
                    }
                }
                OpCode::BranchIf => {
                    let br = &f.branches[op.a as usize];
                    let cr = reg_of_val(words, br.cond, 5);
                    // bne cr, x0, +8 (skip over jal else_bb) — gives full ±1MB branch range!
                    words.push(enc_beq(cr, 0, 8) | (1 << 12));
                    let j_else = words.len();
                    words.push(0x0000_006F); // jal x0, else_bb
                    br_patches.push(RvBranchPatch {
                        inst_idx: j_else,
                        target_bb: br.else_bb,
                        is_beq_zero: false,
                    });
                    if next_bb_id != Some(br.then_bb) {
                        let j_then = words.len();
                        words.push(0x0000_006F); // jal x0, then_bb
                        br_patches.push(RvBranchPatch {
                            inst_idx: j_then,
                            target_bb: br.then_bb,
                            is_beq_zero: false,
                        });
                    }
                }
                OpCode::Ret => {
                    load_val(words, 10, op.a);
                    emit_rv64_epilogue(words, frame_bytes, &regalloc.used_regs, saved_reg_base);
                }
                OpCode::RetVoid => {
                    words.push(enc_addi(10, 0, 0));
                    emit_rv64_epilogue(words, frame_bytes, &regalloc.used_regs, saved_reg_base);
                }
                other => {
                    return Err(format!(
                        "riscv64 backend does not support `{other:?}` yet (in `{}`)",
                        f.name
                    ))
                }
            }
        }
    }

    for bp in br_patches {
        let tw = bb_starts[&bp.target_bb];
        let byte_delta = ((tw as i64 - bp.inst_idx as i64) * 4) as i32;
        if bp.is_beq_zero {
            words[bp.inst_idx] = enc_beq(5, 0, byte_delta);
        } else {
            words[bp.inst_idx] = enc_jal(0, byte_delta);
        }
    }

    Ok(())
}

fn emit_rv64_epilogue(
    words: &mut Vec<u32>,
    frame_bytes: i32,
    used_regs: &[u8],
    saved_reg_base: i32,
) {
    for (idx, &reg) in used_regs.iter().enumerate() {
        emit_ld_sp(words, reg, saved_reg_base + (idx as i32) * 8);
    }
    words.push(enc_ld(1, 2, 0));
    words.push(enc_ld(8, 2, 8));
    emit_addi_sp(words, 2, frame_bytes);
    words.push(0x0000_8067); // jalr x0, 0(ra) (ret)
}

fn emit_li_i32_t6(words: &mut Vec<u32>, off: i32) {
    let hi20 = ((off.wrapping_add(0x800)) >> 12) & 0xF_FFFF;
    let lo12 = off.wrapping_sub(hi20 << 12);
    // lui t6, hi20
    words.push(((hi20 as u32) << 12) | (31 << 7) | 0x37);
    if lo12 != 0 {
        words.push(enc_addi(31, 31, lo12));
    }
}

fn emit_addi_sp(words: &mut Vec<u32>, rd: u8, off: i32) {
    if (-2048..=2047).contains(&off) {
        words.push(enc_addi(rd, 2, off));
    } else {
        emit_li_i32_t6(words, off);
        words.push(enc_r(0, 31, 2, 0, rd, 0x33)); // add rd, sp, t6
    }
}

fn emit_ld_sp(words: &mut Vec<u32>, rd: u8, off: i32) {
    if (-2048..=2047).contains(&off) {
        words.push(enc_ld(rd, 2, off));
    } else {
        emit_li_i32_t6(words, off);
        words.push(enc_r(0, 31, 2, 0, 31, 0x33)); // add t6, sp, t6
        words.push(enc_ld(rd, 31, 0));
    }
}

fn emit_sd_sp(words: &mut Vec<u32>, rs: u8, off: i32) {
    if (-2048..=2047).contains(&off) {
        words.push(enc_sd(rs, 2, off));
    } else {
        emit_li_i32_t6(words, off);
        words.push(enc_r(0, 31, 2, 0, 31, 0x33)); // add t6, sp, t6
        words.push(enc_sd(rs, 31, 0));
    }
}

fn emit_li_rv64(words: &mut Vec<u32>, rd: u8, val: i64) {
    if (-2048..=2047).contains(&val) {
        words.push(enc_addi(rd, 0, val as i32));
    } else {
        // Materialize arbitrary 64-bit constant cleanly via shift-and-add chunks
        words.push(enc_addi(rd, 0, 0));
        for shift in (0..64).step_by(11).rev() {
            let chunk = ((val as u64 >> shift) & 0x7FF) as i32;
            if shift < 53 {
                // slli rd, rd, 11
                words.push(0x00B0_1013 | (u32::from(rd) << 15) | (u32::from(rd) << 7));
            }
            if chunk != 0 {
                words.push(enc_addi(rd, rd, chunk));
            }
        }
    }
}

fn enc_r(funct7: u8, rs2: u8, rs1: u8, funct3: u8, rd: u8, opcode: u8) -> u32 {
    (u32::from(funct7) << 25)
        | (u32::from(rs2) << 20)
        | (u32::from(rs1) << 15)
        | (u32::from(funct3) << 12)
        | (u32::from(rd) << 7)
        | u32::from(opcode)
}

fn enc_addi(rd: u8, rs1: u8, imm12: i32) -> u32 {
    (((imm12 as u32) & 0xFFF) << 20) | (u32::from(rs1) << 15) | (u32::from(rd) << 7) | 0x13
}

fn enc_xori(rd: u8, rs1: u8, imm12: i32) -> u32 {
    (((imm12 as u32) & 0xFFF) << 20)
        | (u32::from(rs1) << 15)
        | (4u32 << 12)
        | (u32::from(rd) << 7)
        | 0x13
}

fn enc_ld(rd: u8, rs1: u8, imm12: i32) -> u32 {
    (((imm12 as u32) & 0xFFF) << 20)
        | (u32::from(rs1) << 15)
        | (3u32 << 12)
        | (u32::from(rd) << 7)
        | 0x03
}

fn enc_sd(rs2: u8, rs1: u8, imm12: i32) -> u32 {
    let u = (imm12 as u32) & 0xFFF;
    let hi = (u >> 5) & 0x7F;
    let lo = u & 0x1F;
    (hi << 25) | (u32::from(rs2) << 20) | (u32::from(rs1) << 15) | (3u32 << 12) | (lo << 7) | 0x23
}

fn enc_sb(rs2: u8, rs1: u8, imm12: i32) -> u32 {
    let u = (imm12 as u32) & 0xFFF;
    let hi = (u >> 5) & 0x7F;
    let lo = u & 0x1F;
    (hi << 25) | (u32::from(rs2) << 20) | (u32::from(rs1) << 15) | (lo << 7) | 0x23
}

fn enc_bne(rs1: u8, rs2: u8, off: i32) -> u32 {
    enc_beq(rs1, rs2, off) | (1u32 << 12)
}

fn enc_beq(rs1: u8, rs2: u8, off: i32) -> u32 {
    let u = off as u32;
    let b12 = (u >> 12) & 1;
    let b11 = (u >> 11) & 1;
    let b10_5 = (u >> 5) & 0x3F;
    let b4_1 = (u >> 1) & 0xF;
    (b12 << 31)
        | (b10_5 << 25)
        | (u32::from(rs2) << 20)
        | (u32::from(rs1) << 15)
        | (b4_1 << 8)
        | (b11 << 7)
        | 0x63
}

fn enc_jal(rd: u8, off: i32) -> u32 {
    let u = off as u32;
    let b20 = (u >> 20) & 1;
    let b19_12 = (u >> 12) & 0xFF;
    let b11 = (u >> 11) & 1;
    let b10_1 = (u >> 1) & 0x3FF;
    (b20 << 31) | (b10_1 << 21) | (b11 << 20) | (b19_12 << 12) | (u32::from(rd) << 7) | 0x6F
}
