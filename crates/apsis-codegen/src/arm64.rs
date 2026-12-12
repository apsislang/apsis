//! Native `aarch64` (ARMv8-A 64-bit) machine code generator from `ApsisIR`.
//! Supports hardware IEEE-754 `f64`, inter-procedural calls, and native `stdout` (`print_str` / `print_i64`)
//! on both `macOS arm64` (via `dyld` `_write` GOT slot) and `Linux arm64` (via `SYS_write`).

use std::collections::BTreeMap;
use apsis_ir::{BlockId, IrFunction, IrModule, IrType, OpCode, ValueId};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arm64Abi {
    Macos {
        text_offset: usize,
        got_vaddr_off: usize,
    },
    Linux,
}

pub struct CompiledArm64 {
    pub code: Vec<u8>,
    pub fn_offsets: BTreeMap<String, usize>,
}

struct CallPatch {
    inst_idx: usize,
    target_fn: String,
}

struct BranchPatch {
    inst_idx: usize,
    target_bb: BlockId,
    is_cbz_x9: bool,
}

struct StrAdrPatch {
    inst_idx: usize,
    rodata_off: usize,
}

pub fn compile_module_arm64(module: &IrModule, abi: Arm64Abi) -> Result<CompiledArm64, String> {
    let mut words: Vec<u32> = Vec::new();
    let mut fn_word_offsets: BTreeMap<String, usize> = BTreeMap::new();
    let mut call_patches: Vec<CallPatch> = Vec::new();
    let mut str_patches: Vec<StrAdrPatch> = Vec::new();
    let mut rodata: Vec<u8> = Vec::new();

    let needs_print_i64 = module
        .functions
        .iter()
        .any(|f| f.calls.iter().any(|c| c.callee == "print_i64"));

    if needs_print_i64 {
        fn_word_offsets.insert("__apsis_print_i64".to_string(), words.len());
        emit_print_i64_helper(&mut words, abi);
    }

    for f in &module.functions {
        fn_word_offsets.insert(f.name.clone(), words.len());
        compile_fn_arm64(
            f,
            abi,
            &mut words,
            &mut call_patches,
            &mut str_patches,
            &mut rodata,
        )?;
    }

    // Patch inter-procedural `BL` 26-bit signed word displacements
    for patch in call_patches {
        let Some(&target_word) = fn_word_offsets.get(&patch.target_fn) else {
            return Err(format!("undefined native symbol `{}`", patch.target_fn));
        };
        let delta = (target_word as i64) - (patch.inst_idx as i64);
        let imm26 = (delta as u32) & 0x03FF_FFFF;
        words[patch.inst_idx] = 0x9400_0000 | imm26;
    }

    let rodata_base_byte = words.len() * 4;
    for sp in str_patches {
        let target_byte = (rodata_base_byte + sp.rodata_off) as i64;
        let pc_byte = (sp.inst_idx * 4) as i64;
        let delta = target_byte - pc_byte;
        let immlo = ((delta as u32) & 0x3) << 29;
        let immhi = (((delta as u32) >> 2) & 0x7FFFF) << 5;
        words[sp.inst_idx] = 0x1000_0001 | immlo | immhi; // ADR x1, #delta
    }

    let mut code = Vec::with_capacity(words.len() * 4 + rodata.len());
    for w in words {
        code.extend_from_slice(&w.to_le_bytes());
    }
    code.extend_from_slice(&rodata);
    while !code.len().is_multiple_of(4) {
        code.push(0);
    }

    let fn_offsets = fn_word_offsets
        .into_iter()
        .map(|(k, w)| (k, w * 4))
        .collect();

    Ok(CompiledArm64 { code, fn_offsets })
}

pub fn emit_freestanding_arm64(module: &IrModule) -> Result<Vec<u8>, String> {
    let compiled = compile_module_arm64(module, Arm64Abi::Linux)?;
    let Some(&main_off) = compiled.fn_offsets.get("main") else {
        return Err("module has no `main` entrypoint".to_string());
    };
    // Bare-metal ARMv8-A reset stub (8 bytes):
    //   bl main
    //   wfi (0xD503_207F — enter low-power wait with return result in x0)
    let bl_words = ((8 + main_off) / 4) as u32;
    let mut raw = Vec::with_capacity(8 + compiled.code.len());
    raw.extend_from_slice(&(0x9400_0000 | (bl_words & 0x03FF_FFFF)).to_le_bytes());
    raw.extend_from_slice(&0xD503_207Fu32.to_le_bytes());
    raw.extend_from_slice(&compiled.code);
    Ok(raw)
}

#[allow(clippy::too_many_arguments)]
fn compile_fn_arm64(
    f: &IrFunction,
    abi: Arm64Abi,
    words: &mut Vec<u32>,
    call_patches: &mut Vec<CallPatch>,
    str_patches: &mut Vec<StrAdrPatch>,
    rodata: &mut Vec<u8>,
) -> Result<(), String> {
    let extra_array_elems: usize = f.arrays.iter().map(Vec::len).sum();
    let mut extra_arena_qwords: usize = 0;
    for op in &f.ops {
        if matches!(op.opcode, OpCode::Call | OpCode::EffectCall) {
            let c = &f.calls[op.a as usize];
            if matches!(c.callee.as_str(), "arena_new" | "place_sram" | "place_dram")
                && c.args.len() == 1
            {
                let cap_op = f.ops[c.args[0] as usize];
                if cap_op.opcode != OpCode::ConstInt {
                    return Err(format!(
                        "`arena_new` in `{}` requires a compile-time constant capacity on ARM64",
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
    let regalloc = crate::regalloc::allocate_registers(f, &[19, 20, 21, 22, 23, 24, 25, 26]);
    let saved_reg_qwords = regalloc.used_regs.len();
    let total_qwords = 2
        + saved_reg_qwords
        + (f.num_locals as usize)
        + f.ops.len()
        + extra_array_elems
        + extra_arena_qwords;
    let frame_bytes = total_qwords.div_ceil(2) * 16;

    let saved_reg_base = 16u32;
    let locals_base = saved_reg_base + (saved_reg_qwords as u32) * 8;
    let slot_off = |s: u32| -> u32 { locals_base + s * 8 };
    let val_off = |v: ValueId| -> u32 { locals_base + (f.num_locals + v) * 8 };
    let arr_base_start = (locals_base as usize) + ((f.num_locals as usize) + f.ops.len()) * 8;
    let mut cur_arr_byte_off = arr_base_start as u32;
    let mut cur_arena_byte_off = (arr_base_start + extra_array_elems * 8) as u32;

    let load_val = |words: &mut Vec<u32>, rd: u8, v: ValueId| {
        if let Some(reg) = regalloc.reg_of(v) {
            // mov rd, reg  (orr xD, xzr, xR)
            words.push(0xAA00_03E0 | (u32::from(reg & 0x1F) << 16) | u32::from(rd & 0x1F));
        } else {
            emit_ldr_fp(words, rd, val_off(v));
        }
    };
    let store_val = |words: &mut Vec<u32>, rs: u8, v: ValueId| {
        if let Some(reg) = regalloc.reg_of(v) {
            words.push(0xAA00_03E0 | (u32::from(rs & 0x1F) << 16) | u32::from(reg & 0x1F));
        } else {
            emit_str_fp(words, rs, val_off(v));
        }
    };

    emit_sub_sp_any(words, frame_bytes as u64);
    words.push(0xA900_7BFD); // stp x29, x30, [sp]
    words.push(0x9100_03FD); // mov x29, sp
    for (idx, &reg) in regalloc.used_regs.iter().enumerate() {
        emit_str_fp(words, reg, saved_reg_base + (idx as u32) * 8);
    }

    for &vid in &f.blocks[0].insts {
        let op = f.ops[vid as usize];
        if op.opcode == OpCode::Param && op.a < 8 {
            store_val(words, op.a as u8, vid);
        }
    }

    let mut bb_word_starts: BTreeMap<BlockId, usize> = BTreeMap::new();
    let mut br_patches: Vec<BranchPatch> = Vec::new();
    let mut str_vals: BTreeMap<ValueId, (usize, usize)> = BTreeMap::new(); // vid -> (rodata_off, len)

    for bb in &f.blocks {
        bb_word_starts.insert(bb.id, words.len());
        for &vid in &bb.insts {
            let op = f.ops[vid as usize];
            match op.opcode {
                OpCode::Nop | OpCode::Param => {}
                OpCode::ConstStr => {
                    let s = &f.str_pool[op.a as usize];
                    let off = rodata.len();
                    rodata.extend_from_slice(s.as_bytes());
                    rodata.push(b'\n');
                    let len = rodata.len() - off;
                    str_vals.insert(vid, (off, len));
                }
                OpCode::ConstInt => {
                    emit_mov_imm64(words, 9, f.int_pool[op.a as usize] as u64);
                    store_val(words, 9, vid);
                }
                OpCode::ConstBool => {
                    emit_mov_imm64(words, 9, u64::from(op.a != 0));
                    store_val(words, 9, vid);
                }
                OpCode::ConstFloat => {
                    let bits = f.float_pool[op.a as usize].to_bits();
                    emit_mov_imm64(words, 9, bits);
                    store_val(words, 9, vid);
                }
                OpCode::ArrayLit => {
                    let elems = &f.arrays[op.a as usize];
                    let base_off = cur_arr_byte_off;
                    for (i, &evid) in elems.iter().enumerate() {
                        load_val(words, 9, evid);
                        emit_str_fp(words, 9, base_off + (i as u32) * 8);
                    }
                    cur_arr_byte_off += (elems.len() as u32) * 8;
                    // Store pointer `x29 + base_off` into `vid`
                    emit_mov_imm64(words, 9, u64::from(base_off));
                    words.push(0x8B09_03A9); // add x9, x29, x9
                    store_val(words, 9, vid);
                }
                OpCode::ArrayGet => {
                    load_val(words, 9, op.a);  // x9 = array base ptr
                    load_val(words, 10, op.b); // x10 = index
                    words.push(0xF86A_7929);   // ldr x9, [x9, x10, lsl #3]
                    store_val(words, 9, vid);
                }
                OpCode::Move => {
                    if op.flags == 0 {
                        if let Some(&sinfo) = str_vals.get(&op.b) {
                            str_vals.insert(vid, sinfo);
                        }
                        load_val(words, 9, op.b);
                        emit_str_fp(words, 9, slot_off(op.a));
                        store_val(words, 9, vid);
                    } else {
                        emit_ldr_fp(words, 9, slot_off(op.a));
                        store_val(words, 9, vid);
                    }
                }
                OpCode::Neg => {
                    load_val(words, 9, op.a);
                    if op.ty == IrType::F64 {
                        words.push(0x9E67_0129); // fmov d9, x9
                        words.push(0x1E61_4129); // fneg d9, d9
                        words.push(0x9E66_0129); // fmov x9, d9
                    } else {
                        words.push(0xCB09_03E9); // neg x9, x9
                    }
                    store_val(words, 9, vid);
                }
                OpCode::Not => {
                    load_val(words, 9, op.a);
                    words.push(0xEB1F_013F);
                    words.push(0x9A9F_17E9);
                    store_val(words, 9, vid);
                }
                OpCode::BitAnd | OpCode::BitOr | OpCode::BitXor | OpCode::Shl | OpCode::Shr => {
                    load_val(words, 9, op.a);
                    load_val(words, 10, op.b);
                    let inst = match op.opcode {
                        OpCode::BitAnd => 0x8A0A_0129, // and x9, x9, x10
                        OpCode::BitOr => 0xAA0A_0129,  // orr x9, x9, x10
                        OpCode::BitXor => 0xCA0A_0129, // eor x9, x9, x10
                        OpCode::Shl => 0x9ACA_2129,    // lslv x9, x9, x10
                        _ => 0x9ACA_2529,              // lsrv x9, x9, x10
                    };
                    words.push(inst);
                    store_val(words, 9, vid);
                }
                OpCode::Add | OpCode::Sub | OpCode::Mul | OpCode::Div | OpCode::Rem => {
                    load_val(words, 9, op.a);
                    load_val(words, 10, op.b);
                    if op.ty == IrType::F64 {
                        words.push(0x9E67_0129); // fmov d9, x9
                        words.push(0x9E67_014A); // fmov d10, x10
                        match op.opcode {
                            OpCode::Add => words.push(0x1E6A_2929),
                            OpCode::Sub => words.push(0x1E6A_3929),
                            OpCode::Mul => words.push(0x1E6A_0929),
                            OpCode::Div => words.push(0x1E6A_1929),
                            _ => {
                                return Err(format!(
                                    "`%` on f64 is not supported in native ARM64 codegen (in `{}`)",
                                    f.name
                                ))
                            }
                        }
                        words.push(0x9E66_0129); // fmov x9, d9
                    } else {
                        match op.opcode {
                            OpCode::Add => words.push(0x8B0A_0129),
                            OpCode::Sub => words.push(0xCB0A_0129),
                            OpCode::Mul => words.push(0x9B0A_7D29),
                            OpCode::Div => words.push(0x9ACA_0D29),
                            OpCode::Rem => {
                                words.push(0x9ACA_0D2B);
                                words.push(0x9B0A_A569);
                            }
                            _ => unreachable!(),
                        }
                    }
                    store_val(words, 9, vid);
                }
                OpCode::Eq | OpCode::NotEq | OpCode::Lt | OpCode::LtEq | OpCode::Gt | OpCode::GtEq
                | OpCode::And | OpCode::Or => {
                    load_val(words, 9, op.a);
                    load_val(words, 10, op.b);
                    let is_f64 = f.ops[op.a as usize].ty == IrType::F64
                        || f.ops[op.b as usize].ty == IrType::F64;
                    match op.opcode {
                        OpCode::And => words.push(0x8A0A_0129),
                        OpCode::Or => words.push(0xAA0A_0129),
                        _ if is_f64 => {
                            words.push(0x9E67_0129); // fmov d9, x9
                            words.push(0x9E67_014A); // fmov d10, x10
                            words.push(0x1E6A_2120); // fcmp d9, d10
                            // `cset` encodes the *inverted* condition. Float conditions chosen so
                            // ordered compares are false on NaN (MI/LS/GT/GE/EQ) and `!=` is true.
                            let inv_cond: u32 = match op.opcode {
                                OpCode::Eq => 0x1,    // EQ -> NE
                                OpCode::NotEq => 0x0, // NE -> EQ
                                OpCode::Lt => 0x5,    // MI -> PL
                                OpCode::LtEq => 0x8,  // LS -> HI
                                OpCode::Gt => 0xD,    // GT -> LE
                                OpCode::GtEq => 0xB,  // GE -> LT
                                _ => unreachable!(),
                            };
                            words.push(0x9A9F_07E9 | (inv_cond << 12));
                        }
                        _ => {
                            words.push(0xEB0A_013F); // cmp x9, x10
                            let inv_cond: u32 = match op.opcode {
                                OpCode::Eq => 0x1,
                                OpCode::NotEq => 0x0,
                                OpCode::Lt => 0xA,
                                OpCode::GtEq => 0xB,
                                OpCode::Gt => 0xD,
                                OpCode::LtEq => 0xC,
                                _ => unreachable!(),
                            };
                            words.push(0x9A9F_07E9 | (inv_cond << 12));
                        }
                    }
                    store_val(words, 9, vid);
                }
                OpCode::ClaimWrap => {
                    load_val(words, 9, op.a);
                    store_val(words, 9, vid);
                }
                OpCode::VerifyOr => {
                    // Epistemic gate: result = pred(candidate, captures...) ? candidate : fallback
                    let v = &f.verifies[op.a as usize];
                    if 1 + v.captures.len() > 8 {
                        return Err(format!(
                            "verify_or predicate `{}` has more than 7 captures (ARM64 backend limit)",
                            v.pred_fn
                        ));
                    }
                    load_val(words, 0, v.claim);
                    for (i, &cid) in v.captures.iter().enumerate() {
                        load_val(words, (1 + i) as u8, cid);
                    }
                    let call_idx = words.len();
                    words.push(0x9400_0000);
                    call_patches.push(CallPatch {
                        inst_idx: call_idx,
                        target_fn: v.pred_fn.clone(),
                    });
                    load_val(words, 10, v.fallback);
                    load_val(words, 9, v.claim);
                    words.push(0xF100_001F); // cmp x0, #0
                    words.push(0x9A8A_1129); // csel x9, x9, x10, ne
                    store_val(words, 9, vid);
                }
                OpCode::Call | OpCode::EffectCall => {
                    let c = &f.calls[op.a as usize];
                    if matches!(c.callee.as_str(), "arena_new" | "place_sram" | "place_dram")
                        && c.args.len() == 1
                    {
                        let cap_op = f.ops[c.args[0] as usize];
                        let cap = f.int_pool[cap_op.a as usize].max(0) as usize;
                        emit_mov_imm64(words, 9, u64::from(cur_arena_byte_off));
                        words.push(0x8B09_03A9); // add x9, x29, x9
                        words.push(0xF900_013F); // str xzr, [x9, #0] (len = 0)
                        load_val(words, 10, c.args[0]);
                        words.push(0xF900_052A); // str x10, [x9, #8] (cap)
                        store_val(words, 9, vid);
                        cur_arena_byte_off += ((2 + cap) * 8) as u32;
                    } else if matches!(c.callee.as_str(), "arena_push" | "place_push")
                        && c.args.len() == 2
                    {
                        load_val(words, 9, c.args[0]);
                        load_val(words, 10, c.args[1]);
                        words.push(0xF940_012B); // ldr x11, [x9, #0] (idx = len)
                        words.push(0x9100_412C); // add x12, x9, #16
                        words.push(0xF82B_798A); // str x10, [x12, x11, lsl #3]
                        words.push(0x9100_056C); // add x12, x11, #1
                        words.push(0xF900_012C); // str x12, [x9, #0]
                        store_val(words, 11, vid);
                    } else if matches!(c.callee.as_str(), "arena_get" | "place_get")
                        && c.args.len() == 2
                    {
                        load_val(words, 9, c.args[0]);
                        load_val(words, 10, c.args[1]);
                        words.push(0x9100_412B); // add x11, x9, #16
                        words.push(0xF86A_7969); // ldr x9, [x11, x10, lsl #3]
                        store_val(words, 9, vid);
                    } else if matches!(c.callee.as_str(), "arena_set" | "place_set")
                        && c.args.len() == 3
                    {
                        load_val(words, 9, c.args[0]);
                        load_val(words, 10, c.args[1]);
                        load_val(words, 11, c.args[2]);
                        words.push(0x9100_412C); // add x12, x9, #16
                        words.push(0xF82A_798B); // str x11, [x12, x10, lsl #3]
                    } else if matches!(c.callee.as_str(), "arena_len" | "place_len")
                        && c.args.len() == 1
                    {
                        load_val(words, 9, c.args[0]);
                        words.push(0xF940_0129); // ldr x9, [x9, #0]
                        store_val(words, 9, vid);
                    } else if matches!(c.callee.as_str(), "arena_cap" | "place_cap")
                        && c.args.len() == 1
                    {
                        load_val(words, 9, c.args[0]);
                        words.push(0xF940_0529); // ldr x9, [x9, #8]
                        store_val(words, 9, vid);
                    } else if matches!(c.callee.as_str(), "arena_reset" | "place_reset")
                        && c.args.len() == 1
                    {
                        load_val(words, 9, c.args[0]);
                        words.push(0xF900_013F); // str xzr, [x9, #0]
                    } else if c.callee == "place_dma_copy" && c.args.len() == 2 {
                        load_val(words, 9, c.args[0]); // dst
                        load_val(words, 10, c.args[1]); // src
                        words.push(0xF940_014B); // ldr x11, [x10, #0] (src.len)
                        words.push(0xF940_052C); // ldr x12, [x9, #8] (dst.cap)
                        words.push(0xEB0C_017F); // cmp x11, x12
                        words.push(0x9A8C_916B); // csel x11, x11, x12, ls (count)
                        words.push(0xF900_012B); // str x11, [x9, #0] (dst.len = count)
                        words.push(0xD280_000C); // mov x12, #0 (i = 0)
                        words.push(0x9100_412D); // add x13, x9, #16
                        words.push(0x9100_414E); // add x14, x10, #16
                        // loop:
                        words.push(0xEB0B_019F); // cmp x12, x11
                        words.push(0x5400_00AA); // b.ge +20 (5 insts)
                        words.push(0xF86C_79CF); // ldr x15, [x14, x12, lsl #3]
                        words.push(0xF82C_79AF); // str x15, [x13, x12, lsl #3]
                        words.push(0x9100_058C); // add x12, x12, #1
                        words.push(0x17FF_FFFB); // b -20
                        store_val(words, 11, vid);
                    } else if matches!(c.callee.as_str(), "arena_free" | "place_free")
                        && c.args.len() == 1
                    {
                        // Stack-backed region reclaimed deterministically on frame exit.
                    } else if c.callee == "budget_new" && c.args.len() == 1 {
                        emit_mov_imm64(words, 9, u64::from(cur_arena_byte_off));
                        words.push(0x8B09_03A9); // add x9, x29, x9
                        load_val(words, 10, c.args[0]);
                        words.push(0xF900_012A); // str x10, [x9, #0]
                        store_val(words, 9, vid);
                        cur_arena_byte_off += 8;
                    } else if c.callee == "budget_remaining" && c.args.len() == 1 {
                        load_val(words, 9, c.args[0]);
                        words.push(0xF940_0129); // ldr x9, [x9, #0]
                        store_val(words, 9, vid);
                    } else if c.callee == "budget_try_spend" && c.args.len() == 2 {
                        // x9 = ptr, x10 = cost, x11 = rem
                        load_val(words, 9, c.args[0]);
                        load_val(words, 10, c.args[1]);
                        words.push(0xF940_012B); // ldr x11, [x9, #0]
                        words.push(0xEB0B_015F); // cmp x10, x11 (cost vs rem)
                        words.push(0x9A9F_C7EC); // cset x12, le (inv(le)=gt=0xC)
                        words.push(0xCB0A_016D); // sub x13, x11, x10
                        words.push(0x9A8B_D1AD); // csel x13, x13, x11, le (cond=le=0xD)
                        words.push(0xF900_012D); // str x13, [x9, #0]
                        store_val(words, 12, vid);
                    } else if c.callee == "budget_close" && c.args.len() == 1 {
                        // Stack-backed budget cell reclaimed on frame exit.
                    } else if c.callee == "i64_to_f64" && c.args.len() == 1 {
                        load_val(words, 9, c.args[0]);
                        words.push(0x9E62_0129); // scvtf d9, x9
                        words.push(0x9E66_0129); // fmov x9, d9
                        store_val(words, 9, vid);
                    } else if c.callee == "f64_to_i64" && c.args.len() == 1 {
                        load_val(words, 9, c.args[0]);
                        words.push(0x9E67_0129); // fmov d9, x9
                        words.push(0x9E78_0129); // fcvtzs x9, d9
                        store_val(words, 9, vid);
                    } else if c.callee == "print_i64" && c.args.len() == 1 {
                        load_val(words, 0, c.args[0]);
                        let call_idx = words.len();
                        words.push(0x9400_0000);
                        call_patches.push(CallPatch {
                            inst_idx: call_idx,
                            target_fn: "__apsis_print_i64".to_string(),
                        });
                    } else if c.callee == "print_str" && c.args.len() == 1 {
                        if let Some(&(roff, rlen)) = str_vals.get(&c.args[0]) {
                            emit_mov_imm64(words, 0, 1); // fd = 1 (stdout)
                            let adr_idx = words.len();
                            words.push(0x1000_0001); // patched ADR x1, rodata_str
                            str_patches.push(StrAdrPatch {
                                inst_idx: adr_idx,
                                rodata_off: roff,
                            });
                            emit_mov_imm64(words, 2, rlen as u64);
                            emit_os_write_call(words, abi);
                        }
                    } else {
                        for (i, &arg_vid) in c.args.iter().take(8).enumerate() {
                            load_val(words, i as u8, arg_vid);
                        }
                        let call_idx = words.len();
                        words.push(0x9400_0000);
                        call_patches.push(CallPatch {
                            inst_idx: call_idx,
                            target_fn: c.callee.clone(),
                        });
                        store_val(words, 0, vid);
                    }
                }
                OpCode::Jump => {
                    let idx = words.len();
                    words.push(0x1400_0000);
                    br_patches.push(BranchPatch {
                        inst_idx: idx,
                        target_bb: op.a,
                        is_cbz_x9: false,
                    });
                }
                OpCode::BranchIf => {
                    let br = &f.branches[op.a as usize];
                    load_val(words, 9, br.cond);
                    let cbz_idx = words.len();
                    words.push(0xB400_0009);
                    br_patches.push(BranchPatch {
                        inst_idx: cbz_idx,
                        target_bb: br.else_bb,
                        is_cbz_x9: true,
                    });
                    let b_idx = words.len();
                    words.push(0x1400_0000);
                    br_patches.push(BranchPatch {
                        inst_idx: b_idx,
                        target_bb: br.then_bb,
                        is_cbz_x9: false,
                    });
                }
                OpCode::Ret => {
                    load_val(words, 0, op.a);
                    for (idx, &reg) in regalloc.used_regs.iter().enumerate() {
                        emit_ldr_fp(words, reg, saved_reg_base + (idx as u32) * 8);
                    }
                    emit_epilogue_any(words, frame_bytes as u64);
                }
                OpCode::RetVoid => {
                    emit_mov_imm64(words, 0, 0);
                    for (idx, &reg) in regalloc.used_regs.iter().enumerate() {
                        emit_ldr_fp(words, reg, saved_reg_base + (idx as u32) * 8);
                    }
                    emit_epilogue_any(words, frame_bytes as u64);
                }
                other => {
                    return Err(format!(
                        "native ARM64 codegen does not support `{other:?}` yet (in `{}`)",
                        f.name
                    ));
                }
            }
        }
    }

    for bp in br_patches {
        let target_w = bb_word_starts[&bp.target_bb];
        let delta = (target_w as i64) - (bp.inst_idx as i64);
        if bp.is_cbz_x9 {
            let imm19 = ((delta as u32) & 0x0007_FFFF) << 5;
            words[bp.inst_idx] = 0xB400_0009 | imm19;
        } else {
            let imm26 = (delta as u32) & 0x03FF_FFFF;
            words[bp.inst_idx] = 0x1400_0000 | imm26;
        }
    }

    Ok(())
}

/// Pure-ARM64 signed 64-bit integer-to-ASCII + newline stdout printer (`__apsis_print_i64`).
fn emit_print_i64_helper(words: &mut Vec<u32>, abi: Arm64Abi) {
    words.push(enc_sub_sp(48));
    words.push(0xA900_7BFD); // stp x29, x30, [sp]
    words.push(enc_add_imm(11, 31, 47)); // add x11, sp, #47
    words.push(0x5280_014C); // movz w12, #10 ('\n')
    words.push(0x3900_016C); // strb w12, [x11]

    words.push(0xD280_000D); // movz x13, #0 (is_neg = 0)
    words.push(0xF100_001F); // cmp x0, #0
    words.push(0x5400_006A); // b.ge +3 (skip neg)
    words.push(0xCB00_03E0); // neg x0, x0
    words.push(0xD280_002D); // movz x13, #1

    words.push(0xD280_014A); // movz x10, #10
    let loop_top = words.len();
    words.push(enc_sub_imm(11, 11, 1)); // sub x11, x11, #1
    words.push(0x9ACA_080E); // udiv x14, x0, x10
    words.push(0x9B0A_81CF); // msub x15, x14, x10, x0 (rem = x0 - x14*10)
    words.push(enc_add_imm(15, 15, 48)); // add x15, x15, #'0'
    words.push(0x3900_016F); // strb w15, [x11]
    words.push(0xAA0E_03E0); // mov x0, x14
    let cbnz_idx = words.len();
    let back_delta = (loop_top as i64) - (cbnz_idx as i64);
    words.push(0xB500_0000 | (((back_delta as u32) & 0x0007_FFFF) << 5)); // cbnz x0, loop_top

    words.push(0xB400_008D); // cbz x13, +4 (skip '-')
    words.push(enc_sub_imm(11, 11, 1));
    words.push(0x5280_05AF); // movz w15, #45 ('-')
    words.push(0x3900_016F); // strb w15, [x11]

    words.push(enc_add_imm(12, 31, 48)); // add x12, sp, #48
    words.push(0xCB0B_0182); // sub x2, x12, x11 (len)
    words.push(0xAA0B_03E1); // mov x1, x11 (buf)
    words.push(0xD280_0020); // movz x0, #1 (stdout)
    emit_os_write_call(words, abi);

    words.push(0xA940_7BFD); // ldp x29, x30, [sp]
    words.push(enc_add_sp(48));
    words.push(0xD65F_03C0); // ret
}

fn emit_os_write_call(words: &mut Vec<u32>, abi: Arm64Abi) {
    match abi {
        Arm64Abi::Linux => {
            words.push(0xD280_0808); // movz x8, #64 (SYS_write)
            words.push(0xD400_0001); // svc #0
        }
        Arm64Abi::Macos {
            text_offset,
            got_vaddr_off,
        } => {
            let pc_byte = text_offset + words.len() * 4;
            let pc_page = (pc_byte >> 12) as i32;
            let got_page = (got_vaddr_off >> 12) as i32;
            let rel_pages = got_page - pc_page;
            let immlo = ((rel_pages as u32) & 0x3) << 29;
            let immhi = (((rel_pages as u32) >> 2) & 0x7FFFF) << 5;
            words.push(0x9000_0010 | immlo | immhi); // adrp x16, __DATA_CONST@PAGE
            words.push(0xF940_0210); // ldr x16, [x16, #0] (_write GOT entry)
            words.push(0xD63F_0200); // blr x16
        }
    }
}

fn emit_sub_sp_any(words: &mut Vec<u32>, frame_bytes: u64) {
    if frame_bytes < 4096 {
        words.push(enc_sub_sp(frame_bytes as u32));
    } else {
        emit_mov_imm64(words, 16, frame_bytes);
        words.push(0xCB30_63FF); // sub sp, sp, x16 (extended register)
    }
}

fn emit_epilogue_any(words: &mut Vec<u32>, frame_bytes: u64) {
    words.push(0xA940_7BFD); // ldp x29, x30, [sp]
    if frame_bytes < 4096 {
        words.push(enc_add_sp(frame_bytes as u32));
    } else {
        emit_mov_imm64(words, 16, frame_bytes);
        words.push(0x8B30_63FF); // add sp, sp, x16
    }
    words.push(0xD65F_03C0);
}

fn emit_str_fp(words: &mut Vec<u32>, reg: u8, byte_off: u32) {
    if byte_off / 8 < 4096 {
        words.push(enc_str_x(reg, byte_off));
    } else {
        emit_mov_imm64(words, 17, u64::from(byte_off));
        words.push(0xF831_6BA0 | u32::from(reg & 0x1F)); // str xR, [x29, x17]
    }
}

fn emit_ldr_fp(words: &mut Vec<u32>, reg: u8, byte_off: u32) {
    if byte_off / 8 < 4096 {
        words.push(enc_ldr_x(reg, byte_off));
    } else {
        emit_mov_imm64(words, 17, u64::from(byte_off));
        words.push(0xF871_6BA0 | u32::from(reg & 0x1F)); // ldr xR, [x29, x17]
    }
}

fn enc_sub_sp(imm12: u32) -> u32 {
    0xD100_03FF | ((imm12 & 0xFFF) << 10)
}

fn enc_add_sp(imm12: u32) -> u32 {
    0x9100_03FF | ((imm12 & 0xFFF) << 10)
}

fn enc_add_imm(rd: u8, rn: u8, imm12: u32) -> u32 {
    0x9100_0000 | ((imm12 & 0xFFF) << 10) | (u32::from(rn & 0x1F) << 5) | u32::from(rd & 0x1F)
}

fn enc_sub_imm(rd: u8, rn: u8, imm12: u32) -> u32 {
    0xD100_0000 | ((imm12 & 0xFFF) << 10) | (u32::from(rn & 0x1F) << 5) | u32::from(rd & 0x1F)
}

fn enc_str_x(reg: u8, byte_off: u32) -> u32 {
    let scaled = (byte_off / 8) & 0xFFF;
    0xF900_03E0 | (scaled << 10) | u32::from(reg & 0x1F)
}

fn enc_ldr_x(reg: u8, byte_off: u32) -> u32 {
    let scaled = (byte_off / 8) & 0xFFF;
    0xF940_03E0 | (scaled << 10) | u32::from(reg & 0x1F)
}

fn emit_mov_imm64(words: &mut Vec<u32>, reg: u8, val: u64) {
    let r = u32::from(reg & 0x1F);
    let hw0 = (val & 0xFFFF) as u32;
    words.push(0xD280_0000 | (hw0 << 5) | r);
    for shift in [1u32, 2, 3] {
        let hw = ((val >> (shift * 16)) & 0xFFFF) as u32;
        if hw != 0 {
            words.push(0xF280_0000 | (shift << 21) | (hw << 5) | r);
        }
    }
}
