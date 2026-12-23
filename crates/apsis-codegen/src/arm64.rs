//! Native `aarch64` (ARMv8-A 64-bit) machine code generator from `ApsisIR`.
//! Supports hardware IEEE-754 `f64`, inter-procedural calls, and native `stdout` (`print_str` / `print_i64`)
//! on both `macOS arm64` (via `dyld` `_write` GOT slot) and `Linux arm64` (via `SYS_write`).

use apsis_ir::{BlockId, IrFunction, IrModule, IrType, OpCode, ValueId};
use std::collections::BTreeMap;

/// Encodes a 64-bit integer into ARMv8-A `(N << 22) | (immr << 16) | (imms << 10)` bitmask
/// immediate format for `AND`/`ORR`/`EOR`/`ANDS` (`sf = 1`), covering all 2-, 4-, 8-, 16-, 32-,
/// and 64-bit repeating rotated contiguous 1-bit patterns (e.g. `0x0101010101010101`, `0x8080808080808080`).
pub(crate) fn encode_arm64_logical_imm(val: u64) -> Option<u32> {
    if val == 0 || val == u64::MAX {
        return None;
    }
    let mut size = 64u32;
    for s in [2u32, 4, 8, 16, 32] {
        let emask = (1u64 << s) - 1;
        let elem = val & emask;
        let mut rep = 0u64;
        let mut sh = 0u32;
        while sh < 64 {
            rep |= elem << sh;
            sh += s;
        }
        if rep == val {
            size = s;
            break;
        }
    }
    let emask = if size == 64 {
        u64::MAX
    } else {
        (1u64 << size) - 1
    };
    let elem = val & emask;
    let ones = elem.count_ones();
    if ones == 0 || ones >= size {
        return None;
    }
    let base = (1u64 << ones) - 1;
    for r in 0..size {
        let rot = if r == 0 {
            base
        } else {
            ((base >> r) | (base << (size - r))) & emask
        };
        if rot == elem {
            let s = ones - 1;
            let (n, imms) = if size == 64 {
                (1u32, s)
            } else {
                let prefix = (!((size * 2) - 1)) & 0x3F;
                (0u32, prefix | s)
            };
            return Some((n << 22) | (r << 16) | (imms << 10));
        }
    }
    None
}

/// Inverse of [`encode_arm64_logical_imm`] (`DecodeBitMasks` for 64-bit `sf = 1`).
pub(crate) fn decode_arm64_logical_imm(n: u32, immr: u32, imms: u32) -> Option<u64> {
    let combined = ((n & 1) << 6) | ((!imms) & 0x3F);
    if combined == 0 {
        return None;
    }
    let len = 31 - combined.leading_zeros();
    if len < 1 {
        return None;
    }
    let size = 1u32 << len;
    let levels = size - 1;
    let s = imms & levels;
    if s == levels {
        return None;
    }
    let r = immr & levels;
    let ones = s + 1;
    let emask = if size == 64 {
        u64::MAX
    } else {
        (1u64 << size) - 1
    };
    let base = if ones == 64 {
        u64::MAX
    } else {
        (1u64 << ones) - 1
    };
    let rot = if r == 0 {
        base
    } else {
        ((base >> r) | (base << (size - r))) & emask
    };
    let mut out = 0u64;
    let mut sh = 0u32;
    while sh < 64 {
        out |= rot << sh;
        sh += size;
    }
    Some(out)
}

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

#[derive(Debug, Clone, Copy)]
enum BranchKind {
    Uncond,
    Cbz(u8),
    Cond(u32),
}

struct BranchPatch {
    inst_idx: usize,
    target_bb: BlockId,
    kind: BranchKind,
}

struct StrAdrPatch {
    inst_idx: usize,
    rodata_off: usize,
}

fn emit_rodata_adr(
    words: &mut Vec<u32>,
    str_patches: &mut Vec<StrAdrPatch>,
    rd: u8,
    rodata_off: usize,
) {
    let adr_idx = words.len();
    words.push(0x1000_0000 | u32::from(rd & 0x1F)); // ADR Xd, #0 (or #delta if < 1 MB)
    words.push(0xD503_201F); // NOP (patched to ADD Xd, Xd, #hi12, LSL #12 if >= 1 MB)
    words.push(0xD503_201F); // NOP (patched to ADD Xd, Xd, #lo12 if >= 1 MB)
    str_patches.push(StrAdrPatch {
        inst_idx: adr_idx,
        rodata_off,
    });
}

pub fn compile_module_arm64(module: &IrModule, abi: Arm64Abi) -> Result<CompiledArm64, String> {
    let mut pruned;
    let module = if module.functions.iter().any(|f| f.name == "main") {
        pruned = module.clone();
        let _ = apsis_ir::prune_unreachable_functions(&mut pruned, &["main"]);
        &pruned
    } else {
        module
    };
    compile_text(module, abi, true)
}

fn compile_text(module: &IrModule, abi: Arm64Abi, host_io: bool) -> Result<CompiledArm64, String> {
    let mut words: Vec<u32> = Vec::new();
    let mut fn_word_offsets: BTreeMap<String, usize> = BTreeMap::new();
    let mut call_patches: Vec<CallPatch> = Vec::new();
    let mut str_patches: Vec<StrAdrPatch> = Vec::new();
    let mut rodata: Vec<u8> = Vec::new();

    let needs_print_i64 = host_io
        && module
            .functions
            .iter()
            .any(|f| f.calls.iter().any(|c| c.callee == "print_i64"));

    if needs_print_i64 {
        fn_word_offsets.insert("__apsis_print_i64".to_string(), words.len());
        emit_print_i64_helper(&mut words, abi);
    }

    let needs_cli = host_io
        && module.functions.iter().any(|f| {
            f.calls
                .iter()
                .any(|c| matches!(c.callee.as_str(), "cli_argc" | "cli_arg_arena_u8"))
        });
    let cli_rodata_off: Option<usize> = if needs_cli && matches!(abi, Arm64Abi::Linux) {
        while !rodata.len().is_multiple_of(8) {
            rodata.push(0);
        }
        let off = rodata.len();
        rodata.extend_from_slice(&[0u8; 16]);
        Some(off)
    } else {
        None
    };

    for f in &module.functions {
        fn_word_offsets.insert(f.name.clone(), words.len());
        compile_fn_arm64(
            f,
            abi,
            needs_cli,
            cli_rodata_off,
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
        let rd = words[sp.inst_idx] & 0x1F;
        if (0..1_048_576).contains(&delta) {
            let immlo = ((delta as u32) & 0x3) << 29;
            let immhi = (((delta as u32) >> 2) & 0x7FFFF) << 5;
            words[sp.inst_idx] = 0x1000_0000 | immlo | immhi | rd; // ADR Xd, #delta
        } else {
            let hi12 = ((delta as u32) >> 12) & 0xFFF;
            let lo12 = (delta as u32) & 0xFFF;
            words[sp.inst_idx] = 0x1000_0000 | rd; // ADR Xd, #0
            words[sp.inst_idx + 1] = 0x9140_0000 | (hi12 << 10) | (rd << 5) | rd;
            words[sp.inst_idx + 2] = 0x9100_0000 | (lo12 << 10) | (rd << 5) | rd;
        }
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

// The caller has checked that no system calls or CLI arguments are needed.
// The integer calling convention for internal calls is shared with Linux.
pub(crate) fn emit_windows_arm64_pe(module: &IrModule) -> Result<Vec<u8>, String> {
    let compiled = compile_text(module, Arm64Abi::Linux, false)?;
    let main = compiled.fn_offsets.get("main").ok_or("missing `main`")? / 4;
    if main + 6 >= 1 << 25 {
        return Err("Windows ARM64 entry branch out of range".into());
    }
    // Preserve the Windows caller's frame, return address and the nonvolatile
    // FP registers used as scratch by the Apsis encoder. BL is at word 5.
    let entry = [
        0xD100_C3FF, // sub sp, sp, #48
        0xA900_7BFD, // stp x29, x30, [sp]
        0x9100_03FD, // mov x29, sp
        0x6D01_27E8, // stp d8, d9, [sp, #16]
        0x6D02_2FEA, // stp d10, d11, [sp, #32]
        0x9400_0000 | (6 + main as u32),
        0x6D41_27E8, // ldp d8, d9, [sp, #16]
        0x6D42_2FEA, // ldp d10, d11, [sp, #32]
        0xA940_7BFD, // ldp x29, x30, [sp]
        0x9100_C3FF, // add sp, sp, #48
        0xD65F_03C0, // ret
    ];
    let mut text = Vec::with_capacity(entry.len() * 4 + compiled.code.len());
    for word in entry {
        text.extend_from_slice(&word.to_le_bytes());
    }
    text.extend_from_slice(&compiled.code);
    Ok(crate::pe::emit(&text, crate::pe::ARM64))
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
    needs_cli: bool,
    cli_rodata_off: Option<usize>,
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
    let has_calls = f.ops.iter().any(|op| match op.opcode {
        OpCode::Call => {
            let callee = f.calls[op.a as usize].callee.as_str();
            !matches!(
                callee,
                "arena_new"
                    | "place_sram"
                    | "place_dram"
                    | "arena_push"
                    | "place_push"
                    | "arena_get"
                    | "place_get"
                    | "arena_set"
                    | "place_set"
                    | "arena_len"
                    | "place_len"
                    | "arena_cap"
                    | "place_cap"
                    | "arena_reset"
                    | "place_reset"
                    | "arena_free"
                    | "place_free"
                    | "budget_new"
                    | "budget_remaining"
                    | "budget_close"
                    | "i64_to_f64"
                    | "f64_to_i64"
                    | "str_len"
                    | "str_byte_at"
            )
        }
        OpCode::EffectCall | OpCode::VerifyOr | OpCode::PushHandler => true,
        _ => false,
    });
    let max_param = f.blocks[0]
        .insts
        .iter()
        .filter_map(|&vid| {
            let op = f.ops[vid as usize];
            if op.opcode == OpCode::Param {
                Some(op.a)
            } else {
                None
            }
        })
        .max()
        .map(|m| (m + 1) as u8)
        .unwrap_or(0);
    let mut avail_regs_vec: Vec<u8> = Vec::with_capacity(20);
    if !has_calls {
        // Leaf functions prefer caller-saved x12..=x15 + unused arg regs x<max_param>..=x7
        // (zero prologue/epilogue save/restore overhead!).
        avail_regs_vec.extend_from_slice(&[12, 13, 14, 15]);
        for r in max_param.max(1)..=7 {
            avail_regs_vec.push(r);
        }
    }
    avail_regs_vec.extend_from_slice(&[19, 20, 21, 22, 23, 24, 25, 26, 27, 28]);
    let regalloc = crate::regalloc::allocate_registers_opts(f, &avail_regs_vec, true);
    let callee_saved_used: Vec<u8> = regalloc
        .used_regs
        .iter()
        .copied()
        .filter(|&r| r >= 19)
        .collect();
    let saved_reg_qwords = callee_saved_used.len();
    let (spill_map, num_spills) = crate::build_live_spill_map(f, &regalloc);
    let total_qwords = 2
        + saved_reg_qwords
        + (f.num_locals as usize)
        + num_spills
        + extra_array_elems
        + extra_arena_qwords;
    let frame_bytes = total_qwords.div_ceil(2) * 16;

    let saved_reg_base = 16u32;
    let locals_base = saved_reg_base + (saved_reg_qwords as u32) * 8;
    let slot_off = |s: u32| -> u32 { locals_base + s * 8 };
    let val_off = |v: ValueId| -> u32 { locals_base + (f.num_locals + spill_map[v as usize]) * 8 };
    let arr_base_start = (locals_base as usize) + ((f.num_locals as usize) + num_spills) * 8;
    let mut cur_arr_byte_off = arr_base_start as u32;
    let mut cur_arena_byte_off = (arr_base_start + extra_array_elems * 8) as u32;

    // Precompute SSA use counts and per-block use locations for zero-copy slot reads,
    // direct slot-store targeting, and compare-and-branch fusion.
    let mut use_counts: Vec<u32> = vec![0; f.ops.len()];
    let mut use_blocks: Vec<Vec<(usize, usize)>> = vec![Vec::new(); f.ops.len()];
    for (bi, bb) in f.blocks.iter().enumerate() {
        for (ii, &vid) in bb.insts.iter().enumerate() {
            let op = f.ops[vid as usize];
            let mut mark = |u: ValueId| {
                let ui = u as usize;
                if ui < use_counts.len() {
                    use_counts[ui] += 1;
                    use_blocks[ui].push((bi, ii));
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

    // Zero-copy `Move(flags=1)` aliasing: if a slot load reads a register-promoted slot and all
    // its uses occur later in the same block before any write to that slot, read `sreg` directly.
    let mut alias_slot_reg: BTreeMap<ValueId, u8> = BTreeMap::new();
    for (bi, bb) in f.blocks.iter().enumerate() {
        for (ii, &vid) in bb.insts.iter().enumerate() {
            let op = f.ops[vid as usize];
            if op.opcode == OpCode::Move && op.flags == 1 {
                if let Some(sreg) = regalloc.slot_reg_of(op.a) {
                    let uses = &use_blocks[vid as usize];
                    if !uses.is_empty() && uses.iter().all(|&(ubi, uii)| ubi == bi && uii > ii) {
                        let max_uii = uses.iter().map(|&(_, uii)| uii).max().unwrap();
                        let clobbered = (ii + 1..max_uii).any(|k| {
                            let kop = f.ops[bb.insts[k] as usize];
                            kop.opcode == OpCode::Move
                                && kop.flags == 0
                                && (kop.a == op.a || regalloc.slot_reg_of(kop.a) == Some(sreg))
                        });
                        if !clobbered {
                            alias_slot_reg.insert(vid, sreg);
                        }
                    }
                }
            }
        }
    }

    let const_i64 = |v: ValueId| -> Option<i64> {
        let op = f.ops[v as usize];
        if op.opcode == OpCode::ConstInt {
            Some(f.int_pool[op.a as usize])
        } else {
            None
        }
    };
    let low_mask_bits = |val: i64| -> Option<u32> {
        if val > 0 {
            let u = val as u64;
            if (u & u.wrapping_add(1)) == 0 {
                let k = u.count_ones();
                if (1..=63).contains(&k) {
                    return Some(k);
                }
            }
        }
        None
    };

    // Direct `Op -> Move(flags=0)` fusion, `Mul+Add -> MADD`, `Shr+BitAnd -> UBFX`,
    // and `Cmp+BranchIf` fusion.
    let mut direct_slot_dst: BTreeMap<ValueId, u8> = BTreeMap::new();
    let mut madd_fusion: BTreeMap<ValueId, (ValueId, ValueId, ValueId)> = BTreeMap::new();
    let mut fmadd_fusion: BTreeMap<ValueId, (ValueId, ValueId, ValueId)> = BTreeMap::new();
    let mut neon_f64_pairs: BTreeMap<
        ValueId,
        (ValueId, OpCode, ValueId, ValueId, ValueId, ValueId),
    > = BTreeMap::new();
    let mut ubfx_fusion: BTreeMap<ValueId, (ValueId, u32, u32)> = BTreeMap::new();
    let mut bic_fusion: BTreeMap<ValueId, (ValueId, ValueId)> = BTreeMap::new();
    let mut shifted_logic_fusion: BTreeMap<ValueId, (ValueId, ValueId, u32, u32)> = BTreeMap::new();
    let mut tst_fusion: BTreeMap<ValueId, (ValueId, u32, u32)> = BTreeMap::new();
    #[derive(Clone, Copy)]
    enum ArenaIdxAddr {
        BasePlusConst(ValueId, u32),
        ConstMinusBase(u32, ValueId),
    }
    let mut arena_idx_fusion: BTreeMap<ValueId, ArenaIdxAddr> = BTreeMap::new();
    let mut skip_insts: std::collections::BTreeSet<ValueId> = std::collections::BTreeSet::new();
    for (bi, bb) in f.blocks.iter().enumerate() {
        for win in bb.insts.windows(2) {
            let v0 = win[0];
            let v1 = win[1];
            let op0 = f.ops[v0 as usize];
            let op1 = f.ops[v1 as usize];
            let v0_already_fused = madd_fusion.contains_key(&v0)
                || fmadd_fusion.contains_key(&v0)
                || ubfx_fusion.contains_key(&v0)
                || bic_fusion.contains_key(&v0)
                || shifted_logic_fusion.contains_key(&v0);
            if !v0_already_fused
                && op0.opcode == OpCode::Mul
                && op0.ty != IrType::F64
                && op1.opcode == OpCode::Add
                && op1.ty != IrType::F64
                && use_counts[v0 as usize] == 1
                && (op1.a == v0 || op1.b == v0)
            {
                let acc = if op1.a == v0 { op1.b } else { op1.a };
                madd_fusion.insert(v1, (op0.a, op0.b, acc));
                skip_insts.insert(v0);
            } else if !v0_already_fused
                && op0.opcode == OpCode::Mul
                && op0.ty == IrType::F64
                && op1.opcode == OpCode::Add
                && op1.ty == IrType::F64
                && use_counts[v0 as usize] == 1
                && (op1.a == v0 || op1.b == v0)
            {
                let acc = if op1.a == v0 { op1.b } else { op1.a };
                fmadd_fusion.insert(v1, (op0.a, op0.b, acc));
                skip_insts.insert(v0);
            } else if !v0_already_fused
                && op0.opcode == OpCode::Shr
                && op1.opcode == OpCode::BitAnd
                && use_counts[v0 as usize] == 1
                && (op1.a == v0 || op1.b == v0)
            {
                if let Some(s) = const_i64(op0.b).filter(|s| (1..=62).contains(s)) {
                    let mask_v = if op1.a == v0 { op1.b } else { op1.a };
                    if let Some(w) = const_i64(mask_v).and_then(low_mask_bits) {
                        if (s as u32) + w <= 64 {
                            ubfx_fusion.insert(v1, (op0.a, s as u32, w));
                            skip_insts.insert(v0);
                        }
                    }
                }
            } else if !v0_already_fused
                && op0.opcode == OpCode::BitXor
                && op1.opcode == OpCode::BitAnd
                && use_counts[v0 as usize] == 1
                && (op1.a == v0 || op1.b == v0)
                && (const_i64(op0.a) == Some(-1) || const_i64(op0.b) == Some(-1))
            {
                let neg_x = if const_i64(op0.a) == Some(-1) {
                    op0.b
                } else {
                    op0.a
                };
                let other = if op1.a == v0 { op1.b } else { op1.a };
                bic_fusion.insert(v1, (other, neg_x));
                skip_insts.insert(v0);
            } else if !v0_already_fused
                && matches!(op0.opcode, OpCode::Shr | OpCode::Shl)
                && matches!(op1.opcode, OpCode::BitXor | OpCode::BitOr | OpCode::BitAnd)
                && use_counts[v0 as usize] == 1
                && (op1.a == v0 || op1.b == v0)
            {
                let other = if op1.a == v0 { op1.b } else { op1.a };
                let other_is_mask = op1.opcode == OpCode::BitAnd
                    && const_i64(other).and_then(low_mask_bits).is_some();
                if other != v0 && !other_is_mask {
                    if let Some(s) = const_i64(op0.b).filter(|s| (1..=63).contains(s)) {
                        let shift_kind = if op0.opcode == OpCode::Shl {
                            0u32
                        } else {
                            1u32
                        };
                        shifted_logic_fusion.insert(v1, (other, op0.a, shift_kind, s as u32));
                        skip_insts.insert(v0);
                    }
                }
            }
            let is_direct_op = matches!(
                op0.opcode,
                OpCode::ConstInt
                    | OpCode::ConstBool
                    | OpCode::Add
                    | OpCode::Sub
                    | OpCode::Mul
                    | OpCode::BitAnd
                    | OpCode::BitOr
                    | OpCode::BitXor
                    | OpCode::Shl
                    | OpCode::Shr
            ) && op0.ty != IrType::F64;
            if is_direct_op
                && op1.opcode == OpCode::Move
                && op1.flags == 0
                && op1.b == v0
                && use_counts[v0 as usize] == 1
                && use_counts[v1 as usize] == 0
            {
                if let Some(sreg) = regalloc.slot_reg_of(op1.a) {
                    direct_slot_dst.insert(v0, sreg);
                    skip_insts.insert(v1);
                }
            }
        }
        // 128-bit ARM64 NEON 2D pairing on native macOS ARM64 (`FADD.2D`/`FSUB.2D`/`FMUL.2D`):
        // pairs consecutive independent `f64` Add/Sub/Mul ops (e.g. `std.simd.Vec4` lanes).
        if matches!(abi, Arm64Abi::Macos { .. }) {
            let mut idx = 0;
            while idx + 1 < bb.insts.len() {
                let v0 = bb.insts[idx];
                let v1 = bb.insts[idx + 1];
                let op0 = f.ops[v0 as usize];
                let op1 = f.ops[v1 as usize];
                if !skip_insts.contains(&v0)
                    && !skip_insts.contains(&v1)
                    && !fmadd_fusion.contains_key(&v0)
                    && !fmadd_fusion.contains_key(&v1)
                    && op0.ty == IrType::F64
                    && op1.ty == IrType::F64
                    && op0.opcode == op1.opcode
                    && matches!(op0.opcode, OpCode::Add | OpCode::Sub | OpCode::Mul)
                    && op1.a != v0
                    && op1.b != v0
                {
                    neon_f64_pairs.insert(v0, (v1, op0.opcode, op0.a, op0.b, op1.a, op1.b));
                    skip_insts.insert(v1);
                    idx += 2;
                    continue;
                }
                idx += 1;
            }
        }
        // Compare-and-branch fusion: `[..., cmp_vid, br_vid]` -> fuse integer cmp into `B.<inv_cond>`
        if bb.insts.len() >= 2 {
            let cmp_vid = bb.insts[bb.insts.len() - 2];
            let br_vid = bb.insts[bb.insts.len() - 1];
            let cmp_op = f.ops[cmp_vid as usize];
            let br_op = f.ops[br_vid as usize];
            if br_op.opcode == OpCode::BranchIf
                && f.branches[br_op.a as usize].cond == cmp_vid
                && use_counts[cmp_vid as usize] == 1
                && matches!(
                    cmp_op.opcode,
                    OpCode::Eq
                        | OpCode::NotEq
                        | OpCode::Lt
                        | OpCode::LtEq
                        | OpCode::Gt
                        | OpCode::GtEq
                )
                && f.ops[cmp_op.a as usize].ty != IrType::F64
                && f.ops[cmp_op.b as usize].ty != IrType::F64
            {
                skip_insts.insert(cmp_vid);
                // Fuse `(x & low_mask) == 0` / `!= 0` into single-instruction `TST Xn, #mask` (`ANDS XZR, Xn, #mask`)
                if matches!(cmp_op.opcode, OpCode::Eq | OpCode::NotEq)
                    && const_i64(cmp_op.b) == Some(0)
                {
                    let and_op = f.ops[cmp_op.a as usize];
                    if and_op.opcode == OpCode::BitAnd
                        && use_counts[cmp_op.a as usize] == 1
                        && !direct_slot_dst.contains_key(&cmp_op.a)
                        && !bic_fusion.contains_key(&cmp_op.a)
                        && !shifted_logic_fusion.contains_key(&cmp_op.a)
                    {
                        if let Some(&(src, s, w)) = ubfx_fusion.get(&cmp_op.a) {
                            tst_fusion.insert(cmp_vid, (src, s, w));
                            skip_insts.insert(cmp_op.a);
                        } else if let Some(k) = const_i64(and_op.b).and_then(low_mask_bits) {
                            tst_fusion.insert(cmp_vid, (and_op.a, 0, k));
                            skip_insts.insert(cmp_op.a);
                        } else if let Some(k) = const_i64(and_op.a).and_then(low_mask_bits) {
                            tst_fusion.insert(cmp_vid, (and_op.b, 0, k));
                            skip_insts.insert(cmp_op.a);
                        }
                    }
                }
            }
        }
        // Strided `arena_get` / `place_get` base+offset & const-base address folding:
        // `(ptr + (base + k)*8) == (ptr + base*8) + k*8` and `(ptr + (C - base)*8) == (ptr - base*8) + C*8`.
        let mut plus_bases_in_bb: std::collections::BTreeSet<ValueId> =
            std::collections::BTreeSet::new();
        for (ii, &vid) in bb.insts.iter().enumerate() {
            let op = f.ops[vid as usize];
            if op.opcode == OpCode::Call {
                let c = &f.calls[op.a as usize];
                if matches!(c.callee.as_str(), "arena_get" | "place_get") && c.args.len() == 2 {
                    let idx_v = c.args[1];
                    if const_i64(idx_v).is_none() {
                        let idx_op = f.ops[idx_v as usize];
                        let base_live_at = |bv: ValueId| -> bool {
                            !skip_insts.contains(&bv)
                                && ((ii > 0 && bb.insts[ii - 1] == idx_v)
                                    || (bv as usize) < use_blocks.len()
                                        && use_blocks[bv as usize]
                                            .iter()
                                            .any(|&(ub, uii)| ub != bi || uii >= ii))
                        };
                        if idx_op.opcode == OpCode::Add
                            && idx_op.ty != IrType::F64
                            && !madd_fusion.contains_key(&idx_v)
                        {
                            if let Some(k) = const_i64(idx_op.b).filter(|v| (1..=4095).contains(v))
                            {
                                if base_live_at(idx_op.a) {
                                    arena_idx_fusion.insert(
                                        vid,
                                        ArenaIdxAddr::BasePlusConst(idx_op.a, k as u32),
                                    );
                                    plus_bases_in_bb.insert(idx_op.a);
                                    if use_counts[idx_v as usize] == 1
                                        && !direct_slot_dst.contains_key(&idx_v)
                                    {
                                        skip_insts.insert(idx_v);
                                    }
                                }
                            } else if let Some(k) =
                                const_i64(idx_op.a).filter(|v| (1..=4095).contains(v))
                            {
                                if base_live_at(idx_op.b) {
                                    arena_idx_fusion.insert(
                                        vid,
                                        ArenaIdxAddr::BasePlusConst(idx_op.b, k as u32),
                                    );
                                    plus_bases_in_bb.insert(idx_op.b);
                                    if use_counts[idx_v as usize] == 1
                                        && !direct_slot_dst.contains_key(&idx_v)
                                    {
                                        skip_insts.insert(idx_v);
                                    }
                                }
                            }
                        } else if idx_op.opcode == OpCode::Sub && idx_op.ty != IrType::F64 {
                            if let Some(c_val) =
                                const_i64(idx_op.a).filter(|v| (0..=4095).contains(v))
                            {
                                if base_live_at(idx_op.b) {
                                    arena_idx_fusion.insert(
                                        vid,
                                        ArenaIdxAddr::ConstMinusBase(c_val as u32, idx_op.b),
                                    );
                                    if use_counts[idx_v as usize] == 1
                                        && !direct_slot_dst.contains_key(&idx_v)
                                    {
                                        skip_insts.insert(idx_v);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if !plus_bases_in_bb.is_empty() {
            for &vid in &bb.insts {
                let op = f.ops[vid as usize];
                if op.opcode == OpCode::Call && !arena_idx_fusion.contains_key(&vid) {
                    let c = &f.calls[op.a as usize];
                    if matches!(c.callee.as_str(), "arena_get" | "place_get")
                        && c.args.len() == 2
                        && plus_bases_in_bb.contains(&c.args[1])
                    {
                        arena_idx_fusion.insert(vid, ArenaIdxAddr::BasePlusConst(c.args[1], 0));
                    }
                }
            }
        }
    }

    // Branchless ARM64 `CSEL` diamond if-conversion:
    // Detect `bb -> BranchIf(cond, then_bb, else_bb)` where `then_bb` and `else_bb` are tiny,
    // single-predecessor, pure integer blocks that both assign to the same register-promoted slot
    // and jump to the same `join_bb`.
    let mut bb_preds: BTreeMap<BlockId, usize> = BTreeMap::new();
    for bb in &f.blocks {
        for &ivid in &bb.insts {
            let lop = f.ops[ivid as usize];
            match lop.opcode {
                OpCode::Jump => *bb_preds.entry(lop.a).or_insert(0) += 1,
                OpCode::BranchIf => {
                    let br = &f.branches[lop.a as usize];
                    *bb_preds.entry(br.then_bb).or_insert(0) += 1;
                    *bb_preds.entry(br.else_bb).or_insert(0) += 1;
                }
                _ => {}
            }
        }
    }
    let bb_by_id: BTreeMap<BlockId, usize> = f
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    // Map `br_vid` -> `(target_slot_reg, then_bb_idx, else_bb_idx, join_bb_id)`
    let mut csel_diamonds: BTreeMap<ValueId, (u8, usize, usize, BlockId)> = BTreeMap::new();
    let mut csel_skipped_bbs: std::collections::BTreeSet<BlockId> =
        std::collections::BTreeSet::new();
    let is_pure_diamond_arm = |bb_idx: usize| -> Option<(u32, BlockId)> {
        let arm = &f.blocks[bb_idx];
        if arm.insts.len() < 2 || arm.insts.len() > 16 {
            return None;
        }
        let jump_op = f.ops[*arm.insts.last().unwrap() as usize];
        if jump_op.opcode != OpCode::Jump {
            return None;
        }
        let join_bb = jump_op.a;
        let mut store_slot: Option<u32> = None;
        for &ivid in &arm.insts[..arm.insts.len() - 1] {
            let iop = f.ops[ivid as usize];
            if iop.ty == IrType::F64 {
                return None;
            }
            match iop.opcode {
                OpCode::Move if iop.flags == 0 => {
                    if store_slot.is_some() || use_counts[ivid as usize] > 0 {
                        return None;
                    }
                    store_slot = Some(iop.a);
                }
                OpCode::Move
                | OpCode::ConstInt
                | OpCode::ConstBool
                | OpCode::Add
                | OpCode::Sub
                | OpCode::Mul
                | OpCode::BitAnd
                | OpCode::BitOr
                | OpCode::BitXor
                | OpCode::Shl
                | OpCode::Shr
                | OpCode::Nop => {
                    // Values defined inside the arm must not escape outside the arm.
                    if use_blocks[ivid as usize]
                        .iter()
                        .any(|&(ubi, _)| ubi != bb_idx)
                    {
                        return None;
                    }
                }
                _ => return None,
            }
        }
        let slot = store_slot?;
        // The last op before Jump must be the slot store (or a direct_slot_dst fused op whose next is skipped Move).
        Some((slot, join_bb))
    };
    for bb in &f.blocks {
        if let Some(&br_vid) = bb.insts.last() {
            let br_op = f.ops[br_vid as usize];
            if br_op.opcode == OpCode::BranchIf {
                let br = &f.branches[br_op.a as usize];
                if bb_preds.get(&br.then_bb).copied().unwrap_or(0) == 1
                    && bb_preds.get(&br.else_bb).copied().unwrap_or(0) == 1
                    && br.then_bb != br.else_bb
                {
                    if let (Some(&ti), Some(&ei)) =
                        (bb_by_id.get(&br.then_bb), bb_by_id.get(&br.else_bb))
                    {
                        if let (Some((tslot, tjoin)), Some((eslot, ejoin))) =
                            (is_pure_diamond_arm(ti), is_pure_diamond_arm(ei))
                        {
                            if tslot == eslot && tjoin == ejoin {
                                if let Some(sreg) = regalloc.slot_reg_of(tslot) {
                                    csel_diamonds.insert(br_vid, (sreg, ti, ei, tjoin));
                                    csel_skipped_bbs.insert(br.then_bb);
                                    csel_skipped_bbs.insert(br.else_bb);
                                    // Un-fuse `direct_slot_dst` inside the arm so we capture its result
                                    // in `x16`/`x17` without clobbering `sreg` before `CSEL`!
                                    for arm_idx in [ti, ei] {
                                        for &ivid in &f.blocks[arm_idx].insts {
                                            direct_slot_dst.remove(&ivid);
                                            if f.ops[ivid as usize].opcode == OpCode::Move
                                                && f.ops[ivid as usize].flags == 0
                                            {
                                                skip_insts.remove(&ivid);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    // Extend `alias_slot_reg` across folded `csel_diamonds` (`bb -> {ti, ei}`):
    // neither `ti` nor `ei` mutates any slot register until the final `CSEL`/`ADD`.
    for (bi, bb) in f.blocks.iter().enumerate() {
        if let Some(&br_vid) = bb.insts.last() {
            if let Some(&(_sreg_d, ti, ei, _)) = csel_diamonds.get(&br_vid) {
                for (ii, &vid) in bb.insts.iter().enumerate() {
                    if alias_slot_reg.contains_key(&vid) {
                        continue;
                    }
                    let op = f.ops[vid as usize];
                    if op.opcode == OpCode::Move && op.flags == 1 {
                        if let Some(lreg) = regalloc.slot_reg_of(op.a) {
                            let uses = &use_blocks[vid as usize];
                            if !uses.is_empty()
                                && uses.iter().all(|&(ubi, uii)| {
                                    (ubi == bi && uii > ii) || ubi == ti || ubi == ei
                                })
                            {
                                let clobbered = (ii + 1..bb.insts.len()).any(|k| {
                                    let kop = f.ops[bb.insts[k] as usize];
                                    kop.opcode == OpCode::Move
                                        && kop.flags == 0
                                        && (kop.a == op.a
                                            || regalloc.slot_reg_of(kop.a) == Some(lreg))
                                });
                                if !clobbered {
                                    alias_slot_reg.insert(vid, lreg);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let reg_of_val = |words: &mut Vec<u32>, v: ValueId, scratch: u8| -> u8 {
        if let Some(&reg) = alias_slot_reg.get(&v) {
            return reg;
        }
        if let Some(reg) = regalloc.reg_of(v) {
            return reg;
        }
        if let Some(imm) = const_i64(v) {
            emit_mov_imm64(words, scratch, imm as u64);
            return scratch;
        }
        emit_ldr_fp(words, scratch, val_off(v));
        scratch
    };
    let dst_of_val = |v: ValueId, scratch: u8| -> u8 {
        if let Some(&sreg) = direct_slot_dst.get(&v) {
            return sreg;
        }
        regalloc.reg_of(v).unwrap_or(scratch)
    };
    let commit_val = |words: &mut Vec<u32>, rs: u8, v: ValueId| {
        if let Some(&sreg) = direct_slot_dst.get(&v) {
            if rs != sreg {
                words.push(0xAA00_03E0 | (u32::from(rs & 0x1F) << 16) | u32::from(sreg & 0x1F));
            }
            return;
        }
        if let Some(reg) = regalloc.reg_of(v) {
            if rs != reg {
                words.push(0xAA00_03E0 | (u32::from(rs & 0x1F) << 16) | u32::from(reg & 0x1F));
            }
        } else {
            emit_str_fp(words, rs, val_off(v));
        }
    };

    let load_val = |words: &mut Vec<u32>, rd: u8, v: ValueId| {
        if let Some(&reg) = alias_slot_reg.get(&v) {
            if rd != reg {
                words.push(0xAA00_03E0 | (u32::from(reg & 0x1F) << 16) | u32::from(rd & 0x1F));
            }
        } else if let Some(reg) = regalloc.reg_of(v) {
            if rd != reg {
                words.push(0xAA00_03E0 | (u32::from(reg & 0x1F) << 16) | u32::from(rd & 0x1F));
            }
        } else if let Some(imm) = const_i64(v) {
            emit_mov_imm64(words, rd, imm as u64);
        } else {
            emit_ldr_fp(words, rd, val_off(v));
        }
    };
    let store_val = |words: &mut Vec<u32>, rs: u8, v: ValueId| {
        commit_val(words, rs, v);
    };

    if needs_cli && f.name == "main" && f.params.is_empty() {
        match abi {
            Arm64Abi::Macos {
                text_offset,
                got_vaddr_off,
            } => {
                let pc_byte = text_offset + words.len() * 4;
                let rel_pages = ((got_vaddr_off >> 12) as i32) - ((pc_byte >> 12) as i32);
                let immlo = ((rel_pages as u32) & 0x3) << 29;
                let immhi = (((rel_pages as u32) >> 2) & 0x7FFFF) << 5;
                words.push(0x9000_0010 | immlo | immhi); // adrp x16, __DATA@PAGE
                words.push(0xF900_0A00); // str x0, [x16, #16]
                words.push(0xF900_0E01); // str x1, [x16, #24]
            }
            Arm64Abi::Linux => {
                if let Some(coff) = cli_rodata_off {
                    words.push(0xF940_03E9); // ldr x9, [sp, #0]
                    words.push(0x9100_23EA); // add x10, sp, #8
                    emit_rodata_adr(words, str_patches, 16, coff);
                    words.push(0xF900_0209); // str x9, [x16, #0]
                    words.push(0xF900_060A); // str x10, [x16, #8]
                }
            }
        }
    }

    emit_sub_sp_any(words, frame_bytes as u64);
    words.push(0xA900_7BFD); // stp x29, x30, [sp]
    words.push(0x9100_03FD); // mov x29, sp
    for (idx, &reg) in callee_saved_used.iter().enumerate() {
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
    let mut raw_str_vals: BTreeMap<ValueId, String> = BTreeMap::new();
    let mut slot_raw_strs: BTreeMap<u32, String> = BTreeMap::new();

    // Bottom-tested loop rotation: identify pure compare-only loop headers (`header_bb` has only
    // skipped/aliased ops + a fused `BranchIf(then=body_bb, else=exit_bb)`), so `Jump(header_bb)`
    // at loop latches can emit `CMP + B.<true_cond> body_bb` (1 branch/iteration instead of 2!).
    let mut pure_cmp_headers: BTreeMap<BlockId, (ValueId, BlockId, BlockId)> = BTreeMap::new();
    for bb in &f.blocks {
        if csel_skipped_bbs.contains(&bb.id) || bb.insts.is_empty() {
            continue;
        }
        let last_vid = *bb.insts.last().unwrap();
        let lop = f.ops[last_vid as usize];
        if lop.opcode == OpCode::BranchIf && !csel_diamonds.contains_key(&last_vid) {
            let br = &f.branches[lop.a as usize];
            if skip_insts.contains(&br.cond) {
                let all_trivial = bb.insts[..bb.insts.len() - 1].iter().all(|&iv| {
                    skip_insts.contains(&iv)
                        || alias_slot_reg.contains_key(&iv)
                        || f.ops[iv as usize].opcode == OpCode::Nop
                });
                if all_trivial {
                    pure_cmp_headers.insert(bb.id, (br.cond, br.then_bb, br.else_bb));
                }
            }
        }
    }

    // Layout basic blocks with cold return/exit blocks pushed to the end so loop latches
    // and `CSEL` diamond joins fall through directly without mid-loop unconditional jumps.
    let ret_bb_ids: std::collections::BTreeSet<BlockId> = f
        .blocks
        .iter()
        .filter(|b| {
            b.insts
                .last()
                .is_some_and(|&v| matches!(f.ops[v as usize].opcode, OpCode::Ret | OpCode::RetVoid))
        })
        .map(|b| b.id)
        .collect();
    let mut emit_order: Vec<usize> = Vec::with_capacity(f.blocks.len());
    let mut cold_rets: Vec<usize> = Vec::new();
    for (bi, bb) in f.blocks.iter().enumerate() {
        if csel_skipped_bbs.contains(&bb.id) {
            continue;
        }
        let is_cold_ret = bi > 0
            && bb.insts.last().is_some_and(|&v| {
                let lop = f.ops[v as usize];
                matches!(lop.opcode, OpCode::Ret | OpCode::RetVoid)
                    || (lop.opcode == OpCode::Jump && ret_bb_ids.contains(&lop.a))
            });
        if is_cold_ret {
            cold_rets.push(bi);
        } else {
            emit_order.push(bi);
        }
    }
    emit_order.extend(cold_rets);

    for (pos_idx, &bi) in emit_order.iter().enumerate() {
        let bb = &f.blocks[bi];
        let next_bb_id = emit_order.get(pos_idx + 1).map(|&nbi| f.blocks[nbi].id);
        bb_word_starts.insert(bb.id, words.len());

        // Pre-scan `bb` for coalescable `arena_push` / `place_push` batches on the same arena
        // separated only by pure ALU/Move/Const ops (eliminates serialized `[ptr, #-16]` stalls).
        let mut batched_pushes: BTreeMap<ValueId, (usize, usize)> = BTreeMap::new();
        {
            let arena_key = |v: ValueId| -> (u8, u32) {
                let op = f.ops[v as usize];
                if op.opcode == OpCode::Move && op.flags == 1 {
                    (1, op.a)
                } else {
                    (0, v)
                }
            };
            let mut run_arena: Option<(u8, u32)> = None;
            let mut run_vids: Vec<ValueId> = Vec::new();
            let flush_run =
                |run_vids: &mut Vec<ValueId>, batched: &mut BTreeMap<ValueId, (usize, usize)>| {
                    if (2..=64).contains(&run_vids.len()) {
                        let n = run_vids.len();
                        for (idx, &pvid) in run_vids.iter().enumerate() {
                            batched.insert(pvid, (idx, n));
                        }
                    }
                    run_vids.clear();
                };
            for &ivid in &bb.insts {
                let iop = f.ops[ivid as usize];
                match iop.opcode {
                    OpCode::Call => {
                        let c = &f.calls[iop.a as usize];
                        if matches!(c.callee.as_str(), "arena_push" | "place_push")
                            && c.args.len() == 2
                            && use_counts[ivid as usize] == 0
                        {
                            let akey = arena_key(c.args[0]);
                            if run_arena == Some(akey) {
                                run_vids.push(ivid);
                            } else {
                                flush_run(&mut run_vids, &mut batched_pushes);
                                run_arena = Some(akey);
                                run_vids.push(ivid);
                            }
                        } else {
                            flush_run(&mut run_vids, &mut batched_pushes);
                            run_arena = None;
                        }
                    }
                    OpCode::Nop
                    | OpCode::ConstInt
                    | OpCode::ConstBool
                    | OpCode::Move
                    | OpCode::Add
                    | OpCode::Sub
                    | OpCode::Mul
                    | OpCode::BitAnd
                    | OpCode::BitOr
                    | OpCode::BitXor
                    | OpCode::Shl
                    | OpCode::Shr
                    | OpCode::Neg
                    | OpCode::Not
                        if iop.ty != IrType::F64 => {}
                    _ => {
                        flush_run(&mut run_vids, &mut batched_pushes);
                        run_arena = None;
                    }
                }
            }
            flush_run(&mut run_vids, &mut batched_pushes);
        }

        // Pre-scan `bb` for hazard-free 128-bit `LDP` pair-load fusion across strided `arena_get`s.
        let phys_reg_in_bb = |v: ValueId| -> Option<u8> {
            alias_slot_reg
                .get(&v)
                .copied()
                .or_else(|| direct_slot_dst.get(&v).copied())
                .or_else(|| regalloc.reg_of(v))
        };
        let mut minus_bias_map: BTreeMap<(u8, u8), u32> = BTreeMap::new();
        {
            let mut minus_ranges: BTreeMap<(u8, u8), (u32, u32)> = BTreeMap::new();
            for &ivid in &bb.insts {
                if skip_insts.contains(&ivid) {
                    continue;
                }
                if let Some(&ArenaIdxAddr::ConstMinusBase(c_off, base_v)) =
                    arena_idx_fusion.get(&ivid)
                {
                    let iop = f.ops[ivid as usize];
                    if iop.opcode == OpCode::Call {
                        let ic = &f.calls[iop.a as usize];
                        if let (Some(rp), Some(rb)) =
                            (phys_reg_in_bb(ic.args[0]), phys_reg_in_bb(base_v))
                        {
                            if !matches!(rp, 9..=11 | 16 | 17) && !matches!(rb, 9..=11 | 16 | 17) {
                                let e = minus_ranges.entry((rp, rb)).or_insert((c_off, c_off));
                                e.0 = e.0.min(c_off);
                                e.1 = e.1.max(c_off);
                            }
                        }
                    }
                }
            }
            for ((rp, rb), (c_min, c_max)) in minus_ranges {
                if c_min > 0 && c_min * 8 < 4096 && c_max - c_min <= 62 {
                    minus_bias_map.insert((rp, rb), c_min);
                }
            }
        }
        let mut ldp_heads: BTreeMap<ValueId, (u8, u8, u32, bool, ValueId)> = BTreeMap::new();
        let mut ldp_second_skip: std::collections::BTreeSet<ValueId> =
            std::collections::BTreeSet::new();
        for pos_a in 0..bb.insts.len() {
            let vid_a = bb.insts[pos_a];
            if skip_insts.contains(&vid_a)
                || alias_slot_reg.contains_key(&vid_a)
                || ldp_second_skip.contains(&vid_a)
            {
                continue;
            }
            let Some(&fa) = arena_idx_fusion.get(&vid_a) else {
                continue;
            };
            let opa = f.ops[vid_a as usize];
            if opa.opcode != OpCode::Call {
                continue;
            }
            let ca = &f.calls[opa.a as usize];
            if !matches!(ca.callee.as_str(), "arena_get" | "place_get") || ca.args.len() != 2 {
                continue;
            }
            let (Some(rp), Some(rd_a)) = (phys_reg_in_bb(ca.args[0]), phys_reg_in_bb(vid_a)) else {
                continue;
            };
            if matches!(rp, 9..=11 | 16 | 17) || matches!(rd_a, 9..=11 | 16 | 17) || rd_a == rp {
                continue;
            }
            for pos_b in (pos_a + 1)..bb.insts.len() {
                let vid_b = bb.insts[pos_b];
                if skip_insts.contains(&vid_b)
                    || alias_slot_reg.contains_key(&vid_b)
                    || ldp_second_skip.contains(&vid_b)
                    || ldp_heads.contains_key(&vid_b)
                {
                    continue;
                }
                let Some(&fb) = arena_idx_fusion.get(&vid_b) else {
                    continue;
                };
                let opb = f.ops[vid_b as usize];
                if opb.opcode != OpCode::Call {
                    continue;
                }
                let cb = &f.calls[opb.a as usize];
                if !matches!(cb.callee.as_str(), "arena_get" | "place_get")
                    || cb.args.len() != 2
                    || phys_reg_in_bb(cb.args[0]) != Some(rp)
                {
                    continue;
                }
                let Some(rd_b) = phys_reg_in_bb(vid_b) else {
                    continue;
                };
                if rd_b == rd_a || matches!(rd_b, 9..=11 | 16 | 17) || rd_b == rp {
                    continue;
                }
                let pair_spec = match (fa, fb) {
                    (
                        ArenaIdxAddr::BasePlusConst(ba, ka),
                        ArenaIdxAddr::BasePlusConst(bb_v, kb),
                    ) if ba == bb_v && batched_pushes.is_empty() => {
                        if let Some(rb) = phys_reg_in_bb(ba) {
                            if !matches!(rb, 9..=11 | 16 | 17) && rd_a != rb && rd_b != rb {
                                if kb == ka + 1 && ka <= 62 {
                                    Some((rd_a, rd_b, ka, false, ba))
                                } else if ka == kb + 1 && kb <= 62 {
                                    Some((rd_b, rd_a, kb, false, ba))
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    }
                    (
                        ArenaIdxAddr::ConstMinusBase(ca_off, ba),
                        ArenaIdxAddr::ConstMinusBase(cb_off, bb_v),
                    ) if ba == bb_v => {
                        if let Some(rb) = phys_reg_in_bb(ba) {
                            if !matches!(rb, 9..=11 | 16 | 17) && rd_a != rb && rd_b != rb {
                                let bias = minus_bias_map.get(&(rp, rb)).copied().unwrap_or(0);
                                if ca_off >= bias && cb_off >= bias {
                                    let oa = ca_off - bias;
                                    let ob = cb_off - bias;
                                    if oa == ob + 1 && ob <= 62 {
                                        Some((rd_b, rd_a, ob, true, ba))
                                    } else if ob == oa + 1 && oa <= 62 {
                                        Some((rd_a, rd_b, oa, true, ba))
                                    } else {
                                        None
                                    }
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                let Some((rt1, rt2, imm7, is_minus, base_v)) = pair_spec else {
                    continue;
                };
                // Verify `rd_b` is neither read nor written by any active op in `(pos_a + 1)..pos_b`
                // and no memory-mutating / clobbering op intervenes.
                let mut hazard = false;
                for &iv in &bb.insts[(pos_a + 1)..pos_b] {
                    if skip_insts.contains(&iv)
                        || alias_slot_reg.contains_key(&iv)
                        || ldp_second_skip.contains(&iv)
                    {
                        continue;
                    }
                    let iop = f.ops[iv as usize];
                    if iop.ty == IrType::F64 {
                        hazard = true;
                        break;
                    }
                    if phys_reg_in_bb(iv) == Some(rd_b) {
                        hazard = true;
                        break;
                    }
                    match iop.opcode {
                        OpCode::Nop | OpCode::ConstInt | OpCode::ConstBool => {}
                        OpCode::Neg | OpCode::Not => {
                            if phys_reg_in_bb(iop.a) == Some(rd_b) {
                                hazard = true;
                                break;
                            }
                        }
                        OpCode::Add
                        | OpCode::Sub
                        | OpCode::BitAnd
                        | OpCode::BitOr
                        | OpCode::BitXor
                        | OpCode::Shl
                        | OpCode::Shr => {
                            if madd_fusion.contains_key(&iv)
                                || ubfx_fusion.contains_key(&iv)
                                || shifted_logic_fusion.contains_key(&iv)
                            {
                                hazard = true;
                                break;
                            }
                            if phys_reg_in_bb(iop.a) == Some(rd_b)
                                || phys_reg_in_bb(iop.b) == Some(rd_b)
                            {
                                hazard = true;
                                break;
                            }
                        }
                        OpCode::Call => {
                            let ic = &f.calls[iop.a as usize];
                            if !matches!(ic.callee.as_str(), "arena_get" | "place_get") {
                                hazard = true;
                                break;
                            }
                            if ic.args.iter().any(|&a| phys_reg_in_bb(a) == Some(rd_b)) {
                                hazard = true;
                                break;
                            }
                            if let Some(&ifused) = arena_idx_fusion.get(&iv) {
                                let ibase = match ifused {
                                    ArenaIdxAddr::BasePlusConst(b, _)
                                    | ArenaIdxAddr::ConstMinusBase(_, b) => b,
                                };
                                if phys_reg_in_bb(ibase) == Some(rd_b) {
                                    hazard = true;
                                    break;
                                }
                            }
                            if let Some(&(hrt1, hrt2, _, _, _)) = ldp_heads.get(&iv) {
                                if hrt1 == rd_b || hrt2 == rd_b {
                                    hazard = true;
                                    break;
                                }
                            }
                        }
                        _ => {
                            hazard = true;
                            break;
                        }
                    }
                }
                if !hazard {
                    ldp_heads.insert(vid_a, (rt1, rt2, imm7, is_minus, base_v));
                    ldp_second_skip.insert(vid_b);
                    break;
                }
            }
        }

        let mut cached_plus_x17: Option<(u8, u8)> = None;
        let mut cached_minus_x11: Option<(u8, u8)> = None;
        for &vid in &bb.insts {
            if skip_insts.contains(&vid)
                || alias_slot_reg.contains_key(&vid)
                || ldp_second_skip.contains(&vid)
            {
                continue;
            }
            let op = f.ops[vid as usize];
            let is_arena_get_call = matches!(op.opcode, OpCode::Call)
                && matches!(
                    f.calls[op.a as usize].callee.as_str(),
                    "arena_get" | "place_get"
                );
            if !is_arena_get_call {
                let written_reg = if op.opcode == OpCode::Move && op.flags == 0 {
                    regalloc.slot_reg_of(op.a)
                } else {
                    direct_slot_dst
                        .get(&vid)
                        .copied()
                        .or_else(|| regalloc.reg_of(vid))
                };
                if let Some(wreg) = written_reg {
                    if cached_plus_x17.is_some_and(|(p, b)| wreg == p || wreg == b) {
                        cached_plus_x17 = None;
                    }
                    if cached_minus_x11.is_some_and(|(p, b)| wreg == p || wreg == b) {
                        cached_minus_x11 = None;
                    }
                }
                if op.ty == IrType::F64 || matches!(op.opcode, OpCode::Mul | OpCode::Rem) {
                    cached_minus_x11 = None;
                }
                if matches!(
                    op.opcode,
                    OpCode::Call | OpCode::EffectCall | OpCode::VerifyOr | OpCode::PushHandler
                ) {
                    cached_plus_x17 = None;
                    cached_minus_x11 = None;
                }
            }
            match op.opcode {
                OpCode::Nop | OpCode::Param => {}
                OpCode::ConstStr => {
                    let s = &f.str_pool[op.a as usize];
                    let off = rodata.len();
                    rodata.extend_from_slice(s.as_bytes());
                    rodata.push(b'\n');
                    let len = rodata.len() - off;
                    str_vals.insert(vid, (off, len));
                    raw_str_vals.insert(vid, s.clone());
                    let cstr_off = rodata.len();
                    rodata.extend_from_slice(s.as_bytes());
                    rodata.push(0);
                    emit_rodata_adr(words, str_patches, 9, cstr_off);
                    store_val(words, 9, vid);
                }
                OpCode::ConstInt => {
                    if let Some(&sreg) = direct_slot_dst.get(&vid) {
                        emit_mov_imm64(words, sreg, f.int_pool[op.a as usize] as u64);
                    } else if let Some(reg) = regalloc.reg_of(vid) {
                        emit_mov_imm64(words, reg, f.int_pool[op.a as usize] as u64);
                    }
                    // Otherwise rematerialized on demand or folded as immediate!
                }
                OpCode::ConstBool => {
                    let rd = dst_of_val(vid, 9);
                    emit_mov_imm64(words, rd, u64::from(op.a != 0));
                    commit_val(words, rd, vid);
                }
                OpCode::ConstFloat => {
                    let bits = f.float_pool[op.a as usize].to_bits();
                    let rd = dst_of_val(vid, 9);
                    emit_mov_imm64(words, rd, bits);
                    commit_val(words, rd, vid);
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
                    load_val(words, 9, op.a); // x9 = array base ptr
                    load_val(words, 10, op.b); // x10 = index
                    words.push(0xF86A_7929); // ldr x9, [x9, x10, lsl #3]
                    store_val(words, 9, vid);
                }
                OpCode::Move => {
                    if op.flags == 0 {
                        if let Some(&sinfo) = str_vals.get(&op.b) {
                            str_vals.insert(vid, sinfo);
                        }
                        if let Some(rs) = raw_str_vals.get(&op.b).cloned() {
                            slot_raw_strs.insert(op.a, rs.clone());
                            raw_str_vals.insert(vid, rs);
                        }
                        if let Some(sreg) = regalloc.slot_reg_of(op.a) {
                            load_val(words, sreg, op.b);
                            if use_counts[vid as usize] > 0 {
                                store_val(words, sreg, vid);
                            }
                        } else {
                            load_val(words, 9, op.b);
                            emit_str_fp(words, 9, slot_off(op.a));
                            if use_counts[vid as usize] > 0 {
                                store_val(words, 9, vid);
                            }
                        }
                    } else {
                        if let Some(rs) = slot_raw_strs.get(&op.a).cloned() {
                            raw_str_vals.insert(vid, rs);
                        }
                        if let Some(sreg) = regalloc.slot_reg_of(op.a) {
                            if use_counts[vid as usize] > 0 {
                                store_val(words, sreg, vid);
                            }
                        } else {
                            emit_ldr_fp(words, 9, slot_off(op.a));
                            if use_counts[vid as usize] > 0 {
                                store_val(words, 9, vid);
                            }
                        }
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
                    let rd = dst_of_val(vid, 9);
                    let imm_b = const_i64(op.b);
                    let imm_a = const_i64(op.a);
                    if let Some(&(src, s, w)) = ubfx_fusion.get(&vid) {
                        let rn = reg_of_val(words, src, 9);
                        let imms = s + w - 1;
                        // UBFX Xd, Xn, #s, #w  (UBFM Xd, Xn, #s, #(s+w-1))
                        words.push(
                            0xD340_0000
                                | ((s & 0x3F) << 16)
                                | ((imms & 0x3F) << 10)
                                | (u32::from(rn & 0x1F) << 5)
                                | u32::from(rd & 0x1F),
                        );
                    } else if let Some(&(lhs_v, neg_v)) = bic_fusion.get(&vid) {
                        let rn = reg_of_val(words, lhs_v, 9);
                        let rm = reg_of_val(words, neg_v, 10);
                        // BIC Xd, Xn, Xm (`Xn & ~Xm`)
                        words.push(
                            0x8A20_0000
                                | (u32::from(rm & 0x1F) << 16)
                                | (u32::from(rn & 0x1F) << 5)
                                | u32::from(rd & 0x1F),
                        );
                    } else if let Some(&(unsh_v, sh_v, sh_kind, s)) = shifted_logic_fusion.get(&vid)
                    {
                        let rn = reg_of_val(words, unsh_v, 9);
                        let rm = reg_of_val(words, sh_v, 10);
                        let base = match op.opcode {
                            OpCode::BitAnd => 0x8A00_0000,
                            OpCode::BitOr => 0xAA00_0000,
                            _ => 0xCA00_0000,
                        };
                        words.push(
                            base | ((sh_kind & 0x3) << 22)
                                | (u32::from(rm & 0x1F) << 16)
                                | ((s & 0x3F) << 10)
                                | (u32::from(rn & 0x1F) << 5)
                                | u32::from(rd & 0x1F),
                        );
                    } else if matches!(op.opcode, OpCode::BitAnd | OpCode::BitOr | OpCode::BitXor)
                        && rd < 31
                        && imm_b
                            .and_then(|v| encode_arm64_logical_imm(v as u64))
                            .is_some()
                    {
                        let n_immr_imms = imm_b
                            .and_then(|v| encode_arm64_logical_imm(v as u64))
                            .unwrap();
                        let rn = reg_of_val(words, op.a, 9);
                        let base = match op.opcode {
                            OpCode::BitAnd => 0x9200_0000,
                            OpCode::BitOr => 0xB200_0000,
                            _ => 0xD200_0000,
                        };
                        words.push(
                            base | n_immr_imms | (u32::from(rn & 0x1F) << 5) | u32::from(rd & 0x1F),
                        );
                    } else if matches!(op.opcode, OpCode::BitAnd | OpCode::BitOr | OpCode::BitXor)
                        && rd < 31
                        && imm_a
                            .and_then(|v| encode_arm64_logical_imm(v as u64))
                            .is_some()
                    {
                        let n_immr_imms = imm_a
                            .and_then(|v| encode_arm64_logical_imm(v as u64))
                            .unwrap();
                        let rn = reg_of_val(words, op.b, 9);
                        let base = match op.opcode {
                            OpCode::BitAnd => 0x9200_0000,
                            OpCode::BitOr => 0xB200_0000,
                            _ => 0xD200_0000,
                        };
                        words.push(
                            base | n_immr_imms | (u32::from(rn & 0x1F) << 5) | u32::from(rd & 0x1F),
                        );
                    } else if op.opcode == OpCode::Shr
                        && imm_b.is_some_and(|s| (1..=63).contains(&s))
                    {
                        let s = imm_b.unwrap() as u32;
                        let rn = reg_of_val(words, op.a, 9);
                        // UBFM Xd, Xn, #s, #63  (LSR Xd, Xn, #s)
                        words.push(
                            0xD340_FC00
                                | ((s & 0x3F) << 16)
                                | (u32::from(rn & 0x1F) << 5)
                                | u32::from(rd & 0x1F),
                        );
                    } else if op.opcode == OpCode::Shl
                        && imm_b.is_some_and(|s| (1..=63).contains(&s))
                    {
                        let s = imm_b.unwrap() as u32;
                        let immr = (64 - s) & 63;
                        let imms = 63 - s;
                        let rn = reg_of_val(words, op.a, 9);
                        // UBFM Xd, Xn, #(64-s), #(63-s)  (LSL Xd, Xn, #s)
                        words.push(
                            0xD340_0000
                                | (immr << 16)
                                | (imms << 10)
                                | (u32::from(rn & 0x1F) << 5)
                                | u32::from(rd & 0x1F),
                        );
                    } else {
                        let rn = reg_of_val(words, op.a, 9);
                        let rm = reg_of_val(words, op.b, 10);
                        let base = match op.opcode {
                            OpCode::BitAnd => 0x8A00_0000,
                            OpCode::BitOr => 0xAA00_0000,
                            OpCode::BitXor => 0xCA00_0000,
                            OpCode::Shl => 0x9AC0_2000,
                            _ => 0x9AC0_2400,
                        };
                        words.push(
                            base | (u32::from(rm & 0x1F) << 16)
                                | (u32::from(rn & 0x1F) << 5)
                                | u32::from(rd & 0x1F),
                        );
                    }
                    commit_val(words, rd, vid);
                }
                OpCode::Add | OpCode::Sub | OpCode::Mul | OpCode::Div | OpCode::Rem => {
                    if op.ty == IrType::F64 {
                        if let Some(&(v1, nop, a0, b0, a1, b1)) = neon_f64_pairs.get(&vid) {
                            // 128-bit ARM64 NEON 2D vector arithmetic (`FADD.2D`/`FSUB.2D`/`FMUL.2D`)
                            load_val(words, 9, a0);
                            load_val(words, 10, b0);
                            load_val(words, 11, a1);
                            load_val(words, 12, b1);
                            words.push(0x9E67_0129); // fmov d9, x9
                            words.push(0x4E18_1D69); // ins v9.d[1], x11
                            words.push(0x9E67_014A); // fmov d10, x10
                            words.push(0x4E18_1D8A); // ins v10.d[1], x12
                            match nop {
                                OpCode::Add => words.push(0x4E6A_D529), // fadd v9.2d, v9.2d, v10.2d
                                OpCode::Sub => words.push(0x4EEA_D529), // fsub v9.2d, v9.2d, v10.2d
                                OpCode::Mul => words.push(0x6E6A_DD29), // fmul v9.2d, v9.2d, v10.2d
                                _ => unreachable!(),
                            }
                            words.push(0x9E66_0129); // fmov x9, d9
                            words.push(0x4E18_3D2B); // umov x11, v9.d[1]
                            store_val(words, 9, vid);
                            store_val(words, 11, v1);
                        } else if let Some(&(ma, mb, mc)) = fmadd_fusion.get(&vid) {
                            // Hardware ARM64 scalar `FMADD d9, d9, d10, d11` (single rounding)
                            load_val(words, 9, ma);
                            load_val(words, 10, mb);
                            load_val(words, 11, mc);
                            words.push(0x9E67_0129); // fmov d9, x9
                            words.push(0x9E67_014A); // fmov d10, x10
                            words.push(0x9E67_016B); // fmov d11, x11
                            words.push(0x1F4A_2D29); // fmadd d9, d9, d10, d11
                            words.push(0x9E66_0129); // fmov x9, d9
                            store_val(words, 9, vid);
                        } else {
                            load_val(words, 9, op.a);
                            load_val(words, 10, op.b);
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
                            store_val(words, 9, vid);
                        }
                    } else {
                        let rd = dst_of_val(vid, 9);
                        let imm_b = const_i64(op.b);
                        let imm_a = const_i64(op.a);
                        if let Some(&(ma, mb, mc)) = madd_fusion.get(&vid) {
                            let rn = reg_of_val(words, ma, 9);
                            let rm = reg_of_val(words, mb, 10);
                            let ra = reg_of_val(words, mc, 11);
                            // MADD Xd, Xn, Xm, Xa -> Xn * Xm + Xa
                            words.push(
                                0x9B00_0000
                                    | (u32::from(rm & 0x1F) << 16)
                                    | (u32::from(ra & 0x1F) << 10)
                                    | (u32::from(rn & 0x1F) << 5)
                                    | u32::from(rd & 0x1F),
                            );
                        } else if op.opcode == OpCode::Add
                            && imm_b.is_some_and(|v| (0..=4095).contains(&v))
                        {
                            let rn = reg_of_val(words, op.a, 9);
                            words.push(enc_add_imm(rd, rn, imm_b.unwrap() as u32));
                        } else if op.opcode == OpCode::Add
                            && imm_a.is_some_and(|v| (0..=4095).contains(&v))
                        {
                            let rn = reg_of_val(words, op.b, 9);
                            words.push(enc_add_imm(rd, rn, imm_a.unwrap() as u32));
                        } else if op.opcode == OpCode::Sub
                            && imm_b.is_some_and(|v| (0..=4095).contains(&v))
                        {
                            let rn = reg_of_val(words, op.a, 9);
                            words.push(enc_sub_imm(rd, rn, imm_b.unwrap() as u32));
                        } else if op.opcode == OpCode::Rem {
                            let rn = reg_of_val(words, op.a, 9);
                            let rm = reg_of_val(words, op.b, 10);
                            // sdiv x11, rn, rm ; msub rd, x11, rm, rn
                            words.push(
                                0x9AC0_0C0B
                                    | (u32::from(rm & 0x1F) << 16)
                                    | (u32::from(rn & 0x1F) << 5),
                            );
                            words.push(
                                0x9B00_8000
                                    | (u32::from(rm & 0x1F) << 16)
                                    | (u32::from(rn & 0x1F) << 10)
                                    | (11u32 << 5)
                                    | u32::from(rd & 0x1F),
                            );
                        } else {
                            let rn = reg_of_val(words, op.a, 9);
                            let rm = reg_of_val(words, op.b, 10);
                            let base = match op.opcode {
                                OpCode::Add => 0x8B00_0000,
                                OpCode::Sub => 0xCB00_0000,
                                OpCode::Mul => 0x9B00_7C00,
                                OpCode::Div => 0x9AC0_0C00,
                                _ => unreachable!(),
                            };
                            words.push(
                                base | (u32::from(rm & 0x1F) << 16)
                                    | (u32::from(rn & 0x1F) << 5)
                                    | u32::from(rd & 0x1F),
                            );
                        }
                        commit_val(words, rd, vid);
                    }
                }
                OpCode::Eq
                | OpCode::NotEq
                | OpCode::Lt
                | OpCode::LtEq
                | OpCode::Gt
                | OpCode::GtEq
                | OpCode::And
                | OpCode::Or => {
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
                        // Point arena handle directly at `data[0]` (`cur_arena_byte_off + 16`):
                        // header metadata lives at `[ptr, #-16]` (len) and `[ptr, #-8]` (cap),
                        // making `arena_get` and `arena_set` a single ARM64 instruction!
                        let data_off = cur_arena_byte_off + 16;
                        if data_off < 4096 {
                            words.push(enc_add_imm(9, 29, data_off));
                        } else {
                            emit_mov_imm64(words, 9, u64::from(data_off));
                            words.push(0x8B09_03A9); // add x9, x29, x9
                        }
                        words.push(0xF81F_013F); // stur xzr, [x9, #-16] (len = 0)
                        load_val(words, 10, c.args[0]);
                        words.push(0xF81F_812A); // stur x10, [x9, #-8] (cap)
                        store_val(words, 9, vid);
                        cur_arena_byte_off += ((2 + cap) * 8) as u32;
                    } else if matches!(c.callee.as_str(), "arena_push" | "place_push")
                        && c.args.len() == 2
                    {
                        if let Some(&(seq_idx, batch_len)) = batched_pushes.get(&vid) {
                            let use_stp = frame_bytes < 32768 && batch_len >= 2 && seq_idx < 126;
                            if seq_idx == 0 {
                                let r_ptr = reg_of_val(words, c.args[0], 9);
                                let r_val = reg_of_val(words, c.args[1], 10);
                                // ldur x11, [r_ptr, #-16] (len)
                                words.push(0xF85F_000B | (u32::from(r_ptr & 0x1F) << 5));
                                // add x17, r_ptr, x11, lsl #3 (`x17 = &data[len]`)
                                words.push(0x8B0B_0C11 | (u32::from(r_ptr & 0x1F) << 5));
                                // add x11, x11, #batch_len; stur x11, [r_ptr, #-16]
                                words.push(enc_add_imm(11, 11, batch_len as u32));
                                words.push(0xF81F_000B | (u32::from(r_ptr & 0x1F) << 5));
                                if use_stp {
                                    // Stash even-slot value in x16 for 128-bit `STP` at `seq_idx == 1`
                                    words.push(0xAA00_03F0 | (u32::from(r_val & 0x1F) << 16));
                                } else {
                                    words.push(0xF900_0220 | u32::from(r_val & 0x1F));
                                }
                            } else if use_stp && seq_idx % 2 == 0 && seq_idx + 1 < batch_len {
                                let r_val = reg_of_val(words, c.args[1], 10);
                                words.push(0xAA00_03F0 | (u32::from(r_val & 0x1F) << 16));
                            } else if use_stp && seq_idx % 2 == 1 {
                                let r_val = reg_of_val(words, c.args[1], 10);
                                let imm7 = ((seq_idx - 1) as u32) & 0x7F;
                                // 128-bit paired store: stp x16, r_val, [x17, #((seq_idx - 1) * 8)]
                                words.push(
                                    0xA900_0000
                                        | (imm7 << 15)
                                        | (u32::from(r_val & 0x1F) << 10)
                                        | (17 << 5)
                                        | 16,
                                );
                            } else {
                                let r_val = reg_of_val(words, c.args[1], 10);
                                // Single-instruction immediate offset store: str r_val, [x17, #(seq_idx * 8)]
                                words.push(
                                    0xF900_0220
                                        | ((seq_idx as u32) << 10)
                                        | u32::from(r_val & 0x1F),
                                );
                            }
                        } else {
                            let r_ptr = reg_of_val(words, c.args[0], 9);
                            let r_val = reg_of_val(words, c.args[1], 10);
                            // ldur x11, [r_ptr, #-16] (idx = len)
                            words.push(0xF85F_000B | (u32::from(r_ptr & 0x1F) << 5));
                            // str r_val, [r_ptr, x11, lsl #3]
                            words.push(
                                0xF82B_7800
                                    | (u32::from(r_ptr & 0x1F) << 5)
                                    | u32::from(r_val & 0x1F),
                            );
                            // add x16, x11, #1
                            words.push(0x9100_0570);
                            // stur x16, [r_ptr, #-16]
                            words.push(0xF81F_0010 | (u32::from(r_ptr & 0x1F) << 5));
                            if use_counts[vid as usize] > 0 {
                                store_val(words, 11, vid);
                            }
                        }
                    } else if matches!(c.callee.as_str(), "arena_get" | "place_get")
                        && c.args.len() == 2
                    {
                        let r_ptr = reg_of_val(words, c.args[0], 9);
                        if let Some(&(rt1, rt2, imm7, is_minus, base_v)) = ldp_heads.get(&vid) {
                            let r_base = reg_of_val(words, base_v, 10);
                            let addr_reg = if is_minus {
                                if cached_minus_x11 != Some((r_ptr, r_base)) {
                                    words.push(
                                        0xCB00_0C00
                                            | (u32::from(r_base & 0x1F) << 16)
                                            | (u32::from(r_ptr & 0x1F) << 5)
                                            | 11,
                                    );
                                    if let Some(&bias) = minus_bias_map.get(&(r_ptr, r_base)) {
                                        words.push(enc_add_imm(11, 11, bias * 8));
                                    }
                                    cached_minus_x11 = Some((r_ptr, r_base));
                                }
                                11u8
                            } else {
                                if cached_plus_x17 != Some((r_ptr, r_base)) {
                                    words.push(
                                        0x8B00_0C00
                                            | (u32::from(r_base & 0x1F) << 16)
                                            | (u32::from(r_ptr & 0x1F) << 5)
                                            | 17,
                                    );
                                    cached_plus_x17 = Some((r_ptr, r_base));
                                }
                                17u8
                            };
                            // 128-bit paired load: ldp rt1, rt2, [addr_reg, #(imm7 * 8)]
                            words.push(
                                0xA940_0000
                                    | ((imm7 & 0x7F) << 15)
                                    | (u32::from(rt2 & 0x1F) << 10)
                                    | (u32::from(addr_reg) << 5)
                                    | u32::from(rt1 & 0x1F),
                            );
                            if cached_plus_x17
                                .is_some_and(|(p, b)| rt1 == p || rt1 == b || rt2 == p || rt2 == b)
                            {
                                cached_plus_x17 = None;
                            }
                            if cached_minus_x11
                                .is_some_and(|(p, b)| rt1 == p || rt1 == b || rt2 == p || rt2 == b)
                            {
                                cached_minus_x11 = None;
                            }
                        } else {
                            let rd = dst_of_val(vid, 9);
                            if let Some(imm) =
                                const_i64(c.args[1]).filter(|v| (0..=4095).contains(v))
                            {
                                words.push(
                                    0xF940_0000
                                        | ((imm as u32) << 10)
                                        | (u32::from(r_ptr & 0x1F) << 5)
                                        | u32::from(rd & 0x1F),
                                );
                            } else if let Some(&fused) = arena_idx_fusion.get(&vid) {
                                match fused {
                                    ArenaIdxAddr::BasePlusConst(base_v, k) => {
                                        let r_base = reg_of_val(words, base_v, 10);
                                        let can_cache = batched_pushes.is_empty()
                                            && !matches!(r_ptr, 9..=11 | 16 | 17)
                                            && !matches!(r_base, 9..=11 | 16 | 17);
                                        let addr_reg = if can_cache { 17u8 } else { 10u8 };
                                        if !(can_cache && cached_plus_x17 == Some((r_ptr, r_base)))
                                        {
                                            words.push(
                                                0x8B00_0C00
                                                    | (u32::from(r_base & 0x1F) << 16)
                                                    | (u32::from(r_ptr & 0x1F) << 5)
                                                    | u32::from(addr_reg),
                                            );
                                            if can_cache {
                                                cached_plus_x17 = Some((r_ptr, r_base));
                                            }
                                        }
                                        words.push(
                                            0xF940_0000
                                                | ((k & 0xFFF) << 10)
                                                | (u32::from(addr_reg) << 5)
                                                | u32::from(rd & 0x1F),
                                        );
                                    }
                                    ArenaIdxAddr::ConstMinusBase(c_off, base_v) => {
                                        let r_base = reg_of_val(words, base_v, 10);
                                        let can_cache = !matches!(r_ptr, 9..=11 | 16 | 17)
                                            && !matches!(r_base, 9..=11 | 16 | 17);
                                        let bias = if can_cache {
                                            minus_bias_map
                                                .get(&(r_ptr, r_base))
                                                .copied()
                                                .unwrap_or(0)
                                        } else {
                                            0
                                        };
                                        let addr_reg = if can_cache { 11u8 } else { 10u8 };
                                        if !(can_cache && cached_minus_x11 == Some((r_ptr, r_base)))
                                        {
                                            words.push(
                                                0xCB00_0C00
                                                    | (u32::from(r_base & 0x1F) << 16)
                                                    | (u32::from(r_ptr & 0x1F) << 5)
                                                    | u32::from(addr_reg),
                                            );
                                            if bias > 0 {
                                                words.push(enc_add_imm(11, 11, bias * 8));
                                            }
                                            if can_cache {
                                                cached_minus_x11 = Some((r_ptr, r_base));
                                            }
                                        }
                                        let adj_off = c_off.saturating_sub(bias);
                                        words.push(
                                            0xF940_0000
                                                | ((adj_off & 0xFFF) << 10)
                                                | (u32::from(addr_reg) << 5)
                                                | u32::from(rd & 0x1F),
                                        );
                                    }
                                }
                            } else {
                                let r_idx = reg_of_val(words, c.args[1], 10);
                                words.push(
                                    0xF860_7800
                                        | (u32::from(r_idx & 0x1F) << 16)
                                        | (u32::from(r_ptr & 0x1F) << 5)
                                        | u32::from(rd & 0x1F),
                                );
                            }
                            commit_val(words, rd, vid);
                            if cached_plus_x17.is_some_and(|(p, b)| rd == p || rd == b) {
                                cached_plus_x17 = None;
                            }
                            if cached_minus_x11.is_some_and(|(p, b)| rd == p || rd == b) {
                                cached_minus_x11 = None;
                            }
                        }
                    } else if matches!(c.callee.as_str(), "arena_set" | "place_set")
                        && c.args.len() == 3
                    {
                        let r_ptr = reg_of_val(words, c.args[0], 9);
                        let r_val = reg_of_val(words, c.args[2], 11);
                        if let Some(imm) = const_i64(c.args[1]).filter(|v| (0..=4095).contains(v)) {
                            // Single instruction immediate offset: str r_val, [r_ptr, #(imm * 8)]
                            words.push(
                                0xF900_0000
                                    | ((imm as u32) << 10)
                                    | (u32::from(r_ptr & 0x1F) << 5)
                                    | u32::from(r_val & 0x1F),
                            );
                        } else {
                            let r_idx = reg_of_val(words, c.args[1], 10);
                            // Single instruction: str r_val, [r_ptr, r_idx, lsl #3]
                            words.push(
                                0xF820_7800
                                    | (u32::from(r_idx & 0x1F) << 16)
                                    | (u32::from(r_ptr & 0x1F) << 5)
                                    | u32::from(r_val & 0x1F),
                            );
                        }
                    } else if matches!(c.callee.as_str(), "arena_len" | "place_len")
                        && c.args.len() == 1
                    {
                        let r_ptr = reg_of_val(words, c.args[0], 9);
                        let rd = dst_of_val(vid, 9);
                        words.push(
                            0xF85F_0000 | (u32::from(r_ptr & 0x1F) << 5) | u32::from(rd & 0x1F),
                        );
                        commit_val(words, rd, vid);
                    } else if matches!(c.callee.as_str(), "arena_cap" | "place_cap")
                        && c.args.len() == 1
                    {
                        let r_ptr = reg_of_val(words, c.args[0], 9);
                        let rd = dst_of_val(vid, 9);
                        words.push(
                            0xF85F_8000 | (u32::from(r_ptr & 0x1F) << 5) | u32::from(rd & 0x1F),
                        );
                        commit_val(words, rd, vid);
                    } else if matches!(c.callee.as_str(), "arena_reset" | "place_reset")
                        && c.args.len() == 1
                    {
                        let r_ptr = reg_of_val(words, c.args[0], 9);
                        words.push(0xF81F_001F | (u32::from(r_ptr & 0x1F) << 5));
                    } else if c.callee == "place_dma_copy" && c.args.len() == 2 {
                        load_val(words, 9, c.args[0]); // dst (points to data[0])
                        load_val(words, 10, c.args[1]); // src (points to data[0])
                        words.push(0xF85F_014B); // ldur x11, [x10, #-16] (src.len)
                        words.push(0xF85F_812C); // ldur x12, [x9, #-8] (dst.cap)
                        words.push(0xEB0C_017F); // cmp x11, x12
                        words.push(0x9A8C_916B); // csel x11, x11, x12, ls (count)
                        words.push(0xF81F_012B); // stur x11, [x9, #-16] (dst.len = count)
                        words.push(0xD280_000C); // mov x12, #0 (i = 0)
                                                 // loop:
                        words.push(0xEB0B_019F); // cmp x12, x11
                        words.push(0x5400_00AA); // b.ge +20 (5 insts)
                        words.push(0xF86C_794F); // ldr x15, [x10, x12, lsl #3]
                        words.push(0xF82C_792F); // str x15, [x9, x12, lsl #3]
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
                    } else if c.callee == "str_len" && c.args.len() == 1 {
                        load_val(words, 10, c.args[0]);
                        emit_mov_imm64(words, 9, 0);
                        let sl_hdr = words.len();
                        words.push(0x3869_694B); // ldrb w11, [x10, x9]
                        words.push(0x3400_006B); // cbz w11, +3
                        words.push(enc_add_imm(9, 9, 1));
                        let back = (sl_hdr as i64) - (words.len() as i64);
                        words.push(0x1400_0000 | ((back as u32) & 0x03FF_FFFF));
                        store_val(words, 9, vid);
                    } else if c.callee == "str_byte_at" && c.args.len() == 2 {
                        load_val(words, 10, c.args[0]);
                        load_val(words, 11, c.args[1]);
                        words.push(0x386B_6949); // ldrb w9, [x10, x11]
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
                            emit_rodata_adr(words, str_patches, 1, roff);
                            emit_mov_imm64(words, 2, rlen as u64);
                            emit_os_write_call(words, abi);
                        }
                    } else if matches!(c.callee.as_str(), "cli_argc" | "cli_arg_arena_u8") {
                        let emit_cli_base =
                            |words: &mut Vec<u32>, str_patches: &mut Vec<StrAdrPatch>| match abi {
                                Arm64Abi::Macos {
                                    text_offset,
                                    got_vaddr_off,
                                } => {
                                    let pc_byte = text_offset + words.len() * 4;
                                    let rel_pages =
                                        ((got_vaddr_off >> 12) as i32) - ((pc_byte >> 12) as i32);
                                    let immlo = ((rel_pages as u32) & 0x3) << 29;
                                    let immhi = (((rel_pages as u32) >> 2) & 0x7FFFF) << 5;
                                    words.push(0x9000_0010 | immlo | immhi);
                                    words.push(enc_add_imm(16, 16, 16));
                                }
                                Arm64Abi::Linux => {
                                    if let Some(coff) = cli_rodata_off {
                                        emit_rodata_adr(words, str_patches, 16, coff);
                                    }
                                }
                            };
                        if c.callee == "cli_argc" {
                            emit_cli_base(words, str_patches);
                            words.push(0xF940_0209); // ldr x9, [x16, #0]
                            store_val(words, 9, vid);
                        } else if c.args.len() == 2 {
                            load_val(words, 12, c.args[0]); // x12 = idx
                            load_val(words, 13, c.args[1]); // x13 = dst arena data ptr
                            emit_cli_base(words, str_patches);
                            words.push(0xF940_020E); // ldr x14, [x16, #0] (argc)
                            words.push(0xF940_060B); // ldr x11, [x16, #8] (argv)
                            words.push(0xF100_019F); // cmp x12, #0
                            let blt_err = words.len();
                            words.push(0x5400_000B); // b.lt err
                            words.push(0xEB0E_019F); // cmp x12, x14
                            let bge_err = words.len();
                            words.push(0x5400_000A); // b.ge err
                            words.push(0xF86C_796A); // ldr x10, [x11, x12, lsl #3]
                            let cbz_err = words.len();
                            words.push(0xB400_000A); // cbz x10, err
                            words.push(0xF85F_81AE); // ldur x14, [x13, #-8] (cap)
                            emit_mov_imm64(words, 15, 0); // i = 0
                            let loop_hdr = words.len();
                            words.push(0xEB0E_01FF); // cmp x15, x14
                            let bge_end = words.len();
                            words.push(0x5400_000A); // b.ge loop_end
                            words.push(0x386F_6949); // ldrb w9, [x10, x15]
                            let cbz_end = words.len();
                            words.push(0x3400_0009); // cbz w9, loop_end
                            words.push(0xF82F_79A9); // str x9, [x13, x15, lsl #3]
                            words.push(enc_add_imm(15, 15, 1));
                            let back = (loop_hdr as i64) - (words.len() as i64);
                            words.push(0x1400_0000 | ((back as u32) & 0x03FF_FFFF));
                            let loop_end = words.len();
                            words[bge_end] =
                                0x5400_000A | ((((loop_end - bge_end) as u32) & 0x7FFFF) << 5);
                            words[cbz_end] =
                                0x3400_0009 | ((((loop_end - cbz_end) as u32) & 0x7FFFF) << 5);
                            words.push(0xF81F_01AF); // stur x15, [x13, #-16] (dst.len = i)
                            words.push(0xAA0F_03E9); // mov x9, x15
                            let b_done = words.len();
                            words.push(0x1400_0000);
                            let err_pos = words.len();
                            words[blt_err] =
                                0x5400_000B | ((((err_pos - blt_err) as u32) & 0x7FFFF) << 5);
                            words[bge_err] =
                                0x5400_000A | ((((err_pos - bge_err) as u32) & 0x7FFFF) << 5);
                            words[cbz_err] =
                                0xB400_000A | ((((err_pos - cbz_err) as u32) & 0x7FFFF) << 5);
                            emit_mov_imm64(words, 9, (-1i64) as u64);
                            let done_pos = words.len();
                            words[b_done] =
                                0x1400_0000 | (((done_pos - b_done) as u32) & 0x03FF_FFFF);
                            store_val(words, 9, vid);
                        }
                    } else if matches!(
                        c.callee.as_str(),
                        "fs_read_arena_u8"
                            | "fs_write_arena_u32"
                            | "fs_write_arena_u8"
                            | "fs_read_path_arena_u8"
                            | "fs_write_path_arena_u8"
                    ) {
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
                        let is_path_arena = matches!(
                            c.callee.as_str(),
                            "fs_read_path_arena_u8" | "fs_write_path_arena_u8"
                        );
                        let for_write = !matches!(
                            c.callee.as_str(),
                            "fs_read_arena_u8" | "fs_read_path_arena_u8"
                        );
                        let is_u32 = c.callee == "fs_write_arena_u32";
                        if c.args.len() == 2 {
                            load_val(words, 13, c.args[1]); // x13 = data arena ptr
                            let berr_open = if is_path_arena {
                                load_val(words, 12, c.args[0]); // x12 = path arena ptr
                                emit_arm64_open_path_arena(words, abi, for_write)
                            } else {
                                if let Some(s) = resolve_str(c.args[0]) {
                                    let poff = rodata.len();
                                    rodata.extend_from_slice(s.as_bytes());
                                    rodata.push(0);
                                    emit_rodata_adr(words, str_patches, 0, poff);
                                } else {
                                    load_val(words, 0, c.args[0]);
                                }
                                emit_arm64_open_cstr_x0(words, abi, for_write)
                            };
                            if for_write {
                                emit_arm64_write_arena_to_fd(words, abi, is_u32);
                            } else {
                                emit_arm64_read_fd_to_arena(words, abi);
                            }
                            let b_done = words.len();
                            words.push(0x1400_0000);
                            let err_pos = words.len();
                            let cond_low = words[berr_open] & 0xF;
                            words[berr_open] = 0x5400_0000
                                | ((((err_pos - berr_open) as u32) & 0x7FFFF) << 5)
                                | cond_low;
                            emit_mov_imm64(words, 9, (-1i64) as u64);
                            let done_pos = words.len();
                            words[b_done] =
                                0x1400_0000 | (((done_pos - b_done) as u32) & 0x03FF_FFFF);
                            store_val(words, 9, vid);
                        }
                    } else if matches!(
                        c.callee.as_str(),
                        "fs_exists" | "fs_write_str" | "fs_read_len" | "fs_read_byte"
                    ) && matches!(abi, Arm64Abi::Macos { .. })
                    {
                        // Native macOS ARM64 POSIX `!FS` syscalls via `SVC #0x80` (zero libc!)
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
                        let emit_load_cstr =
                            |words: &mut Vec<u32>,
                             str_patches: &mut Vec<StrAdrPatch>,
                             rodata: &mut Vec<u8>,
                             dst_reg: u8,
                             arg_v: ValueId| {
                                if let Some(s) = resolve_str(arg_v) {
                                    let (poff, _) = intern_cstr(rodata, &s);
                                    emit_rodata_adr(words, str_patches, dst_reg, poff);
                                } else {
                                    load_val(words, dst_reg, arg_v);
                                }
                            };
                        match c.callee.as_str() {
                            "fs_exists" if c.args.len() == 1 => {
                                emit_load_cstr(words, str_patches, rodata, 0, c.args[0]);
                                emit_mov_imm64(words, 1, 0); // F_OK
                                emit_mov_imm64(words, 16, 33); // SYS_access
                                words.push(0xD400_1001); // svc #0x80
                                words.push(0x9A9F_27E9); // cset x9, cc (C==0 -> 1)
                                store_val(words, 9, vid);
                            }
                            "fs_write_str" if c.args.len() == 2 => {
                                if resolve_str(c.args[1]).is_none() {
                                    load_val(words, 13, c.args[1]); // preserve runtime content C-str ptr in x13
                                }
                                emit_load_cstr(words, str_patches, rodata, 0, c.args[0]);
                                emit_mov_imm64(words, 1, 0x0601); // O_WRONLY|O_CREAT|O_TRUNC
                                emit_mov_imm64(words, 2, 0o644);
                                emit_mov_imm64(words, 16, 5); // SYS_open
                                words.push(0xD400_1001); // svc #0x80
                                let bcs_err = words.len();
                                words.push(0x5400_0002); // b.cs err (patched below)
                                words.push(0xAA00_03EB); // mov x11, x0 (fd)
                                if let Some(content) = resolve_str(c.args[1]) {
                                    let (coff, clen) = intern_cstr(rodata, &content);
                                    emit_rodata_adr(words, str_patches, 1, coff);
                                    emit_mov_imm64(words, 2, clen as u64);
                                } else {
                                    words.push(0xAA0D_03E1); // mov x1, x13
                                    emit_mov_imm64(words, 2, 0);
                                    let sl_hdr = words.len();
                                    words.push(0x3862_6829); // ldrb w9, [x1, x2]
                                    words.push(0x3400_0069); // cbz w9, +12
                                    words.push(enc_add_imm(2, 2, 1));
                                    let sl_back = (sl_hdr as i64) - (words.len() as i64);
                                    words.push(0x1400_0000 | ((sl_back as u32) & 0x03FF_FFFF));
                                }
                                emit_mov_imm64(words, 16, 4); // SYS_write
                                words.push(0xD400_1001); // svc #0x80
                                words.push(0xAA00_03EC); // mov x12, x0 (written)
                                words.push(0xAA0B_03E0); // mov x0, x11 (fd)
                                emit_mov_imm64(words, 16, 6); // SYS_close
                                words.push(0xD400_1001); // svc #0x80
                                words.push(0xAA0C_03E9); // mov x9, x12
                                let b_done = words.len();
                                words.push(0x1400_0000); // b done (patched)
                                let err_pos = words.len();
                                words[bcs_err] =
                                    0x5400_0002 | ((((err_pos - bcs_err) as u32) & 0x7FFFF) << 5);
                                emit_mov_imm64(words, 9, (-1i64) as u64);
                                let done_pos = words.len();
                                words[b_done] =
                                    0x1400_0000 | (((done_pos - b_done) as u32) & 0x03FF_FFFF);
                                store_val(words, 9, vid);
                            }
                            "fs_read_len" | "fs_read_byte" if !c.args.is_empty() => {
                                let want_byte = c.callee == "fs_read_byte";
                                if want_byte && c.args.len() >= 2 {
                                    load_val(words, 13, c.args[1]); // x13 = target idx
                                }
                                emit_load_cstr(words, str_patches, rodata, 0, c.args[0]);
                                emit_mov_imm64(words, 1, 0); // O_RDONLY
                                emit_mov_imm64(words, 2, 0);
                                emit_mov_imm64(words, 16, 5); // SYS_open
                                words.push(0xD400_1001); // svc #0x80
                                let bcs_err = words.len();
                                words.push(0x5400_0002); // b.cs err
                                words.push(0xAA00_03EB); // mov x11, x0 (fd)
                                emit_sub_sp_any(words, 4096);
                                words.push(0xAA0B_03E0); // mov x0, x11
                                words.push(0x9100_03E1); // mov x1, sp
                                emit_mov_imm64(words, 2, 4096);
                                emit_mov_imm64(words, 16, 3); // SYS_read
                                words.push(0xD400_1001); // svc #0x80
                                words.push(0xAA00_03EC); // mov x12, x0 (nread)
                                if want_byte {
                                    emit_mov_imm64(words, 9, (-1i64) as u64);
                                    words.push(0xF100_01BF); // cmp x13, #0
                                    let blt_skip = words.len();
                                    words.push(0x5400_000B); // b.lt skip
                                    words.push(0xEB0C_01BF); // cmp x13, x12
                                    let bge_skip = words.len();
                                    words.push(0x5400_000A); // b.ge skip
                                    words.push(0x9100_03EA); // mov x10, sp
                                    words.push(0x386D_6949); // ldrb w9, [x10, x13]
                                    let skip_pos = words.len();
                                    words[blt_skip] = 0x5400_000B
                                        | ((((skip_pos - blt_skip) as u32) & 0x7FFFF) << 5);
                                    words[bge_skip] = 0x5400_000A
                                        | ((((skip_pos - bge_skip) as u32) & 0x7FFFF) << 5);
                                } else {
                                    words.push(0xAA0C_03E9); // mov x9, x12 (nread)
                                }
                                emit_mov_imm64(words, 16, 4096);
                                words.push(0x8B30_63FF); // add sp, sp, x16
                                words.push(0xAA0B_03E0); // mov x0, x11 (fd)
                                emit_mov_imm64(words, 16, 6); // SYS_close
                                words.push(0xD400_1001); // svc #0x80
                                let b_done = words.len();
                                words.push(0x1400_0000); // b done
                                let err_pos = words.len();
                                words[bcs_err] =
                                    0x5400_0002 | ((((err_pos - bcs_err) as u32) & 0x7FFFF) << 5);
                                emit_mov_imm64(words, 9, (-1i64) as u64);
                                let done_pos = words.len();
                                words[b_done] =
                                    0x1400_0000 | (((done_pos - b_done) as u32) & 0x03FF_FFFF);
                                store_val(words, 9, vid);
                            }
                            "fs_read_arena_u8" if c.args.len() == 2 => {
                                load_val(words, 13, c.args[1]); // x13 = arena data ptr
                                emit_load_cstr(words, str_patches, rodata, 0, c.args[0]);
                                emit_mov_imm64(words, 1, 0); // O_RDONLY
                                emit_mov_imm64(words, 2, 0);
                                emit_mov_imm64(words, 16, 5); // SYS_open
                                words.push(0xD400_1001); // svc #0x80
                                let bcs_err = words.len();
                                words.push(0x5400_0002); // b.cs err
                                words.push(0xAA00_03EB); // mov x11, x0 (fd)
                                emit_sub_sp_any(words, 4096);
                                words.push(0xAA0B_03E0); // mov x0, x11
                                words.push(0x9100_03E1); // mov x1, sp
                                emit_mov_imm64(words, 2, 4096);
                                emit_mov_imm64(words, 16, 3); // SYS_read
                                words.push(0xD400_1001); // svc #0x80
                                words.push(0xAA00_03EC); // mov x12, x0 (nread)
                                                         // Clamp x12 to arena cap (`ldur x14, [x13, #-8]`)
                                words.push(0xF85F_81AE); // ldur x14, [x13, #-8]
                                words.push(0xEB0E_019F); // cmp x12, x14
                                words.push(0x9A8E_B18C); // csel x12, x12, x14, lt
                                                         // Copy bytes into arena slots: for x15 in 0..x12
                                words.push(0x9100_03EA); // mov x10, sp
                                emit_mov_imm64(words, 15, 0);
                                let loop_hdr = words.len();
                                words.push(0xEB0C_01FF); // cmp x15, x12
                                let bge_end = words.len();
                                words.push(0x5400_000A); // b.ge loop_end
                                words.push(0x386F_6949); // ldrb w9, [x10, x15]
                                words.push(0xF82F_79A9); // str x9, [x13, x15, lsl #3]
                                words.push(enc_add_imm(15, 15, 1));
                                let back = (loop_hdr as i64) - (words.len() as i64);
                                words.push(0x1400_0000 | ((back as u32) & 0x03FF_FFFF));
                                let loop_end = words.len();
                                words[bge_end] =
                                    0x5400_000A | ((((loop_end - bge_end) as u32) & 0x7FFFF) << 5);
                                // Store new arena len (`stur x12, [x13, #-16]`)
                                words.push(0xF81F_01AC); // stur x12, [x13, #-16]
                                words.push(0xAA0C_03E9); // mov x9, x12
                                emit_mov_imm64(words, 16, 4096);
                                words.push(0x8B30_63FF); // add sp, sp, x16
                                words.push(0xAA0B_03E0); // mov x0, x11 (fd)
                                emit_mov_imm64(words, 16, 6); // SYS_close
                                words.push(0xD400_1001); // svc #0x80
                                let b_done = words.len();
                                words.push(0x1400_0000);
                                let err_pos = words.len();
                                words[bcs_err] =
                                    0x5400_0002 | ((((err_pos - bcs_err) as u32) & 0x7FFFF) << 5);
                                emit_mov_imm64(words, 9, (-1i64) as u64);
                                let done_pos = words.len();
                                words[b_done] =
                                    0x1400_0000 | (((done_pos - b_done) as u32) & 0x03FF_FFFF);
                                store_val(words, 9, vid);
                            }
                            "fs_write_arena_u32" if c.args.len() == 2 => {
                                load_val(words, 13, c.args[1]); // x13 = arena data ptr
                                emit_load_cstr(words, str_patches, rodata, 0, c.args[0]);
                                emit_mov_imm64(words, 1, 0x0601); // O_WRONLY|O_CREAT|O_TRUNC
                                emit_mov_imm64(words, 2, 0o644);
                                emit_mov_imm64(words, 16, 5); // SYS_open
                                words.push(0xD400_1001); // svc #0x80
                                let bcs_err = words.len();
                                words.push(0x5400_0002); // b.cs err
                                words.push(0xAA00_03EB); // mov x11, x0 (fd)
                                                         // Load arena len (`ldur x12, [x13, #-16]`), clamp to <= 1024 words
                                words.push(0xF85F_01AC); // ldur x12, [x13, #-16]
                                emit_mov_imm64(words, 14, 1024);
                                words.push(0xEB0E_019F); // cmp x12, x14
                                words.push(0x9A8E_B18C); // csel x12, x12, x14, lt
                                emit_sub_sp_any(words, 4096);
                                words.push(0x9100_03EA); // mov x10, sp
                                emit_mov_imm64(words, 15, 0);
                                let loop_hdr = words.len();
                                words.push(0xEB0C_01FF); // cmp x15, x12
                                let bge_end = words.len();
                                words.push(0x5400_000A); // b.ge loop_end
                                words.push(0xF86F_79A9); // ldr x9, [x13, x15, lsl #3]
                                words.push(0xB82F_7949); // str w9, [x10, x15, lsl #2]
                                words.push(enc_add_imm(15, 15, 1));
                                let back = (loop_hdr as i64) - (words.len() as i64);
                                words.push(0x1400_0000 | ((back as u32) & 0x03FF_FFFF));
                                let loop_end = words.len();
                                words[bge_end] =
                                    0x5400_000A | ((((loop_end - bge_end) as u32) & 0x7FFFF) << 5);
                                // SYS_write(fd, sp, x12 * 4)
                                words.push(0xAA0B_03E0); // mov x0, x11
                                words.push(0x9100_03E1); // mov x1, sp
                                words.push(0xD37E_F582); // lsl x2, x12, #2 (UBFM x2, x12, #62, #61)
                                emit_mov_imm64(words, 16, 4); // SYS_write
                                words.push(0xD400_1001); // svc #0x80
                                words.push(0xAA00_03E9); // mov x9, x0 (bytes written)
                                emit_mov_imm64(words, 16, 4096);
                                words.push(0x8B30_63FF); // add sp, sp, x16
                                words.push(0xAA0B_03E0); // mov x0, x11 (fd)
                                emit_mov_imm64(words, 16, 6); // SYS_close
                                words.push(0xD400_1001); // svc #0x80
                                let b_done = words.len();
                                words.push(0x1400_0000);
                                let err_pos = words.len();
                                words[bcs_err] =
                                    0x5400_0002 | ((((err_pos - bcs_err) as u32) & 0x7FFFF) << 5);
                                emit_mov_imm64(words, 9, (-1i64) as u64);
                                let done_pos = words.len();
                                words[b_done] =
                                    0x1400_0000 | (((done_pos - b_done) as u32) & 0x03FF_FFFF);
                                store_val(words, 9, vid);
                            }
                            _ => {}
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
                    if let Some(&(cmp_vid, body_bb, exit_bb)) = pure_cmp_headers.get(&op.a) {
                        // Bottom-tested loop latch: emit `CMP/TST + B.<true_cond> body_bb` (1 branch/iter!)
                        let cop = f.ops[cmp_vid as usize];
                        if let Some(&(src_v, s, k)) = tst_fusion.get(&cmp_vid) {
                            let rn = reg_of_val(words, src_v, 9);
                            let immr = (64u32.wrapping_sub(s)) & 0x3F;
                            words.push(
                                0xF240_001F
                                    | (immr << 16)
                                    | (((k - 1) & 0x3F) << 10)
                                    | (u32::from(rn & 0x1F) << 5),
                            );
                        } else {
                            let rn = reg_of_val(words, cop.a, 9);
                            if let Some(imm) = const_i64(cop.b).filter(|v| (0..=4095).contains(v)) {
                                words.push(
                                    0xF100_001F
                                        | ((imm as u32) << 10)
                                        | (u32::from(rn & 0x1F) << 5),
                                );
                            } else {
                                let rm = reg_of_val(words, cop.b, 10);
                                words.push(
                                    0xEB00_001F
                                        | (u32::from(rm & 0x1F) << 16)
                                        | (u32::from(rn & 0x1F) << 5),
                                );
                            }
                        }
                        let true_cond: u32 = match cop.opcode {
                            OpCode::Eq => 0x0,
                            OpCode::NotEq => 0x1,
                            OpCode::Lt => 0xB,
                            OpCode::GtEq => 0xA,
                            OpCode::Gt => 0xC,
                            OpCode::LtEq => 0xD,
                            _ => unreachable!(),
                        };
                        let bc_idx = words.len();
                        words.push(0x5400_0000 | true_cond);
                        br_patches.push(BranchPatch {
                            inst_idx: bc_idx,
                            target_bb: body_bb,
                            kind: BranchKind::Cond(true_cond),
                        });
                        if next_bb_id != Some(exit_bb) {
                            let b_idx = words.len();
                            words.push(0x1400_0000);
                            br_patches.push(BranchPatch {
                                inst_idx: b_idx,
                                target_bb: exit_bb,
                                kind: BranchKind::Uncond,
                            });
                        }
                    } else if next_bb_id != Some(op.a) {
                        let idx = words.len();
                        words.push(0x1400_0000);
                        br_patches.push(BranchPatch {
                            inst_idx: idx,
                            target_bb: op.a,
                            kind: BranchKind::Uncond,
                        });
                    }
                }
                OpCode::BranchIf => {
                    let br = &f.branches[op.a as usize];
                    if let Some(&(sreg, ti, ei, join_bb)) = csel_diamonds.get(&vid) {
                        // Emit pure `then` arm -> x16 and pure `else` arm -> x17 (zero branches!)
                        // Direct-target the final value before `Move(flags=0)` straight into `out_reg`!
                        let emit_arm = |words: &mut Vec<u32>,
                                        arm_idx: usize,
                                        out_reg: u8,
                                        skip_add_override: Option<(ValueId, ValueId)>| {
                            let arm = &f.blocks[arm_idx];
                            let skip_add_vid = skip_add_override.map(|(av, _)| av);
                            let override_target = skip_add_override.map(|(_, dv)| dv);
                            let final_val_vid: Option<ValueId> = override_target.or_else(|| {
                                arm.insts[..arm.insts.len() - 1]
                                    .iter()
                                    .rev()
                                    .find_map(|&iv| {
                                        let iop = f.ops[iv as usize];
                                        if iop.opcode == OpCode::Move && iop.flags == 0 {
                                            Some(iop.b)
                                        } else {
                                            None
                                        }
                                    })
                            });
                            let mut wrote_out_directly = false;
                            for &avid in &arm.insts[..arm.insts.len() - 1] {
                                if skip_add_vid == Some(avid)
                                    || skip_insts.contains(&avid)
                                    || alias_slot_reg.contains_key(&avid)
                                {
                                    continue;
                                }
                                let aop = f.ops[avid as usize];
                                let is_final = final_val_vid == Some(avid)
                                    && (override_target.is_none()
                                        || use_counts[avid as usize] == 1);
                                match aop.opcode {
                                    OpCode::Nop => {}
                                    OpCode::ConstInt => {
                                        if is_final {
                                            emit_mov_imm64(
                                                words,
                                                out_reg,
                                                f.int_pool[aop.a as usize] as u64,
                                            );
                                            wrote_out_directly = true;
                                        } else if let Some(reg) = regalloc.reg_of(avid) {
                                            emit_mov_imm64(
                                                words,
                                                reg,
                                                f.int_pool[aop.a as usize] as u64,
                                            );
                                        }
                                    }
                                    OpCode::ConstBool => {
                                        let rd = if is_final {
                                            wrote_out_directly = true;
                                            out_reg
                                        } else {
                                            dst_of_val(avid, 9)
                                        };
                                        emit_mov_imm64(words, rd, u64::from(aop.a != 0));
                                        if !is_final {
                                            commit_val(words, rd, avid);
                                        }
                                    }
                                    OpCode::Move => {
                                        if aop.flags == 0 {
                                            if !wrote_out_directly {
                                                load_val(
                                                    words,
                                                    out_reg,
                                                    override_target.unwrap_or(aop.b),
                                                );
                                            }
                                        } else if let Some(sr) = regalloc.slot_reg_of(aop.a) {
                                            if use_counts[avid as usize] > 0 {
                                                store_val(words, sr, avid);
                                            }
                                        } else {
                                            emit_ldr_fp(words, 9, slot_off(aop.a));
                                            if use_counts[avid as usize] > 0 {
                                                store_val(words, 9, avid);
                                            }
                                        }
                                    }
                                    OpCode::BitAnd
                                    | OpCode::BitOr
                                    | OpCode::BitXor
                                    | OpCode::Shl
                                    | OpCode::Shr => {
                                        let rd = if is_final {
                                            wrote_out_directly = true;
                                            out_reg
                                        } else {
                                            dst_of_val(avid, 9)
                                        };
                                        let imm_b = const_i64(aop.b);
                                        let imm_a = const_i64(aop.a);
                                        if let Some(&(src, s, w)) = ubfx_fusion.get(&avid) {
                                            let rn = reg_of_val(words, src, 9);
                                            let imms = s + w - 1;
                                            words.push(
                                                0xD340_0000
                                                    | ((s & 0x3F) << 16)
                                                    | ((imms & 0x3F) << 10)
                                                    | (u32::from(rn & 0x1F) << 5)
                                                    | u32::from(rd & 0x1F),
                                            );
                                        } else if let Some(&(unsh_v, sh_v, sh_kind, s)) =
                                            shifted_logic_fusion.get(&avid)
                                        {
                                            let rn = reg_of_val(words, unsh_v, 9);
                                            let rm = reg_of_val(words, sh_v, 10);
                                            let base = match aop.opcode {
                                                OpCode::BitAnd => 0x8A00_0000,
                                                OpCode::BitOr => 0xAA00_0000,
                                                _ => 0xCA00_0000,
                                            };
                                            words.push(
                                                base | ((sh_kind & 0x3) << 22)
                                                    | (u32::from(rm & 0x1F) << 16)
                                                    | ((s & 0x3F) << 10)
                                                    | (u32::from(rn & 0x1F) << 5)
                                                    | u32::from(rd & 0x1F),
                                            );
                                        } else if aop.opcode == OpCode::BitAnd
                                            && imm_b.and_then(low_mask_bits).is_some()
                                        {
                                            let k = imm_b.and_then(low_mask_bits).unwrap();
                                            let rn = reg_of_val(words, aop.a, 9);
                                            words.push(
                                                0x9240_0000
                                                    | (((k - 1) & 0x3F) << 10)
                                                    | (u32::from(rn & 0x1F) << 5)
                                                    | u32::from(rd & 0x1F),
                                            );
                                        } else if aop.opcode == OpCode::BitAnd
                                            && imm_a.and_then(low_mask_bits).is_some()
                                        {
                                            let k = imm_a.and_then(low_mask_bits).unwrap();
                                            let rn = reg_of_val(words, aop.b, 9);
                                            words.push(
                                                0x9240_0000
                                                    | (((k - 1) & 0x3F) << 10)
                                                    | (u32::from(rn & 0x1F) << 5)
                                                    | u32::from(rd & 0x1F),
                                            );
                                        } else if aop.opcode == OpCode::Shr
                                            && imm_b.is_some_and(|s| (1..=63).contains(&s))
                                        {
                                            let s = imm_b.unwrap() as u32;
                                            let rn = reg_of_val(words, aop.a, 9);
                                            words.push(
                                                0xD340_FC00
                                                    | ((s & 0x3F) << 16)
                                                    | (u32::from(rn & 0x1F) << 5)
                                                    | u32::from(rd & 0x1F),
                                            );
                                        } else if aop.opcode == OpCode::Shl
                                            && imm_b.is_some_and(|s| (1..=63).contains(&s))
                                        {
                                            let s = imm_b.unwrap() as u32;
                                            let immr = (64 - s) & 63;
                                            let imms = 63 - s;
                                            let rn = reg_of_val(words, aop.a, 9);
                                            words.push(
                                                0xD340_0000
                                                    | (immr << 16)
                                                    | (imms << 10)
                                                    | (u32::from(rn & 0x1F) << 5)
                                                    | u32::from(rd & 0x1F),
                                            );
                                        } else {
                                            let rn = reg_of_val(words, aop.a, 9);
                                            let rm = reg_of_val(words, aop.b, 10);
                                            let base = match aop.opcode {
                                                OpCode::BitAnd => 0x8A00_0000,
                                                OpCode::BitOr => 0xAA00_0000,
                                                OpCode::BitXor => 0xCA00_0000,
                                                OpCode::Shl => 0x9AC0_2000,
                                                _ => 0x9AC0_2400,
                                            };
                                            words.push(
                                                base | (u32::from(rm & 0x1F) << 16)
                                                    | (u32::from(rn & 0x1F) << 5)
                                                    | u32::from(rd & 0x1F),
                                            );
                                        }
                                        if !is_final {
                                            commit_val(words, rd, avid);
                                        }
                                    }
                                    OpCode::Add | OpCode::Sub | OpCode::Mul => {
                                        let rd = if is_final {
                                            wrote_out_directly = true;
                                            out_reg
                                        } else {
                                            dst_of_val(avid, 9)
                                        };
                                        let imm_b = const_i64(aop.b);
                                        let imm_a = const_i64(aop.a);
                                        if let Some(&(ma, mb, mc)) = madd_fusion.get(&avid) {
                                            let rn = reg_of_val(words, ma, 9);
                                            let rm = reg_of_val(words, mb, 10);
                                            let ra = reg_of_val(words, mc, 11);
                                            words.push(
                                                0x9B00_0000
                                                    | (u32::from(rm & 0x1F) << 16)
                                                    | (u32::from(ra & 0x1F) << 10)
                                                    | (u32::from(rn & 0x1F) << 5)
                                                    | u32::from(rd & 0x1F),
                                            );
                                        } else if aop.opcode == OpCode::Add
                                            && imm_b.is_some_and(|v| (0..=4095).contains(&v))
                                        {
                                            let rn = reg_of_val(words, aop.a, 9);
                                            words.push(enc_add_imm(rd, rn, imm_b.unwrap() as u32));
                                        } else if aop.opcode == OpCode::Add
                                            && imm_a.is_some_and(|v| (0..=4095).contains(&v))
                                        {
                                            let rn = reg_of_val(words, aop.b, 9);
                                            words.push(enc_add_imm(rd, rn, imm_a.unwrap() as u32));
                                        } else if aop.opcode == OpCode::Sub
                                            && imm_b.is_some_and(|v| (0..=4095).contains(&v))
                                        {
                                            let rn = reg_of_val(words, aop.a, 9);
                                            words.push(enc_sub_imm(rd, rn, imm_b.unwrap() as u32));
                                        } else {
                                            let rn = reg_of_val(words, aop.a, 9);
                                            let rm = reg_of_val(words, aop.b, 10);
                                            let base = match aop.opcode {
                                                OpCode::Add => 0x8B00_0000,
                                                OpCode::Sub => 0xCB00_0000,
                                                _ => 0x9B00_7C00,
                                            };
                                            words.push(
                                                base | (u32::from(rm & 0x1F) << 16)
                                                    | (u32::from(rn & 0x1F) << 5)
                                                    | u32::from(rd & 0x1F),
                                            );
                                        }
                                        if !is_final {
                                            commit_val(words, rd, avid);
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        };
                        // Compute condition flags FIRST (before arms reuse condition operand regs!).
                        // None of the pure ops in `emit_arm` modify NZCV flags (`S = 0`).
                        let true_cond: u32 = if skip_insts.contains(&br.cond) {
                            let cop = f.ops[br.cond as usize];
                            if let Some(&(src_v, s, k)) = tst_fusion.get(&br.cond) {
                                let rn = reg_of_val(words, src_v, 9);
                                let immr = (64u32.wrapping_sub(s)) & 0x3F;
                                words.push(
                                    0xF240_001F
                                        | (immr << 16)
                                        | (((k - 1) & 0x3F) << 10)
                                        | (u32::from(rn & 0x1F) << 5),
                                );
                            } else {
                                let rn = reg_of_val(words, cop.a, 9);
                                if let Some(imm) =
                                    const_i64(cop.b).filter(|v| (0..=4095).contains(v))
                                {
                                    words.push(
                                        0xF100_001F
                                            | ((imm as u32) << 10)
                                            | (u32::from(rn & 0x1F) << 5),
                                    );
                                } else {
                                    let rm = reg_of_val(words, cop.b, 10);
                                    words.push(
                                        0xEB00_001F
                                            | (u32::from(rm & 0x1F) << 16)
                                            | (u32::from(rn & 0x1F) << 5),
                                    );
                                }
                            }
                            match cop.opcode {
                                OpCode::Eq => 0x0,    // EQ
                                OpCode::NotEq => 0x1, // NE
                                OpCode::Lt => 0xB,    // LT
                                OpCode::GtEq => 0xA,  // GE
                                OpCode::Gt => 0xC,    // GT
                                OpCode::LtEq => 0xD,  // LE
                                _ => unreachable!(),
                            }
                        } else {
                            let cr = reg_of_val(words, br.cond, 9);
                            words.push(0xF100_001F | (u32::from(cr & 0x1F) << 5)); // cmp cr, #0
                            0x1 // NE
                        };
                        let is_identity_sreg_arm = |arm_idx: usize| -> bool {
                            let arm = &f.blocks[arm_idx];
                            let mut saw_id_move = false;
                            for &avid in &arm.insts[..arm.insts.len() - 1] {
                                if skip_insts.contains(&avid) || alias_slot_reg.contains_key(&avid)
                                {
                                    continue;
                                }
                                let aop = f.ops[avid as usize];
                                if aop.opcode == OpCode::Nop {
                                    continue;
                                }
                                if aop.opcode == OpCode::Move
                                    && aop.flags == 0
                                    && alias_slot_reg.get(&aop.b) == Some(&sreg)
                                {
                                    saw_id_move = true;
                                } else {
                                    return false;
                                }
                            }
                            saw_id_move
                        };
                        let additive_delta_of_arm = |arm_idx: usize| -> Option<(ValueId, ValueId)> {
                            let arm = &f.blocks[arm_idx];
                            let move_b =
                                arm.insts[..arm.insts.len() - 1]
                                    .iter()
                                    .rev()
                                    .find_map(|&iv| {
                                        let iop = f.ops[iv as usize];
                                        if iop.opcode == OpCode::Move && iop.flags == 0 {
                                            Some(iop.b)
                                        } else {
                                            None
                                        }
                                    })?;
                            let add_op = f.ops[move_b as usize];
                            if add_op.opcode != OpCode::Add
                                || add_op.ty == IrType::F64
                                || use_counts[move_b as usize] != 1
                                || madd_fusion.contains_key(&move_b)
                                || skip_insts.contains(&move_b)
                            {
                                return None;
                            }
                            if alias_slot_reg.get(&add_op.a) == Some(&sreg)
                                && alias_slot_reg.get(&add_op.b) != Some(&sreg)
                            {
                                Some((move_b, add_op.b))
                            } else if alias_slot_reg.get(&add_op.b) == Some(&sreg)
                                && alias_slot_reg.get(&add_op.a) != Some(&sreg)
                            {
                                Some((move_b, add_op.a))
                            } else {
                                None
                            }
                        };
                        if is_identity_sreg_arm(ei) {
                            if let Some(add_pair) = additive_delta_of_arm(ti) {
                                emit_arm(words, ti, 16, Some(add_pair));
                                // csel x16, x16, xzr, true_cond; add sreg, sreg, x16
                                words.push(0x9A9F_0210 | ((true_cond & 0xF) << 12));
                                words.push(
                                    0x8B10_0000
                                        | (u32::from(sreg & 0x1F) << 5)
                                        | u32::from(sreg & 0x1F),
                                );
                            } else {
                                emit_arm(words, ti, 16, None);
                                emit_arm(words, ei, 17, None);
                                words.push(
                                    0x9A80_0000
                                        | (17u32 << 16)
                                        | ((true_cond & 0xF) << 12)
                                        | (16u32 << 5)
                                        | u32::from(sreg & 0x1F),
                                );
                            }
                        } else if is_identity_sreg_arm(ti) {
                            if let Some(add_pair) = additive_delta_of_arm(ei) {
                                emit_arm(words, ei, 16, Some(add_pair));
                                // csel x16, x16, xzr, inv_cond; add sreg, sreg, x16
                                words.push(0x9A9F_0210 | (((true_cond ^ 1) & 0xF) << 12));
                                words.push(
                                    0x8B10_0000
                                        | (u32::from(sreg & 0x1F) << 5)
                                        | u32::from(sreg & 0x1F),
                                );
                            } else {
                                emit_arm(words, ti, 16, None);
                                emit_arm(words, ei, 17, None);
                                words.push(
                                    0x9A80_0000
                                        | (17u32 << 16)
                                        | ((true_cond & 0xF) << 12)
                                        | (16u32 << 5)
                                        | u32::from(sreg & 0x1F),
                                );
                            }
                        } else {
                            emit_arm(words, ti, 16, None); // x16 = then value
                            emit_arm(words, ei, 17, None); // x17 = else value
                                                           // CSEL sreg, x16, x17, true_cond
                            words.push(
                                0x9A80_0000
                                    | (17u32 << 16)
                                    | ((true_cond & 0xF) << 12)
                                    | (16u32 << 5)
                                    | u32::from(sreg & 0x1F),
                            );
                        }
                        if next_bb_id != Some(join_bb) {
                            let b_idx = words.len();
                            words.push(0x1400_0000);
                            br_patches.push(BranchPatch {
                                inst_idx: b_idx,
                                target_bb: join_bb,
                                kind: BranchKind::Uncond,
                            });
                        }
                        continue;
                    } else if skip_insts.contains(&br.cond) {
                        // Fused integer compare-and-branch (`CMP/TST + B.<inv_cond> else_bb`)
                        let cop = f.ops[br.cond as usize];
                        if let Some(&(src_v, s, k)) = tst_fusion.get(&br.cond) {
                            let rn = reg_of_val(words, src_v, 9);
                            let immr = (64u32.wrapping_sub(s)) & 0x3F;
                            words.push(
                                0xF240_001F
                                    | (immr << 16)
                                    | (((k - 1) & 0x3F) << 10)
                                    | (u32::from(rn & 0x1F) << 5),
                            );
                        } else {
                            let rn = reg_of_val(words, cop.a, 9);
                            if let Some(imm) = const_i64(cop.b).filter(|v| (0..=4095).contains(v)) {
                                // CMP Xn, #imm12  (SUBS XZR, Xn, #imm12)
                                words.push(
                                    0xF100_001F
                                        | ((imm as u32) << 10)
                                        | (u32::from(rn & 0x1F) << 5),
                                );
                            } else {
                                let rm = reg_of_val(words, cop.b, 10);
                                words.push(
                                    0xEB00_001F
                                        | (u32::from(rm & 0x1F) << 16)
                                        | (u32::from(rn & 0x1F) << 5),
                                );
                            }
                        }
                        let inv_cond: u32 = match cop.opcode {
                            OpCode::Eq => 0x1,    // NE
                            OpCode::NotEq => 0x0, // EQ
                            OpCode::Lt => 0xA,    // GE
                            OpCode::GtEq => 0xB,  // LT
                            OpCode::Gt => 0xD,    // LE
                            OpCode::LtEq => 0xC,  // GT
                            _ => unreachable!(),
                        };
                        let bc_idx = words.len();
                        words.push(0x5400_0000 | inv_cond);
                        br_patches.push(BranchPatch {
                            inst_idx: bc_idx,
                            target_bb: br.else_bb,
                            kind: BranchKind::Cond(inv_cond),
                        });
                    } else {
                        let cr = reg_of_val(words, br.cond, 9);
                        let cbz_idx = words.len();
                        words.push(0xB400_0000 | u32::from(cr & 0x1F));
                        br_patches.push(BranchPatch {
                            inst_idx: cbz_idx,
                            target_bb: br.else_bb,
                            kind: BranchKind::Cbz(cr),
                        });
                    }
                    if next_bb_id != Some(br.then_bb) {
                        let b_idx = words.len();
                        words.push(0x1400_0000);
                        br_patches.push(BranchPatch {
                            inst_idx: b_idx,
                            target_bb: br.then_bb,
                            kind: BranchKind::Uncond,
                        });
                    }
                }
                OpCode::Ret => {
                    load_val(words, 0, op.a);
                    for (idx, &reg) in callee_saved_used.iter().enumerate() {
                        emit_ldr_fp(words, reg, saved_reg_base + (idx as u32) * 8);
                    }
                    emit_epilogue_any(words, frame_bytes as u64);
                }
                OpCode::RetVoid => {
                    emit_mov_imm64(words, 0, 0);
                    for (idx, &reg) in callee_saved_used.iter().enumerate() {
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

    // Post-emission 128-bit `STP`/`LDP` pairing peephole: fuse adjacent 64-bit `STR`/`LDR`
    // instructions targeting consecutive qwords `[Xn, #off]` and `[Xn, #(off+8)]` (excluding
    // branch targets) into a single 128-bit `STP`/`LDP` + 0-cycle `NOP`.
    let target_words: std::collections::BTreeSet<usize> =
        bb_word_starts.values().copied().collect();
    let fn_start_w = bb_word_starts
        .values()
        .copied()
        .min()
        .unwrap_or(words.len());
    let mut wi = fn_start_w;
    while wi + 1 < words.len() {
        if !target_words.contains(&(wi + 1)) {
            let w0 = words[wi];
            let w1 = words[wi + 1];
            let is_str0 = (w0 & 0xFFC0_0000) == 0xF900_0000;
            let is_str1 = (w1 & 0xFFC0_0000) == 0xF900_0000;
            let is_ldr0 = (w0 & 0xFFC0_0000) == 0xF940_0000;
            let is_ldr1 = (w1 & 0xFFC0_0000) == 0xF940_0000;
            if (is_str0 && is_str1) || (is_ldr0 && is_ldr1) {
                let rn0 = (w0 >> 5) & 0x1F;
                let rn1 = (w1 >> 5) & 0x1F;
                let imm0 = (w0 >> 10) & 0xFFF;
                let imm1 = (w1 >> 10) & 0xFFF;
                let rt0 = w0 & 0x1F;
                let rt1 = w1 & 0x1F;
                let safe_pair = rn0 == rn1
                    && imm1 == imm0 + 1
                    && imm0 <= 63
                    && (!is_ldr0 || (rt0 != rn0 && rt0 != rt1));
                if safe_pair {
                    let base = if is_str0 { 0xA900_0000 } else { 0xA940_0000 };
                    words[wi] = base | (imm0 << 15) | (rt1 << 10) | (rn0 << 5) | rt0;
                    words[wi + 1] = 0xD503_201F; // NOP (0-cycle rename on Apple Silicon)
                    wi += 2;
                    continue;
                }
            }
        }
        wi += 1;
    }

    for bp in br_patches {
        let target_w = *bb_word_starts.get(&bp.target_bb).ok_or_else(|| {
            format!(
                "missing target block {} (skipped={:?}) in `{}`",
                bp.target_bb, csel_skipped_bbs, f.name
            )
        })?;
        let delta = (target_w as i64) - (bp.inst_idx as i64);
        match bp.kind {
            BranchKind::Cbz(reg) => {
                let imm19 = ((delta as u32) & 0x0007_FFFF) << 5;
                words[bp.inst_idx] = 0xB400_0000 | imm19 | u32::from(reg & 0x1F);
            }
            BranchKind::Cond(cond) => {
                let imm19 = ((delta as u32) & 0x0007_FFFF) << 5;
                words[bp.inst_idx] = 0x5400_0000 | imm19 | (cond & 0xF);
            }
            BranchKind::Uncond => {
                let imm26 = (delta as u32) & 0x03FF_FFFF;
                words[bp.inst_idx] = 0x1400_0000 | imm26;
            }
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
    } else if frame_bytes < 16384 {
        emit_mov_imm64(words, 16, frame_bytes);
        words.push(0xCB30_63FF); // sub sp, sp, x16 (extended register)
    } else {
        // 16 KB guard-page probe loop for large stack `~Arena` regions on macOS/iOS/Linux ARM64
        emit_mov_imm64(words, 16, frame_bytes);
        words.push(0xF140_121F); // cmp x16, #16384
        words.push(0x5400_00AD); // b.le +5 (done)
        words.push(0xD140_13FF); // sub sp, sp, #16384
        words.push(0xF940_03FF); // ldr xzr, [sp, #0]
        words.push(0xD140_1210); // sub x16, x16, #16384
        words.push(0x17FF_FFFB); // b -5
        words.push(0xCB30_63FF); // sub sp, sp, x16
    }
}

fn emit_arm64_open_cstr_x0(words: &mut Vec<u32>, abi: Arm64Abi, for_write: bool) -> usize {
    match abi {
        Arm64Abi::Macos { .. } => {
            emit_mov_imm64(words, 1, if for_write { 0x0601 } else { 0 });
            emit_mov_imm64(words, 2, if for_write { 0o644 } else { 0 });
            emit_mov_imm64(words, 16, 5); // SYS_open
            words.push(0xD400_1001); // svc #0x80
            let berr = words.len();
            words.push(0x5400_0002); // b.cs err
            words.push(0xAA00_03EB); // mov x11, x0
            berr
        }
        Arm64Abi::Linux => {
            words.push(0xAA00_03E1); // mov x1, x0
            emit_mov_imm64(words, 0, (-100i64) as u64); // AT_FDCWD
            emit_mov_imm64(words, 2, if for_write { 0x0241 } else { 0 });
            emit_mov_imm64(words, 3, if for_write { 0o644 } else { 0 });
            emit_mov_imm64(words, 8, 56); // SYS_openat
            words.push(0xD400_0001); // svc #0
            words.push(0xF100_001F); // cmp x0, #0
            let berr = words.len();
            words.push(0x5400_000B); // b.lt err
            words.push(0xAA00_03EB); // mov x11, x0
            berr
        }
    }
}

fn emit_arm64_open_path_arena(words: &mut Vec<u32>, abi: Arm64Abi, for_write: bool) -> usize {
    // x12 = path arena data[0] ptr; copies up to 1023 bytes onto stack + NUL terminator.
    words.push(enc_sub_sp(1024));
    words.push(0xF85F_018E); // ldur x14, [x12, #-16] (path.len)
    emit_mov_imm64(words, 9, 1023);
    words.push(0xEB09_01DF); // cmp x14, x9
    words.push(0x9A89_B1CE); // csel x14, x14, x9, lt
    words.push(0x9100_03EA); // mov x10, sp
    emit_mov_imm64(words, 15, 0);
    let lp = words.len();
    words.push(0xEB0E_01FF); // cmp x15, x14
    let bge = words.len();
    words.push(0x5400_000A); // b.ge lp_end
    words.push(0xF86F_7989); // ldr x9, [x12, x15, lsl #3]
    words.push(0x382F_6949); // strb w9, [x10, x15]
    words.push(enc_add_imm(15, 15, 1));
    let back = (lp as i64) - (words.len() as i64);
    words.push(0x1400_0000 | ((back as u32) & 0x03FF_FFFF));
    let lp_end = words.len();
    words[bge] = 0x5400_000A | ((((lp_end - bge) as u32) & 0x7FFFF) << 5);
    words.push(0x382F_695F); // strb wzr, [x10, x15]
    words.push(0x9100_03E0); // mov x0, sp
    match abi {
        Arm64Abi::Macos { .. } => {
            emit_mov_imm64(words, 1, if for_write { 0x0601 } else { 0 });
            emit_mov_imm64(words, 2, if for_write { 0o644 } else { 0 });
            emit_mov_imm64(words, 16, 5); // SYS_open
            words.push(0xD400_1001); // svc #0x80
            words.push(enc_add_sp(1024)); // does not touch NZCV carry!
            let berr = words.len();
            words.push(0x5400_0002); // b.cs err
            words.push(0xAA00_03EB); // mov x11, x0
            berr
        }
        Arm64Abi::Linux => {
            words.push(0xAA00_03E1); // mov x1, x0
            emit_mov_imm64(words, 0, (-100i64) as u64);
            emit_mov_imm64(words, 2, if for_write { 0x0241 } else { 0 });
            emit_mov_imm64(words, 3, if for_write { 0o644 } else { 0 });
            emit_mov_imm64(words, 8, 56); // SYS_openat
            words.push(0xD400_0001); // svc #0
            words.push(enc_add_sp(1024)); // does not touch x0!
            words.push(0xF100_001F); // cmp x0, #0
            let berr = words.len();
            words.push(0x5400_000B); // b.lt err
            words.push(0xAA00_03EB); // mov x11, x0
            berr
        }
    }
}

fn emit_arm64_read_fd_to_arena(words: &mut Vec<u32>, abi: Arm64Abi) {
    // x11 = fd, x13 = dst arena data[0] ptr -> returns total bytes read in x9
    words.push(0xD140_07FF); // sub sp, sp, #4096
    words.push(0xF85F_81AE); // ldur x14, [x13, #-8] (cap)
    emit_mov_imm64(words, 12, 0); // total_read = 0
    let rd_loop = words.len();
    words.push(0xCB0C_01C2); // sub x2, x14, x12
    words.push(0xF100_005F); // cmp x2, #0
    let ble_done = words.len();
    words.push(0x5400_000D); // b.le rd_done
    emit_mov_imm64(words, 9, 4096);
    words.push(0xEB09_005F); // cmp x2, x9
    words.push(0x9A89_B042); // csel x2, x2, x9, lt
    words.push(0xAA0B_03E0); // mov x0, x11
    words.push(0x9100_03E1); // mov x1, sp
    let berr_r = match abi {
        Arm64Abi::Macos { .. } => {
            emit_mov_imm64(words, 16, 3); // SYS_read
            words.push(0xD400_1001);
            let b = words.len();
            words.push(0x5400_0002); // b.cs rd_done
            b
        }
        Arm64Abi::Linux => {
            emit_mov_imm64(words, 8, 63); // SYS_read
            words.push(0xD400_0001);
            words.push(0xF100_001F);
            let b = words.len();
            words.push(0x5400_000B); // b.lt rd_done
            b
        }
    };
    let cbz_eof = words.len();
    words.push(0xB400_0000); // cbz x0, rd_done
    words.push(0x9100_03EA); // mov x10, sp
    emit_mov_imm64(words, 15, 0);
    let cp_hdr = words.len();
    words.push(0xEB00_01FF); // cmp x15, x0
    let bge_cp = words.len();
    words.push(0x5400_000A); // b.ge cp_end
    words.push(0x386F_6949); // ldrb w9, [x10, x15]
    words.push(0x8B0F_0191); // add x17, x12, x15
    words.push(0xF831_79A9); // str x9, [x13, x17, lsl #3]
    words.push(enc_add_imm(15, 15, 1));
    let back_cp = (cp_hdr as i64) - (words.len() as i64);
    words.push(0x1400_0000 | ((back_cp as u32) & 0x03FF_FFFF));
    let cp_end = words.len();
    words[bge_cp] = 0x5400_000A | ((((cp_end - bge_cp) as u32) & 0x7FFFF) << 5);
    words.push(0x8B00_018C); // add x12, x12, x0
    let back_rd = (rd_loop as i64) - (words.len() as i64);
    words.push(0x1400_0000 | ((back_rd as u32) & 0x03FF_FFFF));
    let rd_done = words.len();
    words[ble_done] = 0x5400_000D | ((((rd_done - ble_done) as u32) & 0x7FFFF) << 5);
    let cond_r = words[berr_r] & 0xF;
    words[berr_r] = 0x5400_0000 | ((((rd_done - berr_r) as u32) & 0x7FFFF) << 5) | cond_r;
    words[cbz_eof] = 0xB400_0000 | ((((rd_done - cbz_eof) as u32) & 0x7FFFF) << 5);
    words.push(0xF81F_01AC); // stur x12, [x13, #-16]
    words.push(0x9140_07FF); // add sp, sp, #4096
    words.push(0xAA0B_03E0); // mov x0, x11
    match abi {
        Arm64Abi::Macos { .. } => {
            emit_mov_imm64(words, 16, 6);
            words.push(0xD400_1001);
        }
        Arm64Abi::Linux => {
            emit_mov_imm64(words, 8, 57);
            words.push(0xD400_0001);
        }
    }
    words.push(0xAA0C_03E9); // mov x9, x12
}

fn emit_arm64_write_arena_to_fd(words: &mut Vec<u32>, abi: Arm64Abi, is_u32: bool) {
    // x11 = fd, x13 = src arena data[0] ptr -> returns total bytes written in x9
    words.push(0xD140_07FF); // sub sp, sp, #4096
    words.push(0xF85F_01AE); // ldur x14, [x13, #-16] (src.len)
    emit_mov_imm64(words, 12, 0); // cursor = 0
    let wr_loop = words.len();
    words.push(0xCB0C_01CF); // sub x15, x14, x12
    words.push(0xF100_01FF); // cmp x15, #0
    let ble_done = words.len();
    words.push(0x5400_000D); // b.le wr_done
    emit_mov_imm64(words, 9, if is_u32 { 1024 } else { 4096 });
    words.push(0xEB09_01FF); // cmp x15, x9
    words.push(0x9A89_B1EF); // csel x15, x15, x9, lt
    words.push(0x9100_03EA); // mov x10, sp
    emit_mov_imm64(words, 17, 0); // j = 0
    let pk_hdr = words.len();
    words.push(0xEB0F_023F); // cmp x17, x15
    let bge_pk = words.len();
    words.push(0x5400_000A); // b.ge pk_end
    words.push(0x8B11_0189); // add x9, x12, x17
    words.push(0xF869_79A9); // ldr x9, [x13, x9, lsl #3]
    if is_u32 {
        words.push(0xB831_7949); // str w9, [x10, x17, lsl #2]
    } else {
        words.push(0x3831_6949); // strb w9, [x10, x17]
    }
    words.push(enc_add_imm(17, 17, 1));
    let back_pk = (pk_hdr as i64) - (words.len() as i64);
    words.push(0x1400_0000 | ((back_pk as u32) & 0x03FF_FFFF));
    let pk_end = words.len();
    words[bge_pk] = 0x5400_000A | ((((pk_end - bge_pk) as u32) & 0x7FFFF) << 5);
    words.push(0xAA0B_03E0); // mov x0, x11
    words.push(0x9100_03E1); // mov x1, sp
    if is_u32 {
        words.push(0xD37E_F5E2); // lsl x2, x15, #2
    } else {
        words.push(0xAA0F_03E2); // mov x2, x15
    }
    match abi {
        Arm64Abi::Macos { .. } => {
            emit_mov_imm64(words, 16, 4); // SYS_write
            words.push(0xD400_1001);
        }
        Arm64Abi::Linux => {
            emit_mov_imm64(words, 8, 64); // SYS_write
            words.push(0xD400_0001);
        }
    }
    words.push(0x8B0F_018C); // add x12, x12, x15
    let back_wr = (wr_loop as i64) - (words.len() as i64);
    words.push(0x1400_0000 | ((back_wr as u32) & 0x03FF_FFFF));
    let wr_done = words.len();
    words[ble_done] = 0x5400_000D | ((((wr_done - ble_done) as u32) & 0x7FFFF) << 5);
    words.push(0x9140_07FF); // add sp, sp, #4096
    words.push(0xAA0B_03E0); // mov x0, x11
    match abi {
        Arm64Abi::Macos { .. } => {
            emit_mov_imm64(words, 16, 6);
            words.push(0xD400_1001);
        }
        Arm64Abi::Linux => {
            emit_mov_imm64(words, 8, 57);
            words.push(0xD400_0001);
        }
    }
    if is_u32 {
        words.push(0xD37E_F589); // lsl x9, x12, #2
    } else {
        words.push(0xAA0C_03E9); // mov x9, x12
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
        emit_mov_imm64(words, 16, u64::from(byte_off));
        words.push(0xF830_6BA0 | u32::from(reg & 0x1F)); // str xR, [x29, x16]
    }
}

fn emit_ldr_fp(words: &mut Vec<u32>, reg: u8, byte_off: u32) {
    if byte_off / 8 < 4096 {
        words.push(enc_ldr_x(reg, byte_off));
    } else {
        emit_mov_imm64(words, 16, u64::from(byte_off));
        words.push(0xF870_6BA0 | u32::from(reg & 0x1F)); // ldr xR, [x29, x16]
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
