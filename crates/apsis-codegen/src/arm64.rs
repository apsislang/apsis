//! Native `aarch64` (ARMv8-A 64-bit) machine code generator from `ApsisIR`.
//! Zero LLVM, zero external assembler — encodes 32-bit ARM64 instructions directly.

use std::collections::BTreeMap;
use apsis_ir::{BlockId, IrFunction, IrModule, OpCode, ValueId};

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

pub fn compile_module_arm64(module: &IrModule) -> Result<CompiledArm64, String> {
    let mut words: Vec<u32> = Vec::new();
    let mut fn_word_offsets: BTreeMap<String, usize> = BTreeMap::new();
    let mut call_patches: Vec<CallPatch> = Vec::new();

    for f in &module.functions {
        fn_word_offsets.insert(f.name.clone(), words.len());
        compile_fn_arm64(f, &mut words, &mut call_patches)?;
    }

    // Patch inter-procedural `BL` 26-bit signed word displacements
    for patch in call_patches {
        let Some(&target_word) = fn_word_offsets.get(&patch.target_fn) else {
            return Err(format!("undefined native symbol `{}`", patch.target_fn));
        };
        let delta = (target_word as i64) - (patch.inst_idx as i64);
        let imm26 = (delta as u32) & 0x03FF_FFFF;
        words[patch.inst_idx] = 0x9400_0000 | imm26; // BL #offset
    }

    let mut code = Vec::with_capacity(words.len() * 4);
    for w in words {
        code.extend_from_slice(&w.to_le_bytes());
    }
    let fn_offsets = fn_word_offsets
        .into_iter()
        .map(|(k, w)| (k, w * 4))
        .collect();

    Ok(CompiledArm64 { code, fn_offsets })
}

fn compile_fn_arm64(
    f: &IrFunction,
    words: &mut Vec<u32>,
    call_patches: &mut Vec<CallPatch>,
) -> Result<(), String> {
    // Stack frame layout (16-byte aligned):
    // [sp + 0..16]  = saved x29 (fp), x30 (lr)
    // [sp + 16 + i*8] = slots (0..num_locals) followed by SSA values (0..ops.len())
    let total_qwords = 2 + (f.num_locals as usize) + f.ops.len();
    let frame_bytes = total_qwords.div_ceil(2) * 16;
    if frame_bytes >= 4096 {
        return Err(format!("function `{}` stack frame exceeds 4095B Stage-0 immediate limit", f.name));
    }

    let slot_off = |s: u32| -> u32 { 16 + s * 8 };
    let val_off = |v: ValueId| -> u32 { 16 + (f.num_locals + v) * 8 };

    // Prologue:
    // sub sp, sp, #frame_bytes
    // stp x29, x30, [sp, #0]
    // mov x29, sp
    words.push(enc_sub_sp(frame_bytes as u32));
    words.push(0xA900_7BFD); // stp x29, x30, [sp]
    words.push(0x9100_03FD); // mov x29, sp

    // Spill incoming register parameters x0..x7 into their Param SSA stack locations
    for &vid in &f.blocks[0].insts {
        let op = f.ops[vid as usize];
        if op.opcode == OpCode::Param && op.a < 8 {
            words.push(enc_str_x(op.a as u8, val_off(vid)));
        }
    }

    let mut bb_word_starts: BTreeMap<BlockId, usize> = BTreeMap::new();
    let mut br_patches: Vec<BranchPatch> = Vec::new();

    for bb in &f.blocks {
        bb_word_starts.insert(bb.id, words.len());
        for &vid in &bb.insts {
            let op = f.ops[vid as usize];
            match op.opcode {
                OpCode::Nop | OpCode::Param => {}
                OpCode::ConstInt => {
                    emit_mov_imm64(words, 9, f.int_pool[op.a as usize] as u64);
                    words.push(enc_str_x(9, val_off(vid)));
                }
                OpCode::ConstBool => {
                    emit_mov_imm64(words, 9, u64::from(op.a != 0));
                    words.push(enc_str_x(9, val_off(vid)));
                }
                OpCode::ConstFloat => {
                    let bits = f.float_pool[op.a as usize].to_bits();
                    emit_mov_imm64(words, 9, bits);
                    words.push(enc_str_x(9, val_off(vid)));
                }
                OpCode::Move => {
                    if op.flags == 0 {
                        words.push(enc_ldr_x(9, val_off(op.b)));
                        words.push(enc_str_x(9, slot_off(op.a)));
                        words.push(enc_str_x(9, val_off(vid)));
                    } else {
                        words.push(enc_ldr_x(9, slot_off(op.a)));
                        words.push(enc_str_x(9, val_off(vid)));
                    }
                }
                OpCode::Neg => {
                    words.push(enc_ldr_x(9, val_off(op.a)));
                    if op.ty == apsis_ir::IrType::F64 {
                        words.push(0x9E67_0129); // fmov d9, x9
                        words.push(0x1E61_4129); // fneg d9, d9
                        words.push(0x9E66_0129); // fmov x9, d9
                    } else {
                        words.push(0xCB09_03E9); // neg x9, x9
                    }
                    words.push(enc_str_x(9, val_off(vid)));
                }
                OpCode::Not => {
                    words.push(enc_ldr_x(9, val_off(op.a)));
                    words.push(0xEB1F_013F); // cmp x9, xzr
                    words.push(0x9A9F_17E9); // cset x9, eq
                    words.push(enc_str_x(9, val_off(vid)));
                }
                OpCode::Add | OpCode::Sub | OpCode::Mul | OpCode::Div | OpCode::Rem => {
                    words.push(enc_ldr_x(9, val_off(op.a)));
                    words.push(enc_ldr_x(10, val_off(op.b)));
                    if op.ty == apsis_ir::IrType::F64 {
                        words.push(0x9E67_0129); // fmov d9, x9
                        words.push(0x9E67_014A); // fmov d10, x10
                        match op.opcode {
                            OpCode::Add => words.push(0x1E6A_2929), // fadd d9, d9, d10
                            OpCode::Sub => words.push(0x1E6A_3929), // fsub d9, d9, d10
                            OpCode::Mul => words.push(0x1E6A_0929), // fmul d9, d9, d10
                            OpCode::Div => words.push(0x1E6A_1929), // fdiv d9, d9, d10
                            _ => {}
                        }
                        words.push(0x9E66_0129); // fmov x9, d9
                    } else {
                        match op.opcode {
                            OpCode::Add => words.push(0x8B0A_0129), // add x9, x9, x10
                            OpCode::Sub => words.push(0xCB0A_0129), // sub x9, x9, x10
                            OpCode::Mul => words.push(0x9B0A_7D29), // mul x9, x9, x10
                            OpCode::Div => words.push(0x9ACA_0D29), // sdiv x9, x9, x10
                            OpCode::Rem => {
                                words.push(0x9ACA_0D2B); // sdiv x11, x9, x10
                                words.push(0x9B0A_A569); // msub x9, x11, x10, x9
                            }
                            _ => unreachable!(),
                        }
                    }
                    words.push(enc_str_x(9, val_off(vid)));
                }
                OpCode::Eq | OpCode::NotEq | OpCode::Lt | OpCode::LtEq | OpCode::Gt | OpCode::GtEq
                | OpCode::And | OpCode::Or => {
                    words.push(enc_ldr_x(9, val_off(op.a)));
                    words.push(enc_ldr_x(10, val_off(op.b)));
                    match op.opcode {
                        OpCode::And => words.push(0x8A0A_0129), // and x9, x9, x10
                        OpCode::Or => words.push(0xAA0A_0129),  // orr x9, x9, x10
                        _ => {
                            words.push(0xEB0A_013F); // cmp x9, x10 (subs xzr, x9, x10)
                            // ARM64 CSINC `cset x9, cond` encodes `invert(cond)` in bits 15..12:
                            let inv_cond: u32 = match op.opcode {
                                OpCode::Eq => 0x1,    // invert(EQ=0) = NE(1)
                                OpCode::NotEq => 0x0, // invert(NE=1) = EQ(0)
                                OpCode::Lt => 0xA,    // invert(LT=B) = GE(A)
                                OpCode::GtEq => 0xB,  // invert(GE=A) = LT(B)
                                OpCode::Gt => 0xD,    // invert(GT=C) = LE(D)
                                OpCode::LtEq => 0xC,  // invert(LE=D) = GT(C)
                                _ => 0x1,
                            };
                            words.push(0x9A9F_07E9 | (inv_cond << 12));
                        }
                    }
                    words.push(enc_str_x(9, val_off(vid)));
                }
                OpCode::ClaimWrap => {
                    words.push(enc_ldr_x(9, val_off(op.a)));
                    words.push(enc_str_x(9, val_off(vid)));
                }
                OpCode::VerifyOr => {
                    let v = &f.verifies[op.a as usize];
                    words.push(enc_ldr_x(9, val_off(v.claim)));
                    words.push(enc_str_x(9, val_off(vid)));
                }
                OpCode::Call => {
                    let c = &f.calls[op.a as usize];
                    if c.callee == "f64_to_i64" && c.args.len() == 1 {
                        words.push(enc_ldr_x(9, val_off(c.args[0])));
                        words.push(0x9E67_0129); // fmov d9, x9
                        words.push(0x9E78_0129); // fcvtzs x9, d9
                        words.push(enc_str_x(9, val_off(vid)));
                    } else {
                        for (i, &arg_vid) in c.args.iter().take(8).enumerate() {
                            words.push(enc_ldr_x(i as u8, val_off(arg_vid)));
                        }
                        let call_idx = words.len();
                        words.push(0x9400_0000); // patched BL
                        call_patches.push(CallPatch {
                            inst_idx: call_idx,
                            target_fn: c.callee.clone(),
                        });
                        words.push(enc_str_x(0, val_off(vid)));
                    }
                }
                OpCode::Jump => {
                    let idx = words.len();
                    words.push(0x1400_0000); // B #imm26
                    br_patches.push(BranchPatch {
                        inst_idx: idx,
                        target_bb: op.a,
                        is_cbz_x9: false,
                    });
                }
                OpCode::BranchIf => {
                    let br = &f.branches[op.a as usize];
                    words.push(enc_ldr_x(9, val_off(br.cond)));
                    let cbz_idx = words.len();
                    words.push(0xB400_0009); // CBZ x9, else_bb
                    br_patches.push(BranchPatch {
                        inst_idx: cbz_idx,
                        target_bb: br.else_bb,
                        is_cbz_x9: true,
                    });
                    let b_idx = words.len();
                    words.push(0x1400_0000); // B then_bb
                    br_patches.push(BranchPatch {
                        inst_idx: b_idx,
                        target_bb: br.then_bb,
                        is_cbz_x9: false,
                    });
                }
                OpCode::Ret => {
                    words.push(enc_ldr_x(0, val_off(op.a)));
                    emit_epilogue(words, frame_bytes as u32);
                }
                OpCode::RetVoid => {
                    emit_mov_imm64(words, 0, 0);
                    emit_epilogue(words, frame_bytes as u32);
                }
                _ => {
                    emit_mov_imm64(words, 9, 0);
                    words.push(enc_str_x(9, val_off(vid)));
                }
            }
        }
    }

    // Patch intra-procedural basic-block branches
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

fn emit_epilogue(words: &mut Vec<u32>, frame_bytes: u32) {
    words.push(0xA940_7BFD); // ldp x29, x30, [sp]
    words.push(enc_add_sp(frame_bytes));
    words.push(0xD65F_03C0); // ret
}

fn enc_sub_sp(imm12: u32) -> u32 {
    0xD100_03FF | ((imm12 & 0xFFF) << 10)
}

fn enc_add_sp(imm12: u32) -> u32 {
    0x9100_03FF | ((imm12 & 0xFFF) << 10)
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
    words.push(0xD280_0000 | (hw0 << 5) | r); // movz xR, #hw0
    for shift in [1u32, 2, 3] {
        let hw = ((val >> (shift * 16)) & 0xFFFF) as u32;
        if hw != 0 {
            words.push(0xF280_0000 | (shift << 21) | (hw << 5) | r); // movk xR, #hw, lsl #(shift*16)
        }
    }
}
