//! IR-Level Reverse-Mode Automatic Differentiation on pure single-block `ApsisIR` functions.
//!
//! Synthesizes `@grad_<name>` directly inside `ApsisIR` by cloning the forward primal tape
//! and appending reverse-topological adjoint accumulation (`dL/dp0`) with zero mutable `.grad` state.

use std::collections::BTreeMap;
use crate::ir::*;

pub fn synthesize_grad_fn(primal: &IrFunction) -> Option<IrFunction> {
    if primal.blocks.is_empty() || primal.params.is_empty() {
        return None;
    }
    if primal.blocks.len() > 1 {
        return synthesize_cfg_grad_fn(primal);
    }

    let mut out = primal.clone();
    out.name = format!("grad_{}", primal.name);
    out.ret_ty = IrType::F64;

    // Remove the trailing `Ret` instruction from entry block so we can append the backward pass
    let orig_insts = out.blocks[0].insts.clone();
    let mut ret_val: Option<ValueId> = None;
    out.blocks[0].insts.clear();
    for &vid in &orig_insts {
        if out.ops[vid as usize].opcode == OpCode::Ret {
            ret_val = Some(out.ops[vid as usize].a);
        } else {
            out.blocks[0].insts.push(vid);
        }
    }
    let loss_id = ret_val?;

    let zero_id = emit_f64(&mut out, 0.0);
    let one_id = emit_f64(&mut out, 1.0);

    let mut adj: BTreeMap<ValueId, ValueId> = BTreeMap::new();
    let mut slot_adj: BTreeMap<u32, ValueId> = BTreeMap::new();
    adj.insert(loss_id, one_id);

    // Reverse-mode sweep over forward instructions
    let forward_ids = out.blocks[0].insts.clone();
    for &vid in forward_ids.iter().rev() {
        let op = out.ops[vid as usize];

        if op.opcode == OpCode::Move && op.flags == 0 {
            // `mov slot[a] <- %b`: propagate slot adjoint into `%b`
            if let Some(&da) = slot_adj.get(&op.a) {
                accum(&mut out, &mut adj, op.b, da, zero_id);
            }
            continue;
        }
        if op.opcode == OpCode::Move && op.flags == 1 {
            // `v = read slot[a]`: propagate `adj[vid]` into `slot_adj[a]`
            if let Some(&dv) = adj.get(&vid) {
                let prev = slot_adj.get(&op.a).copied().unwrap_or(zero_id);
                let sum = if prev == zero_id {
                    dv
                } else {
                    emit_bin(&mut out, OpCode::Add, prev, dv)
                };
                slot_adj.insert(op.a, sum);
            }
            continue;
        }

        let Some(&dy) = adj.get(&vid) else {
            continue;
        };

        match op.opcode {
            OpCode::Add => {
                accum(&mut out, &mut adj, op.a, dy, zero_id);
                accum(&mut out, &mut adj, op.b, dy, zero_id);
            }
            OpCode::Sub => {
                accum(&mut out, &mut adj, op.a, dy, zero_id);
                let neg_dy = emit_un(&mut out, OpCode::Neg, dy);
                accum(&mut out, &mut adj, op.b, neg_dy, zero_id);
            }
            OpCode::Neg => {
                let neg_dy = emit_un(&mut out, OpCode::Neg, dy);
                accum(&mut out, &mut adj, op.a, neg_dy, zero_id);
            }
            OpCode::Mul => {
                // d(a * b) = dy * b da + dy * a db
                let da = emit_bin(&mut out, OpCode::Mul, dy, op.b);
                let db = emit_bin(&mut out, OpCode::Mul, dy, op.a);
                accum(&mut out, &mut adj, op.a, da, zero_id);
                accum(&mut out, &mut adj, op.b, db, zero_id);
            }
            OpCode::Div => {
                // d(a / b) = (dy / b) da - (dy * a / (b * b)) db
                let da = emit_bin(&mut out, OpCode::Div, dy, op.b);
                let num = emit_bin(&mut out, OpCode::Mul, dy, op.a);
                let denom = emit_bin(&mut out, OpCode::Mul, op.b, op.b);
                let frac = emit_bin(&mut out, OpCode::Div, num, denom);
                let db = emit_un(&mut out, OpCode::Neg, frac);
                accum(&mut out, &mut adj, op.a, da, zero_id);
                accum(&mut out, &mut adj, op.b, db, zero_id);
            }
            _ => {}
        }
    }

    // Find Param #0 instruction and return its accumulated gradient
    let param0_vid = forward_ids
        .iter()
        .copied()
        .find(|&vid| out.ops[vid as usize].opcode == OpCode::Param && out.ops[vid as usize].a == 0)?;
    let d_param0 = adj.get(&param0_vid).copied().unwrap_or(zero_id);
    let ret_id = out.ops.len() as ValueId;
    out.ops.push(IrOp {
        opcode: OpCode::Ret,
        ty: IrType::F64,
        flags: 0,
        a: d_param0,
        b: 0,
    });
    out.blocks[0].insts.push(ret_id);

    Some(out)
}

fn emit_f64(func: &mut IrFunction, val: f64) -> ValueId {
    let idx = func.float_pool.len() as u32;
    func.float_pool.push(val);
    let id = func.ops.len() as ValueId;
    func.ops.push(IrOp {
        opcode: OpCode::ConstFloat,
        ty: IrType::F64,
        flags: 0,
        a: idx,
        b: 0,
    });
    func.blocks[0].insts.push(id);
    id
}

fn emit_un(func: &mut IrFunction, opcode: OpCode, a: ValueId) -> ValueId {
    let id = func.ops.len() as ValueId;
    func.ops.push(IrOp {
        opcode,
        ty: IrType::F64,
        flags: 0,
        a,
        b: 0,
    });
    func.blocks[0].insts.push(id);
    id
}

fn emit_bin(func: &mut IrFunction, opcode: OpCode, a: ValueId, b: ValueId) -> ValueId {
    let id = func.ops.len() as ValueId;
    func.ops.push(IrOp {
        opcode,
        ty: IrType::F64,
        flags: 0,
        a,
        b,
    });
    func.blocks[0].insts.push(id);
    id
}

fn accum(
    func: &mut IrFunction,
    adj: &mut BTreeMap<ValueId, ValueId>,
    target: ValueId,
    delta: ValueId,
    zero_id: ValueId,
) {
    let prev = adj.get(&target).copied().unwrap_or(zero_id);
    let next = if prev == zero_id {
        delta
    } else {
        emit_bin(func, OpCode::Add, prev, delta)
    };
    adj.insert(target, next);
}

/// Differentiates multi-block scalar `f64` functions (supporting `if/else`, `while` loops,
/// early returns, and mutable slots) via zero-tape tangent/dual-number propagation (`d(out)/dp0`).
fn synthesize_cfg_grad_fn(primal: &IrFunction) -> Option<IrFunction> {
    let mut out = primal.clone();
    out.name = format!("grad_{}", primal.name);
    out.ret_ty = IrType::F64;

    let orig_num_locals = out.num_locals;
    // Allocate a shadow derivative slot `s + orig_num_locals` for every mutable local slot `s`,
    // plus a shadow derivative slot for every original SSA value so cross-block tangents work.
    let orig_num_ops = out.ops.len() as u32;
    let val_dslot_base = orig_num_locals * 2;
    out.num_locals = val_dslot_base + orig_num_ops;

    let emit_op = |func: &mut IrFunction, bb: usize, op: IrOp| -> ValueId {
        let id = func.ops.len() as ValueId;
        func.ops.push(op);
        func.blocks[bb].insts.push(id);
        id
    };
    let emit_f64_bb = |func: &mut IrFunction, bb: usize, val: f64| -> ValueId {
        let idx = func.float_pool.len() as u32;
        func.float_pool.push(val);
        emit_op(
            func,
            bb,
            IrOp {
                opcode: OpCode::ConstFloat,
                ty: IrType::F64,
                flags: 0,
                a: idx,
                b: 0,
            },
        )
    };
    let emit_store = |func: &mut IrFunction, bb: usize, slot: u32, val: ValueId| -> ValueId {
        emit_op(
            func,
            bb,
            IrOp {
                opcode: OpCode::Move,
                ty: IrType::F64,
                flags: 0,
                a: slot,
                b: val,
            },
        )
    };
    let emit_load = |func: &mut IrFunction, bb: usize, slot: u32| -> ValueId {
        emit_op(
            func,
            bb,
            IrOp {
                opcode: OpCode::Move,
                ty: IrType::F64,
                flags: 1,
                a: slot,
                b: 0,
            },
        )
    };
    let emit_bin_bb =
        |func: &mut IrFunction, bb: usize, opcode: OpCode, a: ValueId, b: ValueId| -> ValueId {
            emit_op(
                func,
                bb,
                IrOp {
                    opcode,
                    ty: IrType::F64,
                    flags: 0,
                    a,
                    b,
                },
            )
        };

    let orig_blocks: Vec<Vec<ValueId>> = out.blocks.iter().map(|b| b.insts.clone()).collect();
    for b in &mut out.blocks {
        b.insts.clear();
    }

    // Initialize shadow derivative slots to 0.0 at entry.
    let zero0 = emit_f64_bb(&mut out, 0, 0.0);
    for s in 0..orig_num_locals {
        emit_store(&mut out, 0, orig_num_locals + s, zero0);
    }

    for (bi, insts) in orig_blocks.iter().enumerate() {
        let mut local_d: BTreeMap<ValueId, ValueId> = BTreeMap::new();

        let get_d = |func: &mut IrFunction,
                     local_d: &BTreeMap<ValueId, ValueId>,
                     v: ValueId|
         -> ValueId {
            if let Some(&dv) = local_d.get(&v) {
                dv
            } else if v < orig_num_ops {
                emit_load(func, bi, val_dslot_base + v)
            } else {
                emit_f64_bb(func, bi, 0.0)
            }
        };

        for &vid in insts {
            let op = out.ops[vid as usize];
            match op.opcode {
                OpCode::Ret => {
                    let da = get_d(&mut out, &local_d, op.a);
                    emit_op(
                        &mut out,
                        bi,
                        IrOp {
                            opcode: OpCode::Ret,
                            ty: IrType::F64,
                            flags: 0,
                            a: da,
                            b: 0,
                        },
                    );
                }
                OpCode::RetVoid => {
                    let z = emit_f64_bb(&mut out, bi, 0.0);
                    emit_op(
                        &mut out,
                        bi,
                        IrOp {
                            opcode: OpCode::Ret,
                            ty: IrType::F64,
                            flags: 0,
                            a: z,
                            b: 0,
                        },
                    );
                }
                _ => {
                    // Emit original primal instruction first.
                    out.blocks[bi].insts.push(vid);

                    // Emit tangent propagation for `vid`.
                    let dv: Option<ValueId> = match op.opcode {
                        OpCode::Param => {
                            let seed = if op.a == 0 { 1.0 } else { 0.0 };
                            Some(emit_f64_bb(&mut out, bi, seed))
                        }
                        OpCode::ConstFloat | OpCode::ConstInt | OpCode::ConstBool => {
                            Some(emit_f64_bb(&mut out, bi, 0.0))
                        }
                        OpCode::Move if op.flags == 0 => {
                            let db = get_d(&mut out, &local_d, op.b);
                            emit_store(&mut out, bi, orig_num_locals + op.a, db);
                            Some(db)
                        }
                        OpCode::Move => Some(emit_load(&mut out, bi, orig_num_locals + op.a)),
                        OpCode::Neg if op.ty == IrType::F64 => {
                            let da = get_d(&mut out, &local_d, op.a);
                            Some(emit_op(
                                &mut out,
                                bi,
                                IrOp {
                                    opcode: OpCode::Neg,
                                    ty: IrType::F64,
                                    flags: 0,
                                    a: da,
                                    b: 0,
                                },
                            ))
                        }
                        OpCode::Add if op.ty == IrType::F64 => {
                            let da = get_d(&mut out, &local_d, op.a);
                            let db = get_d(&mut out, &local_d, op.b);
                            Some(emit_bin_bb(&mut out, bi, OpCode::Add, da, db))
                        }
                        OpCode::Sub if op.ty == IrType::F64 => {
                            let da = get_d(&mut out, &local_d, op.a);
                            let db = get_d(&mut out, &local_d, op.b);
                            Some(emit_bin_bb(&mut out, bi, OpCode::Sub, da, db))
                        }
                        OpCode::Mul if op.ty == IrType::F64 => {
                            let da = get_d(&mut out, &local_d, op.a);
                            let db = get_d(&mut out, &local_d, op.b);
                            let t1 = emit_bin_bb(&mut out, bi, OpCode::Mul, da, op.b);
                            let t2 = emit_bin_bb(&mut out, bi, OpCode::Mul, op.a, db);
                            Some(emit_bin_bb(&mut out, bi, OpCode::Add, t1, t2))
                        }
                        OpCode::Div if op.ty == IrType::F64 => {
                            let da = get_d(&mut out, &local_d, op.a);
                            let db = get_d(&mut out, &local_d, op.b);
                            let t1 = emit_bin_bb(&mut out, bi, OpCode::Mul, da, op.b);
                            let t2 = emit_bin_bb(&mut out, bi, OpCode::Mul, op.a, db);
                            let num = emit_bin_bb(&mut out, bi, OpCode::Sub, t1, t2);
                            let den = emit_bin_bb(&mut out, bi, OpCode::Mul, op.b, op.b);
                            Some(emit_bin_bb(&mut out, bi, OpCode::Div, num, den))
                        }
                        _ => None,
                    };

                    if let Some(dval) = dv {
                        local_d.insert(vid, dval);
                        emit_store(&mut out, bi, val_dslot_base + vid, dval);
                    }
                }
            }
        }
    }

    Some(out)
}
