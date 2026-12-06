//! IR-Level Reverse-Mode Automatic Differentiation on pure single-block `ApsisIR` functions.
//!
//! Synthesizes `@grad_<name>` directly inside `ApsisIR` by cloning the forward primal tape
//! and appending reverse-topological adjoint accumulation (`dL/dp0`) with zero mutable `.grad` state.

use std::collections::BTreeMap;
use crate::ir::*;

pub fn synthesize_grad_fn(primal: &IrFunction) -> Option<IrFunction> {
    if primal.blocks.len() != 1 || primal.params.is_empty() {
        return None;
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
