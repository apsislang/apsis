//! Multi-pass `ApsisIR` Optimizer: Constant Folding, Algebraic `@rewrite` Identities & DCE.
//!
//! Operates directly over flat 16-byte `IrOp` arrays in-place, shrinking synthesized
//! `@grad_*` reverse-mode autodiff kernels (`1.0 * x -> x`, `0.0 + x -> x`) before codegen.

use std::collections::{BTreeMap, BTreeSet};
use crate::ir::*;

#[derive(Debug, Clone, Copy, Default)]
pub struct OptStats {
    pub folded_constants: usize,
    pub algebraic_rewrites: usize,
    pub cse_eliminated: usize,
    pub folded_branches: usize,
    pub eliminated_dead_ops: usize,
}

pub fn optimize_module(module: &mut IrModule) -> OptStats {
    let mut total = OptStats::default();
    for f in &mut module.functions {
        let s = optimize_fn(f);
        total.folded_constants += s.folded_constants;
        total.algebraic_rewrites += s.algebraic_rewrites;
        total.cse_eliminated += s.cse_eliminated;
        total.folded_branches += s.folded_branches;
        total.eliminated_dead_ops += s.eliminated_dead_ops;
    }
    total
}

pub fn optimize_fn(f: &mut IrFunction) -> OptStats {
    let mut stats = OptStats::default();

    // Pass 1 & 2: Constant folding + algebraic identities (`x + 0`, `x * 1`, `x * 0`, `x / 1`)
    // Only fold pure single-block or intra-block SSA expressions cleanly via alias forwarding
    let mut alias_of: Vec<ValueId> = (0..f.ops.len() as ValueId).collect();
    let resolve = |mut v: ValueId, map: &[ValueId]| -> ValueId {
        while (v as usize) < map.len() && map[v as usize] != v {
            v = map[v as usize];
        }
        v
    };

    for vid in 0..f.ops.len() {
        let mut op = f.ops[vid];
        match op.opcode {
            OpCode::Neg | OpCode::Not | OpCode::ClaimWrap | OpCode::FieldGet | OpCode::VariantTagEq | OpCode::Ret => {
                op.a = resolve(op.a, &alias_of);
            }
            OpCode::Move if op.flags == 0 => {
                op.b = resolve(op.b, &alias_of);
            }
            OpCode::Add
            | OpCode::Sub
            | OpCode::Mul
            | OpCode::Div
            | OpCode::Rem
            | OpCode::Eq
            | OpCode::NotEq
            | OpCode::Lt
            | OpCode::LtEq
            | OpCode::Gt
            | OpCode::GtEq
            | OpCode::And
            | OpCode::Or
            | OpCode::BitAnd
            | OpCode::BitOr
            | OpCode::BitXor
            | OpCode::Shl
            | OpCode::Shr
            | OpCode::ArrayGet => {
                op.a = resolve(op.a, &alias_of);
                op.b = resolve(op.b, &alias_of);
            }
            OpCode::Call | OpCode::EffectCall => {
                let cidx = op.a as usize;
                for arg in &mut f.calls[cidx].args {
                    *arg = resolve(*arg, &alias_of);
                }
            }
            OpCode::BranchIf => {
                let bidx = op.a as usize;
                f.branches[bidx].cond = resolve(f.branches[bidx].cond, &alias_of);
            }
            OpCode::VerifyOr => {
                let v = &mut f.verifies[op.a as usize];
                v.claim = resolve(v.claim, &alias_of);
                for c in &mut v.captures {
                    *c = resolve(*c, &alias_of);
                }
                v.fallback = resolve(v.fallback, &alias_of);
            }
            OpCode::PushHandler => {
                for arm in &mut f.handlers[op.a as usize].arms {
                    for c in &mut arm.captures {
                        *c = resolve(*c, &alias_of);
                    }
                }
            }
            OpCode::StructInit => {
                for (_, fv) in &mut f.structs[op.a as usize].fields {
                    *fv = resolve(*fv, &alias_of);
                }
            }
            OpCode::ArrayLit => {
                for ev in &mut f.arrays[op.a as usize] {
                    *ev = resolve(*ev, &alias_of);
                }
            }
            _ => {}
        }
        f.ops[vid] = op;

        // Try float constant folding & identities
        if op.ty == IrType::F64 {
            let ca = const_f64_of(f, op.a);
            let cb = const_f64_of(f, op.b);
            if let (Some(va), Some(vb)) = (ca, cb) {
                let folded = match op.opcode {
                    OpCode::Add => Some(va + vb),
                    OpCode::Sub => Some(va - vb),
                    OpCode::Mul => Some(va * vb),
                    OpCode::Div if vb.abs() > 1e-15 => Some(va / vb),
                    _ => None,
                };
                if let Some(res) = folded {
                    let pidx = f.float_pool.len() as u32;
                    f.float_pool.push(res);
                    f.ops[vid] = IrOp {
                        opcode: OpCode::ConstFloat,
                        ty: IrType::F64,
                        flags: 0,
                        a: pidx,
                        b: 0,
                    };
                    stats.folded_constants += 1;
                    continue;
                }
            }

            // Algebraic identities: `x + 0.0 -> x`, `1.0 * x -> x`, `0.0 * x -> 0.0`
            match op.opcode {
                OpCode::Add if cb == Some(0.0) => {
                    alias_of[vid] = op.a;
                    stats.algebraic_rewrites += 1;
                }
                OpCode::Add if ca == Some(0.0) => {
                    alias_of[vid] = op.b;
                    stats.algebraic_rewrites += 1;
                }
                OpCode::Sub if cb == Some(0.0) => {
                    alias_of[vid] = op.a;
                    stats.algebraic_rewrites += 1;
                }
                OpCode::Mul if cb == Some(1.0) => {
                    alias_of[vid] = op.a;
                    stats.algebraic_rewrites += 1;
                }
                OpCode::Mul if ca == Some(1.0) => {
                    alias_of[vid] = op.b;
                    stats.algebraic_rewrites += 1;
                }
                OpCode::Div if cb == Some(1.0) => {
                    alias_of[vid] = op.a;
                    stats.algebraic_rewrites += 1;
                }
                OpCode::Mul if ca == Some(0.0) => {
                    alias_of[vid] = op.a;
                    stats.algebraic_rewrites += 1;
                }
                OpCode::Mul if cb == Some(0.0) => {
                    alias_of[vid] = op.b;
                    stats.algebraic_rewrites += 1;
                }
                _ => {}
            }
        } else if op.ty == IrType::I64 {
            let ca = const_i64_of(f, op.a);
            let cb = const_i64_of(f, op.b);
            if let (Some(va), Some(vb)) = (ca, cb) {
                let folded = match op.opcode {
                    OpCode::Add => Some(va.wrapping_add(vb)),
                    OpCode::Sub => Some(va.wrapping_sub(vb)),
                    OpCode::Mul => Some(va.wrapping_mul(vb)),
                    OpCode::Div if vb != 0 && !(va == i64::MIN && vb == -1) => {
                        Some(va.wrapping_div(vb))
                    }
                    OpCode::Rem if vb != 0 && !(va == i64::MIN && vb == -1) => {
                        Some(va.wrapping_rem(vb))
                    }
                    OpCode::BitAnd => Some(((va as u64) & (vb as u64)) as i64),
                    OpCode::BitOr => Some(((va as u64) | (vb as u64)) as i64),
                    OpCode::BitXor => Some(((va as u64) ^ (vb as u64)) as i64),
                    OpCode::Shl => Some(((va as u64) << ((vb as u64) & 63)) as i64),
                    OpCode::Shr => Some(((va as u64) >> ((vb as u64) & 63)) as i64),
                    _ => None,
                };
                if let Some(res) = folded {
                    let pidx = f.int_pool.len() as u32;
                    f.int_pool.push(res);
                    f.ops[vid] = IrOp {
                        opcode: OpCode::ConstInt,
                        ty: IrType::I64,
                        flags: 0,
                        a: pidx,
                        b: 0,
                    };
                    stats.folded_constants += 1;
                }
            } else if op.opcode == OpCode::Mul {
                // Active algebraic `@rewrite` strength reduction: `x * 2 -> x + x`
                if cb == Some(2) {
                    f.ops[vid] = IrOp {
                        opcode: OpCode::Add,
                        ty: op.ty,
                        flags: 0,
                        a: op.a,
                        b: op.a,
                    };
                    stats.algebraic_rewrites += 1;
                } else if ca == Some(2) {
                    f.ops[vid] = IrOp {
                        opcode: OpCode::Add,
                        ty: op.ty,
                        flags: 0,
                        a: op.b,
                        b: op.b,
                    };
                    stats.algebraic_rewrites += 1;
                } else if cb == Some(1) {
                    alias_of[vid] = op.a;
                    stats.algebraic_rewrites += 1;
                } else if ca == Some(1) {
                    alias_of[vid] = op.b;
                    stats.algebraic_rewrites += 1;
                } else if cb == Some(0) || ca == Some(0) {
                    let pidx = f.int_pool.len() as u32;
                    f.int_pool.push(0);
                    f.ops[vid] = IrOp {
                        opcode: OpCode::ConstInt,
                        ty: IrType::I64,
                        flags: 0,
                        a: pidx,
                        b: 0,
                    };
                    stats.algebraic_rewrites += 1;
                }
            } else if op.opcode == OpCode::Add {
                if cb == Some(0) {
                    alias_of[vid] = op.a;
                    stats.algebraic_rewrites += 1;
                } else if ca == Some(0) {
                    alias_of[vid] = op.b;
                    stats.algebraic_rewrites += 1;
                }
            } else if op.opcode == OpCode::Sub {
                if cb == Some(0) {
                    alias_of[vid] = op.a;
                    stats.algebraic_rewrites += 1;
                } else if op.a == op.b {
                    let pidx = f.int_pool.len() as u32;
                    f.int_pool.push(0);
                    f.ops[vid] = IrOp {
                        opcode: OpCode::ConstInt,
                        ty: IrType::I64,
                        flags: 0,
                        a: pidx,
                        b: 0,
                    };
                    stats.algebraic_rewrites += 1;
                }
            } else if op.opcode == OpCode::Div && cb == Some(1) {
                alias_of[vid] = op.a;
                stats.algebraic_rewrites += 1;
            } else if op.opcode == OpCode::BitAnd {
                if cb == Some(0) || ca == Some(0) {
                    let pidx = f.int_pool.len() as u32;
                    f.int_pool.push(0);
                    f.ops[vid] = IrOp {
                        opcode: OpCode::ConstInt,
                        ty: IrType::I64,
                        flags: 0,
                        a: pidx,
                        b: 0,
                    };
                    stats.algebraic_rewrites += 1;
                } else if op.a == op.b {
                    alias_of[vid] = op.a;
                    stats.algebraic_rewrites += 1;
                }
            } else if op.opcode == OpCode::BitOr {
                if cb == Some(0) || op.a == op.b {
                    alias_of[vid] = op.a;
                    stats.algebraic_rewrites += 1;
                } else if ca == Some(0) {
                    alias_of[vid] = op.b;
                    stats.algebraic_rewrites += 1;
                }
            } else if op.opcode == OpCode::BitXor {
                if cb == Some(0) {
                    alias_of[vid] = op.a;
                    stats.algebraic_rewrites += 1;
                } else if ca == Some(0) {
                    alias_of[vid] = op.b;
                    stats.algebraic_rewrites += 1;
                } else if op.a == op.b {
                    let pidx = f.int_pool.len() as u32;
                    f.int_pool.push(0);
                    f.ops[vid] = IrOp {
                        opcode: OpCode::ConstInt,
                        ty: IrType::I64,
                        flags: 0,
                        a: pidx,
                        b: 0,
                    };
                    stats.algebraic_rewrites += 1;
                }
            } else if matches!(op.opcode, OpCode::Shl | OpCode::Shr) && cb == Some(0) {
                alias_of[vid] = op.a;
                stats.algebraic_rewrites += 1;
            }
        }
    }

    // Pass 2b: Intra-block Common Subexpression Elimination (Local Value Numbering)
    let block_insts: Vec<Vec<ValueId>> = f.blocks.iter().map(|b| b.insts.clone()).collect();
    for insts in &block_insts {
        let mut vn: BTreeMap<(u8, u8, ValueId, ValueId), ValueId> = BTreeMap::new();
        for &vid in insts {
            let mut op = f.ops[vid as usize];
            match op.opcode {
                OpCode::Neg
                | OpCode::Not
                | OpCode::ClaimWrap
                | OpCode::FieldGet
                | OpCode::VariantTagEq
                | OpCode::Ret => {
                    op.a = resolve(op.a, &alias_of);
                }
                OpCode::Move if op.flags == 0 => {
                    op.b = resolve(op.b, &alias_of);
                }
                OpCode::Add
                | OpCode::Sub
                | OpCode::Mul
                | OpCode::Div
                | OpCode::Rem
                | OpCode::Eq
                | OpCode::NotEq
                | OpCode::Lt
                | OpCode::LtEq
                | OpCode::Gt
                | OpCode::GtEq
                | OpCode::And
                | OpCode::Or
                | OpCode::BitAnd
                | OpCode::BitOr
                | OpCode::BitXor
                | OpCode::Shl
                | OpCode::Shr
                | OpCode::ArrayGet => {
                    op.a = resolve(op.a, &alias_of);
                    op.b = resolve(op.b, &alias_of);
                }
                OpCode::Call | OpCode::EffectCall => {
                    let cidx = op.a as usize;
                    for arg in &mut f.calls[cidx].args {
                        *arg = resolve(*arg, &alias_of);
                    }
                }
                OpCode::BranchIf => {
                    let bidx = op.a as usize;
                    f.branches[bidx].cond = resolve(f.branches[bidx].cond, &alias_of);
                }
                _ => {}
            }
            f.ops[vid as usize] = op;

            let is_cse_pure = matches!(
                op.opcode,
                OpCode::Add
                    | OpCode::Sub
                    | OpCode::Mul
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
                    | OpCode::Neg
                    | OpCode::Not
            );
            if is_cse_pure && alias_of[vid as usize] == vid {
                let commutative = matches!(
                    op.opcode,
                    OpCode::Add
                        | OpCode::Mul
                        | OpCode::BitAnd
                        | OpCode::BitOr
                        | OpCode::BitXor
                        | OpCode::Eq
                        | OpCode::NotEq
                );
                let (ka, kb) = if commutative && op.a > op.b {
                    (op.b, op.a)
                } else {
                    (op.a, op.b)
                };
                let key = (op.opcode as u8, op.ty as u8, ka, kb);
                if let Some(&prev) = vn.get(&key) {
                    alias_of[vid as usize] = prev;
                    stats.cse_eliminated += 1;
                } else {
                    vn.insert(key, vid);
                }
            }
        }
    }

        // Re-resolve any trailing `Ret` / `Call` / `Move` / `BranchIf` operands after full alias table construction
    for vid in 0..f.ops.len() {
        let mut op = f.ops[vid];
        if op.opcode == OpCode::Ret {
            op.a = resolve(op.a, &alias_of);
        } else if op.opcode == OpCode::Move && op.flags == 0 {
            op.b = resolve(op.b, &alias_of);
        } else if op.opcode == OpCode::Not {
            op.a = resolve(op.a, &alias_of);
            if let Some(bv) = const_bool_of(f, op.a) {
                op = IrOp {
                    opcode: OpCode::ConstBool,
                    ty: IrType::Bool,
                    flags: 0,
                    a: if bv { 0 } else { 1 },
                    b: 0,
                };
                stats.folded_constants += 1;
            }
        } else if matches!(
            op.opcode,
            OpCode::Eq | OpCode::NotEq | OpCode::Lt | OpCode::LtEq | OpCode::Gt | OpCode::GtEq
        ) {
            op.a = resolve(op.a, &alias_of);
            op.b = resolve(op.b, &alias_of);
            let cmp = if let (Some(va), Some(vb)) = (const_i64_of(f, op.a), const_i64_of(f, op.b)) {
                Some(match op.opcode {
                    OpCode::Eq => va == vb,
                    OpCode::NotEq => va != vb,
                    OpCode::Lt => va < vb,
                    OpCode::LtEq => va <= vb,
                    OpCode::Gt => va > vb,
                    OpCode::GtEq => va >= vb,
                    _ => unreachable!(),
                })
            } else if let (Some(va), Some(vb)) = (const_f64_of(f, op.a), const_f64_of(f, op.b)) {
                Some(match op.opcode {
                    OpCode::Eq => va == vb,
                    OpCode::NotEq => va != vb,
                    OpCode::Lt => va < vb,
                    OpCode::LtEq => va <= vb,
                    OpCode::Gt => va > vb,
                    OpCode::GtEq => va >= vb,
                    _ => unreachable!(),
                })
            } else {
                None
            };
            if let Some(res) = cmp {
                op = IrOp {
                    opcode: OpCode::ConstBool,
                    ty: IrType::Bool,
                    flags: 0,
                    a: u32::from(res),
                    b: 0,
                };
                stats.folded_constants += 1;
            }
        } else if matches!(op.opcode, OpCode::And | OpCode::Or) {
            op.a = resolve(op.a, &alias_of);
            op.b = resolve(op.b, &alias_of);
            if let (Some(va), Some(vb)) = (const_bool_of(f, op.a), const_bool_of(f, op.b)) {
                let res = if op.opcode == OpCode::And {
                    va && vb
                } else {
                    va || vb
                };
                op = IrOp {
                    opcode: OpCode::ConstBool,
                    ty: IrType::Bool,
                    flags: 0,
                    a: u32::from(res),
                    b: 0,
                };
                stats.folded_constants += 1;
            }
        } else if op.opcode == OpCode::BranchIf {
            let bidx = op.a as usize;
            let cond = resolve(f.branches[bidx].cond, &alias_of);
            f.branches[bidx].cond = cond;
            if let Some(cv) = const_bool_of(f, cond) {
                let target_bb = if cv {
                    f.branches[bidx].then_bb
                } else {
                    f.branches[bidx].else_bb
                };
                op = IrOp {
                    opcode: OpCode::Jump,
                    ty: IrType::Void,
                    flags: 0,
                    a: target_bb,
                    b: 0,
                };
                stats.folded_branches += 1;
            }
        }
        f.ops[vid] = op;
    }

    // Pass 3: CFG reachability + Dead-Instruction Elimination (DCE) on pure side-effect-free `ValueId`s
    let mut reachable_bbs: BTreeSet<usize> = BTreeSet::new();
    if !f.blocks.is_empty() {
        let mut bb_queue = vec![0usize];
        reachable_bbs.insert(0);
        while let Some(bi) = bb_queue.pop() {
            if let Some(bb) = f.blocks.get(bi) {
                for &vid in &bb.insts {
                    let op = f.ops[vid as usize];
                    match op.opcode {
                        OpCode::Jump => {
                            let dst = op.a as usize;
                            if dst < f.blocks.len() && reachable_bbs.insert(dst) {
                                bb_queue.push(dst);
                            }
                        }
                        OpCode::BranchIf => {
                            let br = &f.branches[op.a as usize];
                            for dst in [br.then_bb as usize, br.else_bb as usize] {
                                if dst < f.blocks.len() && reachable_bbs.insert(dst) {
                                    bb_queue.push(dst);
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    let mut live: BTreeSet<ValueId> = BTreeSet::new();
    let mut worklist: Vec<ValueId> = Vec::new();

    // Seed roots: terminators, calls, slot writes, parameters in reachable blocks
    // (For unreachable blocks, keep only their terminator so all CFG blocks remain well-formed for GPU/CPU emitters.)
    for (bi, bb) in f.blocks.iter().enumerate() {
        let is_reachable = reachable_bbs.contains(&bi);
        for &vid in &bb.insts {
            let op = f.ops[vid as usize];
            let is_root = if is_reachable {
                matches!(
                    op.opcode,
                    OpCode::Param
                        | OpCode::Move
                        | OpCode::Call
                        | OpCode::EffectCall
                        | OpCode::PushHandler
                        | OpCode::PopHandler
                        | OpCode::Jump
                        | OpCode::BranchIf
                        | OpCode::Ret
                        | OpCode::RetVoid
                )
            } else {
                matches!(op.opcode, OpCode::Jump | OpCode::Ret | OpCode::RetVoid)
            };
            if is_root && live.insert(vid) {
                worklist.push(vid);
            }
        }
    }

    while let Some(vid) = worklist.pop() {
        let op = f.ops[vid as usize];
        let mut mark = |dep: ValueId| {
            if (dep as usize) < f.ops.len() && live.insert(dep) {
                worklist.push(dep);
            }
        };
        match op.opcode {
            OpCode::Move if op.flags == 0 => mark(op.b),
            OpCode::Neg | OpCode::Not | OpCode::ClaimWrap | OpCode::FieldGet | OpCode::VariantTagEq | OpCode::Ret => {
                mark(op.a);
            }
            OpCode::Add
            | OpCode::Sub
            | OpCode::Mul
            | OpCode::Div
            | OpCode::Rem
            | OpCode::Eq
            | OpCode::NotEq
            | OpCode::Lt
            | OpCode::LtEq
            | OpCode::Gt
            | OpCode::GtEq
            | OpCode::And
            | OpCode::Or
            | OpCode::BitAnd
            | OpCode::BitOr
            | OpCode::BitXor
            | OpCode::Shl
            | OpCode::Shr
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
                for &c in &v.captures {
                    mark(c);
                }
                mark(v.fallback);
            }
            OpCode::PushHandler => {
                for arm in &f.handlers[op.a as usize].arms {
                    for &c in &arm.captures {
                        mark(c);
                    }
                }
            }
            OpCode::StructInit => {
                for (_, fv) in &f.structs[op.a as usize].fields {
                    mark(*fv);
                }
            }
            OpCode::ArrayLit => {
                for &ev in &f.arrays[op.a as usize] {
                    mark(ev);
                }
            }
            _ => {}
        }
    }

    for bb in &mut f.blocks {
        let before = bb.insts.len();
        bb.insts.retain(|vid| live.contains(vid));
        stats.eliminated_dead_ops += before - bb.insts.len();
    }

    stats
}

fn const_f64_of(f: &IrFunction, vid: ValueId) -> Option<f64> {
    let op = *f.ops.get(vid as usize)?;
    if op.opcode == OpCode::ConstFloat {
        f.float_pool.get(op.a as usize).copied()
    } else {
        None
    }
}

fn const_i64_of(f: &IrFunction, vid: ValueId) -> Option<i64> {
    let op = *f.ops.get(vid as usize)?;
    if op.opcode == OpCode::ConstInt {
        f.int_pool.get(op.a as usize).copied()
    } else {
        None
    }
}

fn const_bool_of(f: &IrFunction, vid: ValueId) -> Option<bool> {
    let op = *f.ops.get(vid as usize)?;
    if op.opcode == OpCode::ConstBool {
        Some(op.a != 0)
    } else {
        None
    }
}
