//! Linear-Scan Register Allocator (Poletto & Sarkar) for `ApsisIR` native backends.
//!
//! Computes live intervals `[def_pos, last_use_pos]` for scalar SSA `ValueId`s (extending
//! intervals across loop back-edges so loop-carried values stay live across the entire loop)
//! and assigns non-overlapping intervals to callee-saved hardware registers.

use std::collections::{BTreeMap, BTreeSet};
use apsis_ir::{IrFunction, OpCode, ValueId};

#[derive(Debug, Clone, Default)]
pub struct RegAllocPlan {
    /// SSA `ValueId` -> physical hardware register number (e.g. ARM64 `19..=26`).
    pub value_regs: BTreeMap<ValueId, u8>,
    /// Sorted list of callee-saved registers actually used by this function.
    pub used_regs: Vec<u8>,
    /// Number of SSA values that spilled to stack slots.
    pub spilled: usize,
}

impl RegAllocPlan {
    pub fn reg_of(&self, vid: ValueId) -> Option<u8> {
        self.value_regs.get(&vid).copied()
    }
}

#[derive(Debug, Clone, Copy)]
struct LiveInterval {
    vid: ValueId,
    start: usize,
    end: usize,
}

/// Run linear-scan register allocation over `f` using `avail_regs` (e.g. `&[19, 20, 21, 22, 23, 24, 25, 26]`).
pub fn allocate_registers(f: &IrFunction, avail_regs: &[u8]) -> RegAllocPlan {
    if avail_regs.is_empty() || f.ops.is_empty() {
        return RegAllocPlan::default();
    }

    // 1. Assign linear program positions to every instruction in block order.
    let mut bb_start: Vec<usize> = vec![0; f.blocks.len()];
    let mut bb_end: Vec<usize> = vec![0; f.blocks.len()];
    let mut def_pos: BTreeMap<ValueId, usize> = BTreeMap::new();
    let mut last_use: BTreeMap<ValueId, usize> = BTreeMap::new();
    let mut pos = 0usize;

    let record_use = |v: ValueId, p: usize, last_use: &mut BTreeMap<ValueId, usize>| {
        let e = last_use.entry(v).or_insert(p);
        if p > *e {
            *e = p;
        }
    };

    for (bi, bb) in f.blocks.iter().enumerate() {
        bb_start[bi] = pos;
        for &vid in &bb.insts {
            let op = f.ops[vid as usize];
            // Only allocate registers for scalar non-void values (exclude ArrayLit/Str/Move-store).
            let is_reg_candidate = matches!(
                op.opcode,
                OpCode::Param
                    | OpCode::ConstInt
                    | OpCode::ConstFloat
                    | OpCode::ConstBool
                    | OpCode::Neg
                    | OpCode::Not
                    | OpCode::Add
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
                    | OpCode::ArrayGet
                    | OpCode::Call
            ) || (op.opcode == OpCode::Move && op.flags == 1);

            if is_reg_candidate {
                let start_p = if op.opcode == OpCode::Param { 0 } else { pos };
                def_pos.insert(vid, start_p);
                last_use.entry(vid).or_insert(pos);
            }

            // Record operand uses
            match op.opcode {
                OpCode::Move => {
                    if op.flags == 0 {
                        record_use(op.b, pos, &mut last_use);
                    }
                }
                OpCode::Neg | OpCode::Not | OpCode::Ret | OpCode::ClaimWrap => {
                    record_use(op.a, pos, &mut last_use);
                }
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
                    record_use(op.a, pos, &mut last_use);
                    record_use(op.b, pos, &mut last_use);
                }
                OpCode::BranchIf => {
                    let br = &f.branches[op.a as usize];
                    record_use(br.cond, pos, &mut last_use);
                }
                OpCode::Call | OpCode::EffectCall => {
                    let c = &f.calls[op.a as usize];
                    for &a in &c.args {
                        record_use(a, pos, &mut last_use);
                    }
                }
                OpCode::ArrayLit => {
                    for &e in &f.arrays[op.a as usize] {
                        record_use(e, pos, &mut last_use);
                    }
                }
                OpCode::VerifyOr => {
                    let v = &f.verifies[op.a as usize];
                    record_use(v.claim, pos, &mut last_use);
                    record_use(v.fallback, pos, &mut last_use);
                    for &c in &v.captures {
                        record_use(c, pos, &mut last_use);
                    }
                }
                _ => {}
            }
            pos += 1;
        }
        bb_end[bi] = pos;
    }

    // 2. Extend intervals across loop back-edges to fixpoint (handles nested loops).
    let mut backedges = Vec::new();
    for (bi, bb) in f.blocks.iter().enumerate() {
        if let Some(&last_vid) = bb.insts.last() {
            let op = f.ops[last_vid as usize];
            match op.opcode {
                OpCode::Jump => {
                    let dst = op.a as usize;
                    if dst <= bi && dst < f.blocks.len() {
                        backedges.push((bb_start[dst], bb_end[bi]));
                    }
                }
                OpCode::BranchIf => {
                    let br = &f.branches[op.a as usize];
                    for dst in [br.then_bb as usize, br.else_bb as usize] {
                        if dst <= bi && dst < f.blocks.len() {
                            backedges.push((bb_start[dst], bb_end[bi]));
                        }
                    }
                }
                _ => {}
            }
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for &(loop_start, loop_end) in &backedges {
            for (&vid, &dpos) in &def_pos {
                let uend = last_use.get(&vid).copied().unwrap_or(dpos);
                if dpos < loop_end && uend >= loop_start && uend < loop_end {
                    last_use.insert(vid, loop_end);
                    changed = true;
                }
            }
        }
    }

    // 3. Build sorted live intervals (only values actually used after def).
    let mut intervals: Vec<LiveInterval> = def_pos
        .iter()
        .filter_map(|(&vid, &start)| {
            let end = last_use.get(&vid).copied().unwrap_or(start);
            if end > start {
                Some(LiveInterval { vid, start, end })
            } else {
                None
            }
        })
        .collect();
    intervals.sort_by_key(|iv| (iv.start, iv.end, iv.vid));

    // 4. Linear-scan allocation over `avail_regs`.
    let mut active: Vec<(LiveInterval, u8)> = Vec::new();
    let mut free_regs: Vec<u8> = avail_regs.iter().copied().rev().collect();
    let mut value_regs: BTreeMap<ValueId, u8> = BTreeMap::new();
    let mut used_set: BTreeSet<u8> = BTreeSet::new();
    let mut spilled = 0usize;

    for iv in intervals {
        // Expire old intervals that end before `iv.start`
        let mut still_active = Vec::with_capacity(active.len());
        for (aiv, reg) in active {
            if aiv.end < iv.start {
                free_regs.push(reg);
            } else {
                still_active.push((aiv, reg));
            }
        }
        active = still_active;

        if let Some(reg) = free_regs.pop() {
            value_regs.insert(iv.vid, reg);
            used_set.insert(reg);
            active.push((iv, reg));
            active.sort_by_key(|(a, _)| a.end);
        } else {
            // Spill the interval with the furthest end point (heuristic)
            spilled += 1;
        }
    }

    RegAllocPlan {
        value_regs,
        used_regs: used_set.into_iter().collect(),
        spilled,
    }
}
