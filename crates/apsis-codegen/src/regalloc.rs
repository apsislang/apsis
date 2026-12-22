//! Linear-Scan Register Allocator (Poletto & Sarkar) for `ApsisIR` native backends.
//!
//! Computes live intervals `[def_pos, last_use_pos]` for scalar SSA `ValueId`s (extending
//! intervals across loop back-edges so loop-carried values stay live across the entire loop)
//! and assigns non-overlapping intervals to callee-saved hardware registers.

use apsis_ir::{IrFunction, OpCode, ValueId};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Default)]
pub struct RegAllocPlan {
    /// SSA `ValueId` -> physical hardware register number (e.g. ARM64 `19..=28`).
    pub value_regs: BTreeMap<ValueId, u8>,
    /// Mutable local slot index -> physical hardware register number (zero stack traffic in loops).
    pub slot_regs: BTreeMap<u32, u8>,
    /// Sorted list of callee-saved registers actually used by this function.
    pub used_regs: Vec<u8>,
    /// Number of SSA values that spilled to stack slots.
    pub spilled: usize,
}

impl RegAllocPlan {
    pub fn reg_of(&self, vid: ValueId) -> Option<u8> {
        self.value_regs.get(&vid).copied()
    }

    pub fn slot_reg_of(&self, slot: u32) -> Option<u8> {
        self.slot_regs.get(&slot).copied()
    }
}

#[derive(Debug, Clone, Copy)]
struct LiveInterval {
    vid: ValueId,
    start: usize,
    end: usize,
}

/// Run linear-scan register allocation over `f` using `avail_regs` (e.g. `&[19..=28]`).
pub fn allocate_registers(f: &IrFunction, avail_regs: &[u8]) -> RegAllocPlan {
    allocate_registers_opts(f, avail_regs, false)
}

/// Like `allocate_registers`, with `skip_cheap_imms`: when true (e.g. ARM64), small immediates
/// (`0..=4095`) and low-bit masks (`2^k - 1`) are folded directly into instructions instead of
/// consuming callee-saved registers.
pub fn allocate_registers_opts(
    f: &IrFunction,
    avail_regs: &[u8],
    skip_cheap_imms: bool,
) -> RegAllocPlan {
    if avail_regs.is_empty() || f.ops.is_empty() {
        return RegAllocPlan::default();
    }

    // 1. Assign linear program positions to every instruction in block order.
    let mut bb_start: Vec<usize> = vec![0; f.blocks.len()];
    let mut bb_end: Vec<usize> = vec![0; f.blocks.len()];
    let mut def_pos: BTreeMap<ValueId, usize> = BTreeMap::new();
    let mut first_use: BTreeMap<ValueId, usize> = BTreeMap::new();
    let mut last_use: BTreeMap<ValueId, usize> = BTreeMap::new();
    let mut pos = 0usize;

    let record_use = |v: ValueId,
                      p: usize,
                      first_use: &mut BTreeMap<ValueId, usize>,
                      last_use: &mut BTreeMap<ValueId, usize>| {
        let f_e = first_use.entry(v).or_insert(p);
        if p < *f_e {
            *f_e = p;
        }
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
                let is_cheap_const = skip_cheap_imms && op.opcode == OpCode::ConstInt && {
                    let v = f.int_pool[op.a as usize];
                    (0..=4095).contains(&v)
                        || (v > 0 && ((v as u64) & ((v as u64).wrapping_add(1))) == 0)
                        || crate::arm64::encode_arm64_logical_imm(v as u64).is_some_and(|_| {
                            // Only treat general repeating bitmask immediates as zero-register
                            // when every consumer in `f` is a bitwise logical op (`&`, `|`, `^`).
                            let cid = vid;
                            let mut has_use = false;
                            let mut all_logic = true;
                            for cbb in &f.blocks {
                                for &u in &cbb.insts {
                                    let uop = f.ops[u as usize];
                                    let uses_cid = match uop.opcode {
                                        OpCode::Move if uop.flags == 0 => uop.b == cid,
                                        OpCode::Neg
                                        | OpCode::Not
                                        | OpCode::Ret
                                        | OpCode::ClaimWrap => uop.a == cid,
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
                                        | OpCode::ArrayGet => uop.a == cid || uop.b == cid,
                                        OpCode::BranchIf => f.branches[uop.a as usize].cond == cid,
                                        OpCode::Call | OpCode::EffectCall => {
                                            f.calls[uop.a as usize].args.contains(&cid)
                                        }
                                        _ => false,
                                    };
                                    if uses_cid {
                                        has_use = true;
                                        if !matches!(
                                            uop.opcode,
                                            OpCode::BitAnd | OpCode::BitOr | OpCode::BitXor
                                        ) {
                                            all_logic = false;
                                            break;
                                        }
                                    }
                                }
                                if !all_logic {
                                    break;
                                }
                            }
                            has_use && all_logic
                        })
                };
                if !is_cheap_const {
                    let start_p = if op.opcode == OpCode::Param { 0 } else { pos };
                    def_pos.insert(vid, start_p);
                    last_use.entry(vid).or_insert(pos);
                }
            }

            // Record operand uses
            match op.opcode {
                OpCode::Move => {
                    if op.flags == 0 {
                        record_use(op.b, pos, &mut first_use, &mut last_use);
                    }
                }
                OpCode::Neg | OpCode::Not | OpCode::Ret | OpCode::ClaimWrap => {
                    record_use(op.a, pos, &mut first_use, &mut last_use);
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
                    record_use(op.a, pos, &mut first_use, &mut last_use);
                    record_use(op.b, pos, &mut first_use, &mut last_use);
                }
                OpCode::BranchIf => {
                    let br = &f.branches[op.a as usize];
                    record_use(br.cond, pos, &mut first_use, &mut last_use);
                }
                OpCode::Call | OpCode::EffectCall => {
                    let c = &f.calls[op.a as usize];
                    for &a in &c.args {
                        record_use(a, pos, &mut first_use, &mut last_use);
                    }
                }
                OpCode::ArrayLit => {
                    for &e in &f.arrays[op.a as usize] {
                        record_use(e, pos, &mut first_use, &mut last_use);
                    }
                }
                OpCode::VerifyOr => {
                    let v = &f.verifies[op.a as usize];
                    record_use(v.claim, pos, &mut first_use, &mut last_use);
                    record_use(v.fallback, pos, &mut first_use, &mut last_use);
                    for &c in &v.captures {
                        record_use(c, pos, &mut first_use, &mut last_use);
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
    let mut backedges_bb: Vec<(usize, usize, usize, usize)> = Vec::new();
    for (bi, bb) in f.blocks.iter().enumerate() {
        if let Some(&last_vid) = bb.insts.last() {
            let op = f.ops[last_vid as usize];
            match op.opcode {
                OpCode::Jump => {
                    let dst = op.a as usize;
                    if dst <= bi && dst < f.blocks.len() {
                        backedges.push((bb_start[dst], bb_end[bi]));
                        backedges_bb.push((dst, bi, bb_start[dst], bb_end[bi]));
                    }
                }
                OpCode::BranchIf => {
                    let br = &f.branches[op.a as usize];
                    for dst in [br.then_bb as usize, br.else_bb as usize] {
                        if dst <= bi && dst < f.blocks.len() {
                            backedges.push((bb_start[dst], bb_end[bi]));
                            backedges_bb.push((dst, bi, bb_start[dst], bb_end[bi]));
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
                // Only values defined BEFORE the loop header that are used inside the loop
                // must remain live across the back-edge to `loop_end`.
                if dpos < loop_start && uend >= loop_start && uend < loop_end {
                    last_use.insert(vid, loop_end);
                    changed = true;
                }
            }
        }
    }

    // 2b. Promote hottest mutable local slots (`OpCode::Move`) into dedicated registers,
    // sharing physical registers across slots with provably disjoint live intervals.
    let mut slot_weight: BTreeMap<u32, usize> = BTreeMap::new();
    let mut slot_has_read: BTreeSet<u32> = BTreeSet::new();
    let mut slot_bounds: BTreeMap<u32, (usize, usize)> = BTreeMap::new();
    for (pi, (_, _, is_inout)) in f.params.iter().enumerate() {
        if *is_inout {
            slot_bounds.insert(pi as u32, (0, pos));
            slot_has_read.insert(pi as u32);
        }
    }
    let mut scan_pos = 0usize;
    for bb in &f.blocks {
        for &vid in &bb.insts {
            let op = f.ops[vid as usize];
            if op.opcode == OpCode::Move {
                let in_loop = backedges
                    .iter()
                    .any(|&(ls, le)| scan_pos >= ls && scan_pos < le);
                let w = if in_loop { 16 } else { 1 };
                *slot_weight.entry(op.a).or_insert(0) += w;
                if op.flags == 1 {
                    slot_has_read.insert(op.a);
                }
                let end_p = if op.flags == 1 {
                    last_use
                        .get(&vid)
                        .copied()
                        .unwrap_or(scan_pos)
                        .max(scan_pos)
                } else {
                    scan_pos
                };
                let e = slot_bounds.entry(op.a).or_insert((scan_pos, end_p));
                e.0 = e.0.min(scan_pos);
                e.1 = e.1.max(end_p);
            } else if matches!(op.opcode, OpCode::Call | OpCode::EffectCall) {
                for &(_, s) in &f.calls[op.a as usize].inout_slots {
                    slot_has_read.insert(s);
                    let e = slot_bounds.entry(s).or_insert((scan_pos, scan_pos));
                    e.0 = e.0.min(scan_pos);
                    e.1 = e.1.max(scan_pos);
                }
            }
            scan_pos += 1;
        }
    }

    let is_upward_exposed_in_loop = |slot: u32, hdr_bi: usize, latch_bi: usize| -> bool {
        let mut visited: BTreeSet<usize> = BTreeSet::new();
        let mut queue: Vec<usize> = vec![hdr_bi];
        visited.insert(hdr_bi);
        while let Some(b) = queue.pop() {
            let mut killed = false;
            for &ivid in &f.blocks[b].insts {
                let iop = f.ops[ivid as usize];
                if (iop.opcode == OpCode::Move && iop.flags == 1 && iop.a == slot)
                    || (matches!(iop.opcode, OpCode::Call | OpCode::EffectCall)
                        && f.calls[iop.a as usize]
                            .inout_slots
                            .iter()
                            .any(|&(_, s)| s == slot))
                {
                    return true;
                }
                if iop.opcode == OpCode::Move && iop.flags == 0 && iop.a == slot {
                    killed = true;
                    break;
                }
            }
            if !killed {
                if let Some(&last_v) = f.blocks[b].insts.last() {
                    let lop = f.ops[last_v as usize];
                    match lop.opcode {
                        OpCode::Jump => {
                            let d = lop.a as usize;
                            if d >= hdr_bi && d <= latch_bi && visited.insert(d) {
                                queue.push(d);
                            }
                        }
                        OpCode::BranchIf => {
                            let br = &f.branches[lop.a as usize];
                            for d in [br.then_bb as usize, br.else_bb as usize] {
                                if d >= hdr_bi && d <= latch_bi && visited.insert(d) {
                                    queue.push(d);
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        false
    };

    let mut s_changed = true;
    while s_changed {
        s_changed = false;
        for &(hdr_bi, latch_bi, loop_start, loop_end) in &backedges_bb {
            for (&slot, bounds) in &mut slot_bounds {
                let (mut ss, mut se) = *bounds;
                if ss < loop_start && se >= loop_start {
                    se = se.max(loop_end);
                } else if ss <= loop_end
                    && se >= loop_start
                    && is_upward_exposed_in_loop(slot, hdr_bi, latch_bi)
                {
                    ss = ss.min(loop_start);
                    se = se.max(loop_end);
                } else if ss >= loop_start && ss < loop_end && se > loop_end {
                    ss = ss.min(loop_start);
                }
                if (ss, se) != *bounds {
                    *bounds = (ss, se);
                    s_changed = true;
                }
            }
        }
    }

    let mut ranked_slots: Vec<(u32, usize)> = slot_weight
        .into_iter()
        .filter(|(s, _)| slot_has_read.contains(s))
        .collect();
    ranked_slots.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut slot_regs: BTreeMap<u32, u8> = BTreeMap::new();
    let mut used_set: BTreeSet<u8> = BTreeSet::new();
    let mut remaining_regs: Vec<u8> = avail_regs.to_vec();
    let max_slot_regs = if avail_regs.len() >= 12 {
        avail_regs.len() - 6
    } else if avail_regs.len() >= 4 {
        avail_regs.len() - 2
    } else {
        avail_regs.len() / 2
    };
    let mut reg_slot_intervals: Vec<(u8, Vec<(usize, usize)>)> = Vec::new();
    for (slot, _weight) in ranked_slots {
        let &(ss, se) = slot_bounds.get(&slot).unwrap_or(&(0, pos));
        let mut reused = false;
        for (reg, ivs) in &mut reg_slot_intervals {
            if ivs.iter().all(|&(a, b)| se < a || ss > b) {
                ivs.push((ss, se));
                slot_regs.insert(slot, *reg);
                reused = true;
                break;
            }
        }
        if !reused && reg_slot_intervals.len() < max_slot_regs {
            if let Some(reg) = remaining_regs.first().copied() {
                remaining_regs.remove(0);
                reg_slot_intervals.push((reg, vec![(ss, se)]));
                slot_regs.insert(slot, reg);
                used_set.insert(reg);
            }
        }
    }

    // 3. Build sorted live intervals covering `[min(def, first_use), max(def, last_use)]`
    // (sound even when multi-block inlining places continuation blocks after earlier blocks).
    let mut intervals: Vec<LiveInterval> = def_pos
        .iter()
        .filter_map(|(&vid, &dpos)| {
            let f_use = first_use.get(&vid).copied().unwrap_or(dpos);
            let l_use = last_use.get(&vid).copied().unwrap_or(dpos);
            let start = dpos.min(f_use);
            let end = dpos.max(l_use);
            if end > start {
                Some(LiveInterval { vid, start, end })
            } else {
                None
            }
        })
        .collect();
    intervals.sort_by_key(|iv| (iv.start, iv.end, iv.vid));

    // 4. Linear-scan allocation over remaining `avail_regs` (preferring front of `avail_regs`,
    // i.e. caller-saved registers first in leaf functions so prologue/epilogue stays minimal).
    let mut active: Vec<(LiveInterval, u8)> = Vec::new();
    let mut free_regs: Vec<u8> = remaining_regs.into_iter().rev().collect();
    // Wait: `Vec::pop()` pops from the back, so reversing puts front-of-`avail_regs` at the back!
    let mut value_regs: BTreeMap<ValueId, u8> = BTreeMap::new();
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
        slot_regs,
        used_regs: used_set.into_iter().collect(),
        spilled,
    }
}
