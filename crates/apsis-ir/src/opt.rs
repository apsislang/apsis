//! Multi-pass `ApsisIR` Optimizer: Constant Folding, Algebraic `@rewrite` Identities & DCE.
//!
//! Operates directly over flat 16-byte `IrOp` arrays in-place, shrinking synthesized
//! `@grad_*` reverse-mode autodiff kernels (`1.0 * x -> x`, `0.0 + x -> x`) before codegen.

use crate::ir::*;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Copy, Default)]
pub struct OptStats {
    pub folded_constants: usize,
    pub algebraic_rewrites: usize,
    pub cse_eliminated: usize,
    pub forwarded_loads: usize,
    pub dead_stores_eliminated: usize,
    pub folded_branches: usize,
    pub threaded_jumps: usize,
    pub licm_hoisted: usize,
    pub inlined_calls: usize,
    pub comptime_folded: usize,
    pub eliminated_dead_ops: usize,
    pub eliminated_dead_functions: usize,
    pub unrolled_loops: usize,
}

pub fn optimize_module(module: &mut IrModule) -> OptStats {
    let mut total = OptStats::default();
    // Pass 0: First optimize each function to fixpoint (up to 3 rounds) so immutable slot
    // constants, bitwise algebraic identities, and dead loop-local stores collapse before unrolling.
    for f in &mut module.functions {
        for _ in 0..3 {
            let s = optimize_fn(f);
            total.folded_constants += s.folded_constants;
            total.algebraic_rewrites += s.algebraic_rewrites;
            total.cse_eliminated += s.cse_eliminated;
            total.forwarded_loads += s.forwarded_loads;
            total.dead_stores_eliminated += s.dead_stores_eliminated;
            total.folded_branches += s.folded_branches;
            total.threaded_jumps += s.threaded_jumps;
            total.licm_hoisted += s.licm_hoisted;
            total.eliminated_dead_ops += s.eliminated_dead_ops;
            if s.folded_constants == 0
                && s.algebraic_rewrites == 0
                && s.forwarded_loads == 0
                && s.dead_stores_eliminated == 0
            {
                break;
            }
        }
    }

    // Pass 1: Bottom-up inlining of pure leaf DAGs (up to 3 levels) + small multi-block helpers
    let mut leaf_inlined = 0usize;
    for _ in 0..3 {
        let n = inline_leaf_calls(module);
        if n == 0 {
            break;
        }
        leaf_inlined += n;
    }
    let inlined = leaf_inlined + inline_multi_block_calls(module);
    total.inlined_calls += inlined;
    // Pass 1.5: Compile-Time Function Evaluation (CTFE) for `const fn` calls with constant args.
    let ctfe = eval_const_calls(module);
    total.comptime_folded += ctfe;

    if inlined > 0 || ctfe > 0 {
        for f in &mut module.functions {
            let s = optimize_fn(f);
            total.folded_constants += s.folded_constants;
            total.algebraic_rewrites += s.algebraic_rewrites;
            total.cse_eliminated += s.cse_eliminated;
            total.folded_branches += s.folded_branches;
            total.threaded_jumps += s.threaded_jumps;
            total.licm_hoisted += s.licm_hoisted;
            total.eliminated_dead_ops += s.eliminated_dead_ops;
        }
    }

    // Pass 1.7: Demanded-bits modular mask elimination on recurrence slots (`s = expr & ((1<<k)-1)`)
    let mut mask_rewrites = 0usize;
    for f in &mut module.functions {
        mask_rewrites += eliminate_redundant_loop_masks(f);
    }
    total.algebraic_rewrites += mask_rewrites;
    if mask_rewrites > 0 {
        for f in &mut module.functions {
            let _ = optimize_fn(f);
        }
    }

    // Pass 1.75: Constant-trip-count loop unrolling (`N <= 32`) + 4x dynamic loop unrolling.
    let mut unrolled = 0usize;
    for f in &mut module.functions {
        if f.blocks.len() <= 256 {
            unrolled += unroll_const_loops(f);
            unrolled += unroll_4x_loops(f);
            unrolled += unroll_4x_diamond_loops(f);
        }
    }
    total.unrolled_loops += unrolled;

    if unrolled > 0 {
        for f in &mut module.functions {
            let s = optimize_fn(f);
            total.folded_constants += s.folded_constants;
            total.algebraic_rewrites += s.algebraic_rewrites;
            total.cse_eliminated += s.cse_eliminated;
            total.folded_branches += s.folded_branches;
            total.threaded_jumps += s.threaded_jumps;
            total.licm_hoisted += s.licm_hoisted;
            total.eliminated_dead_ops += s.eliminated_dead_ops;
        }
    }
    total
}

/// Demanded-bits modular mask elimination: if a recurrence slot `s` has exactly two stores
/// (a constant initialization `s = c0` with `0 <= c0 <= mask` and a recurrence update
/// `s = inner & mask` where `mask = (1 << k) - 1`), and every load/value use of `s` across the
/// function only depends on bits `0..k`, then the outer `& mask` on the recurrence store is
/// algebraically redundant mod `2^k` and can be bypassed (`s = inner`).
fn eliminate_redundant_loop_masks(f: &mut IrFunction) -> usize {
    let mut slot_stores: BTreeMap<u32, Vec<ValueId>> = BTreeMap::new();
    let mut slot_loads: BTreeMap<u32, Vec<ValueId>> = BTreeMap::new();
    let mut consumers: Vec<Vec<ValueId>> = vec![Vec::new(); f.ops.len()];

    for bb in &f.blocks {
        for &vid in &bb.insts {
            let op = f.ops[vid as usize];
            match op.opcode {
                OpCode::Move if op.flags == 0 => {
                    slot_stores.entry(op.a).or_default().push(vid);
                    if (op.b as usize) < consumers.len() {
                        consumers[op.b as usize].push(vid);
                    }
                }
                OpCode::Move if op.flags == 1 => {
                    slot_loads.entry(op.a).or_default().push(vid);
                }
                OpCode::Neg | OpCode::Not | OpCode::Ret | OpCode::ClaimWrap => {
                    if (op.a as usize) < consumers.len() {
                        consumers[op.a as usize].push(vid);
                    }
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
                    if (op.a as usize) < consumers.len() {
                        consumers[op.a as usize].push(vid);
                    }
                    if op.b != op.a && (op.b as usize) < consumers.len() {
                        consumers[op.b as usize].push(vid);
                    }
                }
                OpCode::BranchIf => {
                    let c = f.branches[op.a as usize].cond;
                    if (c as usize) < consumers.len() {
                        consumers[c as usize].push(vid);
                    }
                }
                OpCode::Call | OpCode::EffectCall => {
                    for &a in &f.calls[op.a as usize].args {
                        if (a as usize) < consumers.len() {
                            consumers[a as usize].push(vid);
                        }
                    }
                    // Never rewrite slots passed as `inout`
                    for &(_, s) in &f.calls[op.a as usize].inout_slots {
                        slot_stores.entry(s).or_default().push(u32::MAX);
                    }
                }
                _ => {}
            }
        }
    }

    fn low_ones_width(mask: i64) -> Option<u32> {
        let u = mask as u64;
        if u == 0 || u == u64::MAX {
            return None;
        }
        if (u & (u + 1)) == 0 {
            Some(u.count_ones())
        } else {
            None
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn demands_le_bits(
        f: &IrFunction,
        vid: ValueId,
        bits: u32,
        required_k: u32,
        target_slot: u32,
        rec_store_vid: ValueId,
        consumers: &[Vec<ValueId>],
        visiting: &mut BTreeSet<(ValueId, u32)>,
    ) -> bool {
        if bits == 0 || bits > 62 {
            return false;
        }
        if !visiting.insert((vid, bits)) {
            return true;
        }
        let max_mask = (1u64 << bits) - 1;
        for &use_vid in &consumers[vid as usize] {
            let uop = f.ops[use_vid as usize];
            let ok = match uop.opcode {
                OpCode::BitAnd => {
                    let other = if uop.a == vid { uop.b } else { uop.a };
                    if other != vid {
                        if let Some(m) = const_i64_of(f, other) {
                            ((m as u64) & !max_mask) == 0
                        } else {
                            demands_le_bits(
                                f,
                                use_vid,
                                bits,
                                required_k,
                                target_slot,
                                rec_store_vid,
                                consumers,
                                visiting,
                            )
                        }
                    } else {
                        demands_le_bits(
                            f,
                            use_vid,
                            bits,
                            required_k,
                            target_slot,
                            rec_store_vid,
                            consumers,
                            visiting,
                        )
                    }
                }
                OpCode::Shr if uop.a == vid && uop.b != vid => {
                    if let Some(sh) = const_i64_of(f, uop.b) {
                        let sh_u = sh as u32;
                        sh >= 0
                            && sh_u < bits
                            && demands_le_bits(
                                f,
                                use_vid,
                                bits - sh_u,
                                required_k,
                                target_slot,
                                rec_store_vid,
                                consumers,
                                visiting,
                            )
                    } else {
                        false
                    }
                }
                OpCode::Add
                | OpCode::Sub
                | OpCode::Mul
                | OpCode::BitOr
                | OpCode::BitXor
                | OpCode::Neg
                | OpCode::Not
                    if uop.ty == IrType::I64 =>
                {
                    demands_le_bits(
                        f,
                        use_vid,
                        bits,
                        required_k,
                        target_slot,
                        rec_store_vid,
                        consumers,
                        visiting,
                    )
                }
                OpCode::Shl if uop.a == vid && uop.b != vid && uop.ty == IrType::I64 => {
                    demands_le_bits(
                        f,
                        use_vid,
                        bits,
                        required_k,
                        target_slot,
                        rec_store_vid,
                        consumers,
                        visiting,
                    )
                }
                OpCode::Move
                    if uop.flags == 0
                        && uop.a == target_slot
                        && use_vid == rec_store_vid
                        && bits >= required_k =>
                {
                    true
                }
                _ => false,
            };
            if !ok {
                return false;
            }
        }
        true
    }

    let mut rewrites: Vec<(ValueId, ValueId)> = Vec::new();
    for (&slot, stores) in &slot_stores {
        if stores.len() != 2 || stores.contains(&u32::MAX) {
            continue;
        }
        // Check both orders: one initialization store (constant or param/expr, which starts equal
        // mod 2^k trivially) and one masked recurrence store `slot = inner & ((1 << k) - 1)`.
        for (_init_st, rec_st) in [(stores[0], stores[1]), (stores[1], stores[0])] {
            let rec_val_vid = f.ops[rec_st as usize].b;
            let rec_op = f.ops[rec_val_vid as usize];
            if rec_op.opcode != OpCode::BitAnd || rec_op.ty != IrType::I64 {
                continue;
            }
            let (inner_vid, k) = if let Some(k) = const_i64_of(f, rec_op.b).and_then(low_ones_width)
            {
                (rec_op.a, k)
            } else if let Some(k) = const_i64_of(f, rec_op.a).and_then(low_ones_width) {
                (rec_op.b, k)
            } else {
                continue;
            };
            let mut visiting = BTreeSet::new();
            let loads_ok = slot_loads
                .get(&slot)
                .map(|ls| {
                    ls.iter().all(|&lv| {
                        demands_le_bits(f, lv, k, k, slot, rec_st, &consumers, &mut visiting)
                    })
                })
                .unwrap_or(true);
            // Also ensure any direct consumers of `rec_val_vid` (besides `rec_st` itself!) only demand `<= k` bits!
            let rec_direct_ok = demands_le_bits(
                f,
                rec_val_vid,
                k,
                k,
                slot,
                rec_st,
                &consumers,
                &mut visiting,
            );
            if loads_ok && rec_direct_ok {
                rewrites.push((rec_val_vid, inner_vid));
                break;
            }
        }
    }
    let eliminated = rewrites.len();
    for (old_vid, new_vid) in rewrites {
        replace_value_uses_in_fn(f, old_vid, new_vid);
    }
    eliminated
}

/// Full unrolling of small constant-trip-count single-block counted loops
/// (`i = start; while i < end { body; i += 1 }` with `1 <= end - start <= 32`).
fn unroll_const_loops(f: &mut IrFunction) -> usize {
    let mut unrolled = 0usize;
    // Allow up to 4 unrolled loops per function (e.g. fill loop + reduce loop).
    for _ in 0..4 {
        let mut did_one = false;
        let bb_by_id: BTreeMap<BlockId, usize> = f
            .blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.id, i))
            .collect();
        let mut preds: BTreeMap<BlockId, Vec<usize>> = BTreeMap::new();
        for (bi, bb) in f.blocks.iter().enumerate() {
            if let Some(&last_vid) = bb.insts.last() {
                let lop = f.ops[last_vid as usize];
                match lop.opcode {
                    OpCode::Jump => preds.entry(lop.a).or_default().push(bi),
                    OpCode::BranchIf => {
                        let br = &f.branches[lop.a as usize];
                        preds.entry(br.then_bb).or_default().push(bi);
                        preds.entry(br.else_bb).or_default().push(bi);
                    }
                    _ => {}
                }
            }
        }

        let num_bbs = f.blocks.len();
        for header_idx in 0..num_bbs {
            let header_id = f.blocks[header_idx].id;
            let Some(h_preds) = preds.get(&header_id) else {
                continue;
            };
            if h_preds.len() != 2 {
                continue;
            }
            let Some(&br_vid) = f.blocks[header_idx].insts.last() else {
                continue;
            };
            let br_op = f.ops[br_vid as usize];
            if br_op.opcode != OpCode::BranchIf {
                continue;
            }
            let br = &f.branches[br_op.a as usize];
            let (body_id, exit_id) = (br.then_bb, br.else_bb);
            let Some(&body_idx) = bb_by_id.get(&body_id) else {
                continue;
            };
            if body_idx == header_idx || !h_preds.contains(&body_idx) {
                continue;
            }
            let pred_idx = if h_preds[0] == body_idx {
                h_preds[1]
            } else {
                h_preds[0]
            };
            if f.blocks[pred_idx].insts.last().is_none_or(|&v| {
                f.ops[v as usize].opcode != OpCode::Jump || f.ops[v as usize].a != header_id
            }) {
                continue;
            }
            // Check `cmp_vid` in `header_bb`: `load(i_slot) < ConstInt(limit)` (or `<=`)
            let cmp_vid = br.cond;
            let cmp_op = f.ops[cmp_vid as usize];
            if !matches!(cmp_op.opcode, OpCode::Lt | OpCode::LtEq) {
                continue;
            }
            let load_i_op = f.ops[cmp_op.a as usize];
            if load_i_op.opcode != OpCode::Move || load_i_op.flags != 1 {
                continue;
            }
            let i_slot = load_i_op.a;
            let Some(limit_val) = const_i64_of(f, cmp_op.b) else {
                continue;
            };
            let trip_end = if cmp_op.opcode == OpCode::Lt {
                limit_val
            } else {
                limit_val.saturating_add(1)
            };

            // Verify `header_bb` has no side effects (only Move(flags=1), ConstInt, Nop, cmp_vid, br_vid)
            let header_clean = f.blocks[header_idx].insts.iter().all(|&v| {
                v == br_vid
                    || v == cmp_vid
                    || matches!(
                        f.ops[v as usize].opcode,
                        OpCode::Nop | OpCode::ConstInt | OpCode::ConstBool
                    )
                    || (f.ops[v as usize].opcode == OpCode::Move && f.ops[v as usize].flags == 1)
            });
            if !header_clean {
                continue;
            }

            // Find initial constant value of `i_slot` in `pred_bb`
            let mut start_val: Option<i64> = None;
            for &pv in &f.blocks[pred_idx].insts {
                let pop = f.ops[pv as usize];
                if pop.opcode == OpCode::Move && pop.flags == 0 && pop.a == i_slot {
                    start_val = const_i64_of(f, pop.b);
                }
            }
            let Some(start_val) = start_val else {
                continue;
            };
            let trip_count = trip_end - start_val;
            if !(1..=32).contains(&trip_count) {
                continue;
            }

            // Verify `body_bb` is a single straight-line block jumping back to `header_id`,
            // with `<= 24` insts and exactly one `i_slot += 1` store.
            let body_insts = &f.blocks[body_idx].insts;
            if body_insts.len() < 2 || body_insts.len() > 24 {
                continue;
            }
            let body_last = f.ops[*body_insts.last().unwrap() as usize];
            if body_last.opcode != OpCode::Jump || body_last.a != header_id {
                continue;
            }
            let mut i_store_idx: Option<usize> = None;
            let mut inc_add_vid: Option<ValueId> = None;
            let mut body_ok = true;
            for (k, &bv) in body_insts[..body_insts.len() - 1].iter().enumerate() {
                let bop = f.ops[bv as usize];
                match bop.opcode {
                    OpCode::BranchIf
                    | OpCode::Jump
                    | OpCode::Ret
                    | OpCode::RetVoid
                    | OpCode::VerifyOr
                    | OpCode::PushHandler
                    | OpCode::PopHandler
                    | OpCode::ArrayLit
                    | OpCode::StructInit => {
                        body_ok = false;
                        break;
                    }
                    OpCode::Call | OpCode::EffectCall => {
                        let callee = f.calls[bop.a as usize].callee.as_str();
                        if matches!(
                            callee,
                            "arena_new" | "place_sram" | "place_dram" | "budget_new"
                        ) {
                            body_ok = false;
                            break;
                        }
                    }
                    OpCode::Move if bop.flags == 0 && bop.a == i_slot => {
                        if i_store_idx.is_some() {
                            body_ok = false;
                            break;
                        }
                        // Must be `add(load(i_slot), 1)` or `add(1, load(i_slot))`
                        let add_op = f.ops[bop.b as usize];
                        if add_op.opcode != OpCode::Add || add_op.ty != IrType::I64 {
                            body_ok = false;
                            break;
                        }
                        let is_i_load = |v: ValueId| {
                            v == cmp_op.a
                                || (f.ops[v as usize].opcode == OpCode::Move
                                    && f.ops[v as usize].flags == 1
                                    && f.ops[v as usize].a == i_slot)
                        };
                        let ok_inc = (is_i_load(add_op.a) && const_i64_of(f, add_op.b) == Some(1))
                            || (is_i_load(add_op.b) && const_i64_of(f, add_op.a) == Some(1));
                        if !ok_inc {
                            body_ok = false;
                            break;
                        }
                        i_store_idx = Some(k);
                        inc_add_vid = Some(bop.b);
                    }
                    _ => {}
                }
            }
            if !body_ok {
                continue;
            }
            let (Some(i_store_k), Some(inc_vid)) = (i_store_idx, inc_add_vid) else {
                continue;
            };
            // Require `i_slot += 1` to be the final update before `Jump(header_id)` and ensure
            // `inc_vid` is not referenced by any other instruction in `body_bb` (e.g. `i += 1; acc += i`).
            let i_store_vid = body_insts[i_store_k];
            let inc_used_elsewhere = body_insts[..body_insts.len() - 1].iter().any(|&v| {
                if v == i_store_vid {
                    return false;
                }
                let op = f.ops[v as usize];
                match op.opcode {
                    OpCode::Move if op.flags == 0 => op.b == inc_vid,
                    OpCode::Neg | OpCode::Not | OpCode::ClaimWrap => op.a == inc_vid,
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
                    | OpCode::ArrayGet => op.a == inc_vid || op.b == inc_vid,
                    OpCode::Call | OpCode::EffectCall => {
                        f.calls[op.a as usize].args.contains(&inc_vid)
                    }
                    _ => false,
                }
            });
            let i_used_after_inc =
                body_insts[i_store_k + 1..body_insts.len() - 1]
                    .iter()
                    .any(|&v| {
                        let op = f.ops[v as usize];
                        op.opcode == OpCode::Move && op.flags == 1 && op.a == i_slot
                    });
            if i_used_after_inc || inc_used_elsewhere {
                continue;
            }

            // Ensure no value defined in `header_bb` or `body_bb` is referenced outside `{header, body}`
            let loop_defs: BTreeSet<ValueId> = f.blocks[header_idx]
                .insts
                .iter()
                .chain(body_insts.iter())
                .copied()
                .collect();
            let mut escapes = false;
            for (bi, bb) in f.blocks.iter().enumerate() {
                if bi == header_idx || bi == body_idx {
                    continue;
                }
                for &v in &bb.insts {
                    let op = f.ops[v as usize];
                    let check = |u: ValueId| loop_defs.contains(&u);
                    let hit = match op.opcode {
                        OpCode::Move if op.flags == 0 => check(op.b),
                        OpCode::Neg | OpCode::Not | OpCode::Ret | OpCode::ClaimWrap => check(op.a),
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
                        | OpCode::ArrayGet => check(op.a) || check(op.b),
                        OpCode::BranchIf => check(f.branches[op.a as usize].cond),
                        OpCode::Call | OpCode::EffectCall => {
                            f.calls[op.a as usize].args.iter().any(|&a| check(a))
                        }
                        OpCode::ArrayLit => f.arrays[op.a as usize].iter().any(|&e| check(e)),
                        OpCode::VerifyOr => {
                            let vf = &f.verifies[op.a as usize];
                            check(vf.claim)
                                || check(vf.fallback)
                                || vf.captures.iter().any(|&c| check(c))
                        }
                        _ => false,
                    };
                    if hit {
                        escapes = true;
                        break;
                    }
                }
                if escapes {
                    break;
                }
            }
            if escapes {
                continue;
            }

            // Perform full unrolling of `body_bb` for `iter in start_val..trip_end`!
            let header_other_loads: Vec<ValueId> = f.blocks[header_idx]
                .insts
                .iter()
                .copied()
                .filter(|&v| {
                    let op = f.ops[v as usize];
                    op.opcode == OpCode::Move && op.flags == 1 && op.a != i_slot
                })
                .collect();
            let body_clone: Vec<ValueId> = body_insts[..body_insts.len() - 1].to_vec();
            let i_store_vid = body_insts[i_store_k];
            let mut new_insts: Vec<ValueId> = Vec::with_capacity(
                (trip_count as usize) * (body_clone.len() + header_other_loads.len() + 1) + 4,
            );

            for iter in start_val..trip_end {
                let pidx = f.int_pool.len() as u32;
                f.int_pool.push(iter);
                let iter_vid = f.ops.len() as ValueId;
                f.ops.push(IrOp {
                    opcode: OpCode::ConstInt,
                    ty: IrType::I64,
                    flags: 0,
                    a: pidx,
                    b: 0,
                });
                new_insts.push(iter_vid);

                let mut vmap: BTreeMap<ValueId, ValueId> = BTreeMap::new();
                vmap.insert(cmp_op.a, iter_vid);
                // Re-emit any other slot loads that were hoisted into `header_bb`
                for &hlv in &header_other_loads {
                    let hop = f.ops[hlv as usize];
                    let nv = f.ops.len() as ValueId;
                    f.ops.push(hop);
                    new_insts.push(nv);
                    vmap.insert(hlv, nv);
                }
                let map_v = |u: ValueId, m: &BTreeMap<ValueId, ValueId>| -> ValueId {
                    m.get(&u).copied().unwrap_or(u)
                };

                for &bv in &body_clone {
                    if bv == i_store_vid || bv == inc_vid {
                        continue;
                    }
                    let mut op = f.ops[bv as usize];
                    if op.opcode == OpCode::Move && op.flags == 1 && op.a == i_slot {
                        vmap.insert(bv, iter_vid);
                        continue;
                    }
                    match op.opcode {
                        OpCode::Move if op.flags == 0 => {
                            op.b = map_v(op.b, &vmap);
                        }
                        OpCode::Neg | OpCode::Not | OpCode::ClaimWrap => {
                            op.a = map_v(op.a, &vmap);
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
                            op.a = map_v(op.a, &vmap);
                            op.b = map_v(op.b, &vmap);
                        }
                        OpCode::Call | OpCode::EffectCall => {
                            let mut call = f.calls[op.a as usize].clone();
                            for a in &mut call.args {
                                *a = map_v(*a, &vmap);
                            }
                            let cidx = f.calls.len() as u32;
                            f.calls.push(call);
                            op.a = cidx;
                        }
                        _ => {}
                    }
                    let nv = f.ops.len() as ValueId;
                    f.ops.push(op);
                    new_insts.push(nv);
                    vmap.insert(bv, nv);
                }
            }

            // Finalize `i_slot = trip_end` and jump to `exit_id`
            let end_pidx = f.int_pool.len() as u32;
            f.int_pool.push(trip_end);
            let end_vid = f.ops.len() as ValueId;
            f.ops.push(IrOp {
                opcode: OpCode::ConstInt,
                ty: IrType::I64,
                flags: 0,
                a: end_pidx,
                b: 0,
            });
            new_insts.push(end_vid);
            let set_end_vid = f.ops.len() as ValueId;
            f.ops.push(IrOp {
                opcode: OpCode::Move,
                ty: IrType::I64,
                flags: 0,
                a: i_slot,
                b: end_vid,
            });
            new_insts.push(set_end_vid);
            let jmp_vid = f.ops.len() as ValueId;
            f.ops.push(IrOp {
                opcode: OpCode::Jump,
                ty: IrType::Void,
                flags: 0,
                a: exit_id,
                b: 0,
            });
            new_insts.push(jmp_vid);

            f.blocks[header_idx].insts = new_insts;
            f.blocks[body_idx].insts.clear();
            unrolled += 1;
            did_one = true;
            break;
        }
        if !did_one {
            break;
        }
    }
    unrolled
}

/// 4x loop unrolling for larger constant (`N > 32`) or dynamic-bound single-block counted loops
/// (`while i < limit { body; i += 1 }`). Emits a 4x main loop (`i + 3 < limit`) followed by the
/// original 1x scalar tail loop, preserving RPO block ordering.
fn unroll_4x_loops(f: &mut IrFunction) -> usize {
    let mut unrolled = 0usize;
    let mut already_unrolled_slots: BTreeSet<u32> = BTreeSet::new();
    for _ in 0..2 {
        let mut did_one = false;
        let bb_by_id: BTreeMap<BlockId, usize> = f
            .blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.id, i))
            .collect();
        let mut preds: BTreeMap<BlockId, Vec<usize>> = BTreeMap::new();
        for (bi, bb) in f.blocks.iter().enumerate() {
            if let Some(&last_vid) = bb.insts.last() {
                let lop = f.ops[last_vid as usize];
                match lop.opcode {
                    OpCode::Jump => preds.entry(lop.a).or_default().push(bi),
                    OpCode::BranchIf => {
                        let br = &f.branches[lop.a as usize];
                        preds.entry(br.then_bb).or_default().push(bi);
                        preds.entry(br.else_bb).or_default().push(bi);
                    }
                    _ => {}
                }
            }
        }

        let num_bbs = f.blocks.len();
        for header_idx in 0..num_bbs {
            let header_id = f.blocks[header_idx].id;
            let Some(h_preds) = preds.get(&header_id) else {
                continue;
            };
            if h_preds.len() != 2 {
                continue;
            }
            let Some(&br_vid) = f.blocks[header_idx].insts.last() else {
                continue;
            };
            let br_op = f.ops[br_vid as usize];
            if br_op.opcode != OpCode::BranchIf {
                continue;
            }
            let br = &f.branches[br_op.a as usize];
            let (body_id, exit_id) = (br.then_bb, br.else_bb);
            let Some(&body_idx) = bb_by_id.get(&body_id) else {
                continue;
            };
            if body_idx == header_idx || !h_preds.contains(&body_idx) {
                continue;
            }
            let pred_idx = if h_preds[0] == body_idx {
                h_preds[1]
            } else {
                h_preds[0]
            };
            if f.blocks[pred_idx].insts.last().is_none_or(|&v| {
                f.ops[v as usize].opcode != OpCode::Jump || f.ops[v as usize].a != header_id
            }) {
                continue;
            }

            let cmp_vid = br.cond;
            let cmp_op = f.ops[cmp_vid as usize];
            if cmp_op.opcode != OpCode::Lt {
                continue;
            }
            let load_i_op = f.ops[cmp_op.a as usize];
            if load_i_op.opcode != OpCode::Move || load_i_op.flags != 1 {
                continue;
            }
            let i_slot = load_i_op.a;
            if already_unrolled_slots.contains(&i_slot) {
                continue;
            }
            // Limit must be defined outside `{header, body}` (constant, param, or invariant load)
            let limit_vid = cmp_op.b;
            let loop_defs: BTreeSet<ValueId> = f.blocks[header_idx]
                .insts
                .iter()
                .chain(f.blocks[body_idx].insts.iter())
                .copied()
                .collect();
            if loop_defs.contains(&limit_vid) && const_i64_of(f, limit_vid).is_none() {
                continue;
            }

            // Header must only contain trivial ops (no side effects)
            let header_clean = f.blocks[header_idx].insts.iter().all(|&v| {
                v == br_vid
                    || v == cmp_vid
                    || matches!(
                        f.ops[v as usize].opcode,
                        OpCode::Nop | OpCode::ConstInt | OpCode::ConstBool
                    )
                    || (f.ops[v as usize].opcode == OpCode::Move && f.ops[v as usize].flags == 1)
            });
            if !header_clean {
                continue;
            }

            let body_insts = &f.blocks[body_idx].insts;
            if body_insts.len() < 2 || body_insts.len() > 48 {
                continue;
            }
            let body_last = f.ops[*body_insts.last().unwrap() as usize];
            if body_last.opcode != OpCode::Jump || body_last.a != header_id {
                continue;
            }
            let mut i_store_idx: Option<usize> = None;
            let mut inc_add_vid: Option<ValueId> = None;
            let mut body_ok = true;
            for (k, &bv) in body_insts[..body_insts.len() - 1].iter().enumerate() {
                let bop = f.ops[bv as usize];
                match bop.opcode {
                    OpCode::BranchIf
                    | OpCode::Jump
                    | OpCode::Ret
                    | OpCode::RetVoid
                    | OpCode::VerifyOr
                    | OpCode::PushHandler
                    | OpCode::PopHandler
                    | OpCode::ArrayLit
                    | OpCode::StructInit => {
                        body_ok = false;
                        break;
                    }
                    OpCode::Call | OpCode::EffectCall => {
                        let callee = f.calls[bop.a as usize].callee.as_str();
                        if !matches!(
                            callee,
                            "arena_push"
                                | "arena_get"
                                | "arena_set"
                                | "place_push"
                                | "place_get"
                                | "place_set"
                        ) {
                            body_ok = false;
                            break;
                        }
                    }
                    OpCode::Move if bop.flags == 0 && bop.a == i_slot => {
                        if i_store_idx.is_some() {
                            body_ok = false;
                            break;
                        }
                        let add_op = f.ops[bop.b as usize];
                        if add_op.opcode != OpCode::Add || add_op.ty != IrType::I64 {
                            body_ok = false;
                            break;
                        }
                        let is_i_load = |v: ValueId| {
                            v == cmp_op.a
                                || (f.ops[v as usize].opcode == OpCode::Move
                                    && f.ops[v as usize].flags == 1
                                    && f.ops[v as usize].a == i_slot)
                        };
                        let ok_inc = (is_i_load(add_op.a) && const_i64_of(f, add_op.b) == Some(1))
                            || (is_i_load(add_op.b) && const_i64_of(f, add_op.a) == Some(1));
                        if !ok_inc {
                            body_ok = false;
                            break;
                        }
                        i_store_idx = Some(k);
                        inc_add_vid = Some(bop.b);
                    }
                    _ => {}
                }
            }
            if !body_ok {
                continue;
            }
            let (Some(i_store_k), Some(inc_vid)) = (i_store_idx, inc_add_vid) else {
                continue;
            };
            let i_store_vid = body_insts[i_store_k];
            let inc_used_elsewhere = body_insts[..body_insts.len() - 1].iter().any(|&v| {
                if v == i_store_vid {
                    return false;
                }
                let op = f.ops[v as usize];
                match op.opcode {
                    OpCode::Move if op.flags == 0 => op.b == inc_vid,
                    OpCode::Neg | OpCode::Not | OpCode::ClaimWrap => op.a == inc_vid,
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
                    | OpCode::ArrayGet => op.a == inc_vid || op.b == inc_vid,
                    OpCode::Call | OpCode::EffectCall => {
                        f.calls[op.a as usize].args.contains(&inc_vid)
                    }
                    _ => false,
                }
            });
            let i_used_after_inc =
                body_insts[i_store_k + 1..body_insts.len() - 1]
                    .iter()
                    .any(|&v| {
                        let op = f.ops[v as usize];
                        op.opcode == OpCode::Move && op.flags == 1 && op.a == i_slot
                    });
            if i_used_after_inc || inc_used_elsewhere {
                continue;
            }
            let body_clone: Vec<ValueId> = body_insts[..body_insts.len() - 1].to_vec();

            // Build `u4_hdr` (`i < limit - 3` when constant, else `i + 3 < limit`) and `u4_body`
            // (4 copies of `body` with `i`, `i+1`, `i+2`, `i+3` + `i += 4` + `Jump(u4_hdr)`).
            let u4_hdr_id = f.blocks.len() as BlockId;
            let u4_body_id = u4_hdr_id + 1;

            let mut init_is_zero = false;
            for &pvid in f.blocks[pred_idx].insts.iter().rev() {
                let pop = f.ops[pvid as usize];
                if pop.opcode == OpCode::Move && pop.flags == 0 && pop.a == i_slot {
                    init_is_zero = const_i64_of(f, pop.b) == Some(0);
                    break;
                }
                if matches!(pop.opcode, OpCode::Call | OpCode::EffectCall)
                    && f.calls[pop.a as usize]
                        .inout_slots
                        .iter()
                        .any(|&(_, s)| s == i_slot)
                {
                    break;
                }
            }
            let h_defs: BTreeSet<ValueId> = f.blocks[header_idx].insts.iter().copied().collect();
            let mut header_defs_escape = false;
            for (bi, bb) in f.blocks.iter().enumerate() {
                if bi == header_idx || bi == body_idx {
                    continue;
                }
                for &v in &bb.insts {
                    let op = f.ops[v as usize];
                    let chk = |u: ValueId| h_defs.contains(&u);
                    let hit = match op.opcode {
                        OpCode::Move if op.flags == 0 => chk(op.b),
                        OpCode::Neg | OpCode::Not | OpCode::Ret | OpCode::ClaimWrap => chk(op.a),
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
                        | OpCode::ArrayGet => chk(op.a) || chk(op.b),
                        OpCode::BranchIf => chk(f.branches[op.a as usize].cond),
                        OpCode::Call | OpCode::EffectCall => {
                            f.calls[op.a as usize].args.iter().any(|&a| chk(a))
                        }
                        _ => false,
                    };
                    if hit {
                        header_defs_escape = true;
                        break;
                    }
                }
                if header_defs_escape {
                    break;
                }
            }

            let mut hdr_insts = Vec::new();
            let load_i_hdr = f.ops.len() as ValueId;
            f.ops.push(IrOp {
                opcode: OpCode::Move,
                ty: IrType::I64,
                flags: 1,
                a: i_slot,
                b: 0,
            });
            hdr_insts.push(load_i_hdr);
            let const_lim = const_i64_of(f, limit_vid);
            let cmp4_vid = if let Some(lim_c) = const_lim.filter(|&c| c >= i64::MIN + 3) {
                let cm3_pidx = f.int_pool.len() as u32;
                f.int_pool.push(lim_c - 3);
                let cm3_vid = f.ops.len() as ValueId;
                f.ops.push(IrOp {
                    opcode: OpCode::ConstInt,
                    ty: IrType::I64,
                    flags: 0,
                    a: cm3_pidx,
                    b: 0,
                });
                let pre_ins = f.blocks[pred_idx].insts.len().saturating_sub(1);
                f.blocks[pred_idx].insts.insert(pre_ins, cm3_vid);
                let cv = f.ops.len() as ValueId;
                f.ops.push(IrOp {
                    opcode: OpCode::Lt,
                    ty: IrType::Bool,
                    flags: 0,
                    a: load_i_hdr,
                    b: cm3_vid,
                });
                cv
            } else {
                let c3_pidx = f.int_pool.len() as u32;
                f.int_pool.push(3);
                let c3_vid = f.ops.len() as ValueId;
                f.ops.push(IrOp {
                    opcode: OpCode::ConstInt,
                    ty: IrType::I64,
                    flags: 0,
                    a: c3_pidx,
                    b: 0,
                });
                hdr_insts.push(c3_vid);
                let i_plus_3 = f.ops.len() as ValueId;
                f.ops.push(IrOp {
                    opcode: OpCode::Add,
                    ty: IrType::I64,
                    flags: 0,
                    a: load_i_hdr,
                    b: c3_vid,
                });
                hdr_insts.push(i_plus_3);
                let cv = f.ops.len() as ValueId;
                f.ops.push(IrOp {
                    opcode: OpCode::Lt,
                    ty: IrType::Bool,
                    flags: 0,
                    a: i_plus_3,
                    b: limit_vid,
                });
                cv
            };
            hdr_insts.push(cmp4_vid);
            let u4_else_bb = if init_is_zero
                && !header_defs_escape
                && const_lim.is_some_and(|c| c >= 0 && c % 4 == 0)
            {
                exit_id
            } else {
                header_id
            };
            let br4_idx = f.branches.len() as u32;
            f.branches.push(BranchExtra {
                cond: cmp4_vid,
                then_bb: u4_body_id,
                else_bb: u4_else_bb,
            });
            let br4_vid = f.ops.len() as ValueId;
            f.ops.push(IrOp {
                opcode: OpCode::BranchIf,
                ty: IrType::Void,
                flags: 0,
                a: br4_idx,
                b: 0,
            });
            hdr_insts.push(br4_vid);

            let header_other_loads: Vec<ValueId> = f.blocks[header_idx]
                .insts
                .iter()
                .copied()
                .filter(|&v| {
                    let op = f.ops[v as usize];
                    op.opcode == OpCode::Move && op.flags == 1 && op.a != i_slot
                })
                .collect();
            let mut u4_insts = Vec::with_capacity(body_clone.len() * 4 + 16);

            let base_i_vid = f.ops.len() as ValueId;
            f.ops.push(IrOp {
                opcode: OpCode::Move,
                ty: IrType::I64,
                flags: 1,
                a: i_slot,
                b: 0,
            });
            u4_insts.push(base_i_vid);

            for step in 0i64..4 {
                let step_i_vid = if step == 0 {
                    base_i_vid
                } else {
                    let sp = f.int_pool.len() as u32;
                    f.int_pool.push(step);
                    let sc = f.ops.len() as ValueId;
                    f.ops.push(IrOp {
                        opcode: OpCode::ConstInt,
                        ty: IrType::I64,
                        flags: 0,
                        a: sp,
                        b: 0,
                    });
                    u4_insts.push(sc);
                    let si = f.ops.len() as ValueId;
                    f.ops.push(IrOp {
                        opcode: OpCode::Add,
                        ty: IrType::I64,
                        flags: 0,
                        a: base_i_vid,
                        b: sc,
                    });
                    u4_insts.push(si);
                    si
                };
                let mut vmap: BTreeMap<ValueId, ValueId> = BTreeMap::new();
                vmap.insert(cmp_op.a, step_i_vid);
                for &hlv in &header_other_loads {
                    let hop = f.ops[hlv as usize];
                    let nv = f.ops.len() as ValueId;
                    f.ops.push(hop);
                    u4_insts.push(nv);
                    vmap.insert(hlv, nv);
                }
                let map_v = |u: ValueId, m: &BTreeMap<ValueId, ValueId>| -> ValueId {
                    m.get(&u).copied().unwrap_or(u)
                };
                for &bv in &body_clone {
                    if bv == i_store_vid || bv == inc_vid {
                        continue;
                    }
                    let mut op = f.ops[bv as usize];
                    if op.opcode == OpCode::Move && op.flags == 1 && op.a == i_slot {
                        vmap.insert(bv, step_i_vid);
                        continue;
                    }
                    match op.opcode {
                        OpCode::Move if op.flags == 0 => {
                            op.b = map_v(op.b, &vmap);
                        }
                        OpCode::Neg | OpCode::Not | OpCode::ClaimWrap => {
                            op.a = map_v(op.a, &vmap);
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
                            op.a = map_v(op.a, &vmap);
                            op.b = map_v(op.b, &vmap);
                        }
                        OpCode::Call | OpCode::EffectCall => {
                            let mut call = f.calls[op.a as usize].clone();
                            for a in &mut call.args {
                                *a = map_v(*a, &vmap);
                            }
                            let cidx = f.calls.len() as u32;
                            f.calls.push(call);
                            op.a = cidx;
                        }
                        _ => {}
                    }
                    let nv = f.ops.len() as ValueId;
                    f.ops.push(op);
                    u4_insts.push(nv);
                    vmap.insert(bv, nv);
                }
            }

            // `i_slot = base_i + 4; Jump(u4_hdr_id)`
            let c4_pidx = f.int_pool.len() as u32;
            f.int_pool.push(4);
            let c4_vid = f.ops.len() as ValueId;
            f.ops.push(IrOp {
                opcode: OpCode::ConstInt,
                ty: IrType::I64,
                flags: 0,
                a: c4_pidx,
                b: 0,
            });
            u4_insts.push(c4_vid);
            let next_i = f.ops.len() as ValueId;
            f.ops.push(IrOp {
                opcode: OpCode::Add,
                ty: IrType::I64,
                flags: 0,
                a: base_i_vid,
                b: c4_vid,
            });
            u4_insts.push(next_i);
            let store_i4 = f.ops.len() as ValueId;
            f.ops.push(IrOp {
                opcode: OpCode::Move,
                ty: IrType::I64,
                flags: 0,
                a: i_slot,
                b: next_i,
            });
            u4_insts.push(store_i4);
            let jmp_u4 = f.ops.len() as ValueId;
            f.ops.push(IrOp {
                opcode: OpCode::Jump,
                ty: IrType::Void,
                flags: 0,
                a: u4_hdr_id,
                b: 0,
            });
            u4_insts.push(jmp_u4);

            // Redirect `pred_bb`'s Jump from `header_id` -> `u4_hdr_id`
            if let Some(&pred_jmp) = f.blocks[pred_idx].insts.last() {
                f.ops[pred_jmp as usize].a = u4_hdr_id;
            }
            // Splice `[u4_hdr, u4_body]` right before `header_idx` and renumber BlockIds sequentially
            f.blocks.splice(
                header_idx..header_idx,
                [
                    IrBlock {
                        id: u4_hdr_id,
                        name: format!("u4_hdr_{u4_hdr_id}"),
                        insts: hdr_insts,
                    },
                    IrBlock {
                        id: u4_body_id,
                        name: format!("u4_body_{u4_body_id}"),
                        insts: u4_insts,
                    },
                ],
            );
            let mut id_remap: BTreeMap<BlockId, BlockId> = BTreeMap::new();
            for (new_idx, b) in f.blocks.iter_mut().enumerate() {
                id_remap.insert(b.id, new_idx as BlockId);
                b.id = new_idx as BlockId;
            }
            for op in &mut f.ops {
                if op.opcode == OpCode::Jump {
                    if let Some(&m) = id_remap.get(&op.a) {
                        op.a = m;
                    }
                }
            }
            for br in &mut f.branches {
                if let Some(&t) = id_remap.get(&br.then_bb) {
                    br.then_bb = t;
                }
                if let Some(&e) = id_remap.get(&br.else_bb) {
                    br.else_bb = e;
                }
            }

            already_unrolled_slots.insert(i_slot);
            unrolled += 1;
            did_one = true;
            break;
        }
        if !did_one {
            break;
        }
    }
    unrolled
}

/// 4x dynamic unrolling of counted `while i < limit` loops whose body is a branchless
/// diamond (`header -> body -> {then, else} -> join -> header`), enabling 4x straight-line
/// `CSEL` / `CMOV` execution per loop-latch branch on ARM64 and x86_64.
fn unroll_4x_diamond_loops(f: &mut IrFunction) -> usize {
    let bb_by_id: BTreeMap<BlockId, usize> = f
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    let mut preds: BTreeMap<BlockId, Vec<usize>> = BTreeMap::new();
    for (bi, bb) in f.blocks.iter().enumerate() {
        if let Some(&last_vid) = bb.insts.last() {
            let lop = f.ops[last_vid as usize];
            match lop.opcode {
                OpCode::Jump => preds.entry(lop.a).or_default().push(bi),
                OpCode::BranchIf => {
                    let br = &f.branches[lop.a as usize];
                    preds.entry(br.then_bb).or_default().push(bi);
                    preds.entry(br.else_bb).or_default().push(bi);
                }
                _ => {}
            }
        }
    }

    let is_pure_alu = |op: IrOp, i_slot: u32| -> bool {
        if op.opcode == OpCode::Move {
            return op.a != i_slot;
        }
        matches!(
            op.opcode,
            OpCode::Nop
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
                | OpCode::Eq
                | OpCode::NotEq
                | OpCode::Lt
                | OpCode::LtEq
                | OpCode::Gt
                | OpCode::GtEq
                | OpCode::And
                | OpCode::Or
                | OpCode::Neg
                | OpCode::Not
        ) && op.ty != IrType::F64
    };

    let num_bbs = f.blocks.len();
    for header_idx in 0..num_bbs {
        let header_id = f.blocks[header_idx].id;
        let Some(h_preds) = preds.get(&header_id) else {
            continue;
        };
        if h_preds.len() != 2 {
            continue;
        }
        let Some(&hdr_br_vid) = f.blocks[header_idx].insts.last() else {
            continue;
        };
        let hdr_br_op = f.ops[hdr_br_vid as usize];
        if hdr_br_op.opcode != OpCode::BranchIf {
            continue;
        }
        let hdr_br = f.branches[hdr_br_op.a as usize].clone();
        let Some(&body_idx) = bb_by_id.get(&hdr_br.then_bb) else {
            continue;
        };
        if preds.get(&hdr_br.then_bb).map_or(0, Vec::len) != 1 {
            continue;
        }
        let Some(&body_br_vid) = f.blocks[body_idx].insts.last() else {
            continue;
        };
        let body_br_op = f.ops[body_br_vid as usize];
        if body_br_op.opcode != OpCode::BranchIf {
            continue;
        }
        let d_br = f.branches[body_br_op.a as usize].clone();
        let (Some(&then_idx), Some(&else_idx)) =
            (bb_by_id.get(&d_br.then_bb), bb_by_id.get(&d_br.else_bb))
        else {
            continue;
        };
        if then_idx == else_idx
            || preds.get(&d_br.then_bb).map_or(0, Vec::len) != 1
            || preds.get(&d_br.else_bb).map_or(0, Vec::len) != 1
        {
            continue;
        }
        let (Some(&t_last), Some(&e_last)) = (
            f.blocks[then_idx].insts.last(),
            f.blocks[else_idx].insts.last(),
        ) else {
            continue;
        };
        if f.ops[t_last as usize].opcode != OpCode::Jump
            || f.ops[e_last as usize].opcode != OpCode::Jump
            || f.ops[t_last as usize].a != f.ops[e_last as usize].a
        {
            continue;
        }
        let join_id = f.ops[t_last as usize].a;
        let Some(&join_idx) = bb_by_id.get(&join_id) else {
            continue;
        };
        if preds.get(&join_id).map_or(0, Vec::len) != 2 || !h_preds.contains(&join_idx) {
            continue;
        }
        let pred_idx = if h_preds[0] == join_idx {
            h_preds[1]
        } else {
            h_preds[0]
        };
        if f.blocks[pred_idx].insts.last().is_none_or(|&v| {
            f.ops[v as usize].opcode != OpCode::Jump || f.ops[v as usize].a != header_id
        }) {
            continue;
        }

        let cmp_vid = hdr_br.cond;
        let cmp_op = f.ops[cmp_vid as usize];
        if cmp_op.opcode != OpCode::Lt {
            continue;
        }
        let load_i_op = f.ops[cmp_op.a as usize];
        if load_i_op.opcode != OpCode::Move || load_i_op.flags != 1 {
            continue;
        }
        let i_slot = load_i_op.a;
        let limit_vid = cmp_op.b;

        let loop_bbs = [header_idx, body_idx, then_idx, else_idx, join_idx];
        let loop_defs: BTreeSet<ValueId> = loop_bbs
            .iter()
            .flat_map(|&bi| f.blocks[bi].insts.iter().copied())
            .collect();
        let inv_limit_slot: Option<u32> =
            if loop_defs.contains(&limit_vid) && const_i64_of(f, limit_vid).is_none() {
                let lop = f.ops[limit_vid as usize];
                if lop.opcode == OpCode::Move
                    && lop.flags == 1
                    && lop.a != i_slot
                    && !loop_defs.iter().any(|&dv| {
                        let dop = f.ops[dv as usize];
                        dop.opcode == OpCode::Move && dop.flags == 0 && dop.a == lop.a
                    })
                {
                    Some(lop.a)
                } else {
                    continue;
                }
            } else {
                None
            };

        let header_clean = f.blocks[header_idx].insts.iter().all(|&v| {
            v == hdr_br_vid
                || v == cmp_vid
                || matches!(
                    f.ops[v as usize].opcode,
                    OpCode::Nop | OpCode::ConstInt | OpCode::ConstBool
                )
                || (f.ops[v as usize].opcode == OpCode::Move && f.ops[v as usize].flags == 1)
        });
        if !header_clean {
            continue;
        }
        if f.blocks[body_idx].insts.len() > 20
            || f.blocks[then_idx].insts.len() > 16
            || f.blocks[else_idx].insts.len() > 16
        {
            continue;
        }
        let body_pure = f.blocks[body_idx].insts[..f.blocks[body_idx].insts.len() - 1]
            .iter()
            .all(|&v| is_pure_alu(f.ops[v as usize], i_slot));
        let then_pure = f.blocks[then_idx].insts[..f.blocks[then_idx].insts.len() - 1]
            .iter()
            .all(|&v| is_pure_alu(f.ops[v as usize], i_slot));
        let else_pure = f.blocks[else_idx].insts[..f.blocks[else_idx].insts.len() - 1]
            .iter()
            .all(|&v| is_pure_alu(f.ops[v as usize], i_slot));
        if !body_pure || !then_pure || !else_pure {
            continue;
        }

        let join_insts = &f.blocks[join_idx].insts;
        if join_insts.last().is_none_or(|&v| {
            f.ops[v as usize].opcode != OpCode::Jump || f.ops[v as usize].a != header_id
        }) {
            continue;
        }
        let mut saw_i_inc = false;
        let mut join_clean = true;
        for &jv in &join_insts[..join_insts.len() - 1] {
            let jop = f.ops[jv as usize];
            match jop.opcode {
                OpCode::Nop | OpCode::ConstInt => {}
                OpCode::Move if jop.flags == 1 && jop.a == i_slot => {}
                OpCode::Add if jop.ty == IrType::I64 => {}
                OpCode::Move if jop.flags == 0 && jop.a == i_slot && !saw_i_inc => {
                    let aop = f.ops[jop.b as usize];
                    let is_i_load = |v: ValueId| {
                        v == cmp_op.a
                            || (f.ops[v as usize].opcode == OpCode::Move
                                && f.ops[v as usize].flags == 1
                                && f.ops[v as usize].a == i_slot)
                    };
                    let ok = aop.opcode == OpCode::Add
                        && ((is_i_load(aop.a) && const_i64_of(f, aop.b) == Some(1))
                            || (is_i_load(aop.b) && const_i64_of(f, aop.a) == Some(1)));
                    if !ok {
                        join_clean = false;
                        break;
                    }
                    saw_i_inc = true;
                }
                _ => {
                    join_clean = false;
                    break;
                }
            }
        }
        if !join_clean || !saw_i_inc {
            continue;
        }

        let base_id = (f.blocks.len() as BlockId) + 1000;
        let u4_hdr_id = base_id;
        let u4_latch_id = base_id + 13;
        let rep_ids = |r: u32| -> (BlockId, BlockId, BlockId) {
            let b = base_id + 1 + r * 3;
            (b, b + 1, b + 2)
        };

        let pred_jmp_vid = *f.blocks[pred_idx].insts.last().unwrap();
        f.ops[pred_jmp_vid as usize].a = u4_hdr_id;

        let mut hdr_insts = Vec::new();
        let load_i_hdr = f.ops.len() as ValueId;
        f.ops.push(IrOp {
            opcode: OpCode::Move,
            ty: IrType::I64,
            flags: 1,
            a: i_slot,
            b: 0,
        });
        hdr_insts.push(load_i_hdr);
        let cmp_u4 = if let Some(lim_c) = const_i64_of(f, limit_vid).filter(|&c| c >= i64::MIN + 3)
        {
            let cm3_pidx = f.int_pool.len() as u32;
            f.int_pool.push(lim_c - 3);
            let cm3_vid = f.ops.len() as ValueId;
            f.ops.push(IrOp {
                opcode: OpCode::ConstInt,
                ty: IrType::I64,
                flags: 0,
                a: cm3_pidx,
                b: 0,
            });
            let pre_ins = f.blocks[pred_idx].insts.len().saturating_sub(1);
            f.blocks[pred_idx].insts.insert(pre_ins, cm3_vid);
            let cv = f.ops.len() as ValueId;
            f.ops.push(IrOp {
                opcode: OpCode::Lt,
                ty: IrType::Bool,
                flags: 0,
                a: load_i_hdr,
                b: cm3_vid,
            });
            cv
        } else {
            let eff_lim_vid = if let Some(ls) = inv_limit_slot {
                let lv = f.ops.len() as ValueId;
                f.ops.push(IrOp {
                    opcode: OpCode::Move,
                    ty: IrType::I64,
                    flags: 1,
                    a: ls,
                    b: 0,
                });
                hdr_insts.push(lv);
                lv
            } else {
                limit_vid
            };
            let c3_pidx = f.int_pool.len() as u32;
            f.int_pool.push(3);
            let c3_vid = f.ops.len() as ValueId;
            f.ops.push(IrOp {
                opcode: OpCode::ConstInt,
                ty: IrType::I64,
                flags: 0,
                a: c3_pidx,
                b: 0,
            });
            hdr_insts.push(c3_vid);
            let i_plus_3 = f.ops.len() as ValueId;
            f.ops.push(IrOp {
                opcode: OpCode::Add,
                ty: IrType::I64,
                flags: 0,
                a: load_i_hdr,
                b: c3_vid,
            });
            hdr_insts.push(i_plus_3);
            let cv = f.ops.len() as ValueId;
            f.ops.push(IrOp {
                opcode: OpCode::Lt,
                ty: IrType::Bool,
                flags: 0,
                a: i_plus_3,
                b: eff_lim_vid,
            });
            cv
        };
        hdr_insts.push(cmp_u4);
        let br_u4_idx = f.branches.len() as u32;
        f.branches.push(BranchExtra {
            cond: cmp_u4,
            then_bb: rep_ids(0).0,
            else_bb: header_id,
        });
        let br_u4_vid = f.ops.len() as ValueId;
        f.ops.push(IrOp {
            opcode: OpCode::BranchIf,
            ty: IrType::Void,
            flags: 0,
            a: br_u4_idx,
            b: 0,
        });
        hdr_insts.push(br_u4_vid);

        let orig_hdr_i_loads: Vec<ValueId> = f.blocks[header_idx]
            .insts
            .iter()
            .copied()
            .filter(|&v| {
                let op = f.ops[v as usize];
                op.opcode == OpCode::Move && op.flags == 1 && op.a == i_slot
            })
            .collect();
        let orig_hdr_loads: Vec<ValueId> = f.blocks[header_idx]
            .insts
            .iter()
            .copied()
            .filter(|&v| {
                let op = f.ops[v as usize];
                op.opcode == OpCode::Move && op.flags == 1 && op.a != i_slot
            })
            .collect();
        let orig_body = f.blocks[body_idx].insts[..f.blocks[body_idx].insts.len() - 1].to_vec();
        let orig_then = f.blocks[then_idx].insts[..f.blocks[then_idx].insts.len() - 1].to_vec();
        let orig_else = f.blocks[else_idx].insts[..f.blocks[else_idx].insts.len() - 1].to_vec();

        let clone_pure_seq = |ops: &mut Vec<IrOp>,
                              seq: &[ValueId],
                              vmap: &mut BTreeMap<ValueId, ValueId>,
                              step_i: ValueId|
         -> Vec<ValueId> {
            let mut out = Vec::with_capacity(seq.len());
            for &ov in seq {
                let mut cop = ops[ov as usize];
                if cop.opcode == OpCode::Move && cop.flags == 1 && cop.a == i_slot {
                    vmap.insert(ov, step_i);
                    continue;
                }
                match cop.opcode {
                    OpCode::Move if cop.flags == 0 => {
                        cop.b = vmap.get(&cop.b).copied().unwrap_or(cop.b);
                    }
                    OpCode::Neg | OpCode::Not => {
                        cop.a = vmap.get(&cop.a).copied().unwrap_or(cop.a);
                    }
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
                    | OpCode::And
                    | OpCode::Or => {
                        cop.a = vmap.get(&cop.a).copied().unwrap_or(cop.a);
                        cop.b = vmap.get(&cop.b).copied().unwrap_or(cop.b);
                    }
                    _ => {}
                }
                let nv = ops.len() as ValueId;
                ops.push(cop);
                vmap.insert(ov, nv);
                out.push(nv);
            }
            out
        };

        let mut new_blocks = Vec::with_capacity(14);
        new_blocks.push(IrBlock {
            id: u4_hdr_id,
            name: format!("u4d_hdr_{u4_hdr_id}"),
            insts: hdr_insts,
        });

        for rep in 0..4u32 {
            let (b_id, t_id, e_id) = rep_ids(rep);
            let next_id = if rep < 3 {
                rep_ids(rep + 1).0
            } else {
                u4_latch_id
            };
            let mut vmap: BTreeMap<ValueId, ValueId> = BTreeMap::new();
            let mut b_insts = Vec::with_capacity(orig_hdr_loads.len() + orig_body.len() + 4);
            let base_i_rep = f.ops.len() as ValueId;
            f.ops.push(IrOp {
                opcode: OpCode::Move,
                ty: IrType::I64,
                flags: 1,
                a: i_slot,
                b: 0,
            });
            b_insts.push(base_i_rep);
            let step_i_vid = if rep == 0 {
                base_i_rep
            } else {
                let sp = f.int_pool.len() as u32;
                f.int_pool.push(i64::from(rep));
                let sc = f.ops.len() as ValueId;
                f.ops.push(IrOp {
                    opcode: OpCode::ConstInt,
                    ty: IrType::I64,
                    flags: 0,
                    a: sp,
                    b: 0,
                });
                b_insts.push(sc);
                let si = f.ops.len() as ValueId;
                f.ops.push(IrOp {
                    opcode: OpCode::Add,
                    ty: IrType::I64,
                    flags: 0,
                    a: base_i_rep,
                    b: sc,
                });
                b_insts.push(si);
                si
            };
            for &hil in &orig_hdr_i_loads {
                vmap.insert(hil, step_i_vid);
            }
            b_insts.extend(clone_pure_seq(
                &mut f.ops,
                &orig_hdr_loads,
                &mut vmap,
                step_i_vid,
            ));
            b_insts.extend(clone_pure_seq(
                &mut f.ops, &orig_body, &mut vmap, step_i_vid,
            ));
            let mapped_d_cond = vmap.get(&d_br.cond).copied().unwrap_or(d_br.cond);
            let d_br_idx = f.branches.len() as u32;
            f.branches.push(BranchExtra {
                cond: mapped_d_cond,
                then_bb: t_id,
                else_bb: e_id,
            });
            let d_br_vid = f.ops.len() as ValueId;
            f.ops.push(IrOp {
                opcode: OpCode::BranchIf,
                ty: IrType::Void,
                flags: 0,
                a: d_br_idx,
                b: 0,
            });
            b_insts.push(d_br_vid);

            let mut t_vmap = vmap.clone();
            let mut t_insts = clone_pure_seq(&mut f.ops, &orig_then, &mut t_vmap, step_i_vid);
            let t_jmp = f.ops.len() as ValueId;
            f.ops.push(IrOp {
                opcode: OpCode::Jump,
                ty: IrType::Void,
                flags: 0,
                a: next_id,
                b: 0,
            });
            t_insts.push(t_jmp);

            let mut e_vmap = vmap;
            let mut e_insts = clone_pure_seq(&mut f.ops, &orig_else, &mut e_vmap, step_i_vid);
            let e_jmp = f.ops.len() as ValueId;
            f.ops.push(IrOp {
                opcode: OpCode::Jump,
                ty: IrType::Void,
                flags: 0,
                a: next_id,
                b: 0,
            });
            e_insts.push(e_jmp);

            new_blocks.push(IrBlock {
                id: b_id,
                name: format!("u4d_b_{rep}"),
                insts: b_insts,
            });
            new_blocks.push(IrBlock {
                id: t_id,
                name: format!("u4d_t_{rep}"),
                insts: t_insts,
            });
            new_blocks.push(IrBlock {
                id: e_id,
                name: format!("u4d_e_{rep}"),
                insts: e_insts,
            });
        }

        let mut latch_insts = Vec::new();
        let l_i = f.ops.len() as ValueId;
        f.ops.push(IrOp {
            opcode: OpCode::Move,
            ty: IrType::I64,
            flags: 1,
            a: i_slot,
            b: 0,
        });
        latch_insts.push(l_i);
        let c4_pidx = f.int_pool.len() as u32;
        f.int_pool.push(4);
        let c4_vid = f.ops.len() as ValueId;
        f.ops.push(IrOp {
            opcode: OpCode::ConstInt,
            ty: IrType::I64,
            flags: 0,
            a: c4_pidx,
            b: 0,
        });
        latch_insts.push(c4_vid);
        let next_i4 = f.ops.len() as ValueId;
        f.ops.push(IrOp {
            opcode: OpCode::Add,
            ty: IrType::I64,
            flags: 0,
            a: l_i,
            b: c4_vid,
        });
        latch_insts.push(next_i4);
        let st_i4 = f.ops.len() as ValueId;
        f.ops.push(IrOp {
            opcode: OpCode::Move,
            ty: IrType::I64,
            flags: 0,
            a: i_slot,
            b: next_i4,
        });
        latch_insts.push(st_i4);
        let jmp_hdr = f.ops.len() as ValueId;
        f.ops.push(IrOp {
            opcode: OpCode::Jump,
            ty: IrType::Void,
            flags: 0,
            a: u4_hdr_id,
            b: 0,
        });
        latch_insts.push(jmp_hdr);
        new_blocks.push(IrBlock {
            id: u4_latch_id,
            name: format!("u4d_latch_{u4_latch_id}"),
            insts: latch_insts,
        });

        f.blocks.splice(header_idx..header_idx, new_blocks);
        let mut id_remap: BTreeMap<BlockId, BlockId> = BTreeMap::new();
        for (new_idx, b) in f.blocks.iter_mut().enumerate() {
            id_remap.insert(b.id, new_idx as BlockId);
            b.id = new_idx as BlockId;
        }
        for op in &mut f.ops {
            if op.opcode == OpCode::Jump {
                if let Some(&m) = id_remap.get(&op.a) {
                    op.a = m;
                }
            }
        }
        for br in &mut f.branches {
            if let Some(&t) = id_remap.get(&br.then_bb) {
                br.then_bb = t;
            }
            if let Some(&e) = id_remap.get(&br.else_bb) {
                br.else_bb = e;
            }
        }
        return 1;
    }
    0
}

/// Module-level Dead-Function Elimination (DCE): computes the transitive call graph
/// (including `Call`, `EffectCall`, `VerifyOr` predicates, and `PushHandler` arms)
/// starting from `roots` (e.g. `&["main"]`) and removes all unreachable functions.
/// Returns the number of eliminated functions.
pub fn prune_unreachable_functions(module: &mut IrModule, roots: &[&str]) -> usize {
    let mut edges: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for f in &module.functions {
        let mut callees = Vec::new();
        for bb in &f.blocks {
            for &vid in &bb.insts {
                let op = f.ops[vid as usize];
                match op.opcode {
                    OpCode::Call | OpCode::EffectCall => {
                        callees.push(f.calls[op.a as usize].callee.clone());
                    }
                    OpCode::VerifyOr => {
                        callees.push(f.verifies[op.a as usize].pred_fn.clone());
                    }
                    OpCode::PushHandler => {
                        for arm in &f.handlers[op.a as usize].arms {
                            callees.push(arm.handler_fn.clone());
                        }
                    }
                    _ => {}
                }
            }
        }
        edges.insert(f.name.clone(), callees);
    }

    let mut reachable: BTreeSet<String> = BTreeSet::new();
    let mut worklist: Vec<String> = Vec::new();
    for &r in roots {
        if edges.contains_key(r) && reachable.insert(r.to_string()) {
            worklist.push(r.to_string());
        }
    }
    while let Some(cur) = worklist.pop() {
        if let Some(callees) = edges.get(&cur) {
            for callee in callees {
                if edges.contains_key(callee) && reachable.insert(callee.clone()) {
                    worklist.push(callee.clone());
                }
            }
        }
    }
    if reachable.is_empty() {
        return 0;
    }
    let before = module.functions.len();
    module.functions.retain(|f| reachable.contains(&f.name));
    before - module.functions.len()
}

fn eval_const_calls(module: &mut IrModule) -> usize {
    let const_fns: BTreeSet<String> = module
        .functions
        .iter()
        .filter(|f| f.is_const)
        .map(|f| f.name.clone())
        .collect();
    if const_fns.is_empty() {
        return 0;
    }
    let snapshot = module.clone();
    let mut folded = 0usize;

    for f in &mut module.functions {
        if f.is_shader {
            continue;
        }
        for bb_idx in 0..f.blocks.len() {
            let insts = f.blocks[bb_idx].insts.clone();
            for vid in insts {
                let op = f.ops[vid as usize];
                if op.opcode != OpCode::Call {
                    continue;
                }
                let call = &f.calls[op.a as usize];
                if !const_fns.contains(&call.callee) || !call.inout_slots.is_empty() {
                    continue;
                }
                let mut vm_args = Vec::with_capacity(call.args.len());
                let mut all_const = true;
                for &aid in &call.args {
                    let aop = f.ops[aid as usize];
                    match aop.opcode {
                        OpCode::ConstInt => {
                            vm_args.push(crate::vm::Val::Int(f.int_pool[aop.a as usize]));
                        }
                        OpCode::ConstFloat => {
                            vm_args.push(crate::vm::Val::Float(f.float_pool[aop.a as usize]));
                        }
                        OpCode::ConstBool => {
                            vm_args.push(crate::vm::Val::Bool(aop.a != 0));
                        }
                        _ => {
                            all_const = false;
                            break;
                        }
                    }
                }
                if !all_const {
                    continue;
                }
                let callee = call.callee.clone();
                let mut vm = crate::vm::Vm::new(&snapshot, crate::vm::Timeline::new_live());
                if let Ok((val, _)) = vm.call_fn(&callee, vm_args) {
                    if !vm.timeline.stdout_log.is_empty() {
                        continue;
                    }
                    match val {
                        crate::vm::Val::Int(n) => {
                            let idx = f.int_pool.len() as u32;
                            f.int_pool.push(n);
                            f.ops[vid as usize] = IrOp {
                                opcode: OpCode::ConstInt,
                                ty: IrType::I64,
                                flags: 0,
                                a: idx,
                                b: 0,
                            };
                            folded += 1;
                        }
                        crate::vm::Val::Float(x) if x.is_finite() => {
                            let idx = f.float_pool.len() as u32;
                            f.float_pool.push(x);
                            f.ops[vid as usize] = IrOp {
                                opcode: OpCode::ConstFloat,
                                ty: IrType::F64,
                                flags: 0,
                                a: idx,
                                b: 0,
                            };
                            folded += 1;
                        }
                        crate::vm::Val::Bool(bv) => {
                            f.ops[vid as usize] = IrOp {
                                opcode: OpCode::ConstBool,
                                ty: IrType::Bool,
                                flags: 0,
                                a: u32::from(bv),
                                b: 0,
                            };
                            folded += 1;
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    folded
}

fn is_inlineable_leaf(f: &IrFunction) -> bool {
    if f.name == "main" || f.is_shader || f.blocks.len() != 1 {
        return false;
    }
    let insts = &f.blocks[0].insts;
    if insts.is_empty() || insts.len() > 24 {
        return false;
    }
    let mut ret_count = 0usize;
    for &vid in insts {
        let op = f.ops[vid as usize];
        match op.opcode {
            OpCode::Nop
            | OpCode::Param
            | OpCode::ConstInt
            | OpCode::ConstFloat
            | OpCode::ConstBool
            | OpCode::Move
            | OpCode::Neg
            | OpCode::Not
            | OpCode::Add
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
            | OpCode::Shr => {}
            OpCode::Ret => ret_count += 1,
            _ => return false,
        }
    }
    ret_count == 1 && f.ops[*insts.last().unwrap() as usize].opcode == OpCode::Ret
}

fn inline_leaf_calls(module: &mut IrModule) -> usize {
    let leaves: BTreeMap<String, IrFunction> = module
        .functions
        .iter()
        .filter(|f| is_inlineable_leaf(f))
        .map(|f| (f.name.clone(), f.clone()))
        .collect();
    if leaves.is_empty() {
        return 0;
    }

    let mut total_inlined = 0usize;
    for caller in &mut module.functions {
        if caller.is_shader {
            continue;
        }
        let mut aliases: BTreeMap<ValueId, ValueId> = BTreeMap::new();
        let mut did_inline = false;

        for bi in 0..caller.blocks.len() {
            let old_insts = std::mem::take(&mut caller.blocks[bi].insts);
            let mut new_insts = Vec::with_capacity(old_insts.len());

            for vid in old_insts {
                let op = caller.ops[vid as usize];
                if op.opcode == OpCode::Call {
                    let call = caller.calls[op.a as usize].clone();
                    if call.callee != caller.name && call.inout_slots.is_empty() {
                        if let Some(callee) = leaves.get(&call.callee) {
                            if call.args.len() == callee.params.len() {
                                let slot_base = caller.num_locals;
                                caller.num_locals += callee.num_locals;
                                let mut vmap: BTreeMap<ValueId, ValueId> = BTreeMap::new();
                                let mut ret_mapped: Option<ValueId> = None;

                                for &cvid in &callee.blocks[0].insts {
                                    let cop = callee.ops[cvid as usize];
                                    match cop.opcode {
                                        OpCode::Nop => {}
                                        OpCode::Param => {
                                            let arg_v = call.args[cop.a as usize];
                                            let resolved =
                                                aliases.get(&arg_v).copied().unwrap_or(arg_v);
                                            vmap.insert(cvid, resolved);
                                        }
                                        OpCode::ConstInt => {
                                            let pidx = caller.int_pool.len() as u32;
                                            caller.int_pool.push(callee.int_pool[cop.a as usize]);
                                            let nid = caller.ops.len() as ValueId;
                                            caller.ops.push(IrOp {
                                                opcode: OpCode::ConstInt,
                                                ty: cop.ty,
                                                flags: 0,
                                                a: pidx,
                                                b: 0,
                                            });
                                            new_insts.push(nid);
                                            vmap.insert(cvid, nid);
                                        }
                                        OpCode::ConstFloat => {
                                            let pidx = caller.float_pool.len() as u32;
                                            caller
                                                .float_pool
                                                .push(callee.float_pool[cop.a as usize]);
                                            let nid = caller.ops.len() as ValueId;
                                            caller.ops.push(IrOp {
                                                opcode: OpCode::ConstFloat,
                                                ty: cop.ty,
                                                flags: 0,
                                                a: pidx,
                                                b: 0,
                                            });
                                            new_insts.push(nid);
                                            vmap.insert(cvid, nid);
                                        }
                                        OpCode::ConstBool => {
                                            let nid = caller.ops.len() as ValueId;
                                            caller.ops.push(cop);
                                            new_insts.push(nid);
                                            vmap.insert(cvid, nid);
                                        }
                                        OpCode::Move => {
                                            let nid = caller.ops.len() as ValueId;
                                            let new_b =
                                                if cop.flags == 0 { vmap[&cop.b] } else { 0 };
                                            caller.ops.push(IrOp {
                                                opcode: OpCode::Move,
                                                ty: cop.ty,
                                                flags: cop.flags,
                                                a: cop.a + slot_base,
                                                b: new_b,
                                            });
                                            new_insts.push(nid);
                                            vmap.insert(cvid, nid);
                                        }
                                        OpCode::Neg | OpCode::Not => {
                                            let nid = caller.ops.len() as ValueId;
                                            caller.ops.push(IrOp {
                                                opcode: cop.opcode,
                                                ty: cop.ty,
                                                flags: cop.flags,
                                                a: vmap[&cop.a],
                                                b: 0,
                                            });
                                            new_insts.push(nid);
                                            vmap.insert(cvid, nid);
                                        }
                                        OpCode::Ret => {
                                            ret_mapped = Some(vmap[&cop.a]);
                                        }
                                        _ => {
                                            // Binary arithmetic / comparison / bitwise / logical
                                            let nid = caller.ops.len() as ValueId;
                                            caller.ops.push(IrOp {
                                                opcode: cop.opcode,
                                                ty: cop.ty,
                                                flags: cop.flags,
                                                a: vmap[&cop.a],
                                                b: vmap[&cop.b],
                                            });
                                            new_insts.push(nid);
                                            vmap.insert(cvid, nid);
                                        }
                                    }
                                }
                                if let Some(rv) = ret_mapped {
                                    caller.ops[vid as usize] = IrOp {
                                        opcode: OpCode::Nop,
                                        ty: IrType::Void,
                                        flags: 0,
                                        a: 0,
                                        b: 0,
                                    };
                                    aliases.insert(vid, rv);
                                    did_inline = true;
                                    total_inlined += 1;
                                    continue;
                                }
                            }
                        }
                    }
                }
                new_insts.push(vid);
            }
            caller.blocks[bi].insts = new_insts;
        }

        if did_inline {
            let resolve_inlined = |mut v: ValueId| -> ValueId {
                while let Some(&next) = aliases.get(&v) {
                    if next == v {
                        break;
                    }
                    v = next;
                }
                v
            };
            for vid in 0..caller.ops.len() {
                let mut op = caller.ops[vid];
                match op.opcode {
                    OpCode::Neg
                    | OpCode::Not
                    | OpCode::ClaimWrap
                    | OpCode::FieldGet
                    | OpCode::VariantTagEq
                    | OpCode::Ret => {
                        op.a = resolve_inlined(op.a);
                    }
                    OpCode::Move if op.flags == 0 => {
                        op.b = resolve_inlined(op.b);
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
                        op.a = resolve_inlined(op.a);
                        op.b = resolve_inlined(op.b);
                    }
                    OpCode::Call | OpCode::EffectCall => {
                        for arg in &mut caller.calls[op.a as usize].args {
                            *arg = resolve_inlined(*arg);
                        }
                    }
                    OpCode::BranchIf => {
                        let br = &mut caller.branches[op.a as usize];
                        br.cond = resolve_inlined(br.cond);
                    }
                    OpCode::VerifyOr => {
                        let v = &mut caller.verifies[op.a as usize];
                        v.claim = resolve_inlined(v.claim);
                        for c in &mut v.captures {
                            *c = resolve_inlined(*c);
                        }
                        v.fallback = resolve_inlined(v.fallback);
                    }
                    OpCode::PushHandler => {
                        for arm in &mut caller.handlers[op.a as usize].arms {
                            for c in &mut arm.captures {
                                *c = resolve_inlined(*c);
                            }
                        }
                    }
                    OpCode::StructInit => {
                        for (_, fv) in &mut caller.structs[op.a as usize].fields {
                            *fv = resolve_inlined(*fv);
                        }
                    }
                    OpCode::ArrayLit => {
                        for ev in &mut caller.arrays[op.a as usize] {
                            *ev = resolve_inlined(*ev);
                        }
                    }
                    _ => {}
                }
                caller.ops[vid] = op;
            }
        }
    }
    total_inlined
}

fn is_inlineable_multi_block(f: &IrFunction) -> bool {
    if f.name == "main"
        || f.is_shader
        || f.name.starts_with("test_")
        || f.name.starts_with("__")
        || f.blocks.len() <= 1
        || f.blocks.len() > 16
    {
        return false;
    }
    let live_ops: usize = f.blocks.iter().map(|b| b.insts.len()).sum();
    if live_ops == 0 || live_ops > 80 {
        return false;
    }
    for bb in &f.blocks {
        for &vid in &bb.insts {
            let op = f.ops[vid as usize];
            match op.opcode {
                OpCode::VerifyOr
                | OpCode::PushHandler
                | OpCode::PopHandler
                | OpCode::EffectCall
                | OpCode::ArrayLit
                | OpCode::StructInit
                | OpCode::FieldGet
                | OpCode::VariantTagEq => return false,
                OpCode::Call => {
                    let c = &f.calls[op.a as usize];
                    // Only inline functions that don't call themselves or non-intrinsic helpers
                    // (except stack-backed arena/place intrinsics).
                    if c.callee == f.name
                        || !matches!(
                            c.callee.as_str(),
                            "arena_new"
                                | "arena_push"
                                | "arena_get"
                                | "arena_set"
                                | "arena_len"
                                | "arena_cap"
                                | "arena_reset"
                                | "arena_free"
                                | "place_sram"
                                | "place_dram"
                                | "place_push"
                                | "place_get"
                                | "place_set"
                                | "place_len"
                                | "place_cap"
                                | "place_reset"
                                | "place_free"
                        )
                    {
                        return false;
                    }
                }
                _ => {}
            }
        }
    }
    true
}

/// Multi-block function inliner: splits caller basic blocks at eligible call sites, clones the
/// callee's CFG with remapped `BlockId`s/`ValueId`s/local slots, and routes callee `Ret`s to the
/// post-call continuation block. Enables downstream constant propagation and loop unrolling!
fn inline_multi_block_calls(module: &mut IrModule) -> usize {
    let mut total_inlined = 0usize;
    // Two rounds allow 2-level call chains (e.g. `reduce_arena -> run_frame -> main`).
    for _round in 0..2 {
        let candidates: BTreeMap<String, IrFunction> = module
            .functions
            .iter()
            .filter(|f| is_inlineable_multi_block(f))
            .map(|f| (f.name.clone(), f.clone()))
            .collect();
        if candidates.is_empty() {
            break;
        }
        let mut round_inlined = 0usize;
        for caller in &mut module.functions {
            if caller.is_shader {
                continue;
            }
            // Limit per-caller inline count to avoid code-size blowup.
            for _ in 0..8 {
                let mut found: Option<(usize, usize, ValueId, String, Vec<ValueId>)> = None;
                for (bi, bb) in caller.blocks.iter().enumerate() {
                    for (pos, &vid) in bb.insts.iter().enumerate() {
                        let op = caller.ops[vid as usize];
                        if op.opcode == OpCode::Call {
                            let c = &caller.calls[op.a as usize];
                            if c.callee != caller.name && c.inout_slots.is_empty() {
                                if let Some(callee) = candidates.get(&c.callee) {
                                    if c.args.len() == callee.params.len() {
                                        found =
                                            Some((bi, pos, vid, c.callee.clone(), c.args.clone()));
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    if found.is_some() {
                        break;
                    }
                }
                let Some((bi, pos, call_vid, callee_name, call_args)) = found else {
                    break;
                };
                let callee = &candidates[&callee_name];
                let ret_ty = caller.ops[call_vid as usize].ty;
                let ret_slot = caller.num_locals;
                caller.num_locals += 1;
                let slot_base = caller.num_locals;
                caller.num_locals += callee.num_locals;

                // Assign sequential `BlockId`s matching `caller.blocks` indices (`blocks[id].id == id` invariant!).
                let mut next_bb_id = caller.blocks.len() as BlockId;
                let mut bb_map: BTreeMap<BlockId, BlockId> = BTreeMap::new();
                for cbb in &callee.blocks {
                    if !cbb.insts.is_empty() {
                        bb_map.insert(cbb.id, next_bb_id);
                        next_bb_id += 1;
                    }
                }
                let post_bb_id = next_bb_id;
                let Some(&callee_entry_id) = bb_map.get(&callee.blocks[0].id) else {
                    break;
                };

                // Split `caller.blocks[bi]` at `pos`
                let tail_insts = caller.blocks[bi].insts.split_off(pos + 1);
                caller.blocks[bi].insts.pop(); // remove `call_vid`
                let jmp_entry_vid = caller.ops.len() as ValueId;
                caller.ops.push(IrOp {
                    opcode: OpCode::Jump,
                    ty: IrType::Void,
                    flags: 0,
                    a: callee_entry_id,
                    b: 0,
                });
                caller.blocks[bi].insts.push(jmp_entry_vid);

                // Clone callee blocks into `caller`
                let mut vmap: BTreeMap<ValueId, ValueId> = BTreeMap::new();
                for (cvid_u, cop) in callee.ops.iter().enumerate() {
                    if cop.opcode == OpCode::Param && (cop.a as usize) < call_args.len() {
                        vmap.insert(cvid_u as ValueId, call_args[cop.a as usize]);
                    }
                }
                // Pre-assign `ValueId`s for every live instruction in `callee` so cross-block SSA
                // refs (including forward references) remap cleanly in one pass.
                for cbb in &callee.blocks {
                    for &cvid in &cbb.insts {
                        let cop = callee.ops[cvid as usize];
                        if cop.opcode != OpCode::Param {
                            let nv = caller.ops.len() as ValueId;
                            caller.ops.push(IrOp {
                                opcode: OpCode::Nop,
                                ty: cop.ty,
                                flags: 0,
                                a: 0,
                                b: 0,
                            });
                            vmap.insert(cvid, nv);
                        }
                    }
                }
                let map_v = |u: ValueId, m: &BTreeMap<ValueId, ValueId>| -> ValueId {
                    m.get(&u).copied().unwrap_or(u)
                };

                let mut new_blocks: Vec<IrBlock> = Vec::with_capacity(callee.blocks.len() + 1);
                for cbb in &callee.blocks {
                    let Some(&new_bid) = bb_map.get(&cbb.id) else {
                        continue;
                    };
                    let mut b_insts = Vec::with_capacity(cbb.insts.len() + 1);
                    for &cvid in &cbb.insts {
                        let mut cop = callee.ops[cvid as usize];
                        if cop.opcode == OpCode::Param {
                            continue;
                        }
                        let nv = vmap[&cvid];
                        match cop.opcode {
                            OpCode::ConstInt => {
                                let pidx = caller.int_pool.len() as u32;
                                caller.int_pool.push(callee.int_pool[cop.a as usize]);
                                cop.a = pidx;
                            }
                            OpCode::ConstFloat => {
                                let pidx = caller.float_pool.len() as u32;
                                caller.float_pool.push(callee.float_pool[cop.a as usize]);
                                cop.a = pidx;
                            }
                            OpCode::ConstStr => {
                                let pidx = caller.str_pool.len() as u32;
                                caller
                                    .str_pool
                                    .push(callee.str_pool[cop.a as usize].clone());
                                cop.a = pidx;
                            }
                            OpCode::Move => {
                                cop.a += slot_base;
                                if cop.flags == 0 {
                                    cop.b = map_v(cop.b, &vmap);
                                }
                            }
                            OpCode::Neg | OpCode::Not | OpCode::ClaimWrap => {
                                cop.a = map_v(cop.a, &vmap);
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
                                cop.a = map_v(cop.a, &vmap);
                                cop.b = map_v(cop.b, &vmap);
                            }
                            OpCode::Call => {
                                let mut c = callee.calls[cop.a as usize].clone();
                                for a in &mut c.args {
                                    *a = map_v(*a, &vmap);
                                }
                                for (_, slot) in &mut c.inout_slots {
                                    *slot += slot_base;
                                }
                                let cidx = caller.calls.len() as u32;
                                caller.calls.push(c);
                                cop.a = cidx;
                            }
                            OpCode::Jump => {
                                cop.a = bb_map[&cop.a];
                            }
                            OpCode::BranchIf => {
                                let br = &callee.branches[cop.a as usize];
                                let bidx = caller.branches.len() as u32;
                                caller.branches.push(BranchExtra {
                                    cond: map_v(br.cond, &vmap),
                                    then_bb: bb_map[&br.then_bb],
                                    else_bb: bb_map[&br.else_bb],
                                });
                                cop.a = bidx;
                            }
                            OpCode::Ret => {
                                // Store return value into `ret_slot` and jump to `post_bb_id`
                                caller.ops[nv as usize] = IrOp {
                                    opcode: OpCode::Move,
                                    ty: ret_ty,
                                    flags: 0,
                                    a: ret_slot,
                                    b: map_v(cop.a, &vmap),
                                };
                                b_insts.push(nv);
                                let jv = caller.ops.len() as ValueId;
                                caller.ops.push(IrOp {
                                    opcode: OpCode::Jump,
                                    ty: IrType::Void,
                                    flags: 0,
                                    a: post_bb_id,
                                    b: 0,
                                });
                                b_insts.push(jv);
                                continue;
                            }
                            OpCode::RetVoid => {
                                caller.ops[nv as usize] = IrOp {
                                    opcode: OpCode::Jump,
                                    ty: IrType::Void,
                                    flags: 0,
                                    a: post_bb_id,
                                    b: 0,
                                };
                                b_insts.push(nv);
                                continue;
                            }
                            _ => {}
                        }
                        caller.ops[nv as usize] = cop;
                        b_insts.push(nv);
                    }
                    new_blocks.push(IrBlock {
                        id: new_bid,
                        name: format!("inl_{new_bid}"),
                        insts: b_insts,
                    });
                }

                // Build `post_bb` loading `ret_slot` into `call_vid` (reusing `call_vid` directly
                // so ALL existing references to `call_vid` in `caller` stay valid without rewriting!)
                caller.ops[call_vid as usize] = IrOp {
                    opcode: OpCode::Move,
                    ty: ret_ty,
                    flags: 1,
                    a: ret_slot,
                    b: 0,
                };
                let mut post_insts = Vec::with_capacity(tail_insts.len() + 1);
                post_insts.push(call_vid);
                post_insts.extend(tail_insts);
                new_blocks.push(IrBlock {
                    id: post_bb_id,
                    name: format!("post_{post_bb_id}"),
                    insts: post_insts,
                });

                // Insert `new_blocks` directly after `bi` and renumber `BlockId`s sequentially
                // (`0..len`) so RPO / dominance order and `blocks[id].id == id` stay 100% intact!
                let insert_at = bi + 1;
                caller.blocks.splice(insert_at..insert_at, new_blocks);
                let mut id_remap: BTreeMap<BlockId, BlockId> = BTreeMap::new();
                for (new_idx, b) in caller.blocks.iter_mut().enumerate() {
                    id_remap.insert(b.id, new_idx as BlockId);
                    b.id = new_idx as BlockId;
                }
                for op in &mut caller.ops {
                    if op.opcode == OpCode::Jump {
                        if let Some(&mapped) = id_remap.get(&op.a) {
                            op.a = mapped;
                        }
                    }
                }
                for br in &mut caller.branches {
                    if let Some(&t) = id_remap.get(&br.then_bb) {
                        br.then_bb = t;
                    }
                    if let Some(&e) = id_remap.get(&br.else_bb) {
                        br.else_bb = e;
                    }
                }
                round_inlined += 1;
                total_inlined += 1;
            }
        }
        if round_inlined == 0 {
            break;
        }
    }
    total_inlined
}

pub fn optimize_fn(f: &mut IrFunction) -> OptStats {
    let mut stats = OptStats::default();

    // Pass 0: Global single-assignment constant slot propagation (`slot = ConstInt(c)` with no
    // other stores to `slot` anywhere in `f` -> replace all `Move(flags=1, slot)` with `ConstInt(c)`).
    // Enables cross-block constant folding & loop unrolling after multi-block inlining!
    let mut slot_store_count: BTreeMap<u32, usize> = BTreeMap::new();
    let mut slot_const_val: BTreeMap<u32, i64> = BTreeMap::new();
    let mut inout_slots_used: BTreeSet<u32> = BTreeSet::new();
    for bb in &f.blocks {
        for &vid in &bb.insts {
            let op = f.ops[vid as usize];
            if op.opcode == OpCode::Move && op.flags == 0 {
                *slot_store_count.entry(op.a).or_insert(0) += 1;
                if let Some(c) = const_i64_of(f, op.b) {
                    slot_const_val.insert(op.a, c);
                }
            } else if matches!(op.opcode, OpCode::Call | OpCode::EffectCall) {
                for &(_, s) in &f.calls[op.a as usize].inout_slots {
                    inout_slots_used.insert(s);
                }
            }
        }
    }
    for bb in &f.blocks {
        for &vid in &bb.insts {
            let op = f.ops[vid as usize];
            if op.opcode == OpCode::Move
                && op.flags == 1
                && slot_store_count.get(&op.a).copied().unwrap_or(0) == 1
                && !inout_slots_used.contains(&op.a)
            {
                if let Some(&c) = slot_const_val.get(&op.a) {
                    let pidx = f.int_pool.len() as u32;
                    f.int_pool.push(c);
                    f.ops[vid as usize] = IrOp {
                        opcode: OpCode::ConstInt,
                        ty: IrType::I64,
                        flags: 0,
                        a: pidx,
                        b: 0,
                    };
                    stats.folded_constants += 1;
                }
            }
        }
    }

    // Pass 1 & 2: Constant folding + algebraic identities (`x + 0`, `x * 1`, `x * 0`, `x / 1`)
    // Only fold pure single-block or intra-block SSA expressions cleanly via alias forwarding
    let mut alias_of: Vec<ValueId> = (0..f.ops.len() as ValueId).collect();
    let resolve = |mut v: ValueId, map: &[ValueId]| -> ValueId {
        while (v as usize) < map.len() && map[v as usize] != v {
            v = map[v as usize];
        }
        v
    };

    // Pass 1a: Whole-function forwarding for single-assignment entry-block (`bb0`) immutable slots.
    // Any local slot written once in `bb0` (never written in `bb1..` and never passed `inout`)
    // dominates all blocks, allowing loop headers/bodies to see hoisted constants & params directly!
    if !f.blocks.is_empty() {
        let mut store_counts: BTreeMap<u32, usize> = BTreeMap::new();
        let mut bb0_store_val: BTreeMap<u32, (usize, ValueId)> = BTreeMap::new();
        let mut inout_mutated: BTreeSet<u32> = BTreeSet::new();
        for (pi, (_, _, is_inout)) in f.params.iter().enumerate() {
            if *is_inout {
                inout_mutated.insert(pi as u32);
            }
        }
        for (bi, bb) in f.blocks.iter().enumerate() {
            for (ii, &vid) in bb.insts.iter().enumerate() {
                let op = f.ops[vid as usize];
                if op.opcode == OpCode::Move && op.flags == 0 {
                    *store_counts.entry(op.a).or_insert(0) += 1;
                    if bi == 0 {
                        bb0_store_val.insert(op.a, (ii, op.b));
                    }
                } else if matches!(op.opcode, OpCode::Call | OpCode::EffectCall) {
                    for &(_, s) in &f.calls[op.a as usize].inout_slots {
                        inout_mutated.insert(s);
                    }
                }
            }
        }
        for (bi, bb) in f.blocks.iter().enumerate() {
            for (ii, &vid) in bb.insts.iter().enumerate() {
                let op = f.ops[vid as usize];
                if op.opcode == OpCode::Move
                    && op.flags == 1
                    && store_counts.get(&op.a) == Some(&1)
                    && !inout_mutated.contains(&op.a)
                {
                    if let Some(&(st_ii, val_vid)) = bb0_store_val.get(&op.a) {
                        if bi > 0 || ii > st_ii {
                            alias_of[vid as usize] = resolve(val_vid, &alias_of);
                            stats.forwarded_loads += 1;
                        }
                    }
                }
            }
        }
    }

    let mut known_zero: Vec<u64> = vec![0; f.ops.len()];
    let mut pending_bitor_inserts: Vec<(ValueId, ValueId)> = Vec::new();

    for vid in 0..f.ops.len() {
        let mut op = f.ops[vid];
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
            if op.opcode == OpCode::Neg {
                if let Some(va) = ca {
                    let pidx = f.int_pool.len() as u32;
                    f.int_pool.push(va.wrapping_neg());
                    f.ops[vid] = IrOp {
                        opcode: OpCode::ConstInt,
                        ty: IrType::I64,
                        flags: 0,
                        a: pidx,
                        b: 0,
                    };
                    stats.folded_constants += 1;
                    continue;
                }
            }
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
                } else if let Some(vb) = cb.filter(|&v| v > 2 && (v & (v - 1)) == 0) {
                    // Strength reduction: `x * 2^k -> x << k`
                    let shift = vb.trailing_zeros() as i64;
                    let pidx = f.int_pool.len() as u32;
                    f.int_pool.push(shift);
                    let shift_vid = f.ops.len() as u32;
                    f.ops.push(IrOp {
                        opcode: OpCode::ConstInt,
                        ty: IrType::I64,
                        flags: 0,
                        a: pidx,
                        b: 0,
                    });
                    alias_of.push(shift_vid);
                    f.blocks[0].insts.insert(0, shift_vid);
                    f.ops[vid] = IrOp {
                        opcode: OpCode::Shl,
                        ty: op.ty,
                        flags: 0,
                        a: op.a,
                        b: shift_vid,
                    };
                    stats.algebraic_rewrites += 1;
                } else if let Some(va) = ca.filter(|&v| v > 2 && (v & (v - 1)) == 0) {
                    let shift = va.trailing_zeros() as i64;
                    let pidx = f.int_pool.len() as u32;
                    f.int_pool.push(shift);
                    let shift_vid = f.ops.len() as u32;
                    f.ops.push(IrOp {
                        opcode: OpCode::ConstInt,
                        ty: IrType::I64,
                        flags: 0,
                        a: pidx,
                        b: 0,
                    });
                    alias_of.push(shift_vid);
                    f.blocks[0].insts.insert(0, shift_vid);
                    f.ops[vid] = IrOp {
                        opcode: OpCode::Shl,
                        ty: op.ty,
                        flags: 0,
                        a: op.b,
                        b: shift_vid,
                    };
                    stats.algebraic_rewrites += 1;
                }
            } else if op.opcode == OpCode::Add && cb == Some(0) {
                alias_of[vid] = op.a;
                stats.algebraic_rewrites += 1;
            } else if op.opcode == OpCode::Add && ca == Some(0) {
                alias_of[vid] = op.b;
                stats.algebraic_rewrites += 1;
            } else if op.opcode == OpCode::Sub && cb == Some(0) {
                alias_of[vid] = op.a;
                stats.algebraic_rewrites += 1;
            } else if (op.opcode == OpCode::Sub || op.opcode == OpCode::BitXor) && op.a == op.b {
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
            } else if matches!(op.opcode, OpCode::BitOr | OpCode::Shl | OpCode::Shr)
                && cb == Some(0)
            {
                alias_of[vid] = op.a;
                stats.algebraic_rewrites += 1;
            } else if op.opcode == OpCode::BitAnd && (cb == Some(0) || ca == Some(0)) {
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
                } else if let Some(c1) = ca {
                    // Fold `C1 - (x + C2) => (C1 - C2) - x`
                    let rhs_op = f.ops[op.b as usize];
                    if rhs_op.opcode == OpCode::Add && rhs_op.ty == IrType::I64 {
                        if let Some(c2) = const_i64_of(f, rhs_op.b) {
                            let pidx = f.int_pool.len() as u32;
                            f.int_pool.push(c1.wrapping_sub(c2));
                            let cvid = f.ops.len() as u32;
                            f.ops.push(IrOp {
                                opcode: OpCode::ConstInt,
                                ty: IrType::I64,
                                flags: 0,
                                a: pidx,
                                b: 0,
                            });
                            alias_of.push(cvid);
                            f.blocks[0].insts.insert(0, cvid);
                            f.ops[vid] = IrOp {
                                opcode: OpCode::Sub,
                                ty: IrType::I64,
                                flags: 0,
                                a: cvid,
                                b: rhs_op.a,
                            };
                            stats.algebraic_rewrites += 1;
                        } else if let Some(c2) = const_i64_of(f, rhs_op.a) {
                            let pidx = f.int_pool.len() as u32;
                            f.int_pool.push(c1.wrapping_sub(c2));
                            let cvid = f.ops.len() as u32;
                            f.ops.push(IrOp {
                                opcode: OpCode::ConstInt,
                                ty: IrType::I64,
                                flags: 0,
                                a: pidx,
                                b: 0,
                            });
                            alias_of.push(cvid);
                            f.blocks[0].insts.insert(0, cvid);
                            f.ops[vid] = IrOp {
                                opcode: OpCode::Sub,
                                ty: IrType::I64,
                                flags: 0,
                                a: cvid,
                                b: rhs_op.b,
                            };
                            stats.algebraic_rewrites += 1;
                        }
                    }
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
                } else if cb == Some(-1) {
                    alias_of[vid] = op.a;
                    stats.algebraic_rewrites += 1;
                } else if ca == Some(-1) {
                    alias_of[vid] = op.b;
                    stats.algebraic_rewrites += 1;
                } else if op.a == op.b {
                    alias_of[vid] = op.a;
                    stats.algebraic_rewrites += 1;
                } else if let Some(mask) = cb {
                    // 1. Known-zero-bits identities:
                    //    - `x & mask == x` if every 0-bit of `mask` is already known zero in `x`
                    //    - `(-1 ^ x) & mask == mask` if every 1-bit of `mask` is known zero in `x`
                    // 2. Shift-mask absorption: `((u & M1) >> sh) & M2 -> (u >> sh) & M2`
                    // 3. `(x ^ C1) & mask` / `(x | C1) & mask` -> `x & mask` when `(C1 & mask) == 0`
                    let kz_a = known_zero.get(op.a as usize).copied().unwrap_or(0);
                    let lhs = f.ops[op.a as usize];
                    let neg_inner = if lhs.opcode == OpCode::BitXor
                        && const_i64_of(f, lhs.a) == Some(-1)
                    {
                        Some(resolve(lhs.b, &alias_of))
                    } else if lhs.opcode == OpCode::BitXor && const_i64_of(f, lhs.b) == Some(-1) {
                        Some(resolve(lhs.a, &alias_of))
                    } else {
                        None
                    };
                    if ((!(mask as u64)) & !kz_a) == 0 {
                        alias_of[vid] = op.a;
                        stats.algebraic_rewrites += 1;
                    } else if let Some(x) = neg_inner.filter(|&x| {
                        let kzx = known_zero.get(x as usize).copied().unwrap_or(0);
                        ((mask as u64) & !kzx) == 0
                    }) {
                        let _ = x;
                        alias_of[vid] = op.b;
                        stats.algebraic_rewrites += 1;
                    } else if lhs.opcode == OpCode::Shr {
                        let sh_src = resolve(lhs.a, &alias_of);
                        if let (Some(sh), true) = (
                            const_i64_of(f, lhs.b).filter(|&s| (1..64).contains(&s)),
                            f.ops[sh_src as usize].opcode == OpCode::BitAnd,
                        ) {
                            let inner_and = f.ops[sh_src as usize];
                            let (u_vid, m1_opt) = if let Some(c1) = const_i64_of(f, inner_and.b) {
                                (resolve(inner_and.a, &alias_of), Some(c1))
                            } else if let Some(c1) = const_i64_of(f, inner_and.a) {
                                (resolve(inner_and.b, &alias_of), Some(c1))
                            } else {
                                (sh_src, None)
                            };
                            if let Some(c1) = m1_opt {
                                let sh_u = sh as u32;
                                let m2_u = mask as u64;
                                let m1_u = c1 as u64;
                                let sign_safe = (m2_u >> (64 - sh_u)) == 0 || (m1_u >> 63) == 1;
                                if sign_safe && ((m2_u << sh_u) & !m1_u) == 0 {
                                    let new_shr = f.ops.len() as ValueId;
                                    f.ops.push(IrOp {
                                        opcode: OpCode::Shr,
                                        ty: IrType::I64,
                                        flags: 0,
                                        a: u_vid,
                                        b: lhs.b,
                                    });
                                    alias_of.push(new_shr);
                                    known_zero.push(0);
                                    pending_bitor_inserts.push((vid as ValueId, new_shr));
                                    f.ops[vid].a = new_shr;
                                    stats.algebraic_rewrites += 1;
                                }
                            }
                        }
                    } else if matches!(lhs.opcode, OpCode::BitXor | OpCode::BitOr) {
                        if const_i64_of(f, lhs.b).is_some_and(|c1| (c1 & mask) == 0) {
                            f.ops[vid].a = lhs.a;
                            stats.algebraic_rewrites += 1;
                        } else if const_i64_of(f, lhs.a).is_some_and(|c1| (c1 & mask) == 0) {
                            f.ops[vid].a = lhs.b;
                            stats.algebraic_rewrites += 1;
                        }
                    }
                } else if let Some(mask) = ca {
                    let kz_b = known_zero.get(op.b as usize).copied().unwrap_or(0);
                    let rhs = f.ops[op.b as usize];
                    let neg_inner = if rhs.opcode == OpCode::BitXor
                        && const_i64_of(f, rhs.a) == Some(-1)
                    {
                        Some(resolve(rhs.b, &alias_of))
                    } else if rhs.opcode == OpCode::BitXor && const_i64_of(f, rhs.b) == Some(-1) {
                        Some(resolve(rhs.a, &alias_of))
                    } else {
                        None
                    };
                    if ((!(mask as u64)) & !kz_b) == 0 {
                        alias_of[vid] = op.b;
                        stats.algebraic_rewrites += 1;
                    } else if neg_inner.is_some_and(|x| {
                        let kzx = known_zero.get(x as usize).copied().unwrap_or(0);
                        ((mask as u64) & !kzx) == 0
                    }) {
                        alias_of[vid] = op.a;
                        stats.algebraic_rewrites += 1;
                    }
                }
            } else if op.opcode == OpCode::BitOr {
                if cb == Some(0) || op.a == op.b {
                    alias_of[vid] = op.a;
                    stats.algebraic_rewrites += 1;
                } else if ca == Some(0) {
                    alias_of[vid] = op.b;
                    stats.algebraic_rewrites += 1;
                } else {
                    // Distributive factoring: `(ua & M) | (ub & M) -> (ua | ub) & M`
                    let la = f.ops[op.a as usize];
                    let lb = f.ops[op.b as usize];
                    if la.opcode == OpCode::BitAnd && lb.opcode == OpCode::BitAnd {
                        let ma = const_i64_of(f, la.b)
                            .map(|c| (resolve(la.a, &alias_of), la.b, c))
                            .or_else(|| {
                                const_i64_of(f, la.a).map(|c| (resolve(la.b, &alias_of), la.a, c))
                            });
                        let mb = const_i64_of(f, lb.b)
                            .map(|c| (resolve(lb.a, &alias_of), c))
                            .or_else(|| {
                                const_i64_of(f, lb.a).map(|c| (resolve(lb.b, &alias_of), c))
                            });
                        if let (Some((ua, m_vid, c1)), Some((ub, c2))) = (ma, mb) {
                            if c1 == c2 {
                                let or_vid = f.ops.len() as ValueId;
                                f.ops.push(IrOp {
                                    opcode: OpCode::BitOr,
                                    ty: IrType::I64,
                                    flags: 0,
                                    a: ua,
                                    b: ub,
                                });
                                alias_of.push(or_vid);
                                let kza = known_zero.get(ua as usize).copied().unwrap_or(0);
                                let kzb = known_zero.get(ub as usize).copied().unwrap_or(0);
                                known_zero.push(kza & kzb);
                                pending_bitor_inserts.push((vid as ValueId, or_vid));
                                f.ops[vid] = IrOp {
                                    opcode: OpCode::BitAnd,
                                    ty: IrType::I64,
                                    flags: 0,
                                    a: or_vid,
                                    b: m_vid,
                                };
                                stats.algebraic_rewrites += 1;
                            }
                        }
                    }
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
        } else if op.ty == IrType::Bool {
            match op.opcode {
                OpCode::Not => {
                    if let Some(ba) = const_bool_of(f, op.a) {
                        f.ops[vid] = IrOp {
                            opcode: OpCode::ConstBool,
                            ty: IrType::Bool,
                            flags: 0,
                            a: if ba { 0 } else { 1 },
                            b: 0,
                        };
                        stats.folded_constants += 1;
                    } else if (op.a as usize) < f.ops.len()
                        && f.ops[op.a as usize].opcode == OpCode::Not
                    {
                        alias_of[vid] = f.ops[op.a as usize].a;
                        stats.algebraic_rewrites += 1;
                    }
                }
                OpCode::And => {
                    let ba = const_bool_of(f, op.a);
                    let bb = const_bool_of(f, op.b);
                    if ba == Some(false) || bb == Some(false) {
                        f.ops[vid] = IrOp {
                            opcode: OpCode::ConstBool,
                            ty: IrType::Bool,
                            flags: 0,
                            a: 0,
                            b: 0,
                        };
                        stats.algebraic_rewrites += 1;
                    } else if ba == Some(true) {
                        alias_of[vid] = op.b;
                        stats.algebraic_rewrites += 1;
                    } else if bb == Some(true) || op.a == op.b {
                        alias_of[vid] = op.a;
                        stats.algebraic_rewrites += 1;
                    }
                }
                OpCode::Or => {
                    let ba = const_bool_of(f, op.a);
                    let bb = const_bool_of(f, op.b);
                    if ba == Some(true) || bb == Some(true) {
                        f.ops[vid] = IrOp {
                            opcode: OpCode::ConstBool,
                            ty: IrType::Bool,
                            flags: 0,
                            a: 1,
                            b: 0,
                        };
                        stats.algebraic_rewrites += 1;
                    } else if ba == Some(false) {
                        alias_of[vid] = op.b;
                        stats.algebraic_rewrites += 1;
                    } else if bb == Some(false) || op.a == op.b {
                        alias_of[vid] = op.a;
                        stats.algebraic_rewrites += 1;
                    }
                }
                OpCode::Eq
                | OpCode::NotEq
                | OpCode::Lt
                | OpCode::LtEq
                | OpCode::Gt
                | OpCode::GtEq => {
                    if let (Some(va), Some(vb)) = (const_i64_of(f, op.a), const_i64_of(f, op.b)) {
                        let res = match op.opcode {
                            OpCode::Eq => va == vb,
                            OpCode::NotEq => va != vb,
                            OpCode::Lt => va < vb,
                            OpCode::LtEq => va <= vb,
                            OpCode::Gt => va > vb,
                            OpCode::GtEq => va >= vb,
                            _ => false,
                        };
                        f.ops[vid] = IrOp {
                            opcode: OpCode::ConstBool,
                            ty: IrType::Bool,
                            flags: 0,
                            a: u32::from(res),
                            b: 0,
                        };
                        stats.folded_constants += 1;
                    } else if op.a == op.b
                        && (op.a as usize) < f.ops.len()
                        && f.ops[op.a as usize].ty == IrType::I64
                    {
                        let res = matches!(op.opcode, OpCode::Eq | OpCode::LtEq | OpCode::GtEq);
                        f.ops[vid] = IrOp {
                            opcode: OpCode::ConstBool,
                            ty: IrType::Bool,
                            flags: 0,
                            a: u32::from(res),
                            b: 0,
                        };
                        stats.algebraic_rewrites += 1;
                    }
                }
                _ => {}
            }
        }
        // Maintain sound forward `known_zero` bitmask for `vid` (following aliases).
        let rvid = resolve(vid as ValueId, &alias_of) as usize;
        if rvid != vid && rvid < known_zero.len() {
            known_zero[vid] = known_zero[rvid];
        } else {
            let cur = f.ops[vid];
            if cur.ty == IrType::I64 {
                let kza = known_zero.get(cur.a as usize).copied().unwrap_or(0);
                let kzb = known_zero.get(cur.b as usize).copied().unwrap_or(0);
                known_zero[vid] = match cur.opcode {
                    OpCode::ConstInt => !(f.int_pool[cur.a as usize] as u64),
                    OpCode::BitAnd => kza | kzb,
                    OpCode::BitOr | OpCode::BitXor => kza & kzb,
                    _ => 0,
                };
            }
        }
    }
    if !pending_bitor_inserts.is_empty() {
        for bb in &mut f.blocks {
            for &(before_vid, new_vid) in &pending_bitor_inserts {
                if let Some(pos) = bb.insts.iter().position(|&v| v == before_vid) {
                    bb.insts.insert(pos, new_vid);
                }
            }
        }
    }

    // Pass 2b: Intra-block Common Subexpression Elimination (Local Value Numbering) +
    // Intra-block Dead-Store Overwrite Elimination (`slot = v1; ...; slot = v2` with no un-forwarded read).
    let block_insts: Vec<Vec<ValueId>> = f.blocks.iter().map(|b| b.insts.clone()).collect();
    for (bi, insts) in block_insts.iter().enumerate() {
        let mut vn: BTreeMap<(u8, u8, ValueId, ValueId), ValueId> = BTreeMap::new();
        let mut slot_val: BTreeMap<u32, ValueId> = BTreeMap::new();
        let mut pending_dead_store: BTreeMap<u32, ValueId> = BTreeMap::new();
        let mut killed_stores: BTreeSet<ValueId> = BTreeSet::new();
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
                    slot_val.insert(op.a, op.b);
                    if let Some(prev_st) = pending_dead_store.insert(op.a, vid) {
                        f.ops[prev_st as usize] = IrOp {
                            opcode: OpCode::Nop,
                            ty: IrType::Void,
                            flags: 0,
                            a: 0,
                            b: 0,
                        };
                        killed_stores.insert(prev_st);
                        stats.dead_stores_eliminated += 1;
                    }
                }
                OpCode::Move if op.flags == 1 => {
                    if alias_of[vid as usize] == vid {
                        if let Some(&stored) = slot_val.get(&op.a) {
                            alias_of[vid as usize] = resolve(stored, &alias_of);
                            stats.forwarded_loads += 1;
                        } else {
                            pending_dead_store.remove(&op.a);
                        }
                    }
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
                    for &(_, slot) in &f.calls[cidx].inout_slots {
                        slot_val.remove(&slot);
                        pending_dead_store.remove(&slot);
                    }
                }
                OpCode::BranchIf => {
                    let bidx = op.a as usize;
                    f.branches[bidx].cond = resolve(f.branches[bidx].cond, &alias_of);
                }
                OpCode::VerifyOr => {
                    pending_dead_store.clear();
                    let v = &mut f.verifies[op.a as usize];
                    v.claim = resolve(v.claim, &alias_of);
                    for c in &mut v.captures {
                        *c = resolve(*c, &alias_of);
                    }
                    v.fallback = resolve(v.fallback, &alias_of);
                }
                OpCode::PushHandler => {
                    pending_dead_store.clear();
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

        // Balanced tree-reduction for 4x unrolled integer accumulator chains in `bi`:
        // Reassociates `(((acc + e0) + e1) + e2) + e3` -> `acc + ((e0 + e1) + (e2 + e3))`
        // when `s0, s1, s2` had their intermediate slot stores killed above, cutting
        // loop-carried recurrence latency on `acc` from 4 cycles to 1 cycle!
        if !killed_stores.is_empty() {
            let block_set: BTreeSet<ValueId> = f.blocks[bi].insts.iter().copied().collect();
            let mut rewrites: Vec<(ValueId, ValueId, ValueId, ValueId, ValueId, ValueId)> =
                Vec::new();
            for &st_vid in &f.blocks[bi].insts {
                let st_op = f.ops[st_vid as usize];
                if st_op.opcode != OpCode::Move || st_op.flags != 0 {
                    continue;
                }
                let s3 = resolve(st_op.b, &alias_of);
                let op3 = f.ops[s3 as usize];
                if op3.opcode != OpCode::Add || op3.ty != IrType::I64 || !block_set.contains(&s3) {
                    continue;
                }
                let (s2, e3) = (resolve(op3.a, &alias_of), resolve(op3.b, &alias_of));
                let op2 = f.ops[s2 as usize];
                if op2.opcode != OpCode::Add || op2.ty != IrType::I64 || !block_set.contains(&s2) {
                    continue;
                }
                let (s1, e2) = (resolve(op2.a, &alias_of), resolve(op2.b, &alias_of));
                let op1 = f.ops[s1 as usize];
                if op1.opcode != OpCode::Add || op1.ty != IrType::I64 || !block_set.contains(&s1) {
                    continue;
                }
                let (s0, e1) = (resolve(op1.a, &alias_of), resolve(op1.b, &alias_of));
                let op0 = f.ops[s0 as usize];
                if op0.opcode != OpCode::Add || op0.ty != IrType::I64 || !block_set.contains(&s0) {
                    continue;
                }
                let (acc, e0) = (resolve(op0.a, &alias_of), resolve(op0.b, &alias_of));
                let acc_op = f.ops[acc as usize];
                if acc_op.opcode != OpCode::Move
                    || acc_op.flags != 1
                    || acc_op.a != st_op.a
                    || [s0, s1, s2].contains(&e1)
                    || [s0, s1, s2].contains(&e2)
                    || [s0, s1, s2].contains(&e3)
                {
                    continue;
                }
                // Confirm `s0`, `s1`, `s2` have no other remaining consumers anywhere in `f`.
                let intermediates = [s0, s1, s2];
                let mut other_use = false;
                for cbb in &f.blocks {
                    for &cv in &cbb.insts {
                        if cv == s1 || cv == s2 || cv == s3 {
                            continue;
                        }
                        let cop = f.ops[cv as usize];
                        let chk = |u: ValueId| intermediates.contains(&resolve(u, &alias_of));
                        let used = match cop.opcode {
                            OpCode::Nop => false,
                            OpCode::Move if cop.flags == 0 => chk(cop.b),
                            OpCode::Neg | OpCode::Not | OpCode::Ret | OpCode::ClaimWrap => {
                                chk(cop.a)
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
                            | OpCode::ArrayGet => chk(cop.a) || chk(cop.b),
                            OpCode::BranchIf => chk(f.branches[cop.a as usize].cond),
                            OpCode::Call | OpCode::EffectCall => {
                                f.calls[cop.a as usize].args.iter().any(|&a| chk(a))
                            }
                            _ => false,
                        };
                        if used {
                            other_use = true;
                            break;
                        }
                    }
                    if other_use {
                        break;
                    }
                }
                if !other_use {
                    rewrites.push((s3, acc, e0, e1, e2, e3));
                }
            }
            for (s3, acc, e0, e1, e2, e3) in rewrites {
                if let Some(pos) = f.blocks[bi].insts.iter().position(|&v| v == s3) {
                    let p01 = f.ops.len() as ValueId;
                    f.ops.push(IrOp {
                        opcode: OpCode::Add,
                        ty: IrType::I64,
                        flags: 0,
                        a: e0,
                        b: e1,
                    });
                    alias_of.push(p01);
                    let p23 = f.ops.len() as ValueId;
                    f.ops.push(IrOp {
                        opcode: OpCode::Add,
                        ty: IrType::I64,
                        flags: 0,
                        a: e2,
                        b: e3,
                    });
                    alias_of.push(p23);
                    let pall = f.ops.len() as ValueId;
                    f.ops.push(IrOp {
                        opcode: OpCode::Add,
                        ty: IrType::I64,
                        flags: 0,
                        a: p01,
                        b: p23,
                    });
                    alias_of.push(pall);
                    f.ops[s3 as usize] = IrOp {
                        opcode: OpCode::Add,
                        ty: IrType::I64,
                        flags: 0,
                        a: acc,
                        b: pall,
                    };
                    f.blocks[bi].insts.splice(pos..pos, [p01, p23, pall]);
                    stats.algebraic_rewrites += 1;
                }
            }
        }

        // Kogge-Stone / Estrella Affine Ring Recurrence Parallelization over `Aff(Z / 2^64 Z)`:
        // Composes intra-block integer affine chains `y = (u * a) + b` where `u = (root * a0) + b0`
        // into 4-wide parallel groups `y = (root * (a0 * a)) + (b0 * a + b)` (mod 2^64),
        // deduplicating hoisted `(a_k, b_k)` constants so 32x unrolled loops never spill registers!
        {
            let cur_b = f.blocks[bi].insts.clone();
            let block_set: BTreeSet<ValueId> = cur_b.iter().copied().collect();
            let mut mul_const: BTreeMap<ValueId, (ValueId, i64)> = BTreeMap::new();
            let mut affine_def: BTreeMap<ValueId, (ValueId, i64, i64, u8)> = BTreeMap::new();
            let mut aff_rewrites: Vec<(ValueId, ValueId, i64, i64)> = Vec::new();

            for &vid in &cur_b {
                let op = f.ops[vid as usize];
                if op.ty != IrType::I64 {
                    continue;
                }
                if op.opcode == OpCode::Mul {
                    let la = resolve(op.a, &alias_of);
                    let lb = resolve(op.b, &alias_of);
                    if let Some(ca) = const_i64_of(f, lb) {
                        mul_const.insert(vid, (la, ca));
                    } else if let Some(ca) = const_i64_of(f, la) {
                        mul_const.insert(vid, (lb, ca));
                    }
                } else if op.opcode == OpCode::Add {
                    let la = resolve(op.a, &alias_of);
                    let lb = resolve(op.b, &alias_of);
                    let pair = if let Some(cb) = const_i64_of(f, lb) {
                        mul_const.get(&la).map(|&(u, ca)| (u, ca, cb))
                    } else if let Some(cb) = const_i64_of(f, la) {
                        mul_const.get(&lb).map(|&(u, ca)| (u, ca, cb))
                    } else {
                        None
                    };
                    if let Some((u, ca, cb)) = pair {
                        if let Some(&(root, a0, b0, depth)) = affine_def.get(&u) {
                            if depth < 4 {
                                let new_a = a0.wrapping_mul(ca);
                                let new_b = b0.wrapping_mul(ca).wrapping_add(cb);
                                affine_def.insert(vid, (root, new_a, new_b, depth + 1));
                                aff_rewrites.push((vid, root, new_a, new_b));
                            } else {
                                // Start next 4-wide parallel group rooted at `u`, reusing the exact same `(A^2..A^4)` constants!
                                affine_def.insert(vid, (u, ca, cb, 1));
                            }
                        } else if block_set.contains(&u) {
                            affine_def.insert(vid, (u, ca, cb, 1));
                        }
                    }
                }
            }
            if !aff_rewrites.is_empty() {
                let mut entry_consts: BTreeMap<i64, ValueId> = BTreeMap::new();
                for &ev in &f.blocks[0].insts {
                    if let Some(c) = const_i64_of(f, ev) {
                        entry_consts.entry(c).or_insert(ev);
                    }
                }
                let mut intern_entry_const =
                    |val: i64, f: &mut IrFunction, alias_of: &mut Vec<ValueId>| -> ValueId {
                        if let Some(&existing) = entry_consts.get(&val) {
                            return existing;
                        }
                        let pidx = f.int_pool.len() as u32;
                        f.int_pool.push(val);
                        let cvid = f.ops.len() as ValueId;
                        f.ops.push(IrOp {
                            opcode: OpCode::ConstInt,
                            ty: IrType::I64,
                            flags: 0,
                            a: pidx,
                            b: 0,
                        });
                        alias_of.push(cvid);
                        f.blocks[0].insts.insert(0, cvid);
                        entry_consts.insert(val, cvid);
                        cvid
                    };
                for (y_vid, root, new_a, new_b) in aff_rewrites {
                    if let Some(pos) = f.blocks[bi].insts.iter().position(|&v| v == y_vid) {
                        let ca_vid = intern_entry_const(new_a, f, &mut alias_of);
                        let cb_vid = intern_entry_const(new_b, f, &mut alias_of);
                        let nm_vid = f.ops.len() as ValueId;
                        f.ops.push(IrOp {
                            opcode: OpCode::Mul,
                            ty: IrType::I64,
                            flags: 0,
                            a: root,
                            b: ca_vid,
                        });
                        alias_of.push(nm_vid);
                        f.ops[y_vid as usize] = IrOp {
                            opcode: OpCode::Add,
                            ty: IrType::I64,
                            flags: 0,
                            a: nm_vid,
                            b: cb_vid,
                        };
                        f.blocks[bi].insts.insert(pos, nm_vid);
                        stats.algebraic_rewrites += 1;
                    }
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

    // Pass 2.8: CFG Jump-Threading across empty trampoline blocks (`Jump(T)` where `T` only does `Jump(U)`)
    let mut trampolines: BTreeMap<u32, u32> = BTreeMap::new();
    for (bi, bb) in f.blocks.iter().enumerate() {
        if bi > 0 && bb.insts.len() == 1 {
            let op = f.ops[bb.insts[0] as usize];
            if op.opcode == OpCode::Jump && op.a != bi as u32 {
                trampolines.insert(bi as u32, op.a);
            }
        }
    }
    if !trampolines.is_empty() {
        let thread = |mut target: u32| -> u32 {
            for _ in 0..16 {
                if let Some(&next) = trampolines.get(&target) {
                    if next == target {
                        break;
                    }
                    target = next;
                } else {
                    break;
                }
            }
            target
        };
        for op in &mut f.ops {
            if op.opcode == OpCode::Jump {
                let next = thread(op.a);
                if next != op.a {
                    op.a = next;
                    stats.threaded_jumps += 1;
                }
            }
        }
        for br in &mut f.branches {
            let nt = thread(br.then_bb);
            if nt != br.then_bb {
                br.then_bb = nt;
                stats.threaded_jumps += 1;
            }
            let ne = thread(br.else_bb);
            if ne != br.else_bb {
                br.else_bb = ne;
                stats.threaded_jumps += 1;
            }
        }
    }

    // Pass 2.9: Loop-Invariant Code Motion (LICM)
    // Detect natural loops via back-edges (`src >= header`) with a unique dominating preheader
    // (`preheader < header` ending in `Jump(header)`) and hoist pure invariant computations.
    if f.blocks.len() > 2 && !f.is_shader {
        let mut backedges: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        let mut all_preds: Vec<Vec<usize>> = vec![Vec::new(); f.blocks.len()];
        let mut incoming_outside: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (bi, bb) in f.blocks.iter().enumerate() {
            if let Some(&last_vid) = bb.insts.last() {
                let op = f.ops[last_vid as usize];
                match op.opcode {
                    OpCode::Jump => {
                        let dst = op.a as usize;
                        if dst < f.blocks.len() {
                            all_preds[dst].push(bi);
                            if bi >= dst {
                                backedges.entry(dst).or_default().push(bi);
                            } else {
                                incoming_outside.entry(dst).or_default().push(bi);
                            }
                        }
                    }
                    OpCode::BranchIf => {
                        let br = &f.branches[op.a as usize];
                        for dst in [br.then_bb as usize, br.else_bb as usize] {
                            if dst < f.blocks.len() {
                                all_preds[dst].push(bi);
                                if bi >= dst {
                                    backedges.entry(dst).or_default().push(bi);
                                } else {
                                    incoming_outside.entry(dst).or_default().push(bi);
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        for (header, latch_srcs) in backedges {
            if header == 0 {
                continue;
            }
            // Backward natural-loop block discovery from `latch_srcs` to `header`
            // (captures `if/else` arms even when their `BlockId` > `merge_bb`).
            let mut loop_bbs_set: BTreeSet<usize> = BTreeSet::new();
            loop_bbs_set.insert(header);
            let mut rev_q: Vec<usize> = Vec::new();
            for &src in &latch_srcs {
                if loop_bbs_set.insert(src) {
                    rev_q.push(src);
                }
            }
            while let Some(cur) = rev_q.pop() {
                if loop_bbs_set.len() > 64 {
                    break;
                }
                for &p in &all_preds[cur] {
                    if p >= header && loop_bbs_set.insert(p) {
                        rev_q.push(p);
                    }
                }
            }
            if loop_bbs_set.len() > 64 {
                continue;
            }
            let loop_bbs_vec: Vec<usize> = loop_bbs_set.into_iter().collect();
            let Some(preds) = incoming_outside.get(&header) else {
                continue;
            };
            if preds.len() != 1 {
                continue;
            }
            let preheader = preds[0];
            if let Some(&last_p) = f.blocks[preheader].insts.last() {
                let pop = f.ops[last_p as usize];
                if pop.opcode != OpCode::Jump || pop.a as usize != header {
                    continue;
                }
            } else {
                continue;
            }
            // Exact dominance check: `preheader` must dominate `header` (removing `preheader`
            // makes `header` unreachable from entry block `0`).
            if preheader != 0 {
                let mut seen = BTreeSet::new();
                let mut q = vec![0usize];
                seen.insert(0);
                let mut reaches_without_preheader = false;
                while let Some(b) = q.pop() {
                    if b == header {
                        reaches_without_preheader = true;
                        break;
                    }
                    if b == preheader {
                        continue;
                    }
                    if let Some(&last_v) = f.blocks[b].insts.last() {
                        let bop = f.ops[last_v as usize];
                        match bop.opcode {
                            OpCode::Jump => {
                                let d = bop.a as usize;
                                if d < f.blocks.len() && seen.insert(d) {
                                    q.push(d);
                                }
                            }
                            OpCode::BranchIf => {
                                let br = &f.branches[bop.a as usize];
                                for d in [br.then_bb as usize, br.else_bb as usize] {
                                    if d < f.blocks.len() && seen.insert(d) {
                                        q.push(d);
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
                if reaches_without_preheader {
                    continue;
                }
            }
            let mut avail_at_preheader: BTreeSet<u32> = BTreeSet::new();
            for &vid in &f.blocks[0].insts {
                avail_at_preheader.insert(vid);
            }
            if preheader != 0 {
                for &vid in &f.blocks[preheader].insts {
                    avail_at_preheader.insert(vid);
                }
            }
            // Iteratively hoist pure loop-invariant ops into `preheader` before its `Jump`.
            let mut changed = true;
            while changed {
                changed = false;
                let mut hoisted_batch: Vec<ValueId> = Vec::new();
                for &bi in &loop_bbs_vec {
                    let cur_insts = std::mem::take(&mut f.blocks[bi].insts);
                    let mut keep = Vec::with_capacity(cur_insts.len());
                    for vid in cur_insts {
                        let op = f.ops[vid as usize];
                        let hoistable = match op.opcode {
                            OpCode::ConstInt | OpCode::ConstFloat | OpCode::ConstBool => true,
                            OpCode::Neg | OpCode::Not => avail_at_preheader.contains(&op.a),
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
                            | OpCode::And
                            | OpCode::Or => {
                                avail_at_preheader.contains(&op.a)
                                    && avail_at_preheader.contains(&op.b)
                            }
                            _ => false,
                        };
                        if hoistable {
                            hoisted_batch.push(vid);
                            avail_at_preheader.insert(vid);
                            stats.licm_hoisted += 1;
                            changed = true;
                        } else {
                            keep.push(vid);
                        }
                    }
                    f.blocks[bi].insts = keep;
                }
                if !hoisted_batch.is_empty() {
                    let ins_pos = f.blocks[preheader].insts.len().saturating_sub(1);
                    f.blocks[preheader]
                        .insts
                        .splice(ins_pos..ins_pos, hoisted_batch);
                }
            }
        }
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

    // Pass 3.5: Demand-Driven Unused-Slot Dead-Store Elimination (DSE)
    // Only mark a local slot `s` live when an actually-live `Move(flags=1, a=s)` load is reached
    // from observable roots (or `s` is an `inout` parameter / `Call.inout_slots` argument).
    // This eliminates dead `reload_slots` loads AND loop-local temporary slot stores in one pass!
    let mut used_slots: BTreeSet<u32> = BTreeSet::new();
    let mut stores_by_slot: BTreeMap<u32, Vec<ValueId>> = BTreeMap::new();
    for (pi, (_, _, is_inout)) in f.params.iter().enumerate() {
        if *is_inout {
            used_slots.insert(pi as u32);
        }
    }
    for (bi, bb) in f.blocks.iter().enumerate() {
        if !reachable_bbs.contains(&bi) {
            continue;
        }
        for &vid in &bb.insts {
            let op = f.ops[vid as usize];
            if op.opcode == OpCode::Move && op.flags == 0 {
                stores_by_slot.entry(op.a).or_default().push(vid);
            } else if matches!(op.opcode, OpCode::Call | OpCode::EffectCall) {
                for &(_, slot) in &f.calls[op.a as usize].inout_slots {
                    used_slots.insert(slot);
                }
            }
        }
    }

    let mut live: BTreeSet<ValueId> = BTreeSet::new();
    let mut worklist: Vec<ValueId> = Vec::new();

    for (bi, bb) in f.blocks.iter().enumerate() {
        let is_reachable = reachable_bbs.contains(&bi);
        for &vid in &bb.insts {
            let op = f.ops[vid as usize];
            let is_root = if is_reachable {
                if op.opcode == OpCode::Move && op.flags == 0 {
                    used_slots.contains(&op.a)
                } else {
                    matches!(
                        op.opcode,
                        OpCode::Param
                            | OpCode::Call
                            | OpCode::EffectCall
                            | OpCode::PushHandler
                            | OpCode::PopHandler
                            | OpCode::Jump
                            | OpCode::BranchIf
                            | OpCode::Ret
                            | OpCode::RetVoid
                    )
                }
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
        if op.opcode == OpCode::Move && op.flags == 1 && used_slots.insert(op.a) {
            if let Some(sts) = stores_by_slot.get(&op.a) {
                for &st_vid in sts {
                    if live.insert(st_vid) {
                        worklist.push(st_vid);
                    }
                }
            }
        }
        let mut mark = |dep: ValueId| {
            if (dep as usize) < f.ops.len() && live.insert(dep) {
                worklist.push(dep);
            }
        };
        match op.opcode {
            OpCode::Move if op.flags == 0 => mark(op.b),
            OpCode::Neg
            | OpCode::Not
            | OpCode::ClaimWrap
            | OpCode::FieldGet
            | OpCode::VariantTagEq
            | OpCode::Ret => {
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

    for (bi, bb) in f.blocks.iter_mut().enumerate() {
        let before = bb.insts.len();
        if reachable_bbs.contains(&bi) {
            for &vid in &bb.insts {
                let op = f.ops[vid as usize];
                if op.opcode == OpCode::Move && op.flags == 0 && !live.contains(&vid) {
                    stats.dead_stores_eliminated += 1;
                }
            }
        }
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

fn replace_value_uses_in_fn(f: &mut IrFunction, old_vid: ValueId, new_vid: ValueId) {
    if old_vid == new_vid {
        return;
    }
    for vid in 0..f.ops.len() {
        if vid as ValueId == old_vid {
            continue;
        }
        let mut op = f.ops[vid];
        match op.opcode {
            OpCode::Move if op.flags == 0 => {
                if op.b == old_vid {
                    op.b = new_vid;
                    f.ops[vid] = op;
                }
            }
            OpCode::Neg
            | OpCode::Not
            | OpCode::ClaimWrap
            | OpCode::FieldGet
            | OpCode::VariantTagEq
            | OpCode::Ret => {
                if op.a == old_vid {
                    op.a = new_vid;
                    f.ops[vid] = op;
                }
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
                let mut changed = false;
                if op.a == old_vid {
                    op.a = new_vid;
                    changed = true;
                }
                if op.b == old_vid {
                    op.b = new_vid;
                    changed = true;
                }
                if changed {
                    f.ops[vid] = op;
                }
            }
            OpCode::Call | OpCode::EffectCall => {
                for a in &mut f.calls[op.a as usize].args {
                    if *a == old_vid {
                        *a = new_vid;
                    }
                }
            }
            OpCode::BranchIf => {
                let br = &mut f.branches[op.a as usize];
                if br.cond == old_vid {
                    br.cond = new_vid;
                }
            }
            OpCode::StructInit => {
                for (_, fv) in &mut f.structs[op.a as usize].fields {
                    if *fv == old_vid {
                        *fv = new_vid;
                    }
                }
            }
            OpCode::ArrayLit => {
                for ev in &mut f.arrays[op.a as usize] {
                    if *ev == old_vid {
                        *ev = new_vid;
                    }
                }
            }
            _ => {}
        }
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
