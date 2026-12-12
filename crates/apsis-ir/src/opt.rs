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
    pub forwarded_loads: usize,
    pub dead_stores_eliminated: usize,
    pub folded_branches: usize,
    pub threaded_jumps: usize,
    pub licm_hoisted: usize,
    pub inlined_calls: usize,
    pub comptime_folded: usize,
    pub eliminated_dead_ops: usize,
    pub eliminated_dead_functions: usize,
}

pub fn optimize_module(module: &mut IrModule) -> OptStats {
    let mut total = OptStats::default();
    // Pass 0: First optimize each function so pure leaf helpers shrink before inlining.
    for f in &mut module.functions {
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
    }

    // Pass 1: Inline small single-block pure leaf functions into callers, then re-optimize callers
    // so constant folding, algebraic rewrites, CSE, and CFG branch folding apply across boundaries.
    let inlined = inline_leaf_calls(module);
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
    total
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
                                            let resolved = aliases.get(&arg_v).copied().unwrap_or(arg_v);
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
                                            caller.float_pool.push(callee.float_pool[cop.a as usize]);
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
                                            let new_b = if cop.flags == 0 {
                                                vmap[&cop.b]
                                            } else {
                                                0
                                            };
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
            } else if matches!(op.opcode, OpCode::BitOr | OpCode::Shl | OpCode::Shr) && cb == Some(0) {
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
    }

    // Pass 2b: Intra-block Common Subexpression Elimination (Local Value Numbering)
    let block_insts: Vec<Vec<ValueId>> = f.blocks.iter().map(|b| b.insts.clone()).collect();
    for insts in &block_insts {
        let mut vn: BTreeMap<(u8, u8, ValueId, ValueId), ValueId> = BTreeMap::new();
        let mut slot_val: BTreeMap<u32, ValueId> = BTreeMap::new();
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
                }
                OpCode::Move if op.flags == 1 => {
                    if alias_of[vid as usize] == vid {
                        if let Some(&stored) = slot_val.get(&op.a) {
                            alias_of[vid as usize] = resolve(stored, &alias_of);
                            stats.forwarded_loads += 1;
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
        let mut backedges: BTreeMap<usize, usize> = BTreeMap::new();
        let mut incoming_outside: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (bi, bb) in f.blocks.iter().enumerate() {
            if let Some(&last_vid) = bb.insts.last() {
                let op = f.ops[last_vid as usize];
                match op.opcode {
                    OpCode::Jump => {
                        let dst = op.a as usize;
                        if dst < f.blocks.len() {
                            if bi >= dst {
                                let entry = backedges.entry(dst).or_insert(bi);
                                if bi > *entry {
                                    *entry = bi;
                                }
                            } else {
                                incoming_outside.entry(dst).or_default().push(bi);
                            }
                        }
                    }
                    OpCode::BranchIf => {
                        let br = &f.branches[op.a as usize];
                        for dst in [br.then_bb as usize, br.else_bb as usize] {
                            if dst < f.blocks.len() {
                                if bi >= dst {
                                    let entry = backedges.entry(dst).or_insert(bi);
                                    if bi > *entry {
                                        *entry = bi;
                                    }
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
        for (header, max_src) in backedges {
            if header == 0 {
                continue;
            }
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
                for bi in header..=max_src {
                    let cur_insts = f.blocks[bi].insts.clone();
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
                            let ins_pos = f.blocks[preheader].insts.len().saturating_sub(1);
                            f.blocks[preheader].insts.insert(ins_pos, vid);
                            avail_at_preheader.insert(vid);
                            stats.licm_hoisted += 1;
                            changed = true;
                        } else {
                            keep.push(vid);
                        }
                    }
                    f.blocks[bi].insts = keep;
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

    // Pass 3.5: Unused-Slot Dead-Store Elimination (DSE)
    // Any local slot never loaded by a reachable un-forwarded `Move(flags=1)` and never mutated
    // via `inout_slots` does not need its `Move(flags=0)` stores seeded as DCE roots.
    let mut used_slots: BTreeSet<u32> = BTreeSet::new();
    for (bi, bb) in f.blocks.iter().enumerate() {
        if !reachable_bbs.contains(&bi) {
            continue;
        }
        for &vid in &bb.insts {
            let op = f.ops[vid as usize];
            if op.opcode == OpCode::Move && op.flags == 1 && alias_of[vid as usize] == vid {
                used_slots.insert(op.a);
            } else if matches!(op.opcode, OpCode::Call | OpCode::EffectCall) {
                for &(_, slot) in &f.calls[op.a as usize].inout_slots {
                    used_slots.insert(slot);
                }
            }
        }
    }

    let mut live: BTreeSet<ValueId> = BTreeSet::new();
    let mut worklist: Vec<ValueId> = Vec::new();

    // Seed roots: terminators, calls, live slot writes, parameters in reachable blocks
    // (For unreachable blocks, keep only their terminator so all CFG blocks remain well-formed for GPU/CPU emitters.)
    for (bi, bb) in f.blocks.iter().enumerate() {
        let is_reachable = reachable_bbs.contains(&bi);
        for &vid in &bb.insts {
            let op = f.ops[vid as usize];
            let is_root = if is_reachable {
                if op.opcode == OpCode::Move && op.flags == 0 {
                    if used_slots.contains(&op.a) {
                        true
                    } else {
                        stats.dead_stores_eliminated += 1;
                        false
                    }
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
