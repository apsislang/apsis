//! Deterministic zero-libc structured concurrency lowering for native & Wasm targets.
//!
//! Lowers `task_spawn`, `task_join`, `task_par_sum`, and `~Chan` (`chan_new`, `chan_send`,
//! `chan_recv`, `chan_close`) into pure `ApsisIR` calls and zero-heap `~Arena`-backed FIFO
//! channels so that every `~Task`/`~Chan` program compiles and executes identically across
//! `macos-arm64`, `linux-arm64`, `linux-x86_64`, `freestanding-riscv64`, `linux-riscv64`,
//! and `wasm32` without linking `libpthread` or libc.

use std::collections::BTreeSet;

use apsis_ir::ir::{
    BranchExtra, CallExtra, IrBlock, IrFunction, IrModule, IrOp, IrType, OpCode, ValueId,
};

const DEFAULT_CHAN_CAP: i64 = 64;

fn uses_structured_concurrency(module: &IrModule) -> bool {
    module.functions.iter().any(|f| {
        f.calls.iter().any(|c| {
            matches!(
                c.callee.as_str(),
                "task_spawn"
                    | "task_join"
                    | "task_cancel"
                    | "task_yield"
                    | "task_race"
                    | "task_par_sum"
                    | "chan_new"
                    | "chan_bounded"
                    | "chan_send"
                    | "chan_try_send"
                    | "chan_recv"
                    | "chan_len"
                    | "chan_select2"
                    | "chan_close"
                    | "secret_buf_new"
                    | "secret_buf_push"
                    | "secret_buf_get"
                    | "secret_buf_len"
                    | "secret_buf_zeroize"
            )
        })
    })
}

/// Returns a cloned `IrModule` with `~Task` and `~Chan` lowered to deterministic IR + `~Arena` FIFO.
pub fn lower_structured_concurrency(module: &IrModule) -> Result<IrModule, String> {
    if !uses_structured_concurrency(module) {
        return Ok(module.clone());
    }

    let mut out = module.clone();
    let mut par_sum_workers: BTreeSet<String> = BTreeSet::new();
    let mut needs_chan_recv = false;
    let mut needs_chan_len = false;
    let mut needs_chan_try_send = false;
    let mut needs_chan_select2 = false;
    let mut needs_secret_zeroize = false;

    for f in &mut out.functions {
        // Rewrite each block's instruction stream in place while keeping existing ValueIds stable.
        let mut dead_str_vids: BTreeSet<ValueId> = BTreeSet::new();
        for bidx in 0..f.blocks.len() {
            let old_insts = std::mem::take(&mut f.blocks[bidx].insts);
            let mut new_insts = Vec::with_capacity(old_insts.len());

            for vid in old_insts {
                let op = f.ops[vid as usize];
                if !matches!(op.opcode, OpCode::Call | OpCode::EffectCall) {
                    new_insts.push(vid);
                    continue;
                }
                let cidx = op.a as usize;
                let callee = f.calls[cidx].callee.clone();
                let args = f.calls[cidx].args.clone();

                match callee.as_str() {
                    "task_spawn" if !args.is_empty() => {
                        let worker = extract_const_str(f, args[0]).ok_or_else(|| {
                            format!(
                                "`task_spawn` in `{}` requires a named worker function for native/Wasm codegen",
                                f.name
                            )
                        })?;
                        dead_str_vids.insert(args[0]);
                        f.calls[cidx].callee = worker;
                        f.calls[cidx].args = args[1..].to_vec();
                        f.calls[cidx].inout_slots.clear();
                        new_insts.push(vid);
                    }
                    "task_join" if args.len() == 1 => {
                        let zero_vid = push_const_i64(f, 0);
                        new_insts.push(zero_vid);
                        f.ops[vid as usize] = IrOp {
                            opcode: OpCode::Add,
                            ty: IrType::I64,
                            flags: 0,
                            a: args[0],
                            b: zero_vid,
                        };
                        new_insts.push(vid);
                    }
                    "task_cancel" | "task_yield" => {
                        // Consumed/no-op in deterministic single-threaded native lowering
                    }
                    "task_race" if args.len() == 4 => {
                        let fn1 = extract_const_str(f, args[0]).ok_or_else(|| {
                            format!(
                                "`task_race` in `{}` requires named worker functions for native/Wasm codegen",
                                f.name
                            )
                        })?;
                        dead_str_vids.insert(args[0]);
                        dead_str_vids.insert(args[2]);
                        f.calls[cidx].callee = fn1;
                        f.calls[cidx].args = vec![args[1]];
                        f.calls[cidx].inout_slots.clear();
                        new_insts.push(vid);
                    }
                    "task_par_sum" if args.len() == 3 => {
                        let worker = extract_const_str(f, args[0]).ok_or_else(|| {
                            format!(
                                "`task_par_sum` in `{}` requires a named pure worker function for native/Wasm codegen",
                                f.name
                            )
                        })?;
                        dead_str_vids.insert(args[0]);
                        let helper = format!("__apsis_par_sum_{worker}");
                        par_sum_workers.insert(worker);
                        f.calls[cidx].callee = helper;
                        f.calls[cidx].args = vec![args[1], args[2]];
                        f.calls[cidx].inout_slots.clear();
                        new_insts.push(vid);
                    }
                    "chan_new" if args.is_empty() => {
                        // Lower `chan_new()` to stack/linear-memory `arena_new(64)` with
                        // slot 0 initialized to read_idx = 1.
                        let cap_vid = push_const_i64(f, DEFAULT_CHAN_CAP);
                        new_insts.push(cap_vid);
                        f.calls[cidx].callee = "arena_new".to_string();
                        f.calls[cidx].args = vec![cap_vid];
                        f.calls[cidx].inout_slots.clear();
                        new_insts.push(vid);

                        let one_vid = push_const_i64(f, 1);
                        new_insts.push(one_vid);
                        let push_cidx = f.calls.len() as u32;
                        f.calls.push(CallExtra {
                            callee: "arena_push".to_string(),
                            args: vec![vid, one_vid],
                            inout_slots: Vec::new(),
                        });
                        let init_push_vid = f.ops.len() as ValueId;
                        f.ops.push(IrOp {
                            opcode: OpCode::Call,
                            ty: IrType::I64,
                            flags: 0,
                            a: push_cidx,
                            b: 0,
                        });
                        new_insts.push(init_push_vid);
                    }
                    "chan_bounded" if args.len() == 1 => {
                        let cap_op = f.ops[args[0] as usize];
                        let raw_cap = if cap_op.opcode == OpCode::ConstInt {
                            f.int_pool[cap_op.a as usize].max(1)
                        } else {
                            DEFAULT_CHAN_CAP
                        };
                        // Reserve 1 extra slot for index 0 (`read_idx`)
                        let cap_vid = push_const_i64(f, raw_cap + 1);
                        new_insts.push(cap_vid);
                        f.calls[cidx].callee = "arena_new".to_string();
                        f.calls[cidx].args = vec![cap_vid];
                        f.calls[cidx].inout_slots.clear();
                        new_insts.push(vid);

                        let one_vid = push_const_i64(f, 1);
                        new_insts.push(one_vid);
                        let push_cidx = f.calls.len() as u32;
                        f.calls.push(CallExtra {
                            callee: "arena_push".to_string(),
                            args: vec![vid, one_vid],
                            inout_slots: Vec::new(),
                        });
                        let init_push_vid = f.ops.len() as ValueId;
                        f.ops.push(IrOp {
                            opcode: OpCode::Call,
                            ty: IrType::I64,
                            flags: 0,
                            a: push_cidx,
                            b: 0,
                        });
                        new_insts.push(init_push_vid);
                    }
                    "chan_send" if args.len() == 2 => {
                        f.calls[cidx].callee = "arena_push".to_string();
                        f.calls[cidx].inout_slots.clear();
                        new_insts.push(vid);
                    }
                    "chan_try_send" if args.len() == 2 => {
                        needs_chan_try_send = true;
                        f.calls[cidx].callee = "__apsis_chan_try_send".to_string();
                        f.calls[cidx].inout_slots.clear();
                        new_insts.push(vid);
                    }
                    "chan_recv" if args.len() == 1 => {
                        needs_chan_recv = true;
                        f.calls[cidx].callee = "__apsis_chan_recv".to_string();
                        f.calls[cidx].inout_slots.clear();
                        new_insts.push(vid);
                    }
                    "chan_len" if args.len() == 1 => {
                        needs_chan_len = true;
                        f.calls[cidx].callee = "__apsis_chan_len".to_string();
                        f.calls[cidx].inout_slots.clear();
                        new_insts.push(vid);
                    }
                    "chan_select2" if args.len() == 2 => {
                        needs_chan_select2 = true;
                        f.calls[cidx].callee = "__apsis_chan_select2".to_string();
                        f.calls[cidx].inout_slots.clear();
                        new_insts.push(vid);
                    }
                    "chan_close" if args.len() == 1 => {
                        f.calls[cidx].callee = "arena_free".to_string();
                        f.calls[cidx].inout_slots.clear();
                        new_insts.push(vid);
                    }
                    "secret_buf_new" if args.len() == 1 => {
                        f.calls[cidx].callee = "arena_new".to_string();
                        f.calls[cidx].inout_slots.clear();
                        new_insts.push(vid);
                    }
                    "secret_buf_push" if args.len() == 2 => {
                        f.calls[cidx].callee = "arena_push".to_string();
                        f.calls[cidx].inout_slots.clear();
                        new_insts.push(vid);
                    }
                    "secret_buf_get" if args.len() == 2 => {
                        f.calls[cidx].callee = "arena_get".to_string();
                        f.calls[cidx].inout_slots.clear();
                        new_insts.push(vid);
                    }
                    "secret_buf_len" if args.len() == 1 => {
                        f.calls[cidx].callee = "arena_len".to_string();
                        f.calls[cidx].inout_slots.clear();
                        new_insts.push(vid);
                    }
                    "secret_buf_zeroize" if args.len() == 1 => {
                        needs_secret_zeroize = true;
                        f.calls[cidx].callee = "__apsis_secret_zeroize".to_string();
                        f.calls[cidx].inout_slots.clear();
                        new_insts.push(vid);
                    }
                    _ => {
                        new_insts.push(vid);
                    }
                }
            }

            f.blocks[bidx].insts = new_insts;
        }
        if !dead_str_vids.is_empty() {
            for bb in &mut f.blocks {
                bb.insts.retain(|v| !dead_str_vids.contains(v));
            }
        }
    }

    for worker in par_sum_workers {
        out.functions.push(build_par_sum_helper(&worker));
    }
    if needs_chan_recv {
        out.functions.push(build_chan_recv_helper());
    }
    if needs_chan_len {
        out.functions.push(build_chan_len_helper());
    }
    if needs_chan_try_send {
        out.functions.push(build_chan_try_send_helper());
    }
    if needs_chan_select2 {
        out.functions.push(build_chan_select2_helper());
    }
    if needs_secret_zeroize {
        out.functions.push(build_secret_zeroize_helper());
    }

    Ok(out)
}

fn extract_const_str(f: &IrFunction, vid: ValueId) -> Option<String> {
    let op = *f.ops.get(vid as usize)?;
    if op.opcode == OpCode::ConstStr {
        f.str_pool.get(op.a as usize).cloned()
    } else {
        None
    }
}

fn push_const_i64(f: &mut IrFunction, val: i64) -> ValueId {
    let pidx = f.int_pool.len() as u32;
    f.int_pool.push(val);
    let vid = f.ops.len() as ValueId;
    f.ops.push(IrOp {
        opcode: OpCode::ConstInt,
        ty: IrType::I64,
        flags: 0,
        a: pidx,
        b: 0,
    });
    vid
}

fn empty_fn(name: String, params: Vec<(String, IrType, bool)>, num_locals: u32) -> IrFunction {
    IrFunction {
        name,
        is_shader: false,
        is_test: false,
        is_bench: false,
        is_fuzz: false,
        is_const: false,
        max_stack_bytes: None,
        crystallize_min_traces: None,
        params,
        ret_ty: IrType::I64,
        ops: Vec::new(),
        blocks: Vec::new(),
        int_pool: Vec::new(),
        float_pool: Vec::new(),
        str_pool: Vec::new(),
        calls: Vec::new(),
        branches: Vec::new(),
        verifies: Vec::new(),
        handlers: Vec::new(),
        structs: Vec::new(),
        arrays: Vec::new(),
        num_locals,
    }
}

fn emit_op(f: &mut IrFunction, bb: usize, op: IrOp) -> ValueId {
    let vid = f.ops.len() as ValueId;
    f.ops.push(op);
    f.blocks[bb].insts.push(vid);
    vid
}

fn build_par_sum_helper(worker: &str) -> IrFunction {
    let mut f = empty_fn(
        format!("__apsis_par_sum_{worker}"),
        vec![
            ("start".into(), IrType::I64, false),
            ("end".into(), IrType::I64, false),
        ],
        2,
    );
    for (id, name) in [
        (0, "entry"),
        (1, "loop_hdr"),
        (2, "loop_body"),
        (3, "loop_exit"),
    ] {
        f.blocks.push(IrBlock {
            id,
            name: name.into(),
            insts: Vec::new(),
        });
    }

    // bb0: entry
    let p_start = emit_op(
        &mut f,
        0,
        IrOp {
            opcode: OpCode::Param,
            ty: IrType::I64,
            flags: 0,
            a: 0,
            b: 0,
        },
    );
    let p_end = emit_op(
        &mut f,
        0,
        IrOp {
            opcode: OpCode::Param,
            ty: IrType::I64,
            flags: 0,
            a: 1,
            b: 0,
        },
    );
    let z = push_const_i64(&mut f, 0);
    f.blocks[0].insts.push(z);
    let one = push_const_i64(&mut f, 1);
    f.blocks[0].insts.push(one);
    // slot 0 = i = start; slot 1 = acc = 0
    emit_op(
        &mut f,
        0,
        IrOp {
            opcode: OpCode::Move,
            ty: IrType::I64,
            flags: 0,
            a: 0,
            b: p_start,
        },
    );
    emit_op(
        &mut f,
        0,
        IrOp {
            opcode: OpCode::Move,
            ty: IrType::I64,
            flags: 0,
            a: 1,
            b: z,
        },
    );
    emit_op(
        &mut f,
        0,
        IrOp {
            opcode: OpCode::Jump,
            ty: IrType::Void,
            flags: 0,
            a: 1,
            b: 0,
        },
    );

    // bb1: loop_hdr
    let iv = emit_op(
        &mut f,
        1,
        IrOp {
            opcode: OpCode::Move,
            ty: IrType::I64,
            flags: 1,
            a: 0,
            b: 0,
        },
    );
    let cond = emit_op(
        &mut f,
        1,
        IrOp {
            opcode: OpCode::Lt,
            ty: IrType::Bool,
            flags: 0,
            a: iv,
            b: p_end,
        },
    );
    let bidx = f.branches.len() as u32;
    f.branches.push(BranchExtra {
        cond,
        then_bb: 2,
        else_bb: 3,
    });
    emit_op(
        &mut f,
        1,
        IrOp {
            opcode: OpCode::BranchIf,
            ty: IrType::Void,
            flags: 0,
            a: bidx,
            b: 0,
        },
    );

    // bb2: loop_body
    let iv2 = emit_op(
        &mut f,
        2,
        IrOp {
            opcode: OpCode::Move,
            ty: IrType::I64,
            flags: 1,
            a: 0,
            b: 0,
        },
    );
    let cidx = f.calls.len() as u32;
    f.calls.push(CallExtra {
        callee: worker.to_string(),
        args: vec![iv2],
        inout_slots: Vec::new(),
    });
    let w = emit_op(
        &mut f,
        2,
        IrOp {
            opcode: OpCode::Call,
            ty: IrType::I64,
            flags: 0,
            a: cidx,
            b: 0,
        },
    );
    let acc = emit_op(
        &mut f,
        2,
        IrOp {
            opcode: OpCode::Move,
            ty: IrType::I64,
            flags: 1,
            a: 1,
            b: 0,
        },
    );
    let acc2 = emit_op(
        &mut f,
        2,
        IrOp {
            opcode: OpCode::Add,
            ty: IrType::I64,
            flags: 0,
            a: acc,
            b: w,
        },
    );
    emit_op(
        &mut f,
        2,
        IrOp {
            opcode: OpCode::Move,
            ty: IrType::I64,
            flags: 0,
            a: 1,
            b: acc2,
        },
    );
    let iv3 = emit_op(
        &mut f,
        2,
        IrOp {
            opcode: OpCode::Add,
            ty: IrType::I64,
            flags: 0,
            a: iv2,
            b: one,
        },
    );
    emit_op(
        &mut f,
        2,
        IrOp {
            opcode: OpCode::Move,
            ty: IrType::I64,
            flags: 0,
            a: 0,
            b: iv3,
        },
    );
    emit_op(
        &mut f,
        2,
        IrOp {
            opcode: OpCode::Jump,
            ty: IrType::Void,
            flags: 0,
            a: 1,
            b: 0,
        },
    );

    // bb3: loop_exit
    let res = emit_op(
        &mut f,
        3,
        IrOp {
            opcode: OpCode::Move,
            ty: IrType::I64,
            flags: 1,
            a: 1,
            b: 0,
        },
    );
    emit_op(
        &mut f,
        3,
        IrOp {
            opcode: OpCode::Ret,
            ty: IrType::I64,
            flags: 0,
            a: res,
            b: 0,
        },
    );

    f
}

fn build_chan_recv_helper() -> IrFunction {
    let mut f = empty_fn(
        "__apsis_chan_recv".into(),
        vec![("ch".into(), IrType::I64, false)],
        0,
    );
    f.blocks.push(IrBlock {
        id: 0,
        name: "entry".into(),
        insts: Vec::new(),
    });

    let ch = emit_op(
        &mut f,
        0,
        IrOp {
            opcode: OpCode::Param,
            ty: IrType::I64,
            flags: 0,
            a: 0,
            b: 0,
        },
    );
    let z = push_const_i64(&mut f, 0);
    f.blocks[0].insts.push(z);
    let one = push_const_i64(&mut f, 1);
    f.blocks[0].insts.push(one);

    let c_idx = f.calls.len() as u32;
    f.calls.push(CallExtra {
        callee: "arena_get".into(),
        args: vec![ch, z],
        inout_slots: Vec::new(),
    });
    let ridx = emit_op(
        &mut f,
        0,
        IrOp {
            opcode: OpCode::Call,
            ty: IrType::I64,
            flags: 0,
            a: c_idx,
            b: 0,
        },
    );

    let c_val = f.calls.len() as u32;
    f.calls.push(CallExtra {
        callee: "arena_get".into(),
        args: vec![ch, ridx],
        inout_slots: Vec::new(),
    });
    let val = emit_op(
        &mut f,
        0,
        IrOp {
            opcode: OpCode::Call,
            ty: IrType::I64,
            flags: 0,
            a: c_val,
            b: 0,
        },
    );

    let next_idx = emit_op(
        &mut f,
        0,
        IrOp {
            opcode: OpCode::Add,
            ty: IrType::I64,
            flags: 0,
            a: ridx,
            b: one,
        },
    );

    let c_set = f.calls.len() as u32;
    f.calls.push(CallExtra {
        callee: "arena_set".into(),
        args: vec![ch, z, next_idx],
        inout_slots: Vec::new(),
    });
    emit_op(
        &mut f,
        0,
        IrOp {
            opcode: OpCode::Call,
            ty: IrType::Void,
            flags: 0,
            a: c_set,
            b: 0,
        },
    );

    emit_op(
        &mut f,
        0,
        IrOp {
            opcode: OpCode::Ret,
            ty: IrType::I64,
            flags: 0,
            a: val,
            b: 0,
        },
    );

    f
}

/// Overwrites every word in a `~SecretBuf` (`arena_len` words) with `0` before resetting.
fn build_secret_zeroize_helper() -> IrFunction {
    let mut f = empty_fn(
        "__apsis_secret_zeroize".into(),
        vec![("sb".into(), IrType::I64, false)],
        1,
    );
    for (id, name) in [
        (0, "entry"),
        (1, "zero_hdr"),
        (2, "zero_body"),
        (3, "zero_done"),
    ] {
        f.blocks.push(IrBlock {
            id,
            name: name.into(),
            insts: Vec::new(),
        });
    }

    let sb = emit_op(
        &mut f,
        0,
        IrOp {
            opcode: OpCode::Param,
            ty: IrType::I64,
            flags: 0,
            a: 0,
            b: 0,
        },
    );
    let z = push_const_i64(&mut f, 0);
    f.blocks[0].insts.push(z);
    let one = push_const_i64(&mut f, 1);
    f.blocks[0].insts.push(one);
    let c_len = f.calls.len() as u32;
    f.calls.push(CallExtra {
        callee: "arena_len".into(),
        args: vec![sb],
        inout_slots: Vec::new(),
    });
    let len = emit_op(
        &mut f,
        0,
        IrOp {
            opcode: OpCode::Call,
            ty: IrType::I64,
            flags: 0,
            a: c_len,
            b: 0,
        },
    );
    emit_op(
        &mut f,
        0,
        IrOp {
            opcode: OpCode::Move,
            ty: IrType::I64,
            flags: 0,
            a: 0,
            b: z,
        },
    );
    emit_op(
        &mut f,
        0,
        IrOp {
            opcode: OpCode::Jump,
            ty: IrType::Void,
            flags: 0,
            a: 1,
            b: 0,
        },
    );

    // bb1: header
    let iv = emit_op(
        &mut f,
        1,
        IrOp {
            opcode: OpCode::Move,
            ty: IrType::I64,
            flags: 1,
            a: 0,
            b: 0,
        },
    );
    let cond = emit_op(
        &mut f,
        1,
        IrOp {
            opcode: OpCode::Lt,
            ty: IrType::Bool,
            flags: 0,
            a: iv,
            b: len,
        },
    );
    let bidx = f.branches.len() as u32;
    f.branches.push(BranchExtra {
        cond,
        then_bb: 2,
        else_bb: 3,
    });
    emit_op(
        &mut f,
        1,
        IrOp {
            opcode: OpCode::BranchIf,
            ty: IrType::Void,
            flags: 0,
            a: bidx,
            b: 0,
        },
    );

    // bb2: body (`arena_set(sb, i, 0); i += 1`)
    let iv2 = emit_op(
        &mut f,
        2,
        IrOp {
            opcode: OpCode::Move,
            ty: IrType::I64,
            flags: 1,
            a: 0,
            b: 0,
        },
    );
    let c_set = f.calls.len() as u32;
    f.calls.push(CallExtra {
        callee: "arena_set".into(),
        args: vec![sb, iv2, z],
        inout_slots: Vec::new(),
    });
    emit_op(
        &mut f,
        2,
        IrOp {
            opcode: OpCode::Call,
            ty: IrType::Void,
            flags: 0,
            a: c_set,
            b: 0,
        },
    );
    let iv3 = emit_op(
        &mut f,
        2,
        IrOp {
            opcode: OpCode::Add,
            ty: IrType::I64,
            flags: 0,
            a: iv2,
            b: one,
        },
    );
    emit_op(
        &mut f,
        2,
        IrOp {
            opcode: OpCode::Move,
            ty: IrType::I64,
            flags: 0,
            a: 0,
            b: iv3,
        },
    );
    emit_op(
        &mut f,
        2,
        IrOp {
            opcode: OpCode::Jump,
            ty: IrType::Void,
            flags: 0,
            a: 1,
            b: 0,
        },
    );

    // bb3: reset & return 0
    let c_rst = f.calls.len() as u32;
    f.calls.push(CallExtra {
        callee: "arena_reset".into(),
        args: vec![sb],
        inout_slots: Vec::new(),
    });
    emit_op(
        &mut f,
        3,
        IrOp {
            opcode: OpCode::Call,
            ty: IrType::Void,
            flags: 0,
            a: c_rst,
            b: 0,
        },
    );
    emit_op(
        &mut f,
        3,
        IrOp {
            opcode: OpCode::Ret,
            ty: IrType::I64,
            flags: 0,
            a: z,
            b: 0,
        },
    );

    f
}

fn build_chan_len_helper() -> IrFunction {
    let mut f = empty_fn(
        "__apsis_chan_len".into(),
        vec![("ch".into(), IrType::I64, false)],
        0,
    );
    f.blocks.push(IrBlock {
        id: 0,
        name: "entry".into(),
        insts: Vec::new(),
    });
    let ch = emit_op(
        &mut f,
        0,
        IrOp {
            opcode: OpCode::Param,
            ty: IrType::I64,
            flags: 0,
            a: 0,
            b: 0,
        },
    );
    let z = push_const_i64(&mut f, 0);
    f.blocks[0].insts.push(z);
    let c_len = f.calls.len() as u32;
    f.calls.push(CallExtra {
        callee: "arena_len".into(),
        args: vec![ch],
        inout_slots: Vec::new(),
    });
    let alen = emit_op(
        &mut f,
        0,
        IrOp {
            opcode: OpCode::Call,
            ty: IrType::I64,
            flags: 0,
            a: c_len,
            b: 0,
        },
    );
    let c_idx = f.calls.len() as u32;
    f.calls.push(CallExtra {
        callee: "arena_get".into(),
        args: vec![ch, z],
        inout_slots: Vec::new(),
    });
    let ridx = emit_op(
        &mut f,
        0,
        IrOp {
            opcode: OpCode::Call,
            ty: IrType::I64,
            flags: 0,
            a: c_idx,
            b: 0,
        },
    );
    let diff = emit_op(
        &mut f,
        0,
        IrOp {
            opcode: OpCode::Sub,
            ty: IrType::I64,
            flags: 0,
            a: alen,
            b: ridx,
        },
    );
    emit_op(
        &mut f,
        0,
        IrOp {
            opcode: OpCode::Ret,
            ty: IrType::I64,
            flags: 0,
            a: diff,
            b: 0,
        },
    );
    f
}

fn build_chan_try_send_helper() -> IrFunction {
    let mut f = empty_fn(
        "__apsis_chan_try_send".into(),
        vec![
            ("ch".into(), IrType::I64, false),
            ("val".into(), IrType::I64, false),
        ],
        0,
    );
    for (id, name) in [(0, "entry"), (1, "ok"), (2, "full")] {
        f.blocks.push(IrBlock {
            id,
            name: name.into(),
            insts: Vec::new(),
        });
    }
    let ch = emit_op(
        &mut f,
        0,
        IrOp {
            opcode: OpCode::Param,
            ty: IrType::I64,
            flags: 0,
            a: 0,
            b: 0,
        },
    );
    let val = emit_op(
        &mut f,
        0,
        IrOp {
            opcode: OpCode::Param,
            ty: IrType::I64,
            flags: 0,
            a: 1,
            b: 0,
        },
    );
    let c_len = f.calls.len() as u32;
    f.calls.push(CallExtra {
        callee: "arena_len".into(),
        args: vec![ch],
        inout_slots: Vec::new(),
    });
    let alen = emit_op(
        &mut f,
        0,
        IrOp {
            opcode: OpCode::Call,
            ty: IrType::I64,
            flags: 0,
            a: c_len,
            b: 0,
        },
    );
    let c_cap = f.calls.len() as u32;
    f.calls.push(CallExtra {
        callee: "arena_cap".into(),
        args: vec![ch],
        inout_slots: Vec::new(),
    });
    let acap = emit_op(
        &mut f,
        0,
        IrOp {
            opcode: OpCode::Call,
            ty: IrType::I64,
            flags: 0,
            a: c_cap,
            b: 0,
        },
    );
    let has_room = emit_op(
        &mut f,
        0,
        IrOp {
            opcode: OpCode::Lt,
            ty: IrType::Bool,
            flags: 0,
            a: alen,
            b: acap,
        },
    );
    let bidx = f.branches.len() as u32;
    f.branches.push(BranchExtra {
        cond: has_room,
        then_bb: 1,
        else_bb: 2,
    });
    emit_op(
        &mut f,
        0,
        IrOp {
            opcode: OpCode::BranchIf,
            ty: IrType::Void,
            flags: 0,
            a: bidx,
            b: 0,
        },
    );

    // bb1: push & return 1
    let c_push = f.calls.len() as u32;
    f.calls.push(CallExtra {
        callee: "arena_push".into(),
        args: vec![ch, val],
        inout_slots: Vec::new(),
    });
    emit_op(
        &mut f,
        1,
        IrOp {
            opcode: OpCode::Call,
            ty: IrType::I64,
            flags: 0,
            a: c_push,
            b: 0,
        },
    );
    let one = push_const_i64(&mut f, 1);
    f.blocks[1].insts.push(one);
    emit_op(
        &mut f,
        1,
        IrOp {
            opcode: OpCode::Ret,
            ty: IrType::I64,
            flags: 0,
            a: one,
            b: 0,
        },
    );

    // bb2: full -> return 0
    let zero = push_const_i64(&mut f, 0);
    f.blocks[2].insts.push(zero);
    emit_op(
        &mut f,
        2,
        IrOp {
            opcode: OpCode::Ret,
            ty: IrType::I64,
            flags: 0,
            a: zero,
            b: 0,
        },
    );
    f
}

fn build_chan_select2_helper() -> IrFunction {
    let mut f = empty_fn(
        "__apsis_chan_select2".into(),
        vec![
            ("c1".into(), IrType::I64, false),
            ("c2".into(), IrType::I64, false),
        ],
        0,
    );
    for (id, name) in [
        (0, "entry"),
        (1, "hit1"),
        (2, "check2"),
        (3, "hit2"),
        (4, "none"),
    ] {
        f.blocks.push(IrBlock {
            id,
            name: name.into(),
            insts: Vec::new(),
        });
    }
    let c1 = emit_op(
        &mut f,
        0,
        IrOp {
            opcode: OpCode::Param,
            ty: IrType::I64,
            flags: 0,
            a: 0,
            b: 0,
        },
    );
    let c2 = emit_op(
        &mut f,
        0,
        IrOp {
            opcode: OpCode::Param,
            ty: IrType::I64,
            flags: 0,
            a: 1,
            b: 0,
        },
    );
    let z = push_const_i64(&mut f, 0);
    f.blocks[0].insts.push(z);

    // Check c1 ready: arena_len(c1) > arena_get(c1, 0)
    let call_l1 = f.calls.len() as u32;
    f.calls.push(CallExtra {
        callee: "arena_len".into(),
        args: vec![c1],
        inout_slots: Vec::new(),
    });
    let l1 = emit_op(
        &mut f,
        0,
        IrOp {
            opcode: OpCode::Call,
            ty: IrType::I64,
            flags: 0,
            a: call_l1,
            b: 0,
        },
    );
    let call_r1 = f.calls.len() as u32;
    f.calls.push(CallExtra {
        callee: "arena_get".into(),
        args: vec![c1, z],
        inout_slots: Vec::new(),
    });
    let r1 = emit_op(
        &mut f,
        0,
        IrOp {
            opcode: OpCode::Call,
            ty: IrType::I64,
            flags: 0,
            a: call_r1,
            b: 0,
        },
    );
    let ok1 = emit_op(
        &mut f,
        0,
        IrOp {
            opcode: OpCode::Gt,
            ty: IrType::Bool,
            flags: 0,
            a: l1,
            b: r1,
        },
    );
    let b1 = f.branches.len() as u32;
    f.branches.push(BranchExtra {
        cond: ok1,
        then_bb: 1,
        else_bb: 2,
    });
    emit_op(
        &mut f,
        0,
        IrOp {
            opcode: OpCode::BranchIf,
            ty: IrType::Void,
            flags: 0,
            a: b1,
            b: 0,
        },
    );

    // bb1: return 1
    let one = push_const_i64(&mut f, 1);
    f.blocks[1].insts.push(one);
    emit_op(
        &mut f,
        1,
        IrOp {
            opcode: OpCode::Ret,
            ty: IrType::I64,
            flags: 0,
            a: one,
            b: 0,
        },
    );

    // bb2: check c2 ready
    let call_l2 = f.calls.len() as u32;
    f.calls.push(CallExtra {
        callee: "arena_len".into(),
        args: vec![c2],
        inout_slots: Vec::new(),
    });
    let l2 = emit_op(
        &mut f,
        2,
        IrOp {
            opcode: OpCode::Call,
            ty: IrType::I64,
            flags: 0,
            a: call_l2,
            b: 0,
        },
    );
    let call_r2 = f.calls.len() as u32;
    f.calls.push(CallExtra {
        callee: "arena_get".into(),
        args: vec![c2, z],
        inout_slots: Vec::new(),
    });
    let r2 = emit_op(
        &mut f,
        2,
        IrOp {
            opcode: OpCode::Call,
            ty: IrType::I64,
            flags: 0,
            a: call_r2,
            b: 0,
        },
    );
    let ok2 = emit_op(
        &mut f,
        2,
        IrOp {
            opcode: OpCode::Gt,
            ty: IrType::Bool,
            flags: 0,
            a: l2,
            b: r2,
        },
    );
    let b2 = f.branches.len() as u32;
    f.branches.push(BranchExtra {
        cond: ok2,
        then_bb: 3,
        else_bb: 4,
    });
    emit_op(
        &mut f,
        2,
        IrOp {
            opcode: OpCode::BranchIf,
            ty: IrType::Void,
            flags: 0,
            a: b2,
            b: 0,
        },
    );

    // bb3: return 2
    let two = push_const_i64(&mut f, 2);
    f.blocks[3].insts.push(two);
    emit_op(
        &mut f,
        3,
        IrOp {
            opcode: OpCode::Ret,
            ty: IrType::I64,
            flags: 0,
            a: two,
            b: 0,
        },
    );

    // bb4: return 0
    emit_op(
        &mut f,
        4,
        IrOp {
            opcode: OpCode::Ret,
            ty: IrType::I64,
            flags: 0,
            a: z,
            b: 0,
        },
    );
    f
}
