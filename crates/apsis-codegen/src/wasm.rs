//! Direct WebAssembly (`wasm32`) binary module emitter from `ApsisIR`.
//! Zero LLVM, zero `wasm-ld` — emits valid `.wasm` bytecode directly for browser & edge execution.

use std::collections::BTreeMap;
use apsis_ir::{IrFunction, IrModule, IrType, OpCode, ValueId};

pub fn emit_wasm_module(module: &IrModule) -> Result<Vec<u8>, String> {
    let mut fn_indices = BTreeMap::new();
    let ret_types: BTreeMap<String, IrType> =
        module.functions.iter().map(|f| (f.name.clone(), f.ret_ty)).collect();
    if let Some(e) = module.lowering_errors.first() {
        return Err(e.clone());
    }
    for (idx, f) in module.functions.iter().enumerate() {
        fn_indices.insert(f.name.clone(), idx as u32);
    }

    let mut wasm = Vec::from(&b"\0asm\x01\x00\x00\x00"[..]);

    // Section 1: Type section
    let mut type_sec = Vec::new();
    push_leb_u32(&mut type_sec, module.functions.len() as u32);
    for f in &module.functions {
        type_sec.push(0x60); // func
        push_leb_u32(&mut type_sec, f.params.len() as u32);
        for (_, pty, _) in &f.params {
            type_sec.push(wasm_valtype(*pty));
        }
        if f.ret_ty == IrType::Void {
            push_leb_u32(&mut type_sec, 0);
        } else {
            push_leb_u32(&mut type_sec, 1);
            type_sec.push(wasm_valtype(f.ret_ty));
        }
    }
    push_section(&mut wasm, 1, &type_sec);

    // Section 3: Function section
    let mut func_sec = Vec::new();
    push_leb_u32(&mut func_sec, module.functions.len() as u32);
    for i in 0..module.functions.len() {
        push_leb_u32(&mut func_sec, i as u32);
    }
    push_section(&mut wasm, 3, &func_sec);

    // Section 5: Memory section (16 pages = 1 MiB linear memory for deterministic Arenas)
    let mem_sec = vec![1, 0x00, 16];
    push_section(&mut wasm, 5, &mem_sec);

    // Section 6: Global section (global 0: mutable i32 `__arena_sp` initialized to 16)
    let glob_sec = vec![1, 0x7F, 0x01, 0x41, 16, 0x0B];
    push_section(&mut wasm, 6, &glob_sec);

    // Section 7: Export section (export every Apsis function for Wasm playground inspection)
    let mut exp_sec = Vec::new();
    push_leb_u32(&mut exp_sec, module.functions.len() as u32);
    for (idx, f) in module.functions.iter().enumerate() {
        push_leb_u32(&mut exp_sec, f.name.len() as u32);
        exp_sec.extend_from_slice(f.name.as_bytes());
        exp_sec.push(0x00); // func export
        push_leb_u32(&mut exp_sec, idx as u32);
    }
    push_section(&mut wasm, 7, &exp_sec);

    // Section 10: Code section
    let mut code_sec = Vec::new();
    push_leb_u32(&mut code_sec, module.functions.len() as u32);
    for f in &module.functions {
        let body = emit_wasm_fn_body(f, &fn_indices, &ret_types)?;
        push_leb_u32(&mut code_sec, body.len() as u32);
        code_sec.extend_from_slice(&body);
    }
    push_section(&mut wasm, 10, &code_sec);

    Ok(wasm)
}

fn wasm_valtype(ty: IrType) -> u8 {
    match ty {
        IrType::F64 => 0x7C, // f64
        _ => 0x7E,           // i64 (uniform 64-bit integer/bool/handle representation)
    }
}

fn emit_wasm_fn_body(
    f: &IrFunction,
    fn_indices: &BTreeMap<String, u32>,
    ret_types: &BTreeMap<String, IrType>,
) -> Result<Vec<u8>, String> {
    let callee_returns_value = |name: &str| ret_types.get(name).is_some_and(|t| *t != IrType::Void);
    // Map each SSA `ValueId` and mutable `slot` to a Wasm local index after parameters
    let base_slots = f.params.len() as u32;
    let base_regs = base_slots + f.num_locals;
    let total_extra = f.num_locals + (f.ops.len() as u32) + 1; // +1 for dispatch `pc_bb`

    let mut local_types = Vec::with_capacity(total_extra as usize);
    // Slot locals default to i64 unless initialized from f64
    let mut slot_tys = vec![IrType::I64; f.num_locals as usize];
    for op in &f.ops {
        if op.opcode == OpCode::Move && (op.a as usize) < slot_tys.len() {
            slot_tys[op.a as usize] = op.ty;
        }
    }
    for sty in slot_tys {
        local_types.push(wasm_valtype(sty));
    }
    for op in &f.ops {
        local_types.push(wasm_valtype(op.ty));
    }
    let bb_local = base_regs + (f.ops.len() as u32);
    local_types.push(0x7F); // i32 basic-block state machine selector
    let arena_ptr_local = bb_local + 1;
    local_types.push(0x7F); // i32 scratch pointer for Arena ops
    let arena_idx_local = bb_local + 2;
    local_types.push(0x7E); // i64 scratch index for Arena push

    let mut body = Vec::new();
    // Encode local declarations as `(1, type)` runs
    push_leb_u32(&mut body, local_types.len() as u32);
    for lt in local_types {
        push_leb_u32(&mut body, 1);
        body.push(lt);
    }

    let reg_local = |vid: ValueId| -> u32 { base_regs + vid };
    let slot_local = |s: u32| -> u32 { base_slots + s };

    // State-machine loop over CFG blocks (`loop { ... }`) so arbitrary `Jump`/`BranchIf` CFGs work in structured Wasm!
    body.push(0x41); // i32.const 0
    push_leb_i32(&mut body, 0);
    body.push(0x21); // local.set $bb_local
    push_leb_u32(&mut body, bb_local);

    body.push(0x03); // loop (empty blocktype 0x40)
    body.push(0x40);

    for bb in &f.blocks {
        // if ($bb_local == bb.id) { ... }
        body.push(0x20); // local.get $bb_local
        push_leb_u32(&mut body, bb_local);
        body.push(0x41); // i32.const bb.id
        push_leb_i32(&mut body, bb.id as i32);
        body.push(0x46); // i32.eq
        body.push(0x04); // if (void)
        body.push(0x40);

        for &vid in &bb.insts {
            let op = f.ops[vid as usize];
            let dst = reg_local(vid);
            match op.opcode {
                OpCode::Nop => {}
                OpCode::Param => {
                    body.push(0x20); // local.get param
                    push_leb_u32(&mut body, op.a);
                    body.push(0x21); // local.set dst
                    push_leb_u32(&mut body, dst);
                }
                OpCode::ConstInt => {
                    body.push(0x42); // i64.const
                    push_leb_i64(&mut body, f.int_pool[op.a as usize]);
                    body.push(0x21);
                    push_leb_u32(&mut body, dst);
                }
                OpCode::ConstBool => {
                    body.push(0x42);
                    push_leb_i64(&mut body, i64::from(op.a != 0));
                    body.push(0x21);
                    push_leb_u32(&mut body, dst);
                }
                OpCode::ConstStr => {
                    body.push(0x42); // i64.const (interned string handle)
                    push_leb_i64(&mut body, i64::from(op.a));
                    body.push(0x21);
                    push_leb_u32(&mut body, dst);
                }
                OpCode::ConstFloat => {
                    body.push(0x44); // f64.const
                    body.extend_from_slice(&f.float_pool[op.a as usize].to_le_bytes());
                    body.push(0x21);
                    push_leb_u32(&mut body, dst);
                }
                OpCode::Move => {
                    if op.flags == 0 {
                        body.push(0x20);
                        push_leb_u32(&mut body, reg_local(op.b));
                        body.push(0x22); // local.tee slot
                        push_leb_u32(&mut body, slot_local(op.a));
                        body.push(0x21);
                        push_leb_u32(&mut body, dst);
                    } else {
                        body.push(0x20);
                        push_leb_u32(&mut body, slot_local(op.a));
                        body.push(0x21);
                        push_leb_u32(&mut body, dst);
                    }
                }
                OpCode::Neg => {
                    if op.ty == IrType::F64 {
                        body.push(0x20);
                        push_leb_u32(&mut body, reg_local(op.a));
                        body.push(0x9A); // f64.neg
                    } else {
                        body.push(0x42);
                        push_leb_i64(&mut body, 0);
                        body.push(0x20);
                        push_leb_u32(&mut body, reg_local(op.a));
                        body.push(0x7D); // i64.sub
                    }
                    body.push(0x21);
                    push_leb_u32(&mut body, dst);
                }
                OpCode::Add | OpCode::Sub | OpCode::Mul | OpCode::Div | OpCode::Rem => {
                    body.push(0x20);
                    push_leb_u32(&mut body, reg_local(op.a));
                    body.push(0x20);
                    push_leb_u32(&mut body, reg_local(op.b));
                    let wop = match (op.ty, op.opcode) {
                        (IrType::F64, OpCode::Add) => 0xA0,
                        (IrType::F64, OpCode::Sub) => 0xA1,
                        (IrType::F64, OpCode::Mul) => 0xA2,
                        (IrType::F64, OpCode::Div) => 0xA3,
                        (_, OpCode::Add) => 0x7C,
                        (_, OpCode::Sub) => 0x7D,
                        (_, OpCode::Mul) => 0x7E,
                        (_, OpCode::Div) => 0x7F,
                        (_, OpCode::Rem) => 0x81,
                        _ => {
                            return Err(format!(
                                "`%` on f64 is not supported on wasm32 (in `{}`)",
                                f.name
                            ))
                        }
                    };
                    body.push(wop);
                    body.push(0x21);
                    push_leb_u32(&mut body, dst);
                }
                OpCode::Eq | OpCode::NotEq | OpCode::Lt | OpCode::LtEq | OpCode::Gt | OpCode::GtEq => {
                    let is_f64 = f.ops[op.a as usize].ty == IrType::F64;
                    body.push(0x20);
                    push_leb_u32(&mut body, reg_local(op.a));
                    body.push(0x20);
                    push_leb_u32(&mut body, reg_local(op.b));
                    let cmp_op = match (is_f64, op.opcode) {
                        (true, OpCode::Eq) => 0x61,
                        (true, OpCode::NotEq) => 0x62,
                        (true, OpCode::Lt) => 0x63,
                        (true, OpCode::Gt) => 0x64,
                        (true, OpCode::LtEq) => 0x65,
                        (true, OpCode::GtEq) => 0x66,
                        (false, OpCode::Eq) => 0x51,
                        (false, OpCode::NotEq) => 0x52,
                        (false, OpCode::Lt) => 0x53,
                        (false, OpCode::Gt) => 0x55,
                        (false, OpCode::LtEq) => 0x57,
                        (false, OpCode::GtEq) => 0x59,
                        _ => unreachable!(),
                    };
                    body.push(cmp_op);
                    body.push(0xAC); // i64.extend_i32_u
                    body.push(0x21);
                    push_leb_u32(&mut body, dst);
                }
                OpCode::Call | OpCode::EffectCall => {
                    let c = &f.calls[op.a as usize];
                    match c.callee.as_str() {
                        "arena_new" | "place_sram" | "place_dram" if c.args.len() == 1 => {
                            body.push(0x23);
                            push_leb_u32(&mut body, 0); // global.get 0
                            body.push(0x22);
                            push_leb_u32(&mut body, arena_ptr_local); // local.tee ptr
                            body.push(0x42);
                            push_leb_i64(&mut body, 0);
                            body.extend_from_slice(&[0x37, 0x03, 0x00]); // i64.store align=8 offset=0
                            body.push(0x20);
                            push_leb_u32(&mut body, arena_ptr_local);
                            body.push(0x20);
                            push_leb_u32(&mut body, reg_local(c.args[0]));
                            body.extend_from_slice(&[0x37, 0x03, 0x08]); // i64.store align=8 offset=8
                            body.push(0x20);
                            push_leb_u32(&mut body, arena_ptr_local);
                            body.push(0x41);
                            push_leb_i64(&mut body, 16);
                            body.push(0x6A); // i32.add
                            body.push(0x20);
                            push_leb_u32(&mut body, reg_local(c.args[0]));
                            body.push(0xA7); // i32.wrap_i64
                            body.push(0x41);
                            push_leb_i64(&mut body, 3);
                            body.push(0x74); // i32.shl (*8)
                            body.push(0x6A); // i32.add
                            body.push(0x24);
                            push_leb_u32(&mut body, 0); // global.set 0
                            body.push(0x20);
                            push_leb_u32(&mut body, arena_ptr_local);
                            body.push(0xAD); // i64.extend_i32_u
                            body.push(0x21);
                            push_leb_u32(&mut body, dst);
                            continue;
                        }
                        "arena_push" | "place_push" if c.args.len() == 2 => {
                            body.push(0x20);
                            push_leb_u32(&mut body, reg_local(c.args[0]));
                            body.push(0xA7);
                            body.push(0x22);
                            push_leb_u32(&mut body, arena_ptr_local);
                            body.extend_from_slice(&[0x29, 0x03, 0x00]); // i64.load offset=0 (idx)
                            body.push(0x21);
                            push_leb_u32(&mut body, arena_idx_local);
                            body.push(0x20);
                            push_leb_u32(&mut body, arena_ptr_local);
                            body.push(0x20);
                            push_leb_u32(&mut body, arena_idx_local);
                            body.push(0xA7);
                            body.push(0x41);
                            push_leb_i64(&mut body, 3);
                            body.push(0x74);
                            body.push(0x6A);
                            body.push(0x20);
                            push_leb_u32(&mut body, reg_local(c.args[1]));
                            body.extend_from_slice(&[0x37, 0x03, 0x10]); // i64.store offset=16
                            body.push(0x20);
                            push_leb_u32(&mut body, arena_ptr_local);
                            body.push(0x20);
                            push_leb_u32(&mut body, arena_idx_local);
                            body.push(0x42);
                            push_leb_i64(&mut body, 1);
                            body.push(0x7C); // i64.add
                            body.extend_from_slice(&[0x37, 0x03, 0x00]);
                            body.push(0x20);
                            push_leb_u32(&mut body, arena_idx_local);
                            body.push(0x21);
                            push_leb_u32(&mut body, dst);
                            continue;
                        }
                        "arena_get" | "place_get" if c.args.len() == 2 => {
                            body.push(0x20);
                            push_leb_u32(&mut body, reg_local(c.args[0]));
                            body.push(0xA7);
                            body.push(0x20);
                            push_leb_u32(&mut body, reg_local(c.args[1]));
                            body.push(0xA7);
                            body.push(0x41);
                            push_leb_i64(&mut body, 3);
                            body.push(0x74);
                            body.push(0x6A);
                            body.extend_from_slice(&[0x29, 0x03, 0x10]);
                            body.push(0x21);
                            push_leb_u32(&mut body, dst);
                            continue;
                        }
                        "arena_set" | "place_set" if c.args.len() == 3 => {
                            body.push(0x20);
                            push_leb_u32(&mut body, reg_local(c.args[0]));
                            body.push(0xA7);
                            body.push(0x20);
                            push_leb_u32(&mut body, reg_local(c.args[1]));
                            body.push(0xA7);
                            body.push(0x41);
                            push_leb_i64(&mut body, 3);
                            body.push(0x74);
                            body.push(0x6A);
                            body.push(0x20);
                            push_leb_u32(&mut body, reg_local(c.args[2]));
                            body.extend_from_slice(&[0x37, 0x03, 0x10]);
                            continue;
                        }
                        "arena_len" | "place_len" if c.args.len() == 1 => {
                            body.push(0x20);
                            push_leb_u32(&mut body, reg_local(c.args[0]));
                            body.push(0xA7);
                            body.extend_from_slice(&[0x29, 0x03, 0x00]);
                            body.push(0x21);
                            push_leb_u32(&mut body, dst);
                            continue;
                        }
                        "arena_cap" | "place_cap" if c.args.len() == 1 => {
                            body.push(0x20);
                            push_leb_u32(&mut body, reg_local(c.args[0]));
                            body.push(0xA7);
                            body.extend_from_slice(&[0x29, 0x03, 0x08]);
                            body.push(0x21);
                            push_leb_u32(&mut body, dst);
                            continue;
                        }
                        "arena_reset" | "place_reset" if c.args.len() == 1 => {
                            body.push(0x20);
                            push_leb_u32(&mut body, reg_local(c.args[0]));
                            body.push(0xA7);
                            body.push(0x42);
                            push_leb_i64(&mut body, 0);
                            body.extend_from_slice(&[0x37, 0x03, 0x00]);
                            continue;
                        }
                        "place_dma_copy" if c.args.len() == 2 => {
                            // count = min(src.len, dst.cap)
                            body.push(0x20);
                            push_leb_u32(&mut body, reg_local(c.args[1]));
                            body.push(0xA7);
                            body.extend_from_slice(&[0x29, 0x03, 0x00]); // src.len
                            body.push(0x20);
                            push_leb_u32(&mut body, reg_local(c.args[0]));
                            body.push(0xA7);
                            body.extend_from_slice(&[0x29, 0x03, 0x08]); // dst.cap
                            body.push(0x20);
                            push_leb_u32(&mut body, reg_local(c.args[1]));
                            body.push(0xA7);
                            body.extend_from_slice(&[0x29, 0x03, 0x00]); // src.len
                            body.push(0x20);
                            push_leb_u32(&mut body, reg_local(c.args[0]));
                            body.push(0xA7);
                            body.extend_from_slice(&[0x29, 0x03, 0x08]); // dst.cap
                            body.push(0x58); // i64.le_u
                            body.push(0x1B); // select -> count
                            body.push(0x21);
                            push_leb_u32(&mut body, arena_idx_local);
                            // dst.len = count
                            body.push(0x20);
                            push_leb_u32(&mut body, reg_local(c.args[0]));
                            body.push(0xA7);
                            body.push(0x20);
                            push_leb_u32(&mut body, arena_idx_local);
                            body.extend_from_slice(&[0x37, 0x03, 0x00]);
                            // memory.copy (dst+16, src+16, count*8)
                            body.push(0x20);
                            push_leb_u32(&mut body, reg_local(c.args[0]));
                            body.push(0xA7);
                            body.push(0x41);
                            push_leb_i64(&mut body, 16);
                            body.push(0x6A);
                            body.push(0x20);
                            push_leb_u32(&mut body, reg_local(c.args[1]));
                            body.push(0xA7);
                            body.push(0x41);
                            push_leb_i64(&mut body, 16);
                            body.push(0x6A);
                            body.push(0x20);
                            push_leb_u32(&mut body, arena_idx_local);
                            body.push(0xA7);
                            body.push(0x41);
                            push_leb_i64(&mut body, 3);
                            body.push(0x74);
                            body.extend_from_slice(&[0xFC, 0x0A, 0x00, 0x00]); // memory.copy 0 0
                            body.push(0x20);
                            push_leb_u32(&mut body, arena_idx_local);
                            body.push(0x21);
                            push_leb_u32(&mut body, dst);
                            continue;
                        }
                        "arena_free" | "place_free" if c.args.len() == 1 => {
                            continue;
                        }
                        "budget_new" if c.args.len() == 1 => {
                            body.push(0x23);
                            push_leb_u32(&mut body, 0); // global.get 0
                            body.push(0x22);
                            push_leb_u32(&mut body, arena_ptr_local);
                            body.push(0x20);
                            push_leb_u32(&mut body, reg_local(c.args[0]));
                            body.extend_from_slice(&[0x37, 0x03, 0x00]); // i64.store offset=0
                            body.push(0x20);
                            push_leb_u32(&mut body, arena_ptr_local);
                            body.push(0x41);
                            push_leb_i64(&mut body, 8);
                            body.push(0x6A);
                            body.push(0x24);
                            push_leb_u32(&mut body, 0);
                            body.push(0x20);
                            push_leb_u32(&mut body, arena_ptr_local);
                            body.push(0xAD);
                            body.push(0x21);
                            push_leb_u32(&mut body, dst);
                            continue;
                        }
                        "budget_remaining" if c.args.len() == 1 => {
                            body.push(0x20);
                            push_leb_u32(&mut body, reg_local(c.args[0]));
                            body.push(0xA7);
                            body.extend_from_slice(&[0x29, 0x03, 0x00]);
                            body.push(0x21);
                            push_leb_u32(&mut body, dst);
                            continue;
                        }
                        "budget_try_spend" if c.args.len() == 2 => {
                            // ptr = i32.wrap(b); rem = [ptr]; ok = (cost <= rem)
                            body.push(0x20);
                            push_leb_u32(&mut body, reg_local(c.args[0]));
                            body.push(0xA7);
                            body.push(0x22);
                            push_leb_u32(&mut body, arena_ptr_local);
                            body.extend_from_slice(&[0x29, 0x03, 0x00]); // rem
                            body.push(0x21);
                            push_leb_u32(&mut body, arena_idx_local);
                            // if (cost <= rem) { [ptr] = rem - cost; dst = 1 } else { dst = 0 }
                            body.push(0x20);
                            push_leb_u32(&mut body, reg_local(c.args[1]));
                            body.push(0x20);
                            push_leb_u32(&mut body, arena_idx_local);
                            body.push(0x57); // i64.le_s
                            body.extend_from_slice(&[0x04, 0x40]); // if void
                            body.push(0x20);
                            push_leb_u32(&mut body, arena_ptr_local);
                            body.push(0x20);
                            push_leb_u32(&mut body, arena_idx_local);
                            body.push(0x20);
                            push_leb_u32(&mut body, reg_local(c.args[1]));
                            body.push(0x7D); // i64.sub
                            body.extend_from_slice(&[0x37, 0x03, 0x00]);
                            body.push(0x42);
                            push_leb_i64(&mut body, 1);
                            body.push(0x21);
                            push_leb_u32(&mut body, dst);
                            body.push(0x05); // else
                            body.push(0x42);
                            push_leb_i64(&mut body, 0);
                            body.push(0x21);
                            push_leb_u32(&mut body, dst);
                            body.push(0x0B); // end
                            continue;
                        }
                        "budget_close" if c.args.len() == 1 => {
                            continue;
                        }
                        "i64_to_f64" if c.args.len() == 1 => {
                            body.push(0x20);
                            push_leb_u32(&mut body, reg_local(c.args[0]));
                            body.push(0xB9); // f64.convert_i64_s
                            body.push(0x21);
                            push_leb_u32(&mut body, dst);
                            continue;
                        }
                        _ => {}
                    }
                    if c.callee == "f64_to_i64" && c.args.len() == 1 {
                        body.push(0x20);
                        push_leb_u32(&mut body, reg_local(c.args[0]));
                        body.push(0xB0); // i64.trunc_f64_s
                        body.push(0x21);
                        push_leb_u32(&mut body, dst);
                        continue;
                    }
                    let Some(&fidx) = fn_indices.get(&c.callee) else {
                        return Err(format!(
                            "wasm32 backend cannot call `{}` from `{}` (no host imports yet)",
                            c.callee, f.name
                        ));
                    };
                    for &a in &c.args {
                        body.push(0x20);
                        push_leb_u32(&mut body, reg_local(a));
                    }
                    body.push(0x10); // call
                    push_leb_u32(&mut body, fidx);
                    if callee_returns_value(c.callee.as_str()) {
                        body.push(0x21);
                        push_leb_u32(&mut body, dst);
                    }
                }
                OpCode::ClaimWrap => {
                    body.push(0x20);
                    push_leb_u32(&mut body, reg_local(op.a));
                    body.push(0x21);
                    push_leb_u32(&mut body, dst);
                }
                OpCode::VerifyOr => {
                    // select(candidate, fallback, pred(candidate, captures...) != 0)
                    let v = &f.verifies[op.a as usize];
                    let Some(&pidx) = fn_indices.get(&v.pred_fn) else {
                        return Err(format!("unknown verify predicate `{}`", v.pred_fn));
                    };
                    body.push(0x20);
                    push_leb_u32(&mut body, reg_local(v.claim));
                    body.push(0x20);
                    push_leb_u32(&mut body, reg_local(v.fallback));
                    body.push(0x20);
                    push_leb_u32(&mut body, reg_local(v.claim));
                    for &cid in &v.captures {
                        body.push(0x20);
                        push_leb_u32(&mut body, reg_local(cid));
                    }
                    body.push(0x10);
                    push_leb_u32(&mut body, pidx);
                    body.push(0xA7); // i32.wrap_i64
                    body.push(0x1B); // select
                    body.push(0x21);
                    push_leb_u32(&mut body, dst);
                }
                OpCode::Not => {
                    body.push(0x20);
                    push_leb_u32(&mut body, reg_local(op.a));
                    body.push(0x50); // i64.eqz
                    body.push(0xAD); // i64.extend_i32_u
                    body.push(0x21);
                    push_leb_u32(&mut body, dst);
                }
                OpCode::And
                | OpCode::Or
                | OpCode::BitAnd
                | OpCode::BitOr
                | OpCode::BitXor
                | OpCode::Shl
                | OpCode::Shr => {
                    body.push(0x20);
                    push_leb_u32(&mut body, reg_local(op.a));
                    body.push(0x20);
                    push_leb_u32(&mut body, reg_local(op.b));
                    let opc = match op.opcode {
                        OpCode::And | OpCode::BitAnd => 0x83, // i64.and
                        OpCode::Or | OpCode::BitOr => 0x84,   // i64.or
                        OpCode::BitXor => 0x85,               // i64.xor
                        OpCode::Shl => 0x86,                  // i64.shl
                        _ => 0x88,                            // i64.shr_u
                    };
                    body.push(opc);
                    body.push(0x21);
                    push_leb_u32(&mut body, dst);
                }
                OpCode::Jump => {
                    body.push(0x41);
                    push_leb_i32(&mut body, op.a as i32);
                    body.push(0x21);
                    push_leb_u32(&mut body, bb_local);
                    body.push(0x0C); // br 1 (back to enclosing `loop`)
                    push_leb_u32(&mut body, 1);
                }
                OpCode::BranchIf => {
                    let br = &f.branches[op.a as usize];
                    body.push(0x41);
                    push_leb_i32(&mut body, br.then_bb as i32);
                    body.push(0x41);
                    push_leb_i32(&mut body, br.else_bb as i32);
                    body.push(0x20);
                    push_leb_u32(&mut body, reg_local(br.cond));
                    body.push(0xA7); // i32.wrap_i64
                    body.push(0x1B); // select
                    body.push(0x21);
                    push_leb_u32(&mut body, bb_local);
                    body.push(0x0C); // br 1 (back to `loop`)
                    push_leb_u32(&mut body, 1);
                }
                OpCode::Ret => {
                    body.push(0x20);
                    push_leb_u32(&mut body, reg_local(op.a));
                    body.push(0x0F); // return
                }
                OpCode::RetVoid => {
                    body.push(0x0F);
                }
                other => {
                    return Err(format!(
                        "wasm32 backend does not support `{other:?}` yet (in `{}`)",
                        f.name
                    ))
                }
            }
        }

        body.push(0x0B); // end `if`
    }

    body.push(0x0B); // end `loop`

    // Default function fallback return
    if f.ret_ty == IrType::F64 {
        body.push(0x44);
        body.extend_from_slice(&0.0f64.to_le_bytes());
    } else if f.ret_ty != IrType::Void {
        body.push(0x42);
        push_leb_i64(&mut body, 0);
    }
    body.push(0x0B); // end func

    Ok(body)
}

fn push_section(out: &mut Vec<u8>, id: u8, payload: &[u8]) {
    out.push(id);
    push_leb_u32(out, payload.len() as u32);
    out.extend_from_slice(payload);
}

fn push_leb_u32(out: &mut Vec<u8>, mut val: u32) {
    loop {
        let mut byte = (val & 0x7F) as u8;
        val >>= 7;
        if val != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if val == 0 {
            break;
        }
    }
}

fn push_leb_i32(out: &mut Vec<u8>, mut val: i32) {
    loop {
        let byte = (val & 0x7F) as u8;
        val >>= 7;
        let done = (val == 0 && (byte & 0x40) == 0) || (val == -1 && (byte & 0x40) != 0);
        if done {
            out.push(byte);
            break;
        } else {
            out.push(byte | 0x80);
        }
    }
}

fn push_leb_i64(out: &mut Vec<u8>, mut val: i64) {
    loop {
        let byte = (val & 0x7F) as u8;
        val >>= 7;
        let done = (val == 0 && (byte & 0x40) == 0) || (val == -1 && (byte & 0x40) != 0);
        if done {
            out.push(byte);
            break;
        } else {
            out.push(byte | 0x80);
        }
    }
}
