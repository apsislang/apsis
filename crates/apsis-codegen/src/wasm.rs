//! Direct WebAssembly (`wasm32`) binary module emitter from `ApsisIR`.
//! Zero LLVM, zero `wasm-ld` — emits valid `.wasm` bytecode directly for browser & edge execution.

use apsis_ir::{IrFunction, IrModule, IrType, OpCode, ValueId};
use std::collections::BTreeMap;

pub fn emit_wasm_module(module: &IrModule) -> Result<Vec<u8>, String> {
    emit_wasm_inner(module, false)
}

/// Emits a standalone WASI Preview 1 (`wasm32-wasip1`) executable module with
/// `wasi_snapshot_preview1::{fd_write, proc_exit}` imports, active `.rodata` string data
/// section, real `print_str` / `print_i64` stdout, and exported `memory` + `_start`.
pub fn emit_wasip1_module(module: &IrModule) -> Result<Vec<u8>, String> {
    emit_wasm_inner(module, true)
}

/// Emits a deterministic, float-free Smart-Contract WebAssembly module (`wasm-contract`)
/// compatible with Stellar Soroban, CosmWasm, and NEAR deterministic consensus:
/// - Statically rejects all `f32`/`f64` floating-point ops (`[E0433]`) and non-deterministic host I/O.
/// - Appends a WebAssembly Custom Section (`id = 0`, name `"contractmetav0"`) encoding the
///   exported contract entrypoints and `SHA3-256` verification seal.
pub fn emit_wasm_contract_module(module: &IrModule) -> Result<Vec<u8>, String> {
    crate::bpf::validate_no_floats(module, "wasm-contract")?;
    for f in &module.functions {
        for op in &f.ops {
            if op.opcode == OpCode::EffectCall {
                let cname = &f.calls[op.a as usize].callee;
                return Err(format!(
                    "[E0433] `wasm-contract` forbids non-deterministic host effect `{cname}` in `{}`",
                    f.name
                ));
            }
        }
    }
    let mut wasm = emit_wasm_inner(module, false)?;
    let exports: Vec<&str> = module
        .functions
        .iter()
        .filter(|f| !f.is_shader && !f.is_test && !f.name.starts_with("__"))
        .map(|f| f.name.as_str())
        .collect();
    let seal = apsis_core::sha3::sha3_256_hex(&wasm);
    let meta_payload = format!(
        "apsis-contract-v1|exports={}|sha3={seal}",
        exports.join(",")
    );
    let sec_name = b"contractmetav0";
    let mut custom_sec = Vec::new();
    push_leb_u32(&mut custom_sec, sec_name.len() as u32);
    custom_sec.extend_from_slice(sec_name);
    custom_sec.extend_from_slice(meta_payload.as_bytes());
    wasm.push(0x00); // WebAssembly Custom Section ID = 0
    push_leb_u32(&mut wasm, custom_sec.len() as u32);
    wasm.extend_from_slice(&custom_sec);
    Ok(wasm)
}

struct WasiRodata {
    /// Maps `(fn_name, str_pool_idx)` -> `(mem_offset, byte_len)` for `print_str` (with `\n`).
    str_slices: BTreeMap<(String, u32), (u32, u32)>,
    bytes: Vec<u8>,
    fd_write_idx: u32,
    print_i64_idx: u32,
}

fn emit_wasm_inner(module: &IrModule, is_wasi: bool) -> Result<Vec<u8>, String> {
    let mut fn_indices = BTreeMap::new();
    let ret_types: BTreeMap<String, IrType> = module
        .functions
        .iter()
        .map(|f| (f.name.clone(), f.ret_ty))
        .collect();
    if let Some(e) = module.lowering_errors.first() {
        return Err(e.clone());
    }

    // In WASI mode: func 0 = fd_write, func 1 = proc_exit, func 2 = __wasi_print_i64,
    // funcs 3..3+N = user functions, func 3+N = _start.
    let user_fn_base: u32 = if is_wasi { 3 } else { 0 };
    for (idx, f) in module.functions.iter().enumerate() {
        fn_indices.insert(f.name.clone(), user_fn_base + (idx as u32));
    }

    // Collect `.rodata` string slices starting at linear memory offset 64 in WASI mode.
    let mut wasi_rodata = if is_wasi {
        let mut bytes = Vec::new();
        let mut str_slices = BTreeMap::new();
        let mut cur_off = 64u32;
        for f in &module.functions {
            for (si, s) in f.str_pool.iter().enumerate() {
                let mut line = s.as_bytes().to_vec();
                line.push(b'\n');
                let len = line.len() as u32;
                str_slices.insert((f.name.clone(), si as u32), (cur_off, len));
                bytes.extend_from_slice(&line);
                cur_off += len;
            }
        }
        Some(WasiRodata {
            str_slices,
            bytes,
            fd_write_idx: 0,
            print_i64_idx: 2,
        })
    } else {
        None
    };

    let arena_init_sp: i32 = match &wasi_rodata {
        Some(rd) => (((64 + rd.bytes.len()) + 15) & !15) as i32,
        None => 16,
    };

    let mut wasm = Vec::from(&b"\0asm\x01\x00\x00\x00"[..]);

    // Section 1: Type section
    let mut type_sec = Vec::new();
    let extra_types: u32 = if is_wasi { 4 } else { 0 }; // fd_write, proc_exit, __wasi_print_i64, _start
    push_leb_u32(&mut type_sec, extra_types + (module.functions.len() as u32));
    if is_wasi {
        // type 0: fd_write(i32, i32, i32, i32) -> i32
        type_sec.extend_from_slice(&[0x60, 4, 0x7F, 0x7F, 0x7F, 0x7F, 1, 0x7F]);
        // type 1: proc_exit(i32) -> ()
        type_sec.extend_from_slice(&[0x60, 1, 0x7F, 0]);
        // type 2: __wasi_print_i64(i64) -> ()
        type_sec.extend_from_slice(&[0x60, 1, 0x7E, 0]);
        // type 3: _start() -> ()
        type_sec.extend_from_slice(&[0x60, 0, 0]);
    }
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

    // Section 2: Import section (WASI Preview 1 only)
    if is_wasi {
        let mut imp_sec = Vec::new();
        push_leb_u32(&mut imp_sec, 2);
        // import "wasi_snapshot_preview1" "fd_write" (func (type 0))
        push_wasm_str(&mut imp_sec, "wasi_snapshot_preview1");
        push_wasm_str(&mut imp_sec, "fd_write");
        imp_sec.push(0x00);
        push_leb_u32(&mut imp_sec, 0);
        // import "wasi_snapshot_preview1" "proc_exit" (func (type 1))
        push_wasm_str(&mut imp_sec, "wasi_snapshot_preview1");
        push_wasm_str(&mut imp_sec, "proc_exit");
        imp_sec.push(0x00);
        push_leb_u32(&mut imp_sec, 1);
        push_section(&mut wasm, 2, &imp_sec);
    }

    // Section 3: Function section (defined functions only)
    let mut func_sec = Vec::new();
    let defined_count = if is_wasi {
        module.functions.len() + 2 // __wasi_print_i64 + user fns + _start
    } else {
        module.functions.len()
    };
    push_leb_u32(&mut func_sec, defined_count as u32);
    if is_wasi {
        push_leb_u32(&mut func_sec, 2); // __wasi_print_i64 (type 2)
    }
    for i in 0..module.functions.len() {
        push_leb_u32(&mut func_sec, extra_types + (i as u32));
    }
    if is_wasi {
        push_leb_u32(&mut func_sec, 3); // _start (type 3)
    }
    push_section(&mut wasm, 3, &func_sec);

    // Section 5: Memory section (16 pages = 1 MiB linear memory for deterministic Arenas & WASI I/O)
    let mem_sec = vec![1, 0x00, 16];
    push_section(&mut wasm, 5, &mem_sec);

    // Section 6: Global section (global 0: mutable i32 `__arena_sp`)
    let mut glob_sec = vec![1, 0x7F, 0x01, 0x41];
    push_leb_i32(&mut glob_sec, arena_init_sp);
    glob_sec.push(0x0B);
    push_section(&mut wasm, 6, &glob_sec);

    // Section 7: Export section
    let mut exp_sec = Vec::new();
    let exp_count = if is_wasi {
        module.functions.len() + 2 // "memory" + "_start" + user functions
    } else {
        module.functions.len()
    };
    push_leb_u32(&mut exp_sec, exp_count as u32);
    if is_wasi {
        push_wasm_str(&mut exp_sec, "memory");
        exp_sec.push(0x02); // memory export
        push_leb_u32(&mut exp_sec, 0);

        let start_fn_idx = user_fn_base + (module.functions.len() as u32);
        push_wasm_str(&mut exp_sec, "_start");
        exp_sec.push(0x00); // func export
        push_leb_u32(&mut exp_sec, start_fn_idx);
    }
    for (idx, f) in module.functions.iter().enumerate() {
        push_wasm_str(&mut exp_sec, &f.name);
        exp_sec.push(0x00); // func export
        push_leb_u32(&mut exp_sec, user_fn_base + (idx as u32));
    }
    push_section(&mut wasm, 7, &exp_sec);

    // Section 10: Code section
    let mut code_sec = Vec::new();
    push_leb_u32(&mut code_sec, defined_count as u32);
    if is_wasi {
        let helper_body = emit_wasi_print_i64_helper();
        push_leb_u32(&mut code_sec, helper_body.len() as u32);
        code_sec.extend_from_slice(&helper_body);
    }
    for f in &module.functions {
        let body = emit_wasm_fn_body(f, &fn_indices, &ret_types, wasi_rodata.as_ref())?;
        push_leb_u32(&mut code_sec, body.len() as u32);
        code_sec.extend_from_slice(&body);
    }
    if is_wasi {
        let start_body = emit_wasi_start_body(module, &fn_indices);
        push_leb_u32(&mut code_sec, start_body.len() as u32);
        code_sec.extend_from_slice(&start_body);
    }
    push_section(&mut wasm, 10, &code_sec);

    // Section 11: Active Data section for WASI `.rodata` strings at offset 64
    if let Some(rd) = wasi_rodata.take() {
        if !rd.bytes.is_empty() {
            let mut data_sec = Vec::new();
            push_leb_u32(&mut data_sec, 1); // 1 active segment
            data_sec.push(0x00); // memory 0, active
            data_sec.push(0x41); // i32.const 64
            push_leb_i32(&mut data_sec, 64);
            data_sec.push(0x0B); // end expr
            push_leb_u32(&mut data_sec, rd.bytes.len() as u32);
            data_sec.extend_from_slice(&rd.bytes);
            push_section(&mut wasm, 11, &data_sec);
        }
    }

    Ok(wasm)
}

fn push_wasm_str(out: &mut Vec<u8>, s: &str) {
    push_leb_u32(out, s.len() as u32);
    out.extend_from_slice(s.as_bytes());
}

fn emit_wasi_start_body(module: &IrModule, fn_indices: &BTreeMap<String, u32>) -> Vec<u8> {
    let mut b = vec![0]; // 0 locals
    if let Some(&main_idx) = fn_indices.get("main") {
        let main_ret = module
            .functions
            .iter()
            .find(|f| f.name == "main")
            .map(|f| f.ret_ty)
            .unwrap_or(IrType::Void);
        b.push(0x10); // call main
        push_leb_u32(&mut b, main_idx);
        match main_ret {
            IrType::Void => {
                b.push(0x41); // i32.const 0
                push_leb_i32(&mut b, 0);
            }
            IrType::F64 => {
                b.push(0xA8); // i32.trunc_f64_s
            }
            _ => {
                b.push(0xA7); // i32.wrap_i64
            }
        }
    } else {
        b.push(0x41); // i32.const 0
        push_leb_i32(&mut b, 0);
    }
    b.push(0x10); // call proc_exit (func 1)
    push_leb_u32(&mut b, 1);
    b.push(0x0B); // end
    b
}

/// Emits `__wasi_print_i64(param 0: i64)` which formats signed `i64` + `\n` into
/// linear memory `16..64` and invokes `wasi_snapshot_preview1::fd_write(1, 0, 1, 8)`.
fn emit_wasi_print_i64_helper() -> Vec<u8> {
    // locals: 1: i32 pos (starts at 63), 2: i64 v, 3: i32 is_neg
    let mut b = Vec::new();
    push_leb_u32(&mut b, 3);
    b.extend_from_slice(&[1, 0x7F, 1, 0x7E, 1, 0x7F]);

    // mem[63] = '\n' (10); pos = 63
    b.extend_from_slice(&[0x41, 63, 0x41, 10, 0x3A, 0x00, 0x00]); // i32.store8
    b.extend_from_slice(&[0x41, 63, 0x21, 1]); // local.set 1 (pos)

    // v = param 0; is_neg = 0
    b.extend_from_slice(&[0x20, 0, 0x21, 2]);
    b.extend_from_slice(&[0x41, 0, 0x21, 3]);

    // if v < 0 { is_neg = 1; v = 0 - v }
    b.extend_from_slice(&[0x20, 2, 0x42, 0, 0x53]); // i64.lt_s
    b.extend_from_slice(&[0x04, 0x40]);
    b.extend_from_slice(&[0x41, 1, 0x21, 3]);
    b.extend_from_slice(&[0x42, 0, 0x20, 2, 0x7D, 0x21, 2]); // v = 0 - v
    b.push(0x0B);

    // do-while loop: write digits backwards from pos-1
    b.extend_from_slice(&[0x03, 0x40]); // loop
    b.extend_from_slice(&[0x20, 1, 0x41, 1, 0x6B, 0x22, 1]); // pos = pos - 1 (tee)
                                                             // digit = 48 + i32.wrap_i64(v % 10)
    b.extend_from_slice(&[0x20, 2, 0x42, 10, 0x82, 0xA7, 0x41, 48, 0x6A]); // i64.rem_u -> i32 + '0'
    b.extend_from_slice(&[0x3A, 0x00, 0x00]); // mem[pos] = digit
    b.extend_from_slice(&[0x20, 2, 0x42, 10, 0x80, 0x22, 2]); // v = v / 10 (i64.div_u)
    b.extend_from_slice(&[0x42, 0, 0x52, 0x0D, 0]); // if v != 0 br 0 (continue loop)
    b.push(0x0B); // end loop

    // if is_neg != 0 { pos -= 1; mem[pos] = '-' (45) }
    b.extend_from_slice(&[0x20, 3, 0x04, 0x40]);
    b.extend_from_slice(&[0x20, 1, 0x41, 1, 0x6B, 0x22, 1]);
    b.extend_from_slice(&[0x41, 45, 0x3A, 0x00, 0x00]);
    b.push(0x0B);

    // iovec at 0..8: [0] = pos, [4] = 64 - pos
    b.extend_from_slice(&[0x41, 0, 0x20, 1, 0x36, 0x02, 0x00]);
    b.extend_from_slice(&[0x41, 4, 0x41]);
    push_leb_i32(&mut b, 64);
    b.extend_from_slice(&[0x20, 1, 0x6B, 0x36, 0x02, 0x00]);
    // fd_write(1, 0, 1, 8); drop
    b.extend_from_slice(&[0x41, 1, 0x41, 0, 0x41, 1, 0x41, 8, 0x10, 0, 0x1A]);
    b.push(0x0B);
    b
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
    wasi_rodata: Option<&WasiRodata>,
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
                OpCode::Eq
                | OpCode::NotEq
                | OpCode::Lt
                | OpCode::LtEq
                | OpCode::Gt
                | OpCode::GtEq => {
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
                        "print_str" if c.args.len() == 1 => {
                            if let Some(rd) = wasi_rodata {
                                let arg_op = f.ops[c.args[0] as usize];
                                if arg_op.opcode == OpCode::ConstStr {
                                    if let Some(&(ptr, len)) =
                                        rd.str_slices.get(&(f.name.clone(), arg_op.a))
                                    {
                                        // iovec[0] = ptr, iovec[4] = len; fd_write(1, 0, 1, 8)
                                        body.push(0x41);
                                        push_leb_i32(&mut body, 0);
                                        body.push(0x41);
                                        push_leb_i32(&mut body, ptr as i32);
                                        body.extend_from_slice(&[0x36, 0x02, 0x00]);
                                        body.push(0x41);
                                        push_leb_i32(&mut body, 4);
                                        body.push(0x41);
                                        push_leb_i32(&mut body, len as i32);
                                        body.extend_from_slice(&[0x36, 0x02, 0x00]);
                                        body.extend_from_slice(&[
                                            0x41, 1, 0x41, 0, 0x41, 1, 0x41, 8,
                                        ]);
                                        body.push(0x10);
                                        push_leb_u32(&mut body, rd.fd_write_idx);
                                        body.push(0x1A); // drop
                                    }
                                }
                            }
                            continue;
                        }
                        "print_i64" if c.args.len() == 1 => {
                            if let Some(rd) = wasi_rodata {
                                body.push(0x20);
                                push_leb_u32(&mut body, reg_local(c.args[0]));
                                body.push(0x10);
                                push_leb_u32(&mut body, rd.print_i64_idx);
                            }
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
                OpCode::ArrayLit => {
                    let elems = &f.arrays[op.a as usize];
                    let is_flt = op.flags == 1;
                    body.push(0x23);
                    push_leb_u32(&mut body, 0); // global.get 0
                    body.push(0x22);
                    push_leb_u32(&mut body, arena_ptr_local); // local.tee ptr
                    body.push(0x41);
                    push_leb_i32(&mut body, ((elems.len() * 8 + 15) & !15) as i32);
                    body.push(0x6A); // i32.add
                    body.push(0x24);
                    push_leb_u32(&mut body, 0); // global.set 0
                    for (idx, &ev) in elems.iter().enumerate() {
                        body.push(0x20);
                        push_leb_u32(&mut body, arena_ptr_local);
                        body.push(0x20);
                        push_leb_u32(&mut body, reg_local(ev));
                        let ev_ty = f.ops[ev as usize].ty;
                        if is_flt {
                            if ev_ty != IrType::F64 {
                                body.push(0xB9); // f64.convert_i64_s
                            }
                            body.extend_from_slice(&[0x39, 0x03]); // f64.store align=8
                        } else {
                            body.extend_from_slice(&[0x37, 0x03]); // i64.store align=8
                        }
                        push_leb_u32(&mut body, (idx * 8) as u32);
                    }
                    body.push(0x20);
                    push_leb_u32(&mut body, arena_ptr_local);
                    body.push(0xAD); // i64.extend_i32_u
                    body.push(0x21);
                    push_leb_u32(&mut body, dst);
                }
                OpCode::ArrayGet => {
                    body.push(0x20);
                    push_leb_u32(&mut body, reg_local(op.a));
                    body.push(0xA7); // i32.wrap_i64
                    body.push(0x20);
                    push_leb_u32(&mut body, reg_local(op.b));
                    body.push(0xA7); // i32.wrap_i64
                    body.push(0x41);
                    push_leb_i32(&mut body, 3);
                    body.push(0x74); // i32.shl (*8)
                    body.push(0x6A); // i32.add
                    if op.ty == IrType::F64 {
                        body.extend_from_slice(&[0x2B, 0x03, 0x00]); // f64.load align=8 offset=0
                    } else {
                        body.extend_from_slice(&[0x29, 0x03, 0x00]); // i64.load align=8 offset=0
                    }
                    body.push(0x21);
                    push_leb_u32(&mut body, dst);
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
