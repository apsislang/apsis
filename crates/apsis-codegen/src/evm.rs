//! Zero-Dependency Ethereum Virtual Machine (`EVM`, Cancun/Shanghai) 256-bit Bytecode Compiler,
//! Keccak-256 4-Byte ABI Dispatcher, Solidity-Compatible ABI JSON Generator, Disassembler,
//! and Gas-Metered 256-Bit EVM Interpreter.
//!
//! Eliminates Solidity's 16-slot "Stack too deep" limit via a memory-backed frame pointer (`0x20`)
//! and free-memory `~Arena` bump allocator (`0x40`), while maintaining bit-exact 64-bit signed
//! integer semantics across all 8 Apsis verification targets via `SIGNEXTEND(7)` (`0x0B`).

use apsis_core::sha3::evm_selector4;
use apsis_ir::{IrFunction, IrModule, IrType, OpCode, ValueId};
use std::collections::{BTreeMap, BTreeSet};

use crate::bpf::validate_no_floats;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvmExecResult {
    pub return_code: i64,
    pub gas_used: u64,
    pub logs: Vec<String>,
    pub return_data: Vec<u8>,
}

/// 256-bit EVM word stored as 4 little-endian 64-bit limbs (`limbs[0]` = least-significant 64 bits).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
struct U256([u64; 4]);

impl U256 {
    const ZERO: Self = Self([0, 0, 0, 0]);
    const ONE: Self = Self([1, 0, 0, 0]);

    fn from_u64(v: u64) -> Self {
        Self([v, 0, 0, 0])
    }

    fn from_i64(v: i64) -> Self {
        let sign = if v < 0 { u64::MAX } else { 0 };
        Self([v as u64, sign, sign, sign])
    }

    fn to_i64_low(self) -> i64 {
        self.0[0] as i64
    }

    fn as_usize_checked(self) -> Option<usize> {
        if self.0[1] == 0 && self.0[2] == 0 && self.0[3] == 0 {
            usize::try_from(self.0[0]).ok()
        } else {
            None
        }
    }

    fn is_zero(self) -> bool {
        self.0 == [0, 0, 0, 0]
    }

    fn is_neg(self) -> bool {
        (self.0[3] >> 63) != 0
    }

    fn from_be_bytes(b: [u8; 32]) -> Self {
        let l3 = u64::from_be_bytes(b[0..8].try_into().unwrap());
        let l2 = u64::from_be_bytes(b[8..16].try_into().unwrap());
        let l1 = u64::from_be_bytes(b[16..24].try_into().unwrap());
        let l0 = u64::from_be_bytes(b[24..32].try_into().unwrap());
        Self([l0, l1, l2, l3])
    }

    fn to_be_bytes(self) -> [u8; 32] {
        let mut out = [0u8; 32];
        out[0..8].copy_from_slice(&self.0[3].to_be_bytes());
        out[8..16].copy_from_slice(&self.0[2].to_be_bytes());
        out[16..24].copy_from_slice(&self.0[1].to_be_bytes());
        out[24..32].copy_from_slice(&self.0[0].to_be_bytes());
        out
    }

    fn bitnot(self) -> Self {
        Self([!self.0[0], !self.0[1], !self.0[2], !self.0[3]])
    }

    fn bitand(self, rhs: Self) -> Self {
        Self([
            self.0[0] & rhs.0[0],
            self.0[1] & rhs.0[1],
            self.0[2] & rhs.0[2],
            self.0[3] & rhs.0[3],
        ])
    }

    fn bitor(self, rhs: Self) -> Self {
        Self([
            self.0[0] | rhs.0[0],
            self.0[1] | rhs.0[1],
            self.0[2] | rhs.0[2],
            self.0[3] | rhs.0[3],
        ])
    }

    fn bitxor(self, rhs: Self) -> Self {
        Self([
            self.0[0] ^ rhs.0[0],
            self.0[1] ^ rhs.0[1],
            self.0[2] ^ rhs.0[2],
            self.0[3] ^ rhs.0[3],
        ])
    }

    fn add(self, rhs: Self) -> Self {
        let mut out = [0u64; 4];
        let mut carry = 0u64;
        for (i, slot) in out.iter_mut().enumerate() {
            let (s1, c1) = self.0[i].overflowing_add(rhs.0[i]);
            let (s2, c2) = s1.overflowing_add(carry);
            *slot = s2;
            carry = u64::from(c1) + u64::from(c2);
        }
        Self(out)
    }

    fn neg(self) -> Self {
        self.bitnot().add(Self::ONE)
    }

    fn sub(self, rhs: Self) -> Self {
        self.add(rhs.neg())
    }

    fn mul(self, rhs: Self) -> Self {
        let mut acc = [0u64; 4];
        for i in 0..4 {
            let mut carry = 0u128;
            for j in 0..(4 - i) {
                let prod = (self.0[i] as u128) * (rhs.0[j] as u128) + (acc[i + j] as u128) + carry;
                acc[i + j] = prod as u64;
                carry = prod >> 64;
            }
        }
        Self(acc)
    }

    fn cmp_unsigned(self, rhs: Self) -> std::cmp::Ordering {
        for i in (0..4).rev() {
            match self.0[i].cmp(&rhs.0[i]) {
                std::cmp::Ordering::Equal => continue,
                ord => return ord,
            }
        }
        std::cmp::Ordering::Equal
    }

    fn cmp_signed(self, rhs: Self) -> std::cmp::Ordering {
        match (self.is_neg(), rhs.is_neg()) {
            (true, false) => std::cmp::Ordering::Less,
            (false, true) => std::cmp::Ordering::Greater,
            _ => self.cmp_unsigned(rhs),
        }
    }

    fn shl(self, shift: usize) -> Self {
        if shift >= 256 {
            return Self::ZERO;
        }
        let word_shift = shift / 64;
        let bit_shift = (shift % 64) as u32;
        let mut out = [0u64; 4];
        for (i, slot) in out.iter_mut().enumerate().skip(word_shift) {
            *slot = self.0[i - word_shift] << bit_shift;
            if bit_shift > 0 && i > word_shift {
                *slot |= self.0[i - word_shift - 1] >> (64 - bit_shift);
            }
        }
        Self(out)
    }

    fn shr(self, shift: usize) -> Self {
        if shift >= 256 {
            return Self::ZERO;
        }
        let word_shift = shift / 64;
        let bit_shift = (shift % 64) as u32;
        let mut out = [0u64; 4];
        for (i, slot) in out.iter_mut().enumerate().take(4 - word_shift) {
            *slot = self.0[i + word_shift] >> bit_shift;
            if bit_shift > 0 && i + word_shift + 1 < 4 {
                *slot |= self.0[i + word_shift + 1] << (64 - bit_shift);
            }
        }
        Self(out)
    }

    fn signextend(self, byte_idx: usize) -> Self {
        if byte_idx >= 31 {
            return self;
        }
        let bit_pos = byte_idx * 8 + 7;
        let limb_idx = bit_pos / 64;
        let limb_bit = bit_pos % 64;
        let sign_bit = (self.0[limb_idx] >> limb_bit) & 1;
        let mut out = self.0;
        if sign_bit == 1 {
            if limb_bit < 63 {
                out[limb_idx] |= !0u64 << (limb_bit + 1);
            }
            for item in out.iter_mut().skip(limb_idx + 1) {
                *item = u64::MAX;
            }
        } else {
            if limb_bit < 63 {
                out[limb_idx] &= (1u64 << (limb_bit + 1)) - 1;
            }
            for item in out.iter_mut().skip(limb_idx + 1) {
                *item = 0;
            }
        }
        Self(out)
    }

    fn udiv_rem(self, divisor: Self) -> (Self, Self) {
        if divisor.is_zero() {
            return (Self::ZERO, Self::ZERO);
        }
        let mut quot = Self::ZERO;
        let mut rem = Self::ZERO;
        for bit in (0..256).rev() {
            rem = rem.shl(1);
            let b = (self.0[bit / 64] >> (bit % 64)) & 1;
            rem.0[0] |= b;
            if rem.cmp_unsigned(divisor) != std::cmp::Ordering::Less {
                rem = rem.sub(divisor);
                quot.0[bit / 64] |= 1u64 << (bit % 64);
            }
        }
        (quot, rem)
    }

    fn sdiv(self, rhs: Self) -> Self {
        if rhs.is_zero() {
            return Self::ZERO;
        }
        let neg_a = self.is_neg();
        let neg_b = rhs.is_neg();
        let ua = if neg_a { self.neg() } else { self };
        let ub = if neg_b { rhs.neg() } else { rhs };
        let (q, _) = ua.udiv_rem(ub);
        if neg_a ^ neg_b {
            q.neg()
        } else {
            q
        }
    }

    fn smod(self, rhs: Self) -> Self {
        if rhs.is_zero() {
            return Self::ZERO;
        }
        let neg_a = self.is_neg();
        let neg_b = rhs.is_neg();
        let ua = if neg_a { self.neg() } else { self };
        let ub = if neg_b { rhs.neg() } else { rhs };
        let (_, r) = ua.udiv_rem(ub);
        if neg_a {
            r.neg()
        } else {
            r
        }
    }
}

struct EvmPatch {
    imm_offset: usize,
    label: String,
}

pub fn canonical_evm_signature(f: &IrFunction) -> String {
    let ptypes: Vec<&str> = f
        .params
        .iter()
        .map(|(_, ty, _)| {
            if *ty == IrType::Bool {
                "bool"
            } else {
                "int256"
            }
        })
        .collect();
    format!("{}({})", f.name, ptypes.join(","))
}

/// Generates a standard Solidity / ethers / viem compatible JSON ABI for all public entrypoints,
/// including their exact 4-byte Keccak-256 selector hex.
pub fn emit_evm_abi_json(module: &IrModule) -> String {
    let mut entries = Vec::new();
    for f in &module.functions {
        if f.is_shader || f.is_test || f.name.starts_with("__") {
            continue;
        }
        let sig = canonical_evm_signature(f);
        let sel = evm_selector4(&sig);
        let inputs: Vec<String> = f
            .params
            .iter()
            .map(|(n, ty, _)| {
                let sol_ty = if *ty == IrType::Bool {
                    "bool"
                } else {
                    "int256"
                };
                format!("{{\"name\":\"{n}\",\"type\":\"{sol_ty}\"}}")
            })
            .collect();
        let outputs = match f.ret_ty {
            IrType::Void => String::new(),
            IrType::Bool => "{\"name\":\"\",\"type\":\"bool\"}".to_string(),
            _ => "{\"name\":\"\",\"type\":\"int256\"}".to_string(),
        };
        entries.push(format!(
            "  {{\"type\":\"function\",\"name\":\"{}\",\"selector\":\"0x{:02x}{:02x}{:02x}{:02x}\",\"stateMutability\":\"pure\",\"inputs\":[{}],\"outputs\":[{}]}}",
            f.name,
            sel[0],
            sel[1],
            sel[2],
            sel[3],
            inputs.join(","),
            outputs
        ));
    }
    format!("[\n{}\n]\n", entries.join(",\n"))
}

/// Encodes ABI calldata (`4-byte Keccak-256 selector` + `32-byte big-endian int256` per argument)
/// for calling an EVM function by canonical signature (e.g. `"add(int256,int256)"`).
pub fn encode_evm_call(canonical_sig: &str, args: &[i64]) -> Vec<u8> {
    let mut data = Vec::with_capacity(4 + args.len() * 32);
    data.extend_from_slice(&evm_selector4(canonical_sig));
    for &a in args {
        data.extend_from_slice(&U256::from_i64(a).to_be_bytes());
    }
    data
}

pub fn emit_evm_bytecode(module: &IrModule) -> Result<Vec<u8>, String> {
    validate_no_floats(module, "evm")?;

    // Check acyclic call graph for deterministic gas/frame execution
    let defined: BTreeSet<String> = module
        .functions
        .iter()
        .filter(|f| !f.is_shader)
        .map(|f| f.name.clone())
        .collect();
    let mut callees_map: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for f in &module.functions {
        if f.is_shader {
            continue;
        }
        let mut callees = Vec::new();
        for op in &f.ops {
            if op.opcode == OpCode::Call {
                let c = &f.calls[op.a as usize].callee;
                if defined.contains(c) && !callees.contains(c) {
                    callees.push(c.clone());
                }
            } else if op.opcode == OpCode::VerifyOr {
                let p = &f.verifies[op.a as usize].pred_fn;
                if defined.contains(p) && !callees.contains(p) {
                    callees.push(p.clone());
                }
            }
        }
        callees_map.insert(f.name.clone(), callees);
    }
    fn check_acyclic(
        n: &str,
        map: &BTreeMap<String, Vec<String>>,
        vis: &mut BTreeSet<String>,
    ) -> Result<(), String> {
        if !vis.insert(n.to_string()) {
            return Err(format!(
                "[E0414] recursive call cycle involving `{n}` is forbidden on EVM target"
            ));
        }
        if let Some(ch) = map.get(n) {
            for c in ch {
                check_acyclic(c, map, vis)?;
            }
        }
        vis.remove(n);
        Ok(())
    }
    for f in &module.functions {
        if !f.is_shader {
            let mut vis = BTreeSet::new();
            check_acyclic(&f.name, &callees_map, &mut vis)?;
        }
    }

    let mut code: Vec<u8> = Vec::new();
    let mut labels: BTreeMap<String, usize> = BTreeMap::new();
    let mut patches: Vec<EvmPatch> = Vec::new();
    let mut ret_counter: usize = 0;

    // Initialize FP at M[0x20] = 0x0100, and Free Heap Pointer at M[0x40] = 0x10000
    push_u64(&mut code, 0x0100);
    push_u8(&mut code, 0x20);
    code.push(0x52); // MSTORE
    push_u64(&mut code, 0x1_0000);
    push_u8(&mut code, 0x40);
    code.push(0x52); // MSTORE

    let has_main = module.functions.iter().any(|f| f.name == "main");
    if has_main {
        // If CALLDATASIZE < 4 -> jump directly to `__entry_main`
        push_u8(&mut code, 4);
        code.push(0x36); // CALLDATASIZE
        code.push(0x10); // LT (CALLDATASIZE < 4)
        emit_push2_label(&mut code, &mut patches, "__entry_main");
        code.push(0x57); // JUMPI
    }

    // Extract 4-byte selector: SHR(0xE0, CALLDATALOAD(0))
    push_u8(&mut code, 0);
    code.push(0x35); // CALLDATALOAD(0)
    push_u8(&mut code, 0xE0);
    code.push(0x1C); // SHR -> 4-byte selector on top of stack

    let public_fns: Vec<&IrFunction> = module
        .functions
        .iter()
        .filter(|f| !f.is_shader && !f.is_test && !f.name.starts_with("__"))
        .collect();

    for f in &public_fns {
        let sig = canonical_evm_signature(f);
        let sel = evm_selector4(&sig);
        code.push(0x80); // DUP1
        code.push(0x63); // PUSH4
        code.extend_from_slice(&sel);
        code.push(0x14); // EQ
        emit_push2_label(&mut code, &mut patches, &format!("__abi_wrap_{}", f.name));
        code.push(0x57); // JUMPI
    }

    // Unmatched selector -> REVERT(0, 0)
    push_u8(&mut code, 0);
    push_u8(&mut code, 0);
    code.push(0xFD); // REVERT

    if has_main {
        mark_jumpdest(&mut code, &mut labels, "__entry_main");
        let ret_lbl = "__ret_entry_main".to_string();
        emit_push2_label(&mut code, &mut patches, &ret_lbl);
        emit_push2_label(&mut code, &mut patches, "fn::main");
        code.push(0x56); // JUMP
        mark_jumpdest(&mut code, &mut labels, &ret_lbl);
        // Stack top has `ret_val`: MSTORE(0, ret_val); RETURN(0, 32)
        push_u8(&mut code, 0);
        code.push(0x52); // MSTORE(0, ret_val)
        push_u8(&mut code, 32);
        push_u8(&mut code, 0);
        code.push(0xF3); // RETURN(0, 32)
    }

    for f in &public_fns {
        let wrap_lbl = format!("__abi_wrap_{}", f.name);
        mark_jumpdest(&mut code, &mut labels, &wrap_lbl);
        code.push(0x50); // POP selector
                         // Copy ABI args `0..N` from CALLDATALOAD(4 + i*32) into `[0x0100 + i*32]`
        for i in 0..f.params.len() {
            push_u64(&mut code, (4 + i * 32) as u64);
            code.push(0x35); // CALLDATALOAD
            emit_signextend64(&mut code);
            push_u64(&mut code, (0x0100 + i * 32) as u64);
            code.push(0x52); // MSTORE
        }
        let ret_lbl = format!("__ret_abi_{}", f.name);
        emit_push2_label(&mut code, &mut patches, &ret_lbl);
        emit_push2_label(&mut code, &mut patches, &format!("fn::{}", f.name));
        code.push(0x56); // JUMP
        mark_jumpdest(&mut code, &mut labels, &ret_lbl);
        push_u8(&mut code, 0);
        code.push(0x52); // MSTORE(0, ret_val)
        push_u8(&mut code, 32);
        push_u8(&mut code, 0);
        code.push(0xF3); // RETURN(0, 32)
    }

    for f in &module.functions {
        if f.is_shader {
            continue;
        }
        compile_fn_evm(f, &mut code, &mut labels, &mut patches, &mut ret_counter)?;
    }

    for p in patches {
        let Some(&target_pc) = labels.get(&p.label) else {
            return Err(format!("undefined EVM label `{}`", p.label));
        };
        if target_pc > 0xFFFF {
            return Err(format!(
                "EVM bytecode exceeds 64 KB `PUSH2` jump range ({target_pc} bytes)"
            ));
        }
        let hi = ((target_pc >> 8) & 0xFF) as u8;
        let lo = (target_pc & 0xFF) as u8;
        code[p.imm_offset] = hi;
        code[p.imm_offset + 1] = lo;
    }

    Ok(code)
}

fn push_u8(code: &mut Vec<u8>, v: u8) {
    if v == 0 {
        code.push(0x5F); // PUSH0 (Shanghai/Cancun)
    } else {
        code.push(0x60); // PUSH1
        code.push(v);
    }
}

fn push_u64(code: &mut Vec<u8>, v: u64) {
    if v == 0 {
        code.push(0x5F); // PUSH0
        return;
    }
    let be = v.to_be_bytes();
    let first = be.iter().position(|&b| b != 0).unwrap_or(7);
    let len = 8 - first;
    code.push(0x5F + (len as u8)); // PUSH1..PUSH8
    code.extend_from_slice(&be[first..]);
}

fn push_i64_evm(code: &mut Vec<u8>, v: i64) {
    if v >= 0 {
        push_u64(code, v as u64);
        if (v as u64) >> 63 != 0 {
            emit_signextend64(code);
        }
    } else {
        // Push full 32-byte two's-complement negative word via PUSH8 + SIGNEXTEND(7) (11 bytes vs 33 bytes for PUSH32!)
        code.push(0x67); // PUSH8
        code.extend_from_slice(&(v as u64).to_be_bytes());
        emit_signextend64(code);
    }
}

fn emit_signextend64(code: &mut Vec<u8>) {
    // EVM `SIGNEXTEND` pops `(byte_idx, x)` where top-of-stack is `byte_idx = 7`!
    // So if `x` is currently on top of stack: `PUSH1 7; SIGNEXTEND` pops `b = 7`, pops `x`, pushes `signext(7, x)`.
    code.push(0x60);
    code.push(0x07);
    code.push(0x0B); // SIGNEXTEND
}

fn emit_push2_label(code: &mut Vec<u8>, patches: &mut Vec<EvmPatch>, label: &str) {
    code.push(0x61); // PUSH2
    let off = code.len();
    code.push(0);
    code.push(0);
    patches.push(EvmPatch {
        imm_offset: off,
        label: label.to_string(),
    });
}

fn mark_jumpdest(code: &mut Vec<u8>, labels: &mut BTreeMap<String, usize>, label: &str) {
    labels.insert(label.to_string(), code.len());
    code.push(0x5B); // JUMPDEST
}

/// Emits `[FP + word_off]` load onto top of EVM stack.
fn emit_fp_load(code: &mut Vec<u8>, byte_off: usize) {
    push_u8(code, 0x20);
    code.push(0x51); // MLOAD(0x20) -> FP
    if byte_off > 0 {
        push_u64(code, byte_off as u64);
        code.push(0x01); // ADD
    }
    code.push(0x51); // MLOAD
}

/// Pops top of EVM stack and stores it at `[FP + byte_off]`.
fn emit_fp_store(code: &mut Vec<u8>, byte_off: usize) {
    push_u8(code, 0x20);
    code.push(0x51); // MLOAD(0x20) -> FP
    if byte_off > 0 {
        push_u64(code, byte_off as u64);
        code.push(0x01); // ADD
    }
    code.push(0x52); // MSTORE(addr, val) — note: MSTORE pops `offset` first (top), then `value`!
}

/// Allocates `num_words * 32` bytes from the EVM free-memory pointer `M[0x40]`,
/// pushing the base byte offset onto the EVM stack.
fn emit_heap_alloc(code: &mut Vec<u8>, num_words: usize) {
    push_u8(code, 0x40);
    code.push(0x51); // base = MLOAD(0x40)
    code.push(0x80); // DUP1 (keep base on stack)
    push_u64(code, (num_words * 32) as u64);
    code.push(0x01); // base + bytes
    push_u8(code, 0x40);
    code.push(0x52); // MSTORE(0x40, base + bytes)
}

fn compile_fn_evm(
    f: &IrFunction,
    code: &mut Vec<u8>,
    labels: &mut BTreeMap<String, usize>,
    patches: &mut Vec<EvmPatch>,
    ret_counter: &mut usize,
) -> Result<(), String> {
    mark_jumpdest(code, labels, &format!("fn::{}", f.name));

    // Frame layout at `FP` (`32` bytes per slot):
    // - `[0 .. n_params)`: incoming parameters (pre-populated at `[FP + i*32]` by caller!)
    // - `[n_params .. n_params + num_locals)`: mutable local slots
    // - `[n_params + num_locals .. n_params + num_locals + ops.len())`: SSA value slots
    let n_params = f.params.len();
    let n_locals = f.num_locals as usize;
    let frame_words = n_params + n_locals + f.ops.len();
    let frame_bytes = frame_words * 32;

    let param_off = |p: usize| -> usize { p * 32 };
    let slot_off = |s: u32| -> usize { (n_params + (s as usize)) * 32 };
    let val_off = |v: ValueId| -> usize { (n_params + n_locals + (v as usize)) * 32 };

    // Copy incoming params into their SSA `Param` value slots
    for &vid in &f.blocks[0].insts {
        let op = f.ops[vid as usize];
        if op.opcode == OpCode::Param {
            emit_fp_load(code, param_off(op.a as usize));
            emit_fp_store(code, val_off(vid));
        }
    }

    for (bi, bb) in f.blocks.iter().enumerate() {
        let next_bb_id = f.blocks.get(bi + 1).map(|nb| nb.id);
        mark_jumpdest(code, labels, &format!("bb::{}::{}", f.name, bb.id));

        for &vid in &bb.insts {
            let op = f.ops[vid as usize];
            match op.opcode {
                OpCode::Nop | OpCode::Param | OpCode::ConstStr => {}
                OpCode::ConstInt => {
                    push_i64_evm(code, f.int_pool[op.a as usize]);
                    emit_fp_store(code, val_off(vid));
                }
                OpCode::ConstBool => {
                    push_u8(code, u8::from(op.a != 0));
                    emit_fp_store(code, val_off(vid));
                }
                OpCode::Move => {
                    if op.flags == 0 {
                        emit_fp_load(code, val_off(op.b));
                        code.push(0x80); // DUP1
                        emit_fp_store(code, slot_off(op.a));
                        emit_fp_store(code, val_off(vid));
                    } else {
                        emit_fp_load(code, slot_off(op.a));
                        emit_fp_store(code, val_off(vid));
                    }
                }
                OpCode::Neg => {
                    // `0 - a` (`SUB` pops top `0`, second `a` -> `0 - a`)
                    emit_fp_load(code, val_off(op.a));
                    push_u8(code, 0);
                    code.push(0x03); // SUB: top(0) - second(a)
                    emit_signextend64(code);
                    emit_fp_store(code, val_off(vid));
                }
                OpCode::Not => {
                    emit_fp_load(code, val_off(op.a));
                    code.push(0x15); // ISZERO
                    emit_fp_store(code, val_off(vid));
                }
                OpCode::Add | OpCode::Sub | OpCode::Mul | OpCode::Div | OpCode::Rem => {
                    // EVM binary ops pop `lhs` from TOP of stack and `rhs` from SECOND!
                    // So push `rhs` (`op.b`) first, then `lhs` (`op.a`) on top!
                    emit_fp_load(code, val_off(op.b));
                    emit_fp_load(code, val_off(op.a));
                    let evm_op = match op.opcode {
                        OpCode::Add => 0x01, // ADD
                        OpCode::Sub => 0x03, // SUB (top - second = a - b)
                        OpCode::Mul => 0x02, // MUL
                        OpCode::Div => 0x05, // SDIV (top / second = a / b)
                        _ => 0x07,           // SMOD (top % second = a % b)
                    };
                    code.push(evm_op);
                    emit_signextend64(code);
                    emit_fp_store(code, val_off(vid));
                }
                OpCode::And | OpCode::Or | OpCode::BitAnd | OpCode::BitOr | OpCode::BitXor => {
                    emit_fp_load(code, val_off(op.b));
                    emit_fp_load(code, val_off(op.a));
                    let evm_op = match op.opcode {
                        OpCode::And | OpCode::BitAnd => 0x16, // AND
                        OpCode::Or | OpCode::BitOr => 0x17,   // OR
                        _ => 0x18,                            // XOR
                    };
                    code.push(evm_op);
                    if matches!(op.opcode, OpCode::BitAnd | OpCode::BitOr | OpCode::BitXor) {
                        emit_signextend64(code);
                    }
                    emit_fp_store(code, val_off(vid));
                }
                OpCode::Shl => {
                    // EVM `SHL` pops `shift` (top), then `value` (second) -> `value << shift`
                    emit_fp_load(code, val_off(op.a)); // value
                    emit_fp_load(code, val_off(op.b)); // shift
                    push_u8(code, 63);
                    code.push(0x16); // shift & 63
                    code.push(0x1B); // SHL
                    emit_signextend64(code);
                    emit_fp_store(code, val_off(vid));
                }
                OpCode::Shr => {
                    // Logical 64-bit right shift: `((a & 0xFFFF_FFFF_FFFF_FFFF) >> (b & 63))` + SIGNEXTEND(7)
                    emit_fp_load(code, val_off(op.a));
                    push_u64(code, u64::MAX);
                    code.push(0x16); // mask low 64 bits
                    emit_fp_load(code, val_off(op.b));
                    push_u8(code, 63);
                    code.push(0x16); // shift & 63
                    code.push(0x1C); // SHR
                    emit_signextend64(code);
                    emit_fp_store(code, val_off(vid));
                }
                OpCode::Eq
                | OpCode::NotEq
                | OpCode::Lt
                | OpCode::LtEq
                | OpCode::Gt
                | OpCode::GtEq => {
                    // Push `rhs` (`op.b`), then `lhs` (`op.a`) on top so `SLT` computes `a < b`
                    emit_fp_load(code, val_off(op.b));
                    emit_fp_load(code, val_off(op.a));
                    match op.opcode {
                        OpCode::Eq => code.push(0x14),
                        OpCode::NotEq => {
                            code.push(0x14);
                            code.push(0x15); // ISZERO
                        }
                        OpCode::Lt => code.push(0x12), // SLT
                        OpCode::Gt => code.push(0x13), // SGT
                        OpCode::LtEq => {
                            code.push(0x13); // SGT (a > b)
                            code.push(0x15); // ISZERO -> a <= b
                        }
                        OpCode::GtEq => {
                            code.push(0x12); // SLT (a < b)
                            code.push(0x15); // ISZERO -> a >= b
                        }
                        _ => unreachable!(),
                    }
                    emit_fp_store(code, val_off(vid));
                }
                OpCode::ClaimWrap => {
                    emit_fp_load(code, val_off(op.a));
                    emit_fp_store(code, val_off(vid));
                }
                OpCode::VerifyOr => {
                    let v = &f.verifies[op.a as usize];
                    let mut all_args = Vec::with_capacity(1 + v.captures.len());
                    all_args.push(v.claim);
                    all_args.extend_from_slice(&v.captures);
                    emit_evm_internal_call(
                        code,
                        labels,
                        patches,
                        ret_counter,
                        &v.pred_fn,
                        &all_args,
                        frame_bytes,
                        &val_off,
                    );
                    // Stack top has `pred_ok` (`0` or `1`)
                    *ret_counter += 1;
                    let keep_lbl = format!("__vor_keep_{ret_counter}");
                    let done_lbl = format!("__vor_done_{ret_counter}");
                    emit_push2_label(code, patches, &keep_lbl);
                    code.push(0x57); // JUMPI if pred_ok != 0
                    emit_fp_load(code, val_off(v.fallback));
                    emit_fp_store(code, val_off(vid));
                    emit_push2_label(code, patches, &done_lbl);
                    code.push(0x56); // JUMP
                    mark_jumpdest(code, labels, &keep_lbl);
                    emit_fp_load(code, val_off(v.claim));
                    emit_fp_store(code, val_off(vid));
                    mark_jumpdest(code, labels, &done_lbl);
                }
                OpCode::ArrayLit => {
                    let elems = &f.arrays[op.a as usize];
                    emit_heap_alloc(code, elems.len().max(1)); // stack: [base]
                    for (i, &evid) in elems.iter().enumerate() {
                        code.push(0x80); // DUP1 (base)
                        emit_fp_load(code, val_off(evid)); // stack: [base, base, val]
                        code.push(0x90); // SWAP1 -> [base, val, base]
                        if i > 0 {
                            push_u64(code, (i * 32) as u64);
                            code.push(0x01); // base + i*32
                        }
                        code.push(0x52); // MSTORE
                    }
                    emit_fp_store(code, val_off(vid));
                }
                OpCode::ArrayGet => {
                    emit_fp_load(code, val_off(op.a)); // base
                    emit_fp_load(code, val_off(op.b)); // index
                    push_u8(code, 5);
                    code.push(0x1B); // index << 5 (* 32)
                    code.push(0x01); // base + index * 32
                    code.push(0x51); // MLOAD
                    emit_fp_store(code, val_off(vid));
                }
                OpCode::Call | OpCode::EffectCall => {
                    let c = &f.calls[op.a as usize];
                    match c.callee.as_str() {
                        "arena_new" | "place_sram" | "place_dram" if c.args.len() == 1 => {
                            let cap_op = f.ops[c.args[0] as usize];
                            if cap_op.opcode != OpCode::ConstInt {
                                return Err(format!(
                                    "`arena_new` in `{}` requires a compile-time constant capacity on EVM",
                                    f.name
                                ));
                            }
                            let cap = f.int_pool[cap_op.a as usize].max(0) as usize;
                            emit_heap_alloc(code, 2 + cap); // [base]
                            code.push(0x80); // DUP1
                            push_u8(code, 0);
                            code.push(0x90); // [base, 0, base]
                            code.push(0x52); // len = 0
                            code.push(0x80); // DUP1
                            emit_fp_load(code, val_off(c.args[0]));
                            code.push(0x90); // [base, cap, base]
                            push_u8(code, 32);
                            code.push(0x01);
                            code.push(0x52); // cap
                            emit_fp_store(code, val_off(vid));
                        }
                        "arena_push" | "place_push" if c.args.len() == 2 => {
                            // len = MLOAD(ptr); MSTORE(ptr + 64 + len*32, val); MSTORE(ptr, len + 1); ret len
                            emit_fp_load(code, val_off(c.args[0])); // [ptr]
                            code.push(0x80);
                            code.push(0x51); // [ptr, len]
                            emit_fp_load(code, val_off(c.args[1])); // [ptr, len, val]
                            code.push(0x82); // DUP3 -> [ptr, len, val, ptr]
                            code.push(0x82); // DUP3 -> [ptr, len, val, ptr, len]
                            push_u8(code, 5);
                            code.push(0x1B); // len * 32
                            code.push(0x01);
                            push_u8(code, 64);
                            code.push(0x01); // ptr + 64 + len*32
                            code.push(0x52); // MSTORE -> [ptr, len]
                            code.push(0x80); // [ptr, len, len]
                            push_u8(code, 1);
                            code.push(0x01); // [ptr, len, len+1]
                            code.push(0x91); // SWAP2 -> [len+1, len, ptr]
                            code.push(0x52); // MSTORE(ptr, len+1) -> [len]
                            emit_fp_store(code, val_off(vid));
                        }
                        "arena_get" | "place_get" if c.args.len() == 2 => {
                            emit_fp_load(code, val_off(c.args[0]));
                            emit_fp_load(code, val_off(c.args[1]));
                            push_u8(code, 5);
                            code.push(0x1B);
                            code.push(0x01);
                            push_u8(code, 64);
                            code.push(0x01);
                            code.push(0x51);
                            emit_fp_store(code, val_off(vid));
                        }
                        "arena_set" | "place_set" if c.args.len() == 3 => {
                            emit_fp_load(code, val_off(c.args[2])); // val
                            emit_fp_load(code, val_off(c.args[0])); // ptr
                            emit_fp_load(code, val_off(c.args[1])); // idx
                            push_u8(code, 5);
                            code.push(0x1B);
                            code.push(0x01);
                            push_u8(code, 64);
                            code.push(0x01);
                            code.push(0x52); // MSTORE(addr, val)
                        }
                        "arena_len" | "place_len" | "budget_remaining" if c.args.len() == 1 => {
                            emit_fp_load(code, val_off(c.args[0]));
                            code.push(0x51);
                            emit_fp_store(code, val_off(vid));
                        }
                        "arena_cap" | "place_cap" if c.args.len() == 1 => {
                            emit_fp_load(code, val_off(c.args[0]));
                            push_u8(code, 32);
                            code.push(0x01);
                            code.push(0x51);
                            emit_fp_store(code, val_off(vid));
                        }
                        "arena_reset" | "place_reset" if c.args.len() == 1 => {
                            push_u8(code, 0);
                            emit_fp_load(code, val_off(c.args[0]));
                            code.push(0x52);
                        }
                        "arena_free" | "place_free" | "budget_close" if c.args.len() == 1 => {}
                        "budget_new" if c.args.len() == 1 => {
                            emit_heap_alloc(code, 1); // [base]
                            code.push(0x80);
                            emit_fp_load(code, val_off(c.args[0]));
                            code.push(0x90);
                            code.push(0x52);
                            emit_fp_store(code, val_off(vid));
                        }
                        "budget_try_spend" if c.args.len() == 2 => {
                            emit_fp_load(code, val_off(c.args[0])); // ptr
                            code.push(0x51); // rem
                            emit_fp_load(code, val_off(c.args[1])); // cost
                                                                    // Check rem < cost (`SLT`: top < second -> push cost, then rem!)
                            code.push(0x90); // [cost, rem]
                            code.push(0x12); // SLT (rem < cost)
                            *ret_counter += 1;
                            let fail_lbl = format!("__bgt_fail_{ret_counter}");
                            let end_lbl = format!("__bgt_end_{ret_counter}");
                            emit_push2_label(code, patches, &fail_lbl);
                            code.push(0x57); // JUMPI
                                             // Spend: MSTORE(ptr, MLOAD(ptr) - cost); ok = 1
                            emit_fp_load(code, val_off(c.args[1])); // cost
                            emit_fp_load(code, val_off(c.args[0]));
                            code.push(0x51); // rem
                            code.push(0x03); // rem - cost
                            emit_fp_load(code, val_off(c.args[0]));
                            code.push(0x52);
                            push_u8(code, 1);
                            emit_fp_store(code, val_off(vid));
                            emit_push2_label(code, patches, &end_lbl);
                            code.push(0x56);
                            mark_jumpdest(code, labels, &fail_lbl);
                            push_u8(code, 0);
                            emit_fp_store(code, val_off(vid));
                            mark_jumpdest(code, labels, &end_lbl);
                        }
                        "print_i64" if c.args.len() == 1 => {
                            // Emit EVM `LOG1` event with 32-byte value at scratch `0x00`
                            emit_fp_load(code, val_off(c.args[0]));
                            push_u8(code, 0);
                            code.push(0x52); // MSTORE(0, val)
                            push_u64(code, 0xA951_5CE0); // topic0 tag
                            push_u8(code, 32);
                            push_u8(code, 0);
                            code.push(0xA1); // LOG1(offset=0, size=32, topic0)
                        }
                        "print_str" if c.args.len() == 1 => {}
                        _ => {
                            emit_evm_internal_call(
                                code,
                                labels,
                                patches,
                                ret_counter,
                                &c.callee,
                                &c.args,
                                frame_bytes,
                                &val_off,
                            );
                            emit_fp_store(code, val_off(vid));
                        }
                    }
                }
                OpCode::Jump => {
                    if next_bb_id != Some(op.a) {
                        emit_push2_label(code, patches, &format!("bb::{}::{}", f.name, op.a));
                        code.push(0x56); // JUMP
                    }
                }
                OpCode::BranchIf => {
                    let br = &f.branches[op.a as usize];
                    emit_fp_load(code, val_off(br.cond));
                    emit_push2_label(code, patches, &format!("bb::{}::{}", f.name, br.then_bb));
                    code.push(0x57); // JUMPI
                    if next_bb_id != Some(br.else_bb) {
                        emit_push2_label(code, patches, &format!("bb::{}::{}", f.name, br.else_bb));
                        code.push(0x56); // JUMP
                    }
                }
                OpCode::Ret => {
                    // Stack entering `Ret` has `[ret_pc]` on top!
                    emit_fp_load(code, val_off(op.a)); // [ret_pc, ret_val]
                    code.push(0x90); // SWAP1 -> [ret_val, ret_pc]
                    code.push(0x56); // JUMP
                }
                OpCode::RetVoid => {
                    push_u8(code, 0); // [ret_pc, 0]
                    code.push(0x90); // SWAP1 -> [0, ret_pc]
                    code.push(0x56); // JUMP
                }
                other => {
                    return Err(format!(
                        "EVM backend does not support `{other:?}` in `{}`",
                        f.name
                    ));
                }
            }
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_evm_internal_call(
    code: &mut Vec<u8>,
    labels: &mut BTreeMap<String, usize>,
    patches: &mut Vec<EvmPatch>,
    ret_counter: &mut usize,
    callee: &str,
    args: &[ValueId],
    caller_frame_bytes: usize,
    val_off: &dyn Fn(ValueId) -> usize,
) {
    *ret_counter += 1;
    let ret_lbl = format!("__ret_call_{ret_counter}");
    // 1. Push `ret_pc` onto EVM stack
    emit_push2_label(code, patches, &ret_lbl);
    // 2. Populate callee parameters at `[FP + caller_frame_bytes + i*32]`
    for (i, &avid) in args.iter().enumerate() {
        emit_fp_load(code, val_off(avid));
        push_u8(code, 0x20);
        code.push(0x51); // FP
        push_u64(code, (caller_frame_bytes + i * 32) as u64);
        code.push(0x01); // ADD
        code.push(0x52); // MSTORE
    }
    // 3. Advance FP: `M[0x20] = FP + caller_frame_bytes`
    if caller_frame_bytes > 0 {
        push_u8(code, 0x20);
        code.push(0x51);
        push_u64(code, caller_frame_bytes as u64);
        code.push(0x01);
        push_u8(code, 0x20);
        code.push(0x52);
    }
    // 4. Jump to callee
    emit_push2_label(code, patches, &format!("fn::{callee}"));
    code.push(0x56); // JUMP
                     // 5. Return landing pad (stack top holds `ret_val`)
    mark_jumpdest(code, labels, &ret_lbl);
    if caller_frame_bytes > 0 {
        push_u64(code, caller_frame_bytes as u64);
        push_u8(code, 0x20);
        code.push(0x51); // [ret_val, frame_bytes, FP]
        code.push(0x03); // SUB: top(FP) - second(frame_bytes)
        push_u8(code, 0x20);
        code.push(0x52); // MSTORE(0x20, restored_FP) -> leaves `[ret_val]`!
    }
}

/// Disassembles up to `max_ops` EVM instructions for human inspection.
pub fn disassemble_evm_bytecode(code: &[u8], max_ops: usize) -> String {
    use std::fmt::Write;
    let mut out = format!(
        "; Ethereum EVM (Cancun) — {} bytes runtime bytecode\n",
        code.len()
    );
    let mut pc = 0usize;
    let mut shown = 0usize;
    while pc < code.len() && shown < max_ops {
        let op = code[pc];
        if (0x60..=0x7F).contains(&op) {
            let n = (op - 0x5F) as usize;
            let end = (pc + 1 + n).min(code.len());
            let mut hex = String::with_capacity(n * 2);
            for &b in &code[pc + 1..end] {
                let _ = write!(&mut hex, "{b:02x}");
            }
            let _ = writeln!(&mut out, "  0x{pc:04x}: PUSH{:<2} 0x{hex}", n);
            pc += 1 + n;
            shown += 1;
            continue;
        }
        let mnem = match op {
            0x00 => "STOP",
            0x01 => "ADD",
            0x02 => "MUL",
            0x03 => "SUB",
            0x04 => "DIV",
            0x05 => "SDIV",
            0x06 => "MOD",
            0x07 => "SMOD",
            0x0B => "SIGNEXTEND",
            0x10 => "LT",
            0x11 => "GT",
            0x12 => "SLT",
            0x13 => "SGT",
            0x14 => "EQ",
            0x15 => "ISZERO",
            0x16 => "AND",
            0x17 => "OR",
            0x18 => "XOR",
            0x19 => "NOT",
            0x1B => "SHL",
            0x1C => "SHR",
            0x35 => "CALLDATALOAD",
            0x36 => "CALLDATASIZE",
            0x50 => "POP",
            0x51 => "MLOAD",
            0x52 => "MSTORE",
            0x56 => "JUMP",
            0x57 => "JUMPI",
            0x5B => "JUMPDEST",
            0x5F => "PUSH0",
            0x80..=0x8F => "DUP",
            0x90..=0x9F => "SWAP",
            0xA1 => "LOG1",
            0xF3 => "RETURN",
            0xFD => "REVERT",
            _ => "OP",
        };
        let _ = writeln!(&mut out, "  0x{pc:04x}: {mnem}");
        pc += 1;
        shown += 1;
    }
    if pc < code.len() {
        let _ = writeln!(&mut out, "  ... ({} more bytes)", code.len() - pc);
    }
    out
}

/// Executes EVM runtime bytecode with optional ABI `calldata` and `gas_limit`.
pub fn execute_evm_bytecode(
    code: &[u8],
    calldata: &[u8],
    gas_limit: u64,
) -> Result<EvmExecResult, String> {
    // Pre-scan valid JUMPDEST positions (skipping PUSH1..PUSH32 immediate bytes!)
    let mut valid_jumpdests = vec![false; code.len()];
    let mut scan = 0usize;
    while scan < code.len() {
        let op = code[scan];
        if op == 0x5B {
            valid_jumpdests[scan] = true;
            scan += 1;
        } else if (0x60..=0x7F).contains(&op) {
            scan += 1 + ((op - 0x5F) as usize);
        } else {
            scan += 1;
        }
    }

    let mut stack: Vec<U256> = Vec::with_capacity(64);
    let mut mem: Vec<u8> = Vec::new();
    let mut storage: BTreeMap<[u64; 4], U256> = BTreeMap::new();
    let mut logs: Vec<String> = Vec::new();
    let mut pc = 0usize;
    let mut gas_used = 0u64;

    let pop = |st: &mut Vec<U256>| -> Result<U256, String> {
        st.pop()
            .ok_or_else(|| "EVM operand stack underflow".to_string())
    };
    let push = |st: &mut Vec<U256>, v: U256| -> Result<(), String> {
        if st.len() >= 1024 {
            return Err("EVM operand stack overflow (>1024)".to_string());
        }
        st.push(v);
        Ok(())
    };
    let ensure_mem = |mem: &mut Vec<u8>, end: usize| -> Result<(), String> {
        if end > 16 * 1024 * 1024 {
            return Err(format!("EVM memory expansion exceeded 16 MB ({end} B)"));
        }
        if mem.len() < end {
            let aligned = end.div_ceil(32) * 32;
            mem.resize(aligned, 0);
        }
        Ok(())
    };

    while pc < code.len() {
        let op = code[pc];
        let step_gas: u64 = match op {
            0x00 | 0xF3 | 0xFD => 0,
            0x5B => 1,
            0x50 | 0x5F => 2,
            0x02 | 0x04 | 0x05 | 0x06 | 0x07 | 0x0B => 5,
            0x56 => 8,
            0x57 => 10,
            0x54 | 0x55 => 100,
            0xA1 => 375,
            _ => 3,
        };
        gas_used = gas_used.saturating_add(step_gas);
        if gas_used > gas_limit {
            return Err(format!(
                "EVM out of gas ({gas_used} > {gas_limit} gas limit)"
            ));
        }

        if (0x60..=0x7F).contains(&op) {
            let n = (op - 0x5F) as usize;
            if pc + 1 + n > code.len() {
                return Err(format!("truncated PUSH{n} at PC 0x{pc:x}"));
            }
            let mut buf = [0u8; 32];
            buf[32 - n..].copy_from_slice(&code[pc + 1..pc + 1 + n]);
            push(&mut stack, U256::from_be_bytes(buf))?;
            pc += 1 + n;
            continue;
        }
        if (0x80..=0x8F).contains(&op) {
            let depth = (op - 0x80 + 1) as usize;
            if stack.len() < depth {
                return Err(format!("EVM DUP{depth} underflow at PC 0x{pc:x}"));
            }
            let v = stack[stack.len() - depth];
            push(&mut stack, v)?;
            pc += 1;
            continue;
        }
        if (0x90..=0x9F).contains(&op) {
            let depth = (op - 0x90 + 1) as usize;
            if stack.len() < depth + 1 {
                return Err(format!("EVM SWAP{depth} underflow at PC 0x{pc:x}"));
            }
            let top = stack.len() - 1;
            stack.swap(top, top - depth);
            pc += 1;
            continue;
        }

        match op {
            0x00 => {
                return Ok(EvmExecResult {
                    return_code: 0,
                    gas_used,
                    logs,
                    return_data: Vec::new(),
                });
            }
            0x01 => {
                let a = pop(&mut stack)?;
                let b = pop(&mut stack)?;
                push(&mut stack, a.add(b))?;
            }
            0x02 => {
                let a = pop(&mut stack)?;
                let b = pop(&mut stack)?;
                push(&mut stack, a.mul(b))?;
            }
            0x03 => {
                let a = pop(&mut stack)?;
                let b = pop(&mut stack)?;
                push(&mut stack, a.sub(b))?;
            }
            0x04 => {
                let a = pop(&mut stack)?;
                let b = pop(&mut stack)?;
                push(&mut stack, a.udiv_rem(b).0)?;
            }
            0x05 => {
                let a = pop(&mut stack)?;
                let b = pop(&mut stack)?;
                push(&mut stack, a.sdiv(b))?;
            }
            0x06 => {
                let a = pop(&mut stack)?;
                let b = pop(&mut stack)?;
                push(&mut stack, a.udiv_rem(b).1)?;
            }
            0x07 => {
                let a = pop(&mut stack)?;
                let b = pop(&mut stack)?;
                push(&mut stack, a.smod(b))?;
            }
            0x0B => {
                let b_idx = pop(&mut stack)?;
                let x = pop(&mut stack)?;
                let res = match b_idx.as_usize_checked() {
                    Some(bi) => x.signextend(bi),
                    None => x,
                };
                push(&mut stack, res)?;
            }
            0x10 => {
                let a = pop(&mut stack)?;
                let b = pop(&mut stack)?;
                push(
                    &mut stack,
                    if a.cmp_unsigned(b) == std::cmp::Ordering::Less {
                        U256::ONE
                    } else {
                        U256::ZERO
                    },
                )?;
            }
            0x11 => {
                let a = pop(&mut stack)?;
                let b = pop(&mut stack)?;
                push(
                    &mut stack,
                    if a.cmp_unsigned(b) == std::cmp::Ordering::Greater {
                        U256::ONE
                    } else {
                        U256::ZERO
                    },
                )?;
            }
            0x12 => {
                let a = pop(&mut stack)?;
                let b = pop(&mut stack)?;
                push(
                    &mut stack,
                    if a.cmp_signed(b) == std::cmp::Ordering::Less {
                        U256::ONE
                    } else {
                        U256::ZERO
                    },
                )?;
            }
            0x13 => {
                let a = pop(&mut stack)?;
                let b = pop(&mut stack)?;
                push(
                    &mut stack,
                    if a.cmp_signed(b) == std::cmp::Ordering::Greater {
                        U256::ONE
                    } else {
                        U256::ZERO
                    },
                )?;
            }
            0x14 => {
                let a = pop(&mut stack)?;
                let b = pop(&mut stack)?;
                push(&mut stack, if a == b { U256::ONE } else { U256::ZERO })?;
            }
            0x15 => {
                let a = pop(&mut stack)?;
                push(&mut stack, if a.is_zero() { U256::ONE } else { U256::ZERO })?;
            }
            0x16 => {
                let a = pop(&mut stack)?;
                let b = pop(&mut stack)?;
                push(&mut stack, a.bitand(b))?;
            }
            0x17 => {
                let a = pop(&mut stack)?;
                let b = pop(&mut stack)?;
                push(&mut stack, a.bitor(b))?;
            }
            0x18 => {
                let a = pop(&mut stack)?;
                let b = pop(&mut stack)?;
                push(&mut stack, a.bitxor(b))?;
            }
            0x19 => {
                let a = pop(&mut stack)?;
                push(&mut stack, a.bitnot())?;
            }
            0x1B => {
                let sh = pop(&mut stack)?;
                let val = pop(&mut stack)?;
                let res = match sh.as_usize_checked() {
                    Some(s) => val.shl(s),
                    None => U256::ZERO,
                };
                push(&mut stack, res)?;
            }
            0x1C => {
                let sh = pop(&mut stack)?;
                let val = pop(&mut stack)?;
                let res = match sh.as_usize_checked() {
                    Some(s) => val.shr(s),
                    None => U256::ZERO,
                };
                push(&mut stack, res)?;
            }
            0x35 => {
                let off = pop(&mut stack)?.as_usize_checked().unwrap_or(usize::MAX);
                let mut buf = [0u8; 32];
                if off < calldata.len() {
                    let avail = (calldata.len() - off).min(32);
                    buf[..avail].copy_from_slice(&calldata[off..off + avail]);
                }
                push(&mut stack, U256::from_be_bytes(buf))?;
            }
            0x36 => {
                push(&mut stack, U256::from_u64(calldata.len() as u64))?;
            }
            0x50 => {
                let _ = pop(&mut stack)?;
            }
            0x51 => {
                let off = pop(&mut stack)?
                    .as_usize_checked()
                    .ok_or_else(|| "EVM MLOAD offset overflow".to_string())?;
                ensure_mem(&mut mem, off + 32)?;
                let mut buf = [0u8; 32];
                buf.copy_from_slice(&mem[off..off + 32]);
                push(&mut stack, U256::from_be_bytes(buf))?;
            }
            0x52 => {
                let off = pop(&mut stack)?
                    .as_usize_checked()
                    .ok_or_else(|| "EVM MSTORE offset overflow".to_string())?;
                let val = pop(&mut stack)?;
                ensure_mem(&mut mem, off + 32)?;
                mem[off..off + 32].copy_from_slice(&val.to_be_bytes());
            }
            0x54 => {
                let key = pop(&mut stack)?;
                let val = storage.get(&key.0).copied().unwrap_or(U256::ZERO);
                push(&mut stack, val)?;
            }
            0x55 => {
                let key = pop(&mut stack)?;
                let val = pop(&mut stack)?;
                storage.insert(key.0, val);
            }
            0x56 => {
                let dst = pop(&mut stack)?
                    .as_usize_checked()
                    .ok_or_else(|| "EVM JUMP target overflow".to_string())?;
                if dst >= code.len() || !valid_jumpdests[dst] {
                    return Err(format!("EVM invalid JUMP destination 0x{dst:x}"));
                }
                pc = dst;
                continue;
            }
            0x57 => {
                let dst = pop(&mut stack)?
                    .as_usize_checked()
                    .ok_or_else(|| "EVM JUMPI target overflow".to_string())?;
                let cond = pop(&mut stack)?;
                if !cond.is_zero() {
                    if dst >= code.len() || !valid_jumpdests[dst] {
                        return Err(format!("EVM invalid JUMPI destination 0x{dst:x}"));
                    }
                    pc = dst;
                    continue;
                }
            }
            0x5B => {}
            0x5F => push(&mut stack, U256::ZERO)?,
            0xA1 => {
                let off = pop(&mut stack)?
                    .as_usize_checked()
                    .ok_or_else(|| "EVM LOG1 offset overflow".to_string())?;
                let sz = pop(&mut stack)?
                    .as_usize_checked()
                    .ok_or_else(|| "EVM LOG1 size overflow".to_string())?;
                let _topic = pop(&mut stack)?;
                ensure_mem(&mut mem, off + sz)?;
                if sz == 32 {
                    let mut buf = [0u8; 32];
                    buf.copy_from_slice(&mem[off..off + 32]);
                    logs.push(format!("{}", U256::from_be_bytes(buf).to_i64_low()));
                }
            }
            0xF3 => {
                let off = pop(&mut stack)?
                    .as_usize_checked()
                    .ok_or_else(|| "EVM RETURN offset overflow".to_string())?;
                let sz = pop(&mut stack)?
                    .as_usize_checked()
                    .ok_or_else(|| "EVM RETURN size overflow".to_string())?;
                ensure_mem(&mut mem, off + sz)?;
                let ret_bytes = mem[off..off + sz].to_vec();
                let ret_i64 = if ret_bytes.len() >= 32 {
                    let mut buf = [0u8; 32];
                    buf.copy_from_slice(&ret_bytes[..32]);
                    U256::from_be_bytes(buf).to_i64_low()
                } else {
                    0
                };
                return Ok(EvmExecResult {
                    return_code: ret_i64,
                    gas_used,
                    logs,
                    return_data: ret_bytes,
                });
            }
            0xFD => {
                let _off = pop(&mut stack)?;
                let _sz = pop(&mut stack)?;
                return Err(format!("EVM execution reverted (`REVERT` at PC 0x{pc:x})"));
            }
            other => {
                return Err(format!(
                    "unsupported EVM opcode 0x{other:02x} at PC 0x{pc:x}"
                ));
            }
        }
        pc += 1;
    }

    Ok(EvmExecResult {
        return_code: 0,
        gas_used,
        logs,
        return_data: Vec::new(),
    })
}
