//! Zero-LLVM 64-bit Solana `sBPF` (`.so`, `ET_DYN`, `EM_SBPF = 0x0107`) and Linux Kernel `eBPF`
//! (`.o`, `ET_REL`, `EM_BPF = 247`) compiler, static bytecode/stack verifier, disassembler,
//! and cycle / Compute-Unit (CU) accurate virtual machine.
//!
//! Enforces:
//! - `[E0433]` Deterministic float-free execution (`IrType::F64` forbidden on-chain / in-kernel;
//!   use `Fixed[Bits, Frac]` or integer arithmetic).
//! - `[E0414]` Exact per-frame 4,096-byte Solana sBPF stack ceiling and 512-byte Linux kernel
//!   eBPF transitive call-graph stack ceiling (alongside any tighter `@envelope(max_stack: N_B)`).

use apsis_ir::{BlockId, IrFunction, IrModule, IrType, OpCode, ValueId};
use std::collections::{BTreeMap, BTreeSet};

pub const EM_BPF: u16 = 247;
pub const EM_SBPF: u16 = 0x0107; // 263 (Solana sBPF ELF machine ID)

pub const SOLANA_MAX_FRAME_BYTES: usize = 4096;
pub const LINUX_EBPF_MAX_STACK_BYTES: usize = 512;

/// Murmur3-32 hash of `"sol_log_64_"` in the Solana sBPF syscall ABI.
pub const SYSCALL_SOL_LOG_64: i32 = 0x5c2a_3178u32 as i32;
/// Linux `bpf_trace_printk` helper ID.
pub const BPF_HELPER_TRACE_PRINTK: i32 = 6;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BpfFlavor {
    SolanaSbpf,
    LinuxEbpf,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SbpfExecResult {
    pub return_code: i64,
    pub compute_units: u64,
    pub max_frame_bytes: usize,
    pub logs: Vec<String>,
}

#[derive(Debug, Clone, Copy)]
struct BpfInsn {
    op: u8,
    dst: u8,
    src: u8,
    off: i16,
    imm: i32,
}

impl BpfInsn {
    const fn new(op: u8, dst: u8, src: u8, off: i16, imm: i32) -> Self {
        Self {
            op,
            dst,
            src,
            off,
            imm,
        }
    }

    fn encode(self) -> [u8; 8] {
        let mut b = [0u8; 8];
        b[0] = self.op;
        b[1] = (self.dst & 0x0F) | ((self.src & 0x0F) << 4);
        b[2..4].copy_from_slice(&self.off.to_le_bytes());
        b[4..8].copy_from_slice(&self.imm.to_le_bytes());
        b
    }

    fn decode(bytes: [u8; 8]) -> Self {
        Self {
            op: bytes[0],
            dst: bytes[1] & 0x0F,
            src: (bytes[1] >> 4) & 0x0F,
            off: i16::from_le_bytes([bytes[2], bytes[3]]),
            imm: i32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
        }
    }
}

struct BpfCallPatch {
    slot_idx: usize,
    target_fn: String,
}

struct BpfBranchPatch {
    slot_idx: usize,
    target_bb: BlockId,
}

fn build_bpf_live_slot_map(
    f: &IrFunction,
    plan: &crate::regalloc::RegAllocPlan,
) -> (Vec<u32>, usize) {
    let n = f.num_locals as usize;
    let mut used = vec![false; n];
    for bb in &f.blocks {
        for &vid in &bb.insts {
            let op = f.ops[vid as usize];
            if op.opcode == OpCode::Move && plan.slot_reg_of(op.a).is_none() {
                if let Some(u) = used.get_mut(op.a as usize) {
                    *u = true;
                }
            }
        }
    }
    let mut map = vec![0u32; n];
    let mut count = 0usize;
    for (i, &u) in used.iter().enumerate() {
        if u {
            map[i] = count as u32;
            count += 1;
        }
    }
    (map, count)
}

fn build_bpf_live_spill_map(
    f: &IrFunction,
    plan: &crate::regalloc::RegAllocPlan,
) -> (Vec<u32>, usize) {
    let mut is_live = vec![false; f.ops.len()];
    for bb in &f.blocks {
        for &vid in &bb.insts {
            if let Some(slot) = is_live.get_mut(vid as usize) {
                *slot = true;
            }
        }
    }
    let mut spill_map = vec![0u32; f.ops.len()];
    let mut num_spills = 0usize;
    for (idx, op) in f.ops.iter().enumerate() {
        let vid = idx as ValueId;
        if is_live[idx]
            && plan.reg_of(vid).is_none()
            && !matches!(
                op.opcode,
                OpCode::Nop
                    | OpCode::ConstInt
                    | OpCode::ConstBool
                    | OpCode::ConstStr
                    | OpCode::Jump
                    | OpCode::BranchIf
                    | OpCode::Ret
                    | OpCode::RetVoid
            )
        {
            spill_map[idx] = num_spills as u32;
            num_spills += 1;
        }
    }
    (spill_map, num_spills)
}

/// Computes the exact stack frame size (in bytes, 8-byte aligned) required for `f` in sBPF/eBPF.
pub fn compute_bpf_fn_frame_bytes(f: &IrFunction) -> Result<usize, String> {
    let mut extra_qwords: usize = f.arrays.iter().map(Vec::len).sum();
    let mut max_overflow_args: usize = 0;
    for op in &f.ops {
        if matches!(op.opcode, OpCode::Call | OpCode::EffectCall) {
            let c = &f.calls[op.a as usize];
            if matches!(c.callee.as_str(), "arena_new" | "place_sram" | "place_dram")
                && c.args.len() == 1
            {
                let cap_op = f.ops[c.args[0] as usize];
                if cap_op.opcode != OpCode::ConstInt {
                    return Err(format!(
                        "`arena_new` in `{}` requires a compile-time constant capacity on BPF/sBPF",
                        f.name
                    ));
                }
                let cap = f.int_pool[cap_op.a as usize].max(0) as usize;
                extra_qwords += 2 + cap;
            } else if c.callee == "budget_new" && c.args.len() == 1 {
                extra_qwords += 1;
            } else if c.args.len() > 5 {
                max_overflow_args = max_overflow_args.max(c.args.len() - 4);
            }
        } else if op.opcode == OpCode::VerifyOr {
            let v = &f.verifies[op.a as usize];
            let total_args = 1 + v.captures.len();
            if total_args > 5 {
                max_overflow_args = max_overflow_args.max(total_args - 4);
            }
        }
    }
    let regalloc = crate::regalloc::allocate_registers(f, &[6, 7, 8, 9]);
    let saved_regs = regalloc.used_regs.len();
    let (_, live_locals) = build_bpf_live_slot_map(f, &regalloc);
    let (_, num_spills) = build_bpf_live_spill_map(f, &regalloc);
    let total_qwords = saved_regs + live_locals + num_spills + extra_qwords + max_overflow_args;
    Ok(total_qwords * 8)
}

pub fn validate_no_floats(module: &IrModule, target_label: &str) -> Result<(), String> {
    for f in &module.functions {
        if f.is_shader {
            continue;
        }
        if f.ret_ty == IrType::F64 || f.params.iter().any(|(_, ty, _)| *ty == IrType::F64) {
            return Err(format!(
                "[E0433] `{target_label}` forbids floating-point types in `{}` (use `Fixed[64, 18]` or integer math for deterministic consensus/kernel execution)",
                f.name
            ));
        }
        for op in &f.ops {
            if op.ty == IrType::F64 || op.opcode == OpCode::ConstFloat {
                return Err(format!(
                    "[E0433] `{target_label}` forbids floating-point instruction `{:?}` in `{}` (use `Fixed[Bits, Frac]` or integer math)",
                    op.opcode, f.name
                ));
            }
        }
    }
    Ok(())
}

pub fn emit_solana_sbpf_elf(module: &IrModule) -> Result<Vec<u8>, String> {
    emit_bpf_container(module, BpfFlavor::SolanaSbpf)
}

pub fn emit_linux_ebpf_obj(module: &IrModule) -> Result<Vec<u8>, String> {
    emit_bpf_container(module, BpfFlavor::LinuxEbpf)
}

fn emit_bpf_container(module: &IrModule, flavor: BpfFlavor) -> Result<Vec<u8>, String> {
    let mut pruned;
    let module = if module.functions.iter().any(|f| f.name == "main") {
        pruned = module.clone();
        let _ = apsis_ir::prune_unreachable_functions(&mut pruned, &["main"]);
        &pruned
    } else {
        module
    };

    let label = match flavor {
        BpfFlavor::SolanaSbpf => "solana-sbpf",
        BpfFlavor::LinuxEbpf => "linux-ebpf",
    };
    validate_no_floats(module, label)?;

    // Verify per-frame (Solana 4096 B) and transitive call-graph (eBPF 512 B + `@envelope(max_stack)`) ceilings!
    let mut own_frames: BTreeMap<String, usize> = BTreeMap::new();
    let mut callees_map: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let defined: BTreeSet<String> = module
        .functions
        .iter()
        .filter(|f| !f.is_shader)
        .map(|f| f.name.clone())
        .collect();

    for f in &module.functions {
        if f.is_shader {
            continue;
        }
        let own = compute_bpf_fn_frame_bytes(f)?;
        if flavor == BpfFlavor::SolanaSbpf && own > SOLANA_MAX_FRAME_BYTES {
            return Err(format!(
                "[E0414] Solana sBPF 4 KB stack frame limit exceeded in `{}`: frame requires {own} B > {SOLANA_MAX_FRAME_BYTES} B",
                f.name
            ));
        }
        own_frames.insert(f.name.clone(), own);

        let mut callees = Vec::new();
        for op in &f.ops {
            match op.opcode {
                OpCode::Call => {
                    let c = &f.calls[op.a as usize].callee;
                    if defined.contains(c) && !callees.contains(c) {
                        callees.push(c.clone());
                    }
                }
                OpCode::VerifyOr => {
                    let p = &f.verifies[op.a as usize].pred_fn;
                    if defined.contains(p) && !callees.contains(p) {
                        callees.push(p.clone());
                    }
                }
                _ => {}
            }
        }
        callees_map.insert(f.name.clone(), callees);
    }

    fn dfs_depth(
        name: &str,
        own_map: &BTreeMap<String, usize>,
        callees_map: &BTreeMap<String, Vec<String>>,
        visiting: &mut BTreeSet<String>,
    ) -> Result<(usize, usize), String> {
        if !visiting.insert(name.to_string()) {
            return Err(format!(
                "[E0414] recursive call cycle involving `{name}` is forbidden in BPF/sBPF verification"
            ));
        }
        let own = own_map.get(name).copied().unwrap_or(0);
        let mut max_child_bytes = 0usize;
        let mut max_child_frames = 0usize;
        if let Some(ch_list) = callees_map.get(name) {
            for ch in ch_list {
                let (cb, cf) = dfs_depth(ch, own_map, callees_map, visiting)?;
                max_child_bytes = max_child_bytes.max(cb);
                max_child_frames = max_child_frames.max(cf);
            }
        }
        visiting.remove(name);
        Ok((own + max_child_bytes, 1 + max_child_frames))
    }

    for f in &module.functions {
        if f.is_shader {
            continue;
        }
        let mut visiting = BTreeSet::new();
        let (trans_bytes, trans_frames) =
            dfs_depth(&f.name, &own_frames, &callees_map, &mut visiting)?;
        if flavor == BpfFlavor::SolanaSbpf && trans_frames > 64 {
            return Err(format!(
                "[E0414] Solana sBPF max call depth (64 frames) exceeded from `{}` ({trans_frames} frames)",
                f.name
            ));
        }
        if flavor == BpfFlavor::LinuxEbpf && trans_bytes > LINUX_EBPF_MAX_STACK_BYTES {
            return Err(format!(
                "[E0414] Linux kernel eBPF 512 B stack limit exceeded from `{}`: transitive stack {trans_bytes} B > {LINUX_EBPF_MAX_STACK_BYTES} B",
                f.name
            ));
        }
        if let Some(limit) = f.max_stack_bytes {
            if (trans_bytes as u64) > limit {
                return Err(format!(
                    "[E0414] backend stack envelope exceeded on `{label}`: `{}` requires {trans_bytes} B worst-case stack > `@envelope(max_stack: {limit}_B)`",
                    f.name
                ));
            }
        }
    }

    let Some(main_fn) = module.functions.iter().find(|f| f.name == "main") else {
        return Err(format!("module has no `main` entrypoint for `{label}`"));
    };

    let mut insns: Vec<BpfInsn> = Vec::new();
    let mut fn_slots: BTreeMap<String, usize> = BTreeMap::new();
    let mut call_patches: Vec<BpfCallPatch> = Vec::new();

    // Slot 0: `entrypoint` (Solana) / `xdp_main` (Linux eBPF) wrapper:
    // Zero-initializes r1..r5 if `main` takes params and wasn't supplied them, calls `main`, and `EXIT`s.
    let entry_sym = match flavor {
        BpfFlavor::SolanaSbpf => "entrypoint",
        BpfFlavor::LinuxEbpf => "xdp_main",
    };
    fn_slots.insert(entry_sym.to_string(), 0);
    for pi in 1..=main_fn.params.len().min(5) {
        if pi > 1 {
            insns.push(BpfInsn::new(0xB7, pi as u8, 0, 0, 0)); // mov64 r_pi, 0
        }
    }
    let entry_call_slot = insns.len();
    insns.push(BpfInsn::new(0x85, 0, 1, 0, 0)); // call main (patched)
    call_patches.push(BpfCallPatch {
        slot_idx: entry_call_slot,
        target_fn: "main".to_string(),
    });
    insns.push(BpfInsn::new(0x95, 0, 0, 0, 0)); // exit

    for f in &module.functions {
        if f.is_shader {
            continue;
        }
        fn_slots.insert(f.name.clone(), insns.len());
        compile_fn_bpf(f, flavor, &mut insns, &mut call_patches)?;
    }

    for cp in call_patches {
        let Some(&target_slot) = fn_slots.get(&cp.target_fn) else {
            return Err(format!("undefined BPF symbol `{}`", cp.target_fn));
        };
        let rel = (target_slot as i64) - (cp.slot_idx as i64 + 1);
        insns[cp.slot_idx].imm = rel as i32;
    }

    let mut text = Vec::with_capacity(insns.len() * 8);
    for insn in &insns {
        text.extend_from_slice(&insn.encode());
    }

    match flavor {
        BpfFlavor::SolanaSbpf => Ok(pack_solana_sbpf_elf(&text, &fn_slots)),
        BpfFlavor::LinuxEbpf => Ok(pack_linux_ebpf_rel_elf(&text, &fn_slots)),
    }
}

fn emit_li_bpf(insns: &mut Vec<BpfInsn>, dst: u8, val: i64) {
    if val >= i64::from(i32::MIN) && val <= i64::from(i32::MAX) {
        insns.push(BpfInsn::new(0xB7, dst, 0, 0, val as i32)); // mov64 dst, imm32 (sign-extended)
    } else {
        let u = val as u64;
        insns.push(BpfInsn::new(0x18, dst, 0, 0, (u & 0xFFFF_FFFF) as i32)); // lddw lo
        insns.push(BpfInsn::new(0x00, 0, 0, 0, (u >> 32) as i32)); // lddw hi
    }
}

/// Emits signed 64-bit `r0 = r1 / r2` (`is_rem = false`) or `r0 = r1 % r2` (`is_rem = true`)
/// using universal `UDIV64_X` / `UMOD64_X` with explicit zero-divisor guard and sign restoration.
fn emit_signed_div_rem_bpf(insns: &mut Vec<BpfInsn>, is_rem: bool) {
    // Inputs: r1 = dividend (a), r2 = divisor (b). Clobbers r1..r4. Result in r0.
    // Zero guard: if r2 == 0 -> r0 = 0, jump to done
    insns.push(BpfInsn::new(0xB7, 0, 0, 0, 0)); // mov64 r0, 0
    insns.push(BpfInsn::new(0x15, 2, 0, 12, 0)); // jeq r2, 0, +12 (to end)
    insns.push(BpfInsn::new(0xB7, 3, 0, 0, 0)); // r3 = sign_flip = 0
                                                // if r1 s>= 0 skip negating r1
    insns.push(BpfInsn::new(0x75, 1, 0, 2, 0)); // jsge r1, 0, +2
    insns.push(BpfInsn::new(0x87, 1, 0, 0, 0)); // neg64 r1
    insns.push(BpfInsn::new(0xB7, 3, 0, 0, 1)); // r3 = 1 (dividend was negative)
                                                // if r2 s>= 0 skip negating r2
    insns.push(BpfInsn::new(0x75, 2, 0, 2, 0)); // jsge r2, 0, +2
    insns.push(BpfInsn::new(0x87, 2, 0, 0, 0)); // neg64 r2
    if is_rem {
        insns.push(BpfInsn::new(0xB7, 4, 0, 0, 0)); // nop filler so branch offsets stay exact (12 insns)
        insns.push(BpfInsn::new(0xBF, 0, 1, 0, 0)); // mov64 r0, r1
        insns.push(BpfInsn::new(0x9F, 0, 2, 0, 0)); // umod64 r0, r2
    } else {
        insns.push(BpfInsn::new(0xA7, 3, 0, 0, 1)); // xor64 r3, 1
        insns.push(BpfInsn::new(0xBF, 0, 1, 0, 0)); // mov64 r0, r1
        insns.push(BpfInsn::new(0x3F, 0, 2, 0, 0)); // udiv64 r0, r2
    }
    insns.push(BpfInsn::new(0x15, 3, 0, 1, 0)); // jeq r3, 0, +1
    insns.push(BpfInsn::new(0x87, 0, 0, 0, 0)); // neg64 r0
}

fn compile_fn_bpf(
    f: &IrFunction,
    flavor: BpfFlavor,
    insns: &mut Vec<BpfInsn>,
    call_patches: &mut Vec<BpfCallPatch>,
) -> Result<(), String> {
    let regalloc = crate::regalloc::allocate_registers(f, &[6, 7, 8, 9]);
    let saved_regs = regalloc.used_regs.len();
    let (slot_map, live_locals) = build_bpf_live_slot_map(f, &regalloc);
    let (spill_map, num_spills) = build_bpf_live_spill_map(f, &regalloc);

    // Frame layout growing downward from `r10` (negative i16 displacements `[r10 - off]`):
    // - saved callee regs `r6..r9`: `[r10 - 8 * (idx + 1)]`
    // - local slots `0..num_locals`: `[r10 - locals_base - 8 * slot]`
    // - SSA spill slots `0..num_spills`: `[r10 - spills_base - 8 * spill]`
    // - inline arrays & stack `~Arena`s: `[r10 - arena_top_off]` (base pointer = `r10 - region_bottom`)
    // - outgoing `>5` call overflow args: `[r10 - frame_bytes + 8 * k]`
    let frame_bytes = compute_bpf_fn_frame_bytes(f)?;
    if frame_bytes > 32760 {
        return Err(format!(
            "[E0414] BPF signed 16-bit frame offset exceeded in `{}` ({frame_bytes} B)",
            f.name
        ));
    }

    let saved_off = |i: usize| -> i16 { -(((i + 1) * 8) as i16) };
    let locals_base = saved_regs * 8;
    let slot_off =
        |s: u32| -> i16 { -((locals_base + (slot_map[s as usize] as usize + 1) * 8) as i16) };
    let spills_base = locals_base + live_locals * 8;
    let val_off =
        |v: ValueId| -> i16 { -((spills_base + (spill_map[v as usize] as usize + 1) * 8) as i16) };
    let mut cur_region_used = spills_base + num_spills * 8;

    let load_val = |insns: &mut Vec<BpfInsn>, rd: u8, v: ValueId| {
        if let Some(reg) = regalloc.reg_of(v) {
            if rd != reg {
                insns.push(BpfInsn::new(0xBF, rd, reg, 0, 0));
            }
        } else {
            let vop = f.ops[v as usize];
            match vop.opcode {
                OpCode::ConstInt => emit_li_bpf(insns, rd, f.int_pool[vop.a as usize]),
                OpCode::ConstBool => {
                    insns.push(BpfInsn::new(0xB7, rd, 0, 0, i32::from(vop.a != 0)));
                }
                _ => insns.push(BpfInsn::new(0x79, rd, 10, val_off(v), 0)),
            }
        }
    };
    let store_val = |insns: &mut Vec<BpfInsn>, rs: u8, v: ValueId| {
        if let Some(reg) = regalloc.reg_of(v) {
            if reg != rs {
                insns.push(BpfInsn::new(0xBF, reg, rs, 0, 0));
            }
        } else {
            insns.push(BpfInsn::new(0x7B, 10, rs, val_off(v), 0));
        }
    };

    // Prologue: save used callee-saved registers `r6..r9` before overwriting them with params
    for (idx, &reg) in regalloc.used_regs.iter().enumerate() {
        insns.push(BpfInsn::new(0x7B, 10, reg, saved_off(idx), 0));
    }

    // Bind incoming parameters (`r1..r5` if `<= 5` params; otherwise `r1..r4` + overflow pointer in `r5`)
    // Copy `r1..r5` into `r0`/spill/regalloc safely via temporary staging so regalloc assignments to r6..r9 don't clobber r1..r5.
    let n_params = f.params.len();
    if n_params > 5 {
        // Save overflow pointer `r5` into `r0`-staged loads first before any param touches registers
        for &vid in &f.blocks[0].insts {
            let op = f.ops[vid as usize];
            if op.opcode == OpCode::Param {
                let idx = op.a as usize;
                if idx < 4 {
                    store_val(insns, (1 + idx) as u8, vid);
                } else {
                    let ov_disp = ((idx - 4) * 8) as i16;
                    insns.push(BpfInsn::new(0x79, 0, 5, ov_disp, 0));
                    store_val(insns, 0, vid);
                }
            }
        }
    } else {
        for &vid in &f.blocks[0].insts {
            let op = f.ops[vid as usize];
            if op.opcode == OpCode::Param && (op.a as usize) < 5 {
                store_val(insns, (1 + op.a) as u8, vid);
            }
        }
    }

    let emit_epilogue = |insns: &mut Vec<BpfInsn>| {
        for (idx, &reg) in regalloc.used_regs.iter().enumerate() {
            insns.push(BpfInsn::new(0x79, reg, 10, saved_off(idx), 0));
        }
        insns.push(BpfInsn::new(0x95, 0, 0, 0, 0)); // exit
    };

    let mut bb_starts: BTreeMap<BlockId, usize> = BTreeMap::new();
    let mut br_patches: Vec<BpfBranchPatch> = Vec::new();

    for (bi, bb) in f.blocks.iter().enumerate() {
        let next_bb_id = f.blocks.get(bi + 1).map(|nb| nb.id);
        bb_starts.insert(bb.id, insns.len());

        for &vid in &bb.insts {
            let op = f.ops[vid as usize];
            match op.opcode {
                OpCode::Nop | OpCode::Param | OpCode::ConstStr => {}
                OpCode::ConstInt => {
                    if let Some(reg) = regalloc.reg_of(vid) {
                        emit_li_bpf(insns, reg, f.int_pool[op.a as usize]);
                    }
                }
                OpCode::ConstBool => {
                    if let Some(reg) = regalloc.reg_of(vid) {
                        insns.push(BpfInsn::new(0xB7, reg, 0, 0, i32::from(op.a != 0)));
                    }
                }
                OpCode::Move => {
                    if op.flags == 0 {
                        if let Some(sreg) = regalloc.slot_reg_of(op.a) {
                            load_val(insns, sreg, op.b);
                            store_val(insns, sreg, vid);
                        } else {
                            load_val(insns, 1, op.b);
                            insns.push(BpfInsn::new(0x7B, 10, 1, slot_off(op.a), 0));
                            store_val(insns, 1, vid);
                        }
                    } else if let Some(sreg) = regalloc.slot_reg_of(op.a) {
                        store_val(insns, sreg, vid);
                    } else {
                        insns.push(BpfInsn::new(0x79, 1, 10, slot_off(op.a), 0));
                        store_val(insns, 1, vid);
                    }
                }
                OpCode::Neg => {
                    load_val(insns, 1, op.a);
                    insns.push(BpfInsn::new(0x87, 1, 0, 0, 0)); // neg64 r1
                    store_val(insns, 1, vid);
                }
                OpCode::Not => {
                    load_val(insns, 1, op.a);
                    insns.push(BpfInsn::new(0xB7, 0, 0, 0, 1)); // r0 = 1
                    insns.push(BpfInsn::new(0x15, 1, 0, 1, 0)); // jeq r1, 0, +1
                    insns.push(BpfInsn::new(0xB7, 0, 0, 0, 0)); // r0 = 0
                    store_val(insns, 0, vid);
                }
                OpCode::Add | OpCode::Sub | OpCode::Mul => {
                    load_val(insns, 1, op.a);
                    load_val(insns, 2, op.b);
                    let alu_op = match op.opcode {
                        OpCode::Add => 0x0F,
                        OpCode::Sub => 0x1F,
                        _ => 0x2F,
                    };
                    insns.push(BpfInsn::new(alu_op, 1, 2, 0, 0));
                    store_val(insns, 1, vid);
                }
                OpCode::Div | OpCode::Rem => {
                    load_val(insns, 1, op.a);
                    load_val(insns, 2, op.b);
                    emit_signed_div_rem_bpf(insns, op.opcode == OpCode::Rem);
                    store_val(insns, 0, vid);
                }
                OpCode::And
                | OpCode::Or
                | OpCode::BitAnd
                | OpCode::BitOr
                | OpCode::BitXor
                | OpCode::Shl
                | OpCode::Shr => {
                    load_val(insns, 1, op.a);
                    load_val(insns, 2, op.b);
                    if matches!(op.opcode, OpCode::Shl | OpCode::Shr) {
                        insns.push(BpfInsn::new(0x57, 2, 0, 0, 63)); // and64 r2, 63
                    }
                    let alu_op = match op.opcode {
                        OpCode::And | OpCode::BitAnd => 0x5F,
                        OpCode::Or | OpCode::BitOr => 0x4F,
                        OpCode::BitXor => 0xAF,
                        OpCode::Shl => 0x6F,
                        _ => 0x7F, // logical RSH64_X
                    };
                    insns.push(BpfInsn::new(alu_op, 1, 2, 0, 0));
                    store_val(insns, 1, vid);
                }
                OpCode::Eq
                | OpCode::NotEq
                | OpCode::Lt
                | OpCode::LtEq
                | OpCode::Gt
                | OpCode::GtEq => {
                    load_val(insns, 1, op.a);
                    load_val(insns, 2, op.b);
                    let jmp_op = match op.opcode {
                        OpCode::Eq => 0x1D,    // jeq r1, r2
                        OpCode::NotEq => 0x5D, // jne r1, r2
                        OpCode::Lt => 0xCD,    // jslt r1, r2
                        OpCode::LtEq => 0xDD,  // jsle r1, r2
                        OpCode::Gt => 0x6D,    // jsgt r1, r2
                        _ => 0x7D,             // jsge r1, r2
                    };
                    insns.push(BpfInsn::new(0xB7, 0, 0, 0, 1)); // r0 = 1
                    insns.push(BpfInsn::new(jmp_op, 1, 2, 1, 0)); // if true skip clear
                    insns.push(BpfInsn::new(0xB7, 0, 0, 0, 0)); // r0 = 0
                    store_val(insns, 0, vid);
                }
                OpCode::ClaimWrap => {
                    load_val(insns, 1, op.a);
                    store_val(insns, 1, vid);
                }
                OpCode::VerifyOr => {
                    let v = &f.verifies[op.a as usize];
                    let mut all_args = Vec::with_capacity(1 + v.captures.len());
                    all_args.push(v.claim);
                    all_args.extend_from_slice(&v.captures);
                    emit_bpf_call_args(f, insns, &all_args, frame_bytes, &regalloc, &val_off);
                    let cslot = insns.len();
                    insns.push(BpfInsn::new(0x85, 0, 1, 0, 0));
                    call_patches.push(BpfCallPatch {
                        slot_idx: cslot,
                        target_fn: v.pred_fn.clone(),
                    });
                    load_val(insns, 1, v.claim);
                    load_val(insns, 2, v.fallback);
                    insns.push(BpfInsn::new(0x55, 0, 0, 1, 0)); // jne r0, 0, +1
                    insns.push(BpfInsn::new(0xBF, 1, 2, 0, 0)); // r1 = fallback
                    store_val(insns, 1, vid);
                }
                OpCode::ArrayLit => {
                    let elems = &f.arrays[op.a as usize];
                    let region_bytes = elems.len() * 8;
                    cur_region_used += region_bytes;
                    let base_disp = -(cur_region_used as i16);
                    for (i, &e) in elems.iter().enumerate() {
                        load_val(insns, 1, e);
                        insns.push(BpfInsn::new(0x7B, 10, 1, base_disp + (i * 8) as i16, 0));
                    }
                    insns.push(BpfInsn::new(0xBF, 1, 10, 0, 0));
                    insns.push(BpfInsn::new(0x07, 1, 0, 0, i32::from(base_disp)));
                    store_val(insns, 1, vid);
                }
                OpCode::ArrayGet => {
                    load_val(insns, 1, op.a); // base
                    load_val(insns, 2, op.b); // index
                    insns.push(BpfInsn::new(0x67, 2, 0, 0, 3)); // lsh64 r2, 3
                    insns.push(BpfInsn::new(0x0F, 1, 2, 0, 0)); // add64 r1, r2
                    insns.push(BpfInsn::new(0x79, 1, 1, 0, 0)); // ldxdw r1, [r1 + 0]
                    store_val(insns, 1, vid);
                }
                OpCode::Call | OpCode::EffectCall => {
                    let c = &f.calls[op.a as usize];
                    match c.callee.as_str() {
                        "arena_new" | "place_sram" | "place_dram" if c.args.len() == 1 => {
                            let cap_op = f.ops[c.args[0] as usize];
                            let cap = f.int_pool[cap_op.a as usize].max(0) as usize;
                            cur_region_used += (2 + cap) * 8;
                            let base_disp = -(cur_region_used as i16);
                            insns.push(BpfInsn::new(0xBF, 1, 10, 0, 0));
                            insns.push(BpfInsn::new(0x07, 1, 0, 0, i32::from(base_disp)));
                            insns.push(BpfInsn::new(0xB7, 2, 0, 0, 0));
                            insns.push(BpfInsn::new(0x7B, 1, 2, 0, 0)); // len = 0
                            load_val(insns, 2, c.args[0]);
                            insns.push(BpfInsn::new(0x7B, 1, 2, 8, 0)); // cap
                            store_val(insns, 1, vid);
                        }
                        "arena_push" | "place_push" if c.args.len() == 2 => {
                            load_val(insns, 1, c.args[0]); // ptr
                            load_val(insns, 2, c.args[1]); // val
                            insns.push(BpfInsn::new(0x79, 3, 1, 0, 0)); // idx = len
                            insns.push(BpfInsn::new(0xBF, 4, 3, 0, 0));
                            insns.push(BpfInsn::new(0x67, 4, 0, 0, 3)); // idx * 8
                            insns.push(BpfInsn::new(0x0F, 4, 1, 0, 0)); // ptr + idx * 8
                            insns.push(BpfInsn::new(0x7B, 4, 2, 16, 0)); // data[idx] = val
                            insns.push(BpfInsn::new(0xBF, 4, 3, 0, 0));
                            insns.push(BpfInsn::new(0x07, 4, 0, 0, 1)); // idx + 1
                            insns.push(BpfInsn::new(0x7B, 1, 4, 0, 0)); // len = idx + 1
                            store_val(insns, 3, vid);
                        }
                        "arena_get" | "place_get" if c.args.len() == 2 => {
                            load_val(insns, 1, c.args[0]);
                            load_val(insns, 2, c.args[1]);
                            insns.push(BpfInsn::new(0x67, 2, 0, 0, 3));
                            insns.push(BpfInsn::new(0x0F, 1, 2, 0, 0));
                            insns.push(BpfInsn::new(0x79, 1, 1, 16, 0));
                            store_val(insns, 1, vid);
                        }
                        "arena_set" | "place_set" if c.args.len() == 3 => {
                            load_val(insns, 1, c.args[0]);
                            load_val(insns, 2, c.args[1]);
                            load_val(insns, 3, c.args[2]);
                            insns.push(BpfInsn::new(0x67, 2, 0, 0, 3));
                            insns.push(BpfInsn::new(0x0F, 1, 2, 0, 0));
                            insns.push(BpfInsn::new(0x7B, 1, 3, 16, 0));
                        }
                        "arena_len" | "place_len" if c.args.len() == 1 => {
                            load_val(insns, 1, c.args[0]);
                            insns.push(BpfInsn::new(0x79, 1, 1, 0, 0));
                            store_val(insns, 1, vid);
                        }
                        "arena_cap" | "place_cap" if c.args.len() == 1 => {
                            load_val(insns, 1, c.args[0]);
                            insns.push(BpfInsn::new(0x79, 1, 1, 8, 0));
                            store_val(insns, 1, vid);
                        }
                        "arena_reset" | "place_reset" if c.args.len() == 1 => {
                            load_val(insns, 1, c.args[0]);
                            insns.push(BpfInsn::new(0xB7, 2, 0, 0, 0));
                            insns.push(BpfInsn::new(0x7B, 1, 2, 0, 0));
                        }
                        "arena_free" | "place_free" | "budget_close" if c.args.len() == 1 => {}
                        "budget_new" if c.args.len() == 1 => {
                            cur_region_used += 8;
                            let base_disp = -(cur_region_used as i16);
                            insns.push(BpfInsn::new(0xBF, 1, 10, 0, 0));
                            insns.push(BpfInsn::new(0x07, 1, 0, 0, i32::from(base_disp)));
                            load_val(insns, 2, c.args[0]);
                            insns.push(BpfInsn::new(0x7B, 1, 2, 0, 0));
                            store_val(insns, 1, vid);
                        }
                        "budget_remaining" if c.args.len() == 1 => {
                            load_val(insns, 1, c.args[0]);
                            insns.push(BpfInsn::new(0x79, 1, 1, 0, 0));
                            store_val(insns, 1, vid);
                        }
                        "budget_try_spend" if c.args.len() == 2 => {
                            load_val(insns, 1, c.args[0]); // ptr
                            load_val(insns, 2, c.args[1]); // cost
                            insns.push(BpfInsn::new(0x79, 3, 1, 0, 0)); // rem
                            insns.push(BpfInsn::new(0xB7, 0, 0, 0, 0)); // ok = 0
                            insns.push(BpfInsn::new(0xCD, 3, 2, 3, 0)); // jslt rem, cost, +3
                            insns.push(BpfInsn::new(0x1F, 3, 2, 0, 0)); // rem -= cost
                            insns.push(BpfInsn::new(0x7B, 1, 3, 0, 0)); // *ptr = rem
                            insns.push(BpfInsn::new(0xB7, 0, 0, 0, 1)); // ok = 1
                            store_val(insns, 0, vid);
                        }
                        "print_i64" | "sol_log_64" if c.args.len() == 1 => {
                            load_val(insns, 1, c.args[0]);
                            for r in 2..=5u8 {
                                insns.push(BpfInsn::new(0xB7, r, 0, 0, 0));
                            }
                            let sys_id = match flavor {
                                BpfFlavor::SolanaSbpf => SYSCALL_SOL_LOG_64,
                                BpfFlavor::LinuxEbpf => BPF_HELPER_TRACE_PRINTK,
                            };
                            insns.push(BpfInsn::new(0x85, 0, 0, 0, sys_id));
                        }
                        "print_str" if c.args.len() == 1 => {}
                        _ => {
                            emit_bpf_call_args(f, insns, &c.args, frame_bytes, &regalloc, &val_off);
                            let cslot = insns.len();
                            insns.push(BpfInsn::new(0x85, 0, 1, 0, 0));
                            call_patches.push(BpfCallPatch {
                                slot_idx: cslot,
                                target_fn: c.callee.clone(),
                            });
                            store_val(insns, 0, vid);
                        }
                    }
                }
                OpCode::Jump => {
                    if next_bb_id != Some(op.a) {
                        let jslot = insns.len();
                        insns.push(BpfInsn::new(0x05, 0, 0, 0, 0)); // ja
                        br_patches.push(BpfBranchPatch {
                            slot_idx: jslot,
                            target_bb: op.a,
                        });
                    }
                }
                OpCode::BranchIf => {
                    let br = &f.branches[op.a as usize];
                    load_val(insns, 1, br.cond);
                    // jne r1, 0, +1 (skip ja else_bb)
                    insns.push(BpfInsn::new(0x55, 1, 0, 1, 0));
                    let j_else = insns.len();
                    insns.push(BpfInsn::new(0x05, 0, 0, 0, 0)); // ja else_bb
                    br_patches.push(BpfBranchPatch {
                        slot_idx: j_else,
                        target_bb: br.else_bb,
                    });
                    if next_bb_id != Some(br.then_bb) {
                        let j_then = insns.len();
                        insns.push(BpfInsn::new(0x05, 0, 0, 0, 0)); // ja then_bb
                        br_patches.push(BpfBranchPatch {
                            slot_idx: j_then,
                            target_bb: br.then_bb,
                        });
                    }
                }
                OpCode::Ret => {
                    load_val(insns, 0, op.a);
                    emit_epilogue(insns);
                }
                OpCode::RetVoid => {
                    insns.push(BpfInsn::new(0xB7, 0, 0, 0, 0));
                    emit_epilogue(insns);
                }
                other => {
                    return Err(format!(
                        "BPF/sBPF backend does not support `{other:?}` in `{}`",
                        f.name
                    ));
                }
            }
        }
    }

    for bp in br_patches {
        let target_slot = bb_starts[&bp.target_bb];
        let rel = (target_slot as i64) - (bp.slot_idx as i64 + 1);
        if rel < i64::from(i16::MIN) || rel > i64::from(i16::MAX) {
            return Err(format!(
                "BPF 16-bit jump displacement overflow ({rel} slots) in `{}`",
                f.name
            ));
        }
        insns[bp.slot_idx].off = rel as i16;
    }

    Ok(())
}

fn emit_bpf_call_args(
    f: &IrFunction,
    insns: &mut Vec<BpfInsn>,
    args: &[ValueId],
    frame_bytes: usize,
    regalloc: &crate::regalloc::RegAllocPlan,
    val_off: &dyn Fn(ValueId) -> i16,
) {
    let load_arg = |insns: &mut Vec<BpfInsn>, rd: u8, v: ValueId| {
        if let Some(reg) = regalloc.reg_of(v) {
            if rd != reg {
                insns.push(BpfInsn::new(0xBF, rd, reg, 0, 0));
            }
        } else {
            let vop = f.ops[v as usize];
            match vop.opcode {
                OpCode::ConstInt => emit_li_bpf(insns, rd, f.int_pool[vop.a as usize]),
                OpCode::ConstBool => {
                    insns.push(BpfInsn::new(0xB7, rd, 0, 0, i32::from(vop.a != 0)));
                }
                _ => insns.push(BpfInsn::new(0x79, rd, 10, val_off(v), 0)),
            }
        }
    };
    if args.len() <= 5 {
        for (i, &avid) in args.iter().enumerate() {
            load_arg(insns, (1 + i) as u8, avid);
        }
    } else {
        let ov_base = -(frame_bytes as i16);
        for (k, &avid) in args[4..].iter().enumerate() {
            load_arg(insns, 0, avid);
            insns.push(BpfInsn::new(0x7B, 10, 0, ov_base + (k * 8) as i16, 0));
        }
        for (i, &avid) in args[..4].iter().enumerate() {
            load_arg(insns, (1 + i) as u8, avid);
        }
        insns.push(BpfInsn::new(0xBF, 5, 10, 0, 0));
        insns.push(BpfInsn::new(0x07, 5, 0, 0, i32::from(ov_base)));
    }
}

/// Packs sBPF instructions into a self-contained `ET_DYN` `ELF64` `.so` (`EM_SBPF = 0x0107`)
/// with `PT_LOAD`, `.text`, `.symtab`, `.strtab`, and `.shstrtab`.
fn pack_solana_sbpf_elf(text: &[u8], fn_slots: &BTreeMap<String, usize>) -> Vec<u8> {
    build_bpf_elf(text, fn_slots, 3, EM_SBPF, ".text")
}

/// Packs Linux kernel eBPF instructions into a relocatable `ET_REL` `ELF64` `.o` (`EM_BPF = 247`)
/// with `xdp` section, `.symtab`, `.strtab`, and `.shstrtab`.
fn pack_linux_ebpf_rel_elf(text: &[u8], fn_slots: &BTreeMap<String, usize>) -> Vec<u8> {
    build_bpf_elf(text, fn_slots, 1, EM_BPF, "xdp")
}

fn build_bpf_elf(
    text: &[u8],
    fn_slots: &BTreeMap<String, usize>,
    e_type: u16,
    e_machine: u16,
    text_sec_name: &str,
) -> Vec<u8> {
    let is_dyn = e_type == 3;
    let ehdr_size = 64usize;
    let phdr_size = if is_dyn { 56usize } else { 0usize };
    let text_off = (ehdr_size + phdr_size + 7) & !7;
    let text_vaddr: u64 = if is_dyn { text_off as u64 } else { 0 };

    // Build `.strtab` and `.symtab` (24 bytes per Elf64_Sym)
    let mut strtab = vec![0u8];
    let mut syms: Vec<(u32, u8, u16, u64)> = vec![(0, 0, 0, 0)]; // STN_UNDEF

    let mut ordered_syms: Vec<(&String, &usize)> = fn_slots.iter().collect();
    ordered_syms.sort_by_key(|&(_, &slot)| slot);

    for (name, &slot) in ordered_syms {
        if name.starts_with("__") {
            continue;
        }
        let name_off = strtab.len() as u32;
        strtab.extend_from_slice(name.as_bytes());
        strtab.push(0);
        // STB_GLOBAL (1 << 4) | STT_FUNC (2) = 0x12, section index = 1 (.text / xdp)
        let sym_val = text_vaddr + (slot * 8) as u64;
        syms.push((name_off, 0x12, 1, sym_val));
    }

    let mut symtab = Vec::with_capacity(syms.len() * 24);
    for (st_name, st_info, st_shndx, st_value) in syms {
        symtab.extend_from_slice(&st_name.to_le_bytes());
        symtab.push(st_info);
        symtab.push(0); // st_other
        symtab.extend_from_slice(&st_shndx.to_le_bytes());
        symtab.extend_from_slice(&st_value.to_le_bytes());
        symtab.extend_from_slice(&8u64.to_le_bytes()); // st_size
    }

    // Build `.shstrtab`: \0, <text_sec_name>\0, .symtab\0, .strtab\0, .shstrtab\0
    let mut shstrtab = vec![0u8];
    let sh_name_text = shstrtab.len() as u32;
    shstrtab.extend_from_slice(text_sec_name.as_bytes());
    shstrtab.push(0);
    let sh_name_symtab = shstrtab.len() as u32;
    shstrtab.extend_from_slice(b".symtab\0");
    let sh_name_strtab = shstrtab.len() as u32;
    shstrtab.extend_from_slice(b".strtab\0");
    let sh_name_shstrtab = shstrtab.len() as u32;
    shstrtab.extend_from_slice(b".shstrtab\0");

    let symtab_off = (text_off + text.len() + 7) & !7;
    let strtab_off = symtab_off + symtab.len();
    let shstrtab_off = strtab_off + strtab.len();
    let shdr_off = (shstrtab_off + shstrtab.len() + 7) & !7;
    let load_end = text_off + text.len();

    let mut elf = Vec::with_capacity(shdr_off + 5 * 64);
    elf.extend_from_slice(b"\x7FELF");
    elf.push(2); // ELFCLASS64
    elf.push(1); // ELFDATA2LSB
    elf.push(1); // EV_CURRENT
    elf.push(0); // ELFOSABI_NONE
    elf.extend_from_slice(&[0u8; 8]);
    elf.extend_from_slice(&e_type.to_le_bytes());
    elf.extend_from_slice(&e_machine.to_le_bytes());
    elf.extend_from_slice(&1u32.to_le_bytes());
    elf.extend_from_slice(&text_vaddr.to_le_bytes()); // e_entry -> entrypoint at slot 0
    elf.extend_from_slice(&(if is_dyn { ehdr_size as u64 } else { 0 }).to_le_bytes());
    elf.extend_from_slice(&(shdr_off as u64).to_le_bytes());
    elf.extend_from_slice(&0u32.to_le_bytes()); // e_flags
    elf.extend_from_slice(&(ehdr_size as u16).to_le_bytes());
    elf.extend_from_slice(&(phdr_size as u16).to_le_bytes());
    elf.extend_from_slice(&(if is_dyn { 1u16 } else { 0u16 }).to_le_bytes());
    elf.extend_from_slice(&64u16.to_le_bytes()); // e_shentsize
    elf.extend_from_slice(&5u16.to_le_bytes()); // e_shnum
    elf.extend_from_slice(&4u16.to_le_bytes()); // e_shstrndx

    if is_dyn {
        // PT_LOAD covering ELF header + .text
        elf.extend_from_slice(&1u32.to_le_bytes()); // PT_LOAD
        elf.extend_from_slice(&5u32.to_le_bytes()); // PF_R | PF_X
        elf.extend_from_slice(&0u64.to_le_bytes()); // p_offset
        elf.extend_from_slice(&0u64.to_le_bytes()); // p_vaddr
        elf.extend_from_slice(&0u64.to_le_bytes()); // p_paddr
        elf.extend_from_slice(&(load_end as u64).to_le_bytes());
        elf.extend_from_slice(&(load_end as u64).to_le_bytes());
        elf.extend_from_slice(&0x1000u64.to_le_bytes());
    }

    elf.resize(text_off, 0);
    elf.extend_from_slice(text);
    elf.resize(symtab_off, 0);
    elf.extend_from_slice(&symtab);
    elf.extend_from_slice(&strtab);
    elf.extend_from_slice(&shstrtab);
    elf.resize(shdr_off, 0);

    let push_shdr = |buf: &mut Vec<u8>,
                     name: u32,
                     shtype: u32,
                     flags: u64,
                     addr: u64,
                     offset: u64,
                     size: u64,
                     link: u32,
                     info: u32,
                     align: u64,
                     entsize: u64| {
        buf.extend_from_slice(&name.to_le_bytes());
        buf.extend_from_slice(&shtype.to_le_bytes());
        buf.extend_from_slice(&flags.to_le_bytes());
        buf.extend_from_slice(&addr.to_le_bytes());
        buf.extend_from_slice(&offset.to_le_bytes());
        buf.extend_from_slice(&size.to_le_bytes());
        buf.extend_from_slice(&link.to_le_bytes());
        buf.extend_from_slice(&info.to_le_bytes());
        buf.extend_from_slice(&align.to_le_bytes());
        buf.extend_from_slice(&entsize.to_le_bytes());
    };

    // [0] SHT_NULL
    push_shdr(&mut elf, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    // [1] .text / xdp (SHT_PROGBITS = 1, SHF_ALLOC | SHF_EXECINSTR = 6)
    push_shdr(
        &mut elf,
        sh_name_text,
        1,
        6,
        text_vaddr,
        text_off as u64,
        text.len() as u64,
        0,
        0,
        8,
        0,
    );
    // [2] .symtab (SHT_SYMTAB = 2, link = 3 (.strtab), info = 1 (first global sym))
    push_shdr(
        &mut elf,
        sh_name_symtab,
        2,
        0,
        0,
        symtab_off as u64,
        symtab.len() as u64,
        3,
        1,
        8,
        24,
    );
    // [3] .strtab (SHT_STRTAB = 3)
    push_shdr(
        &mut elf,
        sh_name_strtab,
        3,
        0,
        0,
        strtab_off as u64,
        strtab.len() as u64,
        0,
        0,
        1,
        0,
    );
    // [4] .shstrtab (SHT_STRTAB = 3)
    push_shdr(
        &mut elf,
        sh_name_shstrtab,
        3,
        0,
        0,
        shstrtab_off as u64,
        shstrtab.len() as u64,
        0,
        0,
        1,
        0,
    );

    elf
}

/// Extracts the `.text` / `xdp` BPF instruction slice from an `ELF64` `.so` or `.o`.
pub fn extract_bpf_text_from_elf(elf: &[u8]) -> Result<(u16, Vec<u8>), String> {
    if elf.len() < 64 || &elf[0..4] != b"\x7FELF" || elf[4] != 2 {
        return Err("invalid 64-bit ELF header for BPF/sBPF binary".to_string());
    }
    let e_machine = u16::from_le_bytes([elf[18], elf[19]]);
    let shoff = u64::from_le_bytes(elf[40..48].try_into().unwrap()) as usize;
    let shnum = u16::from_le_bytes([elf[60], elf[61]]) as usize;
    if shoff == 0 || shnum < 2 || shoff + shnum * 64 > elf.len() {
        return Err("missing ELF64 section table in BPF/sBPF binary".to_string());
    }
    // Section [1] is `.text` / `xdp` (`SHT_PROGBITS`)
    let s1 = &elf[shoff + 64..shoff + 128];
    let text_off = u64::from_le_bytes(s1[24..32].try_into().unwrap()) as usize;
    let text_len = u64::from_le_bytes(s1[32..40].try_into().unwrap()) as usize;
    if text_off + text_len > elf.len() || !text_len.is_multiple_of(8) || text_len == 0 {
        return Err("malformed `.text` section in BPF/sBPF ELF64".to_string());
    }
    Ok((e_machine, elf[text_off..text_off + text_len].to_vec()))
}

/// Disassembles up to `max_insns` 64-bit sBPF/eBPF instructions into readable assembly.
pub fn disassemble_bpf_elf(elf: &[u8], max_insns: usize) -> Result<String, String> {
    use std::fmt::Write;
    let (mach, text) = extract_bpf_text_from_elf(elf)?;
    let arch = if mach == EM_SBPF {
        "Solana sBPF (EM_SBPF)"
    } else {
        "Linux Kernel eBPF (EM_BPF)"
    };
    let n = text.len() / 8;
    let mut out = format!("; {arch} — {n} instructions ({} bytes .text)\n", text.len());
    let mut idx = 0usize;
    let mut shown = 0usize;
    while idx < n && shown < max_insns {
        let mut raw = [0u8; 8];
        raw.copy_from_slice(&text[idx * 8..(idx + 1) * 8]);
        let ins = BpfInsn::decode(raw);
        if ins.op == 0x18 && idx + 1 < n {
            let mut raw2 = [0u8; 8];
            raw2.copy_from_slice(&text[(idx + 1) * 8..(idx + 2) * 8]);
            let hi = BpfInsn::decode(raw2).imm as u32 as u64;
            let lo = ins.imm as u32 as u64;
            let full = ((hi << 32) | lo) as i64;
            let _ = writeln!(&mut out, "  {idx:04}: lddw   r{}, {full}", ins.dst);
            idx += 2;
            shown += 1;
            continue;
        }
        let line = match ins.op {
            0xB7 => format!("mov64  r{}, {}", ins.dst, ins.imm),
            0xBF => format!("mov64  r{}, r{}", ins.dst, ins.src),
            0x07 => format!("add64  r{}, {}", ins.dst, ins.imm),
            0x0F => format!("add64  r{}, r{}", ins.dst, ins.src),
            0x1F => format!("sub64  r{}, r{}", ins.dst, ins.src),
            0x2F => format!("mul64  r{}, r{}", ins.dst, ins.src),
            0x3F => format!("udiv64 r{}, r{}", ins.dst, ins.src),
            0x9F => format!("umod64 r{}, r{}", ins.dst, ins.src),
            0x4F => format!("or64   r{}, r{}", ins.dst, ins.src),
            0x57 => format!("and64  r{}, {}", ins.dst, ins.imm),
            0x5F => format!("and64  r{}, r{}", ins.dst, ins.src),
            0x67 => format!("lsh64  r{}, {}", ins.dst, ins.imm),
            0x6F => format!("lsh64  r{}, r{}", ins.dst, ins.src),
            0x7F => format!("rsh64  r{}, r{}", ins.dst, ins.src),
            0x87 => format!("neg64  r{}", ins.dst),
            0xA7 => format!("xor64  r{}, {}", ins.dst, ins.imm),
            0xAF => format!("xor64  r{}, r{}", ins.dst, ins.src),
            0x79 => format!("ldxdw  r{}, [r{:+} {:+}]", ins.dst, ins.src, ins.off),
            0x7B => format!("stxdw  [r{} {:+}], r{}", ins.dst, ins.off, ins.src),
            0x05 => format!("ja     {:+}", ins.off),
            0x15 => format!("jeq    r{}, {}, {:+}", ins.dst, ins.imm, ins.off),
            0x1D => format!("jeq    r{}, r{}, {:+}", ins.dst, ins.src, ins.off),
            0x55 => format!("jne    r{}, {}, {:+}", ins.dst, ins.imm, ins.off),
            0x5D => format!("jne    r{}, r{}, {:+}", ins.dst, ins.src, ins.off),
            0x6D => format!("jsgt   r{}, r{}, {:+}", ins.dst, ins.src, ins.off),
            0x75 => format!("jsge   r{}, {}, {:+}", ins.dst, ins.imm, ins.off),
            0x7D => format!("jsge   r{}, r{}, {:+}", ins.dst, ins.src, ins.off),
            0xCD => format!("jslt   r{}, r{}, {:+}", ins.dst, ins.src, ins.off),
            0xDD => format!("jsle   r{}, r{}, {:+}", ins.dst, ins.src, ins.off),
            0x85 if ins.src == 1 => format!(
                "call   pc{:+} (slot {})",
                ins.imm,
                (idx as i64) + 1 + (ins.imm as i64)
            ),
            0x85 => format!("syscall 0x{:08x}", ins.imm as u32),
            0x95 => "exit".to_string(),
            other => format!("op_0x{other:02x} r{}, r{}", ins.dst, ins.src),
        };
        let _ = writeln!(&mut out, "  {idx:04}: {line}");
        idx += 1;
        shown += 1;
    }
    if idx < n {
        let _ = writeln!(&mut out, "  ... ({} more instructions)", n - idx);
    }
    Ok(out)
}

/// Static BPF bytecode verifier ensuring register indices `0..=10`, read-only `r10` frame pointer,
/// valid instruction opcodes, and in-bounds branch/call targets before execution.
fn verify_bpf_bytecode(insns: &[BpfInsn]) -> Result<(), String> {
    let n = insns.len();
    let mut i = 0usize;
    while i < n {
        let ins = insns[i];
        if ins.dst > 10 || ins.src > 10 {
            return Err(format!(
                "BPF verifier rejected slot {i}: invalid register index (dst={}, src={})",
                ins.dst, ins.src
            ));
        }
        // `r10` is strictly read-only across all ALU / MOV / LDX / LDDW instructions (`STXDW [r10+off], rs` only reads `r10`!)
        let writes_dst = !matches!(
            ins.op,
            0x7B | 0x05
                | 0x15
                | 0x1D
                | 0x55
                | 0x5D
                | 0x6D
                | 0x75
                | 0x7D
                | 0xCD
                | 0xDD
                | 0x85
                | 0x95
        );
        if writes_dst && ins.dst == 10 {
            return Err(format!(
                "BPF verifier rejected slot {i}: illegal write to read-only frame pointer `r10`"
            ));
        }
        if ins.op == 0x18 {
            if i + 1 >= n || insns[i + 1].op != 0x00 {
                return Err(format!(
                    "BPF verifier rejected slot {i}: truncated 16-byte `LDDW` instruction"
                ));
            }
            i += 2;
            continue;
        }
        if matches!(
            ins.op,
            0x05 | 0x15 | 0x1D | 0x55 | 0x5D | 0x6D | 0x75 | 0x7D | 0xCD | 0xDD
        ) {
            let target = (i as i64) + 1 + i64::from(ins.off);
            if target < 0 || target >= (n as i64) {
                return Err(format!(
                    "BPF verifier rejected slot {i}: jump target {target} out of `.text` bounds `0..{n}`"
                ));
            }
        }
        if ins.op == 0x85 && ins.src == 1 {
            let target = (i as i64) + 1 + i64::from(ins.imm);
            if target < 0 || target >= (n as i64) {
                return Err(format!(
                    "BPF verifier rejected slot {i}: call target {target} out of `.text` bounds `0..{n}`"
                ));
            }
        }
        i += 1;
    }
    Ok(())
}

pub fn execute_solana_sbpf_elf(
    elf: &[u8],
    input: &[u8],
    cu_budget: u64,
) -> Result<SbpfExecResult, String> {
    let (mach, text) = extract_bpf_text_from_elf(elf)?;
    if mach != EM_SBPF {
        return Err(format!(
            "expected Solana `EM_SBPF` (0x0107), found ELF machine 0x{mach:04x}"
        ));
    }
    run_bpf_vm(&text, input, cu_budget, BpfFlavor::SolanaSbpf)
}

pub fn execute_linux_ebpf_obj(
    elf: &[u8],
    ctx_bytes: &[u8],
    max_insns: u64,
) -> Result<SbpfExecResult, String> {
    let (mach, text) = extract_bpf_text_from_elf(elf)?;
    if mach != EM_BPF {
        return Err(format!(
            "expected Linux `EM_BPF` (247), found ELF machine {mach}"
        ));
    }
    run_bpf_vm(&text, ctx_bytes, max_insns, BpfFlavor::LinuxEbpf)
}

fn run_bpf_vm(
    text: &[u8],
    input: &[u8],
    cu_budget: u64,
    flavor: BpfFlavor,
) -> Result<SbpfExecResult, String> {
    let _ = flavor;
    let n = text.len() / 8;
    let mut insns = Vec::with_capacity(n);
    for idx in 0..n {
        let mut b = [0u8; 8];
        b.copy_from_slice(&text[idx * 8..(idx + 1) * 8]);
        insns.push(BpfInsn::decode(b));
    }
    verify_bpf_bytecode(&insns)?;

    // Memory map:
    // - Stack region `STACK_BASE = 0x2_0000_0000`:
    //   * Solana sBPF: 64 isolated frames * 4,096 B (`262,144` B). Frame `d` has `r10 = STACK_BASE + (d + 1) * 4096`.
    //   * Linux eBPF: shared 512 B stack (`STACK_BASE..STACK_BASE + 512`), or per-subprog partitioned frames <= 512 B total.
    //     For subfunction calls without compiler-inserted `r10` shifts, BPF-to-BPF calls allocate disjoint 4 KB virtual slots
    //     while our static verifier already proved worst-case transitive frame sum <= 512 B!
    // - Input / Context region `INPUT_BASE = 0x4_0000_0000`: holds `input` bytes (`r1` at entrypoint).
    const STACK_BASE: u64 = 0x2_0000_0000;
    const FRAME_STRIDE: usize = SOLANA_MAX_FRAME_BYTES; // 4096 B per call depth level (max depth 64)
    const MAX_DEPTH: usize = 64;
    const INPUT_BASE: u64 = 0x4_0000_0000;

    let mut stack = vec![0u8; FRAME_STRIDE * MAX_DEPTH];
    let mut input_mem = vec![0u8; input.len().max(64)];
    input_mem[..input.len()].copy_from_slice(input);

    let mut regs = [0u64; 11];
    regs[1] = INPUT_BASE;
    regs[10] = STACK_BASE + (FRAME_STRIDE as u64);

    // Call stack stores `(return_pc, saved_r6..r9, caller_r10)`
    let mut call_stack: Vec<(usize, [u64; 4], u64)> = Vec::new();
    let mut pc = 0usize;
    let mut cus: u64 = 0;
    let mut max_frame_touched: usize = 0;
    let mut logs: Vec<String> = Vec::new();

    let read_u64 = |addr: u64,
                    stack: &[u8],
                    input_mem: &[u8],
                    depth: usize,
                    max_touched: &mut usize|
     -> Result<u64, String> {
        if addr >= STACK_BASE && addr + 8 <= STACK_BASE + (stack.len() as u64) {
            let off = (addr - STACK_BASE) as usize;
            let frame_bottom = depth * FRAME_STRIDE;
            let frame_top = (depth + 1) * FRAME_STRIDE;
            if off >= frame_bottom && off < frame_top {
                *max_touched = (*max_touched).max(frame_top - off);
            }
            Ok(u64::from_le_bytes(stack[off..off + 8].try_into().unwrap()))
        } else if addr >= INPUT_BASE && addr + 8 <= INPUT_BASE + (input_mem.len() as u64) {
            let off = (addr - INPUT_BASE) as usize;
            Ok(u64::from_le_bytes(
                input_mem[off..off + 8].try_into().unwrap(),
            ))
        } else {
            Err(format!(
                "BPF memory read fault at virtual address 0x{addr:x}"
            ))
        }
    };

    let write_u64 = |addr: u64,
                     val: u64,
                     stack: &mut [u8],
                     input_mem: &mut [u8],
                     depth: usize,
                     max_touched: &mut usize|
     -> Result<(), String> {
        if addr >= STACK_BASE && addr + 8 <= STACK_BASE + (stack.len() as u64) {
            let off = (addr - STACK_BASE) as usize;
            let frame_bottom = depth * FRAME_STRIDE;
            let frame_top = (depth + 1) * FRAME_STRIDE;
            if off + 8 > frame_top {
                return Err(format!(
                    "BPF stack frame boundary violation at 0x{addr:x} (above active frame top {frame_top})"
                ));
            }
            if off < frame_top && off >= frame_bottom {
                *max_touched = (*max_touched).max(frame_top - off);
            }
            stack[off..off + 8].copy_from_slice(&val.to_le_bytes());
            Ok(())
        } else if addr >= INPUT_BASE && addr + 8 <= INPUT_BASE + (input_mem.len() as u64) {
            let off = (addr - INPUT_BASE) as usize;
            input_mem[off..off + 8].copy_from_slice(&val.to_le_bytes());
            Ok(())
        } else {
            Err(format!(
                "BPF memory write fault at virtual address 0x{addr:x}"
            ))
        }
    };

    while pc < n {
        cus += 1;
        if cus > cu_budget {
            return Err(format!(
                "BPF Compute-Unit (CU) budget exhausted ({cus} > {cu_budget} CUs)"
            ));
        }
        let ins = insns[pc];
        let d = ins.dst as usize;
        let s = ins.src as usize;
        match ins.op {
            0x18 => {
                let lo = ins.imm as u32 as u64;
                let hi = insns[pc + 1].imm as u32 as u64;
                regs[d] = (hi << 32) | lo;
                pc += 2;
                continue;
            }
            0xB7 => regs[d] = (ins.imm as i64) as u64,
            0xBF => regs[d] = regs[s],
            0x07 => regs[d] = regs[d].wrapping_add((ins.imm as i64) as u64),
            0x0F => regs[d] = regs[d].wrapping_add(regs[s]),
            0x17 => regs[d] = regs[d].wrapping_sub((ins.imm as i64) as u64),
            0x1F => regs[d] = regs[d].wrapping_sub(regs[s]),
            0x27 => regs[d] = regs[d].wrapping_mul((ins.imm as i64) as u64),
            0x2F => regs[d] = regs[d].wrapping_mul(regs[s]),
            0x3F => {
                if regs[s] == 0 {
                    return Err("BPF division by zero trap".to_string());
                }
                regs[d] /= regs[s];
            }
            0x9F => {
                if regs[s] == 0 {
                    return Err("BPF modulo by zero trap".to_string());
                }
                regs[d] %= regs[s];
            }
            0x4F => regs[d] |= regs[s],
            0x57 => regs[d] &= (ins.imm as i64) as u64,
            0x5F => regs[d] &= regs[s],
            0x67 => regs[d] = regs[d].wrapping_shl((ins.imm as u32) & 63),
            0x6F => regs[d] = regs[d].wrapping_shl((regs[s] as u32) & 63),
            0x77 => regs[d] = regs[d].wrapping_shr((ins.imm as u32) & 63),
            0x7F => regs[d] = regs[d].wrapping_shr((regs[s] as u32) & 63),
            0x87 => regs[d] = (-(regs[d] as i64)) as u64,
            0xA7 => regs[d] ^= (ins.imm as i64) as u64,
            0xAF => regs[d] ^= regs[s],
            0x79 => {
                let addr = (regs[s] as i64).wrapping_add(i64::from(ins.off)) as u64;
                regs[d] = read_u64(
                    addr,
                    &stack,
                    &input_mem,
                    call_stack.len(),
                    &mut max_frame_touched,
                )?;
            }
            0x7B => {
                let addr = (regs[d] as i64).wrapping_add(i64::from(ins.off)) as u64;
                write_u64(
                    addr,
                    regs[s],
                    &mut stack,
                    &mut input_mem,
                    call_stack.len(),
                    &mut max_frame_touched,
                )?;
            }
            0x05 => {
                pc = ((pc as i64) + 1 + i64::from(ins.off)) as usize;
                continue;
            }
            0x15 => {
                if regs[d] == ((ins.imm as i64) as u64) {
                    pc = ((pc as i64) + 1 + i64::from(ins.off)) as usize;
                    continue;
                }
            }
            0x1D => {
                if regs[d] == regs[s] {
                    pc = ((pc as i64) + 1 + i64::from(ins.off)) as usize;
                    continue;
                }
            }
            0x55 => {
                if regs[d] != ((ins.imm as i64) as u64) {
                    pc = ((pc as i64) + 1 + i64::from(ins.off)) as usize;
                    continue;
                }
            }
            0x5D => {
                if regs[d] != regs[s] {
                    pc = ((pc as i64) + 1 + i64::from(ins.off)) as usize;
                    continue;
                }
            }
            0x6D => {
                if (regs[d] as i64) > (regs[s] as i64) {
                    pc = ((pc as i64) + 1 + i64::from(ins.off)) as usize;
                    continue;
                }
            }
            0x75 => {
                if (regs[d] as i64) >= i64::from(ins.imm) {
                    pc = ((pc as i64) + 1 + i64::from(ins.off)) as usize;
                    continue;
                }
            }
            0x7D => {
                if (regs[d] as i64) >= (regs[s] as i64) {
                    pc = ((pc as i64) + 1 + i64::from(ins.off)) as usize;
                    continue;
                }
            }
            0xCD => {
                if (regs[d] as i64) < (regs[s] as i64) {
                    pc = ((pc as i64) + 1 + i64::from(ins.off)) as usize;
                    continue;
                }
            }
            0xDD => {
                if (regs[d] as i64) <= (regs[s] as i64) {
                    pc = ((pc as i64) + 1 + i64::from(ins.off)) as usize;
                    continue;
                }
            }
            0x85 => {
                if ins.src == 1 {
                    let next_depth = call_stack.len() + 1;
                    if next_depth >= MAX_DEPTH {
                        return Err("BPF call depth exceeded 64 frames".to_string());
                    }
                    call_stack.push((pc + 1, [regs[6], regs[7], regs[8], regs[9]], regs[10]));
                    regs[10] = STACK_BASE + ((next_depth + 1) * FRAME_STRIDE) as u64;
                    pc = ((pc as i64) + 1 + i64::from(ins.imm)) as usize;
                    continue;
                } else {
                    cus += 100; // Solana syscall base cost = 100 CUs
                    if ins.imm == SYSCALL_SOL_LOG_64 || ins.imm == BPF_HELPER_TRACE_PRINTK {
                        logs.push(format!("{}", regs[1] as i64));
                    }
                    regs[0] = 0;
                }
            }
            0x95 => {
                if let Some((ret_pc, saved_callee, prev_r10)) = call_stack.pop() {
                    regs[6] = saved_callee[0];
                    regs[7] = saved_callee[1];
                    regs[8] = saved_callee[2];
                    regs[9] = saved_callee[3];
                    regs[10] = prev_r10;
                    pc = ret_pc;
                    continue;
                } else {
                    return Ok(SbpfExecResult {
                        return_code: regs[0] as i64,
                        compute_units: cus,
                        max_frame_bytes: max_frame_touched,
                        logs,
                    });
                }
            }
            other => {
                return Err(format!("unknown BPF opcode 0x{other:02x} at slot {pc}"));
            }
        }
        pc += 1;
    }

    Err("BPF execution fell off end of `.text` without `exit`".to_string())
}
