//! Zero-GC `ApsisIR` Virtual Machine, 2D Tensor Engine, `@crystallize` Runtime & `Timeline` Replay.

use crate::crystallize::CrystallizeTable;
use crate::ir::*;
use crate::quantum::QuantumSimulator;
use std::collections::{BTreeMap, VecDeque};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::thread;

#[derive(Debug, Clone, PartialEq)]
pub enum Val {
    Void,
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    Claim(Box<Val>),
    Record {
        tag: String,
        fields: BTreeMap<String, Val>,
    },
    Tensor {
        rows: usize,
        cols: usize,
        data: Vec<f64>,
    },
    /// 3D point or vector `[x, y, z]`
    Vec3([f64; 3]),
    /// Rigid-body SE(3) transformation `(R_3x3, t_3)`
    Pose {
        rot: [f64; 9],
        trans: [f64; 3],
    },
}

impl Val {
    pub fn as_i64(&self) -> i64 {
        match self {
            Val::Int(v) => *v,
            Val::Float(v) => *v as i64,
            Val::Bool(b) => i64::from(*b),
            _ => 0,
        }
    }

    pub fn as_f64(&self) -> f64 {
        match self {
            Val::Float(v) => *v,
            Val::Int(v) => *v as f64,
            Val::Bool(b) => f64::from(u8::from(*b)),
            _ => 0.0,
        }
    }

    pub fn as_bool(&self) -> bool {
        match self {
            Val::Bool(b) => *b,
            Val::Int(v) => *v != 0,
            Val::Float(v) => *v != 0.0,
            _ => false,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct TimelineEvent {
    pub effect: String,
    pub payload_bits: u64,
}

#[derive(Debug, Clone, Default)]
pub struct Timeline {
    pub events: Vec<TimelineEvent>,
    cursor: usize,
    pub replay_mode: bool,
    pub stdout_log: Vec<String>,
}

impl Timeline {
    pub fn new_live() -> Self {
        Self::default()
    }

    fn hash_chain_step(prev: &[u8; 32], idx: u64, effect: &str, payload_bits: u64) -> [u8; 32] {
        let nb = effect.as_bytes();
        let mut buf = Vec::with_capacity(32 + 8 + 2 + nb.len() + 8);
        buf.extend_from_slice(prev);
        buf.extend_from_slice(&idx.to_le_bytes());
        buf.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        buf.extend_from_slice(nb);
        buf.extend_from_slice(&payload_bits.to_le_bytes());
        apsis_core::sha256::sha256(&buf)
    }

    /// Computes the cryptographic SHA-256 hash-chain tip over all recorded events.
    pub fn chain_tip(&self) -> [u8; 32] {
        let mut tip = [0u8; 32];
        for (i, ev) in self.events.iter().enumerate() {
            tip = Self::hash_chain_step(&tip, i as u64, &ev.effect, ev.payload_bits);
        }
        tip
    }

    /// Returns the hex-encoded SHA-256 hash-chain tip of this flight recorder log.
    pub fn chain_tip_hex(&self) -> String {
        apsis_core::sha256::hex_encode(&self.chain_tip())
    }

    pub fn from_replay_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 8 {
            return Err("invalid .apsislog magic header".to_string());
        }
        if &bytes[0..8] == b"APSISLG2" {
            if bytes.len() < 12 + 32 {
                return Err("truncated hash-chained .apsislog".to_string());
            }
            let count = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
            let mut pos = 12;
            let mut events = Vec::with_capacity(count);
            let mut prev_hash = [0u8; 32];
            for idx in 0..count {
                if pos + 2 > bytes.len() {
                    return Err(format!("truncated .apsislog at event #{idx}"));
                }
                let name_len = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]) as usize;
                pos += 2;
                if pos + name_len + 8 + 32 > bytes.len() {
                    return Err(format!("truncated .apsislog payload at event #{idx}"));
                }
                let effect = String::from_utf8(bytes[pos..pos + name_len].to_vec())
                    .map_err(|_| format!("invalid UTF-8 effect tag at event #{idx}"))?;
                pos += name_len;
                let mut buf = [0u8; 8];
                buf.copy_from_slice(&bytes[pos..pos + 8]);
                let payload_bits = u64::from_le_bytes(buf);
                pos += 8;
                let expected = Self::hash_chain_step(&prev_hash, idx as u64, &effect, payload_bits);
                if bytes[pos..pos + 32] != expected {
                    return Err(format!(
                        "tampered .apsislog detected at event #{idx}: SHA-256 hash chain mismatch"
                    ));
                }
                pos += 32;
                prev_hash = expected;
                events.push(TimelineEvent {
                    effect,
                    payload_bits,
                });
            }
            if pos + 32 != bytes.len() || bytes[pos..pos + 32] != prev_hash {
                return Err(
                    "tampered or truncated .apsislog: trailing SHA-256 chain tip mismatch"
                        .to_string(),
                );
            }
            return Ok(Self {
                events,
                cursor: 0,
                replay_mode: true,
                stdout_log: Vec::new(),
            });
        }
        if &bytes[0..8] != b"APSISLOG" {
            return Err("invalid .apsislog magic header".to_string());
        }
        let mut pos = 8;
        let mut events = Vec::new();
        while pos < bytes.len() {
            if pos + 2 > bytes.len() {
                return Err("truncated .apsislog event length".to_string());
            }
            let name_len = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]) as usize;
            pos += 2;
            if pos + name_len + 8 > bytes.len() {
                return Err("truncated .apsislog event payload".to_string());
            }
            let effect = String::from_utf8(bytes[pos..pos + name_len].to_vec())
                .map_err(|_| "invalid UTF-8 effect tag in .apsislog")?;
            pos += name_len;
            let mut buf = [0u8; 8];
            buf.copy_from_slice(&bytes[pos..pos + 8]);
            pos += 8;
            events.push(TimelineEvent {
                effect,
                payload_bits: u64::from_le_bytes(buf),
            });
        }
        Ok(Self {
            events,
            cursor: 0,
            replay_mode: true,
            stdout_log: Vec::new(),
        })
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::from(&b"APSISLG2"[..]);
        out.extend_from_slice(&(self.events.len() as u32).to_le_bytes());
        let mut prev_hash = [0u8; 32];
        for (idx, ev) in self.events.iter().enumerate() {
            let nb = ev.effect.as_bytes();
            out.extend_from_slice(&(nb.len() as u16).to_le_bytes());
            out.extend_from_slice(nb);
            out.extend_from_slice(&ev.payload_bits.to_le_bytes());
            let entry_hash =
                Self::hash_chain_step(&prev_hash, idx as u64, &ev.effect, ev.payload_bits);
            out.extend_from_slice(&entry_hash);
            prev_hash = entry_hash;
        }
        out.extend_from_slice(&prev_hash);
        out
    }

    fn record_or_replay_f64(&mut self, effect: &str, live_fn: impl FnOnce() -> f64) -> f64 {
        if self.replay_mode {
            let bits = self
                .events
                .get(self.cursor)
                .map(|e| e.payload_bits)
                .unwrap_or(0);
            self.cursor += 1;
            f64::from_bits(bits)
        } else {
            let v = live_fn();
            self.events.push(TimelineEvent {
                effect: effect.to_string(),
                payload_bits: v.to_bits(),
            });
            v
        }
    }

    fn record_or_replay_i64(&mut self, effect: &str, live_fn: impl FnOnce() -> i64) -> i64 {
        if self.replay_mode {
            let bits = self
                .events
                .get(self.cursor)
                .map(|e| e.payload_bits)
                .unwrap_or(0);
            self.cursor += 1;
            bits as i64
        } else {
            let v = live_fn();
            self.events.push(TimelineEvent {
                effect: effect.to_string(),
                payload_bits: v as u64,
            });
            v
        }
    }
}

#[derive(Debug, Clone)]
struct RegionArena {
    cap: usize,
    len: usize,
    data: Vec<i64>,
}

#[derive(Debug, Clone)]
struct ActiveHandlerArm {
    op_name: String,
    handler_fn: String,
    captures: Vec<Val>,
}

#[derive(Debug)]
struct ChanQueue {
    cap: Option<usize>,
    closed: bool,
    buf: VecDeque<Val>,
}

type SharedChanEntry = Arc<(Mutex<ChanQueue>, Condvar)>;
type SharedChannels = Arc<Mutex<Vec<Option<SharedChanEntry>>>>;

/// Optional job-scoped services. Normal runs, tests and proof evaluation have no host.
pub trait JobHost {
    fn request(
        &mut self,
        op: &str,
        name: &str,
        data: &mut [i64],
        a: i64,
        b: i64,
    ) -> Result<i64, String>;
}

pub struct Vm<'a> {
    pub job: Option<&'a mut dyn JobHost>,
    module: &'a IrModule,
    pub timeline: Timeline,
    pub crystal: CrystallizeTable,
    pub qsim: QuantumSimulator,
    pub cli_args: Vec<String>,
    handler_stack: Vec<Vec<ActiveHandlerArm>>,
    arenas: Vec<Option<RegionArena>>,
    budgets: Vec<Option<i64>>,
    tasks: Vec<Option<thread::JoinHandle<Result<Val, String>>>>,
    channels: SharedChannels,
    step_counter: u64,
    /// Maximum number of executed IR instructions before the VM aborts (default 200M).
    pub step_limit: u64,
}

impl<'a> Vm<'a> {
    pub fn new(module: &'a IrModule, timeline: Timeline) -> Self {
        Self::with_channels(module, timeline, Arc::new(Mutex::new(Vec::new())))
    }

    pub fn set_cli_args(&mut self, args: Vec<String>) {
        self.cli_args = args;
    }

    fn with_channels(module: &'a IrModule, timeline: Timeline, channels: SharedChannels) -> Self {
        let mut crystal = CrystallizeTable::new();
        for f in &module.functions {
            if let Some(min_t) = f.crystallize_min_traces {
                crystal.register_fn(&f.name, min_t);
            }
        }
        Self {
            job: None,
            module,
            timeline,
            crystal,
            qsim: QuantumSimulator::new(),
            cli_args: Vec::new(),
            handler_stack: Vec::new(),
            arenas: Vec::new(),
            budgets: Vec::new(),
            tasks: Vec::new(),
            channels,
            step_counter: 0,
            step_limit: 200_000_000,
        }
    }

    pub fn call_fn(&mut self, name: &str, mut args: Vec<Val>) -> Result<(Val, Vec<Val>), String> {
        if let Some(e) = self.module.lowering_errors.first() {
            return Err(format!("cannot execute module: {e}"));
        }
        let Some(func) = self.module.find_fn(name) else {
            return Err(format!("undefined function `@{name}`"));
        };

        // Guarded `@crystallize` check for scalar-input functions:
        // If distilled AND input passes `< 1 us` conformal OOD bounds, skip `!Infer` effects!
        if func.crystallize_min_traces.is_some() {
            if let Some(first_x) = args.first().map(Val::as_f64) {
                if let Some(fast_y) = self.crystal.try_fast_path(name, first_x) {
                    return Ok((Val::Float(fast_y), args));
                }
            }
        }

        let mut regs = vec![Val::Void; func.ops.len()];
        let mut slots = vec![Val::Void; func.num_locals as usize];
        let mut cur_bb: BlockId = 0;
        let saved_handler_depth = self.handler_stack.len();

        loop {
            let bb = &func.blocks[cur_bb as usize];
            let mut jumped = false;

            for &vid in &bb.insts {
                self.step_counter += 1;
                if self.step_counter > self.step_limit {
                    return Err("VM execution step budget exceeded".to_string());
                }

                let op = func.ops[vid as usize];
                let val = match op.opcode {
                    OpCode::Nop => Val::Void,
                    OpCode::Param => args.get(op.a as usize).cloned().unwrap_or(Val::Int(0)),
                    OpCode::ConstInt => Val::Int(func.int_pool[op.a as usize]),
                    OpCode::ConstFloat => Val::Float(func.float_pool[op.a as usize]),
                    OpCode::ConstBool => Val::Bool(op.a != 0),
                    OpCode::ConstStr => Val::Str(func.str_pool[op.a as usize].clone()),
                    OpCode::Move => {
                        if op.flags == 0 {
                            let v = regs[op.b as usize].clone();
                            slots[op.a as usize] = v.clone();
                            v
                        } else {
                            slots[op.a as usize].clone()
                        }
                    }
                    OpCode::StructInit => {
                        let s = &func.structs[op.a as usize];
                        let mut fields = BTreeMap::new();
                        for (fname, fvid) in &s.fields {
                            fields.insert(fname.clone(), regs[*fvid as usize].clone());
                        }
                        Val::Record {
                            tag: s.tag.clone(),
                            fields,
                        }
                    }
                    OpCode::FieldGet => {
                        let fname = &func.str_pool[op.b as usize];
                        match &regs[op.a as usize] {
                            Val::Record { fields, .. } => {
                                fields.get(fname).cloned().unwrap_or(Val::Int(0))
                            }
                            _ => Val::Int(0),
                        }
                    }
                    OpCode::VariantTagEq => {
                        let expected = &func.str_pool[op.b as usize];
                        let matches_tag = match &regs[op.a as usize] {
                            Val::Record { tag, .. } => {
                                tag == expected
                                    || tag.rsplit('.').next() == expected.rsplit('.').next()
                            }
                            _ => false,
                        };
                        Val::Bool(matches_tag)
                    }
                    OpCode::ArrayLit => {
                        let ids = &func.arrays[op.a as usize];
                        let data: Vec<f64> =
                            ids.iter().map(|&id| regs[id as usize].as_f64()).collect();
                        let cols = data.len();
                        Val::Tensor {
                            rows: 1,
                            cols,
                            data,
                        }
                    }
                    OpCode::ArrayGet => {
                        let idx = regs[op.b as usize].as_i64().max(0) as usize;
                        let raw = match &regs[op.a as usize] {
                            Val::Tensor { data, .. } => data.get(idx).copied().unwrap_or(0.0),
                            Val::Vec3(v) => v.get(idx).copied().unwrap_or(0.0),
                            _ => 0.0,
                        };
                        if op.ty == IrType::I64 {
                            Val::Int(raw as i64)
                        } else {
                            Val::Float(raw)
                        }
                    }
                    OpCode::Neg => match &regs[op.a as usize] {
                        Val::Float(v) => Val::Float(-v),
                        _ if op.ty == IrType::F64 => Val::Float(-regs[op.a as usize].as_f64()),
                        _ => Val::Int(regs[op.a as usize].as_i64().wrapping_neg()),
                    },
                    OpCode::Not => Val::Bool(!regs[op.a as usize].as_bool()),
                    OpCode::Add => eval_num_bin(
                        op.ty,
                        &regs[op.a as usize],
                        &regs[op.b as usize],
                        i64::wrapping_add,
                        |a, b| a + b,
                    ),
                    OpCode::Sub => eval_num_bin(
                        op.ty,
                        &regs[op.a as usize],
                        &regs[op.b as usize],
                        i64::wrapping_sub,
                        |a, b| a - b,
                    ),
                    OpCode::Mul => match (&regs[op.a as usize], &regs[op.b as usize]) {
                        (Val::Pose { rot: r1, trans: t1 }, Val::Pose { rot: r2, trans: t2 }) => {
                            compose_se3(r1, t1, r2, t2)
                        }
                        (Val::Pose { rot, trans }, Val::Vec3(p)) => transform_se3(rot, trans, p),
                        (lhs, rhs) => {
                            eval_num_bin(op.ty, lhs, rhs, i64::wrapping_mul, |a, b| a * b)
                        }
                    },
                    OpCode::Div => eval_num_bin(
                        op.ty,
                        &regs[op.a as usize],
                        &regs[op.b as usize],
                        |a, b| a / b,
                        |a, b| a / b,
                    ),
                    OpCode::Rem => {
                        Val::Int(regs[op.a as usize].as_i64() % regs[op.b as usize].as_i64())
                    }
                    OpCode::Eq => eval_cmp(
                        &regs[op.a as usize],
                        &regs[op.b as usize],
                        |a, b| a == b,
                        |a, b| a == b,
                    ),
                    OpCode::NotEq => eval_cmp(
                        &regs[op.a as usize],
                        &regs[op.b as usize],
                        |a, b| a != b,
                        |a, b| a != b,
                    ),
                    OpCode::Lt => eval_cmp(
                        &regs[op.a as usize],
                        &regs[op.b as usize],
                        |a, b| a < b,
                        |a, b| a < b,
                    ),
                    OpCode::LtEq => eval_cmp(
                        &regs[op.a as usize],
                        &regs[op.b as usize],
                        |a, b| a <= b,
                        |a, b| a <= b,
                    ),
                    OpCode::Gt => eval_cmp(
                        &regs[op.a as usize],
                        &regs[op.b as usize],
                        |a, b| a > b,
                        |a, b| a > b,
                    ),
                    OpCode::GtEq => eval_cmp(
                        &regs[op.a as usize],
                        &regs[op.b as usize],
                        |a, b| a >= b,
                        |a, b| a >= b,
                    ),
                    OpCode::And => {
                        Val::Bool(regs[op.a as usize].as_bool() && regs[op.b as usize].as_bool())
                    }
                    OpCode::Or => {
                        Val::Bool(regs[op.a as usize].as_bool() || regs[op.b as usize].as_bool())
                    }
                    OpCode::BitAnd => Val::Int(
                        ((regs[op.a as usize].as_i64() as u64)
                            & (regs[op.b as usize].as_i64() as u64)) as i64,
                    ),
                    OpCode::BitOr => Val::Int(
                        ((regs[op.a as usize].as_i64() as u64)
                            | (regs[op.b as usize].as_i64() as u64)) as i64,
                    ),
                    OpCode::BitXor => Val::Int(
                        ((regs[op.a as usize].as_i64() as u64)
                            ^ (regs[op.b as usize].as_i64() as u64)) as i64,
                    ),
                    OpCode::Shl => Val::Int(
                        ((regs[op.a as usize].as_i64() as u64)
                            << ((regs[op.b as usize].as_i64() as u64) & 63))
                            as i64,
                    ),
                    OpCode::Shr => Val::Int(
                        ((regs[op.a as usize].as_i64() as u64)
                            >> ((regs[op.b as usize].as_i64() as u64) & 63))
                            as i64,
                    ),
                    OpCode::ClaimWrap => Val::Claim(Box::new(regs[op.a as usize].clone())),
                    OpCode::VerifyOr => {
                        let v = &func.verifies[op.a as usize];
                        let candidate = match &regs[v.claim as usize] {
                            Val::Claim(inner) => (**inner).clone(),
                            other => other.clone(),
                        };
                        let mut pred_args = Vec::with_capacity(1 + v.captures.len());
                        pred_args.push(candidate.clone());
                        for &cid in &v.captures {
                            pred_args.push(regs[cid as usize].clone());
                        }
                        let (ok, _) = self.call_fn(&v.pred_fn, pred_args)?;
                        let passes = ok.as_bool();
                        if passes {
                            candidate
                        } else {
                            regs[v.fallback as usize].clone()
                        }
                    }
                    OpCode::PushHandler => {
                        let h = &func.handlers[op.a as usize];
                        let frame: Vec<ActiveHandlerArm> = h
                            .arms
                            .iter()
                            .map(|arm| ActiveHandlerArm {
                                op_name: arm.op_name.clone(),
                                handler_fn: arm.handler_fn.clone(),
                                captures: arm
                                    .captures
                                    .iter()
                                    .map(|&cid| regs[cid as usize].clone())
                                    .collect(),
                            })
                            .collect();
                        self.handler_stack.push(frame);
                        Val::Void
                    }
                    OpCode::PopHandler => {
                        if self.handler_stack.len() > saved_handler_depth {
                            self.handler_stack.pop();
                        }
                        Val::Void
                    }
                    OpCode::Call | OpCode::EffectCall => {
                        let c = &func.calls[op.a as usize];
                        let mut call_args: Vec<Val> =
                            c.args.iter().map(|&id| regs[id as usize].clone()).collect();
                        if c.callee == "@test.assert" {
                            if !call_args[0].as_bool() {
                                let mut message = format!(
                                    "assertion failed in {} at {}:{}",
                                    func.name,
                                    call_args[1].as_i64(),
                                    call_args[2].as_i64()
                                );
                                // Show the values passed to the assertion helper. Avoid
                                // dumping buffers or other large application objects.
                                if func.name.starts_with("assert_") {
                                    for ((param, _, _), value) in func.params.iter().zip(&args) {
                                        let text = match value {
                                            Val::Int(n) => n.to_string(),
                                            Val::Float(n) => n.to_string(),
                                            Val::Bool(b) => b.to_string(),
                                            Val::Str(s) if s.len() <= 80 => format!("{s:?}"),
                                            _ => continue,
                                        };
                                        message.push_str(&format!(", {param}={text}"));
                                    }
                                }
                                return Err(message);
                            }
                            continue;
                        }
                        // Check dynamic algebraic effect handler stack (innermost first).
                        let matched = self.handler_stack.iter().enumerate().rev().find_map(
                            |(layer_idx, layer)| {
                                layer.iter().find(|arm| arm.op_name == c.callee).map(|arm| {
                                    (layer_idx, arm.handler_fn.clone(), arm.captures.clone())
                                })
                            },
                        );
                        if let Some((layer_idx, handler_fn, captures)) = matched {
                            let mut hargs = call_args;
                            hargs.extend(captures);
                            // Temporarily remove layers >= layer_idx so handler body runs
                            // in the enclosing handler context (preventing self-interception).
                            let popped: Vec<Vec<ActiveHandlerArm>> =
                                self.handler_stack.drain(layer_idx..).collect();
                            let hres = self.call_fn(&handler_fn, hargs);
                            self.handler_stack.extend(popped);
                            let (ret, _) = hres?;
                            ret
                        } else if let Some(builtin_res) =
                            self.exec_builtin(&c.callee, &mut call_args)?
                        {
                            for &(arg_idx, slot) in &c.inout_slots {
                                if let Some(uv) = call_args.get(arg_idx) {
                                    slots[slot as usize] = uv.clone();
                                }
                            }
                            builtin_res
                        } else {
                            let (ret, updated_args) = self.call_fn(&c.callee, call_args)?;
                            for &(arg_idx, slot) in &c.inout_slots {
                                if let Some(uv) = updated_args.get(arg_idx) {
                                    slots[slot as usize] = uv.clone();
                                }
                            }
                            ret
                        }
                    }
                    OpCode::Jump => {
                        cur_bb = op.a;
                        jumped = true;
                        break;
                    }
                    OpCode::BranchIf => {
                        let br = &func.branches[op.a as usize];
                        cur_bb = if regs[br.cond as usize].as_bool() {
                            br.then_bb
                        } else {
                            br.else_bb
                        };
                        jumped = true;
                        break;
                    }
                    OpCode::Ret => {
                        let ret_val = regs[op.a as usize].clone();
                        if func.crystallize_min_traces.is_some() {
                            if let Some(first_x) = args.first().map(Val::as_f64) {
                                self.crystal
                                    .record_verified_trace(name, first_x, ret_val.as_f64());
                            }
                        }
                        self.handler_stack.truncate(saved_handler_depth);
                        writeback_inout_params(func, &slots, &mut args);
                        return Ok((ret_val, args));
                    }
                    OpCode::RetVoid => {
                        self.handler_stack.truncate(saved_handler_depth);
                        writeback_inout_params(func, &slots, &mut args);
                        return Ok((Val::Void, args));
                    }
                };
                regs[vid as usize] = val;
            }

            if !jumped {
                self.handler_stack.truncate(saved_handler_depth);
                writeback_inout_params(func, &slots, &mut args);
                return Ok((Val::Void, args));
            }
        }
    }

    fn exec_builtin(&mut self, name: &str, args: &mut [Val]) -> Result<Option<Val>, String> {
        match name {
            "clamp" if args.len() == 3 => {
                let x = args[0].as_f64();
                let lo = args[1].as_f64();
                let hi = args[2].as_f64();
                Ok(Some(Val::Float(x.clamp(lo, hi))))
            }
            "abs" if args.len() == 1 => match args[0] {
                Val::Float(v) => Ok(Some(Val::Float(v.abs()))),
                _ => Ok(Some(Val::Int(args[0].as_i64().abs()))),
            },
            // 2D Tensor Primitives (`tensor_2d`, `matmul`, `elem_mul`, `mse_loss`, `grad_mse`, `apply_adamw`)
            "tensor_2d" if args.len() == 3 => {
                let rows = args[0].as_i64().max(1) as usize;
                let cols = args[1].as_i64().max(1) as usize;
                let base = args[2].as_f64();
                let mut data = Vec::with_capacity(rows * cols);
                for i in 0..(rows * cols) {
                    data.push(base + (i as f64) * 0.25);
                }
                Ok(Some(Val::Tensor { rows, cols, data }))
            }
            "matmul" if args.len() == 2 => {
                let (
                    Val::Tensor {
                        rows: m,
                        cols: k1,
                        data: a,
                    },
                    Val::Tensor {
                        rows: k2,
                        cols: n,
                        data: b,
                    },
                ) = (&args[0], &args[1])
                else {
                    return Err("`matmul` expects two 2D Tensor values".to_string());
                };
                if k1 != k2 {
                    return Err(format!(
                        "runtime `matmul` shape mismatch: {m}x{k1} vs {k2}x{n}"
                    ));
                }
                let mut out = vec![0.0; m * n];
                for r in 0..*m {
                    for c in 0..*n {
                        let mut acc = 0.0;
                        for kk in 0..*k1 {
                            acc += a[r * k1 + kk] * b[kk * n + c];
                        }
                        out[r * n + c] = acc;
                    }
                }
                Ok(Some(Val::Tensor {
                    rows: *m,
                    cols: *n,
                    data: out,
                }))
            }
            "elem_mul" if args.len() == 2 => {
                if let (
                    Val::Tensor {
                        rows,
                        cols,
                        data: a,
                    },
                    Val::Tensor { data: b, .. },
                ) = (&args[0], &args[1])
                {
                    let mut out = vec![0.0; a.len()];
                    for (i, &av) in a.iter().enumerate() {
                        out[i] = av * b[i % b.len().max(1)];
                    }
                    return Ok(Some(Val::Tensor {
                        rows: *rows,
                        cols: *cols,
                        data: out,
                    }));
                }
                Ok(None)
            }
            "transpose" if args.len() == 1 => {
                if let Val::Tensor { rows, cols, data } = &args[0] {
                    let mut out = vec![0.0; rows * cols];
                    for r in 0..*rows {
                        for c in 0..*cols {
                            out[c * rows + r] = data[r * cols + c];
                        }
                    }
                    return Ok(Some(Val::Tensor {
                        rows: *cols,
                        cols: *rows,
                        data: out,
                    }));
                }
                Ok(None)
            }
            "tensor_add" | "tensor_sub" if args.len() == 2 => {
                if let (
                    Val::Tensor {
                        rows,
                        cols,
                        data: a,
                    },
                    Val::Tensor { data: b, .. },
                ) = (&args[0], &args[1])
                {
                    let is_sub = name == "tensor_sub";
                    let out = a
                        .iter()
                        .enumerate()
                        .map(|(i, &av)| {
                            let bv = b[i % b.len().max(1)];
                            if is_sub {
                                av - bv
                            } else {
                                av + bv
                            }
                        })
                        .collect();
                    return Ok(Some(Val::Tensor {
                        rows: *rows,
                        cols: *cols,
                        data: out,
                    }));
                }
                Ok(None)
            }
            "tensor_scale" if args.len() == 2 => {
                if let Val::Tensor { rows, cols, data } = &args[0] {
                    let s = args[1].as_f64();
                    return Ok(Some(Val::Tensor {
                        rows: *rows,
                        cols: *cols,
                        data: data.iter().map(|&v| v * s).collect(),
                    }));
                }
                Ok(None)
            }
            "tensor_relu" | "tensor_gelu" | "tensor_silu" if args.len() == 1 => {
                if let Val::Tensor { rows, cols, data } = &args[0] {
                    let out = data
                        .iter()
                        .map(|&x| match name {
                            "tensor_relu" => x.max(0.0),
                            "tensor_silu" => x / (1.0 + (-x).exp()),
                            _ => {
                                // Exact tanh GELU approximation
                                let c = (2.0 / std::f64::consts::PI).sqrt();
                                0.5 * x * (1.0 + (c * (x + 0.044715 * x * x * x)).tanh())
                            }
                        })
                        .collect();
                    return Ok(Some(Val::Tensor {
                        rows: *rows,
                        cols: *cols,
                        data: out,
                    }));
                }
                Ok(None)
            }
            "tensor_softmax" if args.len() == 1 => {
                if let Val::Tensor { rows, cols, data } = &args[0] {
                    let mut out = vec![0.0; rows * cols];
                    for r in 0..*rows {
                        let row = &data[r * cols..(r + 1) * cols];
                        let max_v = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        let exps: Vec<f64> = row.iter().map(|&x| (x - max_v).exp()).collect();
                        let sum: f64 = exps.iter().sum::<f64>().max(1e-15);
                        for c in 0..*cols {
                            out[r * cols + c] = exps[c] / sum;
                        }
                    }
                    return Ok(Some(Val::Tensor {
                        rows: *rows,
                        cols: *cols,
                        data: out,
                    }));
                }
                Ok(None)
            }
            "tensor_rms_norm" if args.len() == 2 => {
                if let Val::Tensor { rows, cols, data } = &args[0] {
                    let eps = args[1].as_f64().max(1e-12);
                    let mut out = vec![0.0; rows * cols];
                    for r in 0..*rows {
                        let row = &data[r * cols..(r + 1) * cols];
                        let ms = row.iter().map(|&x| x * x).sum::<f64>() / (*cols).max(1) as f64;
                        let inv_rms = 1.0 / (ms + eps).sqrt();
                        for c in 0..*cols {
                            out[r * cols + c] = row[c] * inv_rms;
                        }
                    }
                    return Ok(Some(Val::Tensor {
                        rows: *rows,
                        cols: *cols,
                        data: out,
                    }));
                }
                Ok(None)
            }
            "flash_attention" if args.len() == 3 => {
                // Scaled dot-product attention: softmax((Q @ K^T) / sqrt(d_k)) @ V
                let (
                    Val::Tensor {
                        rows: sq,
                        cols: dk,
                        data: q,
                    },
                    Val::Tensor {
                        rows: sk,
                        cols: dk2,
                        data: k,
                    },
                    Val::Tensor {
                        rows: sv,
                        cols: dv,
                        data: v,
                    },
                ) = (&args[0], &args[1], &args[2])
                else {
                    return Err(
                        "`flash_attention` expects three 2D Tensor arguments (Q, K, V)".to_string(),
                    );
                };
                if dk != dk2 || sk != sv {
                    return Err(format!(
                        "`flash_attention` shape mismatch: Q[{sq},{dk}] K[{sk},{dk2}] V[{sv},{dv}]"
                    ));
                }
                let scale = 1.0 / (*dk as f64).sqrt();
                let mut out = vec![0.0; sq * dv];
                for i in 0..*sq {
                    let mut scores = vec![0.0; *sk];
                    let mut max_s = f64::NEG_INFINITY;
                    for j in 0..*sk {
                        let mut dot = 0.0;
                        for d in 0..*dk {
                            dot += q[i * dk + d] * k[j * dk + d];
                        }
                        let s = dot * scale;
                        scores[j] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut denom = 0.0;
                    for s in &mut scores {
                        *s = (*s - max_s).exp();
                        denom += *s;
                    }
                    for j in 0..*sk {
                        let w = scores[j] / denom.max(1e-15);
                        for d in 0..*dv {
                            out[i * dv + d] += w * v[j * dv + d];
                        }
                    }
                }
                Ok(Some(Val::Tensor {
                    rows: *sq,
                    cols: *dv,
                    data: out,
                }))
            }
            "mxfp4_quant_dequant" if args.len() == 1 => {
                // OCP MXFP4 (E2M1: {0, 0.5, 1, 1.5, 2, 3, 4, 6} with shared E8M0 power-of-2 block scale)
                const E2M1: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
                if let Val::Tensor { rows, cols, data } = &args[0] {
                    let mut out = vec![0.0; data.len()];
                    for chunk_start in (0..data.len()).step_by(32) {
                        let chunk_end = (chunk_start + 32).min(data.len());
                        let amax = data[chunk_start..chunk_end]
                            .iter()
                            .map(|x| x.abs())
                            .fold(0.0f64, f64::max);
                        let exp = if amax > 0.0 {
                            (amax / 6.0).log2().ceil()
                        } else {
                            0.0
                        };
                        let scale = 2.0f64.powf(exp);
                        for i in chunk_start..chunk_end {
                            let val = data[i];
                            let sign = if val < 0.0 { -1.0 } else { 1.0 };
                            let scaled = (val.abs() / scale).min(6.0);
                            let mut best = E2M1[0];
                            let mut best_err = (scaled - best).abs();
                            for &q in &E2M1[1..] {
                                let err = (scaled - q).abs();
                                if err < best_err {
                                    best = q;
                                    best_err = err;
                                }
                            }
                            out[i] = sign * best * scale;
                        }
                    }
                    return Ok(Some(Val::Tensor {
                        rows: *rows,
                        cols: *cols,
                        data: out,
                    }));
                }
                Ok(None)
            }
            "tensor_reduce_sum" | "tensor_reduce_mean" if args.len() == 1 => {
                if let Val::Tensor { data, .. } = &args[0] {
                    let sum: f64 = data.iter().sum();
                    let val = if name == "tensor_reduce_mean" {
                        sum / data.len().max(1) as f64
                    } else {
                        sum
                    };
                    return Ok(Some(Val::Float(val)));
                }
                Ok(None)
            }
            "tensor_get" if args.len() == 3 => {
                if let Val::Tensor { rows, cols, data } = &args[0] {
                    let r = (args[1].as_i64().max(0) as usize).min(rows.saturating_sub(1));
                    let c = (args[2].as_i64().max(0) as usize).min(cols.saturating_sub(1));
                    return Ok(Some(Val::Float(data[r * cols + c])));
                }
                Ok(None)
            }
            "mse_loss" if args.len() == 3 => {
                // MSE(X @ W, Y)
                let pred = self
                    .exec_builtin("matmul", &mut [args[1].clone(), args[0].clone()])?
                    .ok_or("matmul failed")?;
                if let (Val::Tensor { data: p, .. }, Val::Tensor { data: y, .. }) =
                    (&pred, &args[2])
                {
                    let n = p.len().max(1) as f64;
                    let sum_sq: f64 = p
                        .iter()
                        .zip(y.iter())
                        .map(|(pv, yv)| (pv - yv).powi(2))
                        .sum();
                    return Ok(Some(Val::Float(sum_sq / n)));
                }
                Ok(None)
            }
            "grad_mse" if args.len() == 3 => {
                // Exact analytical gradient d/dW [ mean((X @ W - Y)^2) ] = (2/N) * X^T @ (X @ W - Y)
                let pred = self
                    .exec_builtin("matmul", &mut [args[1].clone(), args[0].clone()])?
                    .ok_or("matmul failed")?;
                if let (
                    Val::Tensor {
                        rows: d,
                        cols: out_c,
                        ..
                    },
                    Val::Tensor {
                        rows: bsz,
                        cols: d2,
                        data: x,
                    },
                    Val::Tensor { data: p, .. },
                    Val::Tensor { data: y, .. },
                ) = (&args[0], &args[1], &pred, &args[2])
                {
                    let _ = d2;
                    let scale = 2.0 / (p.len().max(1) as f64);
                    let mut dw = vec![0.0; d * out_c];
                    for i in 0..*d {
                        for j in 0..*out_c {
                            let mut acc = 0.0;
                            for batch in 0..*bsz {
                                let err = p[batch * out_c + j] - y[batch * out_c + j];
                                acc += x[batch * d + i] * err;
                            }
                            dw[i * out_c + j] = scale * acc;
                        }
                    }
                    return Ok(Some(Val::Tensor {
                        rows: *d,
                        cols: *out_c,
                        data: dw,
                    }));
                }
                Ok(None)
            }
            "apply_adamw" if args.len() == 3 => {
                let lr = args[2].as_f64();
                if let (
                    Val::Tensor {
                        rows,
                        cols,
                        data: w_old,
                    },
                    Val::Tensor { data: dw, .. },
                ) = (&args[0], &args[1])
                {
                    let updated: Vec<f64> = w_old
                        .iter()
                        .zip(dw.iter())
                        .map(|(&wv, &gv)| wv * (1.0 - 1e-4 * lr) - lr * gv)
                        .collect();
                    args[0] = Val::Tensor {
                        rows: *rows,
                        cols: *cols,
                        data: updated,
                    };
                    return Ok(Some(Val::Void));
                }
                Ok(None)
            }
            "print_i64" if !args.is_empty() => {
                let line = format!("{}", args[0].as_i64());
                println!("{line}");
                self.timeline.stdout_log.push(line);
                Ok(Some(Val::Void))
            }
            "print_f64" if !args.is_empty() => {
                let line = format!("{:.4}", args[0].as_f64());
                println!("{line}");
                self.timeline.stdout_log.push(line);
                Ok(Some(Val::Void))
            }
            "print_str" if !args.is_empty() => {
                if let Val::Str(s) = &args[0] {
                    println!("{s}");
                    self.timeline.stdout_log.push(s.clone());
                }
                Ok(Some(Val::Void))
            }
            "tx_begin" => Ok(Some(Val::Int(1))),
            "tx_commit" => Ok(Some(Val::Int(1))),
            "tx_rollback" => Ok(Some(Val::Int(0))),
            "str_len" if !args.is_empty() => {
                let n = match &args[0] {
                    Val::Str(s) => s.len() as i64,
                    _ => 0,
                };
                Ok(Some(Val::Int(n)))
            }
            "str_byte_at" if args.len() >= 2 => {
                let b = match &args[0] {
                    Val::Str(s) => {
                        let raw = args[1].as_i64();
                        if raw < 0 {
                            0
                        } else {
                            s.as_bytes().get(raw as usize).copied().unwrap_or(0) as i64
                        }
                    }
                    _ => 0,
                };
                Ok(Some(Val::Int(b)))
            }
            "str_eq" if args.len() >= 2 => {
                let eq = match (&args[0], &args[1]) {
                    (Val::Str(a), Val::Str(b)) => a == b,
                    _ => false,
                };
                Ok(Some(Val::Bool(eq)))
            }
            "str_starts_with" if args.len() >= 2 => {
                let sw = match (&args[0], &args[1]) {
                    (Val::Str(a), Val::Str(b)) => a.starts_with(b.as_str()),
                    _ => false,
                };
                Ok(Some(Val::Bool(sw)))
            }
            "str_contains" if args.len() >= 2 => {
                let c = match (&args[0], &args[1]) {
                    (Val::Str(a), Val::Str(b)) => a.contains(b.as_str()),
                    _ => false,
                };
                Ok(Some(Val::Bool(c)))
            }
            "str_parse_i64" if !args.is_empty() => {
                let n = match &args[0] {
                    Val::Str(s) => s.trim().parse::<i64>().unwrap_or(0),
                    other => other.as_i64(),
                };
                Ok(Some(Val::Int(n)))
            }
            "job_io" => {
                let [Val::Str(op), Val::Str(resource), Val::Int(handle), Val::Int(a), Val::Int(b)] =
                    args
                else {
                    return Err("invalid job_io arguments".into());
                };
                let host = self
                    .job
                    .as_deref_mut()
                    .ok_or("this program requires apsis job")?;
                let arena = self
                    .arenas
                    .get_mut(*handle as usize)
                    .and_then(Option::as_mut)
                    .ok_or("invalid job buffer")?;
                Ok(Some(Val::Int(host.request(
                    op,
                    resource,
                    &mut arena.data[..arena.len],
                    *a,
                    *b,
                )?)))
            }
            "fs_write_str" if args.len() >= 2 => {
                let res = match (&args[0], &args[1]) {
                    (Val::Str(path), Val::Str(content)) => {
                        match std::fs::write(path, content.as_bytes()) {
                            Ok(()) => content.len() as i64,
                            Err(_) => -1,
                        }
                    }
                    _ => -1,
                };
                Ok(Some(Val::Int(res)))
            }
            "fs_read_len" if !args.is_empty() => {
                let res = match &args[0] {
                    Val::Str(path) => match std::fs::metadata(path) {
                        Ok(m) => m.len() as i64,
                        Err(_) => -1,
                    },
                    _ => -1,
                };
                Ok(Some(Val::Int(res)))
            }
            "fs_read_byte" if args.len() >= 2 => {
                let res = match &args[0] {
                    Val::Str(path) => {
                        let idx = args[1].as_i64();
                        if idx < 0 {
                            -1
                        } else {
                            match std::fs::read(path) {
                                Ok(bytes) => {
                                    bytes.get(idx as usize).map(|&b| b as i64).unwrap_or(-1)
                                }
                                Err(_) => -1,
                            }
                        }
                    }
                    _ => -1,
                };
                Ok(Some(Val::Int(res)))
            }
            "fs_exists" if !args.is_empty() => {
                let res = match &args[0] {
                    Val::Str(path) => i64::from(std::path::Path::new(path).exists()),
                    _ => 0,
                };
                Ok(Some(Val::Int(res)))
            }
            "fs_read_arena_u8" if args.len() >= 2 => {
                let path_opt = match &args[0] {
                    Val::Str(p) => Some(p.clone()),
                    _ => None,
                };
                let id = args[1].as_i64() as usize;
                let res =
                    if let (Some(path), Some(Some(arena))) = (path_opt, self.arenas.get_mut(id)) {
                        match std::fs::read(&path) {
                            Ok(bytes) => {
                                let take_n = bytes.len().min(arena.cap);
                                for (i, &b) in bytes[..take_n].iter().enumerate() {
                                    arena.data[i] = b as i64;
                                }
                                arena.len = take_n;
                                take_n as i64
                            }
                            Err(_) => -1,
                        }
                    } else {
                        -1
                    };
                Ok(Some(Val::Int(res)))
            }
            "fs_write_arena_u32" if args.len() >= 2 => {
                let id = args[1].as_i64() as usize;
                let res =
                    if let (Val::Str(path), Some(Some(arena))) = (&args[0], self.arenas.get(id)) {
                        let mut bytes = Vec::with_capacity(arena.len * 4);
                        for &w in &arena.data[..arena.len] {
                            bytes.extend_from_slice(&(w as u32).to_le_bytes());
                        }
                        match std::fs::write(path, &bytes) {
                            Ok(()) => bytes.len() as i64,
                            Err(_) => -1,
                        }
                    } else {
                        -1
                    };
                Ok(Some(Val::Int(res)))
            }
            "fs_write_arena_u8" if args.len() >= 2 => {
                let id = args[1].as_i64() as usize;
                let res =
                    if let (Val::Str(path), Some(Some(arena))) = (&args[0], self.arenas.get(id)) {
                        let bytes: Vec<u8> = arena.data[..arena.len]
                            .iter()
                            .map(|&w| (w & 0xFF) as u8)
                            .collect();
                        match std::fs::write(path, &bytes) {
                            Ok(()) => bytes.len() as i64,
                            Err(_) => -1,
                        }
                    } else {
                        -1
                    };
                Ok(Some(Val::Int(res)))
            }
            "fs_read_path_arena_u8" if args.len() >= 2 => {
                let path_id = args[0].as_i64() as usize;
                let dst_id = args[1].as_i64() as usize;
                let path_opt = self.arenas.get(path_id).and_then(|slot| {
                    let a = slot.as_ref()?;
                    let raw: Vec<u8> = a.data[..a.len].iter().map(|&w| (w & 0xFF) as u8).collect();
                    String::from_utf8(raw).ok()
                });
                let res = if let (Some(path), Some(Some(dst))) =
                    (path_opt, self.arenas.get_mut(dst_id))
                {
                    match std::fs::read(&path) {
                        Ok(bytes) => {
                            let take_n = bytes.len().min(dst.cap);
                            for (i, &b) in bytes[..take_n].iter().enumerate() {
                                dst.data[i] = b as i64;
                            }
                            dst.len = take_n;
                            take_n as i64
                        }
                        Err(_) => -1,
                    }
                } else {
                    -1
                };
                Ok(Some(Val::Int(res)))
            }
            "fs_write_path_arena_u8" if args.len() >= 2 => {
                let path_id = args[0].as_i64() as usize;
                let src_id = args[1].as_i64() as usize;
                let path_opt = self.arenas.get(path_id).and_then(|slot| {
                    let a = slot.as_ref()?;
                    let raw: Vec<u8> = a.data[..a.len].iter().map(|&w| (w & 0xFF) as u8).collect();
                    String::from_utf8(raw).ok()
                });
                let res = if let (Some(path), Some(Some(src))) = (path_opt, self.arenas.get(src_id))
                {
                    let bytes: Vec<u8> = src.data[..src.len]
                        .iter()
                        .map(|&w| (w & 0xFF) as u8)
                        .collect();
                    match std::fs::write(&path, &bytes) {
                        Ok(()) => bytes.len() as i64,
                        Err(_) => -1,
                    }
                } else {
                    -1
                };
                Ok(Some(Val::Int(res)))
            }
            "cli_argc" => Ok(Some(Val::Int(self.cli_args.len() as i64))),
            "cli_arg_arena_u8" if args.len() >= 2 => {
                let idx = args[0].as_i64();
                let dst_id = args[1].as_i64() as usize;
                let res = if idx >= 0
                    && (idx as usize) < self.cli_args.len()
                    && self.arenas.get(dst_id).and_then(Option::as_ref).is_some()
                {
                    let bytes = self.cli_args[idx as usize].as_bytes().to_vec();
                    let dst = self.arenas[dst_id].as_mut().unwrap();
                    let take_n = bytes.len().min(dst.cap);
                    for (i, &b) in bytes[..take_n].iter().enumerate() {
                        dst.data[i] = b as i64;
                    }
                    dst.len = take_n;
                    take_n as i64
                } else {
                    -1
                };
                Ok(Some(Val::Int(res)))
            }
            "clock_now_us" => {
                let ts = self.timeline.record_or_replay_i64("Clock", || {
                    std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_micros() as i64)
                        .unwrap_or(0)
                });
                Ok(Some(Val::Int(ts)))
            }
            "sensor_read_f64" => {
                let seed = args.first().map(Val::as_f64).unwrap_or(1.0);
                let reading = self
                    .timeline
                    .record_or_replay_f64("Sensor", || seed * 9.80665);
                Ok(Some(Val::Float(reading)))
            }
            "infer_f64" => {
                let hint = args.first().map(Val::as_f64).unwrap_or(0.0);
                let proposal = self.timeline.record_or_replay_f64("Infer", || hint * 0.85);
                Ok(Some(Val::Claim(Box::new(Val::Float(proposal)))))
            }
            "actuate_f64" if !args.is_empty() => {
                let v = args[0].as_f64();
                let line = format!("[!Actuator] command={v:.4}");
                self.timeline.stdout_log.push(line);
                Ok(Some(Val::Void))
            }
            // Quantum State-Vector Primitives (`std.quantum`)
            "alloc_zero_qubit" => Ok(Some(Val::Int(self.qsim.alloc_zero_qubit()))),
            "h_gate" if !args.is_empty() => {
                self.qsim.apply_h(args[0].as_i64().max(0) as usize);
                Ok(Some(Val::Void))
            }
            "x_gate" if !args.is_empty() => {
                self.qsim.apply_x(args[0].as_i64().max(0) as usize);
                Ok(Some(Val::Void))
            }
            "y_gate" if !args.is_empty() => {
                self.qsim.apply_y(args[0].as_i64().max(0) as usize);
                Ok(Some(Val::Void))
            }
            "z_gate" if !args.is_empty() => {
                self.qsim.apply_z(args[0].as_i64().max(0) as usize);
                Ok(Some(Val::Void))
            }
            "s_gate" if !args.is_empty() => {
                self.qsim.apply_s(args[0].as_i64().max(0) as usize);
                Ok(Some(Val::Void))
            }
            "t_gate" if !args.is_empty() => {
                self.qsim.apply_t(args[0].as_i64().max(0) as usize);
                Ok(Some(Val::Void))
            }
            "rx_gate" if args.len() == 2 => {
                self.qsim
                    .apply_rx(args[0].as_f64(), args[1].as_i64().max(0) as usize);
                Ok(Some(Val::Void))
            }
            "ry_gate" if args.len() == 2 => {
                self.qsim
                    .apply_ry(args[0].as_f64(), args[1].as_i64().max(0) as usize);
                Ok(Some(Val::Void))
            }
            "rz_gate" if args.len() == 2 => {
                self.qsim
                    .apply_rz(args[0].as_f64(), args[1].as_i64().max(0) as usize);
                Ok(Some(Val::Void))
            }
            "cnot_gate" if args.len() == 2 => {
                self.qsim.apply_cnot(
                    args[0].as_i64().max(0) as usize,
                    args[1].as_i64().max(0) as usize,
                );
                Ok(Some(Val::Void))
            }
            "cz_gate" if args.len() == 2 => {
                self.qsim.apply_cz(
                    args[0].as_i64().max(0) as usize,
                    args[1].as_i64().max(0) as usize,
                );
                Ok(Some(Val::Void))
            }
            "uncompute_zero_qubit" if !args.is_empty() => {
                self.qsim
                    .uncompute_zero_qubit(args[0].as_i64().max(0) as usize)?;
                Ok(Some(Val::Void))
            }
            "measure_z_expectation" if !args.is_empty() => {
                let exp_z = self
                    .qsim
                    .measure_z_expectation(args[0].as_i64().max(0) as usize);
                Ok(Some(Val::Claim(Box::new(Val::Float(exp_z)))))
            }
            "alloc_budget" => Ok(Some(Val::Int(1024))),
            "consume_budget" => Ok(Some(Val::Void)),
            // 3D Spatial SE(3) & Counterfactual World-Model Rollouts (`std.space` / `std.world`)
            "point3" | "vec3" if args.len() == 3 => Ok(Some(Val::Vec3([
                args[0].as_f64(),
                args[1].as_f64(),
                args[2].as_f64(),
            ]))),
            "vec3_x" if !args.is_empty() => match args[0] {
                Val::Vec3(v) => Ok(Some(Val::Float(v[0]))),
                _ => Ok(Some(Val::Float(0.0))),
            },
            "vec3_y" if !args.is_empty() => match args[0] {
                Val::Vec3(v) => Ok(Some(Val::Float(v[1]))),
                _ => Ok(Some(Val::Float(0.0))),
            },
            "vec3_z" if !args.is_empty() => match args[0] {
                Val::Vec3(v) => Ok(Some(Val::Float(v[2]))),
                _ => Ok(Some(Val::Float(0.0))),
            },
            "pose_translate" if args.len() == 3 => Ok(Some(Val::Pose {
                rot: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                trans: [args[0].as_f64(), args[1].as_f64(), args[2].as_f64()],
            })),
            "pose_rot_z" if args.len() == 4 => {
                let yaw = args[0].as_f64();
                let c = yaw.cos();
                let s = yaw.sin();
                Ok(Some(Val::Pose {
                    rot: [c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0],
                    trans: [args[1].as_f64(), args[2].as_f64(), args[3].as_f64()],
                }))
            }
            "simulate_best_thrust" if args.len() >= 4 => {
                // Counterfactual batch rollout over 16 vertical thrust accelerations (0..22.5 m/s^2)
                // across 40 steps x 10ms = 400ms horizon under gravity (-9.80665 m/s^2),
                // trapping any rollout that violates physical `DroneState` invariants:
                //   z >= 0.5_m, |vz| <= 30.0_m/s, battery >= 14.0_V
                let z0 = args[0].as_f64();
                let vz0 = args[1].as_f64();
                let batt0 = args[2].as_f64();
                let goal_z = args[3].as_f64();

                let mut best_thrust = 9.80665;
                let mut best_cost = f64::INFINITY;

                for k in 0..16 {
                    let thrust = (k as f64) * 1.5;
                    let mut z = z0;
                    let mut vz = vz0;
                    let mut batt = batt0;
                    let mut invariant_ok = true;

                    for _ in 0..40 {
                        let dt = 0.01;
                        let acc = thrust - 9.80665;
                        vz += acc * dt;
                        z += vz * dt;
                        batt -= thrust * 0.0005;
                        if z < 0.5 || vz.abs() > 30.0 || batt < 14.0 {
                            invariant_ok = false;
                            break;
                        }
                    }

                    if invariant_ok {
                        let cost = (z - goal_z).abs() + 0.1 * vz.abs();
                        if cost < best_cost {
                            best_cost = cost;
                            best_thrust = thrust;
                        }
                    }
                }
                Ok(Some(Val::Claim(Box::new(Val::Float(best_thrust)))))
            }
            "arena_new" | "place_sram" | "place_dram" | "secret_buf_new" if args.len() == 1 => {
                let cap = args[0].as_i64().max(0) as usize;
                let id = self.arenas.len() as i64;
                self.arenas.push(Some(RegionArena {
                    cap,
                    len: 0,
                    data: vec![0; cap],
                }));
                Ok(Some(Val::Int(id)))
            }
            "arena_push" | "place_push" | "secret_buf_push" if args.len() == 2 => {
                let id = args[0].as_i64() as usize;
                let val = args[1].as_i64();
                let arena = self
                    .arenas
                    .get_mut(id)
                    .and_then(|s| s.as_mut())
                    .ok_or_else(|| format!("use of freed or invalid Arena/Place handle {id}"))?;
                if arena.len >= arena.cap {
                    return Err(format!(
                        "Arena/Place capacity exceeded (cap = {}, cannot push without heap growth)",
                        arena.cap
                    ));
                }
                let idx = arena.len;
                arena.data[idx] = val;
                arena.len += 1;
                Ok(Some(Val::Int(idx as i64)))
            }
            "arena_get" | "place_get" | "secret_buf_get" if args.len() == 2 => {
                let id = args[0].as_i64() as usize;
                let idx = args[1].as_i64();
                let arena = self
                    .arenas
                    .get(id)
                    .and_then(|s| s.as_ref())
                    .ok_or_else(|| format!("use of freed or invalid Arena/Place handle {id}"))?;
                if idx < 0 || (idx as usize) >= arena.len {
                    return Err(format!(
                        "Arena/Place index {idx} out of bounds (len = {})",
                        arena.len
                    ));
                }
                Ok(Some(Val::Int(arena.data[idx as usize])))
            }
            "arena_set" | "place_set" if args.len() == 3 => {
                let id = args[0].as_i64() as usize;
                let idx = args[1].as_i64();
                let val = args[2].as_i64();
                let arena = self
                    .arenas
                    .get_mut(id)
                    .and_then(|s| s.as_mut())
                    .ok_or_else(|| format!("use of freed or invalid Arena/Place handle {id}"))?;
                if idx < 0 || (idx as usize) >= arena.len {
                    return Err(format!(
                        "Arena/Place index {idx} out of bounds (len = {})",
                        arena.len
                    ));
                }
                arena.data[idx as usize] = val;
                Ok(Some(Val::Void))
            }
            "arena_len" | "place_len" | "secret_buf_len" if args.len() == 1 => {
                let id = args[0].as_i64() as usize;
                let arena = self
                    .arenas
                    .get(id)
                    .and_then(|s| s.as_ref())
                    .ok_or_else(|| format!("use of freed or invalid Arena/Place handle {id}"))?;
                Ok(Some(Val::Int(arena.len as i64)))
            }
            "arena_cap" | "place_cap" if args.len() == 1 => {
                let id = args[0].as_i64() as usize;
                let arena = self
                    .arenas
                    .get(id)
                    .and_then(|s| s.as_ref())
                    .ok_or_else(|| format!("use of freed or invalid Arena/Place handle {id}"))?;
                Ok(Some(Val::Int(arena.cap as i64)))
            }
            "arena_reset" | "place_reset" if args.len() == 1 => {
                let id = args[0].as_i64() as usize;
                let arena = self
                    .arenas
                    .get_mut(id)
                    .and_then(|s| s.as_mut())
                    .ok_or_else(|| format!("use of freed or invalid Arena/Place handle {id}"))?;
                arena.len = 0;
                Ok(Some(Val::Void))
            }
            "place_dma_copy" if args.len() == 2 => {
                let dst_id = args[0].as_i64() as usize;
                let src_id = args[1].as_i64() as usize;
                let src_snapshot: Vec<i64> = {
                    let src = self
                        .arenas
                        .get(src_id)
                        .and_then(|s| s.as_ref())
                        .ok_or_else(|| format!("invalid DMA source Place {src_id}"))?;
                    src.data[..src.len].to_vec()
                };
                let dst = self
                    .arenas
                    .get_mut(dst_id)
                    .and_then(|s| s.as_mut())
                    .ok_or_else(|| format!("invalid DMA destination Place {dst_id}"))?;
                let count = src_snapshot.len().min(dst.cap);
                dst.data[..count].copy_from_slice(&src_snapshot[..count]);
                dst.len = count;
                Ok(Some(Val::Int(count as i64)))
            }
            "secret_buf_zeroize" if args.len() == 1 => {
                let id = args[0].as_i64() as usize;
                let slot = self
                    .arenas
                    .get_mut(id)
                    .ok_or_else(|| format!("invalid SecretBuf handle {id}"))?;
                let Some(buf) = slot.as_mut() else {
                    return Err(format!("double zeroize of SecretBuf handle {id}"));
                };
                for word in &mut buf.data {
                    // Volatile zeroize so secret material does not linger in memory
                    unsafe { std::ptr::write_volatile(word, 0) };
                }
                buf.len = 0;
                *slot = None;
                Ok(Some(Val::Void))
            }
            "arena_free" | "place_free" if args.len() == 1 => {
                let id = args[0].as_i64() as usize;
                let slot = self
                    .arenas
                    .get_mut(id)
                    .ok_or_else(|| format!("invalid Arena/Place handle {id}"))?;
                if slot.is_none() {
                    return Err(format!("double free of Arena/Place handle {id}"));
                }
                *slot = None;
                Ok(Some(Val::Void))
            }
            "task_spawn" if !args.is_empty() => {
                let callee = match &args[0] {
                    Val::Str(s) => s.clone(),
                    _ => return Err("`task_spawn` first argument must be a function name".into()),
                };
                let task_args: Vec<Val> = args[1..].to_vec();
                let mod_clone = self.module.clone();
                let ch_clone = Arc::clone(&self.channels);
                let handle = thread::spawn(move || {
                    let mut child = Vm::with_channels(&mod_clone, Timeline::new_live(), ch_clone);
                    let (v, _) = child.call_fn(&callee, task_args)?;
                    Ok(v)
                });
                let id = self.tasks.len() as i64;
                self.tasks.push(Some(handle));
                Ok(Some(Val::Int(id)))
            }
            "task_join" if args.len() == 1 => {
                let id = args[0].as_i64() as usize;
                let slot = self
                    .tasks
                    .get_mut(id)
                    .ok_or_else(|| format!("invalid Task handle {id}"))?;
                let handle = slot
                    .take()
                    .ok_or_else(|| format!("Task handle {id} was already joined"))?;
                let res = handle
                    .join()
                    .map_err(|_| format!("spawned task {id} panicked"))??;
                Ok(Some(res))
            }
            "task_par_sum" if args.len() == 3 => {
                let callee = match &args[0] {
                    Val::Str(s) => s.clone(),
                    _ => {
                        return Err(
                            "`task_par_sum` first argument must be a pure function name".into()
                        )
                    }
                };
                let start = args[1].as_i64();
                let end = args[2].as_i64();
                if end <= start {
                    return Ok(Some(Val::Int(0)));
                }
                let total = (end - start) as usize;
                let workers = total.clamp(1, 4);
                let chunk = total.div_ceil(workers);
                let module_ref = self.module;
                let mut total_sum: i64 = 0;
                thread::scope(|s| -> Result<(), String> {
                    let mut handles = Vec::with_capacity(workers);
                    for w in 0..workers {
                        let lo = start + (w * chunk) as i64;
                        let hi = (lo + chunk as i64).min(end);
                        if lo >= hi {
                            continue;
                        }
                        let cname = callee.as_str();
                        handles.push(s.spawn(move || -> Result<i64, String> {
                            let mut sub_vm = Vm::new(module_ref, Timeline::new_live());
                            let mut acc: i64 = 0;
                            for i in lo..hi {
                                let (v, _) = sub_vm.call_fn(cname, vec![Val::Int(i)])?;
                                acc += v.as_i64();
                            }
                            Ok(acc)
                        }));
                    }
                    for h in handles {
                        let part = h
                            .join()
                            .map_err(|_| "parallel worker thread panicked".to_string())??;
                        total_sum += part;
                    }
                    Ok(())
                })?;
                Ok(Some(Val::Int(total_sum)))
            }
            "task_cancel" if args.len() == 1 => {
                let tid = args[0].as_i64() as usize;
                let slot = self
                    .tasks
                    .get_mut(tid)
                    .ok_or_else(|| format!("invalid Task handle {tid}"))?;
                let Some(handle) = slot.take() else {
                    return Err(format!("Task handle {tid} already joined or cancelled"));
                };
                // Structured cancellation: join cleanly so no detached OS thread leaks
                let _ = handle.join();
                Ok(Some(Val::Void))
            }
            "task_yield" if args.is_empty() => {
                thread::yield_now();
                Ok(Some(Val::Void))
            }
            "task_race" if args.len() == 4 => {
                let fn1 = match &args[0] {
                    Val::Str(s) => s.clone(),
                    _ => return Err("`task_race` arg 0 must be a function name".into()),
                };
                let arg1 = args[1].clone();
                let fn2 = match &args[2] {
                    Val::Str(s) => s.clone(),
                    _ => return Err("`task_race` arg 2 must be a function name".into()),
                };
                let arg2 = args[3].clone();
                let mod_ref = self.module;
                let chans = Arc::clone(&self.channels);
                let (tx, rx) = mpsc::channel::<Result<Val, String>>();
                thread::scope(|s| {
                    let tx1 = tx.clone();
                    let ch1 = Arc::clone(&chans);
                    s.spawn(move || {
                        let mut child = Vm::with_channels(mod_ref, Timeline::new_live(), ch1);
                        let _ = tx1.send(child.call_fn(&fn1, vec![arg1]).map(|(v, _)| v));
                    });
                    let tx2 = tx;
                    let ch2 = Arc::clone(&chans);
                    s.spawn(move || {
                        let mut child = Vm::with_channels(mod_ref, Timeline::new_live(), ch2);
                        let _ = tx2.send(child.call_fn(&fn2, vec![arg2]).map(|(v, _)| v));
                    });
                    rx.recv()
                        .map_err(|_| "task_race workers failed".to_string())?
                })
                .map(Some)
            }
            "chan_new" if args.is_empty() => {
                let entry = Arc::new((
                    Mutex::new(ChanQueue {
                        cap: None,
                        closed: false,
                        buf: VecDeque::new(),
                    }),
                    Condvar::new(),
                ));
                let mut guard = self.channels.lock().map_err(|_| "channel lock poisoned")?;
                let id = guard.len() as i64;
                guard.push(Some(entry));
                Ok(Some(Val::Int(id)))
            }
            "chan_bounded" if args.len() == 1 => {
                let cap = args[0].as_i64().max(1) as usize;
                let entry = Arc::new((
                    Mutex::new(ChanQueue {
                        cap: Some(cap),
                        closed: false,
                        buf: VecDeque::with_capacity(cap),
                    }),
                    Condvar::new(),
                ));
                let mut guard = self.channels.lock().map_err(|_| "channel lock poisoned")?;
                let id = guard.len() as i64;
                guard.push(Some(entry));
                Ok(Some(Val::Int(id)))
            }
            "chan_send" if args.len() == 2 => {
                let id = args[0].as_i64() as usize;
                let val = args[1].clone();
                let entry = {
                    let guard = self.channels.lock().map_err(|_| "channel lock poisoned")?;
                    guard
                        .get(id)
                        .and_then(|s| s.as_ref())
                        .cloned()
                        .ok_or_else(|| format!("send on closed or invalid Chan {id}"))?
                };
                let (lock, cv) = &*entry;
                let mut q = lock.lock().map_err(|_| "channel lock poisoned")?;
                while !q.closed && q.cap.is_some_and(|c| q.buf.len() >= c) {
                    q = cv.wait(q).map_err(|_| "channel wait poisoned")?;
                }
                if q.closed {
                    return Err(format!("send on closed Chan {id}"));
                }
                q.buf.push_back(val);
                cv.notify_all();
                Ok(Some(Val::Void))
            }
            "chan_try_send" if args.len() == 2 => {
                let id = args[0].as_i64() as usize;
                let val = args[1].clone();
                let entry = {
                    let guard = self.channels.lock().map_err(|_| "channel lock poisoned")?;
                    guard
                        .get(id)
                        .and_then(|s| s.as_ref())
                        .cloned()
                        .ok_or_else(|| format!("try_send on closed or invalid Chan {id}"))?
                };
                let (lock, cv) = &*entry;
                let mut q = lock.lock().map_err(|_| "channel lock poisoned")?;
                if q.closed || q.cap.is_some_and(|c| q.buf.len() >= c) {
                    return Ok(Some(Val::Bool(false)));
                }
                q.buf.push_back(val);
                cv.notify_all();
                Ok(Some(Val::Bool(true)))
            }
            "chan_recv" if args.len() == 1 => {
                let id = args[0].as_i64() as usize;
                let entry = {
                    let guard = self.channels.lock().map_err(|_| "channel lock poisoned")?;
                    guard
                        .get(id)
                        .and_then(|s| s.as_ref())
                        .cloned()
                        .ok_or_else(|| format!("recv on closed or invalid Chan {id}"))?
                };
                let (lock, cv) = &*entry;
                let mut q = lock.lock().map_err(|_| "channel lock poisoned")?;
                while q.buf.is_empty() && !q.closed {
                    q = cv.wait(q).map_err(|_| "channel wait poisoned")?;
                }
                let val = q
                    .buf
                    .pop_front()
                    .ok_or_else(|| format!("channel {id} closed before recv"))?;
                cv.notify_all();
                Ok(Some(val))
            }
            "chan_len" if args.len() == 1 => {
                let id = args[0].as_i64() as usize;
                let entry = {
                    let guard = self.channels.lock().map_err(|_| "channel lock poisoned")?;
                    guard
                        .get(id)
                        .and_then(|s| s.as_ref())
                        .cloned()
                        .ok_or_else(|| format!("len on closed or invalid Chan {id}"))?
                };
                let q = entry.0.lock().map_err(|_| "channel lock poisoned")?;
                Ok(Some(Val::Int(q.buf.len() as i64)))
            }
            "chan_select2" if args.len() == 2 => {
                let id1 = args[0].as_i64() as usize;
                let id2 = args[1].as_i64() as usize;
                let (e1, e2) = {
                    let guard = self.channels.lock().map_err(|_| "channel lock poisoned")?;
                    let a = guard
                        .get(id1)
                        .and_then(|s| s.as_ref())
                        .cloned()
                        .ok_or_else(|| format!("select2 on closed or invalid Chan {id1}"))?;
                    let b = guard
                        .get(id2)
                        .and_then(|s| s.as_ref())
                        .cloned()
                        .ok_or_else(|| format!("select2 on closed or invalid Chan {id2}"))?;
                    (a, b)
                };
                let ready1 = !e1
                    .0
                    .lock()
                    .map_err(|_| "channel lock poisoned")?
                    .buf
                    .is_empty();
                if ready1 {
                    return Ok(Some(Val::Int(1)));
                }
                let ready2 = !e2
                    .0
                    .lock()
                    .map_err(|_| "channel lock poisoned")?
                    .buf
                    .is_empty();
                if ready2 {
                    return Ok(Some(Val::Int(2)));
                }
                Ok(Some(Val::Int(0)))
            }
            "chan_close" if args.len() == 1 => {
                let id = args[0].as_i64() as usize;
                let mut guard = self.channels.lock().map_err(|_| "channel lock poisoned")?;
                let slot = guard
                    .get_mut(id)
                    .ok_or_else(|| format!("invalid Chan handle {id}"))?;
                let Some(entry) = slot.take() else {
                    return Err(format!("double close of Chan {id}"));
                };
                let (lock, cv) = &*entry;
                if let Ok(mut q) = lock.lock() {
                    q.closed = true;
                    cv.notify_all();
                }
                Ok(Some(Val::Void))
            }
            "budget_new" if args.len() == 1 => {
                let limit = args[0].as_i64().max(0);
                let id = self.budgets.len() as i64;
                self.budgets.push(Some(limit));
                Ok(Some(Val::Int(id)))
            }
            "budget_spend" if args.len() == 2 => {
                let id = args[0].as_i64() as usize;
                let cost = args[1].as_i64().max(0);
                let rem = self
                    .budgets
                    .get_mut(id)
                    .and_then(|s| s.as_mut())
                    .ok_or_else(|| format!("use of closed or invalid Budget handle {id}"))?;
                if cost > *rem {
                    return Err(format!(
                        "Budget conservation violation: cannot spend {cost} with only {rem} remaining"
                    ));
                }
                *rem -= cost;
                Ok(Some(Val::Void))
            }
            "budget_try_spend" if args.len() == 2 => {
                let id = args[0].as_i64() as usize;
                let cost = args[1].as_i64().max(0);
                let rem = self
                    .budgets
                    .get_mut(id)
                    .and_then(|s| s.as_mut())
                    .ok_or_else(|| format!("use of closed or invalid Budget handle {id}"))?;
                if cost <= *rem {
                    *rem -= cost;
                    Ok(Some(Val::Bool(true)))
                } else {
                    Ok(Some(Val::Bool(false)))
                }
            }
            "budget_remaining" if args.len() == 1 => {
                let id = args[0].as_i64() as usize;
                let rem = self
                    .budgets
                    .get(id)
                    .and_then(|s| s.as_ref())
                    .ok_or_else(|| format!("use of closed or invalid Budget handle {id}"))?;
                Ok(Some(Val::Int(*rem)))
            }
            "budget_close" if args.len() == 1 => {
                let id = args[0].as_i64() as usize;
                let slot = self
                    .budgets
                    .get_mut(id)
                    .ok_or_else(|| format!("invalid Budget handle {id}"))?;
                if slot.is_none() {
                    return Err(format!("double close of Budget handle {id}"));
                }
                *slot = None;
                Ok(Some(Val::Void))
            }
            "f64_to_i64" if args.len() == 1 => Ok(Some(Val::Int(args[0].as_f64() as i64))),
            "i64_to_f64" if args.len() == 1 => Ok(Some(Val::Float(args[0].as_i64() as f64))),
            _ => Ok(None),
        }
    }
}

fn writeback_inout_params(func: &IrFunction, slots: &[Val], args: &mut [Val]) {
    for (idx, (_, _, is_inout)) in func.params.iter().enumerate() {
        if *is_inout && idx < slots.len() && idx < args.len() {
            args[idx] = slots[idx].clone();
        }
    }
}

fn eval_num_bin(
    ty: IrType,
    lhs: &Val,
    rhs: &Val,
    int_op: impl FnOnce(i64, i64) -> i64,
    flt_op: impl FnOnce(f64, f64) -> f64,
) -> Val {
    if ty == IrType::F64 || matches!(lhs, Val::Float(_)) || matches!(rhs, Val::Float(_)) {
        Val::Float(flt_op(lhs.as_f64(), rhs.as_f64()))
    } else {
        Val::Int(int_op(lhs.as_i64(), rhs.as_i64()))
    }
}

fn eval_cmp(
    lhs: &Val,
    rhs: &Val,
    flt_cmp: impl FnOnce(f64, f64) -> bool,
    int_cmp: impl FnOnce(i64, i64) -> bool,
) -> Val {
    if matches!(lhs, Val::Float(_)) || matches!(rhs, Val::Float(_)) {
        Val::Bool(flt_cmp(lhs.as_f64(), rhs.as_f64()))
    } else {
        Val::Bool(int_cmp(lhs.as_i64(), rhs.as_i64()))
    }
}

fn compose_se3(r1: &[f64; 9], t1: &[f64; 3], r2: &[f64; 9], t2: &[f64; 3]) -> Val {
    let mut rot = [0.0; 9];
    for i in 0..3 {
        for j in 0..3 {
            rot[i * 3 + j] =
                r1[i * 3] * r2[j] + r1[i * 3 + 1] * r2[3 + j] + r1[i * 3 + 2] * r2[6 + j];
        }
    }
    let trans = [
        r1[0] * t2[0] + r1[1] * t2[1] + r1[2] * t2[2] + t1[0],
        r1[3] * t2[0] + r1[4] * t2[1] + r1[5] * t2[2] + t1[1],
        r1[6] * t2[0] + r1[7] * t2[1] + r1[8] * t2[2] + t1[2],
    ];
    Val::Pose { rot, trans }
}

fn transform_se3(rot: &[f64; 9], trans: &[f64; 3], p: &[f64; 3]) -> Val {
    Val::Vec3([
        rot[0] * p[0] + rot[1] * p[1] + rot[2] * p[2] + trans[0],
        rot[3] * p[0] + rot[4] * p[1] + rot[5] * p[2] + trans[1],
        rot[6] * p[0] + rot[7] * p[1] + rot[8] * p[2] + trans[2],
    ])
}
