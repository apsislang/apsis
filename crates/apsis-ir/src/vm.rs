//! Zero-GC `ApsisIR` Virtual Machine & Deterministic `Timeline` Flight Recorder.

use crate::ir::*;

#[derive(Debug, Clone, PartialEq)]
pub enum Val {
    Void,
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    Claim(Box<Val>),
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

/// Binary causal flight-recorder entry for deterministic `apsis replay`.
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

    pub fn from_replay_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 8 || &bytes[0..8] != b"APSISLOG" {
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
        let mut out = Vec::from(&b"APSISLOG"[..]);
        for ev in &self.events {
            let nb = ev.effect.as_bytes();
            out.extend_from_slice(&(nb.len() as u16).to_le_bytes());
            out.extend_from_slice(nb);
            out.extend_from_slice(&ev.payload_bits.to_le_bytes());
        }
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

pub struct Vm<'a> {
    module: &'a IrModule,
    pub timeline: Timeline,
    step_counter: u64,
}

impl<'a> Vm<'a> {
    pub fn new(module: &'a IrModule, timeline: Timeline) -> Self {
        Self {
            module,
            timeline,
            step_counter: 0,
        }
    }

    pub fn call_fn(&mut self, name: &str, mut args: Vec<Val>) -> Result<(Val, Vec<Val>), String> {
        let Some(func) = self.module.find_fn(name) else {
            return Err(format!("undefined function `@{name}`"));
        };

        let mut regs = vec![Val::Void; func.ops.len()];
        let mut slots = vec![Val::Void; func.num_locals as usize];
        let mut cur_bb: BlockId = 0;

        loop {
            let bb = &func.blocks[cur_bb as usize];
            let mut jumped = false;

            for &vid in &bb.insts {
                self.step_counter += 1;
                if self.step_counter > 5_000_000 {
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
                    OpCode::Neg => {
                        if op.ty == IrType::F64 {
                            Val::Float(-regs[op.a as usize].as_f64())
                        } else {
                            Val::Int(-regs[op.a as usize].as_i64())
                        }
                    }
                    OpCode::Not => Val::Bool(!regs[op.a as usize].as_bool()),
                    OpCode::Add => eval_num_bin(op.ty, &regs[op.a as usize], &regs[op.b as usize], |a, b| a + b, |a, b| a + b),
                    OpCode::Sub => eval_num_bin(op.ty, &regs[op.a as usize], &regs[op.b as usize], |a, b| a - b, |a, b| a - b),
                    OpCode::Mul => eval_num_bin(op.ty, &regs[op.a as usize], &regs[op.b as usize], |a, b| a * b, |a, b| a * b),
                    OpCode::Div => eval_num_bin(op.ty, &regs[op.a as usize], &regs[op.b as usize], |a, b| a / b, |a, b| a / b),
                    OpCode::Rem => Val::Int(regs[op.a as usize].as_i64() % regs[op.b as usize].as_i64()),
                    OpCode::Eq => eval_cmp(&regs[op.a as usize], &regs[op.b as usize], |a, b| (a - b).abs() < 1e-12, |a, b| a == b),
                    OpCode::NotEq => eval_cmp(&regs[op.a as usize], &regs[op.b as usize], |a, b| (a - b).abs() >= 1e-12, |a, b| a != b),
                    OpCode::Lt => eval_cmp(&regs[op.a as usize], &regs[op.b as usize], |a, b| a < b, |a, b| a < b),
                    OpCode::LtEq => eval_cmp(&regs[op.a as usize], &regs[op.b as usize], |a, b| a <= b, |a, b| a <= b),
                    OpCode::Gt => eval_cmp(&regs[op.a as usize], &regs[op.b as usize], |a, b| a > b, |a, b| a > b),
                    OpCode::GtEq => eval_cmp(&regs[op.a as usize], &regs[op.b as usize], |a, b| a >= b, |a, b| a >= b),
                    OpCode::And => Val::Bool(regs[op.a as usize].as_bool() && regs[op.b as usize].as_bool()),
                    OpCode::Or => Val::Bool(regs[op.a as usize].as_bool() || regs[op.b as usize].as_bool()),
                    OpCode::ClaimWrap => Val::Claim(Box::new(regs[op.a as usize].clone())),
                    OpCode::VerifyOr => {
                        let v = &func.verifies[op.a as usize];
                        let candidate = match &regs[v.claim as usize] {
                            Val::Claim(inner) => (**inner).clone(),
                            other => other.clone(),
                        };
                        let passes = if let Some(ref pfn) = v.pred_fn {
                            let (ok, _) = self.call_fn(pfn, vec![candidate.clone()])?;
                            ok.as_bool()
                        } else if let Some(thresh) = v.min_threshold {
                            candidate.as_f64() >= thresh
                        } else {
                            true
                        };
                        if passes {
                            candidate
                        } else {
                            regs[v.fallback as usize].clone()
                        }
                    }
                    OpCode::Call | OpCode::EffectCall => {
                        let c = &func.calls[op.a as usize];
                        let call_args: Vec<Val> =
                            c.args.iter().map(|&id| regs[id as usize].clone()).collect();
                        if let Some(builtin_res) = self.exec_builtin(&c.callee, &call_args) {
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
                        writeback_inout_params(func, &slots, &mut args);
                        return Ok((regs[op.a as usize].clone(), args));
                    }
                    OpCode::RetVoid => {
                        writeback_inout_params(func, &slots, &mut args);
                        return Ok((Val::Void, args));
                    }
                };
                regs[vid as usize] = val;
            }

            if !jumped {
                writeback_inout_params(func, &slots, &mut args);
                return Ok((Val::Void, args));
            }
        }
    }

    fn exec_builtin(&mut self, name: &str, args: &[Val]) -> Option<Val> {
        match name {
            "clamp" if args.len() == 3 => {
                let x = args[0].as_f64();
                let lo = args[1].as_f64();
                let hi = args[2].as_f64();
                Some(Val::Float(x.clamp(lo, hi)))
            }
            "abs" if args.len() == 1 => match args[0] {
                Val::Float(v) => Some(Val::Float(v.abs())),
                _ => Some(Val::Int(args[0].as_i64().abs())),
            },
            "print_i64" if !args.is_empty() => {
                let line = format!("{}", args[0].as_i64());
                println!("{line}");
                self.timeline.stdout_log.push(line);
                Some(Val::Void)
            }
            "print_f64" if !args.is_empty() => {
                let line = format!("{:.4}", args[0].as_f64());
                println!("{line}");
                self.timeline.stdout_log.push(line);
                Some(Val::Void)
            }
            "print_str" if !args.is_empty() => {
                if let Val::Str(s) = &args[0] {
                    println!("{s}");
                    self.timeline.stdout_log.push(s.clone());
                }
                Some(Val::Void)
            }
            "clock_now_us" => {
                let ts = self.timeline.record_or_replay_i64("Clock", || {
                    std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_micros() as i64)
                        .unwrap_or(0)
                });
                Some(Val::Int(ts))
            }
            "sensor_read_f64" => {
                let seed = args.first().map(Val::as_f64).unwrap_or(1.0);
                let reading = self
                    .timeline
                    .record_or_replay_f64("Sensor", || seed * 9.80665);
                Some(Val::Float(reading))
            }
            "infer_f64" => {
                let hint = args.first().map(Val::as_f64).unwrap_or(0.0);
                let proposal = self
                    .timeline
                    .record_or_replay_f64("Infer", || hint * 0.85);
                Some(Val::Claim(Box::new(Val::Float(proposal))))
            }
            "actuate_f64" if !args.is_empty() => {
                let v = args[0].as_f64();
                let line = format!("[!Actuator] command={v:.4}");
                self.timeline.stdout_log.push(line);
                Some(Val::Void)
            }
            _ => None,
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
