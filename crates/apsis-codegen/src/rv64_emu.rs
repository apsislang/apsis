//! Test-only RV64IMFD interpreter used to *execute* (not just inspect) the
//! `freestanding-riscv64` firmware images emitted by `riscv64.rs`.
//!
//! Supports exactly the instruction subset our backend emits; any other
//! encoding is reported as an error so that backend drift is caught loudly.

pub struct Rv64Emu {
    pub x: [u64; 32],
    pub f: [f64; 32],
    pub pc: u64,
    pub mem: Vec<u8>,
}

impl Rv64Emu {
    pub fn new(image: &[u8], mem_size: usize) -> Self {
        let mut mem = vec![0u8; mem_size];
        mem[..image.len()].copy_from_slice(image);
        let mut x = [0u64; 32];
        x[2] = (mem_size as u64) - 16; // sp at top of RAM, 16-byte aligned
        Self {
            x,
            f: [0.0; 32],
            pc: 0,
            mem,
        }
    }

    fn ld(&self, addr: u64) -> Result<u64, String> {
        let a = addr as usize;
        let b = self
            .mem
            .get(a..a + 8)
            .ok_or_else(|| format!("ld out of bounds @ {addr:#x}"))?;
        Ok(u64::from_le_bytes(b.try_into().unwrap()))
    }

    fn sd(&mut self, addr: u64, v: u64) -> Result<(), String> {
        let a = addr as usize;
        let slot = self
            .mem
            .get_mut(a..a + 8)
            .ok_or_else(|| format!("sd out of bounds @ {addr:#x}"))?;
        slot.copy_from_slice(&v.to_le_bytes());
        Ok(())
    }

    /// Runs until `ebreak`, returning `a0` (x10).
    pub fn run(&mut self, max_steps: u64) -> Result<i64, String> {
        for _ in 0..max_steps {
            let p = self.pc as usize;
            let inst = u32::from_le_bytes(
                self.mem
                    .get(p..p + 4)
                    .ok_or("pc out of bounds")?
                    .try_into()
                    .unwrap(),
            );
            let opcode = inst & 0x7F;
            let rd = ((inst >> 7) & 0x1F) as usize;
            let funct3 = (inst >> 12) & 0x7;
            let rs1 = ((inst >> 15) & 0x1F) as usize;
            let rs2 = ((inst >> 20) & 0x1F) as usize;
            let funct7 = inst >> 25;
            let imm_i = ((inst as i32) >> 20) as i64;
            let mut next = self.pc.wrapping_add(4);

            match opcode {
                0x13 => {
                    let a = self.x[rs1];
                    let v = match funct3 {
                        0 => a.wrapping_add(imm_i as u64),          // addi
                        1 => a << ((inst >> 20) & 0x3F),            // slli
                        3 => u64::from(a < (imm_i as u64)),         // sltiu
                        4 => a ^ (imm_i as u64),                    // xori
                        _ => return Err(format!("unsupported OP-IMM funct3={funct3} @ {:#x}", self.pc)),
                    };
                    if rd != 0 {
                        self.x[rd] = v;
                    }
                }
                0x33 => {
                    let a = self.x[rs1];
                    let b = self.x[rs2];
                    let (sa, sb) = (a as i64, b as i64);
                    let v = match (funct7, funct3) {
                        (0x00, 0) => a.wrapping_add(b),
                        (0x20, 0) => a.wrapping_sub(b),
                        (0x00, 1) => a << (b & 63),
                        (0x00, 2) => u64::from(sa < sb),
                        (0x00, 3) => u64::from(a < b),
                        (0x00, 4) => a ^ b,
                        (0x00, 5) => a >> (b & 63),
                        (0x00, 6) => a | b,
                        (0x00, 7) => a & b,
                        (0x01, 0) => sa.wrapping_mul(sb) as u64,
                        (0x01, 4) => {
                            if sb == 0 { u64::MAX } else { sa.wrapping_div(sb) as u64 }
                        }
                        (0x01, 6) => {
                            if sb == 0 { a } else { sa.wrapping_rem(sb) as u64 }
                        }
                        _ => return Err(format!("unsupported OP f7={funct7:#x} f3={funct3} @ {:#x}", self.pc)),
                    };
                    if rd != 0 {
                        self.x[rd] = v;
                    }
                }
                0x03 if funct3 == 3 => {
                    let v = self.ld(self.x[rs1].wrapping_add(imm_i as u64))?;
                    if rd != 0 {
                        self.x[rd] = v;
                    }
                }
                0x23 if funct3 == 3 => {
                    let imm = (((inst >> 25) << 5) | ((inst >> 7) & 0x1F)) as i32;
                    let imm = ((imm << 20) >> 20) as i64;
                    self.sd(self.x[rs1].wrapping_add(imm as u64), self.x[rs2])?;
                }
                0x63 if funct3 == 0 || funct3 == 1 => {
                    let imm = (((inst >> 31) & 1) << 12)
                        | (((inst >> 7) & 1) << 11)
                        | (((inst >> 25) & 0x3F) << 5)
                        | (((inst >> 8) & 0xF) << 1);
                    let imm = (((imm as i32) << 19) >> 19) as i64;
                    let eq = self.x[rs1] == self.x[rs2];
                    if (funct3 == 0 && eq) || (funct3 == 1 && !eq) {
                        next = self.pc.wrapping_add(imm as u64);
                    }
                }
                0x6F => {
                    let imm = (((inst >> 31) & 1) << 20)
                        | (((inst >> 12) & 0xFF) << 12)
                        | (((inst >> 20) & 1) << 11)
                        | (((inst >> 21) & 0x3FF) << 1);
                    let imm = (((imm as i32) << 11) >> 11) as i64;
                    if rd != 0 {
                        self.x[rd] = next;
                    }
                    next = self.pc.wrapping_add(imm as u64);
                }
                0x67 if funct3 == 0 => {
                    let target = self.x[rs1].wrapping_add(imm_i as u64) & !1;
                    if rd != 0 {
                        self.x[rd] = next;
                    }
                    next = target;
                }
                0x53 => {
                    // RV64D double-precision IEEE-754 floating-point instructions
                    match (funct7, rs2, funct3) {
                        (0x79, 0, 0) => self.f[rd] = f64::from_bits(self.x[rs1]), // fmv.d.x
                        (0x71, 0, 0) => {
                            if rd != 0 {
                                self.x[rd] = self.f[rs1].to_bits();
                            }
                        } // fmv.x.d
                        (0x01, _, _) => self.f[rd] = self.f[rs1] + self.f[rs2], // fadd.d
                        (0x05, _, _) => self.f[rd] = self.f[rs1] - self.f[rs2], // fsub.d
                        (0x09, _, _) => self.f[rd] = self.f[rs1] * self.f[rs2], // fmul.d
                        (0x0D, _, _) => self.f[rd] = self.f[rs1] / self.f[rs2], // fdiv.d
                        (0x11, _, 1) => self.f[rd] = -self.f[rs1],              // fsgnjn.d
                        (0x51, _, 2) => {
                            if rd != 0 {
                                self.x[rd] = u64::from(self.f[rs1] == self.f[rs2]);
                            }
                        } // feq.d
                        (0x51, _, 1) => {
                            if rd != 0 {
                                self.x[rd] = u64::from(self.f[rs1] < self.f[rs2]);
                            }
                        } // flt.d
                        (0x51, _, 0) => {
                            if rd != 0 {
                                self.x[rd] = u64::from(self.f[rs1] <= self.f[rs2]);
                            }
                        } // fle.d
                        (0x61, 2, _) => {
                            if rd != 0 {
                                self.x[rd] = (self.f[rs1] as i64) as u64;
                            }
                        } // fcvt.l.d
                        (0x69, 2, _) => self.f[rd] = (self.x[rs1] as i64) as f64, // fcvt.d.l
                        _ => {
                            return Err(format!(
                                "unsupported RV64D f7={funct7:#x} rs2={rs2} f3={funct3} @ {:#x}",
                                self.pc
                            ))
                        }
                    }
                }
                0x73 if inst == 0x0010_0073 => return Ok(self.x[10] as i64), // ebreak
                _ => return Err(format!("unsupported instruction {inst:#010x} @ {:#x}", self.pc)),
            }
            self.pc = next;
        }
        Err("step budget exhausted".to_string())
    }
}
