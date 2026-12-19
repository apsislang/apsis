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
    pub stdout: Vec<u8>,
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
            stdout: Vec::new(),
        }
    }

    /// Parses a static `ELF64` (`EM_RISCV`) executable, maps all `PT_LOAD` segments at their
    /// `p_vaddr`, and initializes `pc = e_entry`.
    pub fn from_elf(elf: &[u8], mem_size: usize) -> Result<Self, String> {
        if elf.len() < 64 || &elf[0..4] != b"\x7FELF" {
            return Err("invalid ELF magic".into());
        }
        if elf[4] != 2 || elf[5] != 1 {
            return Err("expected ELFCLASS64 little-endian".into());
        }
        let e_type = u16::from_le_bytes(elf[16..18].try_into().unwrap());
        let e_machine = u16::from_le_bytes(elf[18..20].try_into().unwrap());
        if e_type != 2 || e_machine != 243 {
            return Err(format!(
                "expected ET_EXEC(2) EM_RISCV(243), got type={e_type} machine={e_machine}"
            ));
        }
        let e_entry = u64::from_le_bytes(elf[24..32].try_into().unwrap());
        let e_phoff = u64::from_le_bytes(elf[32..40].try_into().unwrap()) as usize;
        let e_phentsize = u16::from_le_bytes(elf[54..56].try_into().unwrap()) as usize;
        let e_phnum = u16::from_le_bytes(elf[56..58].try_into().unwrap()) as usize;

        let mut mem = vec![0u8; mem_size];
        for i in 0..e_phnum {
            let off = e_phoff + i * e_phentsize;
            if off + 56 > elf.len() {
                return Err("truncated ELF program header".into());
            }
            let p_type = u32::from_le_bytes(elf[off..off + 4].try_into().unwrap());
            if p_type != 1 {
                continue; // only PT_LOAD
            }
            let p_offset = u64::from_le_bytes(elf[off + 8..off + 16].try_into().unwrap()) as usize;
            let p_vaddr = u64::from_le_bytes(elf[off + 16..off + 24].try_into().unwrap()) as usize;
            let p_filesz = u64::from_le_bytes(elf[off + 32..off + 40].try_into().unwrap()) as usize;
            if p_offset + p_filesz > elf.len() || p_vaddr + p_filesz > mem.len() {
                return Err(format!(
                    "PT_LOAD segment out of bounds (vaddr={p_vaddr:#x}, filesz={p_filesz})"
                ));
            }
            mem[p_vaddr..p_vaddr + p_filesz].copy_from_slice(&elf[p_offset..p_offset + p_filesz]);
        }

        let mut x = [0u64; 32];
        x[2] = (mem_size as u64) - 16;
        Ok(Self {
            x,
            f: [0.0; 32],
            pc: e_entry,
            mem,
            stdout: Vec::new(),
        })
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
                0x37 => {
                    // LUI rd, imm20 (sign-extended to 64 bits on RV64)
                    if rd != 0 {
                        self.x[rd] = ((inst & 0xFFFF_F000) as i32 as i64) as u64;
                    }
                }
                0x13 => {
                    let a = self.x[rs1];
                    let v = match funct3 {
                        0 => a.wrapping_add(imm_i as u64),  // addi
                        1 => a << ((inst >> 20) & 0x3F),    // slli
                        3 => u64::from(a < (imm_i as u64)), // sltiu
                        4 => a ^ (imm_i as u64),            // xori
                        _ => {
                            return Err(format!(
                                "unsupported OP-IMM funct3={funct3} @ {:#x}",
                                self.pc
                            ))
                        }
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
                            if sb == 0 {
                                u64::MAX
                            } else {
                                sa.wrapping_div(sb) as u64
                            }
                        }
                        (0x01, 5) => a.checked_div(b).unwrap_or(u64::MAX),
                        (0x01, 6) => {
                            if sb == 0 {
                                a
                            } else {
                                sa.wrapping_rem(sb) as u64
                            }
                        }
                        (0x01, 7) => a.checked_rem(b).unwrap_or(a),
                        _ => {
                            return Err(format!(
                                "unsupported OP f7={funct7:#x} f3={funct3} @ {:#x}",
                                self.pc
                            ))
                        }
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
                0x23 if funct3 == 0 => {
                    let imm = (((inst >> 25) << 5) | ((inst >> 7) & 0x1F)) as i32;
                    let imm = ((imm << 20) >> 20) as i64;
                    let addr = self.x[rs1].wrapping_add(imm as u64) as usize;
                    let slot = self
                        .mem
                        .get_mut(addr)
                        .ok_or_else(|| format!("sb out of bounds @ {addr:#x}"))?;
                    *slot = self.x[rs2] as u8;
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
                        (0x01, _, _) => self.f[rd] = self.f[rs1] + self.f[rs2],   // fadd.d
                        (0x05, _, _) => self.f[rd] = self.f[rs1] - self.f[rs2],   // fsub.d
                        (0x09, _, _) => self.f[rd] = self.f[rs1] * self.f[rs2],   // fmul.d
                        (0x0D, _, _) => self.f[rd] = self.f[rs1] / self.f[rs2],   // fdiv.d
                        (0x11, _, 1) => self.f[rd] = -self.f[rs1],                // fsgnjn.d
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
                0x43 => {
                    // RV64D FMADD.D fd, fs1, fs2, fs3 -> fs1 * fs2 + fs3 (single rounding)
                    let rs3 = ((inst >> 27) & 0x1F) as usize;
                    self.f[rd] = self.f[rs1].mul_add(self.f[rs2], self.f[rs3]);
                }
                0x73 if inst == 0x0010_0073 => return Ok(self.x[10] as i64), // ebreak
                0x73 if inst == 0x0000_0073 => {
                    // Linux RV64 ecall: a7 (x17) = syscall number
                    match self.x[17] {
                        93 => return Ok(self.x[10] as i64), // SYS_exit(code)
                        64 => {
                            // SYS_write(fd=a0, buf=a1, len=a2)
                            let ptr = self.x[11] as usize;
                            let len = self.x[12] as usize;
                            let slice = self
                                .mem
                                .get(ptr..ptr + len)
                                .ok_or("SYS_write buffer out of bounds")?;
                            if self.x[10] == 1 {
                                self.stdout.extend_from_slice(slice);
                            }
                            self.x[10] = len as u64;
                        }
                        nr => return Err(format!("unsupported Linux RV64 syscall {nr}")),
                    }
                }
                _ => {
                    return Err(format!(
                        "unsupported instruction {inst:#010x} @ {:#x}",
                        self.pc
                    ))
                }
            }
            self.pc = next;
        }
        Err("step budget exhausted".to_string())
    }
}
