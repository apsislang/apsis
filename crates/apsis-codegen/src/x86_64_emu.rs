//! Zero-dependency in-repo `x86_64` (AMD64 + SSE2) emulator for executing
//! Apsis-emitted `linux-x86_64` ELF64 and `windows-x86_64` PE32+ binaries in tests
//! without QEMU, Wine, or Docker/Colima.

use std::collections::BTreeMap;
use std::io::{Read, Write};

#[derive(Debug, Clone)]
pub struct X86RunResult {
    pub exit_code: i64,
    pub stdout: String,
    pub steps: usize,
}

const STACK_BASE: u64 = 0x7FFF_0000;
const STACK_SIZE: usize = 256 * 1024;
const RET_SENTINEL: u64 = 0xDEAD_BEEF_CAFE_0000;

struct Cpu {
    regs: [u64; 16], // 0:rax, 1:rcx, 2:rdx, 3:rbx, 4:rsp, 5:rbp, 6:rsi, 7:rdi, 8..15:r8..r15
    xmm: [u64; 16],
    rip: u64,
    zf: bool,
    sf: bool,
    cf: bool,
    of: bool,
    pf: bool,
    code_base: u64,
    code: Vec<u8>,
    stack: Vec<u8>,
    stdout: Vec<u8>,
    open_fds: BTreeMap<u64, std::fs::File>,
    next_fd: u64,
    exited: Option<i64>,
}

impl Cpu {
    fn new(code_base: u64, code: Vec<u8>, entry: u64) -> Self {
        let mut regs = [0u64; 16];
        regs[4] = STACK_BASE + (STACK_SIZE as u64) - 64; // rsp
        Self {
            regs,
            xmm: [0u64; 16],
            rip: entry,
            zf: false,
            sf: false,
            cf: false,
            of: false,
            pf: false,
            code_base,
            code,
            stack: vec![0u8; STACK_SIZE],
            stdout: Vec::new(),
            open_fds: BTreeMap::new(),
            next_fd: 3,
            exited: None,
        }
    }

    fn read_cstr(&self, addr: u64) -> Result<String, String> {
        let mut out = Vec::new();
        for i in 0..4096u64 {
            let ch = self.read_u8(addr.wrapping_add(i))?;
            if ch == 0 {
                break;
            }
            out.push(ch);
        }
        Ok(String::from_utf8_lossy(&out).into_owned())
    }

    fn read_u8(&self, addr: u64) -> Result<u8, String> {
        if addr >= self.code_base && addr < self.code_base + self.code.len() as u64 {
            return Ok(self.code[(addr - self.code_base) as usize]);
        }
        if addr >= STACK_BASE && addr < STACK_BASE + self.stack.len() as u64 {
            return Ok(self.stack[(addr - STACK_BASE) as usize]);
        }
        Err(format!(
            "x86_64 emulator: out-of-bounds read at 0x{addr:016x} (rip=0x{:016x})",
            self.rip
        ))
    }

    fn write_u8(&mut self, addr: u64, v: u8) -> Result<(), String> {
        if addr >= STACK_BASE && addr < STACK_BASE + self.stack.len() as u64 {
            self.stack[(addr - STACK_BASE) as usize] = v;
            return Ok(());
        }
        Err(format!(
            "x86_64 emulator: out-of-bounds write at 0x{addr:016x} (rip=0x{:016x})",
            self.rip
        ))
    }

    fn read_u64(&self, addr: u64) -> Result<u64, String> {
        let mut b = [0u8; 8];
        for (i, slot) in b.iter_mut().enumerate() {
            *slot = self.read_u8(addr.wrapping_add(i as u64))?;
        }
        Ok(u64::from_le_bytes(b))
    }

    fn write_u64(&mut self, addr: u64, v: u64) -> Result<(), String> {
        for (i, b) in v.to_le_bytes().into_iter().enumerate() {
            self.write_u8(addr.wrapping_add(i as u64), b)?;
        }
        Ok(())
    }

    fn fetch_u8(&mut self) -> Result<u8, String> {
        let v = self.read_u8(self.rip)?;
        self.rip = self.rip.wrapping_add(1);
        Ok(v)
    }

    fn fetch_i8(&mut self) -> Result<i8, String> {
        Ok(self.fetch_u8()? as i8)
    }

    fn fetch_u32(&mut self) -> Result<u32, String> {
        let mut b = [0u8; 4];
        for slot in &mut b {
            *slot = self.fetch_u8()?;
        }
        Ok(u32::from_le_bytes(b))
    }

    fn fetch_i32(&mut self) -> Result<i32, String> {
        Ok(self.fetch_u32()? as i32)
    }

    fn fetch_u64(&mut self) -> Result<u64, String> {
        let mut b = [0u8; 8];
        for slot in &mut b {
            *slot = self.fetch_u8()?;
        }
        Ok(u64::from_le_bytes(b))
    }

    fn push64(&mut self, v: u64) -> Result<(), String> {
        self.regs[4] = self.regs[4].wrapping_sub(8);
        self.write_u64(self.regs[4], v)
    }

    fn pop64(&mut self) -> Result<u64, String> {
        let v = self.read_u64(self.regs[4])?;
        self.regs[4] = self.regs[4].wrapping_add(8);
        Ok(v)
    }

    fn set_flags_sub64(&mut self, a: u64, b: u64) {
        let res = a.wrapping_sub(b);
        self.zf = res == 0;
        self.sf = (res as i64) < 0;
        self.cf = a < b;
        let (_, of) = (a as i64).overflowing_sub(b as i64);
        self.of = of;
        self.pf = (res as u8).count_ones().is_multiple_of(2);
    }

    fn set_flags_logic64(&mut self, res: u64) {
        self.zf = res == 0;
        self.sf = (res as i64) < 0;
        self.cf = false;
        self.of = false;
        self.pf = (res as u8).count_ones().is_multiple_of(2);
    }

    fn set_flags_logic32(&mut self, res: u32) {
        self.zf = res == 0;
        self.sf = (res as i32) < 0;
        self.cf = false;
        self.of = false;
        self.pf = (res as u8).count_ones().is_multiple_of(2);
    }

    fn set_flags_ucomisd(&mut self, a: f64, b: f64) {
        if a.is_nan() || b.is_nan() {
            self.zf = true;
            self.pf = true;
            self.cf = true;
        } else if a > b {
            self.zf = false;
            self.pf = false;
            self.cf = false;
        } else if a < b {
            self.zf = false;
            self.pf = false;
            self.cf = true;
        } else {
            self.zf = true;
            self.pf = false;
            self.cf = false;
        }
        self.of = false;
        self.sf = false;
    }

    fn eval_cc(&self, cc: u8) -> bool {
        match cc & 0x0F {
            0x2 => self.cf,                          // b / c
            0x3 => !self.cf,                         // ae / nc
            0x4 => self.zf,                          // e / z
            0x5 => !self.zf,                         // ne / nz
            0x6 => self.cf || self.zf,               // be
            0x7 => !self.cf && !self.zf,             // a
            0x8 => self.sf,                          // s
            0x9 => !self.sf,                         // ns
            0xA => self.pf,                          // p
            0xB => !self.pf,                         // np
            0xC => self.sf != self.of,               // l
            0xD => self.sf == self.of,               // ge
            0xE => self.zf || (self.sf != self.of),  // le
            0xF => !self.zf && (self.sf == self.of), // g
            _ => false,
        }
    }

    /// Decodes ModRM (+ optional SIB + disp) returning `(reg_field, rm_operand)`.
    fn decode_modrm(&mut self, rex: u8) -> Result<(usize, Rm), String> {
        let modrm = self.fetch_u8()?;
        let md = (modrm >> 6) & 3;
        let reg = (((rex >> 2) & 1) << 3 | ((modrm >> 3) & 7)) as usize;
        let rm_low = modrm & 7;
        let rex_b = (rex & 1) as usize;
        let rex_x = ((rex >> 1) & 1) as usize;
        if md == 3 {
            return Ok((reg, Rm::Reg((rex_b << 3) | (rm_low as usize))));
        }
        let addr = if rm_low == 4 {
            // SIB byte
            let sib = self.fetch_u8()?;
            let scale = 1u64 << ((sib >> 6) & 3);
            let idx_reg = (rex_x << 3) | (((sib >> 3) & 7) as usize);
            let base_low = (sib & 7) as usize;
            let base_reg = (rex_b << 3) | base_low;
            let base_val = if md == 0 && base_low == 5 {
                self.fetch_i32()? as i64 as u64
            } else {
                self.regs[base_reg]
            };
            let idx_val = if idx_reg == 4 { 0 } else { self.regs[idx_reg] };
            let disp: i64 = match md {
                1 => self.fetch_i8()? as i64,
                2 => self.fetch_i32()? as i64,
                _ => 0,
            };
            base_val
                .wrapping_add(idx_val.wrapping_mul(scale))
                .wrapping_add(disp as u64)
        } else if md == 0 && rm_low == 5 {
            // RIP-relative disp32
            let disp = self.fetch_i32()? as i64;
            self.rip.wrapping_add(disp as u64)
        } else {
            let base_reg = (rex_b << 3) | (rm_low as usize);
            let disp: i64 = match md {
                1 => self.fetch_i8()? as i64,
                2 => self.fetch_i32()? as i64,
                _ => 0,
            };
            self.regs[base_reg].wrapping_add(disp as u64)
        };
        Ok((reg, Rm::Mem(addr)))
    }

    fn read_rm64(&self, rm: Rm) -> Result<u64, String> {
        match rm {
            Rm::Reg(r) => Ok(self.regs[r]),
            Rm::Mem(a) => self.read_u64(a),
        }
    }

    fn write_rm64(&mut self, rm: Rm, v: u64) -> Result<(), String> {
        match rm {
            Rm::Reg(r) => {
                self.regs[r] = v;
                Ok(())
            }
            Rm::Mem(a) => self.write_u64(a, v),
        }
    }

    fn step(&mut self) -> Result<(), String> {
        let start_rip = self.rip;
        let mut prefix_66 = false;
        let mut prefix_f2 = false;
        let mut prefix_f3 = false;
        let mut rex = 0u8;

        let mut b = self.fetch_u8()?;
        loop {
            match b {
                0x66 => {
                    prefix_66 = true;
                    b = self.fetch_u8()?;
                }
                0xF2 => {
                    prefix_f2 = true;
                    b = self.fetch_u8()?;
                }
                0xF3 => {
                    prefix_f3 = true;
                    b = self.fetch_u8()?;
                }
                0x40..=0x4F => {
                    rex = b;
                    b = self.fetch_u8()?;
                }
                _ => break,
            }
        }
        let rex_w = (rex & 0x08) != 0;
        let rex_b = (rex & 0x01) as usize;

        match b {
            0x55 => self.push64(self.regs[5])?, // push rbp
            0xC9 => {
                // leave
                self.regs[4] = self.regs[5];
                self.regs[5] = self.pop64()?;
            }
            0xC3 => {
                // ret
                let ret = self.pop64()?;
                if ret == RET_SENTINEL {
                    self.exited = Some(self.regs[0] as i64);
                } else {
                    self.rip = ret;
                }
            }
            0xE8 => {
                // call rel32
                let rel = self.fetch_i32()? as i64;
                let next = self.rip;
                self.push64(next)?;
                self.rip = next.wrapping_add(rel as u64);
            }
            0xE9 => {
                // jmp rel32
                let rel = self.fetch_i32()? as i64;
                self.rip = self.rip.wrapping_add(rel as u64);
            }
            0x70..=0x7F => {
                // jcc rel8
                let rel = self.fetch_i8()? as i64;
                if self.eval_cc(b & 0x0F) {
                    self.rip = self.rip.wrapping_add(rel as u64);
                }
            }
            0xFC => {} // cld (forward direction)
            0xA5 if prefix_f3 && rex_w => {
                // rep movsq
                let count = self.regs[1];
                for _ in 0..count {
                    let v = self.read_u64(self.regs[6])?;
                    self.write_u64(self.regs[7], v)?;
                    self.regs[6] = self.regs[6].wrapping_add(8);
                    self.regs[7] = self.regs[7].wrapping_add(8);
                }
                self.regs[1] = 0;
            }
            0xB8..=0xBF => {
                let reg = (rex_b << 3) | ((b - 0xB8) as usize);
                if rex_w {
                    self.regs[reg] = self.fetch_u64()?;
                } else {
                    self.regs[reg] = self.fetch_u32()? as u64;
                }
            }
            0xC6 => {
                // mov byte [rm], imm8
                let (_, rm) = self.decode_modrm(rex)?;
                let imm = self.fetch_u8()?;
                match rm {
                    Rm::Mem(a) => self.write_u8(a, imm)?,
                    Rm::Reg(r) => self.regs[r] = (self.regs[r] & !0xFF) | (imm as u64),
                }
            }
            0xC7 => {
                // mov r/m64, sign-ext imm32
                let (_, rm) = self.decode_modrm(rex)?;
                let imm = self.fetch_i32()? as i64 as u64;
                self.write_rm64(rm, imm)?;
            }
            0x88 => {
                // mov r/m8, r8
                let (reg, rm) = self.decode_modrm(rex)?;
                let byte = (self.regs[reg] & 0xFF) as u8;
                match rm {
                    Rm::Mem(a) => self.write_u8(a, byte)?,
                    Rm::Reg(r) => self.regs[r] = (self.regs[r] & !0xFF) | (byte as u64),
                }
            }
            0x89 => {
                // mov r/m64, r64
                let (reg, rm) = self.decode_modrm(rex)?;
                self.write_rm64(rm, self.regs[reg])?;
            }
            0x8B => {
                // mov r64, r/m64
                let (reg, rm) = self.decode_modrm(rex)?;
                self.regs[reg] = self.read_rm64(rm)?;
            }
            0x8D => {
                // lea r64, m
                let (reg, rm) = self.decode_modrm(rex)?;
                if let Rm::Mem(a) = rm {
                    self.regs[reg] = a;
                } else {
                    return Err(format!(
                        "x86_64 emulator: lea with register operand at 0x{start_rip:x}"
                    ));
                }
            }
            0x01 => {
                let (reg, rm) = self.decode_modrm(rex)?;
                let v = self.read_rm64(rm)?.wrapping_add(self.regs[reg]);
                self.write_rm64(rm, v)?;
            }
            0x08 => {
                // or r/m8, r8
                let (reg, rm) = self.decode_modrm(rex)?;
                if let Rm::Reg(r) = rm {
                    let v = ((self.regs[r] as u8) | (self.regs[reg] as u8)) as u64;
                    self.regs[r] = (self.regs[r] & !0xFF) | v;
                }
            }
            0x09 => {
                let (reg, rm) = self.decode_modrm(rex)?;
                let v = self.read_rm64(rm)? | self.regs[reg];
                self.write_rm64(rm, v)?;
                self.set_flags_logic64(v);
            }
            0x20 => {
                // and r/m8, r8
                let (reg, rm) = self.decode_modrm(rex)?;
                if let Rm::Reg(r) = rm {
                    let v = ((self.regs[r] as u8) & (self.regs[reg] as u8)) as u64;
                    self.regs[r] = (self.regs[r] & !0xFF) | v;
                }
            }
            0x21 => {
                let (reg, rm) = self.decode_modrm(rex)?;
                let v = self.read_rm64(rm)? & self.regs[reg];
                self.write_rm64(rm, v)?;
                self.set_flags_logic64(v);
            }
            0x29 => {
                let (reg, rm) = self.decode_modrm(rex)?;
                let lhs = self.read_rm64(rm)?;
                let rhs = self.regs[reg];
                self.set_flags_sub64(lhs, rhs);
                self.write_rm64(rm, lhs.wrapping_sub(rhs))?;
            }
            0x31 => {
                let (reg, rm) = self.decode_modrm(rex)?;
                if rex_w {
                    let v = self.read_rm64(rm)? ^ self.regs[reg];
                    self.write_rm64(rm, v)?;
                    self.set_flags_logic64(v);
                } else if let Rm::Reg(r) = rm {
                    let v = (self.regs[r] as u32) ^ (self.regs[reg] as u32);
                    self.regs[r] = v as u64;
                    self.set_flags_logic32(v);
                }
            }
            0x39 => {
                // cmp r/m64, r64
                let (reg, rm) = self.decode_modrm(rex)?;
                let lhs = self.read_rm64(rm)?;
                let rhs = self.regs[reg];
                self.set_flags_sub64(lhs, rhs);
            }
            0x80 => {
                // add r/m8, imm8 (/0)
                let (sub, rm) = self.decode_modrm(rex)?;
                let imm = self.fetch_u8()?;
                if sub == 0 {
                    if let Rm::Reg(r) = rm {
                        let v = (self.regs[r] as u8).wrapping_add(imm) as u64;
                        self.regs[r] = (self.regs[r] & !0xFF) | v;
                    }
                } else {
                    return Err(format!(
                        "x86_64 emulator: unsupported 0x80/{sub} at 0x{start_rip:x}"
                    ));
                }
            }
            0x81 | 0x83 => {
                let (sub, rm) = self.decode_modrm(rex)?;
                let imm = if b == 0x83 {
                    self.fetch_i8()? as i64 as u64
                } else {
                    self.fetch_i32()? as i64 as u64
                };
                let lhs = self.read_rm64(rm)?;
                match sub {
                    0 => self.write_rm64(rm, lhs.wrapping_add(imm))?,
                    5 => {
                        self.set_flags_sub64(lhs, imm);
                        self.write_rm64(rm, lhs.wrapping_sub(imm))?;
                    }
                    7 => self.set_flags_sub64(lhs, imm),
                    _ => {
                        return Err(format!(
                            "x86_64 emulator: unsupported 0x{b:02x}/{sub} at 0x{start_rip:x}"
                        ))
                    }
                }
            }
            0x85 => {
                // test r/m, r
                let (reg, rm) = self.decode_modrm(rex)?;
                if rex_w {
                    let v = self.read_rm64(rm)? & self.regs[reg];
                    self.set_flags_logic64(v);
                } else {
                    let v = (self.read_rm64(rm)? as u32) & (self.regs[reg] as u32);
                    self.set_flags_logic32(v);
                }
            }
            0x99 => {
                // cqo: sign-extend rax into rdx:rax
                self.regs[2] = if (self.regs[0] as i64) < 0 {
                    u64::MAX
                } else {
                    0
                };
            }
            0xC1 => {
                // shl/shr/sar r/m64, imm8
                let (sub, rm) = self.decode_modrm(rex)?;
                let shift = (self.fetch_u8()? & 63) as u32;
                let v = self.read_rm64(rm)?;
                let out = match sub {
                    4 => v.wrapping_shl(shift),
                    5 => v.wrapping_shr(shift),
                    7 => ((v as i64).wrapping_shr(shift)) as u64,
                    _ => {
                        return Err(format!(
                            "x86_64 emulator: unsupported 0xC1/{sub} at 0x{start_rip:x}"
                        ))
                    }
                };
                self.write_rm64(rm, out)?;
            }
            0xD3 => {
                // shl/shr r/m64, cl
                let (sub, rm) = self.decode_modrm(rex)?;
                let shift = (self.regs[1] & 63) as u32;
                let v = self.read_rm64(rm)?;
                let out = match sub {
                    4 => v.wrapping_shl(shift),
                    5 => v.wrapping_shr(shift),
                    _ => {
                        return Err(format!(
                            "x86_64 emulator: unsupported 0xD3/{sub} at 0x{start_rip:x}"
                        ))
                    }
                };
                self.write_rm64(rm, out)?;
            }
            0xF7 => {
                let (sub, rm) = self.decode_modrm(rex)?;
                let v = self.read_rm64(rm)?;
                match sub {
                    3 => {
                        // neg r/m64
                        self.write_rm64(rm, (-(v as i64)) as u64)?;
                    }
                    6 => {
                        // unsigned div rdx:rax / rm
                        if v == 0 {
                            return Err("x86_64 emulator: divide by zero".into());
                        }
                        let num = ((self.regs[2] as u128) << 64) | (self.regs[0] as u128);
                        self.regs[0] = (num / (v as u128)) as u64;
                        self.regs[2] = (num % (v as u128)) as u64;
                    }
                    7 => {
                        // signed idiv rdx:rax / rm
                        let d = v as i64;
                        if d == 0 {
                            return Err("x86_64 emulator: signed divide by zero".into());
                        }
                        let num = ((self.regs[2] as i128) << 64) | (self.regs[0] as i128);
                        self.regs[0] = (num / (d as i128)) as i64 as u64;
                        self.regs[2] = (num % (d as i128)) as i64 as u64;
                    }
                    _ => {
                        return Err(format!(
                            "x86_64 emulator: unsupported 0xF7/{sub} at 0x{start_rip:x}"
                        ))
                    }
                }
            }
            0xFF => {
                let (sub, rm) = self.decode_modrm(rex)?;
                if sub == 1 {
                    // dec r/m64
                    let v = self.read_rm64(rm)?.wrapping_sub(1);
                    self.write_rm64(rm, v)?;
                } else {
                    return Err(format!(
                        "x86_64 emulator: unsupported 0xFF/{sub} at 0x{start_rip:x}"
                    ));
                }
            }
            0x0F => {
                let op2 = self.fetch_u8()?;
                match op2 {
                    0x05 => {
                        // Linux x86_64 syscall (rax=nr, rdi=a0, rsi=a1, rdx=a2)
                        match self.regs[0] {
                            0 => {
                                // SYS_read(fd=rdi, buf=rsi, count=rdx)
                                let fd = self.regs[7];
                                let buf_addr = self.regs[6];
                                let count = (self.regs[2] as usize).min(4096);
                                if let Some(file) = self.open_fds.get_mut(&fd) {
                                    let mut tmp = vec![0u8; count];
                                    match file.read(&mut tmp) {
                                        Ok(n) => {
                                            for (i, &b) in tmp[..n].iter().enumerate() {
                                                self.write_u8(buf_addr.wrapping_add(i as u64), b)?;
                                            }
                                            self.regs[0] = n as u64;
                                        }
                                        Err(_) => self.regs[0] = (-1i64) as u64,
                                    }
                                } else {
                                    self.regs[0] = (-1i64) as u64;
                                }
                            }
                            1 => {
                                // SYS_write(fd=rdi, buf=rsi, len=rdx)
                                let fd = self.regs[7];
                                let buf = self.regs[6];
                                let len = self.regs[2] as usize;
                                let mut bytes = Vec::with_capacity(len);
                                for i in 0..len {
                                    bytes.push(self.read_u8(buf.wrapping_add(i as u64))?);
                                }
                                if fd == 1 || fd == 2 {
                                    self.stdout.extend_from_slice(&bytes);
                                    self.regs[0] = len as u64;
                                } else if let Some(file) = self.open_fds.get_mut(&fd) {
                                    match file.write_all(&bytes) {
                                        Ok(()) => self.regs[0] = len as u64,
                                        Err(_) => self.regs[0] = (-1i64) as u64,
                                    }
                                } else {
                                    self.regs[0] = (-1i64) as u64;
                                }
                            }
                            2 => {
                                // SYS_open(path=rdi, flags=rsi, mode=rdx)
                                let path = self.read_cstr(self.regs[7])?;
                                let flags = self.regs[6];
                                let res = if (flags & 1) != 0 {
                                    std::fs::OpenOptions::new()
                                        .write(true)
                                        .create(true)
                                        .truncate(true)
                                        .open(&path)
                                } else {
                                    std::fs::File::open(&path)
                                };
                                match res {
                                    Ok(file) => {
                                        let fd = self.next_fd;
                                        self.next_fd += 1;
                                        self.open_fds.insert(fd, file);
                                        self.regs[0] = fd;
                                    }
                                    Err(_) => self.regs[0] = (-1i64) as u64,
                                }
                            }
                            3 => {
                                // SYS_close(fd=rdi)
                                let fd = self.regs[7];
                                self.open_fds.remove(&fd);
                                self.regs[0] = 0;
                            }
                            21 => {
                                // SYS_access(path=rdi, mode=rsi)
                                let path = self.read_cstr(self.regs[7])?;
                                self.regs[0] = if std::path::Path::new(&path).exists() {
                                    0
                                } else {
                                    (-1i64) as u64
                                };
                            }
                            60 => {
                                // SYS_exit(code=rdi)
                                self.exited = Some(self.regs[7] as i64);
                            }
                            n => return Err(format!("x86_64 emulator: unsupported syscall {n}")),
                        }
                    }
                    0x80..=0x8F => {
                        let rel = self.fetch_i32()? as i64;
                        if self.eval_cc(op2 & 0x0F) {
                            self.rip = self.rip.wrapping_add(rel as u64);
                        }
                    }
                    0x90..=0x9F => {
                        // setcc r/m8
                        let (_, rm) = self.decode_modrm(rex)?;
                        let v = u64::from(self.eval_cc(op2 & 0x0F));
                        if let Rm::Reg(r) = rm {
                            self.regs[r] = (self.regs[r] & !0xFF) | v;
                        }
                    }
                    0x40..=0x4F => {
                        // cmovcc r64, r/m64
                        let (reg, rm) = self.decode_modrm(rex)?;
                        let val = self.read_rm64(rm)?;
                        if self.eval_cc(op2 & 0x0F) {
                            self.regs[reg] = val;
                        }
                    }
                    0xAF => {
                        // imul r64, r/m64
                        let (reg, rm) = self.decode_modrm(rex)?;
                        let v = self.read_rm64(rm)?;
                        self.regs[reg] = (self.regs[reg] as i64).wrapping_mul(v as i64) as u64;
                    }
                    0xB6 => {
                        // movzx r64, r/m8
                        let (reg, rm) = self.decode_modrm(rex)?;
                        let v = self.read_rm64(rm)? & 0xFF;
                        self.regs[reg] = v;
                    }
                    0x6E if prefix_66 => {
                        // movq xmm, r/m64
                        let (reg, rm) = self.decode_modrm(rex)?;
                        self.xmm[reg] = self.read_rm64(rm)?;
                    }
                    0x7E if prefix_66 => {
                        // movq r/m64, xmm
                        let (reg, rm) = self.decode_modrm(rex)?;
                        self.write_rm64(rm, self.xmm[reg])?;
                    }
                    0x2E if prefix_66 => {
                        // ucomisd xmm1, xmm2
                        let (reg, rm) = self.decode_modrm(rex)?;
                        if let Rm::Reg(r) = rm {
                            let a = f64::from_bits(self.xmm[reg]);
                            let b = f64::from_bits(self.xmm[r]);
                            self.set_flags_ucomisd(a, b);
                        }
                    }
                    0x58 | 0x5C | 0x59 | 0x5E if prefix_f2 => {
                        let (reg, rm) = self.decode_modrm(rex)?;
                        if let Rm::Reg(r) = rm {
                            let a = f64::from_bits(self.xmm[reg]);
                            let b = f64::from_bits(self.xmm[r]);
                            let res = match op2 {
                                0x58 => a + b,
                                0x5C => a - b,
                                0x59 => a * b,
                                _ => a / b,
                            };
                            self.xmm[reg] = res.to_bits();
                        }
                    }
                    0x2A if prefix_f2 => {
                        // cvtsi2sd xmm, r/m64
                        let (reg, rm) = self.decode_modrm(rex)?;
                        let v = self.read_rm64(rm)? as i64;
                        self.xmm[reg] = (v as f64).to_bits();
                    }
                    0x2C if prefix_f2 => {
                        // cvttsd2si r64, xmm
                        let (reg, rm) = self.decode_modrm(rex)?;
                        if let Rm::Reg(r) = rm {
                            let v = f64::from_bits(self.xmm[r]);
                            self.regs[reg] = (v as i64) as u64;
                        }
                    }
                    _ => {
                        return Err(format!(
                            "x86_64 emulator: unsupported 0x0F 0x{op2:02X} at 0x{start_rip:x}"
                        ));
                    }
                }
            }
            _ => {
                return Err(format!(
                    "x86_64 emulator: unsupported opcode 0x{b:02X} at 0x{start_rip:x}"
                ));
            }
        }
        Ok(())
    }

    fn run(&mut self, max_steps: usize) -> Result<X86RunResult, String> {
        let mut steps = 0;
        while self.exited.is_none() {
            if steps >= max_steps {
                return Err(format!("x86_64 emulator exceeded {max_steps} step limit"));
            }
            self.step()?;
            steps += 1;
        }
        Ok(X86RunResult {
            exit_code: self.exited.unwrap_or(0),
            stdout: String::from_utf8_lossy(&self.stdout).into_owned(),
            steps,
        })
    }
}

#[derive(Clone, Copy)]
enum Rm {
    Reg(usize),
    Mem(u64),
}

/// Loads and executes a static `linux-x86_64` ELF64 binary emitted by Apsis.
pub fn run_linux_x86_64_elf(elf: &[u8], max_steps: usize) -> Result<X86RunResult, String> {
    if elf.len() < 120 || &elf[0..4] != b"\x7FELF" {
        return Err("invalid ELF64 header".into());
    }
    let machine = u16::from_le_bytes([elf[18], elf[19]]);
    if machine != 62 {
        return Err(format!("expected EM_X86_64 (62), got {machine}"));
    }
    let entry = u64::from_le_bytes(elf[24..32].try_into().unwrap());
    let phoff = u64::from_le_bytes(elf[32..40].try_into().unwrap()) as usize;
    let p_offset = u64::from_le_bytes(elf[phoff + 8..phoff + 16].try_into().unwrap()) as usize;
    let p_vaddr = u64::from_le_bytes(elf[phoff + 16..phoff + 24].try_into().unwrap());
    let p_filesz = u64::from_le_bytes(elf[phoff + 32..phoff + 40].try_into().unwrap()) as usize;
    if p_offset + p_filesz > elf.len() {
        return Err("ELF64 PT_LOAD segment out of bounds".into());
    }
    let code = elf[p_offset..p_offset + p_filesz].to_vec();
    let mut cpu = Cpu::new(p_vaddr, code, entry);
    cpu.run(max_steps)
}

/// Loads and executes a `windows-x86_64` PE32+ `.exe` emitted by Apsis.
pub fn run_windows_x86_64_pe(pe: &[u8], max_steps: usize) -> Result<X86RunResult, String> {
    if pe.len() < 0x200 || &pe[0..2] != b"MZ" {
        return Err("invalid PE32+ DOS header".into());
    }
    let pe_off = u32::from_le_bytes(pe[0x3C..0x40].try_into().unwrap()) as usize;
    if pe_off + 24 + 240 + 40 > pe.len() || &pe[pe_off..pe_off + 4] != b"PE\0\0" {
        return Err("invalid PE signature".into());
    }
    let machine = u16::from_le_bytes([pe[pe_off + 4], pe[pe_off + 5]]);
    if machine != 0x8664 {
        return Err(format!("expected AMD64 (0x8664), got 0x{machine:04X}"));
    }
    let opt = pe_off + 24;
    let magic = u16::from_le_bytes([pe[opt], pe[opt + 1]]);
    if magic != 0x020B {
        return Err(format!("expected PE32+ magic (0x020B), got 0x{magic:04X}"));
    }
    let entry_rva = u32::from_le_bytes(pe[opt + 16..opt + 20].try_into().unwrap()) as u64;
    let image_base = u64::from_le_bytes(pe[opt + 24..opt + 32].try_into().unwrap());
    let sect = opt + 240;
    let virt_addr = u32::from_le_bytes(pe[sect + 12..sect + 16].try_into().unwrap()) as u64;
    let raw_size = u32::from_le_bytes(pe[sect + 16..sect + 20].try_into().unwrap()) as usize;
    let raw_ptr = u32::from_le_bytes(pe[sect + 20..sect + 24].try_into().unwrap()) as usize;
    if raw_ptr + raw_size > pe.len() {
        return Err("PE32+ .text section out of bounds".into());
    }
    let code = pe[raw_ptr..raw_ptr + raw_size].to_vec();
    let mut cpu = Cpu::new(image_base + virt_addr, code, image_base + entry_rva);
    cpu.push64(RET_SENTINEL)?;
    cpu.run(max_steps)
}
