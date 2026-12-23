//! Compact, zero-dependency AArch64 (ARMv8-A + FP64) bare-metal emulator.
//!
//! Executes `freestanding-arm64` binaries emitted by `arm64::emit_freestanding_arm64`
//! directly in memory so every bare-metal ARM64 instruction, stack frame, branch,
//! bitfield, arena, and IEEE-754 FP64 op is verified in `cargo test`.

#[derive(Debug, Clone, Copy, Default)]
struct Nzcv {
    n: bool,
    z: bool,
    c: bool,
    v: bool,
}

impl Nzcv {
    fn set_sub64(&mut self, a: u64, b: u64) {
        let res = a.wrapping_sub(b);
        self.n = (res as i64) < 0;
        self.z = res == 0;
        self.c = a >= b; // ARM64: C=1 means NOT borrow
        let sa = a as i64;
        let sb = b as i64;
        let sr = res as i64;
        self.v = ((sa ^ sb) & (sa ^ sr)) < 0;
    }

    fn set_fcmp(&mut self, a: f64, b: f64) {
        if a.is_nan() || b.is_nan() {
            // ARM64 unordered: N=0, Z=0, C=1, V=1
            self.n = false;
            self.z = false;
            self.c = true;
            self.v = true;
        } else if a == b {
            // Equal: N=0, Z=1, C=1, V=0
            self.n = false;
            self.z = true;
            self.c = true;
            self.v = false;
        } else if a < b {
            // Less than: N=1, Z=0, C=0, V=0
            self.n = true;
            self.z = false;
            self.c = false;
            self.v = false;
        } else {
            // Greater than: N=0, Z=0, C=1, V=0
            self.n = false;
            self.z = false;
            self.c = true;
            self.v = false;
        }
    }

    fn holds(&self, cond: u32) -> bool {
        let base = match cond & 0xE {
            0x0 => self.z,                        // EQ / NE
            0x2 => self.c,                        // CS / CC
            0x4 => self.n,                        // MI / PL
            0x6 => self.v,                        // VS / VC
            0x8 => self.c && !self.z,             // HI / LS
            0xA => self.n == self.v,              // GE / LT
            0xC => !self.z && (self.n == self.v), // GT / LE
            _ => true,                            // AL / NV
        };
        if (cond & 1) == 1 && (cond & 0xE) != 0xE {
            !base
        } else {
            base
        }
    }
}

fn sext(val: u32, bits: u32) -> i64 {
    let shift = 64 - bits;
    ((u64::from(val) << shift) as i64) >> shift
}

/// Executes a freestanding ARM64 image starting at PC = 0 until `WFI` (`0xD503_207F`),
/// returning the 64-bit signed integer in `x0`.
pub fn execute_freestanding_arm64(image: &[u8], max_steps: usize) -> Result<i64, String> {
    execute(image, 0, false, max_steps)
}

/// Run the PE entry stub through its return to the Windows loader.
pub fn execute_windows_arm64_pe(pe: &[u8], max_steps: usize) -> Result<i64, String> {
    let (text, _, entry) = crate::pe::load(pe, crate::pe::ARM64)?;
    execute(text, entry, true, max_steps)
}

fn execute(image: &[u8], entry: usize, windows: bool, max_steps: usize) -> Result<i64, String> {
    const MEM_SIZE: usize = 512 * 1024; // 512 KiB flat SRAM
    if image.len() > MEM_SIZE / 2 {
        return Err(format!("ARM64 image too large ({} bytes)", image.len()));
    }
    let mut mem = vec![0u8; MEM_SIZE];
    mem[..image.len()].copy_from_slice(image);

    let mut x = [0u64; 31];
    let mut sp: u64 = (MEM_SIZE - 16) as u64;
    let mut d = [0f64; 32];
    let mut flags = Nzcv::default();
    let mut pc = entry as u64;
    if windows {
        x[30] = u64::MAX;
        d[8..12].copy_from_slice(&[8.0, 9.0, 10.0, 11.0]);
    }

    let read_x_zr = |regs: &[u64; 31], r: usize| -> u64 {
        if r == 31 {
            0
        } else {
            regs[r]
        }
    };
    let read_x_sp = |regs: &[u64; 31], sp_v: u64, r: usize| -> u64 {
        if r == 31 {
            sp_v
        } else {
            regs[r]
        }
    };
    let read_u64 = |m: &[u8], addr: u64| -> Result<u64, String> {
        let a = addr as usize;
        if a + 8 > m.len() {
            return Err(format!("ARM64 memory read OOB at 0x{addr:x}"));
        }
        Ok(u64::from_le_bytes(m[a..a + 8].try_into().unwrap()))
    };
    let write_u64 = |m: &mut [u8], addr: u64, val: u64| -> Result<(), String> {
        let a = addr as usize;
        if a + 8 > m.len() {
            return Err(format!("ARM64 memory write OOB at 0x{addr:x}"));
        }
        m[a..a + 8].copy_from_slice(&val.to_le_bytes());
        Ok(())
    };

    for _ in 0..max_steps {
        let p = pc as usize;
        if p + 4 > mem.len() {
            return Err(format!("ARM64 PC out of bounds: 0x{pc:x}"));
        }
        let w = u32::from_le_bytes(mem[p..p + 4].try_into().unwrap());
        let mut next_pc = pc.wrapping_add(4);

        // WFI -> clean bare-metal halt with return result in x0
        if !windows && w == 0xD503_207F {
            return Ok(x[0] as i64);
        }
        // NOP
        if w == 0xD503_201F {
            pc = next_pc;
            continue;
        }
        // RET (x30)
        if w == 0xD65F_03C0 {
            if windows && x[30] == u64::MAX {
                if sp != (MEM_SIZE - 16) as u64 || d[8..12] != [8.0, 9.0, 10.0, 11.0] {
                    return Err(
                        "Windows ARM64 entry did not restore the caller's stack or FP registers"
                            .into(),
                    );
                }
                return Ok(x[0] as i64);
            }
            next_pc = x[30];
            pc = next_pc;
            continue;
        }
        // Extended-register SP adjust (`sub sp, sp, x16` / `add sp, sp, x16`)
        if w == 0xCB30_63FF {
            sp = sp.wrapping_sub(x[16]);
            pc = next_pc;
            continue;
        }
        if w == 0x8B30_63FF {
            sp = sp.wrapping_add(x[16]);
            pc = next_pc;
            continue;
        }

        let rd = (w & 0x1F) as usize;
        let rn = ((w >> 5) & 0x1F) as usize;
        let rm = ((w >> 16) & 0x1F) as usize;

        // BL imm26
        if (w & 0xFC00_0000) == 0x9400_0000 {
            let off = sext(w & 0x03FF_FFFF, 26) * 4;
            x[30] = next_pc;
            next_pc = (pc as i64).wrapping_add(off) as u64;
        }
        // B imm26
        else if (w & 0xFC00_0000) == 0x1400_0000 {
            let off = sext(w & 0x03FF_FFFF, 26) * 4;
            next_pc = (pc as i64).wrapping_add(off) as u64;
        }
        // B.cond imm19
        else if (w & 0xFF00_0010) == 0x5400_0000 {
            let cond = w & 0xF;
            if flags.holds(cond) {
                let off = sext((w >> 5) & 0x7FFFF, 19) * 4;
                next_pc = (pc as i64).wrapping_add(off) as u64;
            }
        }
        // CBZ / CBNZ 64-bit
        else if (w & 0xFE00_0000) == 0xB400_0000 {
            let is_cbnz = ((w >> 24) & 1) == 1;
            let val = read_x_zr(&x, rd);
            if (is_cbnz && val != 0) || (!is_cbnz && val == 0) {
                let off = sext((w >> 5) & 0x7FFFF, 19) * 4;
                next_pc = (pc as i64).wrapping_add(off) as u64;
            }
        }
        // ADR
        else if (w & 0x9F00_0000) == 0x1000_0000 {
            let immlo = (w >> 29) & 0x3;
            let immhi = (w >> 5) & 0x7FFFF;
            let off = sext((immhi << 2) | immlo, 21);
            if rd < 31 {
                x[rd] = (pc as i64).wrapping_add(off) as u64;
            }
        }
        // MOVZ 64-bit
        else if (w & 0xFF80_0000) == 0xD280_0000 {
            let hw = (w >> 21) & 0x3;
            let imm16 = u64::from((w >> 5) & 0xFFFF);
            if rd < 31 {
                x[rd] = imm16 << (hw * 16);
            }
        }
        // MOVK 64-bit
        else if (w & 0xFF80_0000) == 0xF280_0000 {
            let hw = (w >> 21) & 0x3;
            let imm16 = u64::from((w >> 5) & 0xFFFF);
            if rd < 31 {
                let mask = !(0xFFFFu64 << (hw * 16));
                x[rd] = (x[rd] & mask) | (imm16 << (hw * 16));
            }
        }
        // ADD / SUB / SUBS immediate (64-bit)
        else if (w & 0x9F00_0000) == 0x9100_0000 {
            let is_sub = ((w >> 30) & 1) == 1;
            let set_flags = ((w >> 29) & 1) == 1;
            let sh = ((w >> 22) & 1) * 12;
            let imm = u64::from((w >> 10) & 0xFFF) << sh;
            let lhs = read_x_sp(&x, sp, rn);
            let res = if is_sub {
                if set_flags {
                    flags.set_sub64(lhs, imm);
                }
                lhs.wrapping_sub(imm)
            } else {
                lhs.wrapping_add(imm)
            };
            if set_flags {
                if rd < 31 {
                    x[rd] = res;
                }
            } else if rd == 31 {
                sp = res;
            } else {
                x[rd] = res;
            }
        }
        // AND / ORR / EOR / ANDS (TST) 64-bit bitmask immediate (`DecodeBitMasks`)
        else if (w & 0x9F80_0000) == 0x9200_0000 {
            let opc = (w >> 29) & 0x3;
            let n_bit = (w >> 22) & 1;
            let immr = (w >> 16) & 0x3F;
            let imms = (w >> 10) & 0x3F;
            let mask = crate::arm64::decode_arm64_logical_imm(n_bit, immr, imms).unwrap_or(0);
            let src = read_x_zr(&x, rn);
            let res = match opc {
                0 | 3 => src & mask,
                1 => src | mask,
                2 => src ^ mask,
                _ => src & mask,
            };
            if opc == 3 {
                flags.n = (res as i64) < 0;
                flags.z = res == 0;
                flags.c = false;
                flags.v = false;
            }
            if rd < 31 {
                x[rd] = res;
            }
        }
        // UBFM 64-bit (LSR / LSL / UBFX)
        else if (w & 0xFFC0_0000) == 0xD340_0000 {
            let immr = (w >> 16) & 0x3F;
            let imms = (w >> 10) & 0x3F;
            let src = read_x_zr(&x, rn);
            let res = if imms >= immr {
                let width = imms - immr + 1;
                let mask = if width >= 64 {
                    u64::MAX
                } else {
                    (1u64 << width) - 1
                };
                (src >> immr) & mask
            } else {
                let width = imms + 1;
                let mask = if width >= 64 {
                    u64::MAX
                } else {
                    (1u64 << width) - 1
                };
                (src & mask) << (64 - immr)
            };
            if rd < 31 {
                x[rd] = res;
            }
        }
        // STP / LDP 64-bit signed offset
        else if matches!(w & 0xFF80_0000, 0xA900_0000 | 0x6D00_0000) {
            let is_load = ((w >> 22) & 1) == 1;
            let rt2 = ((w >> 10) & 0x1F) as usize;
            let imm7 = sext((w >> 15) & 0x7F, 7) * 8;
            let base = (read_x_sp(&x, sp, rn) as i64).wrapping_add(imm7) as u64;
            if w & 0x0400_0000 != 0 {
                if is_load {
                    d[rd] = f64::from_bits(read_u64(&mem, base)?);
                    d[rt2] = f64::from_bits(read_u64(&mem, base + 8)?);
                } else {
                    write_u64(&mut mem, base, d[rd].to_bits())?;
                    write_u64(&mut mem, base + 8, d[rt2].to_bits())?;
                }
            } else if is_load {
                let v1 = read_u64(&mem, base)?;
                let v2 = read_u64(&mem, base + 8)?;
                if rd < 31 {
                    x[rd] = v1;
                }
                if rt2 < 31 {
                    x[rt2] = v2;
                }
            } else {
                write_u64(&mut mem, base, read_x_zr(&x, rd))?;
                write_u64(&mut mem, base + 8, read_x_zr(&x, rt2))?;
            }
        }
        // STR / LDR 64-bit unsigned offset
        else if (w & 0xFFC0_0000) == 0xF900_0000 || (w & 0xFFC0_0000) == 0xF940_0000 {
            let is_load = ((w >> 22) & 1) == 1;
            let off = u64::from((w >> 10) & 0xFFF) * 8;
            let addr = read_x_sp(&x, sp, rn).wrapping_add(off);
            if is_load {
                let v = read_u64(&mem, addr)?;
                if rd < 31 {
                    x[rd] = v;
                }
            } else {
                write_u64(&mut mem, addr, read_x_zr(&x, rd))?;
            }
        }
        // STUR / LDUR 64-bit unscaled signed 9-bit offset (`[Xn, #simm9]`)
        else if (w & 0xFFA0_0C00) == 0xF800_0000 {
            let is_load = ((w >> 22) & 1) == 1;
            let imm9 = sext((w >> 12) & 0x1FF, 9);
            let addr = (read_x_sp(&x, sp, rn) as i64).wrapping_add(imm9) as u64;
            if is_load {
                let v = read_u64(&mem, addr)?;
                if rd < 31 {
                    x[rd] = v;
                }
            } else {
                write_u64(&mut mem, addr, read_x_zr(&x, rd))?;
            }
        }
        // CSNEG 64-bit (`csneg Xd, Xn, Xm, cond`)
        else if (w & 0xFFE0_0C00) == 0xDA80_0400 {
            let cond = (w >> 12) & 0xF;
            let res = if flags.holds(cond) {
                read_x_zr(&x, rn)
            } else {
                read_x_zr(&x, rm).wrapping_neg()
            };
            if rd < 31 {
                x[rd] = res;
            }
        }
        // STR / LDR 64-bit register offset (`[Xn, Xm]` or `[Xn, Xm, lsl #3]`)
        else if (w & 0xFFA0_0C00) == 0xF820_0800 {
            let is_load = ((w >> 22) & 1) == 1;
            let scale = if ((w >> 12) & 1) == 1 { 3 } else { 0 };
            let off = read_x_zr(&x, rm) << scale;
            let addr = read_x_sp(&x, sp, rn).wrapping_add(off);
            if is_load {
                let v = read_u64(&mem, addr)?;
                if rd < 31 {
                    x[rd] = v;
                }
            } else {
                write_u64(&mut mem, addr, read_x_zr(&x, rd))?;
            }
        }
        // ADD / SUB / SUBS shifted register (64-bit)
        else if (w & 0x9F20_0000) == 0x8B00_0000 {
            let is_sub = ((w >> 30) & 1) == 1;
            let set_flags = ((w >> 29) & 1) == 1;
            let shift_type = (w >> 22) & 0x3;
            let imm6 = (w >> 10) & 0x3F;
            let a = read_x_zr(&x, rn);
            let raw_b = read_x_zr(&x, rm);
            let b = match shift_type {
                0 => raw_b.wrapping_shl(imm6),
                1 => raw_b.wrapping_shr(imm6),
                2 => ((raw_b as i64).wrapping_shr(imm6)) as u64,
                _ => raw_b,
            };
            let res = if is_sub {
                if set_flags {
                    flags.set_sub64(a, b);
                }
                a.wrapping_sub(b)
            } else {
                a.wrapping_add(b)
            };
            if rd < 31 {
                x[rd] = res;
            }
        }
        // AND / BIC / ORR / ORN / EOR / EON / ANDS / BICS shifted register (64-bit)
        else if (w & 0x9F00_0000) == 0x8A00_0000 {
            let opc = (w >> 29) & 0x3;
            let inv = ((w >> 21) & 1) == 1;
            let shift_type = (w >> 22) & 0x3;
            let imm6 = (w >> 10) & 0x3F;
            let a = read_x_zr(&x, rn);
            let raw_b = read_x_zr(&x, rm);
            let sh_b = match shift_type {
                0 => raw_b.wrapping_shl(imm6),
                1 => raw_b.wrapping_shr(imm6),
                2 => ((raw_b as i64).wrapping_shr(imm6)) as u64,
                _ => raw_b.rotate_right(imm6),
            };
            let b = if inv { !sh_b } else { sh_b };
            let res = match opc {
                0 | 3 => a & b,
                1 => a | b,
                2 => a ^ b,
                _ => a & b,
            };
            if opc == 3 {
                flags.n = (res as i64) < 0;
                flags.z = res == 0;
                flags.c = false;
                flags.v = false;
            }
            if rd < 31 {
                x[rd] = res;
            }
        }
        // SDIV / LSLV / LSRV (64-bit data processing 2-source)
        else if (w & 0xFFE0_0000) == 0x9AC0_0000 {
            let op2 = (w >> 10) & 0x3F;
            let a = read_x_zr(&x, rn);
            let b = read_x_zr(&x, rm);
            let res = match op2 {
                0x02 => a.checked_div(b).unwrap_or(0), // UDIV
                0x03 => {
                    // SDIV
                    if b == 0 {
                        0
                    } else {
                        (a as i64).wrapping_div(b as i64) as u64
                    }
                }
                0x08 => a.wrapping_shl((b & 63) as u32), // LSLV
                0x09 => a.wrapping_shr((b & 63) as u32), // LSRV
                0x0A => ((a as i64).wrapping_shr((b & 63) as u32)) as u64, // ASRV
                _ => return Err(format!("unsupported ARM64 2-src op2=0x{op2:x} (0x{w:08x})")),
            };
            if rd < 31 {
                x[rd] = res;
            }
        }
        // MADD / MSUB (64-bit)
        else if (w & 0xFFE0_0000) == 0x9B00_0000 {
            let o0 = (w >> 15) & 1;
            let ra = ((w >> 10) & 0x1F) as usize;
            let prod = read_x_zr(&x, rn).wrapping_mul(read_x_zr(&x, rm));
            let acc = read_x_zr(&x, ra);
            let res = if o0 == 0 {
                acc.wrapping_add(prod)
            } else {
                acc.wrapping_sub(prod)
            };
            if rd < 31 {
                x[rd] = res;
            }
        }
        // CSEL / CSINC (including CSET)
        else if (w & 0xFFE0_0800) == 0x9A80_0000 {
            let cond = (w >> 12) & 0xF;
            let is_inc = ((w >> 10) & 1) == 1;
            let res = if flags.holds(cond) {
                read_x_zr(&x, rn)
            } else {
                let v = read_x_zr(&x, rm);
                if is_inc {
                    v.wrapping_add(1)
                } else {
                    v
                }
            };
            if rd < 31 {
                x[rd] = res;
            }
        }
        // FP64 <-> GPR conversions & moves
        else if (w & 0xFFFF_FC00) == 0x9E67_0000 {
            // FMOV Dd, Xn
            d[rd] = f64::from_bits(read_x_zr(&x, rn));
        } else if (w & 0xFFFF_FC00) == 0x9E66_0000 {
            // FMOV Xd, Dn
            if rd < 31 {
                x[rd] = d[rn].to_bits();
            }
        } else if (w & 0xFFFF_FC00) == 0x9E62_0000 {
            // SCVTF Dd, Xn
            d[rd] = (read_x_zr(&x, rn) as i64) as f64;
        } else if (w & 0xFFFF_FC00) == 0x9E78_0000 {
            // FCVTZS Xd, Dn
            if rd < 31 {
                x[rd] = (d[rn] as i64) as u64;
            }
        } else if (w & 0xFFFF_FC00) == 0x1E61_4000 {
            // FNEG Dd, Dn
            d[rd] = -d[rn];
        } else if (w & 0xFFE0_FC1F) == 0x1E60_2000 {
            // FCMP Dn, Dm
            flags.set_fcmp(d[rn], d[rm]);
        } else if (w & 0xFFE0_8000) == 0x1F40_0000 {
            // FMADD Dd, Dn, Dm, Da -> Dn * Dm + Da (single rounding)
            let ra = ((w >> 10) & 0x1F) as usize;
            d[rd] = d[rn].mul_add(d[rm], d[ra]);
        } else if (w & 0xFFE0_0C00) == 0x1E60_0800 {
            // FP64 arithmetic: FMUL (0), FDIV (1), FADD (2), FSUB (3)
            let op = (w >> 12) & 0x3;
            d[rd] = match op {
                0 => d[rn] * d[rm],
                1 => d[rn] / d[rm],
                2 => d[rn] + d[rm],
                3 => d[rn] - d[rm],
                _ => unreachable!(),
            };
        } else if (w & 0xFF80_0000) == 0x5280_0000 {
            // MOVZ Wd, #imm16, LSL #(hw*16)
            let imm16 = ((w >> 5) & 0xFFFF) as u64;
            let hw = ((w >> 21) & 0x3) as u64;
            if rd != 31 {
                x[rd] = (imm16 << (hw * 16)) & 0xFFFF_FFFF;
            }
        } else if (w & 0xFFC0_0000) == 0x3900_0000 {
            // STRB Wt, [Xn, #imm12]
            let imm12 = ((w >> 10) & 0xFFF) as u64;
            let base = if rn == 31 { sp } else { x[rn] };
            let addr = base.wrapping_add(imm12) as usize;
            let val = if rd == 31 { 0 } else { (x[rd] & 0xFF) as u8 };
            if addr < mem.len() {
                mem[addr] = val;
            }
        } else if (w & 0xFFE0_8000) == 0x9B00_8000 {
            // MSUB Xd, Xn, Xm, Xa -> Xa - Xn * Xm
            let ra = ((w >> 10) & 0x1F) as usize;
            let a = if rn == 31 { 0 } else { x[rn] };
            let b = if rm == 31 { 0 } else { x[rm] };
            let acc = if ra == 31 { 0 } else { x[ra] };
            if rd != 31 {
                x[rd] = acc.wrapping_sub(a.wrapping_mul(b));
            }
        } else if w == 0xD400_0001 {
            // SVC #0 (Linux/freestanding syscall: treat write(1, buf, len) as succeeding with x0 = x2)
            if x[8] == 64 {
                x[0] = x[2];
            }
        } else {
            return Err(format!(
                "unsupported ARM64 instruction 0x{w:08x} at pc=0x{pc:x}"
            ));
        }

        pc = next_pc;
    }

    Err(format!(
        "ARM64 emulator exceeded {max_steps} instruction steps"
    ))
}
