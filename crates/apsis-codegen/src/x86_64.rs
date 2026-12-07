//! Native `x86_64` (AMD64 System V ABI) machine code encoder & static `ELF64` (`linux-x86_64`) linker.
//! Zero LLVM, zero `ld` — directly emits x86_64 REX.W machine code and static ELF64 executables.

use std::collections::BTreeMap;
use apsis_ir::{BlockId, IrFunction, IrModule, OpCode, ValueId};

struct X86CallPatch {
    disp32_off: usize,
    next_rip: usize,
    target_fn: String,
}

struct X86BranchPatch {
    disp32_off: usize,
    next_rip: usize,
    target_bb: BlockId,
}

pub fn emit_linux_x86_64_elf(module: &IrModule) -> Result<Vec<u8>, String> {
    let mut text = Vec::new();
    let mut fn_offsets: BTreeMap<String, usize> = BTreeMap::new();
    let mut call_patches: Vec<X86CallPatch> = Vec::new();

    // Prepend 14-byte `_start` stub:
    //   call main        (E8 disp32 — 5 bytes)
    //   mov rdi, rax     (48 89 C7  — 3 bytes)
    //   mov eax, 60      (B8 3C000000 — 5 bytes, Linux x86_64 SYS_exit)
    //   syscall          (0F 05 — 2 bytes) -> total 15 bytes
    text.push(0xE8);
    let start_disp_off = text.len();
    text.extend_from_slice(&0i32.to_le_bytes());
    let start_next_rip = text.len();
    text.extend_from_slice(&[0x48, 0x89, 0xC7]); // mov rdi, rax
    text.push(0xB8);
    text.extend_from_slice(&60u32.to_le_bytes()); // mov eax, 60
    text.extend_from_slice(&[0x0F, 0x05]);        // syscall

    call_patches.push(X86CallPatch {
        disp32_off: start_disp_off,
        next_rip: start_next_rip,
        target_fn: "main".to_string(),
    });

    for f in &module.functions {
        fn_offsets.insert(f.name.clone(), text.len());
        compile_fn_x86_64(f, &mut text, &mut call_patches);
    }

    if !fn_offsets.contains_key("main") {
        return Err("module has no `main` function for executable entrypoint".to_string());
    }

    for cp in call_patches {
        let Some(&target_off) = fn_offsets.get(&cp.target_fn) else {
            return Err(format!("undefined x86_64 symbol `{}`", cp.target_fn));
        };
        let rel = (target_off as i64) - (cp.next_rip as i64);
        text[cp.disp32_off..cp.disp32_off + 4].copy_from_slice(&(rel as i32).to_le_bytes());
    }

    let base_vaddr: u64 = 0x0040_0000;
    let ehdr_size: u64 = 64;
    let phdr_size: u64 = 56;
    let code_offset: u64 = ehdr_size + phdr_size;
    let entry_vaddr: u64 = base_vaddr + code_offset;
    let total_size: u64 = code_offset + (text.len() as u64);

    let mut elf = Vec::with_capacity(total_size as usize);
    elf.extend_from_slice(b"\x7FELF");
    elf.push(2); // ELFCLASS64
    elf.push(1); // ELFDATA2LSB
    elf.push(1); // EV_CURRENT
    elf.push(0); // SYSV
    elf.extend_from_slice(&[0u8; 8]);
    elf.extend_from_slice(&2u16.to_le_bytes());  // ET_EXEC
    elf.extend_from_slice(&62u16.to_le_bytes()); // EM_X86_64 (62)
    elf.extend_from_slice(&1u32.to_le_bytes());
    elf.extend_from_slice(&entry_vaddr.to_le_bytes());
    elf.extend_from_slice(&ehdr_size.to_le_bytes());
    elf.extend_from_slice(&0u64.to_le_bytes());
    elf.extend_from_slice(&0u32.to_le_bytes());
    elf.extend_from_slice(&(ehdr_size as u16).to_le_bytes());
    elf.extend_from_slice(&(phdr_size as u16).to_le_bytes());
    elf.extend_from_slice(&1u16.to_le_bytes());
    elf.extend_from_slice(&0u16.to_le_bytes());
    elf.extend_from_slice(&0u16.to_le_bytes());
    elf.extend_from_slice(&0u16.to_le_bytes());

    elf.extend_from_slice(&1u32.to_le_bytes()); // PT_LOAD
    elf.extend_from_slice(&5u32.to_le_bytes()); // PF_R | PF_X
    elf.extend_from_slice(&0u64.to_le_bytes());
    elf.extend_from_slice(&base_vaddr.to_le_bytes());
    elf.extend_from_slice(&base_vaddr.to_le_bytes());
    elf.extend_from_slice(&total_size.to_le_bytes());
    elf.extend_from_slice(&total_size.to_le_bytes());
    elf.extend_from_slice(&0x1000u64.to_le_bytes());

    elf.extend_from_slice(&text);
    Ok(elf)
}

fn compile_fn_x86_64(
    f: &IrFunction,
    code: &mut Vec<u8>,
    call_patches: &mut Vec<X86CallPatch>,
) {
    // System V AMD64 arg regs: rdi, rsi, rdx, rcx, r8, r9
    let total_qwords = ((f.num_locals as usize) + f.ops.len()).div_ceil(2) * 2;
    let frame_bytes = (total_qwords * 8) as i32;

    let slot_disp = |s: u32| -> i32 { -(((s + 1) * 8) as i32) };
    let val_disp = |v: ValueId| -> i32 { -(((f.num_locals + v + 1) * 8) as i32) };

    // push rbp; mov rbp, rsp; sub rsp, frame_bytes
    code.push(0x55);
    code.extend_from_slice(&[0x48, 0x89, 0xE5]);
    code.extend_from_slice(&[0x48, 0x81, 0xEC]);
    code.extend_from_slice(&frame_bytes.to_le_bytes());

    // Spill up to 6 incoming System V parameter registers into their Param stack slots
    // Reg encoding `(rex_r, modrm_reg)`: rdi=(0,7), rsi=(0,6), rdx=(0,2), rcx=(0,1), r8=(1,0), r9=(1,1)
    let arg_regs: [(u8, u8); 6] = [(0, 7), (0, 6), (0, 2), (0, 1), (1, 0), (1, 1)];
    for &vid in &f.blocks[0].insts {
        let op = f.ops[vid as usize];
        if op.opcode == OpCode::Param && (op.a as usize) < arg_regs.len() {
            let (rex_r, reg_bits) = arg_regs[op.a as usize];
            emit_store_rbp(code, rex_r, reg_bits, val_disp(vid));
        }
    }

    let mut bb_starts: BTreeMap<BlockId, usize> = BTreeMap::new();
    let mut br_patches: Vec<X86BranchPatch> = Vec::new();

    for bb in &f.blocks {
        bb_starts.insert(bb.id, code.len());
        for &vid in &bb.insts {
            let op = f.ops[vid as usize];
            match op.opcode {
                OpCode::Nop | OpCode::Param => {}
                OpCode::ConstInt => {
                    let imm = f.int_pool[op.a as usize];
                    code.extend_from_slice(&[0x48, 0xB8]); // movabs rax, imm64
                    code.extend_from_slice(&imm.to_le_bytes());
                    emit_store_rax_rbp(code, val_disp(vid));
                }
                OpCode::ConstBool => {
                    let imm = i64::from(op.a != 0);
                    code.extend_from_slice(&[0x48, 0xB8]);
                    code.extend_from_slice(&imm.to_le_bytes());
                    emit_store_rax_rbp(code, val_disp(vid));
                }
                OpCode::Move => {
                    if op.flags == 0 {
                        emit_load_rax_rbp(code, val_disp(op.b));
                        emit_store_rax_rbp(code, slot_disp(op.a));
                        emit_store_rax_rbp(code, val_disp(vid));
                    } else {
                        emit_load_rax_rbp(code, slot_disp(op.a));
                        emit_store_rax_rbp(code, val_disp(vid));
                    }
                }
                OpCode::Neg => {
                    emit_load_rax_rbp(code, val_disp(op.a));
                    code.extend_from_slice(&[0x48, 0xF7, 0xD8]); // neg rax
                    emit_store_rax_rbp(code, val_disp(vid));
                }
                OpCode::Add | OpCode::Sub | OpCode::Mul | OpCode::Div | OpCode::Rem => {
                    emit_load_rax_rbp(code, val_disp(op.a));
                    emit_load_rcx_rbp(code, val_disp(op.b));
                    match op.opcode {
                        OpCode::Add => code.extend_from_slice(&[0x48, 0x01, 0xC8]), // add rax, rcx
                        OpCode::Sub => code.extend_from_slice(&[0x48, 0x29, 0xC8]), // sub rax, rcx
                        OpCode::Mul => code.extend_from_slice(&[0x48, 0x0F, 0xAF, 0xC1]), // imul rax, rcx
                        OpCode::Div => {
                            code.extend_from_slice(&[0x48, 0x99]); // cqo
                            code.extend_from_slice(&[0x48, 0xF7, 0xF9]); // idiv rcx
                        }
                        OpCode::Rem => {
                            code.extend_from_slice(&[0x48, 0x99]); // cqo
                            code.extend_from_slice(&[0x48, 0xF7, 0xF9]); // idiv rcx
                            code.extend_from_slice(&[0x48, 0x89, 0xD0]); // mov rax, rdx
                        }
                        _ => {}
                    }
                    emit_store_rax_rbp(code, val_disp(vid));
                }
                OpCode::Eq | OpCode::NotEq | OpCode::Lt | OpCode::LtEq | OpCode::Gt | OpCode::GtEq => {
                    emit_load_rax_rbp(code, val_disp(op.a));
                    emit_load_rcx_rbp(code, val_disp(op.b));
                    code.extend_from_slice(&[0x48, 0x39, 0xC8]); // cmp rax, rcx
                    let setcc = match op.opcode {
                        OpCode::Eq => 0x94,
                        OpCode::NotEq => 0x95,
                        OpCode::Lt => 0x9C,
                        OpCode::GtEq => 0x9D,
                        OpCode::LtEq => 0x9E,
                        OpCode::Gt => 0x9F,
                        _ => 0x94,
                    };
                    code.extend_from_slice(&[0x0F, setcc, 0xC0]); // setcc al
                    code.extend_from_slice(&[0x48, 0x0F, 0xB6, 0xC0]); // movzx rax, al
                    emit_store_rax_rbp(code, val_disp(vid));
                }
                OpCode::Call => {
                    let c = &f.calls[op.a as usize];
                    for (i, &avid) in c.args.iter().take(6).enumerate() {
                        let (rex_r, reg_bits) = arg_regs[i];
                        emit_load_rbp(code, rex_r, reg_bits, val_disp(avid));
                    }
                    code.push(0xE8); // call rel32
                    let disp_off = code.len();
                    code.extend_from_slice(&0i32.to_le_bytes());
                    call_patches.push(X86CallPatch {
                        disp32_off: disp_off,
                        next_rip: code.len(),
                        target_fn: c.callee.clone(),
                    });
                    emit_store_rax_rbp(code, val_disp(vid));
                }
                OpCode::Jump => {
                    code.push(0xE9); // jmp rel32
                    let disp_off = code.len();
                    code.extend_from_slice(&0i32.to_le_bytes());
                    br_patches.push(X86BranchPatch {
                        disp32_off: disp_off,
                        next_rip: code.len(),
                        target_bb: op.a,
                    });
                }
                OpCode::BranchIf => {
                    let br = &f.branches[op.a as usize];
                    emit_load_rax_rbp(code, val_disp(br.cond));
                    code.extend_from_slice(&[0x48, 0x85, 0xC0]); // test rax, rax
                    code.extend_from_slice(&[0x0F, 0x84]); // je else_bb (rel32)
                    let else_disp = code.len();
                    code.extend_from_slice(&0i32.to_le_bytes());
                    br_patches.push(X86BranchPatch {
                        disp32_off: else_disp,
                        next_rip: code.len(),
                        target_bb: br.else_bb,
                    });
                    code.push(0xE9); // jmp then_bb
                    let then_disp = code.len();
                    code.extend_from_slice(&0i32.to_le_bytes());
                    br_patches.push(X86BranchPatch {
                        disp32_off: then_disp,
                        next_rip: code.len(),
                        target_bb: br.then_bb,
                    });
                }
                OpCode::Ret => {
                    emit_load_rax_rbp(code, val_disp(op.a));
                    code.push(0xC9); // leave
                    code.push(0xC3); // ret
                }
                OpCode::RetVoid => {
                    code.extend_from_slice(&[0x48, 0x31, 0xC0]); // xor rax, rax
                    code.push(0xC9);
                    code.push(0xC3);
                }
                _ => {}
            }
        }
    }

    for bp in br_patches {
        let target_off = bb_starts[&bp.target_bb];
        let rel = (target_off as i64) - (bp.next_rip as i64);
        code[bp.disp32_off..bp.disp32_off + 4].copy_from_slice(&(rel as i32).to_le_bytes());
    }
}

fn emit_load_rax_rbp(code: &mut Vec<u8>, disp: i32) {
    emit_load_rbp(code, 0, 0, disp);
}

fn emit_load_rcx_rbp(code: &mut Vec<u8>, disp: i32) {
    emit_load_rbp(code, 0, 1, disp);
}

fn emit_store_rax_rbp(code: &mut Vec<u8>, disp: i32) {
    emit_store_rbp(code, 0, 0, disp);
}

fn emit_load_rbp(code: &mut Vec<u8>, rex_r: u8, reg_bits: u8, disp: i32) {
    code.push(0x48 | (rex_r << 2));
    code.push(0x8B); // mov reg, [rbp + disp32]
    code.push(0x85 | (reg_bits << 3));
    code.extend_from_slice(&disp.to_le_bytes());
}

fn emit_store_rbp(code: &mut Vec<u8>, rex_r: u8, reg_bits: u8, disp: i32) {
    code.push(0x48 | (rex_r << 2));
    code.push(0x89); // mov [rbp + disp32], reg
    code.push(0x85 | (reg_bits << 3));
    code.extend_from_slice(&disp.to_le_bytes());
}
