//! Direct z/Architecture AMODE 31 integer code for the z/OS binder.
//! R1 addresses the work area, R2:R3 form the dividend pair, R4 holds
//! the right operand and R6 links internal calls. All branches are relative.
mod goff;

use apsis_ir::{IrFunction, IrModule, IrType, OpCode};
use std::collections::BTreeMap;
use std::fmt::Write;

pub const DEFAULT_MEMBER: &str = "APSMAIN";
const HEADER: usize = 56; // length, version, result, full-width saves R2..R6
const LIMIT: usize = 1 << 19; // positive range of signed RXY displacement
pub struct Object {
    pub bytes: Vec<u8>,
    pub area_bytes: usize,
    pub copybook: Option<String>,
}

pub fn valid_name(name: &str) -> bool {
    name.len() <= 8
        && name.starts_with(|c: char| c.is_ascii_uppercase())
        && name
            .bytes()
            .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit())
}

pub fn binder_jcl(member: &str, hlq: &str, callable: bool) -> Result<String, String> {
    if !valid_name(member) || hlq.len() > 39 || !hlq.split('.').all(valid_name) {
        return Err("use uppercase dataset qualifiers and member names of 1-8 alphanumerics starting with a letter".into());
    }
    let reuse = if callable { "RENT" } else { "REUS" };
    let mut text=format!("//APSBIND JOB\n//BIND EXEC PGM=IEWL,PARM='LIST,MAP,AMODE=31,RMODE=ANY,{reuse}'\n//SYSPRINT DD SYSOUT=*\n//SYSUT1 DD UNIT=SYSDA,SPACE=(TRK,(5,5))\n//SYSLMOD DD DSN={hlq}.LOAD,DISP=SHR\n//SYSLIN DD DSN={hlq}.OBJ({member}),\n//             DISP=SHR\n//       DD *\n ENTRY {member}\n NAME {member}\n/*\n");
    if !callable {
        writeln!(
            text,
            "//RUN EXEC PGM={member},COND=(0,NE,BIND)\n//STEPLIB DD DSN={hlq}.LOAD,DISP=SHR"
        )
        .unwrap();
    }
    Ok(text)
}

fn copybook(member: &str, argc: usize, size: usize) -> String {
    let mut src=format!("       01  {member}-AREA.\n           05 {member}-LEN PIC S9(9) COMP-5 VALUE {size}.\n           05 {member}-VERSION PIC S9(9) COMP-5 VALUE 1.\n           05 {member}-RESULT PIC S9(18) COMP-5.\n           05 FILLER PIC X(40).\n");
    for i in 1..=argc {
        writeln!(src, "           05 {member}-ARG-{i} PIC S9(18) COMP-5.").unwrap();
    }
    writeln!(
        src,
        "           05 FILLER PIC X({}).",
        size - HEADER - 8 * argc
    )
    .unwrap();
    src
}

// Every reachable function has its own fixed offsets. The call graph must
// be acyclic, so invoking a callee can never overwrite a live caller frame.
pub(super) fn frame_bytes(f: &IrFunction) -> usize {
    8 * (f.params.len() + 1 + f.num_locals as usize + f.ops.len())
}

#[derive(Clone, Copy)]
struct Frame {
    args: usize,
    link: usize,
    slots: usize,
    values: usize,
}
impl Frame {
    fn new(base: usize, f: &IrFunction) -> Self {
        let link = base + 8 * f.params.len();
        let slots = link + 8;
        Self {
            args: base,
            link,
            slots,
            values: slots + 8 * f.num_locals as usize,
        }
    }
    fn value(self, n: u32) -> usize {
        self.values + 8 * n as usize
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Label {
    Function(usize),
    Block(usize, u32),
    Arithmetic,
    BadArea,
    Restore,
    Return,
    Storage,
}

#[derive(Default)]
struct Asm {
    code: Vec<u8>,
    labels: BTreeMap<Label, usize>,
    fixes: Vec<(usize, Label)>,
}
impl Asm {
    fn put(&mut self, bytes: &[u8]) {
        self.code.extend_from_slice(bytes)
    }
    fn mark(&mut self, label: Label) {
        self.labels.insert(label, self.code.len());
    }
    fn relative(&mut self, op: u8, target: Label) {
        self.fixes.push((self.code.len(), target));
        self.put(&[0xc0, op, 0, 0, 0, 0]);
    }
    fn jump(&mut self, mask: u8, target: Label) {
        self.relative(mask << 4 | 4, target)
    }
    fn resolve(mut self) -> Result<Vec<u8>, String> {
        for (addr, label) in self.fixes {
            let target = *self
                .labels
                .get(&label)
                .ok_or("missing z/OS branch destination")?;
            let disp =
                i32::try_from((target as i64 - addr as i64) / 2).map_err(|_| "branch too far")?;
            self.code[addr + 2..addr + 6].copy_from_slice(&disp.to_be_bytes());
        }
        Ok(self.code)
    }
    fn mem(&mut self, op: u8, r: u8, d: usize) {
        debug_assert!(d < LIMIT);
        self.put(&[
            0xe3,
            r << 4,
            0x10 | ((d >> 8) & 15) as u8,
            d as u8,
            (d >> 12) as u8,
            op,
        ]);
    }
    fn load(&mut self, r: u8, d: usize) {
        self.mem(4, r, d)
    }
    fn store(&mut self, r: u8, d: usize) {
        self.mem(0x24, r, d)
    }
    fn constant(&mut self, n: i64) {
        if let Ok(short) = i16::try_from(n) {
            self.put(&[0xa7, 0x39]);
            self.put(&short.to_be_bytes()); // LGHI
        } else {
            self.put(&[0xc0, 0x3e]);
            self.put(&n.to_be_bytes()[..4]); // LLIHF
            self.put(&[0xc0, 0x39]);
            self.put(&n.to_be_bytes()[4..]); // IILF
        }
    }
    fn bool_cc(&mut self, mask: u8) {
        // LGHI preserves the condition code. Skip the zero on a match.
        self.constant(1);
        self.put(&[0xa7, mask << 4 | 4, 0, 4]);
        self.constant(0);
    }
    fn entry(&mut self, root: usize, size: usize, callable: bool) {
        self.put(&[0x90, 0xec, 0xd0, 12]); // STM 14,12,12(13)
        if callable {
            self.put(&[0x12, 0x11]); // LTR 1,1
            self.jump(8, Label::BadArea);
            self.put(&[0x58, 0x10, 0x10, 0, 0xa5, 0x16, 0x7f, 0xff]); // plist, strip end marker
            self.put(&[0x12, 0x11]);
            self.jump(8, Label::BadArea);
            for (off, expected) in [(0, size as u32), (4, 1)] {
                self.put(&[0x58, 0, 0x10, off, 0xc2, 0x0d]); // L 0,off(1); CFI
                self.put(&expected.to_be_bytes());
                self.jump(7, Label::BadArea);
            }
        } else {
            self.relative(0x10, Label::Storage); // LARL 1,work
        }
        self.put(&[0xeb, 0x26, 0x10, 16, 0, 0x24]); // STMG 2,6,16(1)
        self.relative(0x65, Label::Function(root)); // BRASL 6,root
        if callable {
            self.store(3, 8);
            self.put(&[0xa7, 0xf8, 0, 0]); // LHI 15,0
        } else {
            // A batch result must be representable as a JES step return code.
            self.put(&[0xa7, 0x3f, 0, 0]);
            self.jump(4, Label::Arithmetic);
            self.put(&[0xa7, 0x3f, 15, 255]);
            self.jump(2, Label::Arithmetic);
            self.put(&[0x18, 0xf3]); // LR 15,3
        }
        self.jump(15, Label::Restore);
        self.mark(Label::BadArea);
        self.put(&[0xa7, 0xf8, 0, 12]);
        self.jump(15, Label::Return);
        self.mark(Label::Arithmetic);
        self.put(&[0xa7, 0xf8, 0, 16]);
        self.mark(Label::Restore);
        self.put(&[0xeb, 0x26, 0x10, 16, 0, 4]); // LMG 2,6,16(1)
        self.mark(Label::Return);
        self.put(&[0x98, 0x01, 0xd0, 20, 0x07, 0xfe]); // LM 0,1,20(13); BR 14
    }
    fn divide(&mut self, rem: bool) {
        self.put(&[0xa7, 0x4f, 0, 0]); // CGHI 4,0
        self.jump(8, Label::Arithmetic);
        self.put(&[0xa7, 0x4f, 0xff, 0xff, 0xa7, 0x74, 0, 10]); // if divisor != -1 skip overflow test
        self.put(&[0xc0, 0x2e, 0x80, 0, 0, 0, 0xb9, 0x20, 0, 0x32]); // LLlHF 2; CGR 3,2
        self.jump(8, Label::Arithmetic);
        self.put(&[0xb9, 0x0d, 0, 0x24]); // DSGR 2,4
        if rem {
            self.put(&[0xb9, 4, 0, 0x32]);
        }
    }
}

impl Asm {
    fn function(&mut self, idx: usize, m: &IrModule, frames: &[Frame]) -> Result<(), String> {
        use OpCode::*;
        let f = &m.functions[idx];
        let frame = frames[idx];
        let scalar = |ty| matches!(ty, IrType::I64 | IrType::Bool);
        if !scalar(f.ret_ty) || f.params.iter().any(|(_, t, io)| *io || !scalar(*t)) {
            return Err(format!(
                "z/OS requires scalar input parameters and an integer or boolean result in {}",
                f.name
            ));
        }
        self.mark(Label::Function(idx));
        self.store(6, frame.link);
        for bb in &f.blocks {
            self.mark(Label::Block(idx, bb.id));
            for &vid in &bb.insts {
                let op = f.ops[vid as usize];
                if !scalar(op.ty) && op.ty != IrType::Void {
                    return Err(format!("unsupported z/OS type {:?} in {}", op.ty, f.name));
                }
                let a = frame.value(op.a);
                match op.opcode {
                    Nop => continue,
                    Param => self.load(3, frame.args + op.a as usize * 8),
                    ConstInt => self.constant(f.int_pool[op.a as usize]),
                    ConstBool => self.constant(i64::from(op.a != 0)),
                    Move => {
                        let slot = frame.slots + 8 * op.a as usize;
                        if op.flags == 0 {
                            self.load(3, frame.value(op.b));
                            self.store(3, slot)
                        } else {
                            self.load(3, slot)
                        }
                    }
                    Neg => {
                        self.load(3, a);
                        self.put(&[0xb9, 3, 0, 0x33]);
                    }
                    Not => {
                        self.load(3, a);
                        self.put(&[0xb9, 2, 0, 0x33]);
                        self.bool_cc(8)
                    }
                    Add | Sub | Mul | Div | Rem | BitAnd | BitOr | BitXor | Shl | Shr | And
                    | Or | Eq | NotEq | Lt | LtEq | Gt | GtEq => {
                        self.load(3, a);
                        self.load(4, frame.value(op.b));
                        match op.opcode {
                            Div | Rem => self.divide(op.opcode == Rem),
                            Shl | Shr => self.put(&[
                                0xeb,
                                0x33,
                                0x40,
                                0,
                                0,
                                if op.opcode == Shl { 13 } else { 12 },
                            ]),
                            Eq | NotEq | Lt | LtEq | Gt | GtEq => {
                                self.put(&[0xb9, 0x20, 0, 0x34]); // CGR 3,4
                                self.bool_cc(match op.opcode {
                                    Eq => 8,
                                    NotEq => 7,
                                    Lt => 4,
                                    LtEq => 12,
                                    Gt => 2,
                                    GtEq => 10,
                                    _ => unreachable!(),
                                });
                            }
                            _ => {
                                let sub = match op.opcode {
                                    Add => 8,
                                    Sub => 9,
                                    Mul => 12,
                                    BitAnd | And => 0x80,
                                    BitOr | Or => 0x81,
                                    BitXor => 0x82,
                                    _ => unreachable!(),
                                };
                                self.put(&[0xb9, sub, 0, 0x34]);
                            }
                        }
                    }
                    Jump => {
                        self.jump(15, Label::Block(idx, op.a));
                        continue;
                    }
                    BranchIf => {
                        let b = &f.branches[op.a as usize];
                        self.load(3, frame.value(b.cond));
                        self.put(&[0xb9, 2, 0, 0x33]); // LTGR 3,3
                        self.jump(7, Label::Block(idx, b.then_bb));
                        self.jump(15, Label::Block(idx, b.else_bb));
                        continue;
                    }
                    Call => {
                        let c = &f.calls[op.a as usize];
                        let j = m
                            .functions
                            .iter()
                            .position(|g| g.name == c.callee)
                            .ok_or_else(|| format!("unsupported z/OS call to {}", c.callee))?;
                        if !c.inout_slots.is_empty() || c.args.len() != m.functions[j].params.len()
                        {
                            return Err("unsupported z/OS calling convention".into());
                        }
                        for (k, &arg) in c.args.iter().enumerate() {
                            self.load(3, frame.value(arg));
                            self.store(3, frames[j].args + 8 * k);
                        }
                        self.relative(0x65, Label::Function(j));
                    }
                    Ret => {
                        self.load(3, a);
                        self.load(6, frame.link);
                        self.put(&[7, 0xf6]);
                        continue;
                    }
                    _ => {
                        return Err(format!(
                            "unsupported z/OS operation {:?} in {}",
                            op.opcode, f.name
                        ))
                    }
                }
                self.store(3, frame.value(vid));
            }
        }
        Ok(())
    }
}

/// With no entry option, build a parameterless batch main. Explicit entries
/// always use one BY REFERENCE area, even for zero input parameters.
pub fn emit(module: &IrModule, entry: Option<&str>, member: &str) -> Result<Object, String> {
    if !valid_name(member) {
        return Err(
            "invalid z/OS member (expected 1-8 uppercase alphanumerics starting with a letter)"
                .into(),
        );
    }
    if let Some(e) = module.lowering_errors.first() {
        return Err(e.clone());
    }
    let callable = entry.is_some();
    let name = entry.unwrap_or("main");
    let mut m = module.clone();
    apsis_ir::prune_unreachable_functions(&mut m, &[name]);
    let root = m
        .functions
        .iter()
        .position(|f| f.name == name)
        .ok_or_else(|| format!("unknown z/OS entry {name}"))?;
    m.functions.swap(0, root);
    let entry = &m.functions[0];
    if entry.ret_ty != IrType::I64
        || entry.params.iter().any(|(_, ty, _)| *ty != IrType::I64)
        || !callable && !entry.params.is_empty()
    {
        return Err(
            "z/OS expects fn main() -> i64 or --entry with i64 parameters and result".into(),
        );
    }
    let stacks = crate::compute_target_stack_usage(&m, crate::Target::ZosS390x)?;
    if stacks.values().any(|(_, size)| *size == usize::MAX) {
        return Err("z/OS fixed work areas do not support recursion".into());
    }
    let mut frames = vec![];
    let mut size = HEADER;
    for f in &m.functions {
        frames.push(Frame::new(size, f));
        size += frame_bytes(f);
        if size > LIMIT {
            return Err("z/OS work area exceeds 512 KiB".into());
        }
    }
    let mut asm = Asm::default();
    asm.entry(0, size, callable);
    for idx in 0..m.functions.len() {
        asm.function(idx, &m, &frames)?;
    }
    if !callable {
        asm.code.resize(asm.code.len().next_multiple_of(8), 0);
        asm.mark(Label::Storage);
        asm.code.resize(asm.code.len() + size, 0);
    }
    let text = asm.resolve()?;
    Ok(Object {
        bytes: goff::deck(member, &text, callable)?,
        area_bytes: size,
        copybook: callable.then(|| copybook(member, entry.params.len(), size)),
    })
}
