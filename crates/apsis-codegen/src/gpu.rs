//! Zero-LLVM GPU emitters: NVIDIA `PTX`, Apple `Metal` (MSL) and Khronos `SPIR-V`.
//!
//! All three share one analysis pass (`analyze_gpu_module`) that:
//!   * selects the functions reachable from `@shader` kernels (callee-first order),
//!   * preserves multi-block CFGs (`if/else`, `while`, loops, early returns) and
//!     mutable local slots (`OpCode::Move`),
//!   * lowers arithmetic, comparisons, boolean logic, `verify_or`, and inter-function
//!     calls explicitly,
//!   * rejects anything outside the supported GPU subset with a clear error
//!     (recursion, effects, heap/strings, unsupported builtins).
//!
//! Control-flow lowering by target:
//!   * **Metal (MSL):** single-block functions emit straight-line MSL; multi-block
//!     functions emit a structured `while (true) { switch (_bb) { ... } }` state
//!     machine (Metal forbids `goto`).
//!   * **PTX:** native basic-block labels (`$BB_k:`) with `setp` + `@%p0 bra`.
//!   * **SPIR-V 1.6:** `@shader` kernels emit runnable Vulkan 1.3 `GLCompute`
//!     entry points (`LocalSize 64 1 1`, `GlobalInvocationId`, `StorageBuffer`
//!     bindings in descriptor set 0); non-kernel modules emit `Linkage` libraries.
//!     Multi-block functions emit a structured `OpLoopMerge`/`OpSelectionMerge`/
//!     `OpSwitch` dispatch loop with `Function`-storage `OpVariable` slots,
//!     satisfying SPIR-V `Shader` structured control-flow rules for arbitrary CFGs.

use std::collections::{BTreeMap, BTreeSet};

use apsis_ir::{BlockId, IrFunction, IrModule, IrType, OpCode, ValueId};

#[derive(Debug, Clone, Copy, PartialEq)]
enum Operand {
    Param(u32),
    ConstF(f64),
    ConstI(i64),
    Temp(ValueId),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BinKind {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CmpKind {
    Eq,
    NotEq,
    Lt,
    LtEq,
    Gt,
    GtEq,
}

#[derive(Debug, Clone)]
enum GKind {
    Copy(Operand),
    LoadSlot(u32),
    StoreSlot(u32, Operand),
    Neg(Operand),
    Not(Operand),
    Bin(BinKind, Operand, Operand),
    Cmp(CmpKind, IrType, Operand, Operand),
    And(Operand, Operand),
    Or(Operand, Operand),
    Call(String, Vec<Operand>),
    Select {
        pred_fn: String,
        claim: Operand,
        captures: Vec<Operand>,
        fallback: Operand,
    },
}

#[derive(Debug, Clone)]
struct GInst {
    dst: ValueId,
    ty: IrType,
    kind: GKind,
}

#[derive(Debug, Clone)]
enum GTerm {
    Jump(BlockId),
    BranchIf {
        cond: Operand,
        then_bb: BlockId,
        else_bb: BlockId,
    },
    Ret(Option<Operand>),
}

#[derive(Debug, Clone)]
struct GBlock {
    id: BlockId,
    insts: Vec<GInst>,
    term: GTerm,
}

#[derive(Debug, Clone)]
struct GpuFn {
    name: String,
    is_kernel: bool,
    param_names: Vec<String>,
    param_tys: Vec<IrType>,
    ret_ty: IrType,
    slot_tys: BTreeMap<u32, IrType>,
    temp_tys: BTreeMap<ValueId, IrType>,
    blocks: Vec<GBlock>,
}

impl GpuFn {
    fn operand_ty(&self, o: Operand) -> IrType {
        match o {
            Operand::Param(i) => self.param_tys[i as usize],
            Operand::ConstF(_) => IrType::F64,
            Operand::ConstI(_) => IrType::I64,
            Operand::Temp(v) => self.temp_tys.get(&v).copied().unwrap_or(IrType::I64),
        }
    }

    fn is_single_block(&self) -> bool {
        self.blocks.len() == 1 && matches!(self.blocks[0].term, GTerm::Ret(_))
    }
}

fn scalar_ty(t: IrType) -> Result<IrType, String> {
    match t {
        IrType::F64 => Ok(IrType::F64),
        IrType::I64 | IrType::Bool => Ok(IrType::I64),
        IrType::Void => Ok(IrType::Void),
        other => Err(format!("type `{other:?}` is not supported on GPU targets")),
    }
}

fn analyze_fn(f: &IrFunction, module_fns: &BTreeSet<String>) -> Result<GpuFn, String> {
    if f.blocks.is_empty() {
        return Err(format!("GPU function `{}` has no basic blocks", f.name));
    }

    let param_tys: Vec<IrType> = f
        .params
        .iter()
        .map(|(_, t, _)| scalar_ty(*t))
        .collect::<Result<_, _>>()?;
    let ret_ty = scalar_ty(f.ret_ty)?;

    // Pass 1: discover value operands (Params/Consts/Temps) and slot types across all blocks.
    let mut names: BTreeMap<ValueId, Operand> = BTreeMap::new();
    let mut temp_tys: BTreeMap<ValueId, IrType> = BTreeMap::new();
    let mut slot_tys: BTreeMap<u32, IrType> = BTreeMap::new();

    for bb in &f.blocks {
        for &vid in &bb.insts {
            let op = f.ops[vid as usize];
            match op.opcode {
                OpCode::Nop | OpCode::Jump | OpCode::BranchIf | OpCode::Ret | OpCode::RetVoid => {}
                OpCode::Param => {
                    names.insert(vid, Operand::Param(op.a));
                }
                OpCode::ConstFloat => {
                    names.insert(vid, Operand::ConstF(f.float_pool[op.a as usize]));
                }
                OpCode::ConstInt => {
                    names.insert(vid, Operand::ConstI(f.int_pool[op.a as usize]));
                }
                OpCode::ConstBool => {
                    names.insert(vid, Operand::ConstI(i64::from(op.a != 0)));
                }
                OpCode::Move => {
                    let t = scalar_ty(op.ty)?;
                    slot_tys.entry(op.a).or_insert(t);
                    temp_tys.insert(vid, t);
                    names.insert(vid, Operand::Temp(vid));
                }
                OpCode::Neg
                | OpCode::Not
                | OpCode::Add
                | OpCode::Sub
                | OpCode::Mul
                | OpCode::Div
                | OpCode::Rem
                | OpCode::BitAnd
                | OpCode::BitOr
                | OpCode::BitXor
                | OpCode::Shl
                | OpCode::Shr
                | OpCode::Eq
                | OpCode::NotEq
                | OpCode::Lt
                | OpCode::LtEq
                | OpCode::Gt
                | OpCode::GtEq
                | OpCode::And
                | OpCode::Or
                | OpCode::Call
                | OpCode::ClaimWrap
                | OpCode::VerifyOr => {
                    let t = scalar_ty(op.ty)?;
                    temp_tys.insert(vid, t);
                    names.insert(vid, Operand::Temp(vid));
                }
                other => {
                    return Err(format!(
                        "GPU function `{}` uses `{other:?}`, which is not supported on GPU targets",
                        f.name
                    ));
                }
            }
        }
    }

    let get = |v: ValueId| -> Result<Operand, String> {
        names.get(&v).copied().ok_or_else(|| {
            format!(
                "GPU lowering in `{}`: value %{v} used before definition",
                f.name
            )
        })
    };

    let op_ty = |temp_tys: &BTreeMap<ValueId, IrType>, o: Operand| -> IrType {
        match o {
            Operand::Param(i) => param_tys[i as usize],
            Operand::ConstF(_) => IrType::F64,
            Operand::ConstI(_) => IrType::I64,
            Operand::Temp(v) => temp_tys.get(&v).copied().unwrap_or(IrType::I64),
        }
    };

    // Pass 2: build structured GBlocks.
    let mut blocks = Vec::with_capacity(f.blocks.len());
    for bb in &f.blocks {
        let mut insts = Vec::new();
        let mut term: Option<GTerm> = None;

        for &vid in &bb.insts {
            let op = f.ops[vid as usize];
            match op.opcode {
                OpCode::Nop
                | OpCode::Param
                | OpCode::ConstFloat
                | OpCode::ConstInt
                | OpCode::ConstBool => {}
                OpCode::Move if op.flags == 0 => {
                    let src = get(op.b)?;
                    let ty = *slot_tys.get(&op.a).unwrap_or(&IrType::I64);
                    temp_tys.insert(vid, ty);
                    insts.push(GInst {
                        dst: vid,
                        ty,
                        kind: GKind::StoreSlot(op.a, src),
                    });
                }
                OpCode::Move => {
                    let ty = *slot_tys.get(&op.a).ok_or_else(|| {
                        format!(
                            "GPU lowering in `{}`: read of uninitialized slot {}",
                            f.name, op.a
                        )
                    })?;
                    temp_tys.insert(vid, ty);
                    insts.push(GInst {
                        dst: vid,
                        ty,
                        kind: GKind::LoadSlot(op.a),
                    });
                }
                OpCode::ClaimWrap => {
                    let a = get(op.a)?;
                    let ty = op_ty(&temp_tys, a);
                    temp_tys.insert(vid, ty);
                    insts.push(GInst {
                        dst: vid,
                        ty,
                        kind: GKind::Copy(a),
                    });
                }
                OpCode::Neg => {
                    let a = get(op.a)?;
                    let ty = scalar_ty(op.ty)?;
                    insts.push(GInst {
                        dst: vid,
                        ty,
                        kind: GKind::Neg(a),
                    });
                }
                OpCode::Not => {
                    let a = get(op.a)?;
                    insts.push(GInst {
                        dst: vid,
                        ty: IrType::I64,
                        kind: GKind::Not(a),
                    });
                }
                OpCode::Add
                | OpCode::Sub
                | OpCode::Mul
                | OpCode::Div
                | OpCode::Rem
                | OpCode::BitAnd
                | OpCode::BitOr
                | OpCode::BitXor
                | OpCode::Shl
                | OpCode::Shr => {
                    let k = match op.opcode {
                        OpCode::Add => BinKind::Add,
                        OpCode::Sub => BinKind::Sub,
                        OpCode::Mul => BinKind::Mul,
                        OpCode::Div => BinKind::Div,
                        OpCode::Rem => BinKind::Rem,
                        OpCode::BitAnd => BinKind::BitAnd,
                        OpCode::BitOr => BinKind::BitOr,
                        OpCode::BitXor => BinKind::BitXor,
                        OpCode::Shl => BinKind::Shl,
                        _ => BinKind::Shr,
                    };
                    let ty = scalar_ty(op.ty)?;
                    if matches!(
                        k,
                        BinKind::Rem
                            | BinKind::BitAnd
                            | BinKind::BitOr
                            | BinKind::BitXor
                            | BinKind::Shl
                            | BinKind::Shr
                    ) && ty == IrType::F64
                    {
                        return Err(format!(
                            "GPU function `{}` uses integer-only op `{k:?}` on f64",
                            f.name
                        ));
                    }
                    let a = get(op.a)?;
                    let b = get(op.b)?;
                    insts.push(GInst {
                        dst: vid,
                        ty,
                        kind: GKind::Bin(k, a, b),
                    });
                }
                OpCode::Eq
                | OpCode::NotEq
                | OpCode::Lt
                | OpCode::LtEq
                | OpCode::Gt
                | OpCode::GtEq => {
                    let k = match op.opcode {
                        OpCode::Eq => CmpKind::Eq,
                        OpCode::NotEq => CmpKind::NotEq,
                        OpCode::Lt => CmpKind::Lt,
                        OpCode::LtEq => CmpKind::LtEq,
                        OpCode::Gt => CmpKind::Gt,
                        _ => CmpKind::GtEq,
                    };
                    let a = get(op.a)?;
                    let b = get(op.b)?;
                    let cmp_ty = if op_ty(&temp_tys, a) == IrType::F64
                        || op_ty(&temp_tys, b) == IrType::F64
                    {
                        IrType::F64
                    } else {
                        IrType::I64
                    };
                    insts.push(GInst {
                        dst: vid,
                        ty: IrType::I64,
                        kind: GKind::Cmp(k, cmp_ty, a, b),
                    });
                }
                OpCode::And => {
                    let a = get(op.a)?;
                    let b = get(op.b)?;
                    insts.push(GInst {
                        dst: vid,
                        ty: IrType::I64,
                        kind: GKind::And(a, b),
                    });
                }
                OpCode::Or => {
                    let a = get(op.a)?;
                    let b = get(op.b)?;
                    insts.push(GInst {
                        dst: vid,
                        ty: IrType::I64,
                        kind: GKind::Or(a, b),
                    });
                }
                OpCode::Call => {
                    let c = &f.calls[op.a as usize];
                    if !module_fns.contains(&c.callee) {
                        return Err(format!(
                            "GPU function `{}` calls `{}`, which is not a GPU-eligible Apsis function",
                            f.name, c.callee
                        ));
                    }
                    let args = c
                        .args
                        .iter()
                        .map(|&a| get(a))
                        .collect::<Result<Vec<_>, _>>()?;
                    insts.push(GInst {
                        dst: vid,
                        ty: scalar_ty(op.ty)?,
                        kind: GKind::Call(c.callee.clone(), args),
                    });
                }
                OpCode::VerifyOr => {
                    let v = &f.verifies[op.a as usize];
                    if !module_fns.contains(&v.pred_fn) {
                        return Err(format!(
                            "GPU function `{}` uses verify_or predicate `{}`, which is not GPU-eligible",
                            f.name, v.pred_fn
                        ));
                    }
                    let claim = get(v.claim)?;
                    let captures = v
                        .captures
                        .iter()
                        .map(|&c| get(c))
                        .collect::<Result<Vec<_>, _>>()?;
                    let fallback = get(v.fallback)?;
                    let ty = op_ty(&temp_tys, claim);
                    temp_tys.insert(vid, ty);
                    insts.push(GInst {
                        dst: vid,
                        ty,
                        kind: GKind::Select {
                            pred_fn: v.pred_fn.clone(),
                            claim,
                            captures,
                            fallback,
                        },
                    });
                }
                OpCode::Jump => {
                    term = Some(GTerm::Jump(op.a));
                    break;
                }
                OpCode::BranchIf => {
                    let br = &f.branches[op.a as usize];
                    term = Some(GTerm::BranchIf {
                        cond: get(br.cond)?,
                        then_bb: br.then_bb,
                        else_bb: br.else_bb,
                    });
                    break;
                }
                OpCode::Ret => {
                    term = Some(GTerm::Ret(Some(get(op.a)?)));
                    break;
                }
                OpCode::RetVoid => {
                    term = Some(GTerm::Ret(None));
                    break;
                }
                other => {
                    return Err(format!(
                        "GPU function `{}` uses `{other:?}`, which is not supported on GPU targets",
                        f.name
                    ));
                }
            }
        }

        blocks.push(GBlock {
            id: bb.id,
            insts,
            term: term.unwrap_or(GTerm::Ret(None)),
        });
    }

    Ok(GpuFn {
        name: f.name.clone(),
        is_kernel: f.is_shader,
        param_names: f.params.iter().map(|(n, _, _)| n.clone()).collect(),
        param_tys,
        ret_ty,
        slot_tys,
        temp_tys,
        blocks,
    })
}

/// Selects kernels + transitive callees in callee-first order and analyzes them.
fn analyze_gpu_module(module: &IrModule) -> Result<Vec<GpuFn>, String> {
    let by_name: BTreeMap<&str, &IrFunction> = module
        .functions
        .iter()
        .map(|f| (f.name.as_str(), f))
        .collect();

    let mut roots: Vec<&str> = module
        .functions
        .iter()
        .filter(|f| f.is_shader)
        .map(|f| f.name.as_str())
        .collect();
    if roots.is_empty() {
        roots = module
            .functions
            .iter()
            .filter(|f| f.name != "main")
            .map(|f| f.name.as_str())
            .collect();
    }

    let mut order: Vec<&str> = Vec::new();
    let mut done: BTreeSet<&str> = BTreeSet::new();
    let mut on_stack: BTreeSet<&str> = BTreeSet::new();

    fn visit<'a>(
        name: &'a str,
        by_name: &BTreeMap<&'a str, &'a IrFunction>,
        done: &mut BTreeSet<&'a str>,
        on_stack: &mut BTreeSet<&'a str>,
        order: &mut Vec<&'a str>,
    ) -> Result<(), String> {
        if done.contains(name) {
            return Ok(());
        }
        if !on_stack.insert(name) {
            return Err(format!(
                "recursion through `{name}` is not supported on GPU targets"
            ));
        }
        let f = by_name
            .get(name)
            .ok_or_else(|| format!("unknown GPU function `{name}`"))?;
        for c in &f.calls {
            if by_name.contains_key(c.callee.as_str()) {
                visit(c.callee.as_str(), by_name, done, on_stack, order)?;
            }
        }
        for v in &f.verifies {
            if by_name.contains_key(v.pred_fn.as_str()) {
                visit(v.pred_fn.as_str(), by_name, done, on_stack, order)?;
            }
        }
        on_stack.remove(name);
        done.insert(name);
        order.push(name);
        Ok(())
    }

    for r in roots {
        visit(r, &by_name, &mut done, &mut on_stack, &mut order)?;
    }

    let eligible: BTreeSet<String> = order.iter().map(|s| s.to_string()).collect();
    let mut out = Vec::new();
    for name in order {
        let g = analyze_fn(by_name[name], &eligible)?;
        for bb in &g.blocks {
            for inst in &bb.insts {
                match &inst.kind {
                    GKind::Call(callee, _)
                    | GKind::Select {
                        pred_fn: callee, ..
                    } if by_name[callee.as_str()].is_shader => {
                        return Err(format!(
                            "`{}` calls kernel `{callee}`; kernels cannot be called from GPU code",
                            g.name
                        ));
                    }
                    _ => {}
                }
            }
        }
        out.push(g);
    }
    Ok(out)
}

// ---------------------------------------------------------------- Metal ----

fn msl_ty(t: IrType) -> &'static str {
    match t {
        IrType::Void => "void",
        IrType::F64 => "float", // Metal has no double; f64 lowers to 32-bit float
        _ => "long",
    }
}

fn msl_zero(t: IrType) -> &'static str {
    if t == IrType::F64 {
        "0.0f"
    } else {
        "0L"
    }
}

fn msl_operand(o: Operand) -> String {
    match o {
        Operand::Param(i) => format!("p{i}"),
        Operand::ConstF(v) => format!("{v:?}f"),
        Operand::ConstI(v) => format!("{v}L"),
        Operand::Temp(v) => format!("v{v}"),
    }
}

fn msl_emit_inst(out: &mut String, indent: &str, inst: &GInst, predeclared: bool) {
    let assign_lhs = if predeclared {
        format!("v{}", inst.dst)
    } else {
        format!("{} v{}", msl_ty(inst.ty), inst.dst)
    };
    match &inst.kind {
        GKind::Copy(a) => {
            out.push_str(&format!("{indent}{assign_lhs} = {};\n", msl_operand(*a)));
        }
        GKind::LoadSlot(s) => {
            out.push_str(&format!("{indent}{assign_lhs} = s{s};\n"));
        }
        GKind::StoreSlot(s, a) => {
            let rhs = msl_operand(*a);
            out.push_str(&format!("{indent}s{s} = {rhs};\n"));
            out.push_str(&format!("{indent}{assign_lhs} = s{s};\n"));
            if !predeclared {
                out.push_str(&format!("{indent}(void)v{};\n", inst.dst));
            }
        }
        GKind::Neg(a) => {
            out.push_str(&format!("{indent}{assign_lhs} = -{};\n", msl_operand(*a)));
        }
        GKind::Not(a) => {
            out.push_str(&format!(
                "{indent}{assign_lhs} = ({} == 0L) ? 1L : 0L;\n",
                msl_operand(*a)
            ));
        }
        GKind::Bin(k, a, b) => {
            if *k == BinKind::Shr {
                out.push_str(&format!(
                    "{indent}{assign_lhs} = (long)((ulong){} >> (ulong)({} & 63L));\n",
                    msl_operand(*a),
                    msl_operand(*b)
                ));
            } else {
                let sym = match k {
                    BinKind::Add => "+",
                    BinKind::Sub => "-",
                    BinKind::Mul => "*",
                    BinKind::Div => "/",
                    BinKind::Rem => "%",
                    BinKind::BitAnd => "&",
                    BinKind::BitOr => "|",
                    BinKind::BitXor => "^",
                    BinKind::Shl => "<<",
                    BinKind::Shr => unreachable!(),
                };
                out.push_str(&format!(
                    "{indent}{assign_lhs} = {} {sym} {};\n",
                    msl_operand(*a),
                    msl_operand(*b)
                ));
            }
        }
        GKind::Cmp(k, _, a, b) => {
            let sym = match k {
                CmpKind::Eq => "==",
                CmpKind::NotEq => "!=",
                CmpKind::Lt => "<",
                CmpKind::LtEq => "<=",
                CmpKind::Gt => ">",
                CmpKind::GtEq => ">=",
            };
            out.push_str(&format!(
                "{indent}{assign_lhs} = ({} {sym} {}) ? 1L : 0L;\n",
                msl_operand(*a),
                msl_operand(*b)
            ));
        }
        GKind::And(a, b) => {
            out.push_str(&format!(
                "{indent}{assign_lhs} = (({} != 0L) && ({} != 0L)) ? 1L : 0L;\n",
                msl_operand(*a),
                msl_operand(*b)
            ));
        }
        GKind::Or(a, b) => {
            out.push_str(&format!(
                "{indent}{assign_lhs} = (({} != 0L) || ({} != 0L)) ? 1L : 0L;\n",
                msl_operand(*a),
                msl_operand(*b)
            ));
        }
        GKind::Call(callee, args) => {
            let arg_str = args
                .iter()
                .map(|a| msl_operand(*a))
                .collect::<Vec<_>>()
                .join(", ");
            if inst.ty == IrType::Void {
                out.push_str(&format!("{indent}{callee}({arg_str});\n"));
            } else {
                out.push_str(&format!("{indent}{assign_lhs} = {callee}({arg_str});\n"));
            }
        }
        GKind::Select {
            pred_fn,
            claim,
            captures,
            fallback,
        } => {
            let mut call_args = Vec::with_capacity(1 + captures.len());
            call_args.push(msl_operand(*claim));
            for c in captures {
                call_args.push(msl_operand(*c));
            }
            out.push_str(&format!(
                "{indent}{assign_lhs} = ({pred_fn}({}) != 0L) ? {} : {};\n",
                call_args.join(", "),
                msl_operand(*claim),
                msl_operand(*fallback)
            ));
        }
    }
}

pub fn emit_apple_metal(module: &IrModule) -> Result<String, String> {
    let fns = analyze_gpu_module(module)?;
    let mut out = String::from(
        "// Generated by Apsis Zero-LLVM Apple Metal backend (https://apsislang.org)\n\
         // Note: Apsis f64 is lowered to Metal 32-bit float.\n\
         #include <metal_stdlib>\n\
         using namespace metal;\n\n",
    );

    for g in &fns {
        if g.is_kernel {
            let mut params: Vec<String> = g
                .param_names
                .iter()
                .enumerate()
                .map(|(i, n)| {
                    format!(
                        "const device {}* in_{n} [[buffer({i})]]",
                        msl_ty(g.param_tys[i])
                    )
                })
                .collect();
            if g.ret_ty != IrType::Void {
                params.push(format!(
                    "device {}* out [[buffer({})]]",
                    msl_ty(g.ret_ty),
                    g.param_names.len()
                ));
            }
            params.push("uint tid [[thread_position_in_grid]]".to_string());
            out.push_str(&format!(
                "kernel void {}({}) {{\n",
                g.name,
                params.join(", ")
            ));
            for (i, n) in g.param_names.iter().enumerate() {
                out.push_str(&format!(
                    "    {} p{i} = in_{n}[tid];\n",
                    msl_ty(g.param_tys[i])
                ));
            }
        } else {
            let params = g
                .param_tys
                .iter()
                .enumerate()
                .map(|(i, t)| format!("{} p{i}", msl_ty(*t)))
                .collect::<Vec<_>>()
                .join(", ");
            out.push_str(&format!(
                "inline {} {}({params}) {{\n",
                msl_ty(g.ret_ty),
                g.name
            ));
        }

        for (&s, &ty) in &g.slot_tys {
            if ty != IrType::Void {
                out.push_str(&format!("    {} s{s} = {};\n", msl_ty(ty), msl_zero(ty)));
            }
        }

        if g.is_single_block() {
            let bb = &g.blocks[0];
            for inst in &bb.insts {
                msl_emit_inst(&mut out, "    ", inst, false);
            }
            if let GTerm::Ret(Some(r)) = bb.term {
                if g.is_kernel && g.ret_ty != IrType::Void {
                    out.push_str(&format!("    out[tid] = {};\n", msl_operand(r)));
                } else if !g.is_kernel && g.ret_ty != IrType::Void {
                    out.push_str(&format!("    return {};\n", msl_operand(r)));
                }
            }
        } else {
            // Pre-declare all temps at function scope so values can flow across basic blocks.
            for (&vid, &ty) in &g.temp_tys {
                if ty != IrType::Void {
                    out.push_str(&format!("    {} v{vid} = {};\n", msl_ty(ty), msl_zero(ty)));
                }
            }
            out.push_str("    uint _bb = 0u;\n    while (true) {\n        switch (_bb) {\n");
            for bb in &g.blocks {
                out.push_str(&format!("        case {}u: {{\n", bb.id));
                for inst in &bb.insts {
                    msl_emit_inst(&mut out, "            ", inst, true);
                }
                match bb.term {
                    GTerm::Jump(target) => {
                        out.push_str(&format!(
                            "            _bb = {target}u;\n            break;\n"
                        ));
                    }
                    GTerm::BranchIf {
                        cond,
                        then_bb,
                        else_bb,
                    } => {
                        out.push_str(&format!(
                            "            _bb = ({} != 0L) ? {then_bb}u : {else_bb}u;\n            break;\n",
                            msl_operand(cond)
                        ));
                    }
                    GTerm::Ret(opt_r) => {
                        if g.is_kernel {
                            if let (Some(r), true) = (opt_r, g.ret_ty != IrType::Void) {
                                out.push_str(&format!(
                                    "            out[tid] = {};\n",
                                    msl_operand(r)
                                ));
                            }
                            out.push_str("            return;\n");
                        } else if let (Some(r), true) = (opt_r, g.ret_ty != IrType::Void) {
                            out.push_str(&format!("            return {};\n", msl_operand(r)));
                        } else {
                            out.push_str("            return;\n");
                        }
                    }
                }
                out.push_str("        }\n");
            }
            if g.is_kernel || g.ret_ty == IrType::Void {
                out.push_str("        default:\n            return;\n");
            } else {
                out.push_str(&format!(
                    "        default:\n            return {};\n",
                    msl_zero(g.ret_ty)
                ));
            }
            out.push_str("        }\n    }\n");
        }
        out.push_str("}\n\n");
    }
    Ok(out)
}

// ------------------------------------------------------------------ PTX ----

fn ptx_ty(t: IrType) -> &'static str {
    if t == IrType::F64 {
        "f64"
    } else {
        "s64"
    }
}

fn ptx_zero(t: IrType) -> &'static str {
    if t == IrType::F64 {
        "0d0000000000000000"
    } else {
        "0"
    }
}

fn ptx_operand(g: &GpuFn, o: Operand, want: IrType) -> Result<String, String> {
    match o {
        Operand::ConstF(v) if want == IrType::F64 => Ok(format!("0d{:016X}", v.to_bits())),
        Operand::ConstI(v) if want == IrType::F64 => Ok(format!("0d{:016X}", (v as f64).to_bits())),
        Operand::ConstI(v) => Ok(v.to_string()),
        Operand::ConstF(v) => Err(format!(
            "float constant {v} used in integer PTX op in `{}`",
            g.name
        )),
        Operand::Param(i) => {
            if g.param_tys[i as usize] != want {
                return Err(format!(
                    "implicit int/float conversion of param {i} in `{}` is not supported in PTX",
                    g.name
                ));
            }
            Ok(format!("%a{i}"))
        }
        Operand::Temp(v) => {
            if g.operand_ty(o) != want {
                return Err(format!(
                    "implicit int/float conversion of %{v} in `{}` is not supported in PTX",
                    g.name
                ));
            }
            Ok(format!("%v{v}"))
        }
    }
}

pub fn emit_nvidia_ptx(module: &IrModule) -> Result<String, String> {
    let fns = analyze_gpu_module(module)?;
    let ret_tys: BTreeMap<&str, IrType> = fns.iter().map(|g| (g.name.as_str(), g.ret_ty)).collect();
    let param_tys: BTreeMap<&str, &Vec<IrType>> = fns
        .iter()
        .map(|g| (g.name.as_str(), &g.param_tys))
        .collect();

    let mut out = String::from(
        "// Generated by Apsis Zero-LLVM PTX backend (https://apsislang.org)\n\
         .version 8.0\n\
         .target sm_90\n\
         .address_size 64\n\n",
    );

    for g in &fns {
        if g.is_kernel {
            let mut ps: Vec<String> = (0..g.param_tys.len())
                .map(|i| format!(".param .u64 {}_in{i}", g.name))
                .collect();
            if g.ret_ty != IrType::Void {
                ps.push(format!(".param .u64 {}_out", g.name));
            }
            out.push_str(&format!(
                ".visible .entry {}(\n    {}\n)\n{{\n",
                g.name,
                ps.join(",\n    ")
            ));
            out.push_str("    .reg .b32 %tx, %bx, %bd, %gid;\n    .reg .b64 %off, %ptr;\n");
        } else {
            let ret = if g.ret_ty != IrType::Void {
                format!("(.param .{} {}_ret) ", ptx_ty(g.ret_ty), g.name)
            } else {
                String::new()
            };
            let ps = g
                .param_tys
                .iter()
                .enumerate()
                .map(|(i, t)| format!(".param .{} {}_p{i}", ptx_ty(*t), g.name))
                .collect::<Vec<_>>()
                .join(", ");
            out.push_str(&format!(".func {ret}{}({ps})\n{{\n", g.name));
        }

        out.push_str("    .reg .pred %p0, %p1;\n    .reg .s64 %c_tmp;\n    .reg .u32 %sh_tmp;\n");
        for (i, t) in g.param_tys.iter().enumerate() {
            out.push_str(&format!("    .reg .{} %a{i};\n", ptx_ty(*t)));
        }
        for (&s, &t) in &g.slot_tys {
            if t != IrType::Void {
                out.push_str(&format!("    .reg .{} %s{s};\n", ptx_ty(t)));
            }
        }
        for (&vid, &t) in &g.temp_tys {
            if t != IrType::Void {
                out.push_str(&format!("    .reg .{} %v{vid};\n", ptx_ty(t)));
            }
        }

        if g.is_kernel {
            out.push_str(
                "    mov.u32 %tx, %tid.x;\n    mov.u32 %bx, %ctaid.x;\n    mov.u32 %bd, %ntid.x;\n    mad.lo.s32 %gid, %bx, %bd, %tx;\n    mul.wide.s32 %off, %gid, 8;\n",
            );
            for (i, t) in g.param_tys.iter().enumerate() {
                out.push_str(&format!(
                    "    ld.param.u64 %ptr, [{}_in{i}];\n    cvta.to.global.u64 %ptr, %ptr;\n    add.s64 %ptr, %ptr, %off;\n    ld.global.{} %a{i}, [%ptr];\n",
                    g.name,
                    ptx_ty(*t)
                ));
            }
        } else {
            for (i, t) in g.param_tys.iter().enumerate() {
                out.push_str(&format!(
                    "    ld.param.{} %a{i}, [{}_p{i}];\n",
                    ptx_ty(*t),
                    g.name
                ));
            }
        }

        // Zero-initialize slots so ptxas never warns on conditionally written registers.
        for (&s, &t) in &g.slot_tys {
            if t != IrType::Void {
                out.push_str(&format!("    mov.{} %s{s}, {};\n", ptx_ty(t), ptx_zero(t)));
            }
        }

        let multi = !g.is_single_block();
        for bb in &g.blocks {
            if multi {
                out.push_str(&format!("$BB_{}:\n", bb.id));
            }
            for inst in &bb.insts {
                let t = inst.ty;
                let ty = ptx_ty(t);
                match &inst.kind {
                    GKind::Copy(a) => {
                        out.push_str(&format!(
                            "    mov.{ty} %v{}, {};\n",
                            inst.dst,
                            ptx_operand(g, *a, t)?
                        ));
                    }
                    GKind::LoadSlot(s) => {
                        out.push_str(&format!("    mov.{ty} %v{}, %s{s};\n", inst.dst));
                    }
                    GKind::StoreSlot(s, a) => {
                        let av = ptx_operand(g, *a, t)?;
                        out.push_str(&format!("    mov.{ty} %s{s}, {av};\n"));
                        out.push_str(&format!("    mov.{ty} %v{}, %s{s};\n", inst.dst));
                    }
                    GKind::Neg(a) => {
                        out.push_str(&format!(
                            "    neg.{ty} %v{}, {};\n",
                            inst.dst,
                            ptx_operand(g, *a, t)?
                        ));
                    }
                    GKind::Not(a) => {
                        let av = ptx_operand(g, *a, IrType::I64)?;
                        out.push_str(&format!(
                            "    setp.eq.s64 %p0, {av}, 0;\n    selp.s64 %v{}, 1, 0, %p0;\n",
                            inst.dst
                        ));
                    }
                    GKind::Bin(k, a, b) => {
                        let av = ptx_operand(g, *a, t)?;
                        let bv = ptx_operand(g, *b, t)?;
                        match (k, t == IrType::F64) {
                            (BinKind::Shl | BinKind::Shr, false) => {
                                let sop = if *k == BinKind::Shl {
                                    "shl.b64"
                                } else {
                                    "shr.u64"
                                };
                                out.push_str(&format!(
                                    "    cvt.u32.s64 %sh_tmp, {bv};\n    {sop} %v{}, {av}, %sh_tmp;\n",
                                    inst.dst
                                ));
                            }
                            _ => {
                                let mnem = match (k, t == IrType::F64) {
                                    (BinKind::Add, _) => format!("add.{ty}"),
                                    (BinKind::Sub, _) => format!("sub.{ty}"),
                                    (BinKind::Mul, true) => "mul.rn.f64".to_string(),
                                    (BinKind::Mul, false) => "mul.lo.s64".to_string(),
                                    (BinKind::Div, true) => "div.rn.f64".to_string(),
                                    (BinKind::Div, false) => "div.s64".to_string(),
                                    (BinKind::Rem, false) => "rem.s64".to_string(),
                                    (BinKind::BitAnd, false) => "and.b64".to_string(),
                                    (BinKind::BitOr, false) => "or.b64".to_string(),
                                    (BinKind::BitXor, false) => "xor.b64".to_string(),
                                    _ => {
                                        return Err(format!(
                                        "float bitwise/rem op `{k:?}` unsupported in PTX in `{}`",
                                        g.name
                                    ))
                                    }
                                };
                                out.push_str(&format!("    {mnem} %v{}, {av}, {bv};\n", inst.dst));
                            }
                        }
                    }
                    GKind::Cmp(k, cmp_ty, a, b) => {
                        let is_f = *cmp_ty == IrType::F64;
                        let pred = match (k, is_f) {
                            (CmpKind::Eq, _) => "eq",
                            (CmpKind::NotEq, true) => "neu",
                            (CmpKind::NotEq, false) => "ne",
                            (CmpKind::Lt, _) => "lt",
                            (CmpKind::LtEq, _) => "le",
                            (CmpKind::Gt, _) => "gt",
                            (CmpKind::GtEq, _) => "ge",
                        };
                        let cty = ptx_ty(*cmp_ty);
                        let av = ptx_operand(g, *a, *cmp_ty)?;
                        let bv = ptx_operand(g, *b, *cmp_ty)?;
                        out.push_str(&format!(
                            "    setp.{pred}.{cty} %p0, {av}, {bv};\n    selp.s64 %v{}, 1, 0, %p0;\n",
                            inst.dst
                        ));
                    }
                    GKind::And(a, b) => {
                        let av = ptx_operand(g, *a, IrType::I64)?;
                        let bv = ptx_operand(g, *b, IrType::I64)?;
                        out.push_str(&format!(
                            "    setp.ne.s64 %p0, {av}, 0;\n    setp.ne.s64 %p1, {bv}, 0;\n    and.pred %p0, %p0, %p1;\n    selp.s64 %v{}, 1, 0, %p0;\n",
                            inst.dst
                        ));
                    }
                    GKind::Or(a, b) => {
                        let av = ptx_operand(g, *a, IrType::I64)?;
                        let bv = ptx_operand(g, *b, IrType::I64)?;
                        out.push_str(&format!(
                            "    setp.ne.s64 %p0, {av}, 0;\n    setp.ne.s64 %p1, {bv}, 0;\n    or.pred %p0, %p0, %p1;\n    selp.s64 %v{}, 1, 0, %p0;\n",
                            inst.dst
                        ));
                    }
                    GKind::Call(callee, args) => {
                        let ptys = param_tys[callee.as_str()];
                        let rty = ret_tys[callee.as_str()];
                        out.push_str("    {\n");
                        let mut arg_names = Vec::new();
                        for (i, a) in args.iter().enumerate() {
                            let pt = ptys[i];
                            out.push_str(&format!(
                                "        .param .{0} _c{1}_a{i};\n        st.param.{0} [_c{1}_a{i}], {2};\n",
                                ptx_ty(pt),
                                inst.dst,
                                ptx_operand(g, *a, pt)?
                            ));
                            arg_names.push(format!("_c{}_a{i}", inst.dst));
                        }
                        if rty != IrType::Void {
                            out.push_str(&format!(
                                "        .param .{} _c{}_r;\n",
                                ptx_ty(rty),
                                inst.dst
                            ));
                            out.push_str(&format!(
                                "        call.uni (_c{0}_r), {callee}, ({1});\n        ld.param.{2} %v{0}, [_c{0}_r];\n    }}\n",
                                inst.dst,
                                arg_names.join(", "),
                                ptx_ty(rty)
                            ));
                        } else {
                            out.push_str(&format!(
                                "        call.uni {callee}, ({});\n    }}\n",
                                arg_names.join(", ")
                            ));
                        }
                    }
                    GKind::Select {
                        pred_fn,
                        claim,
                        captures,
                        fallback,
                    } => {
                        let ptys = param_tys[pred_fn.as_str()];
                        let cv = ptx_operand(g, *claim, ptys[0])?;
                        let fv = ptx_operand(g, *fallback, t)?;
                        out.push_str("    {\n");
                        let mut arg_names = Vec::with_capacity(1 + captures.len());
                        out.push_str(&format!(
                            "        .param .{0} _v{1}_a0;\n        st.param.{0} [_v{1}_a0], {cv};\n",
                            ptx_ty(ptys[0]),
                            inst.dst
                        ));
                        arg_names.push(format!("_v{}_a0", inst.dst));
                        for (i, c) in captures.iter().enumerate() {
                            let cpt = ptys[1 + i];
                            let cap_v = ptx_operand(g, *c, cpt)?;
                            out.push_str(&format!(
                                "        .param .{0} _v{1}_a{2};\n        st.param.{0} [_v{1}_a{2}], {cap_v};\n",
                                ptx_ty(cpt),
                                inst.dst,
                                1 + i
                            ));
                            arg_names.push(format!("_v{}_a{}", inst.dst, 1 + i));
                        }
                        out.push_str(&format!(
                            "        .param .s64 _v{0}_r;\n        call.uni (_v{0}_r), {pred_fn}, ({1});\n        ld.param.s64 %c_tmp, [_v{0}_r];\n    }}\n",
                            inst.dst,
                            arg_names.join(", ")
                        ));
                        out.push_str(&format!(
                            "    setp.ne.s64 %p0, %c_tmp, 0;\n    selp.{ty} %v{}, {cv}, {fv}, %p0;\n",
                            inst.dst
                        ));
                    }
                }
            }

            match bb.term {
                GTerm::Jump(target) => {
                    out.push_str(&format!("    bra $BB_{target};\n"));
                }
                GTerm::BranchIf {
                    cond,
                    then_bb,
                    else_bb,
                } => {
                    let cv = ptx_operand(g, cond, IrType::I64)?;
                    out.push_str(&format!(
                        "    setp.ne.s64 %p0, {cv}, 0;\n    @%p0 bra $BB_{then_bb};\n    bra $BB_{else_bb};\n"
                    ));
                }
                GTerm::Ret(opt_r) => {
                    match (g.is_kernel, opt_r) {
                        (true, Some(r)) if g.ret_ty != IrType::Void => {
                            out.push_str(&format!(
                                "    ld.param.u64 %ptr, [{0}_out];\n    cvta.to.global.u64 %ptr, %ptr;\n    add.s64 %ptr, %ptr, %off;\n    st.global.{1} [%ptr], {2};\n",
                                g.name,
                                ptx_ty(g.ret_ty),
                                ptx_operand(g, r, g.ret_ty)?
                            ));
                        }
                        (false, Some(r)) if g.ret_ty != IrType::Void => {
                            out.push_str(&format!(
                                "    st.param.{} [{}_ret], {};\n",
                                ptx_ty(g.ret_ty),
                                g.name,
                                ptx_operand(g, r, g.ret_ty)?
                            ));
                        }
                        _ => {}
                    }
                    out.push_str("    ret;\n");
                }
            }
        }
        out.push_str("}\n\n");
    }
    Ok(out)
}

// --------------------------------------------------------------- SPIR-V ----

struct SpvBuilder {
    next_id: u32,
}

impl SpvBuilder {
    fn id(&mut self) -> u32 {
        let i = self.next_id;
        self.next_id += 1;
        i
    }
}

fn spv_inst(words: &mut Vec<u32>, opcode: u16, operands: &[u32]) {
    words.push((((1 + operands.len()) as u32) << 16) | u32::from(opcode));
    words.extend_from_slice(operands);
}

fn spv_string(s: &str) -> Vec<u32> {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0);
    while !bytes.len().is_multiple_of(4) {
        bytes.push(0);
    }
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect()
}

/// Emits a SPIR-V 1.6 module: Vulkan 1.3 `GLCompute` shader with `StorageBuffer`
/// bindings when `@shader` kernels exist, or a `Linkage` library module otherwise.
pub fn emit_vulkan_spirv(module: &IrModule) -> Result<Vec<u8>, String> {
    let fns = analyze_gpu_module(module)?;
    let has_kernels = fns.iter().any(|g| g.is_kernel);
    let mut b = SpvBuilder { next_id: 1 };

    let t_void = b.id();
    let t_bool = b.id();
    let t_i32 = b.id();
    let t_u32 = b.id();
    let t_i64 = b.id();
    let t_f64 = b.id();
    let t_ptr_i32 = b.id();
    let t_ptr_i64 = b.id();
    let t_ptr_f64 = b.id();

    // Compute-shader types (only emitted when `has_kernels` is true).
    let t_v3u32 = b.id();
    let t_ptr_in_v3u32 = b.id();
    let t_ptr_in_u32 = b.id();
    let t_rta_i64 = b.id();
    let t_rta_f64 = b.id();
    let t_blk_i64 = b.id();
    let t_blk_f64 = b.id();
    let t_ptr_sb_blk_i64 = b.id();
    let t_ptr_sb_blk_f64 = b.id();
    let t_ptr_sb_i64 = b.id();
    let t_ptr_sb_f64 = b.id();
    let gl_gid_var = b.id();
    let c_u32_0 = b.id();

    let ty_id = |t: IrType| match t {
        IrType::F64 => t_f64,
        IrType::Void => t_void,
        _ => t_i64,
    };
    let ptr_ty_id = |t: IrType| {
        if t == IrType::F64 {
            t_ptr_f64
        } else {
            t_ptr_i64
        }
    };
    let sb_blk_ptr_id = |t: IrType| {
        if t == IrType::F64 {
            t_ptr_sb_blk_f64
        } else {
            t_ptr_sb_blk_i64
        }
    };
    let sb_elem_ptr_id = |t: IrType| {
        if t == IrType::F64 {
            t_ptr_sb_f64
        } else {
            t_ptr_sb_i64
        }
    };

    let mut fn_ids: BTreeMap<String, u32> = BTreeMap::new();
    for g in &fns {
        fn_ids.insert(g.name.clone(), b.id());
    }
    let mut fn_types: BTreeMap<(u32, Vec<u32>), u32> = BTreeMap::new();
    let mut consts32: BTreeMap<u32, u32> = BTreeMap::new();
    let mut consts64: BTreeMap<(u32, u64), u32> = BTreeMap::new();

    // Ensure 0 and 1 constants exist for bool->i64 conversions, zero-init, and dispatch.
    let c_i64_0 = *consts64.entry((t_i64, 0)).or_insert_with(|| b.id());
    let c_i64_1 = *consts64.entry((t_i64, 1)).or_insert_with(|| b.id());
    let c_f64_0 = *consts64
        .entry((t_f64, 0.0_f64.to_bits()))
        .or_insert_with(|| b.id());
    let _ = *consts32.entry(0).or_insert_with(|| b.id());

    let mut add_const64 = |b: &mut SpvBuilder, t: IrType, o: Operand| {
        let entry = match (t, o) {
            (IrType::F64, Operand::ConstF(v)) => Some((t_f64, v.to_bits())),
            (IrType::F64, Operand::ConstI(v)) => Some((t_f64, (v as f64).to_bits())),
            (_, Operand::ConstI(v)) => Some((t_i64, v as u64)),
            _ => None,
        };
        if let Some(k) = entry {
            consts64.entry(k).or_insert_with(|| b.id());
        }
    };

    // Pass 1: discover function types and all 32-bit/64-bit constants.
    let mut fn_type_of: Vec<u32> = Vec::new();
    for g in &fns {
        let key = (
            ty_id(g.ret_ty),
            g.param_tys.iter().map(|t| ty_id(*t)).collect::<Vec<_>>(),
        );
        let id = *fn_types.entry(key).or_insert_with(|| b.id());
        fn_type_of.push(id);

        for bb in &g.blocks {
            consts32.entry(bb.id).or_insert_with(|| b.id());
            for inst in &bb.insts {
                match &inst.kind {
                    GKind::Copy(a) | GKind::StoreSlot(_, a) | GKind::Neg(a) => {
                        add_const64(&mut b, inst.ty, *a);
                    }
                    GKind::Not(a) => add_const64(&mut b, IrType::I64, *a),
                    GKind::LoadSlot(_) => {}
                    GKind::Bin(_, a, c) => {
                        add_const64(&mut b, inst.ty, *a);
                        add_const64(&mut b, inst.ty, *c);
                    }
                    GKind::Cmp(_, cty, a, c) => {
                        add_const64(&mut b, *cty, *a);
                        add_const64(&mut b, *cty, *c);
                    }
                    GKind::And(a, c) | GKind::Or(a, c) => {
                        add_const64(&mut b, IrType::I64, *a);
                        add_const64(&mut b, IrType::I64, *c);
                    }
                    GKind::Call(callee, args) => {
                        if let Some(cf) = fns.iter().find(|x| &x.name == callee) {
                            for (idx, a) in args.iter().enumerate() {
                                add_const64(&mut b, cf.param_tys[idx], *a);
                            }
                        }
                    }
                    GKind::Select {
                        pred_fn,
                        claim,
                        captures,
                        fallback,
                    } => {
                        add_const64(&mut b, inst.ty, *claim);
                        if let Some(cf) = fns.iter().find(|x| &x.name == pred_fn) {
                            for (idx, c) in captures.iter().enumerate() {
                                add_const64(&mut b, cf.param_tys[1 + idx], *c);
                            }
                        }
                        add_const64(&mut b, inst.ty, *fallback);
                    }
                }
            }
            match bb.term {
                GTerm::Jump(t) => {
                    consts32.entry(t).or_insert_with(|| b.id());
                }
                GTerm::BranchIf {
                    cond,
                    then_bb,
                    else_bb,
                } => {
                    add_const64(&mut b, IrType::I64, cond);
                    consts32.entry(then_bb).or_insert_with(|| b.id());
                    consts32.entry(else_bb).or_insert_with(|| b.id());
                }
                GTerm::Ret(Some(r)) => add_const64(&mut b, g.ret_ty, r),
                GTerm::Ret(None) => {}
            }
        }
    }

    // Pass 2: emit function bodies.
    let mut body_words: Vec<u32> = Vec::new();
    for (gi, g) in fns.iter().enumerate() {
        let fid = fn_ids[&g.name];
        spv_inst(
            &mut body_words,
            54,
            &[ty_id(g.ret_ty), fid, 0, fn_type_of[gi]],
        );
        let mut param_ids = Vec::new();
        for t in &g.param_tys {
            let pid = b.id();
            spv_inst(&mut body_words, 55, &[ty_id(*t), pid]);
            param_ids.push(pid);
        }

        let entry_label = b.id();
        spv_inst(&mut body_words, 248, &[entry_label]);

        // Allocate Function-storage OpVariables at the top of the entry block (SPIR-V rule).
        let multi = !g.is_single_block();
        let bb_var = if multi {
            let v = b.id();
            spv_inst(&mut body_words, 59, &[t_ptr_i32, v, 7]);
            Some(v)
        } else {
            None
        };
        let mut slot_vars: BTreeMap<u32, u32> = BTreeMap::new();
        for (&s, &ty) in &g.slot_tys {
            if ty != IrType::Void {
                let v = b.id();
                spv_inst(&mut body_words, 59, &[ptr_ty_id(ty), v, 7]);
                slot_vars.insert(s, v);
            }
        }
        let mut temp_vars: BTreeMap<ValueId, u32> = BTreeMap::new();
        if multi {
            for (&vid, &ty) in &g.temp_tys {
                if ty != IrType::Void {
                    let v = b.id();
                    spv_inst(&mut body_words, 59, &[ptr_ty_id(ty), v, 7]);
                    temp_vars.insert(vid, v);
                }
            }
        }

        // Zero-initialize variables.
        if let Some(bv) = bb_var {
            spv_inst(&mut body_words, 62, &[bv, consts32[&0]]);
        }
        for (&s, &v) in &slot_vars {
            let zero = if g.slot_tys[&s] == IrType::F64 {
                c_f64_0
            } else {
                c_i64_0
            };
            spv_inst(&mut body_words, 62, &[v, zero]);
        }
        for (&vid, &v) in &temp_vars {
            let zero = if g.temp_tys[&vid] == IrType::F64 {
                c_f64_0
            } else {
                c_i64_0
            };
            spv_inst(&mut body_words, 62, &[v, zero]);
        }

        let mut ssa_temps: BTreeMap<ValueId, u32> = BTreeMap::new();

        #[allow(clippy::too_many_arguments)]
        let emit_operand = |b: &mut SpvBuilder,
                            words: &mut Vec<u32>,
                            o: Operand,
                            want: IrType,
                            ssa_temps: &BTreeMap<ValueId, u32>|
         -> Result<u32, String> {
            match o {
                Operand::Param(i) => {
                    if g.param_tys[i as usize] != want {
                        return Err(format!(
                            "implicit int/float conversion in `{}` not supported in SPIR-V",
                            g.name
                        ));
                    }
                    Ok(param_ids[i as usize])
                }
                Operand::Temp(v) => {
                    if g.operand_ty(o) != want {
                        return Err(format!(
                            "implicit int/float conversion in `{}` not supported in SPIR-V",
                            g.name
                        ));
                    }
                    if let Some(&ptr) = temp_vars.get(&v) {
                        let ld = b.id();
                        spv_inst(words, 61, &[ty_id(want), ld, ptr]);
                        Ok(ld)
                    } else {
                        ssa_temps
                            .get(&v)
                            .copied()
                            .ok_or_else(|| format!("SPIR-V: %{v} undefined in `{}`", g.name))
                    }
                }
                Operand::ConstF(v) if want == IrType::F64 => Ok(consts64[&(t_f64, v.to_bits())]),
                Operand::ConstI(v) if want == IrType::F64 => {
                    Ok(consts64[&(t_f64, (v as f64).to_bits())])
                }
                Operand::ConstI(v) => Ok(consts64[&(t_i64, v as u64)]),
                Operand::ConstF(_) => Err(format!(
                    "float constant in integer SPIR-V op in `{}`",
                    g.name
                )),
            }
        };

        let emit_block_insts = |b: &mut SpvBuilder,
                                words: &mut Vec<u32>,
                                bb: &GBlock,
                                ssa_temps: &mut BTreeMap<ValueId, u32>|
         -> Result<(), String> {
            for inst in &bb.insts {
                let rt = ty_id(inst.ty);
                let result_val = match &inst.kind {
                    GKind::Copy(a) => emit_operand(b, words, *a, inst.ty, ssa_temps)?,
                    GKind::LoadSlot(s) => {
                        let rid = b.id();
                        spv_inst(words, 61, &[rt, rid, slot_vars[s]]);
                        rid
                    }
                    GKind::StoreSlot(s, a) => {
                        let av = emit_operand(b, words, *a, inst.ty, ssa_temps)?;
                        spv_inst(words, 62, &[slot_vars[s], av]);
                        av
                    }
                    GKind::Neg(a) => {
                        let rid = b.id();
                        let op = if inst.ty == IrType::F64 { 127 } else { 126 };
                        let av = emit_operand(b, words, *a, inst.ty, ssa_temps)?;
                        spv_inst(words, op, &[rt, rid, av]);
                        rid
                    }
                    GKind::Not(a) => {
                        let av = emit_operand(b, words, *a, IrType::I64, ssa_temps)?;
                        let cmp = b.id();
                        spv_inst(words, 170, &[t_bool, cmp, av, c_i64_0]); // OpIEqual
                        let rid = b.id();
                        spv_inst(words, 169, &[t_i64, rid, cmp, c_i64_1, c_i64_0]); // OpSelect
                        rid
                    }
                    GKind::Bin(k, a, c) => {
                        let f = inst.ty == IrType::F64;
                        let op = match (k, f) {
                            (BinKind::Add, true) => 129,
                            (BinKind::Add, false) => 128,
                            (BinKind::Sub, true) => 131,
                            (BinKind::Sub, false) => 130,
                            (BinKind::Mul, true) => 133,
                            (BinKind::Mul, false) => 132,
                            (BinKind::Div, true) => 136,
                            (BinKind::Div, false) => 135,
                            (BinKind::Rem, false) => 139,
                            (BinKind::Shr, false) => 194, // OpShiftRightLogical
                            (BinKind::Shl, false) => 196, // OpShiftLeftLogical
                            (BinKind::BitOr, false) => 197, // OpBitwiseOr
                            (BinKind::BitXor, false) => 198, // OpBitwiseXor
                            (BinKind::BitAnd, false) => 199, // OpBitwiseAnd
                            (_, true) => {
                                return Err(format!(
                                    "float bitwise/rem op `{k:?}` unsupported in SPIR-V in `{}`",
                                    g.name
                                ))
                            }
                        };
                        let av = emit_operand(b, words, *a, inst.ty, ssa_temps)?;
                        let cv = emit_operand(b, words, *c, inst.ty, ssa_temps)?;
                        let rid = b.id();
                        spv_inst(words, op, &[rt, rid, av, cv]);
                        rid
                    }
                    GKind::Cmp(k, cmp_ty, a, c) => {
                        let is_f = *cmp_ty == IrType::F64;
                        let op = match (k, is_f) {
                            (CmpKind::Eq, true) => 180,     // OpFOrdEqual
                            (CmpKind::NotEq, true) => 183,  // OpFUnordNotEqual (NaN != NaN)
                            (CmpKind::Lt, true) => 184,     // OpFOrdLessThan
                            (CmpKind::Gt, true) => 186,     // OpFOrdGreaterThan
                            (CmpKind::LtEq, true) => 188,   // OpFOrdLessThanEqual
                            (CmpKind::GtEq, true) => 190,   // OpFOrdGreaterThanEqual
                            (CmpKind::Eq, false) => 170,    // OpIEqual
                            (CmpKind::NotEq, false) => 171, // OpINotEqual
                            (CmpKind::Gt, false) => 173,    // OpSGreaterThan
                            (CmpKind::GtEq, false) => 175,  // OpSGreaterThanEqual
                            (CmpKind::Lt, false) => 177,    // OpSLessThan
                            (CmpKind::LtEq, false) => 179,  // OpSLessThanEqual
                        };
                        let av = emit_operand(b, words, *a, *cmp_ty, ssa_temps)?;
                        let cv = emit_operand(b, words, *c, *cmp_ty, ssa_temps)?;
                        let cmp = b.id();
                        spv_inst(words, op, &[t_bool, cmp, av, cv]);
                        let rid = b.id();
                        spv_inst(words, 169, &[t_i64, rid, cmp, c_i64_1, c_i64_0]);
                        rid
                    }
                    GKind::And(a, c) | GKind::Or(a, c) => {
                        let av = emit_operand(b, words, *a, IrType::I64, ssa_temps)?;
                        let cv = emit_operand(b, words, *c, IrType::I64, ssa_temps)?;
                        let ba = b.id();
                        spv_inst(words, 171, &[t_bool, ba, av, c_i64_0]);
                        let bc = b.id();
                        spv_inst(words, 171, &[t_bool, bc, cv, c_i64_0]);
                        let comb = b.id();
                        let lop = if matches!(inst.kind, GKind::And(_, _)) {
                            167
                        } else {
                            166
                        };
                        spv_inst(words, lop, &[t_bool, comb, ba, bc]);
                        let rid = b.id();
                        spv_inst(words, 169, &[t_i64, rid, comb, c_i64_1, c_i64_0]);
                        rid
                    }
                    GKind::Call(callee, args) => {
                        let callee_fn = fns
                            .iter()
                            .find(|x| &x.name == callee)
                            .ok_or("unknown callee")?;
                        let rid = b.id();
                        let mut ops = vec![rt, rid, fn_ids[callee]];
                        for (i, a) in args.iter().enumerate() {
                            ops.push(emit_operand(
                                b,
                                words,
                                *a,
                                callee_fn.param_tys[i],
                                ssa_temps,
                            )?);
                        }
                        spv_inst(words, 57, &ops);
                        rid
                    }
                    GKind::Select {
                        pred_fn,
                        claim,
                        captures,
                        fallback,
                    } => {
                        let callee_fn = fns
                            .iter()
                            .find(|x| &x.name == pred_fn)
                            .ok_or("unknown pred")?;
                        let cv = emit_operand(b, words, *claim, callee_fn.param_tys[0], ssa_temps)?;
                        let fv = emit_operand(b, words, *fallback, inst.ty, ssa_temps)?;
                        let pred_res = b.id();
                        let mut call_ops = vec![t_i64, pred_res, fn_ids[pred_fn], cv];
                        for (idx, c) in captures.iter().enumerate() {
                            call_ops.push(emit_operand(
                                b,
                                words,
                                *c,
                                callee_fn.param_tys[1 + idx],
                                ssa_temps,
                            )?);
                        }
                        spv_inst(words, 57, &call_ops);
                        let cond_b = b.id();
                        spv_inst(words, 171, &[t_bool, cond_b, pred_res, c_i64_0]);
                        let rid = b.id();
                        spv_inst(words, 169, &[rt, rid, cond_b, cv, fv]);
                        rid
                    }
                };
                if inst.ty != IrType::Void {
                    if let Some(&ptr) = temp_vars.get(&inst.dst) {
                        spv_inst(words, 62, &[ptr, result_val]);
                    } else {
                        ssa_temps.insert(inst.dst, result_val);
                    }
                }
            }
            Ok(())
        };

        if !multi {
            let bb = &g.blocks[0];
            emit_block_insts(&mut b, &mut body_words, bb, &mut ssa_temps)?;
            match bb.term {
                GTerm::Ret(Some(r)) if g.ret_ty != IrType::Void => {
                    let rv = emit_operand(&mut b, &mut body_words, r, g.ret_ty, &ssa_temps)?;
                    spv_inst(&mut body_words, 254, &[rv]);
                }
                _ => spv_inst(&mut body_words, 253, &[]),
            }
        } else {
            let bv = bb_var.expect("bb_var allocated");
            let l_header = b.id();
            let l_dispatch = b.id();
            let l_sw_merge = b.id();
            let l_continue = b.id();
            let l_default = b.id();
            let l_exit = b.id();
            let bb_labels: Vec<(BlockId, u32)> =
                g.blocks.iter().map(|bb| (bb.id, b.id())).collect();

            // Entry -> loop header
            spv_inst(&mut body_words, 249, &[l_header]);

            // Loop header with OpLoopMerge
            spv_inst(&mut body_words, 248, &[l_header]);
            spv_inst(&mut body_words, 246, &[l_exit, l_continue, 0]);
            spv_inst(&mut body_words, 249, &[l_dispatch]);

            // Dispatch block with OpSelectionMerge (merging inside the loop construct) + OpSwitch
            spv_inst(&mut body_words, 248, &[l_dispatch]);
            let cur_bb = b.id();
            spv_inst(&mut body_words, 61, &[t_i32, cur_bb, bv]);
            spv_inst(&mut body_words, 247, &[l_sw_merge, 0]);
            let mut sw_ops = vec![cur_bb, l_default];
            for &(bid, lbl) in &bb_labels {
                sw_ops.push(bid);
                sw_ops.push(lbl);
            }
            spv_inst(&mut body_words, 251, &sw_ops);

            // Emit each basic block case
            for (bb, &(_, lbl)) in g.blocks.iter().zip(bb_labels.iter()) {
                spv_inst(&mut body_words, 248, &[lbl]);
                emit_block_insts(&mut b, &mut body_words, bb, &mut ssa_temps)?;
                match bb.term {
                    GTerm::Jump(target) => {
                        spv_inst(&mut body_words, 62, &[bv, consts32[&target]]);
                        spv_inst(&mut body_words, 249, &[l_sw_merge]);
                    }
                    GTerm::BranchIf {
                        cond,
                        then_bb,
                        else_bb,
                    } => {
                        let cv =
                            emit_operand(&mut b, &mut body_words, cond, IrType::I64, &ssa_temps)?;
                        let cb = b.id();
                        spv_inst(&mut body_words, 171, &[t_bool, cb, cv, c_i64_0]);
                        let next_bb = b.id();
                        spv_inst(
                            &mut body_words,
                            169,
                            &[t_i32, next_bb, cb, consts32[&then_bb], consts32[&else_bb]],
                        );
                        spv_inst(&mut body_words, 62, &[bv, next_bb]);
                        spv_inst(&mut body_words, 249, &[l_sw_merge]);
                    }
                    GTerm::Ret(Some(r)) if g.ret_ty != IrType::Void => {
                        let rv = emit_operand(&mut b, &mut body_words, r, g.ret_ty, &ssa_temps)?;
                        spv_inst(&mut body_words, 254, &[rv]);
                    }
                    GTerm::Ret(_) => spv_inst(&mut body_words, 253, &[]),
                }
            }

            // Default case breaks out of loop
            spv_inst(&mut body_words, 248, &[l_default]);
            spv_inst(&mut body_words, 249, &[l_exit]);

            // Switch merge block branches to loop continue target
            spv_inst(&mut body_words, 248, &[l_sw_merge]);
            spv_inst(&mut body_words, 249, &[l_continue]);

            // Continue block loops back to header
            spv_inst(&mut body_words, 248, &[l_continue]);
            spv_inst(&mut body_words, 249, &[l_header]);

            // Exit block returns default value / void
            spv_inst(&mut body_words, 248, &[l_exit]);
            match g.ret_ty {
                IrType::Void => spv_inst(&mut body_words, 253, &[]),
                IrType::F64 => spv_inst(&mut body_words, 254, &[c_f64_0]),
                _ => spv_inst(&mut body_words, 254, &[c_i64_0]),
            }
        }
        spv_inst(&mut body_words, 56, &[]);
    }

    // For `@shader` kernels, generate Vulkan 1.3 GLCompute entry-point wrappers
    // backed by StorageBuffer bindings (DescriptorSet 0, Binding 0..N).
    struct EntryPointInfo {
        ep_id: u32,
        name: String,
        interface_vars: Vec<u32>,
    }
    struct SbGlobal {
        var_id: u32,
        ptr_ty: u32,
        binding: u32,
        readonly: bool,
    }
    let mut entry_points: Vec<EntryPointInfo> = Vec::new();
    let mut sb_globals: Vec<SbGlobal> = Vec::new();

    if has_kernels {
        let ep_fn_ty = *fn_types
            .entry((t_void, Vec::new()))
            .or_insert_with(|| b.id());
        let mut next_binding: u32 = 0;

        for g in &fns {
            if !g.is_kernel {
                continue;
            }
            let ep_id = b.id();
            let mut iface = vec![gl_gid_var];
            let mut in_vars = Vec::new();
            for &pt in &g.param_tys {
                let vid = b.id();
                sb_globals.push(SbGlobal {
                    var_id: vid,
                    ptr_ty: sb_blk_ptr_id(pt),
                    binding: next_binding,
                    readonly: true,
                });
                next_binding += 1;
                iface.push(vid);
                in_vars.push((vid, pt));
            }
            let out_var = if g.ret_ty != IrType::Void {
                let vid = b.id();
                sb_globals.push(SbGlobal {
                    var_id: vid,
                    ptr_ty: sb_blk_ptr_id(g.ret_ty),
                    binding: next_binding,
                    readonly: false,
                });
                next_binding += 1;
                iface.push(vid);
                Some(vid)
            } else {
                None
            };

            // Emit entry point wrapper function body:
            //   tid = gl_GlobalInvocationID.x
            //   args[i] = in_buf[i].data[tid]
            //   res = fn_kernel(args...)
            //   out_buf.data[tid] = res
            spv_inst(&mut body_words, 54, &[t_void, ep_id, 0, ep_fn_ty]);
            let lbl = b.id();
            spv_inst(&mut body_words, 248, &[lbl]);
            let gid_ptr = b.id();
            spv_inst(
                &mut body_words,
                65,
                &[t_ptr_in_u32, gid_ptr, gl_gid_var, c_u32_0],
            ); // OpAccessChain
            let tid = b.id();
            spv_inst(&mut body_words, 61, &[t_u32, tid, gid_ptr]); // OpLoad

            let mut call_ops = vec![ty_id(g.ret_ty), b.id(), fn_ids[&g.name]];
            let call_res = call_ops[1];
            for (var_id, pt) in in_vars {
                let eptr = b.id();
                spv_inst(
                    &mut body_words,
                    65,
                    &[sb_elem_ptr_id(pt), eptr, var_id, c_u32_0, tid],
                );
                let val = b.id();
                spv_inst(&mut body_words, 61, &[ty_id(pt), val, eptr]);
                call_ops.push(val);
            }
            spv_inst(&mut body_words, 57, &call_ops); // OpFunctionCall

            if let Some(ov) = out_var {
                let optr = b.id();
                spv_inst(
                    &mut body_words,
                    65,
                    &[sb_elem_ptr_id(g.ret_ty), optr, ov, c_u32_0, tid],
                );
                spv_inst(&mut body_words, 62, &[optr, call_res]); // OpStore
            }
            spv_inst(&mut body_words, 253, &[]); // OpReturn
            spv_inst(&mut body_words, 56, &[]); // OpFunctionEnd

            entry_points.push(EntryPointInfo {
                ep_id,
                name: g.name.clone(),
                interface_vars: iface,
            });
        }
    }

    // Assemble in the logical layout mandated by the SPIR-V spec (section 2.4).
    let mut w: Vec<u32> = vec![0x0723_0203, 0x0001_0600, 0, 0, 0];
    spv_inst(&mut w, 17, &[1]); // Capability Shader
    if !has_kernels {
        spv_inst(&mut w, 17, &[5]); // Capability Linkage (library mode only)
    }
    spv_inst(&mut w, 17, &[10]); // Capability Float64
    spv_inst(&mut w, 17, &[11]); // Capability Int64
    spv_inst(&mut w, 14, &[0, 1]); // MemoryModel Logical GLSL450

    // Entry points & execution modes (Vulkan GLCompute mode).
    for ep in &entry_points {
        let mut ops = vec![5, ep.ep_id]; // ExecutionModel::GLCompute = 5
        ops.extend(spv_string(&ep.name));
        ops.extend(&ep.interface_vars);
        spv_inst(&mut w, 15, &ops); // OpEntryPoint
    }
    for ep in &entry_points {
        spv_inst(&mut w, 16, &[ep.ep_id, 17, 64, 1, 1]); // OpExecutionMode LocalSize 64 1 1
    }

    // Debug names.
    for g in &fns {
        let mut ops = vec![fn_ids[&g.name]];
        ops.extend(spv_string(&g.name));
        spv_inst(&mut w, 5, &ops); // OpName
    }

    // Annotations / Decorations.
    if !has_kernels {
        for g in &fns {
            let mut ops = vec![fn_ids[&g.name], 41]; // Decorate LinkageAttributes
            ops.extend(spv_string(&g.name));
            ops.push(0); // Export
            spv_inst(&mut w, 71, &ops);
        }
    } else {
        spv_inst(&mut w, 71, &[gl_gid_var, 11, 28]); // BuiltIn GlobalInvocationId
        spv_inst(&mut w, 71, &[t_rta_i64, 6, 8]); // ArrayStride 8
        spv_inst(&mut w, 71, &[t_rta_f64, 6, 8]); // ArrayStride 8
        spv_inst(&mut w, 71, &[t_blk_i64, 2]); // Block
        spv_inst(&mut w, 71, &[t_blk_f64, 2]); // Block
        spv_inst(&mut w, 72, &[t_blk_i64, 0, 35, 0]); // MemberDecorate Offset 0
        spv_inst(&mut w, 72, &[t_blk_f64, 0, 35, 0]); // MemberDecorate Offset 0
        for sb in &sb_globals {
            spv_inst(&mut w, 71, &[sb.var_id, 34, 0]); // DescriptorSet 0
            spv_inst(&mut w, 71, &[sb.var_id, 33, sb.binding]); // Binding N
            if sb.readonly {
                spv_inst(&mut w, 71, &[sb.var_id, 24]); // NonWritable
            }
        }
    }

    // Types, Constants, Global Variables.
    spv_inst(&mut w, 19, &[t_void]);
    spv_inst(&mut w, 20, &[t_bool]);
    spv_inst(&mut w, 21, &[t_i32, 32, 1]);
    if has_kernels {
        spv_inst(&mut w, 21, &[t_u32, 32, 0]);
    }
    spv_inst(&mut w, 21, &[t_i64, 64, 1]);
    spv_inst(&mut w, 22, &[t_f64, 64]);
    spv_inst(&mut w, 32, &[t_ptr_i32, 7, t_i32]);
    spv_inst(&mut w, 32, &[t_ptr_i64, 7, t_i64]);
    spv_inst(&mut w, 32, &[t_ptr_f64, 7, t_f64]);
    if has_kernels {
        spv_inst(&mut w, 23, &[t_v3u32, t_u32, 3]);
        spv_inst(&mut w, 32, &[t_ptr_in_v3u32, 1, t_v3u32]);
        spv_inst(&mut w, 32, &[t_ptr_in_u32, 1, t_u32]);
        spv_inst(&mut w, 29, &[t_rta_i64, t_i64]);
        spv_inst(&mut w, 29, &[t_rta_f64, t_f64]);
        spv_inst(&mut w, 30, &[t_blk_i64, t_rta_i64]);
        spv_inst(&mut w, 30, &[t_blk_f64, t_rta_f64]);
        spv_inst(&mut w, 32, &[t_ptr_sb_blk_i64, 12, t_blk_i64]);
        spv_inst(&mut w, 32, &[t_ptr_sb_blk_f64, 12, t_blk_f64]);
        spv_inst(&mut w, 32, &[t_ptr_sb_i64, 12, t_i64]);
        spv_inst(&mut w, 32, &[t_ptr_sb_f64, 12, t_f64]);
    }
    for ((ret, params), id) in &fn_types {
        let mut ops = vec![*id, *ret];
        ops.extend(params);
        spv_inst(&mut w, 33, &ops);
    }
    if has_kernels {
        spv_inst(&mut w, 43, &[t_u32, c_u32_0, 0]);
    }
    for (&val, &id) in &consts32 {
        spv_inst(&mut w, 43, &[t_i32, id, val]);
    }
    for (&(tid, bits), &id) in &consts64 {
        spv_inst(
            &mut w,
            43,
            &[tid, id, (bits & 0xFFFF_FFFF) as u32, (bits >> 32) as u32],
        );
    }
    if has_kernels {
        spv_inst(&mut w, 59, &[t_ptr_in_v3u32, gl_gid_var, 1]); // Input GlobalInvocationId
        for sb in &sb_globals {
            spv_inst(&mut w, 59, &[sb.ptr_ty, sb.var_id, 12]); // StorageBuffer
        }
    }
    w.extend(body_words);
    w[3] = b.next_id; // bound

    Ok(w.iter().flat_map(|x| x.to_le_bytes()).collect())
}

// ------------------------------------------------------------ WebGPU WGSL ---

fn wgsl_ty(t: IrType) -> &'static str {
    match t {
        IrType::F64 => "f32", // WGSL has no f64; Apsis f64 lowers to 32-bit f32
        _ => "i32",           // WGSL has no i64; integers & bools lower to i32
    }
}

fn wgsl_zero(t: IrType) -> &'static str {
    if t == IrType::F64 {
        "0.0f"
    } else {
        "0i"
    }
}

fn wgsl_i32_lit(v: i64) -> String {
    let iv = v as i32;
    if iv == i32::MIN {
        "(-2147483647i - 1i)".to_string()
    } else {
        format!("{iv}i")
    }
}

fn wgsl_operand(o: Operand) -> String {
    match o {
        Operand::Param(i) => format!("p{i}"),
        Operand::ConstF(v) => format!("{v:?}f"),
        Operand::ConstI(v) => wgsl_i32_lit(v),
        Operand::Temp(v) => format!("v{v}"),
    }
}

fn wgsl_emit_inst(out: &mut String, indent: &str, inst: &GInst, predeclared: bool) {
    let assign_lhs = if predeclared {
        format!("v{}", inst.dst)
    } else {
        format!("let v{}: {}", inst.dst, wgsl_ty(inst.ty))
    };
    match &inst.kind {
        GKind::Copy(a) => {
            out.push_str(&format!("{indent}{assign_lhs} = {};\n", wgsl_operand(*a)));
        }
        GKind::LoadSlot(s) => {
            out.push_str(&format!("{indent}{assign_lhs} = s{s};\n"));
        }
        GKind::StoreSlot(s, a) => {
            let rhs = wgsl_operand(*a);
            out.push_str(&format!("{indent}s{s} = {rhs};\n"));
            out.push_str(&format!("{indent}{assign_lhs} = s{s};\n"));
            if !predeclared {
                out.push_str(&format!("{indent}_ = v{};\n", inst.dst));
            }
        }
        GKind::Neg(a) => {
            out.push_str(&format!(
                "{indent}{assign_lhs} = -({});\n",
                wgsl_operand(*a)
            ));
        }
        GKind::Not(a) => {
            out.push_str(&format!(
                "{indent}{assign_lhs} = select(0i, 1i, {} == 0i);\n",
                wgsl_operand(*a)
            ));
        }
        GKind::Bin(k, a, b) => match k {
            BinKind::Shl => {
                out.push_str(&format!(
                    "{indent}{assign_lhs} = ({} << (u32({}) & 31u));\n",
                    wgsl_operand(*a),
                    wgsl_operand(*b)
                ));
            }
            BinKind::Shr => {
                out.push_str(&format!(
                    "{indent}{assign_lhs} = bitcast<i32>(bitcast<u32>({}) >> (u32({}) & 31u));\n",
                    wgsl_operand(*a),
                    wgsl_operand(*b)
                ));
            }
            _ => {
                let sym = match k {
                    BinKind::Add => "+",
                    BinKind::Sub => "-",
                    BinKind::Mul => "*",
                    BinKind::Div => "/",
                    BinKind::Rem => "%",
                    BinKind::BitAnd => "&",
                    BinKind::BitOr => "|",
                    BinKind::BitXor => "^",
                    BinKind::Shl | BinKind::Shr => unreachable!(),
                };
                out.push_str(&format!(
                    "{indent}{assign_lhs} = ({} {sym} {});\n",
                    wgsl_operand(*a),
                    wgsl_operand(*b)
                ));
            }
        },
        GKind::Cmp(k, _, a, b) => {
            let sym = match k {
                CmpKind::Eq => "==",
                CmpKind::NotEq => "!=",
                CmpKind::Lt => "<",
                CmpKind::LtEq => "<=",
                CmpKind::Gt => ">",
                CmpKind::GtEq => ">=",
            };
            out.push_str(&format!(
                "{indent}{assign_lhs} = select(0i, 1i, {} {sym} {});\n",
                wgsl_operand(*a),
                wgsl_operand(*b)
            ));
        }
        GKind::And(a, b) => {
            out.push_str(&format!(
                "{indent}{assign_lhs} = select(0i, 1i, ({} != 0i) && ({} != 0i));\n",
                wgsl_operand(*a),
                wgsl_operand(*b)
            ));
        }
        GKind::Or(a, b) => {
            out.push_str(&format!(
                "{indent}{assign_lhs} = select(0i, 1i, ({} != 0i) || ({} != 0i));\n",
                wgsl_operand(*a),
                wgsl_operand(*b)
            ));
        }
        GKind::Call(callee, args) => {
            let arg_str = args
                .iter()
                .map(|a| wgsl_operand(*a))
                .collect::<Vec<_>>()
                .join(", ");
            if inst.ty == IrType::Void {
                out.push_str(&format!("{indent}{callee}({arg_str});\n"));
            } else {
                out.push_str(&format!("{indent}{assign_lhs} = {callee}({arg_str});\n"));
            }
        }
        GKind::Select {
            pred_fn,
            claim,
            captures,
            fallback,
        } => {
            let mut call_args = Vec::with_capacity(1 + captures.len());
            call_args.push(wgsl_operand(*claim));
            for c in captures {
                call_args.push(wgsl_operand(*c));
            }
            out.push_str(&format!(
                "{indent}{assign_lhs} = select({}, {}, {pred_fn}({}) != 0i);\n",
                wgsl_operand(*fallback),
                wgsl_operand(*claim),
                call_args.join(", ")
            ));
        }
    }
}

/// Emits WebGPU Shading Language (WGSL 1.0) compute shaders for `@shader` kernels
/// and transitive helper functions, with zero external toolchain dependencies.
pub fn emit_webgpu_wgsl(module: &IrModule) -> Result<String, String> {
    let fns = analyze_gpu_module(module)?;
    let mut out = String::from(
        "// Generated by Apsis Zero-LLVM WebGPU WGSL backend (https://apsislang.org)\n\
         // Note: Apsis f64/i64 are lowered to WebGPU f32/i32.\n\n",
    );

    // Emit storage buffer bindings for every `@shader` compute kernel.
    let mut binding_idx = 0u32;
    let mut kernel_bindings: BTreeMap<&str, (Vec<String>, Option<String>)> = BTreeMap::new();
    for g in &fns {
        if g.is_kernel {
            let mut in_names = Vec::with_capacity(g.param_names.len());
            for (i, n) in g.param_names.iter().enumerate() {
                let buf = format!("{}_in_{n}", g.name);
                out.push_str(&format!(
                    "@group(0) @binding({binding_idx}) var<storage, read> {buf}: array<{}>;\n",
                    wgsl_ty(g.param_tys[i])
                ));
                binding_idx += 1;
                in_names.push(buf);
            }
            let out_buf = if g.ret_ty != IrType::Void {
                let buf = format!("{}_out", g.name);
                out.push_str(&format!(
                    "@group(0) @binding({binding_idx}) var<storage, read_write> {buf}: array<{}>;\n",
                    wgsl_ty(g.ret_ty)
                ));
                binding_idx += 1;
                Some(buf)
            } else {
                None
            };
            kernel_bindings.insert(g.name.as_str(), (in_names, out_buf));
        }
    }
    if binding_idx > 0 {
        out.push('\n');
    }

    for g in &fns {
        if g.is_kernel {
            let (in_bufs, out_buf) = &kernel_bindings[g.name.as_str()];
            out.push_str(&format!(
                "@compute @workgroup_size(64)\nfn {}(@builtin(global_invocation_id) gid: vec3<u32>) {{\n    let tid: u32 = gid.x;\n",
                g.name
            ));
            for (i, buf) in in_bufs.iter().enumerate() {
                out.push_str(&format!(
                    "    let p{i}: {} = {buf}[tid];\n",
                    wgsl_ty(g.param_tys[i])
                ));
            }
            let out_target = out_buf.as_deref();
            wgsl_emit_fn_body(&mut out, g, out_target);
        } else {
            let params = g
                .param_tys
                .iter()
                .enumerate()
                .map(|(i, t)| format!("p{i}: {}", wgsl_ty(*t)))
                .collect::<Vec<_>>()
                .join(", ");
            if g.ret_ty == IrType::Void {
                out.push_str(&format!("fn {}({params}) {{\n", g.name));
            } else {
                out.push_str(&format!(
                    "fn {}({params}) -> {} {{\n",
                    g.name,
                    wgsl_ty(g.ret_ty)
                ));
            }
            wgsl_emit_fn_body(&mut out, g, None);
        }
        out.push_str("}\n\n");
    }

    Ok(out)
}

fn wgsl_emit_fn_body(out: &mut String, g: &GpuFn, out_buf: Option<&str>) {
    for (&s, &ty) in &g.slot_tys {
        if ty != IrType::Void {
            out.push_str(&format!(
                "    var s{s}: {} = {};\n",
                wgsl_ty(ty),
                wgsl_zero(ty)
            ));
        }
    }

    if g.is_single_block() {
        let bb = &g.blocks[0];
        for inst in &bb.insts {
            wgsl_emit_inst(out, "    ", inst, false);
        }
        if let GTerm::Ret(Some(r)) = bb.term {
            if let Some(buf) = out_buf {
                out.push_str(&format!("    {buf}[tid] = {};\n", wgsl_operand(r)));
            } else if !g.is_kernel && g.ret_ty != IrType::Void {
                out.push_str(&format!("    return {};\n", wgsl_operand(r)));
            }
        }
    } else {
        for (&vid, &ty) in &g.temp_tys {
            if ty != IrType::Void {
                out.push_str(&format!(
                    "    var v{vid}: {} = {};\n",
                    wgsl_ty(ty),
                    wgsl_zero(ty)
                ));
            }
        }
        out.push_str("    var _bb: u32 = 0u;\n    loop {\n        switch (_bb) {\n");
        for bb in &g.blocks {
            out.push_str(&format!("        case {}u: {{\n", bb.id));
            for inst in &bb.insts {
                wgsl_emit_inst(out, "            ", inst, true);
            }
            match bb.term {
                GTerm::Jump(target) => {
                    out.push_str(&format!("            _bb = {target}u;\n"));
                }
                GTerm::BranchIf {
                    cond,
                    then_bb,
                    else_bb,
                } => {
                    out.push_str(&format!(
                        "            _bb = select({else_bb}u, {then_bb}u, {} != 0i);\n",
                        wgsl_operand(cond)
                    ));
                }
                GTerm::Ret(opt_r) => {
                    if g.is_kernel {
                        if let (Some(r), Some(buf)) = (opt_r, out_buf) {
                            out.push_str(&format!(
                                "            {buf}[tid] = {};\n",
                                wgsl_operand(r)
                            ));
                        }
                        out.push_str("            return;\n");
                    } else if let (Some(r), true) = (opt_r, g.ret_ty != IrType::Void) {
                        out.push_str(&format!("            return {};\n", wgsl_operand(r)));
                    } else {
                        out.push_str("            return;\n");
                    }
                }
            }
            out.push_str("        }\n");
        }
        if g.is_kernel || g.ret_ty == IrType::Void {
            out.push_str("        default: {\n            return;\n        }\n");
        } else {
            out.push_str(&format!(
                "        default: {{\n            return {};\n        }}\n",
                wgsl_zero(g.ret_ty)
            ));
        }
        out.push_str("        }\n    }\n");
    }
}
