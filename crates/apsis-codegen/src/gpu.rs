//! Zero-LLVM GPU emitters: NVIDIA `PTX`, Apple `Metal` (MSL) and Khronos `SPIR-V`.
//!
//! All three share one analysis pass (`analyze_gpu_module`) that:
//!   * selects the functions reachable from `@shader` kernels (callee-first order),
//!   * resolves slot moves / params / constants into direct SSA operands,
//!   * lowers inter-function calls explicitly,
//!   * rejects anything outside the supported GPU subset with a clear error
//!     (multi-block control flow, recursion, effects, unsupported builtins).
//!
//! Supported subset today: single-basic-block functions over `f64`/`i64` with
//! `+ - * /`, unary negation and calls to other GPU-eligible functions.
//!
//! Validation status: Metal output is syntax-checked in tests with clang++ (when
//! available). PTX and SPIR-V are structurally emitted but have NOT been validated
//! with `ptxas` / `spirv-val`. SPIR-V is emitted as a `Linkage` library module
//! (exported functions); a GLCompute entry point with buffer bindings is not yet
//! generated.

use std::collections::{BTreeMap, BTreeSet};

use apsis_ir::{IrFunction, IrModule, IrType, OpCode, ValueId};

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
}

#[derive(Debug, Clone)]
enum GKind {
    Neg(Operand),
    Bin(BinKind, Operand, Operand),
    Call(String, Vec<Operand>),
}

#[derive(Debug, Clone)]
struct GInst {
    dst: ValueId,
    ty: IrType,
    kind: GKind,
}

#[derive(Debug, Clone)]
struct GpuFn {
    name: String,
    is_kernel: bool,
    param_names: Vec<String>,
    param_tys: Vec<IrType>,
    ret_ty: IrType,
    body: Vec<GInst>,
    ret: Option<Operand>,
}

impl GpuFn {
    fn operand_ty(&self, o: Operand) -> IrType {
        match o {
            Operand::Param(i) => self.param_tys[i as usize],
            Operand::ConstF(_) => IrType::F64,
            Operand::ConstI(_) => IrType::I64,
            Operand::Temp(v) => self
                .body
                .iter()
                .find(|g| g.dst == v)
                .map(|g| g.ty)
                .unwrap_or(IrType::I64),
        }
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
    if f.blocks.len() != 1 {
        return Err(format!(
            "GPU function `{}` uses control flow ({} basic blocks); only straight-line functions are supported on GPU targets today",
            f.name,
            f.blocks.len()
        ));
    }
    let mut names: BTreeMap<ValueId, Operand> = BTreeMap::new();
    let mut slots: BTreeMap<u32, Operand> = BTreeMap::new();
    let mut body = Vec::new();
    let mut ret = None;

    let get = |names: &BTreeMap<ValueId, Operand>, v: ValueId| -> Result<Operand, String> {
        names
            .get(&v)
            .copied()
            .ok_or_else(|| format!("GPU lowering in `{}`: value %{v} used before definition", f.name))
    };

    for &vid in &f.blocks[0].insts {
        let op = f.ops[vid as usize];
        match op.opcode {
            OpCode::Nop => {}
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
            OpCode::Move if op.flags == 0 => {
                let src = get(&names, op.b)?;
                slots.insert(op.a, src);
                names.insert(vid, src);
            }
            OpCode::Move => {
                let src = *slots
                    .get(&op.a)
                    .ok_or_else(|| format!("GPU lowering in `{}`: read of uninitialized slot {}", f.name, op.a))?;
                names.insert(vid, src);
            }
            OpCode::Neg => {
                let a = get(&names, op.a)?;
                body.push(GInst { dst: vid, ty: scalar_ty(op.ty)?, kind: GKind::Neg(a) });
                names.insert(vid, Operand::Temp(vid));
            }
            OpCode::Add | OpCode::Sub | OpCode::Mul | OpCode::Div => {
                let k = match op.opcode {
                    OpCode::Add => BinKind::Add,
                    OpCode::Sub => BinKind::Sub,
                    OpCode::Mul => BinKind::Mul,
                    _ => BinKind::Div,
                };
                let a = get(&names, op.a)?;
                let b = get(&names, op.b)?;
                body.push(GInst { dst: vid, ty: scalar_ty(op.ty)?, kind: GKind::Bin(k, a, b) });
                names.insert(vid, Operand::Temp(vid));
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
                    .map(|&a| get(&names, a))
                    .collect::<Result<Vec<_>, _>>()?;
                body.push(GInst {
                    dst: vid,
                    ty: scalar_ty(op.ty)?,
                    kind: GKind::Call(c.callee.clone(), args),
                });
                names.insert(vid, Operand::Temp(vid));
            }
            OpCode::Ret => ret = Some(get(&names, op.a)?),
            OpCode::RetVoid => {}
            other => {
                return Err(format!(
                    "GPU function `{}` uses `{other:?}`, which is not supported on GPU targets",
                    f.name
                ))
            }
        }
    }

    Ok(GpuFn {
        name: f.name.clone(),
        is_kernel: f.is_shader,
        param_names: f.params.iter().map(|(n, _, _)| n.clone()).collect(),
        param_tys: f
            .params
            .iter()
            .map(|(_, t, _)| scalar_ty(*t))
            .collect::<Result<_, _>>()?,
        ret_ty: scalar_ty(f.ret_ty)?,
        body,
        ret,
    })
}

/// Selects kernels + transitive callees in callee-first order and analyzes them.
fn analyze_gpu_module(module: &IrModule) -> Result<Vec<GpuFn>, String> {
    let by_name: BTreeMap<&str, &IrFunction> =
        module.functions.iter().map(|f| (f.name.as_str(), f)).collect();

    let mut roots: Vec<&str> = module
        .functions
        .iter()
        .filter(|f| f.is_shader)
        .map(|f| f.name.as_str())
        .collect();
    if roots.is_empty() {
        // No kernels: emit every single-block non-`main` function as a device library.
        roots = module
            .functions
            .iter()
            .filter(|f| f.name != "main" && f.blocks.len() == 1)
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
            return Err(format!("recursion through `{name}` is not supported on GPU targets"));
        }
        let f = by_name
            .get(name)
            .ok_or_else(|| format!("unknown GPU function `{name}`"))?;
        for c in &f.calls {
            if by_name.contains_key(c.callee.as_str()) {
                visit(c.callee.as_str(), by_name, done, on_stack, order)?;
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
        for inst in &g.body {
            if let GKind::Call(callee, _) = &inst.kind {
                if by_name[callee.as_str()].is_shader {
                    return Err(format!(
                        "`{}` calls kernel `{callee}`; kernels cannot be called from GPU code",
                        g.name
                    ));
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

fn msl_operand(g: &GpuFn, o: Operand) -> String {
    match o {
        Operand::Param(i) => format!("p{i}"),
        Operand::ConstF(v) => format!("{v:?}f"),
        Operand::ConstI(v) => format!("{v}L"),
        Operand::Temp(v) => {
            let _ = g;
            format!("v{v}")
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
                .map(|(i, n)| format!("const device {}* in_{n} [[buffer({i})]]", msl_ty(g.param_tys[i])))
                .collect();
            if g.ret_ty != IrType::Void {
                params.push(format!(
                    "device {}* out [[buffer({})]]",
                    msl_ty(g.ret_ty),
                    g.param_names.len()
                ));
            }
            params.push("uint tid [[thread_position_in_grid]]".to_string());
            out.push_str(&format!("kernel void {}({}) {{\n", g.name, params.join(", ")));
            for (i, n) in g.param_names.iter().enumerate() {
                out.push_str(&format!("    {} p{i} = in_{n}[tid];\n", msl_ty(g.param_tys[i])));
            }
        } else {
            let params = g
                .param_tys
                .iter()
                .enumerate()
                .map(|(i, t)| format!("{} p{i}", msl_ty(*t)))
                .collect::<Vec<_>>()
                .join(", ");
            out.push_str(&format!("inline {} {}({params}) {{\n", msl_ty(g.ret_ty), g.name));
        }

        for inst in &g.body {
            let rhs = match &inst.kind {
                GKind::Neg(a) => format!("-{}", msl_operand(g, *a)),
                GKind::Bin(k, a, b) => {
                    let sym = match k {
                        BinKind::Add => "+",
                        BinKind::Sub => "-",
                        BinKind::Mul => "*",
                        BinKind::Div => "/",
                    };
                    format!("{} {sym} {}", msl_operand(g, *a), msl_operand(g, *b))
                }
                GKind::Call(callee, args) => format!(
                    "{callee}({})",
                    args.iter().map(|a| msl_operand(g, *a)).collect::<Vec<_>>().join(", ")
                ),
            };
            out.push_str(&format!("    {} v{} = {rhs};\n", msl_ty(inst.ty), inst.dst));
        }

        match (g.is_kernel, g.ret) {
            (true, Some(r)) if g.ret_ty != IrType::Void => {
                out.push_str(&format!("    out[tid] = {};\n", msl_operand(g, r)));
            }
            (false, Some(r)) => out.push_str(&format!("    return {};\n", msl_operand(g, r))),
            _ => {}
        }
        out.push_str("}\n\n");
    }
    Ok(out)
}

// ------------------------------------------------------------------ PTX ----

fn ptx_ty(t: IrType) -> &'static str {
    if t == IrType::F64 { "f64" } else { "s64" }
}

fn ptx_operand(g: &GpuFn, o: Operand, want: IrType) -> Result<String, String> {
    match o {
        Operand::ConstF(v) if want == IrType::F64 => Ok(format!("0d{:016X}", v.to_bits())),
        Operand::ConstI(v) if want == IrType::F64 => Ok(format!("0d{:016X}", (v as f64).to_bits())),
        Operand::ConstI(v) => Ok(v.to_string()),
        Operand::ConstF(v) => Err(format!("float constant {v} used in integer PTX op in `{}`", g.name)),
        Operand::Param(i) => {
            if g.param_tys[i as usize] != want {
                return Err(format!("implicit int/float conversion of param {i} in `{}` is not supported in PTX", g.name));
            }
            Ok(format!("%a{i}"))
        }
        Operand::Temp(v) => {
            if g.operand_ty(o) != want {
                return Err(format!("implicit int/float conversion of %{v} in `{}` is not supported in PTX", g.name));
            }
            Ok(format!("%v{v}"))
        }
    }
}

pub fn emit_nvidia_ptx(module: &IrModule) -> Result<String, String> {
    let fns = analyze_gpu_module(module)?;
    let ret_tys: BTreeMap<&str, IrType> = fns.iter().map(|g| (g.name.as_str(), g.ret_ty)).collect();
    let param_tys: BTreeMap<&str, &Vec<IrType>> =
        fns.iter().map(|g| (g.name.as_str(), &g.param_tys)).collect();

    let mut out = String::from(
        "// Generated by Apsis Zero-LLVM PTX backend (https://apsislang.org)\n\
         // Not yet validated with ptxas.\n\
         .version 8.0\n\
         .target sm_90\n\
         .address_size 64\n\n",
    );

    for g in &fns {
        if g.is_kernel {
            let mut ps: Vec<String> = (0..g.param_tys.len()).map(|i| format!(".param .u64 {}_in{i}", g.name)).collect();
            if g.ret_ty != IrType::Void {
                ps.push(format!(".param .u64 {}_out", g.name));
            }
            out.push_str(&format!(".visible .entry {}(\n    {}\n)\n{{\n", g.name, ps.join(",\n    ")));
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

        for (i, t) in g.param_tys.iter().enumerate() {
            out.push_str(&format!("    .reg .{} %a{i};\n", ptx_ty(*t)));
        }
        for inst in &g.body {
            out.push_str(&format!("    .reg .{} %v{};\n", ptx_ty(inst.ty), inst.dst));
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
                out.push_str(&format!("    ld.param.{} %a{i}, [{}_p{i}];\n", ptx_ty(*t), g.name));
            }
        }

        for inst in &g.body {
            let t = inst.ty;
            let ty = ptx_ty(t);
            match &inst.kind {
                GKind::Neg(a) => {
                    out.push_str(&format!("    neg.{ty} %v{}, {};\n", inst.dst, ptx_operand(g, *a, t)?));
                }
                GKind::Bin(k, a, b) => {
                    let mnem = match (k, t == IrType::F64) {
                        (BinKind::Add, _) => format!("add.{ty}"),
                        (BinKind::Sub, _) => format!("sub.{ty}"),
                        (BinKind::Mul, true) => "mul.rn.f64".to_string(),
                        (BinKind::Mul, false) => "mul.lo.s64".to_string(),
                        (BinKind::Div, true) => "div.rn.f64".to_string(),
                        (BinKind::Div, false) => "div.s64".to_string(),
                    };
                    out.push_str(&format!(
                        "    {mnem} %v{}, {}, {};\n",
                        inst.dst,
                        ptx_operand(g, *a, t)?,
                        ptx_operand(g, *b, t)?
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
                    out.push_str(&format!("        .param .{} _c{}_r;\n", ptx_ty(rty), inst.dst));
                    out.push_str(&format!(
                        "        call.uni (_c{0}_r), {callee}, ({1});\n        ld.param.{2} %v{0}, [_c{0}_r];\n    }}\n",
                        inst.dst,
                        arg_names.join(", "),
                        ptx_ty(rty)
                    ));
                }
            }
        }

        match (g.is_kernel, g.ret) {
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
        out.push_str("    ret;\n}\n\n");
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
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Emits a SPIR-V 1.6 `Linkage` library module exporting each GPU-eligible function.
pub fn emit_vulkan_spirv(module: &IrModule) -> Result<Vec<u8>, String> {
    let fns = analyze_gpu_module(module)?;
    let mut b = SpvBuilder { next_id: 1 };

    let t_void = b.id();
    let t_i64 = b.id();
    let t_f64 = b.id();
    let ty_id = |t: IrType| if t == IrType::F64 { t_f64 } else if t == IrType::Void { t_void } else { t_i64 };

    // Pre-assign function ids, function types and constants (all hoisted into the global section).
    let mut fn_ids: BTreeMap<String, u32> = BTreeMap::new();
    for g in &fns {
        fn_ids.insert(g.name.clone(), b.id());
    }
    let mut fn_types: BTreeMap<(u32, Vec<u32>), u32> = BTreeMap::new();
    let mut consts: BTreeMap<(u32, u64), u32> = BTreeMap::new();

    let mut const_of = |b: &mut SpvBuilder, t: IrType, o: Operand| -> Option<u32> {
        let (tid, bits) = match (t, o) {
            (IrType::F64, Operand::ConstF(v)) => (t_f64, v.to_bits()),
            (IrType::F64, Operand::ConstI(v)) => (t_f64, (v as f64).to_bits()),
            (_, Operand::ConstI(v)) => (t_i64, v as u64),
            _ => return None,
        };
        Some(*consts.entry((tid, bits)).or_insert_with(|| b.id()))
    };

    // Pass 1: discover function types & constants; record per-fn operand id resolution.
    let mut fn_type_of: Vec<u32> = Vec::new();
    for g in &fns {
        let key = (ty_id(g.ret_ty), g.param_tys.iter().map(|t| ty_id(*t)).collect::<Vec<_>>());
        let next = fn_types.len();
        let _ = next;
        let id = match fn_types.get(&key) {
            Some(&id) => id,
            None => {
                let id = b.id();
                fn_types.insert(key, id);
                id
            }
        };
        fn_type_of.push(id);
        for inst in &g.body {
            let ops: Vec<Operand> = match &inst.kind {
                GKind::Neg(a) => vec![*a],
                GKind::Bin(_, a, c) => vec![*a, *c],
                GKind::Call(_, args) => args.clone(),
            };
            for (idx, o) in ops.into_iter().enumerate() {
                let want = match &inst.kind {
                    GKind::Call(callee, _) => fns.iter().find(|x| &x.name == callee).map(|x| x.param_tys[idx]).unwrap_or(IrType::I64),
                    _ => inst.ty,
                };
                let _ = const_of(&mut b, want, o);
            }
        }
        if let Some(r) = g.ret {
            let _ = const_of(&mut b, g.ret_ty, r);
        }
    }

    // Pass 2: emit function bodies (needs ids for params/temps).
    let mut body_words: Vec<u32> = Vec::new();
    for (gi, g) in fns.iter().enumerate() {
        let fid = fn_ids[&g.name];
        spv_inst(&mut body_words, 54, &[ty_id(g.ret_ty), fid, 0, fn_type_of[gi]]);
        let mut param_ids = Vec::new();
        for t in &g.param_tys {
            let pid = b.id();
            spv_inst(&mut body_words, 55, &[ty_id(*t), pid]);
            param_ids.push(pid);
        }
        let label = b.id();
        spv_inst(&mut body_words, 248, &[label]);

        let mut temp_ids: BTreeMap<ValueId, u32> = BTreeMap::new();
        let resolve = |o: Operand, want: IrType, temp_ids: &BTreeMap<ValueId, u32>| -> Result<u32, String> {
            match o {
                Operand::Param(i) => {
                    if g.param_tys[i as usize] != want {
                        return Err(format!("implicit int/float conversion in `{}` not supported in SPIR-V", g.name));
                    }
                    Ok(param_ids[i as usize])
                }
                Operand::Temp(v) => {
                    if g.operand_ty(o) != want {
                        return Err(format!("implicit int/float conversion in `{}` not supported in SPIR-V", g.name));
                    }
                    temp_ids.get(&v).copied().ok_or_else(|| format!("SPIR-V: %{v} undefined in `{}`", g.name))
                }
                Operand::ConstF(v) if want == IrType::F64 => Ok(consts[&(t_f64, v.to_bits())]),
                Operand::ConstI(v) if want == IrType::F64 => Ok(consts[&(t_f64, (v as f64).to_bits())]),
                Operand::ConstI(v) => Ok(consts[&(t_i64, v as u64)]),
                Operand::ConstF(_) => Err(format!("float constant in integer SPIR-V op in `{}`", g.name)),
            }
        };

        for inst in &g.body {
            let rid = b.id();
            let rt = ty_id(inst.ty);
            match &inst.kind {
                GKind::Neg(a) => {
                    let op = if inst.ty == IrType::F64 { 127 } else { 126 };
                    let av = resolve(*a, inst.ty, &temp_ids)?;
                    spv_inst(&mut body_words, op, &[rt, rid, av]);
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
                    };
                    let av = resolve(*a, inst.ty, &temp_ids)?;
                    let cv = resolve(*c, inst.ty, &temp_ids)?;
                    spv_inst(&mut body_words, op, &[rt, rid, av, cv]);
                }
                GKind::Call(callee, args) => {
                    let callee_fn = fns.iter().find(|x| &x.name == callee).ok_or("unknown callee")?;
                    let mut ops = vec![rt, rid, fn_ids[callee]];
                    for (i, a) in args.iter().enumerate() {
                        ops.push(resolve(*a, callee_fn.param_tys[i], &temp_ids)?);
                    }
                    spv_inst(&mut body_words, 57, &ops);
                }
            }
            temp_ids.insert(inst.dst, rid);
        }

        match g.ret {
            Some(r) if g.ret_ty != IrType::Void => {
                let rv = resolve(r, g.ret_ty, &temp_ids)?;
                spv_inst(&mut body_words, 254, &[rv]);
            }
            _ => spv_inst(&mut body_words, 253, &[]),
        }
        spv_inst(&mut body_words, 56, &[]);
    }

    // Assemble in the logical layout mandated by the SPIR-V spec (section 2.4).
    let mut w: Vec<u32> = vec![0x0723_0203, 0x0001_0600, 0, 0, 0];
    spv_inst(&mut w, 17, &[1]); // Capability Shader
    spv_inst(&mut w, 17, &[5]); // Capability Linkage
    spv_inst(&mut w, 17, &[10]); // Capability Float64
    spv_inst(&mut w, 17, &[11]); // Capability Int64
    spv_inst(&mut w, 14, &[0, 1]); // MemoryModel Logical GLSL450
    for g in &fns {
        let mut ops = vec![fn_ids[&g.name]];
        ops.extend(spv_string(&g.name));
        spv_inst(&mut w, 5, &ops); // OpName
    }
    for g in &fns {
        let mut ops = vec![fn_ids[&g.name], 41]; // Decorate LinkageAttributes
        ops.extend(spv_string(&g.name));
        ops.push(0); // Export
        spv_inst(&mut w, 71, &ops);
    }
    spv_inst(&mut w, 19, &[t_void]);
    spv_inst(&mut w, 21, &[t_i64, 64, 1]);
    spv_inst(&mut w, 22, &[t_f64, 64]);
    for ((ret, params), id) in &fn_types {
        let mut ops = vec![*id, *ret];
        ops.extend(params);
        spv_inst(&mut w, 33, &ops);
    }
    for ((tid, bits), id) in &consts {
        spv_inst(&mut w, 43, &[*tid, *id, (*bits & 0xFFFF_FFFF) as u32, (*bits >> 32) as u32]);
    }
    w.extend(body_words);
    w[3] = b.next_id; // bound

    Ok(w.iter().flat_map(|x| x.to_le_bytes()).collect())
}
