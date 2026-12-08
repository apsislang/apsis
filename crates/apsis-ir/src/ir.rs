//! Dense 16-byte flat index-based `ApsisIR` (zero-C++ successor to MLIR).

use std::collections::{BTreeMap, BTreeSet};
use apsis_core::ast::*;

pub type ValueId = u32;
pub type BlockId = u32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u16)]
pub enum IrType {
    Void = 0,
    I64 = 1,
    F64 = 2,
    Bool = 3,
    Str = 4,
    Claim = 5,
    Record = 6,
    Tensor = 7,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u16)]
pub enum OpCode {
    Nop = 0,
    Param = 1,
    ConstInt = 2,
    ConstFloat = 3,
    ConstBool = 4,
    ConstStr = 5,
    Move = 6,
    Neg = 7,
    Not = 8,
    Add = 9,
    Sub = 10,
    Mul = 11,
    Div = 12,
    Rem = 13,
    Eq = 14,
    NotEq = 15,
    Lt = 16,
    LtEq = 17,
    Gt = 18,
    GtEq = 19,
    And = 20,
    Or = 21,
    ClaimWrap = 22,
    VerifyOr = 23,
    Call = 24,
    EffectCall = 25,
    Jump = 26,
    BranchIf = 27,
    Ret = 28,
    RetVoid = 29,
    StructInit = 30,
    FieldGet = 31,
    VariantTagEq = 32,
    ArrayLit = 33,
    ArrayGet = 34,
    PushHandler = 35,
    PopHandler = 36,
    BitAnd = 37,
    BitOr = 38,
    Shl = 39,
    Shr = 40,
    BitXor = 41,
}

/// Packed 16-byte IR instruction record (`size_of::<IrOp>() == 16`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct IrOp {
    pub opcode: OpCode,
    pub ty: IrType,
    pub flags: u32,
    pub a: u32,
    pub b: u32,
}

const _: () = assert!(std::mem::size_of::<IrOp>() == 16);

#[derive(Debug, Clone)]
pub struct CallExtra {
    pub callee: String,
    pub args: Vec<ValueId>,
    pub inout_slots: Vec<(usize, u32)>,
}

#[derive(Debug, Clone)]
pub struct BranchExtra {
    pub cond: ValueId,
    pub then_bb: BlockId,
    pub else_bb: BlockId,
}

#[derive(Debug, Clone)]
pub struct VerifyExtra {
    pub claim: ValueId,
    /// Predicate function (user fn or lifted closure `__verify_pred_*`) returning bool.
    pub pred_fn: String,
    /// Captured outer variable values passed as trailing arguments to `pred_fn`.
    pub captures: Vec<ValueId>,
    pub fallback: ValueId,
}

#[derive(Debug, Clone)]
pub struct HandlerArmIr {
    pub effect: String,
    pub op_name: String,
    pub handler_fn: String,
    pub captures: Vec<ValueId>,
}

#[derive(Debug, Clone)]
pub struct HandlerExtra {
    pub arms: Vec<HandlerArmIr>,
}

#[derive(Debug, Clone)]
pub struct StructInitExtra {
    pub tag: String,
    pub fields: Vec<(String, ValueId)>,
}

#[derive(Debug, Clone)]
pub struct IrBlock {
    pub id: BlockId,
    pub name: String,
    pub insts: Vec<ValueId>,
}

#[derive(Debug, Clone)]
pub struct IrFunction {
    pub name: String,
    pub is_shader: bool,
    pub is_test: bool,
    pub crystallize_min_traces: Option<usize>,
    pub params: Vec<(String, IrType, bool)>,
    pub ret_ty: IrType,
    pub ops: Vec<IrOp>,
    pub blocks: Vec<IrBlock>,
    pub int_pool: Vec<i64>,
    pub float_pool: Vec<f64>,
    pub str_pool: Vec<String>,
    pub calls: Vec<CallExtra>,
    pub branches: Vec<BranchExtra>,
    pub verifies: Vec<VerifyExtra>,
    pub handlers: Vec<HandlerExtra>,
    pub structs: Vec<StructInitExtra>,
    pub arrays: Vec<Vec<ValueId>>,
    pub num_locals: u32,
}

#[derive(Debug, Clone, Default)]
pub struct IrModule {
    pub functions: Vec<IrFunction>,
    /// Lowering problems that make the module unsound to execute or compile.
    pub lowering_errors: Vec<String>,
}

impl IrModule {
    pub fn find_fn(&self, name: &str) -> Option<&IrFunction> {
        self.functions.iter().find(|f| f.name == name)
    }

    pub fn dump(&self) -> String {
        let mut out = String::new();
        for f in &self.functions {
            let params = f
                .params
                .iter()
                .enumerate()
                .map(|(i, (n, t, io))| {
                    let prefix = if *io { "inout " } else { "" };
                    format!("{prefix}%{i}:{n}: {:?}", t)
                })
                .collect::<Vec<_>>()
                .join(", ");
            let tag = if f.is_shader { "@shader " } else { "" };
            out.push_str(&format!("{tag}fn @{}({}) -> {:?} {{\n", f.name, params, f.ret_ty));
            for bb in &f.blocks {
                out.push_str(&format!("  bb{} ({}):\n", bb.id, bb.name));
                for &vid in &bb.insts {
                    let op = f.ops[vid as usize];
                    out.push_str(&format!("    %{:<3} = {}\n", vid, format_op(f, op)));
                }
            }
            out.push_str("}\n\n");
        }
        out
    }
}

fn format_op(f: &IrFunction, op: IrOp) -> String {
    match op.opcode {
        OpCode::Nop => "nop".to_string(),
        OpCode::Param => format!("param #{} : {:?}", op.a, op.ty),
        OpCode::ConstInt => format!("const.i64 {}", f.int_pool[op.a as usize]),
        OpCode::ConstFloat => format!("const.f64 {:.6}", f.float_pool[op.a as usize]),
        OpCode::ConstBool => format!("const.bool {}", op.a != 0),
        OpCode::ConstStr => format!("const.str {:?}", f.str_pool[op.a as usize]),
        OpCode::Move => {
            if op.flags == 0 {
                format!("mov slot[{}] <- %{}", op.a, op.b)
            } else {
                format!("load slot[{}] : {:?}", op.a, op.ty)
            }
        }
        OpCode::Neg => format!("neg.{:?} %{}", op.ty, op.a),
        OpCode::Not => format!("not %{}", op.a),
        OpCode::Add => format!("add.{:?} %{}, %{}", op.ty, op.a, op.b),
        OpCode::Sub => format!("sub.{:?} %{}, %{}", op.ty, op.a, op.b),
        OpCode::Mul => format!("mul.{:?} %{}, %{}", op.ty, op.a, op.b),
        OpCode::Div => format!("div.{:?} %{}, %{}", op.ty, op.a, op.b),
        OpCode::Rem => format!("rem.{:?} %{}, %{}", op.ty, op.a, op.b),
        OpCode::Eq => format!("cmp.eq %{}, %{}", op.a, op.b),
        OpCode::NotEq => format!("cmp.ne %{}, %{}", op.a, op.b),
        OpCode::Lt => format!("cmp.lt %{}, %{}", op.a, op.b),
        OpCode::LtEq => format!("cmp.le %{}, %{}", op.a, op.b),
        OpCode::Gt => format!("cmp.gt %{}, %{}", op.a, op.b),
        OpCode::GtEq => format!("cmp.ge %{}, %{}", op.a, op.b),
        OpCode::And => format!("and %{}, %{}", op.a, op.b),
        OpCode::Or => format!("or %{}, %{}", op.a, op.b),
        OpCode::ClaimWrap => format!("epistemic.claim %{}", op.a),
        OpCode::VerifyOr => {
            let v = &f.verifies[op.a as usize];
            format!("epistemic.verify_or %{} via @{}, fallback=%{}", v.claim, v.pred_fn, v.fallback)
        }
        OpCode::Call | OpCode::EffectCall => {
            let c = &f.calls[op.a as usize];
            let args = c
                .args
                .iter()
                .map(|a| format!("%{a}"))
                .collect::<Vec<_>>()
                .join(", ");
            let kind = if op.opcode == OpCode::EffectCall {
                "effect.call"
            } else {
                "call"
            };
            format!("{kind} @{}({args}) : {:?}", c.callee, op.ty)
        }
        OpCode::StructInit => {
            let s = &f.structs[op.a as usize];
            let flds = s
                .fields
                .iter()
                .map(|(k, v)| format!("{k}: %{v}"))
                .collect::<Vec<_>>()
                .join(", ");
            format!("record.init {} {{ {flds} }}", s.tag)
        }
        OpCode::FieldGet => format!("record.get %{}.{}", op.a, f.str_pool[op.b as usize]),
        OpCode::VariantTagEq => format!("variant.tag_eq %{}, {:?}", op.a, f.str_pool[op.b as usize]),
        OpCode::ArrayLit => {
            let els = f.arrays[op.a as usize]
                .iter()
                .map(|v| format!("%{v}"))
                .collect::<Vec<_>>()
                .join(", ");
            format!("array.lit [{els}]")
        }
        OpCode::ArrayGet => format!("array.get %{}[%{}]", op.a, op.b),
        OpCode::Jump => format!("jmp bb{}", op.a),
        OpCode::BranchIf => {
            let b = &f.branches[op.a as usize];
            format!("br_if %{}, bb{}, bb{}", b.cond, b.then_bb, b.else_bb)
        }
        OpCode::Ret => format!("ret %{}", op.a),
        OpCode::RetVoid => "ret.void".to_string(),
        OpCode::PushHandler => format!("push_handler h{}", op.a),
        OpCode::PopHandler => "pop_handler".to_string(),
        OpCode::BitAnd => format!("bitand %{}, %{}", op.a, op.b),
        OpCode::BitOr => format!("bitor %{}, %{}", op.a, op.b),
        OpCode::BitXor => format!("bitxor %{}, %{}", op.a, op.b),
        OpCode::Shl => format!("shl %{}, %{}", op.a, op.b),
        OpCode::Shr => format!("shr %{}, %{}", op.a, op.b),
    }
}

#[derive(Debug, Clone)]
struct LayoutField {
    name: String,
    lo: u32,
    mask: u64,
    default_val: i64,
}

#[derive(Debug, Clone)]
struct LayoutInfo {
    fields: Vec<LayoutField>,
}

fn collect_layout_types(ast: &Module) -> BTreeMap<String, LayoutInfo> {
    let mut out = BTreeMap::new();
    for item in &ast.items {
        if let Item::TypeDecl {
            attrs,
            name,
            body: TypeDefBody::Struct(fields),
            ..
        } = item
        {
            let has_layout = attrs.iter().any(|a| a.name == "layout");
            if !has_layout {
                continue;
            }
            let mut lfields = Vec::new();
            let mut cursor: u32 = 0;
            for f in fields {
                let (lo, hi) = if let Some((l, h)) = f.bit_range {
                    (l.max(0) as u32, h.max(0) as u32)
                } else {
                    let w = match f.ty.name.as_str() {
                        "u1" => 1,
                        "u2" => 2,
                        "u4" => 4,
                        "u8" | "i8" => 8,
                        "u16" | "i16" => 16,
                        "u32" | "i32" => 32,
                        _ => 64,
                    };
                    (cursor, cursor + w)
                };
                let width = hi.saturating_sub(lo).min(64);
                let mask = if width >= 64 {
                    u64::MAX
                } else {
                    (1u64 << width) - 1
                };
                let default_val = match &f.default {
                    Some(Expr::IntLit { value, .. }) => *value,
                    _ => 0,
                };
                cursor = hi;
                lfields.push(LayoutField {
                    name: f.name.clone(),
                    lo,
                    mask,
                    default_val,
                });
            }
            out.insert(name.clone(), LayoutInfo { fields: lfields });
        }
    }
    out
}

pub fn lower_module(ast: &Module) -> IrModule {
    let layout_types = collect_layout_types(ast);
    let mut fn_ret_types = BTreeMap::new();
    let mut fn_ret_layouts = BTreeMap::new();
    let mut unit_variants = Vec::new();

    for item in &ast.items {
        match item {
            Item::FnDecl(f) => {
                if let Some(rt) = &f.ret_ty {
                    if layout_types.contains_key(&rt.name) {
                        fn_ret_layouts.insert(f.name.clone(), rt.name.clone());
                    }
                }
                let rty = f
                    .ret_ty
                    .as_ref()
                    .map(|t| lower_ast_type_with_layouts(t, &layout_types))
                    .unwrap_or(IrType::Void);
                fn_ret_types.insert(f.name.clone(), rty);
            }
            Item::EnumDecl { name, variants, .. } => {
                for v in variants {
                    if v.fields.is_empty() {
                        unit_variants.push(format!("{name}.{}", v.name));
                    }
                }
            }
            _ => {}
        }
    }

    let mut functions = Vec::new();
    let mut lowering_errors = Vec::new();
    let mut pending: Vec<FnDecl> = ast
        .items
        .iter()
        .filter_map(|it| if let Item::FnDecl(f) = it { Some(f.clone()) } else { None })
        .collect();
    let mut lift_counter = 0usize;
    while let Some(f) = (!pending.is_empty()).then(|| pending.remove(0)) {
        let (func, lifted, errs) = lower_fn(
            &f,
            &fn_ret_types,
            &fn_ret_layouts,
            &layout_types,
            &unit_variants,
            &mut lift_counter,
        );
        functions.push(func);
        for lf in &lifted {
            let lret = lf
                .ret_ty
                .as_ref()
                .map(|t| lower_ast_type_with_layouts(t, &layout_types))
                .unwrap_or(IrType::Void);
            fn_ret_types.insert(lf.name.clone(), lret);
        }
        pending.extend(lifted);
        lowering_errors.extend(errs);
    }

    let requested_grads = collect_grad_requests(&functions);
    for target in requested_grads {
        if let Some(primal) = functions.iter().find(|f| f.name == target).cloned() {
            let grad_fn_name = format!("grad_{target}");
            if !functions.iter().any(|f| f.name == grad_fn_name) {
                if let Some(grad_fn) = crate::autodiff::synthesize_grad_fn(&primal) {
                    functions.push(grad_fn);
                }
            }
        }
    }

    let mut ir_mod = IrModule {
        functions,
        lowering_errors,
    };
    specialize_effect_handlers(&mut ir_mod);
    crate::opt::optimize_module(&mut ir_mod);
    ir_mod
}

type ActiveHandlerMap = BTreeMap<String, (String, Vec<(ValueId, IrType)>)>;

fn callee_uses_any_op(
    root: &str,
    ops: &BTreeSet<String>,
    fn_map: &BTreeMap<String, IrFunction>,
) -> bool {
    let mut visited = BTreeSet::new();
    let mut queue = vec![root.to_string()];
    while let Some(cur) = queue.pop() {
        if !visited.insert(cur.clone()) {
            continue;
        }
        let Some(f) = fn_map.get(&cur) else {
            continue;
        };
        for c in &f.calls {
            if ops.contains(&c.callee) {
                return true;
            }
            if fn_map.contains_key(&c.callee) {
                queue.push(c.callee.clone());
            }
        }
    }
    false
}

fn specialize_fn_body(
    f: &mut IrFunction,
    inherited: &ActiveHandlerMap,
    fn_map: &BTreeMap<String, IrFunction>,
    new_fns: &mut Vec<IrFunction>,
    specialized_origins: &mut BTreeSet<String>,
    counter: &mut usize,
    depth: usize,
) {
    let mut stack: Vec<ActiveHandlerMap> = Vec::new();
    if !inherited.is_empty() {
        stack.push(inherited.clone());
    }
    let base_depth = stack.len();

    for bi in 0..f.blocks.len() {
        let insts = f.blocks[bi].insts.clone();
        for vid in insts {
            let op = f.ops[vid as usize];
            match op.opcode {
                OpCode::PushHandler => {
                    let h = &f.handlers[op.a as usize];
                    let mut layer = ActiveHandlerMap::new();
                    for arm in &h.arms {
                        let caps: Vec<(ValueId, IrType)> = arm
                            .captures
                            .iter()
                            .map(|&cid| (cid, f.ops[cid as usize].ty))
                            .collect();
                        layer.insert(arm.op_name.clone(), (arm.handler_fn.clone(), caps));
                    }
                    stack.push(layer);
                    f.ops[vid as usize].opcode = OpCode::Nop;
                }
                OpCode::PopHandler => {
                    if stack.len() > base_depth {
                        stack.pop();
                    }
                    f.ops[vid as usize].opcode = OpCode::Nop;
                }
                OpCode::Call | OpCode::EffectCall if !stack.is_empty() => {
                    // Flatten active handler stack (innermost layer overrides outer layers).
                    let mut effective = ActiveHandlerMap::new();
                    for layer in &stack {
                        for (k, v) in layer {
                            effective.insert(k.clone(), v.clone());
                        }
                    }
                    let call_idx = op.a as usize;
                    let callee = f.calls[call_idx].callee.clone();
                    if let Some((handler_fn, caps)) = effective.get(&callee) {
                        f.calls[call_idx].callee = handler_fn.clone();
                        for &(cid, _) in caps {
                            f.calls[call_idx].args.push(cid);
                        }
                        f.ops[vid as usize].opcode = OpCode::Call;
                    } else if fn_map.contains_key(&callee) && depth < 16 {
                        let all_ops: BTreeSet<String> = effective.keys().cloned().collect();
                        if !callee_uses_any_op(&callee, &all_ops, fn_map) {
                            continue;
                        }
                        let mut orig = fn_map[&callee].clone();
                        *counter += 1;
                        let spec_name = format!("{callee}__h{}", *counter);
                        orig.name = spec_name.clone();

                        let mut child_inherited = ActiveHandlerMap::new();
                        let mut extra_args = Vec::new();
                        let mut prepended_insts = Vec::new();

                        for (op_name, (hfn, caps)) in &effective {
                            let mut single = BTreeSet::new();
                            single.insert(op_name.clone());
                            if !callee_uses_any_op(&callee, &single, fn_map) {
                                continue;
                            }
                            let mut child_caps = Vec::with_capacity(caps.len());
                            for &(caller_vid, cap_ty) in caps {
                                let p_idx = orig.params.len() as u32;
                                orig.params.push((format!("__hcap_{p_idx}"), cap_ty, false));
                                let p_vid = orig.ops.len() as ValueId;
                                orig.ops.push(IrOp {
                                    opcode: OpCode::Param,
                                    ty: cap_ty,
                                    flags: 0,
                                    a: p_idx,
                                    b: 0,
                                });
                                prepended_insts.push(p_vid);
                                child_caps.push((p_vid, cap_ty));
                                extra_args.push(caller_vid);
                            }
                            child_inherited.insert(op_name.clone(), (hfn.clone(), child_caps));
                        }

                        if !prepended_insts.is_empty() && !orig.blocks.is_empty() {
                            prepended_insts.extend(orig.blocks[0].insts.iter().copied());
                            orig.blocks[0].insts = prepended_insts;
                        }

                        f.calls[call_idx].callee = spec_name;
                        f.calls[call_idx].args.extend(extra_args);
                        f.ops[vid as usize].opcode = OpCode::Call;
                        specialized_origins.insert(callee);

                        specialize_fn_body(
                            &mut orig,
                            &child_inherited,
                            fn_map,
                            new_fns,
                            specialized_origins,
                            counter,
                            depth + 1,
                        );
                        new_fns.push(orig);
                    }
                }
                _ => {}
            }
        }
    }
}

/// Zero-overhead static specialization of `handle ... with { ... }` regions.
///
/// Rewrites handled effect operations into direct static calls to their lifted
/// `__effect_handler_*` functions (passing captured outer locals as trailing
/// parameters) and monomorphizes transitively called functions inside each
/// `handle` region. Eliminates `PushHandler`/`PopHandler` so native (ARM64,
/// x86_64, RISC-V) and WebAssembly backends execute algebraic effect handlers
/// with zero runtime handler-stack overhead.
fn specialize_effect_handlers(module: &mut IrModule) {
    let has_handlers = module.functions.iter().any(|f| !f.handlers.is_empty());
    if !has_handlers {
        return;
    }

    let fn_map: BTreeMap<String, IrFunction> = module
        .functions
        .iter()
        .map(|f| (f.name.clone(), f.clone()))
        .collect();
    let mut new_fns = Vec::new();
    let mut specialized_origins = BTreeSet::new();
    let mut counter = 0usize;
    let empty = ActiveHandlerMap::new();

    for f in &mut module.functions {
        specialize_fn_body(
            f,
            &empty,
            &fn_map,
            &mut new_fns,
            &mut specialized_origins,
            &mut counter,
            0,
        );
    }
    module.functions.extend(new_fns);

    // Prune original unspecialized effectful functions that are no longer referenced
    // anywhere after specialization so native/Wasm backends don't see dead effect calls.
    if !specialized_origins.is_empty() {
        let mut referenced = BTreeSet::new();
        for f in &module.functions {
            if specialized_origins.contains(&f.name) {
                continue;
            }
            for c in &f.calls {
                referenced.insert(c.callee.clone());
            }
            for v in &f.verifies {
                referenced.insert(v.pred_fn.clone());
            }
        }
        module.functions.retain(|f| {
            !specialized_origins.contains(&f.name)
                || f.name == "main"
                || f.is_shader
                || f.is_test
                || referenced.contains(&f.name)
        });
    }
}

/// Collects free (captured) variable names in a closure body.
fn collect_free_vars(
    e: &Expr,
    bound: &BTreeSet<String>,
    fns: &BTreeMap<String, IrType>,
    out: &mut BTreeSet<String>,
) {
    let rec = |x: &Expr, out: &mut BTreeSet<String>| collect_free_vars(x, bound, fns, out);
    match e {
        Expr::Path { segments, .. } => {
            let first = &segments[0];
            let is_type_path = first.chars().next().is_some_and(|c| c.is_ascii_uppercase());
            if !bound.contains(first) && !fns.contains_key(first) && !is_type_path {
                out.insert(first.clone());
            }
        }
        Expr::Binary { lhs, rhs, .. } => {
            rec(lhs, out);
            rec(rhs, out);
        }
        Expr::UnaryNeg { inner, .. } | Expr::UnaryNot { inner, .. } | Expr::Try { inner, .. } => {
            rec(inner, out)
        }
        Expr::Call { callee, args, .. } => {
            if !matches!(callee.as_ref(), Expr::Path { segments, .. } if segments.len() == 1) {
                rec(callee, out);
            }
            for a in args {
                rec(&a.expr, out);
            }
        }
        Expr::MethodCall { receiver, args, .. } => {
            rec(receiver, out);
            for a in args {
                rec(&a.expr, out);
            }
        }
        Expr::FieldAccess { receiver, .. } => rec(receiver, out),
        Expr::Index { receiver, index, .. } => {
            rec(receiver, out);
            rec(index, out);
        }
        Expr::IfExpr { cond, then_expr, else_expr, .. } => {
            rec(cond, out);
            rec(then_expr, out);
            rec(else_expr, out);
        }
        Expr::ArrayLit { elements, .. } => {
            for el in elements {
                rec(el, out);
            }
        }
        Expr::StructInit { fields, .. } => {
            for (_, fe) in fields {
                rec(fe, out);
            }
        }
        Expr::Closure { params, body, .. } => {
            let mut inner = bound.clone();
            inner.extend(params.iter().cloned());
            collect_free_vars(body, &inner, fns, out);
        }
        Expr::Handle {
            expr,
            arms,
            handler,
            ..
        } => {
            rec(expr, out);
            for arm in arms {
                let mut inner = bound.clone();
                inner.extend(arm.params.iter().cloned());
                collect_free_vars(&arm.body, &inner, fns, out);
            }
            if let Some(h) = handler {
                rec(h, out);
            }
        }
        Expr::IntLit { .. } | Expr::FloatLit { .. } | Expr::StringLit { .. } | Expr::BoolLit { .. } => {}
    }
}

fn collect_grad_requests(fns: &[IrFunction]) -> Vec<String> {
    let mut out = Vec::new();
    for f in fns {
        for c in &f.calls {
            if let Some(rest) = c.callee.strip_prefix("grad_") {
                out.push(rest.to_string());
            }
        }
    }
    out
}

fn lower_ast_type_with_layouts(
    te: &TypeExpr,
    layout_types: &BTreeMap<String, LayoutInfo>,
) -> IrType {
    if layout_types.contains_key(&te.name) {
        return IrType::I64;
    }
    lower_ast_type(te)
}

pub fn lower_ast_type(te: &TypeExpr) -> IrType {
    // `Claim[T]` / `Untrusted[T]` / `Secret[T]` are static trust/security markers: same runtime representation as `T`.
    if matches!(te.name.as_str(), "Claim" | "Untrusted" | "Secret") {
        if let Some(TypeArg::Type(inner)) = te.args.first() {
            return lower_ast_type(inner);
        }
    }
    match te.name.as_str() {
        "f32" | "f64" | "bf16" | "f16" => IrType::F64,
        "bool" => IrType::Bool,
        "Str" => IrType::Str,
        "Claim" => IrType::Claim,
        "Tensor" => IrType::Tensor,
        "i8" | "i16" | "i32" | "i64" | "u1" | "u2" | "u8" | "u13" | "u16" | "u32" | "u64"
        | "usize" => IrType::I64,
        _ => IrType::Record,
    }
}

struct FnBuilder<'a> {
    func: IrFunction,
    cur_bb: BlockId,
    locals: BTreeMap<String, (u32, IrType)>,
    local_layouts: BTreeMap<String, String>,
    slot_values: BTreeMap<u32, ValueId>,
    fn_ret_types: &'a BTreeMap<String, IrType>,
    fn_ret_layouts: &'a BTreeMap<String, String>,
    layout_types: &'a BTreeMap<String, LayoutInfo>,
    unit_variants: &'a [String],
    lifted: Vec<FnDecl>,
    errors: Vec<String>,
    lift_counter: &'a mut usize,
    defer_stack: Vec<Vec<Expr>>,
}

impl<'a> FnBuilder<'a> {
    fn emit(&mut self, opcode: OpCode, ty: IrType, flags: u32, a: u32, b: u32) -> ValueId {
        let id = self.func.ops.len() as ValueId;
        self.func.ops.push(IrOp {
            opcode,
            ty,
            flags,
            a,
            b,
        });
        self.func.blocks[self.cur_bb as usize].insts.push(id);
        id
    }

    fn intern_str(&mut self, s: &str) -> u32 {
        if let Some(pos) = self.func.str_pool.iter().position(|x| x == s) {
            pos as u32
        } else {
            let idx = self.func.str_pool.len() as u32;
            self.func.str_pool.push(s.to_string());
            idx
        }
    }

    fn new_block(&mut self, name: impl Into<String>) -> BlockId {
        let id = self.func.blocks.len() as BlockId;
        self.func.blocks.push(IrBlock {
            id,
            name: name.into(),
            insts: Vec::new(),
        });
        id
    }

    fn is_terminated(&self, bb: BlockId) -> bool {
        self.func.blocks[bb as usize]
            .insts
            .last()
            .map(|&vid| {
                matches!(
                    self.func.ops[vid as usize].opcode,
                    OpCode::Jump | OpCode::BranchIf | OpCode::Ret | OpCode::RetVoid
                )
            })
            .unwrap_or(false)
    }

    fn alloc_slot(&mut self, name: &str, ty: IrType, init_val: ValueId) -> u32 {
        let slot = self.func.num_locals;
        self.func.num_locals += 1;
        self.locals.insert(name.to_string(), (slot, ty));
        self.emit(OpCode::Move, ty, 0, slot, init_val);
        self.slot_values.insert(slot, init_val);
        slot
    }

    fn read_var(&mut self, name: &str) -> (ValueId, IrType) {
        if let Some(&(slot, ty)) = self.locals.get(name) {
            if let Some(&v) = self.slot_values.get(&slot) {
                return (v, ty);
            }
        }
        let zero = self.const_int(0);
        (zero, IrType::I64)
    }

    fn const_int(&mut self, v: i64) -> ValueId {
        let idx = self.func.int_pool.len() as u32;
        self.func.int_pool.push(v);
        self.emit(OpCode::ConstInt, IrType::I64, 0, idx, 0)
    }

    fn const_float(&mut self, v: f64) -> ValueId {
        let idx = self.func.float_pool.len() as u32;
        self.func.float_pool.push(v);
        self.emit(OpCode::ConstFloat, IrType::F64, 0, idx, 0)
    }
}

fn parse_fn_ir_attrs(attrs: &[Attribute]) -> (bool, bool, Option<usize>) {
    let mut is_shader = false;
    let mut is_test = false;
    let mut crystallize = None;
    for a in attrs {
        if a.name == "shader" || a.name == "kernel" {
            is_shader = true;
        }
        if a.name == "test" {
            is_test = true;
        }
        if a.name == "crystallize" {
            let mut min_t = 8usize;
            for (k, v) in &a.args {
                if k.as_deref() == Some("min_traces") {
                    if let Expr::IntLit { value, .. } = v {
                        min_t = (*value).max(2) as usize;
                    }
                }
            }
            crystallize = Some(min_t);
        }
    }
    (is_shader, is_test, crystallize)
}

fn lower_fn(
    f: &FnDecl,
    fn_ret_types: &BTreeMap<String, IrType>,
    fn_ret_layouts: &BTreeMap<String, String>,
    layout_types: &BTreeMap<String, LayoutInfo>,
    unit_variants: &[String],
    lift_counter: &mut usize,
) -> (IrFunction, Vec<FnDecl>, Vec<String>) {
    let ret_ty = f
        .ret_ty
        .as_ref()
        .map(|t| lower_ast_type_with_layouts(t, layout_types))
        .unwrap_or(IrType::Void);
    let (is_shader, is_test, crystallize_min_traces) = parse_fn_ir_attrs(&f.attrs);

    let func = IrFunction {
        name: f.name.clone(),
        is_shader,
        is_test,
        crystallize_min_traces,
        params: Vec::new(),
        ret_ty,
        ops: Vec::new(),
        blocks: vec![IrBlock {
            id: 0,
            name: "entry".to_string(),
            insts: Vec::new(),
        }],
        int_pool: Vec::new(),
        float_pool: Vec::new(),
        str_pool: Vec::new(),
        calls: Vec::new(),
        branches: Vec::new(),
        verifies: Vec::new(),
        handlers: Vec::new(),
        structs: Vec::new(),
        arrays: Vec::new(),
        num_locals: 0,
    };

    let mut b = FnBuilder {
        func,
        cur_bb: 0,
        locals: BTreeMap::new(),
        local_layouts: BTreeMap::new(),
        slot_values: BTreeMap::new(),
        fn_ret_types,
        fn_ret_layouts,
        layout_types,
        unit_variants,
        lifted: Vec::new(),
        errors: Vec::new(),
        lift_counter,
        defer_stack: Vec::new(),
    };

    for (idx, p) in f.params.iter().enumerate() {
        let pty = lower_ast_type_with_layouts(&p.ty, layout_types);
        if layout_types.contains_key(&p.ty.name) {
            b.local_layouts.insert(p.name.clone(), p.ty.name.clone());
        }
        let is_inout = p.mode == ParamMode::Inout;
        b.func.params.push((p.name.clone(), pty, is_inout));
        let pv = b.emit(OpCode::Param, pty, 0, idx as u32, 0);
        b.alloc_slot(&p.name, pty, pv);
    }

    lower_stmts(&mut b, &f.body);

    if !b.is_terminated(b.cur_bb) {
        if ret_ty == IrType::Void {
            b.emit(OpCode::RetVoid, IrType::Void, 0, 0, 0);
        } else {
            let z = if ret_ty == IrType::F64 {
                b.const_float(0.0)
            } else {
                b.const_int(0)
            };
            b.emit(OpCode::Ret, ret_ty, 0, z, 0);
        }
    }

    (b.func, b.lifted, b.errors)
}

fn lower_stmts(b: &mut FnBuilder<'_>, stmts: &[Stmt]) {
    b.defer_stack.push(Vec::new());
    for stmt in stmts {
        if b.is_terminated(b.cur_bb) {
            break;
        }
        match stmt {
            Stmt::Let { name, ty, init, .. } => {
                let (val, inferred_ty) = lower_expr(b, init);
                let final_ty = ty
                    .as_ref()
                    .map(|t| lower_ast_type_with_layouts(t, b.layout_types))
                    .unwrap_or(inferred_ty);
                if let Some(lname) = infer_expr_layout(b, ty.as_deref(), init) {
                    b.local_layouts.insert(name.clone(), lname);
                }
                b.alloc_slot(name, final_ty, val);
            }
            Stmt::Assign {
                target, op, value, ..
            } => {
                let (rhs, _) = lower_expr(b, value);
                if let Some(&(slot, ty)) = b.locals.get(target) {
                    let cur = b.slot_values.get(&slot).copied().unwrap_or(rhs);
                    let next = match op {
                        AssignOp::Assign => rhs,
                        AssignOp::AddAssign => b.emit(OpCode::Add, ty, 0, cur, rhs),
                        AssignOp::SubAssign => b.emit(OpCode::Sub, ty, 0, cur, rhs),
                        AssignOp::MulAssign => b.emit(OpCode::Mul, ty, 0, cur, rhs),
                        AssignOp::DivAssign => b.emit(OpCode::Div, ty, 0, cur, rhs),
                    };
                    b.emit(OpCode::Move, ty, 0, slot, next);
                    b.slot_values.insert(slot, next);
                }
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
                ..
            } => {
                let (cval, _) = lower_expr(b, cond);
                let then_bb = b.new_block("then");
                let else_bb = b.new_block("else");
                let merge_bb = b.new_block("merge");
                let br_idx = b.func.branches.len() as u32;
                b.func.branches.push(BranchExtra {
                    cond: cval,
                    then_bb,
                    else_bb,
                });
                b.emit(OpCode::BranchIf, IrType::Void, 0, br_idx, 0);

                let pre_slots = b.slot_values.clone();

                b.cur_bb = then_bb;
                lower_stmts(b, then_body);
                if !b.is_terminated(b.cur_bb) {
                    b.emit(OpCode::Jump, IrType::Void, 0, merge_bb, 0);
                }

                b.slot_values = pre_slots;
                b.cur_bb = else_bb;
                lower_stmts(b, else_body);
                if !b.is_terminated(b.cur_bb) {
                    b.emit(OpCode::Jump, IrType::Void, 0, merge_bb, 0);
                }

                b.cur_bb = merge_bb;
                reload_slots(b);
            }
            Stmt::While { cond, body, .. } => {
                let header_bb = b.new_block("while_hdr");
                let body_bb = b.new_block("while_body");
                let exit_bb = b.new_block("while_exit");

                b.emit(OpCode::Jump, IrType::Void, 0, header_bb, 0);
                b.cur_bb = header_bb;
                reload_slots(b);
                let (cval, _) = lower_expr(b, cond);
                let br_idx = b.func.branches.len() as u32;
                b.func.branches.push(BranchExtra {
                    cond: cval,
                    then_bb: body_bb,
                    else_bb: exit_bb,
                });
                b.emit(OpCode::BranchIf, IrType::Void, 0, br_idx, 0);

                b.cur_bb = body_bb;
                lower_stmts(b, body);
                if !b.is_terminated(b.cur_bb) {
                    b.emit(OpCode::Jump, IrType::Void, 0, header_bb, 0);
                }

                b.cur_bb = exit_bb;
                reload_slots(b);
            }
            Stmt::Match {
                scrutinee, arms, ..
            } => {
                let (scrut_v, scrut_ty) = lower_expr(b, scrutinee);
                let merge_bb = b.new_block("match_merge");

                for (idx, arm) in arms.iter().enumerate() {
                    let arm_bb = b.new_block(format!("match_arm_{idx}"));
                    let next_bb = b.new_block(format!("match_next_{idx}"));

                    match &arm.pattern {
                        Pattern::Wildcard(_) | Pattern::Ident(_, _) => {
                            b.emit(OpCode::Jump, IrType::Void, 0, arm_bb, 0);
                        }
                        Pattern::IntLit(v, _) => {
                            let cv = b.const_int(*v);
                            let cond = b.emit(OpCode::Eq, IrType::Bool, 0, scrut_v, cv);
                            let br_idx = b.func.branches.len() as u32;
                            b.func.branches.push(BranchExtra {
                                cond,
                                then_bb: arm_bb,
                                else_bb: next_bb,
                            });
                            b.emit(OpCode::BranchIf, IrType::Void, 0, br_idx, 0);
                        }
                        Pattern::Variant { path, .. } => {
                            let tag_name = path.join(".");
                            let sidx = b.intern_str(&tag_name);
                            let cond = b.emit(OpCode::VariantTagEq, IrType::Bool, 0, scrut_v, sidx);
                            let br_idx = b.func.branches.len() as u32;
                            b.func.branches.push(BranchExtra {
                                cond,
                                then_bb: arm_bb,
                                else_bb: next_bb,
                            });
                            b.emit(OpCode::BranchIf, IrType::Void, 0, br_idx, 0);
                        }
                    }

                    let saved_locals = b.locals.clone();
                    let saved_slots = b.slot_values.clone();
                    b.cur_bb = arm_bb;

                    match &arm.pattern {
                        Pattern::Ident(bind_name, _) => {
                            b.alloc_slot(bind_name, scrut_ty, scrut_v);
                        }
                        Pattern::Variant { bindings, .. } => {
                            for field_name in bindings {
                                let fidx = b.intern_str(field_name);
                                let fv = b.emit(OpCode::FieldGet, IrType::F64, 0, scrut_v, fidx);
                                b.alloc_slot(field_name, IrType::F64, fv);
                            }
                        }
                        _ => {}
                    }

                    lower_stmts(b, &arm.body);
                    if !b.is_terminated(b.cur_bb) {
                        b.emit(OpCode::Jump, IrType::Void, 0, merge_bb, 0);
                    }

                    b.locals = saved_locals;
                    b.slot_values = saved_slots;
                    b.cur_bb = next_bb;
                }

                if !b.is_terminated(b.cur_bb) {
                    b.emit(OpCode::Jump, IrType::Void, 0, merge_bb, 0);
                }
                b.cur_bb = merge_bb;
                reload_slots(b);
            }
            Stmt::Return { expr, .. } => {
                // Evaluate return value first, then run all active `defer`s in LIFO order!
                let ret_val = expr.as_ref().map(|e| lower_expr(b, e));
                let active_defers: Vec<Expr> = b
                    .defer_stack
                    .iter()
                    .rev()
                    .flat_map(|scope| scope.iter().rev().cloned())
                    .collect();
                for de in active_defers {
                    let _ = lower_expr(b, &de);
                }
                if let Some((v, ty)) = ret_val {
                    b.emit(OpCode::Ret, ty, 0, v, 0);
                } else {
                    b.emit(OpCode::RetVoid, IrType::Void, 0, 0, 0);
                }
            }
            Stmt::Defer { expr, .. } => {
                if let Some(top) = b.defer_stack.last_mut() {
                    top.push((**expr).clone());
                }
            }
            Stmt::Expr { expr, .. } => {
                let _ = lower_expr(b, expr);
            }
        }
    }
    if let Some(scope_defers) = b.defer_stack.pop() {
        if !b.is_terminated(b.cur_bb) {
            for de in scope_defers.into_iter().rev() {
                let _ = lower_expr(b, &de);
            }
        }
    }
}

fn reload_slots(b: &mut FnBuilder<'_>) {
    let entries: Vec<(u32, IrType)> = b.locals.values().copied().collect();
    for (slot, ty) in entries {
        let v = b.emit(OpCode::Move, ty, 1, slot, 0);
        b.slot_values.insert(slot, v);
    }
}

fn infer_expr_layout(
    b: &FnBuilder<'_>,
    ann_ty: Option<&TypeExpr>,
    expr: &Expr,
) -> Option<String> {
    if let Some(t) = ann_ty {
        if b.layout_types.contains_key(&t.name) {
            return Some(t.name.clone());
        }
    }
    match expr {
        Expr::StructInit { path, .. } => {
            let tag = path.join(".");
            b.layout_types.contains_key(&tag).then_some(tag)
        }
        Expr::Path { segments, .. } if segments.len() == 1 => {
            b.local_layouts.get(&segments[0]).cloned()
        }
        Expr::Call { callee, .. } => {
            if let Expr::Path { segments, .. } = callee.as_ref() {
                let name = segments.join(".");
                b.fn_ret_layouts.get(&name).cloned()
            } else {
                None
            }
        }
        _ => None,
    }
}

fn lower_layout_field_get(
    b: &mut FnBuilder<'_>,
    rv: ValueId,
    layout_name: &str,
    field: &str,
) -> Option<ValueId> {
    if field == "bits" {
        return Some(rv);
    }
    let layout = b.layout_types.get(layout_name)?.clone();
    let lf = layout.fields.iter().find(|f| f.name == field)?;
    let shifted = if lf.lo == 0 {
        rv
    } else {
        let sh = b.const_int(i64::from(lf.lo));
        b.emit(OpCode::Shr, IrType::I64, 0, rv, sh)
    };
    let mask_v = b.const_int(lf.mask as i64);
    Some(b.emit(OpCode::BitAnd, IrType::I64, 0, shifted, mask_v))
}

fn lower_expr(b: &mut FnBuilder<'_>, expr: &Expr) -> (ValueId, IrType) {
    match expr {
        Expr::IntLit { value, .. } => (b.const_int(*value), IrType::I64),
        Expr::FloatLit { value, .. } => (b.const_float(*value), IrType::F64),
        Expr::BoolLit { value, .. } => (
            b.emit(OpCode::ConstBool, IrType::Bool, 0, u32::from(*value), 0),
            IrType::Bool,
        ),
        Expr::StringLit { prefix, value, span } => {
            if let Some(pref) = prefix {
                if let Ok(packed) = apsis_core::literals::validate_and_pack_literal(pref, value, *span)
                {
                    let hex: String = packed.packed_bytes.iter().map(|x| format!("{x:02x}")).collect();
                    let idx = b.intern_str(&format!("{}:{hex}", packed.kind));
                    return (b.emit(OpCode::ConstStr, IrType::Str, 0, idx, 0), IrType::Str);
                }
            }
            let idx = b.intern_str(value);
            (b.emit(OpCode::ConstStr, IrType::Str, 0, idx, 0), IrType::Str)
        }
        Expr::ArrayLit { elements, .. } => {
            let mut vals = Vec::with_capacity(elements.len());
            let mut elem_ty = IrType::I64;
            for el in elements {
                let (v, ety) = lower_expr(b, el);
                if ety == IrType::F64 {
                    elem_ty = IrType::F64;
                }
                vals.push(v);
            }
            let aidx = b.func.arrays.len() as u32;
            b.func.arrays.push(vals);
            let flags = u32::from(elem_ty == IrType::F64);
            (
                b.emit(OpCode::ArrayLit, IrType::Tensor, flags, aidx, 0),
                IrType::Tensor,
            )
        }
        Expr::Index {
            receiver, index, ..
        } => {
            let (rv, rty) = lower_expr(b, receiver);
            let (iv, _) = lower_expr(b, index);
            let elem_ty = if rty == IrType::Record {
                IrType::F64
            } else if b.func.ops[rv as usize].opcode == OpCode::ArrayLit {
                if b.func.ops[rv as usize].flags == 1 {
                    IrType::F64
                } else {
                    IrType::I64
                }
            } else if b.func.ops[rv as usize].opcode == OpCode::Move {
                // Check defining Move's RHS or default to I64 unless Record/F64
                let slot = b.func.ops[rv as usize].a;
                let is_flt_arr = b.func.ops.iter().any(|op| {
                    op.opcode == OpCode::Move
                        && op.flags == 0
                        && op.a == slot
                        && b.func.ops[op.b as usize].opcode == OpCode::ArrayLit
                        && b.func.ops[op.b as usize].flags == 1
                });
                if is_flt_arr {
                    IrType::F64
                } else if rty == IrType::Tensor {
                    IrType::I64
                } else {
                    IrType::F64
                }
            } else {
                IrType::F64
            };
            (
                b.emit(OpCode::ArrayGet, elem_ty, 0, rv, iv),
                elem_ty,
            )
        }
        Expr::StructInit { path, fields, .. } => {
            let tag = path.join(".");
            if let Some(layout) = b.layout_types.get(&tag).cloned() {
                let mut acc = b.const_int(0);
                for lf in &layout.fields {
                    let fval = if let Some((_, fexpr)) = fields.iter().find(|(n, _)| n == &lf.name) {
                        lower_expr(b, fexpr).0
                    } else {
                        b.const_int(lf.default_val)
                    };
                    let mask_v = b.const_int(lf.mask as i64);
                    let masked = b.emit(OpCode::BitAnd, IrType::I64, 0, fval, mask_v);
                    let positioned = if lf.lo == 0 {
                        masked
                    } else {
                        let sh = b.const_int(i64::from(lf.lo));
                        b.emit(OpCode::Shl, IrType::I64, 0, masked, sh)
                    };
                    acc = b.emit(OpCode::BitOr, IrType::I64, 0, acc, positioned);
                }
                return (acc, IrType::I64);
            }
            let mut lowered_fields = Vec::with_capacity(fields.len());
            for (fname, fexpr) in fields {
                let (fv, _) = lower_expr(b, fexpr);
                lowered_fields.push((fname.clone(), fv));
            }
            let sidx = b.func.structs.len() as u32;
            b.func.structs.push(StructInitExtra {
                tag,
                fields: lowered_fields,
            });
            (
                b.emit(OpCode::StructInit, IrType::Record, 0, sidx, 0),
                IrType::Record,
            )
        }
        Expr::FieldAccess {
            receiver, field, ..
        } => {
            let (rv, _) = lower_expr(b, receiver);
            if let Some(lname) = infer_expr_layout(b, None, receiver) {
                if let Some(v) = lower_layout_field_get(b, rv, &lname, field) {
                    return (v, IrType::I64);
                }
            }
            let fidx = b.intern_str(field);
            (
                b.emit(OpCode::FieldGet, IrType::F64, 0, rv, fidx),
                IrType::F64,
            )
        }
        Expr::Path { segments, .. } => {
            if segments.len() == 1 {
                b.read_var(&segments[0])
            } else {
                let joined = segments.join(".");
                if b.unit_variants.iter().any(|u| u == &joined) {
                    let sidx = b.func.structs.len() as u32;
                    b.func.structs.push(StructInitExtra {
                        tag: joined,
                        fields: Vec::new(),
                    });
                    return (
                        b.emit(OpCode::StructInit, IrType::Record, 0, sidx, 0),
                        IrType::Record,
                    );
                }
                // `record.field` access when parser parsed `a.b` as a 2-segment Path!
                if segments.len() == 2 && b.locals.contains_key(&segments[0]) {
                    let (rv, _) = b.read_var(&segments[0]);
                    if let Some(lname) = b.local_layouts.get(&segments[0]).cloned() {
                        if let Some(v) = lower_layout_field_get(b, rv, &lname, &segments[1]) {
                            return (v, IrType::I64);
                        }
                    }
                    let fidx = b.intern_str(&segments[1]);
                    return (
                        b.emit(OpCode::FieldGet, IrType::F64, 0, rv, fidx),
                        IrType::F64,
                    );
                }
                (b.const_int(0), IrType::I64)
            }
        }
        Expr::UnaryNeg { inner, .. } => {
            let (v, ty) = lower_expr(b, inner);
            (b.emit(OpCode::Neg, ty, 0, v, 0), ty)
        }
        Expr::UnaryNot { inner, .. } => {
            let (v, _) = lower_expr(b, inner);
            (b.emit(OpCode::Not, IrType::Bool, 0, v, 0), IrType::Bool)
        }
        Expr::Try { inner, .. } => lower_expr(b, inner),
        Expr::IfExpr {
            cond,
            then_expr,
            else_expr,
            ..
        } => {
            let (cval, _) = lower_expr(b, cond);
            let res_slot = b.func.num_locals;
            b.func.num_locals += 1;
            let then_bb = b.new_block("if_then");
            let else_bb = b.new_block("if_else");
            let merge_bb = b.new_block("if_merge");
            let br_idx = b.func.branches.len() as u32;
            b.func.branches.push(BranchExtra {
                cond: cval,
                then_bb,
                else_bb,
            });
            b.emit(OpCode::BranchIf, IrType::Void, 0, br_idx, 0);

            b.cur_bb = then_bb;
            let (tv, tty) = lower_expr(b, then_expr);
            b.emit(OpCode::Move, tty, 0, res_slot, tv);
            b.emit(OpCode::Jump, IrType::Void, 0, merge_bb, 0);

            b.cur_bb = else_bb;
            let (ev, _) = lower_expr(b, else_expr);
            b.emit(OpCode::Move, tty, 0, res_slot, ev);
            b.emit(OpCode::Jump, IrType::Void, 0, merge_bb, 0);

            b.cur_bb = merge_bb;
            let out = b.emit(OpCode::Move, tty, 1, res_slot, 0);
            (out, tty)
        }
        Expr::MethodCall {
            receiver,
            method,
            args,
            ..
        } => {
            let (recv_v, recv_ty) = lower_expr(b, receiver);
            if matches!(method.as_str(), "verify_or" | "sanitize") && args.len() == 2 {
                let (fb_v, fb_ty) = lower_expr(b, &args[1].expr);
                let mut captures: Vec<ValueId> = Vec::new();
                let pred_fn = match &args[0].expr {
                    // Named predicate function: `c.verify_or(is_safe, fb)`
                    Expr::Path { segments, .. } if segments.len() == 1 => Some(segments[0].clone()),
                    // Direct call on the parameter: `|v| is_safe(v)`
                    Expr::Closure { params, body, .. }
                        if params.len() == 1
                            && matches!(body.as_ref(), Expr::Call { callee, args: cargs, .. }
                                if matches!(callee.as_ref(), Expr::Path { segments, .. } if segments.len() == 1)
                                && cargs.len() == 1
                                && matches!(&cargs[0].expr, Expr::Path { segments, .. } if segments.len() == 1 && segments[0] == params[0])) =>
                    {
                        if let Expr::Call { callee, .. } = body.as_ref() {
                            if let Expr::Path { segments, .. } = callee.as_ref() {
                                Some(segments[0].clone())
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    }
                    // General closure (with optional scalar captures): lift into `__verify_pred_*`.
                    Expr::Closure { params, body, span } if params.len() == 1 => {
                        let mut free = BTreeSet::new();
                        let bound: BTreeSet<String> = params.iter().cloned().collect();
                        collect_free_vars(body, &bound, b.fn_ret_types, &mut free);

                        let mk_ty = |n: &str| TypeExpr {
                            is_linear: false,
                            is_dyn: false,
                            name: n.to_string(),
                            args: Vec::new(),
                            refinement: None,
                            span: *span,
                        };
                        let ty_name = |t: IrType| match t {
                            IrType::F64 => Some("f64"),
                            IrType::Bool => Some("bool"),
                            IrType::I64 => Some("i64"),
                            _ => None,
                        };
                        let Some(pty_name) = ty_name(fb_ty) else {
                            b.errors.push(format!(
                                "`verify_or` predicate in `{}` has unsupported value type `{fb_ty:?}`",
                                b.func.name
                            ));
                            return (fb_v, fb_ty);
                        };
                        let mut fn_params = vec![Param {
                            mode: ParamMode::Let,
                            name: params[0].clone(),
                            ty: mk_ty(pty_name),
                            span: *span,
                        }];

                        let mut capture_err = false;
                        for cap_name in free {
                            let Some(&(slot, cap_ty)) = b.locals.get(&cap_name) else {
                                b.errors.push(format!(
                                    "`verify_or` predicate in `{}` references unknown outer identifier `{cap_name}`",
                                    b.func.name
                                ));
                                capture_err = true;
                                continue;
                            };
                            let Some(cap_ty_name) = ty_name(cap_ty) else {
                                b.errors.push(format!(
                                    "`verify_or` predicate in `{}` cannot capture non-scalar `{cap_name}: {cap_ty:?}`",
                                    b.func.name
                                ));
                                capture_err = true;
                                continue;
                            };
                            let cap_val = b.emit(OpCode::Move, cap_ty, 1, slot, 0);
                            captures.push(cap_val);
                            fn_params.push(Param {
                                mode: ParamMode::Let,
                                name: cap_name,
                                ty: mk_ty(cap_ty_name),
                                span: *span,
                            });
                        }

                        if capture_err {
                            None
                        } else {
                            *b.lift_counter += 1;
                            let name = format!("__verify_pred_{}_{}", b.func.name, *b.lift_counter);
                            b.lifted.push(FnDecl {
                                attrs: Vec::new(),
                                name: name.clone(),
                                generics: Vec::new(),
                                params: fn_params,
                                ret_ty: Some(mk_ty("bool")),
                                effects: Vec::new(),
                                requires: Vec::new(),
                                ensures: Vec::new(),
                                body: vec![Stmt::Return {
                                    expr: Some(body.clone()),
                                    span: *span,
                                }],
                                span: *span,
                            });
                            Some(name)
                        }
                    }
                    _ => {
                        b.errors.push(format!(
                            "`verify_or` in `{}` needs a one-argument predicate (closure or function name)",
                            b.func.name
                        ));
                        None
                    }
                };
                let Some(pred_fn) = pred_fn else {
                    return (fb_v, fb_ty);
                };
                let v_idx = b.func.verifies.len() as u32;
                b.func.verifies.push(VerifyExtra {
                    claim: recv_v,
                    pred_fn,
                    captures,
                    fallback: fb_v,
                });
                return (b.emit(OpCode::VerifyOr, fb_ty, 0, v_idx, 0), fb_ty);
            }
            if method == "sanitize_with" && args.len() == 1 {
                if let Expr::Path { segments, .. } = &args[0].expr {
                    if segments.len() == 1 {
                        let callee = segments[0].clone();
                        let ret_ty = b.fn_ret_types.get(&callee).copied().unwrap_or(recv_ty);
                        let cidx = b.func.calls.len() as u32;
                        b.func.calls.push(CallExtra {
                            callee,
                            args: vec![recv_v],
                            inout_slots: Vec::new(),
                        });
                        return (b.emit(OpCode::Call, ret_ty, 0, cidx, 0), ret_ty);
                    }
                }
                b.errors.push(format!(
                    "`sanitize_with` in `{}` requires a named pure sanitizer function",
                    b.func.name
                ));
            }
            if method == "declassify" && args.is_empty() {
                return (recv_v, recv_ty);
            }
            (recv_v, IrType::I64)
        }
        Expr::Call { callee, args, .. } => {
            let callee_name = match callee.as_ref() {
                Expr::Path { segments, .. } => segments.join("."),
                _ => String::new(),
            };

            if callee_name == "Ok" && args.len() == 1 {
                return lower_expr(b, &args[0].expr);
            }

            if callee_name == "claim" && args.len() == 1 {
                let (v, vty) = lower_expr(b, &args[0].expr);
                return (b.emit(OpCode::ClaimWrap, vty, 0, v, 0), vty);
            }
            if matches!(callee_name.as_str(), "untrusted" | "secret") && args.len() == 1 {
                return lower_expr(b, &args[0].expr);
            }

            let mut arg_vals = Vec::new();
            let mut inout_slots = Vec::new();
            for (idx, a) in args.iter().enumerate() {
                let is_fn_ref_arg =
                    (idx == 0 && matches!(callee_name.as_str(), "task_spawn" | "task_par_sum"))
                        || ((idx == 0 || idx == 2) && callee_name == "task_race");
                if is_fn_ref_arg {
                    if let Expr::Path { segments, .. } = &a.expr {
                        if segments.len() == 1 {
                            let sidx = b.intern_str(&segments[0]);
                            let sv = b.emit(OpCode::ConstStr, IrType::Str, 0, sidx, 0);
                            arg_vals.push(sv);
                            continue;
                        }
                    }
                }
                if a.mode == ArgMode::Inout {
                    if let Expr::Path { segments, .. } = &a.expr {
                        if segments.len() == 1 {
                            if let Some(&(slot, _)) = b.locals.get(&segments[0]) {
                                inout_slots.push((idx, slot));
                            }
                        }
                    }
                }
                let (av, _) = lower_expr(b, &a.expr);
                arg_vals.push(av);
            }

            let is_effect = matches!(
                callee_name.as_str(),
                "print_i64"
                    | "print_f64"
                    | "print_str"
                    | "sensor_read_f64"
                    | "clock_now_us"
                    | "infer_f64"
                    | "actuate_f64"
            );

            let ret_ty = match callee_name.as_str() {
                "tensor_2d" | "matmul" | "elem_mul" | "grad_mse" => IrType::Tensor,
                "pose_translate" | "pose_rot_z" | "point3" | "vec3" => IrType::Record,
                "mse_loss" | "tensor_sum" | "vec3_x" | "vec3_y" | "vec3_z" => IrType::F64,
                "infer_f64" | "measure_z_expectation" | "simulate_best_thrust" => IrType::Claim,
                _ if callee_name.starts_with("grad_") || callee_name.ends_with("_f64") => {
                    IrType::F64
                }
                _ => b
                    .fn_ret_types
                    .get(&callee_name)
                    .copied()
                    .unwrap_or(IrType::I64),
            };

            let c_idx = b.func.calls.len() as u32;
            b.func.calls.push(CallExtra {
                callee: callee_name,
                args: arg_vals,
                inout_slots: inout_slots.clone(),
            });
            let op = if is_effect {
                OpCode::EffectCall
            } else {
                OpCode::Call
            };
            let res = b.emit(op, ret_ty, 0, c_idx, 0);

            for (_, slot) in inout_slots {
                let (_, sty) = b
                    .locals
                    .values()
                    .find(|(s, _)| *s == slot)
                    .copied()
                    .unwrap_or((slot, IrType::I64));
                let refreshed = b.emit(OpCode::Move, sty, 1, slot, 0);
                b.slot_values.insert(slot, refreshed);
            }

            (res, ret_ty)
        }
        Expr::Binary { op, lhs, rhs, span } => {
            if *op == BinOp::Pipe {
                match rhs.as_ref() {
                    Expr::Call {
                        callee,
                        type_args,
                        args,
                        span: cspan,
                    } => {
                        let mut piped_args = vec![CallArg {
                            label: None,
                            mode: ArgMode::Let,
                            expr: (**lhs).clone(),
                            span: *span,
                        }];
                        piped_args.extend(args.clone());
                        return lower_expr(
                            b,
                            &Expr::Call {
                                callee: callee.clone(),
                                type_args: type_args.clone(),
                                args: piped_args,
                                span: *cspan,
                            },
                        );
                    }
                    Expr::Path { .. } => {
                        return lower_expr(
                            b,
                            &Expr::Call {
                                callee: rhs.clone(),
                                type_args: Vec::new(),
                                args: vec![CallArg {
                                    label: None,
                                    mode: ArgMode::Let,
                                    expr: (**lhs).clone(),
                                    span: *span,
                                }],
                                span: *span,
                            },
                        );
                    }
                    _ => {}
                }
            }
            let (lv, lty) = lower_expr(b, lhs);
            let (rv, rty) = lower_expr(b, rhs);
            let num_ty = if lty == IrType::F64 || rty == IrType::F64 {
                IrType::F64
            } else {
                IrType::I64
            };
            let (ir_op, out_ty) = match op {
                BinOp::Add => (OpCode::Add, num_ty),
                BinOp::Sub => (OpCode::Sub, num_ty),
                BinOp::Mul => (OpCode::Mul, num_ty),
                BinOp::Div => (OpCode::Div, num_ty),
                BinOp::Rem => (OpCode::Rem, num_ty),
                BinOp::Eq => (OpCode::Eq, IrType::Bool),
                BinOp::NotEq => (OpCode::NotEq, IrType::Bool),
                BinOp::Lt => (OpCode::Lt, IrType::Bool),
                BinOp::LtEq => (OpCode::LtEq, IrType::Bool),
                BinOp::Gt => (OpCode::Gt, IrType::Bool),
                BinOp::GtEq => (OpCode::GtEq, IrType::Bool),
                BinOp::And => (OpCode::And, IrType::Bool),
                BinOp::Or => (OpCode::Or, IrType::Bool),
                BinOp::BitAnd => (OpCode::BitAnd, IrType::I64),
                BinOp::BitOr => (OpCode::BitOr, IrType::I64),
                BinOp::BitXor => (OpCode::BitXor, IrType::I64),
                BinOp::Shl => (OpCode::Shl, IrType::I64),
                BinOp::Shr => (OpCode::Shr, IrType::I64),
                BinOp::Pipe => (OpCode::Add, num_ty),
            };
            (b.emit(ir_op, out_ty, 0, lv, rv), out_ty)
        }
        Expr::Handle {
            expr,
            arms,
            span,
            ..
        } => {
            if arms.is_empty() {
                return lower_expr(b, expr);
            }
            let mk_ty = |n: &str| TypeExpr {
                is_linear: false,
                is_dyn: false,
                name: n.to_string(),
                args: Vec::new(),
                refinement: None,
                span: *span,
            };
            let ty_name = |t: IrType| match t {
                IrType::F64 => Some("f64"),
                IrType::Bool => Some("bool"),
                IrType::I64 => Some("i64"),
                _ => None,
            };
            let mut ir_arms = Vec::new();
            for arm in arms {
                let op_name = arm
                    .op
                    .clone()
                    .unwrap_or_else(|| match arm.effect.as_str() {
                        "Sensor" => "sensor_read_f64".to_string(),
                        "Clock" => "clock_now_us".to_string(),
                        "Infer" => "infer_f64".to_string(),
                        "IO" => "print_i64".to_string(),
                        other => other.to_lowercase(),
                    });
                let default_param_ty = match op_name.as_str() {
                    "sensor_read_f64" | "infer_f64" | "print_f64" => "f64",
                    _ => "i64",
                };
                let ret_ty_name = match op_name.as_str() {
                    "sensor_read_f64" | "infer_f64" => "f64",
                    "clock_now_us" => "i64",
                    other => match b.fn_ret_types.get(other).copied() {
                        Some(IrType::F64) => "f64",
                        Some(IrType::Bool) => "bool",
                        Some(IrType::Void) => "void",
                        _ => "i64",
                    },
                };

                let mut fn_params: Vec<Param> = arm
                    .params
                    .iter()
                    .map(|p| Param {
                        mode: ParamMode::Let,
                        name: p.clone(),
                        ty: mk_ty(default_param_ty),
                        span: arm.span,
                    })
                    .collect();

                let mut free = BTreeSet::new();
                let bound: BTreeSet<String> = arm.params.iter().cloned().collect();
                collect_free_vars(&arm.body, &bound, b.fn_ret_types, &mut free);

                let mut captures = Vec::new();
                for cap_name in free {
                    if let Some(&(slot, cap_ty)) = b.locals.get(&cap_name) {
                        if let Some(ctn) = ty_name(cap_ty) {
                            let cap_val = b.emit(OpCode::Move, cap_ty, 1, slot, 0);
                            captures.push(cap_val);
                            fn_params.push(Param {
                                mode: ParamMode::Let,
                                name: cap_name,
                                ty: mk_ty(ctn),
                                span: arm.span,
                            });
                        }
                    }
                }

                *b.lift_counter += 1;
                let hname = format!("__effect_handler_{}_{}", b.func.name, *b.lift_counter);
                b.lifted.push(FnDecl {
                    attrs: Vec::new(),
                    name: hname.clone(),
                    generics: Vec::new(),
                    params: fn_params,
                    ret_ty: if ret_ty_name == "void" {
                        None
                    } else {
                        Some(mk_ty(ret_ty_name))
                    },
                    effects: Vec::new(),
                    requires: Vec::new(),
                    ensures: Vec::new(),
                    body: vec![Stmt::Return {
                        expr: Some(Box::new(arm.body.clone())),
                        span: arm.span,
                    }],
                    span: arm.span,
                });
                ir_arms.push(HandlerArmIr {
                    effect: arm.effect.clone(),
                    op_name,
                    handler_fn: hname,
                    captures,
                });
            }

            let h_idx = b.func.handlers.len() as u32;
            b.func.handlers.push(HandlerExtra { arms: ir_arms });
            b.emit(OpCode::PushHandler, IrType::Void, 0, h_idx, 0);
            let res = lower_expr(b, expr);
            b.emit(OpCode::PopHandler, IrType::Void, 0, 0, 0);
            res
        }
        _ => (b.const_int(0), IrType::I64),
    }
}
