//! Dense 16-byte flat index-based `ApsisIR` (zero-C++ successor to MLIR).

use apsis_core::ast::*;
use std::collections::{BTreeMap, BTreeSet};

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
    pub is_bench: bool,
    pub is_fuzz: bool,
    pub is_const: bool,
    pub max_stack_bytes: Option<u64>,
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
            out.push_str(&format!(
                "{tag}fn @{}({}) -> {:?} {{\n",
                f.name, params, f.ret_ty
            ));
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
            format!(
                "epistemic.verify_or %{} via @{}, fallback=%{}",
                v.claim, v.pred_fn, v.fallback
            )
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
        OpCode::VariantTagEq => {
            format!("variant.tag_eq %{}, {:?}", op.a, f.str_pool[op.b as usize])
        }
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
    bits: u32,
    is_big_endian: bool,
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
            let mut bits = 64u32;
            let mut is_big_endian = false;
            for a in attrs {
                if a.name == "layout" {
                    for (k, v) in &a.args {
                        if k.as_deref() == Some("bits") {
                            if let Expr::IntLit { value, .. } = v {
                                bits = (*value).clamp(8, 64) as u32;
                            }
                        }
                    }
                } else if a.name == "endian" {
                    if let Some((_, v)) = a.args.first() {
                        match v {
                            Expr::Path { segments, .. }
                                if segments.len() == 1 && segments[0] == "big" =>
                            {
                                is_big_endian = true;
                            }
                            Expr::StringLit { value, .. } if value == "big" => {
                                is_big_endian = true;
                            }
                            _ => {}
                        }
                    }
                }
            }
            let mut lfields = Vec::new();
            let mut cursor: u32 = 0;
            for f in fields {
                let (lo, hi) = if let Some((l, h)) = f.bit_range {
                    (l.max(0) as u32, h.max(0) as u32)
                } else {
                    let w = apsis_core::checker::parse_arb_int_type(&f.ty.name)
                        .map(|(_, b)| b.min(64))
                        .unwrap_or(64);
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
            out.insert(
                name.clone(),
                LayoutInfo {
                    fields: lfields,
                    bits,
                    is_big_endian,
                },
            );
        }
    }
    out
}

pub fn lower_module(ast: &Module) -> IrModule {
    lower_with_assertions(ast, false)
}

/// Retain executable assertions throughout the call graph for the test VM only.
/// Normal compilation still erases assertions and all proof-only constructs.
pub fn lower_test_module(ast: &Module) -> IrModule {
    lower_with_assertions(ast, true)
}

fn lower_with_assertions(ast: &Module, runtime_assertions: bool) -> IrModule {
    let layout_types = collect_layout_types(ast);
    let mut distinct_types = BTreeMap::new();
    let mut type_aliases = BTreeMap::new();
    let mut alias_refinements: BTreeMap<String, (Expr, Expr)> = BTreeMap::new();
    let mut enum_variant_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut bitset_struct_fields: BTreeSet<(String, String)> = BTreeSet::new();
    let mut array_struct_fields: BTreeMap<(String, String), (usize, IrType)> = BTreeMap::new();
    let mut fn_ret_bitsets: BTreeSet<String> = BTreeSet::new();
    let mut scalar_structs: BTreeMap<String, Vec<(String, IrType)>> = BTreeMap::new();
    scalar_structs.insert(
        "__Complex_f64".to_string(),
        vec![
            ("re".to_string(), IrType::F64),
            ("im".to_string(), IrType::F64),
        ],
    );
    scalar_structs.insert(
        "__Complex_i64".to_string(),
        vec![
            ("re".to_string(), IrType::I64),
            ("im".to_string(), IrType::I64),
        ],
    );
    scalar_structs.insert(
        "__Quaternion_f64".to_string(),
        vec![
            ("w".to_string(), IrType::F64),
            ("x".to_string(), IrType::F64),
            ("y".to_string(), IrType::F64),
            ("z".to_string(), IrType::F64),
        ],
    );
    scalar_structs.insert(
        "__Quaternion_i64".to_string(),
        vec![
            ("w".to_string(), IrType::I64),
            ("x".to_string(), IrType::I64),
            ("y".to_string(), IrType::I64),
            ("z".to_string(), IrType::I64),
        ],
    );
    for &(et_name, et_ir) in &[("i64", IrType::I64), ("f64", IrType::F64)] {
        for lanes in [2usize, 4, 8] {
            let fields: Vec<(String, IrType)> =
                (0..lanes).map(|i| (format!("x{i}"), et_ir)).collect();
            scalar_structs.insert(format!("__Simd_{et_name}_{lanes}"), fields);
        }
    }
    scalar_structs.insert(
        "__Slice_i64".to_string(),
        vec![
            ("base".to_string(), IrType::Tensor),
            ("off".to_string(), IrType::I64),
            ("len".to_string(), IrType::I64),
        ],
    );
    scalar_structs.insert(
        "__Slice_f64".to_string(),
        vec![
            ("base".to_string(), IrType::Tensor),
            ("off".to_string(), IrType::I64),
            ("len".to_string(), IrType::I64),
        ],
    );
    scalar_structs.insert(
        "__BoundedVec_i64".to_string(),
        vec![
            ("buf".to_string(), IrType::I64),
            ("len".to_string(), IrType::I64),
        ],
    );
    let mut struct_field_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut fn_ret_fixed: BTreeMap<String, u32> = BTreeMap::new();
    let mut consts = BTreeMap::new();
    let mut unit_enum_tags = BTreeMap::new();
    let mut unit_enum_names = BTreeSet::new();
    let mut tagged_enum_variants: BTreeMap<String, (i64, bool)> = BTreeMap::new();
    let mut fn_ret_types = BTreeMap::new();
    let mut fn_ret_layouts = BTreeMap::new();
    let mut fn_ret_structs = BTreeMap::new();
    let mut impl_methods: BTreeMap<(String, String), (String, bool)> = BTreeMap::new();
    let mut unit_variants = Vec::new();

    for item in &ast.items {
        match item {
            Item::TypeDecl {
                is_distinct,
                name,
                body: TypeDefBody::Alias(inner),
                ..
            } => {
                let underlying = lower_ast_type_with_layouts(inner, &layout_types);
                if !*is_distinct {
                    if let Some((lo_e, hi_e)) = inner.refinement.as_deref() {
                        alias_refinements.insert(name.clone(), (lo_e.clone(), hi_e.clone()));
                    }
                }
                if *is_distinct {
                    distinct_types.insert(name.clone(), underlying);
                } else {
                    type_aliases.insert(name.clone(), underlying);
                }
            }
            Item::ConstDecl { name, value, .. } => {
                consts.insert(name.clone(), value.clone());
            }
            Item::EnumDecl { name, variants, .. } => {
                if variants.iter().all(|v| v.fields.is_empty()) {
                    unit_enum_names.insert(name.clone());
                    enum_variant_counts.insert(name.clone(), variants.len());
                    for (idx, v) in variants.iter().enumerate() {
                        unit_enum_tags.insert(format!("{name}.{}", v.name), idx as i64);
                    }
                } else if variants.len() <= 256
                    && variants.iter().all(|v| {
                        v.fields.len() <= 1
                            && v.fields.iter().all(|f| {
                                matches!(
                                    lower_ast_type_with_ctx(
                                        &f.ty,
                                        &layout_types,
                                        &distinct_types,
                                        &type_aliases,
                                        &unit_enum_names,
                                    ),
                                    IrType::I64 | IrType::Bool
                                )
                            })
                    })
                {
                    // Zero-heap tagged-scalar ADT: `(payload << 8) | (tag & 0xFF)`
                    // Works natively on VM, ARM64, x86_64, RISC-V64, Wasm32, and GPU!
                    unit_enum_names.insert(name.clone());
                    for (idx, v) in variants.iter().enumerate() {
                        let full = format!("{name}.{}", v.name);
                        let has_payload = !v.fields.is_empty();
                        tagged_enum_variants.insert(full.clone(), (idx as i64, has_payload));
                        if !has_payload {
                            unit_enum_tags.insert(full, idx as i64);
                        }
                    }
                } else {
                    for v in variants {
                        if v.fields.is_empty() {
                            unit_variants.push(format!("{name}.{}", v.name));
                        }
                    }
                }
            }
            _ => {}
        }
    }

    for item in &ast.items {
        if let Item::TypeDecl {
            name,
            body: TypeDefBody::Struct(fields),
            ..
        } = item
        {
            struct_field_counts.insert(name.clone(), fields.len());
            if !layout_types.contains_key(name) && !fields.is_empty() {
                let mut sfields = Vec::with_capacity(fields.len());
                let mut all_scalar = true;
                for f in fields {
                    if f.ty.name == "BitSet" {
                        bitset_struct_fields.insert((name.clone(), f.name.clone()));
                    } else if f.ty.name == "Array" && f.ty.args.len() >= 2 {
                        if let Some(n) = eval_type_arg_i64_ir(&f.ty.args[1], &consts) {
                            if n >= 0 {
                                let ety =
                                    f.ty.args
                                        .first()
                                        .and_then(|a| match a {
                                            TypeArg::Type(et) => Some(lower_ast_type_with_ctx(
                                                et,
                                                &layout_types,
                                                &distinct_types,
                                                &type_aliases,
                                                &unit_enum_names,
                                            )),
                                            _ => None,
                                        })
                                        .unwrap_or(IrType::I64);
                                array_struct_fields
                                    .insert((name.clone(), f.name.clone()), (n as usize, ety));
                            }
                        }
                    }
                    let fty = lower_ast_type_with_ctx(
                        &f.ty,
                        &layout_types,
                        &distinct_types,
                        &type_aliases,
                        &unit_enum_names,
                    );
                    if !matches!(
                        fty,
                        IrType::I64 | IrType::F64 | IrType::Bool | IrType::Tensor
                    ) {
                        all_scalar = false;
                        break;
                    }
                    sfields.push((f.name.clone(), fty));
                }
                if all_scalar {
                    scalar_structs.insert(name.clone(), sfields);
                }
            }
        }
    }

    for item in &ast.items {
        if let Item::FnDecl(f) = item {
            if let Some(rt) = &f.ret_ty {
                if layout_types.contains_key(&rt.name) {
                    fn_ret_layouts.insert(f.name.clone(), rt.name.clone());
                }
                if let Some(sname) = resolve_sroa_type_name(rt, &scalar_structs, &consts) {
                    fn_ret_structs.insert(f.name.clone(), sname);
                }
                if let Some(frac) = extract_fixed_frac_ir(rt, &consts) {
                    fn_ret_fixed.insert(f.name.clone(), frac);
                }
                if rt.name == "BitSet" {
                    fn_ret_bitsets.insert(f.name.clone());
                }
            }
            let rty = f
                .ret_ty
                .as_ref()
                .map(|t| {
                    lower_ast_type_with_ctx(
                        t,
                        &layout_types,
                        &distinct_types,
                        &type_aliases,
                        &unit_enum_names,
                    )
                })
                .unwrap_or(IrType::Void);
            fn_ret_types.insert(f.name.clone(), rty);
        }
    }

    let mut functions = Vec::new();
    let mut lowering_errors = Vec::new();
    let mut user_fns: BTreeMap<String, FnDecl> = ast
        .items
        .iter()
        .filter_map(|it| {
            if let Item::FnDecl(f) = it {
                Some((f.name.clone(), f.clone()))
            } else {
                None
            }
        })
        .collect();
    let mut pending: Vec<FnDecl> = ast
        .items
        .iter()
        .filter_map(|it| match it {
            Item::FnDecl(f) if !f.is_ghost => Some(f.clone()),
            _ => None,
        })
        .collect();
    for item in &ast.items {
        if let Item::ImplDecl {
            target_ty, methods, ..
        } = item
        {
            for m in methods {
                let mangled = format!("{}__{}", target_ty.name, m.name);
                let self_is_inout = m.params.first().is_some_and(|p| p.mode == ParamMode::Inout);
                impl_methods.insert(
                    (target_ty.name.clone(), m.name.clone()),
                    (mangled.clone(), self_is_inout),
                );
                let mut mf = m.clone();
                mf.name = mangled.clone();
                if let Some(rt) = &mf.ret_ty {
                    if layout_types.contains_key(&rt.name) {
                        fn_ret_layouts.insert(mangled.clone(), rt.name.clone());
                    }
                    if let Some(sname) = resolve_sroa_type_name(rt, &scalar_structs, &consts) {
                        fn_ret_structs.insert(mangled.clone(), sname);
                    }
                    if let Some(frac) = extract_fixed_frac_ir(rt, &consts) {
                        fn_ret_fixed.insert(mangled.clone(), frac);
                        fn_ret_fixed.insert(m.name.clone(), frac);
                    }
                    if rt.name == "BitSet" {
                        fn_ret_bitsets.insert(mangled.clone());
                        fn_ret_bitsets.insert(m.name.clone());
                    }
                }
                let rty = mf
                    .ret_ty
                    .as_ref()
                    .map(|t| {
                        lower_ast_type_with_ctx(
                            t,
                            &layout_types,
                            &distinct_types,
                            &type_aliases,
                            &unit_enum_names,
                        )
                    })
                    .unwrap_or(IrType::Void);
                fn_ret_types.insert(mangled.clone(), rty);
                user_fns.insert(mangled, mf.clone());
                pending.push(mf);
            }
        }
    }
    let mut lift_counter = 0usize;
    while let Some(f) = (!pending.is_empty()).then(|| pending.remove(0)) {
        let (func, lifted, errs) = lower_fn(
            &f,
            runtime_assertions,
            &fn_ret_types,
            &fn_ret_layouts,
            &fn_ret_structs,
            &fn_ret_fixed,
            &fn_ret_bitsets,
            &bitset_struct_fields,
            &array_struct_fields,
            &alias_refinements,
            &enum_variant_counts,
            &struct_field_counts,
            &layout_types,
            &distinct_types,
            &type_aliases,
            &scalar_structs,
            &user_fns,
            &impl_methods,
            &consts,
            &unit_enum_names,
            &unit_enum_tags,
            &tagged_enum_variants,
            &unit_variants,
            &mut lift_counter,
        );
        if !fn_ret_structs.contains_key(&func.name) {
            functions.push(func);
        }
        for lf in &lifted {
            let lret = lf
                .ret_ty
                .as_ref()
                .map(|t| {
                    lower_ast_type_with_ctx(
                        t,
                        &layout_types,
                        &distinct_types,
                        &type_aliases,
                        &unit_enum_names,
                    )
                })
                .unwrap_or(IrType::Void);
            fn_ret_types.insert(lf.name.clone(), lret);
        }
        pending.extend(lifted);
        lowering_errors.extend(errs);
    }

    // Synthesize requested `adjoint_<fn>` reversible/quantum inverses (from AST)
    let mut adjoint_done: BTreeSet<String> = functions.iter().map(|f| f.name.clone()).collect();
    loop {
        let reqs = collect_prefix_requests(&functions, "adjoint_");
        let mut added = false;
        for target in reqs {
            let adj_name = format!("adjoint_{target}");
            if adjoint_done.contains(&adj_name) {
                continue;
            }
            if let Some(primal_ast) = user_fns.get(&target) {
                let adj_ast = synthesize_adjoint_ast(primal_ast, &adj_name);
                let (adj_ir, _, errs) = lower_fn(
                    &adj_ast,
                    runtime_assertions,
                    &fn_ret_types,
                    &fn_ret_layouts,
                    &fn_ret_structs,
                    &fn_ret_fixed,
                    &fn_ret_bitsets,
                    &bitset_struct_fields,
                    &array_struct_fields,
                    &alias_refinements,
                    &enum_variant_counts,
                    &struct_field_counts,
                    &layout_types,
                    &distinct_types,
                    &type_aliases,
                    &scalar_structs,
                    &user_fns,
                    &impl_methods,
                    &consts,
                    &unit_enum_names,
                    &unit_enum_tags,
                    &tagged_enum_variants,
                    &unit_variants,
                    &mut lift_counter,
                );
                adjoint_done.insert(adj_name);
                functions.push(adj_ir);
                lowering_errors.extend(errs);
                added = true;
            }
        }
        if !added {
            break;
        }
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

    // Higher-order autodiff (`grad2_<fn>` = d²f/dx²): compose reverse-mode autodiff twice!
    let requested_grad2s = collect_prefix_requests(&functions, "grad2_");
    for target in requested_grad2s {
        let grad2_name = format!("grad2_{target}");
        if functions.iter().any(|f| f.name == grad2_name) {
            continue;
        }
        let grad1_name = format!("grad_{target}");
        let grad1_fn = if let Some(existing) = functions.iter().find(|f| f.name == grad1_name) {
            Some(existing.clone())
        } else if let Some(primal) = functions.iter().find(|f| f.name == target).cloned() {
            crate::autodiff::synthesize_grad_fn(&primal)
        } else {
            None
        };
        if let Some(g1) = grad1_fn {
            if let Some(mut g2) = crate::autodiff::synthesize_grad_fn(&g1) {
                g2.name = grad2_name;
                functions.push(g2);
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
                || f.is_bench
                || f.is_fuzz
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
        Expr::OrElse { expr, .. } => rec(expr, out),
        Expr::InferredVariant { payload, .. } => {
            if let Some(p) = payload {
                rec(p, out);
            }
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
        Expr::Index {
            receiver, index, ..
        } => {
            rec(receiver, out);
            rec(index, out);
        }
        Expr::Slice {
            receiver,
            start,
            end,
            ..
        } => {
            rec(receiver, out);
            rec(start, out);
            rec(end, out);
        }
        Expr::MultiIndex {
            receiver, indices, ..
        } => {
            rec(receiver, out);
            for idx in indices {
                rec(idx, out);
            }
        }
        Expr::DynamicField { receiver, .. } => rec(receiver, out),
        Expr::IfExpr {
            cond,
            then_expr,
            else_expr,
            ..
        } => {
            rec(cond, out);
            rec(then_expr, out);
            rec(else_expr, out);
        }
        Expr::MatchExpr {
            scrutinee, arms, ..
        } => {
            rec(scrutinee, out);
            for arm in arms {
                if let Some(g) = &arm.guard {
                    rec(g, out);
                }
                for st in &arm.body {
                    if let Stmt::Expr { expr, .. } = st {
                        rec(expr, out);
                    }
                }
            }
        }
        Expr::ArrayLit { elements, .. } | Expr::Tuple { elements, .. } => {
            for el in elements {
                rec(el, out);
            }
        }
        Expr::StructInit { fields, base, .. } => {
            if let Some(be) = base {
                rec(be, out);
            }
            for (_, fe) in fields {
                rec(fe, out);
            }
        }
        Expr::EnumArrayLit { entries, .. } => {
            for (_, ve, _) in entries {
                rec(ve, out);
            }
        }
        Expr::BitPack { segments, .. } => {
            for (se, _, _) in segments {
                rec(se, out);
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
        Expr::IntLit { .. }
        | Expr::CharLit { .. }
        | Expr::FloatLit { .. }
        | Expr::StringLit { .. }
        | Expr::BoolLit { .. }
        | Expr::EmbedFile { .. }
        | Expr::IndexDollar { .. } => {}
        Expr::Block { stmts, .. } => {
            for s in stmts {
                if let Stmt::Expr { expr, .. } = s {
                    rec(expr, out);
                }
            }
        }
    }
}

fn collect_grad_requests(fns: &[IrFunction]) -> Vec<String> {
    collect_prefix_requests(fns, "grad_")
}

fn collect_prefix_requests(fns: &[IrFunction], prefix: &str) -> Vec<String> {
    let mut out = Vec::new();
    for f in fns {
        for c in &f.calls {
            if let Some(rest) = c.callee.strip_prefix(prefix) {
                out.push(rest.to_string());
            }
        }
    }
    out
}

/// Synthesizes the exact algebraic inverse `adjoint_<f>` of a reversible classical
/// or unitary quantum function by reversing statement order and inverting each operation:
/// - `rx_gate`/`ry_gate`/`rz_gate(theta, inout q)` -> negate angle `-theta`
/// - `s_gate(inout q)` -> `rz_gate(-pi/2, inout q)` (`S†`)
/// - `t_gate(inout q)` -> `rz_gate(-pi/4, inout q)` (`T†`)
/// - `h_gate`/`x_gate`/`y_gate`/`z_gate`/`cnot_gate`/`cz_gate` -> self-inverse
/// - `x += e` <-> `x -= e`
fn synthesize_adjoint_ast(primal: &FnDecl, adj_name: &str) -> FnDecl {
    let mut adj = primal.clone();
    adj.name = adj_name.to_string();
    adj.body = primal.body.iter().rev().map(invert_stmt).collect();
    adj
}

fn invert_stmt(stmt: &Stmt) -> Stmt {
    match stmt {
        Stmt::Assign {
            target,
            op,
            value,
            span,
        } => {
            let inv_op = match op {
                AssignOp::AddAssign => AssignOp::SubAssign,
                AssignOp::SubAssign => AssignOp::AddAssign,
                other => *other,
            };
            Stmt::Assign {
                target: target.clone(),
                op: inv_op,
                value: value.clone(),
                span: *span,
            }
        }
        Stmt::Expr { expr, span } => Stmt::Expr {
            expr: Box::new(invert_expr(expr)),
            span: *span,
        },
        other => other.clone(),
    }
}

fn invert_expr(expr: &Expr) -> Expr {
    if let Expr::Call {
        callee,
        type_args,
        args,
        span,
    } = expr
    {
        if let Expr::Path { segments, .. } = callee.as_ref() {
            if segments.len() == 1 {
                let name = segments[0].as_str();
                match name {
                    "rx_gate" | "ry_gate" | "rz_gate" if args.len() == 2 => {
                        let mut new_args = args.clone();
                        new_args[0].expr = Expr::UnaryNeg {
                            inner: Box::new(args[0].expr.clone()),
                            span: args[0].span,
                        };
                        return Expr::Call {
                            callee: callee.clone(),
                            type_args: type_args.clone(),
                            args: new_args,
                            span: *span,
                        };
                    }
                    "s_gate" if args.len() == 1 => {
                        let neg_half_pi = CallArg {
                            label: None,
                            mode: ArgMode::Let,
                            expr: Expr::FloatLit {
                                value: -std::f64::consts::FRAC_PI_2,
                                unit: None,
                                span: *span,
                            },
                            span: *span,
                        };
                        return Expr::Call {
                            callee: Box::new(Expr::Path {
                                segments: vec!["rz_gate".to_string()],
                                span: *span,
                            }),
                            type_args: Vec::new(),
                            args: vec![neg_half_pi, args[0].clone()],
                            span: *span,
                        };
                    }
                    "t_gate" if args.len() == 1 => {
                        let neg_quarter_pi = CallArg {
                            label: None,
                            mode: ArgMode::Let,
                            expr: Expr::FloatLit {
                                value: -std::f64::consts::FRAC_PI_4,
                                unit: None,
                                span: *span,
                            },
                            span: *span,
                        };
                        return Expr::Call {
                            callee: Box::new(Expr::Path {
                                segments: vec!["rz_gate".to_string()],
                                span: *span,
                            }),
                            type_args: Vec::new(),
                            args: vec![neg_quarter_pi, args[0].clone()],
                            span: *span,
                        };
                    }
                    "h_gate" | "x_gate" | "y_gate" | "z_gate" | "cnot_gate" | "cz_gate" => {
                        return expr.clone();
                    }
                    _ => {
                        return Expr::Call {
                            callee: Box::new(Expr::Path {
                                segments: vec![format!("adjoint_{name}")],
                                span: *span,
                            }),
                            type_args: type_args.clone(),
                            args: args.clone(),
                            span: *span,
                        };
                    }
                }
            }
        }
    }
    expr.clone()
}

fn lower_ast_type_with_ctx(
    te: &TypeExpr,
    layout_types: &BTreeMap<String, LayoutInfo>,
    distinct_types: &BTreeMap<String, IrType>,
    type_aliases: &BTreeMap<String, IrType>,
    unit_enum_names: &BTreeSet<String>,
) -> IrType {
    if layout_types.contains_key(&te.name) || unit_enum_names.contains(&te.name) {
        return IrType::I64;
    }
    if let Some(&dt) = distinct_types.get(&te.name) {
        return dt;
    }
    if let Some(&at) = type_aliases.get(&te.name) {
        return at;
    }
    if matches!(te.name.as_str(), "Result" | "Option") {
        if let Some(TypeArg::Type(inner)) = te.args.first() {
            let ity = lower_ast_type_with_ctx(
                inner,
                layout_types,
                distinct_types,
                type_aliases,
                unit_enum_names,
            );
            if matches!(ity, IrType::I64 | IrType::Bool) {
                return IrType::I64;
            }
        }
        return IrType::Record;
    }
    if matches!(te.name.as_str(), "Claim" | "Untrusted" | "Secret") {
        if let Some(TypeArg::Type(inner)) = te.args.first() {
            return lower_ast_type_with_ctx(
                inner,
                layout_types,
                distinct_types,
                type_aliases,
                unit_enum_names,
            );
        }
    }
    lower_ast_type(te)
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
    if apsis_core::checker::parse_arb_int_type(&te.name).is_some() {
        return IrType::I64;
    }
    match te.name.as_str() {
        "f32" | "f64" | "bf16" | "f16" => IrType::F64,
        "bool" => IrType::Bool,
        "Str" => IrType::Str,
        "Claim" => IrType::Claim,
        "never" => IrType::Void,
        "Tensor" | "Array" | "EnumArray" => IrType::Tensor,
        "BitSet" | "Arena" | "Place" | "SecretBuf" | "char" | "Fin" | "Fixed" | "Grid"
        | "Matrix" => IrType::I64,
        _ => IrType::Record,
    }
}

type InlineStructRet = (BlockId, Vec<(String, u32, IrType)>, usize);

struct FnBuilder<'a> {
    runtime_assertions: bool,
    func: IrFunction,
    cur_bb: BlockId,
    locals: BTreeMap<String, (u32, IrType)>,
    local_layouts: BTreeMap<String, String>,
    local_type_names: BTreeMap<String, String>,
    bitset_locals: BTreeSet<String>,
    struct_locals: BTreeMap<String, String>,
    fixed_locals: BTreeMap<String, u32>,
    arb_int_locals: BTreeMap<String, (bool, u32)>,
    bvec_caps: BTreeMap<String, usize>,
    grid_dims: BTreeMap<String, (usize, usize)>,
    nested_2d_arrays: BTreeMap<String, (usize, usize, IrType)>,
    array_arenas: BTreeSet<String>,
    array_lens: BTreeMap<String, (usize, IrType)>,
    str_lits: BTreeMap<String, String>,
    str_indexed_vars: BTreeSet<String>,
    tuple_locals: BTreeMap<String, Vec<IrType>>,
    slot_values: BTreeMap<u32, ValueId>,
    fn_ret_types: &'a BTreeMap<String, IrType>,
    fn_ret_layouts: &'a BTreeMap<String, String>,
    fn_ret_structs: &'a BTreeMap<String, String>,
    fn_ret_fixed: &'a BTreeMap<String, u32>,
    fn_ret_bitsets: &'a BTreeSet<String>,
    bitset_struct_fields: &'a BTreeSet<(String, String)>,
    array_struct_fields: &'a BTreeMap<(String, String), (usize, IrType)>,
    alias_refinements: &'a BTreeMap<String, (Expr, Expr)>,
    enum_variant_counts: &'a BTreeMap<String, usize>,
    struct_field_counts: &'a BTreeMap<String, usize>,
    layout_types: &'a BTreeMap<String, LayoutInfo>,
    distinct_types: &'a BTreeMap<String, IrType>,
    scalar_structs: &'a BTreeMap<String, Vec<(String, IrType)>>,
    user_fns: &'a BTreeMap<String, FnDecl>,
    impl_methods: &'a BTreeMap<(String, String), (String, bool)>,
    consts: &'a BTreeMap<String, Expr>,
    unit_enum_tags: &'a BTreeMap<String, i64>,
    tagged_enum_variants: &'a BTreeMap<String, (i64, bool)>,
    unit_variants: &'a [String],
    lifted: Vec<FnDecl>,
    errors: Vec<String>,
    lift_counter: &'a mut usize,
    defer_stack: Vec<Vec<Expr>>,
    errdefer_stack: Vec<Vec<Expr>>,
    okdefer_stack: Vec<Vec<Expr>>,
    loop_stack: Vec<(Option<String>, BlockId, BlockId, usize)>,
    inline_ret: Option<(BlockId, Option<u32>, usize)>,
    inline_ret_struct: Option<InlineStructRet>,
    inline_depth: usize,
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

    fn default_val_for_ty(&mut self, ty: IrType) -> ValueId {
        match ty {
            IrType::F64 => self.const_float(0.0),
            IrType::Tensor => {
                let aidx = self.func.arrays.len() as u32;
                self.func.arrays.push(Vec::new());
                self.emit(OpCode::ArrayLit, IrType::Tensor, 0, aidx, 0)
            }
            _ => self.const_int(0),
        }
    }
}

fn extract_max_stack_bytes_attr(attrs: &[Attribute]) -> Option<u64> {
    for a in attrs {
        if a.name == "envelope" {
            for (k, v) in &a.args {
                if k.as_deref() == Some("max_stack") {
                    let (num, unit) = match v {
                        Expr::IntLit { value, unit, .. } => (*value as f64, unit.as_deref()),
                        Expr::FloatLit { value, unit, .. } => (*value, unit.as_deref()),
                        _ => continue,
                    };
                    if num >= 0.0 {
                        let bytes = match unit {
                            Some("KB") => (num * 1024.0) as u64,
                            Some("MB") => (num * 1024.0 * 1024.0) as u64,
                            _ => num as u64,
                        };
                        return Some(bytes);
                    }
                }
            }
        }
    }
    None
}

fn parse_fn_ir_attrs(attrs: &[Attribute]) -> (bool, bool, bool, bool, Option<usize>) {
    let mut is_shader = false;
    let mut is_test = false;
    let mut is_bench = false;
    let mut is_fuzz = false;
    let mut crystallize = None;
    for a in attrs {
        if a.name == "shader" || a.name == "kernel" {
            is_shader = true;
        }
        if a.name == "test" {
            is_test = true;
        }
        if a.name == "bench" {
            is_bench = true;
        }
        if a.name == "fuzz" {
            is_fuzz = true;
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
    (is_shader, is_test, is_bench, is_fuzz, crystallize)
}

#[allow(clippy::too_many_arguments)]
fn lower_fn(
    f: &FnDecl,
    runtime_assertions: bool,
    fn_ret_types: &BTreeMap<String, IrType>,
    fn_ret_layouts: &BTreeMap<String, String>,
    fn_ret_structs: &BTreeMap<String, String>,
    fn_ret_fixed: &BTreeMap<String, u32>,
    fn_ret_bitsets: &BTreeSet<String>,
    bitset_struct_fields: &BTreeSet<(String, String)>,
    array_struct_fields: &BTreeMap<(String, String), (usize, IrType)>,
    alias_refinements: &BTreeMap<String, (Expr, Expr)>,
    enum_variant_counts: &BTreeMap<String, usize>,
    struct_field_counts: &BTreeMap<String, usize>,
    layout_types: &BTreeMap<String, LayoutInfo>,
    distinct_types: &BTreeMap<String, IrType>,
    type_aliases: &BTreeMap<String, IrType>,
    scalar_structs: &BTreeMap<String, Vec<(String, IrType)>>,
    user_fns: &BTreeMap<String, FnDecl>,
    impl_methods: &BTreeMap<(String, String), (String, bool)>,
    consts: &BTreeMap<String, Expr>,
    unit_enum_names: &BTreeSet<String>,
    unit_enum_tags: &BTreeMap<String, i64>,
    tagged_enum_variants: &BTreeMap<String, (i64, bool)>,
    unit_variants: &[String],
    lift_counter: &mut usize,
) -> (IrFunction, Vec<FnDecl>, Vec<String>) {
    let ret_ty = f
        .ret_ty
        .as_ref()
        .map(|t| {
            lower_ast_type_with_ctx(
                t,
                layout_types,
                distinct_types,
                type_aliases,
                unit_enum_names,
            )
        })
        .unwrap_or(IrType::Void);
    let (is_shader, is_test, is_bench, is_fuzz, crystallize_min_traces) =
        parse_fn_ir_attrs(&f.attrs);

    let is_const = f.attrs.iter().any(|a| a.name == "const");
    let max_stack_bytes = extract_max_stack_bytes_attr(&f.attrs);

    let func = IrFunction {
        name: f.name.clone(),
        is_shader,
        is_test,
        is_bench,
        is_fuzz,
        is_const,
        max_stack_bytes,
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

    let mut str_indexed_vars = BTreeSet::new();
    collect_str_indexed_vars(&f.body, &mut str_indexed_vars);

    let mut b = FnBuilder {
        runtime_assertions,
        func,
        cur_bb: 0,
        locals: BTreeMap::new(),
        local_layouts: BTreeMap::new(),
        local_type_names: BTreeMap::new(),
        bitset_locals: BTreeSet::new(),
        struct_locals: BTreeMap::new(),
        fixed_locals: BTreeMap::new(),
        arb_int_locals: BTreeMap::new(),
        bvec_caps: BTreeMap::new(),
        grid_dims: BTreeMap::new(),
        nested_2d_arrays: BTreeMap::new(),
        array_arenas: BTreeSet::new(),
        array_lens: BTreeMap::new(),
        str_lits: BTreeMap::new(),
        str_indexed_vars,
        tuple_locals: BTreeMap::new(),
        slot_values: BTreeMap::new(),
        fn_ret_types,
        fn_ret_layouts,
        fn_ret_structs,
        fn_ret_fixed,
        fn_ret_bitsets,
        bitset_struct_fields,
        array_struct_fields,
        alias_refinements,
        enum_variant_counts,
        struct_field_counts,
        layout_types,
        distinct_types,
        scalar_structs,
        user_fns,
        impl_methods,
        consts,
        unit_enum_tags,
        tagged_enum_variants,
        unit_variants,
        lifted: Vec::new(),
        errors: Vec::new(),
        lift_counter,
        defer_stack: Vec::new(),
        errdefer_stack: Vec::new(),
        okdefer_stack: Vec::new(),
        loop_stack: Vec::new(),
        inline_ret: None,
        inline_ret_struct: None,
        inline_depth: 0,
    };

    let mut param_idx = 0u32;
    for p in &f.params {
        let is_inout = p.mode == ParamMode::Inout;
        if let Some(sname) = resolve_sroa_type_name(&p.ty, scalar_structs, consts) {
            if let Some(sfields) = scalar_structs.get(&sname) {
                b.struct_locals.insert(p.name.clone(), sname.clone());
                if let Some(cap) = extract_bvec_cap_ir(&p.ty, consts) {
                    b.bvec_caps.insert(p.name.clone(), cap);
                }
                for (fname, fty) in sfields {
                    let slot_name = format!("{}__f_{fname}", p.name);
                    if bitset_struct_fields.contains(&(sname.clone(), fname.clone())) {
                        b.bitset_locals.insert(slot_name.clone());
                        b.bitset_locals.insert(format!("{}.{fname}", p.name));
                    }
                    b.func.params.push((slot_name.clone(), *fty, is_inout));
                    let pv = b.emit(OpCode::Param, *fty, 0, param_idx, 0);
                    b.alloc_slot(&slot_name, *fty, pv);
                    param_idx += 1;
                }
                continue;
            }
        }
        if let Some(frac) = extract_fixed_frac_ir(&p.ty, consts) {
            b.fixed_locals.insert(p.name.clone(), frac);
        }
        if let Some((signed, bits)) = apsis_core::checker::parse_arb_int_type(&p.ty.name) {
            if bits < 64 {
                b.arb_int_locals.insert(p.name.clone(), (signed, bits));
            }
        }
        if let Some((rows, cols)) = extract_grid_dims_ir(&p.ty, consts) {
            b.grid_dims.insert(p.name.clone(), (rows, cols));
            b.array_arenas.insert(p.name.clone());
            b.array_lens
                .insert(p.name.clone(), (rows * cols, IrType::I64));
        }
        let pty = lower_ast_type_with_ctx(
            &p.ty,
            layout_types,
            distinct_types,
            type_aliases,
            unit_enum_names,
        );
        if layout_types.contains_key(&p.ty.name) {
            b.local_layouts.insert(p.name.clone(), p.ty.name.clone());
        }
        if p.ty.name == "BitSet" {
            b.bitset_locals.insert(p.name.clone());
        } else if p.ty.name == "Array" && p.ty.args.len() >= 2 {
            if let Some(n) = eval_type_arg_i64_ir(&p.ty.args[1], consts) {
                if n >= 0 {
                    let ety =
                        p.ty.args
                            .first()
                            .and_then(|a| match a {
                                TypeArg::Type(et) => Some(lower_ast_type_with_ctx(
                                    et,
                                    layout_types,
                                    distinct_types,
                                    type_aliases,
                                    unit_enum_names,
                                )),
                                _ => None,
                            })
                            .unwrap_or(IrType::I64);
                    b.array_lens.insert(p.name.clone(), (n as usize, ety));
                }
            }
        } else if p.ty.name == "EnumArray" {
            if let Some(TypeArg::Type(k)) = p.ty.args.first() {
                if let Some(&cnt) = enum_variant_counts.get(&k.name) {
                    let ety =
                        p.ty.args
                            .get(1)
                            .and_then(|a| match a {
                                TypeArg::Type(et) => Some(lower_ast_type_with_ctx(
                                    et,
                                    layout_types,
                                    distinct_types,
                                    type_aliases,
                                    unit_enum_names,
                                )),
                                _ => None,
                            })
                            .unwrap_or(IrType::I64);
                    b.array_lens.insert(p.name.clone(), (cnt, ety));
                }
                b.local_type_names
                    .insert(p.name.clone(), format!("EnumArray:{}", k.name));
            }
        }
        if !b.local_type_names.contains_key(&p.name) {
            b.local_type_names.insert(p.name.clone(), p.ty.name.clone());
        }
        b.func.params.push((p.name.clone(), pty, is_inout));
        let pv = b.emit(OpCode::Param, pty, 0, param_idx, 0);
        b.alloc_slot(&p.name, pty, pv);
        param_idx += 1;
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
    b.errdefer_stack.push(Vec::new());
    b.okdefer_stack.push(Vec::new());
    for stmt in stmts {
        if b.is_terminated(b.cur_bb) {
            break;
        }
        match stmt {
            Stmt::Let {
                is_mut,
                is_ghost,
                name,
                ty,
                init,
                ..
            } => {
                if *is_ghost {
                    continue;
                }
                let init_core = unwrap_freeze(init);
                if let Some(t) = ty.as_deref() {
                    if let Some(frac) = extract_fixed_frac_ir(t, b.consts) {
                        b.fixed_locals.insert(name.clone(), frac);
                    }
                    if let Some((signed, bits)) = apsis_core::checker::parse_arb_int_type(&t.name) {
                        if bits < 64 {
                            b.arb_int_locals.insert(name.clone(), (signed, bits));
                        }
                    }
                    if let Some(cap) = extract_bvec_cap_ir(t, b.consts) {
                        b.bvec_caps.insert(name.clone(), cap);
                    }
                    // `[e0, ...]` literal coerced directly to `Simd[T, L]`
                    if let Some(sname) = resolve_sroa_type_name(t, b.scalar_structs, b.consts) {
                        if sname.starts_with("__Simd_") {
                            if let Expr::ArrayLit { elements, .. } = init_core {
                                if let Some(sfields) = b.scalar_structs.get(&sname).cloned() {
                                    b.struct_locals.insert(name.clone(), sname);
                                    for ((fname, fty), el) in sfields.iter().zip(elements.iter()) {
                                        let (ev, _) = lower_expr(b, el);
                                        b.alloc_slot(&format!("{name}__f_{fname}"), *fty, ev);
                                    }
                                    continue;
                                }
                            }
                        }
                    }
                }
                if let Some(frac) = infer_fixed_frac(b, init_core) {
                    b.fixed_locals.insert(name.clone(), frac);
                }
                if let Some(cap) = infer_bvec_cap_expr(b, init_core) {
                    b.bvec_caps.insert(name.clone(), cap);
                }
                // `Grid[T, Rows, Cols](fill_or_flat_array)` / `Matrix[T, Rows, Cols](...)`
                if let Expr::Call {
                    callee,
                    type_args,
                    args,
                    ..
                } = init_core
                {
                    if let Expr::Path { segments, .. } = callee.as_ref() {
                        if segments.len() == 1
                            && matches!(segments[0].as_str(), "Grid" | "Matrix")
                            && type_args.len() == 3
                        {
                            if let (Some(rows), Some(cols)) = (
                                eval_type_arg_i64_ir(&type_args[1], b.consts),
                                eval_type_arg_i64_ir(&type_args[2], b.consts),
                            ) {
                                let rows = rows.max(1) as usize;
                                let cols = cols.max(1) as usize;
                                let total = rows * cols;
                                let cap_v = b.const_int(total as i64);
                                let cidx = b.func.calls.len() as u32;
                                b.func.calls.push(CallExtra {
                                    callee: "arena_new".to_string(),
                                    args: vec![cap_v],
                                    inout_slots: Vec::new(),
                                });
                                let av = b.emit(OpCode::Call, IrType::I64, 0, cidx, 0);
                                b.alloc_slot(name, IrType::I64, av);
                                let &(slot, _) = b.locals.get(name).unwrap();
                                b.grid_dims.insert(name.clone(), (rows, cols));
                                b.array_arenas.insert(name.clone());
                                b.array_lens.insert(name.clone(), (total, IrType::I64));
                                match args.first().map(|a| &a.expr) {
                                    Some(Expr::ArrayLit { elements, .. }) => {
                                        for idx in 0..total {
                                            let ev = if let Some(el) = elements.get(idx) {
                                                lower_expr(b, el).0
                                            } else {
                                                b.const_int(0)
                                            };
                                            let (cur_a, _) = b.read_var(name);
                                            let pidx = b.func.calls.len() as u32;
                                            b.func.calls.push(CallExtra {
                                                callee: "arena_push".to_string(),
                                                args: vec![cur_a, ev],
                                                inout_slots: vec![(0, slot)],
                                            });
                                            let _ = b.emit(OpCode::Call, IrType::I64, 0, pidx, 0);
                                            let reloaded =
                                                b.emit(OpCode::Move, IrType::I64, 1, slot, 0);
                                            b.slot_values.insert(slot, reloaded);
                                        }
                                    }
                                    Some(fill_expr) => {
                                        let (fv, _) = lower_expr(b, fill_expr);
                                        for _ in 0..total {
                                            let (cur_a, _) = b.read_var(name);
                                            let pidx = b.func.calls.len() as u32;
                                            b.func.calls.push(CallExtra {
                                                callee: "arena_push".to_string(),
                                                args: vec![cur_a, fv],
                                                inout_slots: vec![(0, slot)],
                                            });
                                            let _ = b.emit(OpCode::Call, IrType::I64, 0, pidx, 0);
                                            let reloaded =
                                                b.emit(OpCode::Move, IrType::I64, 1, slot, 0);
                                            b.slot_values.insert(slot, reloaded);
                                        }
                                    }
                                    None => {
                                        let z = b.const_int(0);
                                        for _ in 0..total {
                                            let (cur_a, _) = b.read_var(name);
                                            let pidx = b.func.calls.len() as u32;
                                            b.func.calls.push(CallExtra {
                                                callee: "arena_push".to_string(),
                                                args: vec![cur_a, z],
                                                inout_slots: vec![(0, slot)],
                                            });
                                            let _ = b.emit(OpCode::Call, IrType::I64, 0, pidx, 0);
                                            let reloaded =
                                                b.emit(OpCode::Move, IrType::I64, 1, slot, 0);
                                            b.slot_values.insert(slot, reloaded);
                                        }
                                    }
                                }
                                continue;
                            }
                        }
                    }
                }
                // Nested 2D array literal `[[1, 2, 3], [4, 5, 6]]` flattened for portable 2D `mat[r, c]` indexing
                if let Expr::ArrayLit {
                    elements: outer_rows,
                    ..
                } = init_core
                {
                    if !outer_rows.is_empty()
                        && outer_rows
                            .iter()
                            .all(|r| matches!(r, Expr::ArrayLit { elements, .. } if !elements.is_empty()))
                    {
                        let rows = outer_rows.len();
                        let cols = match &outer_rows[0] {
                            Expr::ArrayLit { elements, .. } => elements.len(),
                            _ => 0,
                        };
                        let mut flat_exprs: Vec<&Expr> = Vec::with_capacity(rows * cols);
                        for r in outer_rows {
                            if let Expr::ArrayLit { elements, .. } = r {
                                flat_exprs.extend(elements.iter());
                            }
                        }
                        let elem_ty = if flat_exprs.iter().any(|e| is_float_expr(b, e)) {
                            IrType::F64
                        } else {
                            IrType::I64
                        };
                        b.nested_2d_arrays
                            .insert(name.clone(), (rows, cols, elem_ty));
                        if *is_mut && elem_ty == IrType::I64 {
                            let cap_v = b.const_int((rows * cols) as i64);
                            let cidx = b.func.calls.len() as u32;
                            b.func.calls.push(CallExtra {
                                callee: "arena_new".to_string(),
                                args: vec![cap_v],
                                inout_slots: Vec::new(),
                            });
                            let av = b.emit(OpCode::Call, IrType::I64, 0, cidx, 0);
                            b.alloc_slot(name, IrType::I64, av);
                            let &(slot, _) = b.locals.get(name).unwrap();
                            b.array_arenas.insert(name.clone());
                            b.array_lens
                                .insert(name.clone(), (rows * cols, IrType::I64));
                            for fe in flat_exprs {
                                let (ev, _) = lower_expr(b, fe);
                                let (cur_a, _) = b.read_var(name);
                                let pidx = b.func.calls.len() as u32;
                                b.func.calls.push(CallExtra {
                                    callee: "arena_push".to_string(),
                                    args: vec![cur_a, ev],
                                    inout_slots: vec![(0, slot)],
                                });
                                let _ = b.emit(OpCode::Call, IrType::I64, 0, pidx, 0);
                                let reloaded = b.emit(OpCode::Move, IrType::I64, 1, slot, 0);
                                b.slot_values.insert(slot, reloaded);
                            }
                            continue;
                        } else {
                            let vals: Vec<ValueId> =
                                flat_exprs.iter().map(|fe| lower_expr(b, fe).0).collect();
                            let aidx = b.func.arrays.len() as u32;
                            b.func.arrays.push(vals);
                            let flags = u32::from(elem_ty == IrType::F64);
                            let av = b.emit(OpCode::ArrayLit, IrType::Tensor, flags, aidx, 0);
                            b.alloc_slot(name, IrType::Tensor, av);
                            b.array_lens.insert(name.clone(), (rows * cols, elem_ty));
                            continue;
                        }
                    }
                }
                if let Expr::Path { segments, .. } = init_core {
                    if segments.len() == 1 && !std::ptr::eq(init_core, init.as_ref()) {
                        let src = &segments[0];
                        if b.array_arenas.contains(src) {
                            b.array_arenas.insert(name.clone());
                        }
                        if let Some(&len_info) = b.array_lens.get(src) {
                            b.array_lens.insert(name.clone(), len_info);
                        }
                        if let Some(lname) = b.local_layouts.get(src).cloned() {
                            b.local_layouts.insert(name.clone(), lname);
                        }
                        if let Some(tname) = b.local_type_names.get(src).cloned() {
                            b.local_type_names.insert(name.clone(), tname);
                        }
                    }
                }
                let ordered_array_elems: Option<Vec<Expr>> = match init_core {
                    Expr::ArrayLit { elements, .. } => Some(elements.clone()),
                    Expr::EnumArrayLit { entries, .. } => {
                        Some(order_enum_array_entries(b, entries))
                    }
                    _ => None,
                };
                // Mutable integer array literal `mut arr := [e0, e1, ...]` (or enum-indexed array) lowers to zero-heap
                // `arena_new(N)` + `arena_push` so `arr[i]` and `arr[i] = v` work natively on all targets!
                if *is_mut {
                    if let Expr::StringLit { value, .. } = init_core {
                        b.str_lits.insert(name.clone(), value.clone());
                        if !value.is_empty() && b.str_indexed_vars.contains(name) {
                            let bytes = value.as_bytes();
                            let cap_v = b.const_int(bytes.len() as i64);
                            let cidx = b.func.calls.len() as u32;
                            b.func.calls.push(CallExtra {
                                callee: "arena_new".to_string(),
                                args: vec![cap_v],
                                inout_slots: Vec::new(),
                            });
                            let av = b.emit(OpCode::Call, IrType::I64, 0, cidx, 0);
                            let buf_name = format!("__str_bytes_{name}");
                            b.alloc_slot(&buf_name, IrType::I64, av);
                            let &(slot, _) = b.locals.get(&buf_name).unwrap();
                            for &byte in bytes {
                                let bv = b.const_int(byte as i64);
                                let (cur_a, _) = b.read_var(&buf_name);
                                let pidx = b.func.calls.len() as u32;
                                b.func.calls.push(CallExtra {
                                    callee: "arena_push".to_string(),
                                    args: vec![cur_a, bv],
                                    inout_slots: vec![(0, slot)],
                                });
                                let _ = b.emit(OpCode::Call, IrType::I64, 0, pidx, 0);
                                let reloaded = b.emit(OpCode::Move, IrType::I64, 1, slot, 0);
                                b.slot_values.insert(slot, reloaded);
                            }
                        }
                    }
                    if let Some(elements) = &ordered_array_elems {
                        if !elements.is_empty() && elements.iter().all(|e| !is_float_expr(b, e)) {
                            let cap_v = b.const_int(elements.len() as i64);
                            let cidx = b.func.calls.len() as u32;
                            b.func.calls.push(CallExtra {
                                callee: "arena_new".to_string(),
                                args: vec![cap_v],
                                inout_slots: Vec::new(),
                            });
                            let av = b.emit(OpCode::Call, IrType::I64, 0, cidx, 0);
                            b.alloc_slot(name, IrType::I64, av);
                            let &(slot, _) = b.locals.get(name).unwrap();
                            b.array_arenas.insert(name.clone());
                            b.array_lens
                                .insert(name.clone(), (elements.len(), IrType::I64));
                            for el in elements {
                                let (ev, _) = lower_expr(b, el);
                                let (cur_a, _) = b.read_var(name);
                                let pidx = b.func.calls.len() as u32;
                                b.func.calls.push(CallExtra {
                                    callee: "arena_push".to_string(),
                                    args: vec![cur_a, ev],
                                    inout_slots: vec![(0, slot)],
                                });
                                let _ = b.emit(OpCode::Call, IrType::I64, 0, pidx, 0);
                                let reloaded = b.emit(OpCode::Move, IrType::I64, 1, slot, 0);
                                b.slot_values.insert(slot, reloaded);
                            }
                            continue;
                        }
                    }
                    if matches!(
                        init_core,
                        Expr::Binary {
                            op: BinOp::DotAdd | BinOp::DotSub | BinOp::DotMul | BinOp::DotDiv,
                            ..
                        }
                    ) {
                        if let Some((n, IrType::I64)) =
                            try_extract_array_broadcast_len(b, init_core)
                        {
                            let (vals, _) = eval_array_broadcast_lanes(b, init_core, n);
                            let cap_v = b.const_int(n as i64);
                            let cidx = b.func.calls.len() as u32;
                            b.func.calls.push(CallExtra {
                                callee: "arena_new".to_string(),
                                args: vec![cap_v],
                                inout_slots: Vec::new(),
                            });
                            let av = b.emit(OpCode::Call, IrType::I64, 0, cidx, 0);
                            b.alloc_slot(name, IrType::I64, av);
                            let &(slot, _) = b.locals.get(name).unwrap();
                            b.array_arenas.insert(name.clone());
                            b.array_lens.insert(name.clone(), (n, IrType::I64));
                            for ev in vals {
                                let (cur_a, _) = b.read_var(name);
                                let pidx = b.func.calls.len() as u32;
                                b.func.calls.push(CallExtra {
                                    callee: "arena_push".to_string(),
                                    args: vec![cur_a, ev],
                                    inout_slots: vec![(0, slot)],
                                });
                                let _ = b.emit(OpCode::Call, IrType::I64, 0, pidx, 0);
                                let reloaded = b.emit(OpCode::Move, IrType::I64, 1, slot, 0);
                                b.slot_values.insert(slot, reloaded);
                            }
                            continue;
                        }
                    }
                }
                if let Expr::StringLit { value, .. } = init_core {
                    b.str_lits.insert(name.clone(), value.clone());
                    if !value.is_empty() && b.str_indexed_vars.contains(name) {
                        let bytes = value.as_bytes();
                        let cap_v = b.const_int(bytes.len() as i64);
                        let cidx = b.func.calls.len() as u32;
                        b.func.calls.push(CallExtra {
                            callee: "arena_new".to_string(),
                            args: vec![cap_v],
                            inout_slots: Vec::new(),
                        });
                        let av = b.emit(OpCode::Call, IrType::I64, 0, cidx, 0);
                        let buf_name = format!("__str_bytes_{name}");
                        b.alloc_slot(&buf_name, IrType::I64, av);
                        let &(slot, _) = b.locals.get(&buf_name).unwrap();
                        for &byte in bytes {
                            let bv = b.const_int(byte as i64);
                            let (cur_a, _) = b.read_var(&buf_name);
                            let pidx = b.func.calls.len() as u32;
                            b.func.calls.push(CallExtra {
                                callee: "arena_push".to_string(),
                                args: vec![cur_a, bv],
                                inout_slots: vec![(0, slot)],
                            });
                            let _ = b.emit(OpCode::Call, IrType::I64, 0, pidx, 0);
                            let reloaded = b.emit(OpCode::Move, IrType::I64, 1, slot, 0);
                            b.slot_values.insert(slot, reloaded);
                        }
                    }
                }
                if let Some(elements) = &ordered_array_elems {
                    let elem_ty = if elements.iter().any(|e| is_float_expr(b, e)) {
                        IrType::F64
                    } else {
                        IrType::I64
                    };
                    b.array_lens.insert(name.clone(), (elements.len(), elem_ty));
                } else if matches!(
                    init_core,
                    Expr::Binary {
                        op: BinOp::DotAdd | BinOp::DotSub | BinOp::DotMul | BinOp::DotDiv,
                        ..
                    }
                ) {
                    if let Some((n, elem_ty)) = try_extract_array_broadcast_len(b, init_core) {
                        b.array_lens.insert(name.clone(), (n, elem_ty));
                    }
                }
                if let Expr::Tuple { elements, .. } = init_core {
                    let mut elem_tys = Vec::with_capacity(elements.len());
                    for (idx, el) in elements.iter().enumerate() {
                        let (ev, ety) = lower_expr(b, el);
                        b.alloc_slot(&format!("{name}__t_{idx}"), ety, ev);
                        elem_tys.push(ety);
                    }
                    b.tuple_locals.insert(name.clone(), elem_tys);
                    continue;
                }
                if let Expr::Path { segments, .. } = init_core {
                    if segments.len() == 1 {
                        if let Some(elem_tys) = b.tuple_locals.get(&segments[0]).cloned() {
                            for (idx, &ety) in elem_tys.iter().enumerate() {
                                let (ev, _) = b.read_var(&format!("{}__t_{idx}", segments[0]));
                                b.alloc_slot(&format!("{name}__t_{idx}"), ety, ev);
                            }
                            b.tuple_locals.insert(name.clone(), elem_tys);
                            continue;
                        }
                    }
                }
                if let Some(elem_tys) = infer_tuple_return_types(b, init_core) {
                    let mut dest_slots = Vec::with_capacity(elem_tys.len());
                    for (idx, &ety) in elem_tys.iter().enumerate() {
                        let init_v = if ety == IrType::F64 {
                            b.const_float(0.0)
                        } else {
                            b.const_int(0)
                        };
                        let slot_name = format!("{name}__t_{idx}");
                        b.alloc_slot(&slot_name, ety, init_v);
                        let &(slot, _) = b.locals.get(&slot_name).unwrap();
                        dest_slots.push((idx.to_string(), slot, ety));
                    }
                    if try_lower_expr_into_struct_slots(b, init_core, &dest_slots) {
                        b.tuple_locals.insert(name.clone(), elem_tys);
                        continue;
                    }
                }
                // Zero-overhead struct scalarization (SROA) for flat scalar structs (including `..base` spread)!
                if let Expr::StructInit {
                    path,
                    type_args,
                    fields,
                    base,
                    span,
                } = init_core
                {
                    let inferred_sname =
                        resolve_struct_init_sroa_name(b, path, type_args, base.as_deref());
                    if let Some(sname) = inferred_sname {
                        if let Some(sfields) = b.scalar_structs.get(&sname).cloned() {
                            let base_tmp = base.as_deref().and_then(|be| {
                                if let Expr::Path { segments, .. } = be {
                                    if segments.len() == 1
                                        && b.struct_locals.contains_key(&segments[0])
                                    {
                                        return Some(segments[0].clone());
                                    }
                                }
                                lower_expr_to_temp_struct(b, be)
                            });
                            let mut fvals = Vec::with_capacity(sfields.len());
                            for (fname, fty) in &sfields {
                                let fval = if let Some((_, fexpr)) =
                                    fields.iter().find(|(n, _)| n == fname)
                                {
                                    lower_expr(b, fexpr).0
                                } else if let Some(bvar) = &base_tmp {
                                    b.read_var(&format!("{bvar}__f_{fname}")).0
                                } else if let Some(be) = base.as_deref() {
                                    lower_expr(
                                        b,
                                        &Expr::FieldAccess {
                                            receiver: Box::new(be.clone()),
                                            field: fname.clone(),
                                            span: *span,
                                        },
                                    )
                                    .0
                                } else if *fty == IrType::F64 {
                                    b.const_float(0.0)
                                } else {
                                    b.const_int(0)
                                };
                                fvals.push((fname.clone(), *fty, fval));
                            }
                            b.struct_locals.insert(name.clone(), sname.clone());
                            for (fname, fty, fval) in fvals {
                                let slot_name = format!("{name}__f_{fname}");
                                if b.bitset_struct_fields
                                    .contains(&(sname.clone(), fname.clone()))
                                {
                                    b.bitset_locals.insert(slot_name.clone());
                                    b.bitset_locals.insert(format!("{name}.{fname}"));
                                }
                                b.alloc_slot(&slot_name, fty, fval);
                            }
                            continue;
                        }
                    }
                }
                if let Expr::Path { segments, .. } = init_core {
                    if segments.len() == 1 {
                        if let Some(sname) = b.struct_locals.get(&segments[0]).cloned() {
                            if let Some(sfields) = b.scalar_structs.get(&sname).cloned() {
                                let mut fvals = Vec::with_capacity(sfields.len());
                                for (fname, fty) in &sfields {
                                    let (fval, _) =
                                        b.read_var(&format!("{}__f_{fname}", segments[0]));
                                    fvals.push((fname.clone(), *fty, fval));
                                }
                                b.struct_locals.insert(name.clone(), sname.clone());
                                for (fname, fty, fval) in fvals {
                                    let slot_name = format!("{name}__f_{fname}");
                                    if b.bitset_struct_fields
                                        .contains(&(sname.clone(), fname.clone()))
                                    {
                                        b.bitset_locals.insert(slot_name.clone());
                                        b.bitset_locals.insert(format!("{name}.{fname}"));
                                    }
                                    b.alloc_slot(&slot_name, fty, fval);
                                }
                                continue;
                            }
                        }
                    }
                }
                if let Some(sname) = infer_struct_return_type(b, init_core) {
                    if let Some(sfields) = b.scalar_structs.get(&sname).cloned() {
                        b.struct_locals.insert(name.clone(), sname.clone());
                        let mut dest_slots = Vec::with_capacity(sfields.len());
                        for (fname, fty) in &sfields {
                            let z = b.default_val_for_ty(*fty);
                            let sname_slot = format!("{name}__f_{fname}");
                            if b.bitset_struct_fields
                                .contains(&(sname.clone(), fname.clone()))
                            {
                                b.bitset_locals.insert(sname_slot.clone());
                                b.bitset_locals.insert(format!("{name}.{fname}"));
                            }
                            b.alloc_slot(&sname_slot, *fty, z);
                            let &(slot, _) = b.locals.get(&sname_slot).unwrap();
                            dest_slots.push((fname.clone(), slot, *fty));
                        }
                        if try_lower_expr_into_struct_slots(b, init_core, &dest_slots) {
                            continue;
                        }
                    }
                }
                let is_bs = ty.as_deref().is_some_and(|t| {
                    t.name == "BitSet"
                        || (t.name == "typeof"
                            && matches!(t.args.first(), Some(TypeArg::Expr(pe)) if is_bitset_expr(b, pe)))
                }) || is_bitset_expr(b, init_core);
                if is_bs {
                    b.bitset_locals.insert(name.clone());
                }
                let (val, inferred_ty) = lower_expr(b, init_core);
                let final_ty = ty
                    .as_ref()
                    .filter(|t| t.name != "typeof")
                    .map(|t| lower_ast_type_with_layouts(t, b.layout_types))
                    .unwrap_or(inferred_ty);
                if let Some(lname) = infer_expr_layout(b, ty.as_deref(), init) {
                    b.local_layouts.insert(name.clone(), lname);
                }
                if let Some(t) = ty.as_deref() {
                    if t.name != "typeof" {
                        b.local_type_names.insert(name.clone(), t.name.clone());
                    }
                } else if let Expr::Call { callee, .. } = init.as_ref() {
                    if let Expr::Path { segments, .. } = callee.as_ref() {
                        if segments.len() == 1 && b.distinct_types.contains_key(&segments[0]) {
                            b.local_type_names.insert(name.clone(), segments[0].clone());
                        }
                    }
                }
                b.alloc_slot(name, final_ty, val);
            }
            Stmt::ArrayLet { names, init, .. } => {
                let init_core = unwrap_freeze(init);
                match init_core {
                    Expr::ArrayLit { elements, .. } => {
                        for (idx, el) in elements.iter().enumerate() {
                            let (ev, ety) = lower_expr(b, el);
                            if let Some(name) = names.get(idx) {
                                if name != "_" {
                                    b.alloc_slot(name, ety, ev);
                                }
                            }
                        }
                    }
                    Expr::EnumArrayLit { entries, .. } => {
                        let elements = order_enum_array_entries(b, entries);
                        for (idx, el) in elements.iter().enumerate() {
                            let (ev, ety) = lower_expr(b, el);
                            if let Some(name) = names.get(idx) {
                                if name != "_" {
                                    b.alloc_slot(name, ety, ev);
                                }
                            }
                        }
                    }
                    Expr::Binary {
                        op: BinOp::DotAdd | BinOp::DotSub | BinOp::DotMul | BinOp::DotDiv,
                        ..
                    } if try_extract_array_broadcast_len(b, init_core).is_some() => {
                        let (n, _) = try_extract_array_broadcast_len(b, init_core).unwrap();
                        let (vals, ety) = eval_array_broadcast_lanes(b, init_core, n);
                        for (idx, name) in names.iter().enumerate() {
                            if name != "_" {
                                if let Some(&ev) = vals.get(idx) {
                                    b.alloc_slot(name, ety, ev);
                                }
                            }
                        }
                    }
                    Expr::Path { segments, .. } if segments.len() == 1 => {
                        let arr_name = &segments[0];
                        let is_arena = b.array_arenas.contains(arr_name);
                        let (_, ety) = b
                            .array_lens
                            .get(arr_name)
                            .copied()
                            .unwrap_or((names.len(), IrType::I64));
                        let (av, _) = b.read_var(arr_name);
                        for (idx, name) in names.iter().enumerate() {
                            if name == "_" {
                                continue;
                            }
                            let iv = b.const_int(idx as i64);
                            let ev = if is_arena {
                                let gidx = b.func.calls.len() as u32;
                                b.func.calls.push(CallExtra {
                                    callee: "arena_get".to_string(),
                                    args: vec![av, iv],
                                    inout_slots: Vec::new(),
                                });
                                b.emit(OpCode::Call, IrType::I64, 0, gidx, 0)
                            } else {
                                b.emit(OpCode::ArrayGet, ety, 0, av, iv)
                            };
                            b.alloc_slot(name, ety, ev);
                        }
                    }
                    _ => {
                        let (av, rty) = lower_expr(b, init_core);
                        let ety = if rty == IrType::Record
                            || (b.func.ops[av as usize].opcode == OpCode::ArrayLit
                                && b.func.ops[av as usize].flags == 1)
                        {
                            IrType::F64
                        } else {
                            IrType::I64
                        };
                        for (idx, name) in names.iter().enumerate() {
                            if name == "_" {
                                continue;
                            }
                            let iv = b.const_int(idx as i64);
                            let ev = b.emit(OpCode::ArrayGet, ety, 0, av, iv);
                            b.alloc_slot(name, ety, ev);
                        }
                    }
                }
            }
            Stmt::BitLet { segments, init, .. } => {
                let (word_v, _) = lower_expr(b, init);
                let mut rem_shift: u32 = segments.iter().map(|(_, w, _)| *w).sum();
                for (bname, width, _) in segments {
                    rem_shift -= *width;
                    if bname == "_" {
                        continue;
                    }
                    let extracted = extract_bit_seg(b, word_v, rem_shift, *width);
                    b.alloc_slot(bname, IrType::I64, extracted);
                }
            }
            Stmt::Calc { .. } => {
                // 100% zero-op ghost equational/inequality proof chain erased after SMT verification!
            }
            Stmt::TupleLet { names, init, .. } => match init.as_ref() {
                Expr::Tuple { elements, .. } => {
                    for (idx, (name, el)) in names.iter().zip(elements.iter()).enumerate() {
                        let (ev, ety) = lower_expr(b, el);
                        let _ = idx;
                        if name != "_" {
                            b.alloc_slot(name, ety, ev);
                        }
                    }
                }
                Expr::Path { segments, .. } if segments.len() == 1 => {
                    if let Some(elem_tys) = b.tuple_locals.get(&segments[0]).cloned() {
                        for (idx, name) in names.iter().enumerate() {
                            if name == "_" {
                                continue;
                            }
                            if let Some(&ety) = elem_tys.get(idx) {
                                let (ev, _) = b.read_var(&format!("{}__t_{idx}", segments[0]));
                                b.alloc_slot(name, ety, ev);
                            }
                        }
                    }
                }
                _ => {
                    if let Some(elem_tys) = infer_tuple_return_types(b, init) {
                        let mut dest_slots = Vec::with_capacity(elem_tys.len());
                        for (idx, &ety) in elem_tys.iter().enumerate() {
                            let init_v = if ety == IrType::F64 {
                                b.const_float(0.0)
                            } else {
                                b.const_int(0)
                            };
                            let bind_name = names
                                .get(idx)
                                .filter(|n| n.as_str() != "_")
                                .cloned()
                                .unwrap_or_else(|| {
                                    format!("__tuple_discard_{}_{idx}", b.func.num_locals)
                                });
                            b.alloc_slot(&bind_name, ety, init_v);
                            let &(slot, _) = b.locals.get(&bind_name).unwrap();
                            dest_slots.push((idx.to_string(), slot, ety));
                        }
                        let _ = try_lower_expr_into_struct_slots(b, init, &dest_slots);
                    }
                }
            },
            Stmt::Assign {
                target, op, value, ..
            } => {
                // Whole-struct SROA reassignment (`p = .{ x: 3, y: 4 }`, `p = q`, `p = make_vec(...)`)
                if *op == AssignOp::Assign {
                    if let Some(sname) = b.struct_locals.get(target).cloned() {
                        if let Some(sfields) = b.scalar_structs.get(&sname).cloned() {
                            if let Expr::Path { segments, .. } = value.as_ref() {
                                if segments.len() == 1 && b.struct_locals.contains_key(&segments[0])
                                {
                                    let mut vals = Vec::with_capacity(sfields.len());
                                    for (fname, _) in &sfields {
                                        vals.push(
                                            b.read_var(&format!("{}__f_{fname}", segments[0])).0,
                                        );
                                    }
                                    for ((fname, fty), fv) in sfields.iter().zip(vals) {
                                        let slot_name = format!("{target}__f_{fname}");
                                        if let Some(&(slot, _)) = b.locals.get(&slot_name) {
                                            b.emit(OpCode::Move, *fty, 0, slot, fv);
                                            b.slot_values.insert(slot, fv);
                                        }
                                    }
                                    continue;
                                }
                            }
                            let mut dest_slots = Vec::with_capacity(sfields.len());
                            for (fname, fty) in &sfields {
                                if let Some(&(slot, _)) =
                                    b.locals.get(&format!("{target}__f_{fname}"))
                                {
                                    dest_slots.push((fname.clone(), slot, *fty));
                                }
                            }
                            if dest_slots.len() == sfields.len()
                                && try_lower_expr_into_struct_slots(b, value, &dest_slots)
                            {
                                for (_, slot, fty) in dest_slots {
                                    let reloaded = b.emit(OpCode::Move, fty, 1, slot, 0);
                                    b.slot_values.insert(slot, reloaded);
                                }
                                continue;
                            }
                        }
                    }
                }
                let (rhs, _) = lower_expr(b, value);
                let resolved_target = if let Some((root, field)) = target.split_once('.') {
                    if b.struct_locals.contains_key(root) {
                        format!("{root}__f_{field}")
                    } else {
                        target.clone()
                    }
                } else {
                    target.clone()
                };
                if let Some(&(slot, ty)) = b.locals.get(&resolved_target) {
                    let cur = b.slot_values.get(&slot).copied().unwrap_or(rhs);
                    let is_bs = b.bitset_locals.contains(&resolved_target)
                        || b.bitset_locals.contains(target);
                    let fixed_frac = b.fixed_locals.get(&resolved_target).copied();
                    let next = match op {
                        AssignOp::Assign => rhs,
                        AssignOp::AddAssign if is_bs => b.emit(OpCode::BitOr, ty, 0, cur, rhs),
                        AssignOp::SubAssign if is_bs => {
                            let neg1 = b.const_int(-1);
                            let inv = b.emit(OpCode::BitXor, ty, 0, rhs, neg1);
                            b.emit(OpCode::BitAnd, ty, 0, cur, inv)
                        }
                        AssignOp::MulAssign if fixed_frac.is_some() => {
                            let prod = b.emit(OpCode::Mul, IrType::I64, 0, cur, rhs);
                            emit_arith_shr_i64(b, prod, fixed_frac.unwrap())
                        }
                        AssignOp::DivAssign if fixed_frac.is_some() => {
                            let sh = b.const_int(i64::from(fixed_frac.unwrap()));
                            let scaled = b.emit(OpCode::Shl, IrType::I64, 0, cur, sh);
                            b.emit(OpCode::Div, IrType::I64, 0, scaled, rhs)
                        }
                        AssignOp::AddAssign => b.emit(OpCode::Add, ty, 0, cur, rhs),
                        AssignOp::SubAssign => b.emit(OpCode::Sub, ty, 0, cur, rhs),
                        AssignOp::MulAssign => b.emit(OpCode::Mul, ty, 0, cur, rhs),
                        AssignOp::DivAssign => b.emit(OpCode::Div, ty, 0, cur, rhs),
                        AssignOp::BitAndAssign => b.emit(OpCode::BitAnd, ty, 0, cur, rhs),
                        AssignOp::BitOrAssign => b.emit(OpCode::BitOr, ty, 0, cur, rhs),
                        AssignOp::BitXorAssign => b.emit(OpCode::BitXor, ty, 0, cur, rhs),
                        AssignOp::ShlAssign => b.emit(OpCode::Shl, ty, 0, cur, rhs),
                        AssignOp::ShrAssign => b.emit(OpCode::Shr, ty, 0, cur, rhs),
                    };
                    b.emit(OpCode::Move, ty, 0, slot, next);
                    b.slot_values.insert(slot, next);
                }
            }
            Stmt::IndexAssign {
                target,
                index,
                op,
                value,
                ..
            } => {
                let (iv, _) = lower_expr(b, index);
                let (rhs, _) = lower_expr(b, value);
                let buf_var = if b.struct_locals.get(target).map(String::as_str)
                    == Some("__BoundedVec_i64")
                {
                    format!("{target}__f_buf")
                } else {
                    target.clone()
                };
                if let Some(&(slot, _)) = b.locals.get(&buf_var) {
                    let next_val = if *op == AssignOp::Assign {
                        rhs
                    } else {
                        let (cur_a, _) = b.read_var(&buf_var);
                        let gidx = b.func.calls.len() as u32;
                        b.func.calls.push(CallExtra {
                            callee: "arena_get".to_string(),
                            args: vec![cur_a, iv],
                            inout_slots: Vec::new(),
                        });
                        let cur = b.emit(OpCode::Call, IrType::I64, 0, gidx, 0);
                        emit_compound_assign_i64(b, *op, cur, rhs)
                    };
                    let (cur_a, _) = b.read_var(&buf_var);
                    let sidx = b.func.calls.len() as u32;
                    b.func.calls.push(CallExtra {
                        callee: "arena_set".to_string(),
                        args: vec![cur_a, iv, next_val],
                        inout_slots: vec![(0, slot)],
                    });
                    let _ = b.emit(OpCode::Call, IrType::Void, 0, sidx, 0);
                    let reloaded = b.emit(OpCode::Move, IrType::I64, 1, slot, 0);
                    b.slot_values.insert(slot, reloaded);
                }
            }
            Stmt::MultiIndexAssign {
                target,
                indices,
                op,
                value,
                ..
            } => {
                if indices.len() == 2 {
                    let (rv_i, _) = lower_expr(b, &indices[0]);
                    let (cv_i, _) = lower_expr(b, &indices[1]);
                    let (rhs, _) = lower_expr(b, value);
                    let cols = b
                        .grid_dims
                        .get(target)
                        .map(|&(_, c)| c)
                        .or_else(|| b.nested_2d_arrays.get(target).map(|&(_, c, _)| c))
                        .unwrap_or(1);
                    let cols_v = b.const_int(cols as i64);
                    let row_off = b.emit(OpCode::Mul, IrType::I64, 0, rv_i, cols_v);
                    let flat_iv = b.emit(OpCode::Add, IrType::I64, 0, row_off, cv_i);
                    if let Some(&(slot, _)) = b.locals.get(target) {
                        let next_val = if *op == AssignOp::Assign {
                            rhs
                        } else {
                            let (cur_a, _) = b.read_var(target);
                            let gidx = b.func.calls.len() as u32;
                            b.func.calls.push(CallExtra {
                                callee: "arena_get".to_string(),
                                args: vec![cur_a, flat_iv],
                                inout_slots: Vec::new(),
                            });
                            let cur = b.emit(OpCode::Call, IrType::I64, 0, gidx, 0);
                            emit_compound_assign_i64(b, *op, cur, rhs)
                        };
                        let (cur_a, _) = b.read_var(target);
                        let sidx = b.func.calls.len() as u32;
                        b.func.calls.push(CallExtra {
                            callee: "arena_set".to_string(),
                            args: vec![cur_a, flat_iv, next_val],
                            inout_slots: vec![(0, slot)],
                        });
                        let _ = b.emit(OpCode::Call, IrType::Void, 0, sidx, 0);
                        let reloaded = b.emit(OpCode::Move, IrType::I64, 1, slot, 0);
                        b.slot_values.insert(slot, reloaded);
                    }
                }
            }
            Stmt::DynamicFieldAssign { value, .. } => {
                let _ = lower_expr(b, value);
            }
            Stmt::ForRange {
                attrs,
                label,
                var,
                start,
                end,
                inclusive,
                body,
                ..
            } => {
                let (has_simd, unroll_n) = parse_loop_unroll_attrs(attrs);
                let can_unroll = !stmts_have_loop_jump(body);
                if can_unroll {
                    if let (Some(lo), Some(hi)) =
                        (eval_const_i64_ir(b, start), eval_const_i64_ir(b, end))
                    {
                        let trips =
                            (if *inclusive { hi - lo + 1 } else { hi - lo }).max(0) as usize;
                        if trips <= 32
                            && (unroll_n == Some(trips) || (unroll_n.is_none() && has_simd))
                        {
                            let saved_var = b.locals.get(var).copied();
                            let init_v = b.const_int(lo);
                            let vslot = b.alloc_slot(var, IrType::I64, init_v);
                            for k in 0..trips {
                                let kv = b.const_int(lo + (k as i64));
                                b.emit(OpCode::Move, IrType::I64, 0, vslot, kv);
                                b.slot_values.insert(vslot, kv);
                                lower_stmts(b, body);
                                if b.is_terminated(b.cur_bb) {
                                    break;
                                }
                            }
                            if let Some(prev) = saved_var {
                                b.locals.insert(var.clone(), prev);
                            } else {
                                b.locals.remove(var);
                            }
                            continue;
                        }
                        if let Some(uf) = unroll_n {
                            if uf > 1 && uf <= 32 && trips.is_multiple_of(uf) {
                                let (sv, _) = lower_expr(b, start);
                                let (ev, _) = lower_expr(b, end);
                                let saved_var = b.locals.get(var).copied();
                                let vslot = b.alloc_slot(var, IrType::I64, sv);
                                let end_slot_name = format!("__for_end_{}", b.func.num_locals);
                                b.alloc_slot(&end_slot_name, IrType::I64, ev);

                                let header_bb = b.new_block("for_unroll_hdr");
                                let body_bb = b.new_block("for_unroll_body");
                                let step_bb = b.new_block("for_unroll_step");
                                let exit_bb = b.new_block("for_unroll_exit");
                                b.emit(OpCode::Jump, IrType::Void, 0, header_bb, 0);

                                b.cur_bb = header_bb;
                                reload_slots(b);
                                let (cur_i, _) = b.read_var(var);
                                let (cur_end, _) = b.read_var(&end_slot_name);
                                let cmp_op = if *inclusive { OpCode::LtEq } else { OpCode::Lt };
                                let cond = b.emit(cmp_op, IrType::Bool, 0, cur_i, cur_end);
                                let br_idx = b.func.branches.len() as u32;
                                b.func.branches.push(BranchExtra {
                                    cond,
                                    then_bb: body_bb,
                                    else_bb: exit_bb,
                                });
                                b.emit(OpCode::BranchIf, IrType::Void, 0, br_idx, 0);

                                b.cur_bb = body_bb;
                                let (base_i, _) = b.read_var(var);
                                for k in 0..uf {
                                    let lane_i = if k == 0 {
                                        base_i
                                    } else {
                                        let off = b.const_int(k as i64);
                                        b.emit(OpCode::Add, IrType::I64, 0, base_i, off)
                                    };
                                    b.emit(OpCode::Move, IrType::I64, 0, vslot, lane_i);
                                    b.slot_values.insert(vslot, lane_i);
                                    lower_stmts(b, body);
                                    if b.is_terminated(b.cur_bb) {
                                        break;
                                    }
                                }
                                if !b.is_terminated(b.cur_bb) {
                                    b.emit(OpCode::Move, IrType::I64, 0, vslot, base_i);
                                    b.slot_values.insert(vslot, base_i);
                                    b.emit(OpCode::Jump, IrType::Void, 0, step_bb, 0);
                                }

                                b.cur_bb = step_bb;
                                reload_slots(b);
                                let (ci, _) = b.read_var(var);
                                let step_v = b.const_int(uf as i64);
                                let next_i = b.emit(OpCode::Add, IrType::I64, 0, ci, step_v);
                                b.emit(OpCode::Move, IrType::I64, 0, vslot, next_i);
                                b.slot_values.insert(vslot, next_i);
                                b.emit(OpCode::Jump, IrType::Void, 0, header_bb, 0);

                                b.cur_bb = exit_bb;
                                if let Some(prev) = saved_var {
                                    b.locals.insert(var.clone(), prev);
                                } else {
                                    b.locals.remove(var);
                                }
                                b.locals.remove(&end_slot_name);
                                reload_slots(b);
                                continue;
                            }
                        }
                    }
                }
                let (sv, _) = lower_expr(b, start);
                let (ev, _) = lower_expr(b, end);
                let saved_var = b.locals.get(var).copied();
                b.alloc_slot(var, IrType::I64, sv);
                let end_slot_name = format!("__for_end_{}", b.func.num_locals);
                b.alloc_slot(&end_slot_name, IrType::I64, ev);

                let header_bb = b.new_block("for_header");
                let body_bb = b.new_block("for_body");
                let step_bb = b.new_block("for_step");
                let exit_bb = b.new_block("for_exit");
                b.emit(OpCode::Jump, IrType::Void, 0, header_bb, 0);

                b.cur_bb = header_bb;
                reload_slots(b);
                let (cur_i, _) = b.read_var(var);
                let (cur_end, _) = b.read_var(&end_slot_name);
                let cmp_op = if *inclusive { OpCode::LtEq } else { OpCode::Lt };
                let cond = b.emit(cmp_op, IrType::Bool, 0, cur_i, cur_end);
                let br_idx = b.func.branches.len() as u32;
                b.func.branches.push(BranchExtra {
                    cond,
                    then_bb: body_bb,
                    else_bb: exit_bb,
                });
                b.emit(OpCode::BranchIf, IrType::Void, 0, br_idx, 0);

                b.cur_bb = body_bb;
                let loop_defer_base = b.defer_stack.len();
                b.loop_stack
                    .push((label.clone(), step_bb, exit_bb, loop_defer_base));
                lower_stmts(b, body);
                b.loop_stack.pop();
                if !b.is_terminated(b.cur_bb) {
                    b.emit(OpCode::Jump, IrType::Void, 0, step_bb, 0);
                }

                b.cur_bb = step_bb;
                reload_slots(b);
                let (ci, _) = b.read_var(var);
                let one = b.const_int(1);
                let next_i = b.emit(OpCode::Add, IrType::I64, 0, ci, one);
                if let Some(&(slot, _)) = b.locals.get(var) {
                    b.emit(OpCode::Move, IrType::I64, 0, slot, next_i);
                    b.slot_values.insert(slot, next_i);
                }
                b.emit(OpCode::Jump, IrType::Void, 0, header_bb, 0);

                b.cur_bb = exit_bb;
                if let Some(prev) = saved_var {
                    b.locals.insert(var.clone(), prev);
                } else {
                    b.locals.remove(var);
                }
                b.locals.remove(&end_slot_name);
                reload_slots(b);
            }
            Stmt::ForIn {
                label,
                var,
                iter,
                body,
                ..
            } => {
                let iter_core = unwrap_freeze(iter);
                let (is_arena, arr_v, off_v, len_v, elem_ty) =
                    if let Expr::Path { segments, .. } = iter_core {
                        if segments.len() == 1
                            && matches!(
                                b.struct_locals.get(&segments[0]).map(String::as_str),
                                Some("__Slice_i64" | "__Slice_f64")
                            )
                        {
                            let ety = if b.struct_locals.get(&segments[0]).map(String::as_str)
                                == Some("__Slice_f64")
                            {
                                IrType::F64
                            } else {
                                IrType::I64
                            };
                            let (bv, _) = b.read_var(&format!("{}__f_base", segments[0]));
                            let (ov, _) = b.read_var(&format!("{}__f_off", segments[0]));
                            let (lv, _) = b.read_var(&format!("{}__f_len", segments[0]));
                            (false, bv, ov, lv, ety)
                        } else if segments.len() == 1
                            && b.struct_locals.get(&segments[0]).map(String::as_str)
                                == Some("__BoundedVec_i64")
                        {
                            let (bv, _) = b.read_var(&format!("{}__f_buf", segments[0]));
                            let (lv, _) = b.read_var(&format!("{}__f_len", segments[0]));
                            (true, bv, b.const_int(0), lv, IrType::I64)
                        } else if segments.len() == 1 && b.array_arenas.contains(&segments[0]) {
                            let (av, _) = b.read_var(&segments[0]);
                            let lv = if let Some(&(n, _)) = b.array_lens.get(&segments[0]) {
                                b.const_int(n as i64)
                            } else {
                                let lidx = b.func.calls.len() as u32;
                                b.func.calls.push(CallExtra {
                                    callee: "arena_len".to_string(),
                                    args: vec![av],
                                    inout_slots: Vec::new(),
                                });
                                b.emit(OpCode::Call, IrType::I64, 0, lidx, 0)
                            };
                            (true, av, b.const_int(0), lv, IrType::I64)
                        } else if segments.len() == 1 {
                            let (av, _) = lower_expr(b, iter_core);
                            let (n, ety) = b
                                .array_lens
                                .get(&segments[0])
                                .copied()
                                .unwrap_or((0, IrType::I64));
                            (false, av, b.const_int(0), b.const_int(n as i64), ety)
                        } else {
                            let (av, _) = lower_expr(b, iter_core);
                            (false, av, b.const_int(0), b.const_int(0), IrType::I64)
                        }
                    } else if matches!(iter_core, Expr::Slice { .. }) {
                        if let Some(tmp_s) = lower_expr_to_temp_struct(b, iter_core) {
                            let ety = if b.struct_locals.get(&tmp_s).map(String::as_str)
                                == Some("__Slice_f64")
                            {
                                IrType::F64
                            } else {
                                IrType::I64
                            };
                            let (bv, _) = b.read_var(&format!("{tmp_s}__f_base"));
                            let (ov, _) = b.read_var(&format!("{tmp_s}__f_off"));
                            let (lv, _) = b.read_var(&format!("{tmp_s}__f_len"));
                            (false, bv, ov, lv, ety)
                        } else {
                            (
                                false,
                                b.const_int(0),
                                b.const_int(0),
                                b.const_int(0),
                                IrType::I64,
                            )
                        }
                    } else if let Expr::ArrayLit { elements, .. } = iter_core {
                        let ety = if elements.iter().any(|e| is_float_expr(b, e)) {
                            IrType::F64
                        } else {
                            IrType::I64
                        };
                        let n = elements.len();
                        let (av, _) = lower_expr(b, iter_core);
                        (false, av, b.const_int(0), b.const_int(n as i64), ety)
                    } else if let Expr::EnumArrayLit { entries, .. } = iter_core {
                        let ety = if entries.iter().any(|(_, e, _)| is_float_expr(b, e)) {
                            IrType::F64
                        } else {
                            IrType::I64
                        };
                        let n = entries.len();
                        let (av, _) = lower_expr(b, iter_core);
                        (false, av, b.const_int(0), b.const_int(n as i64), ety)
                    } else if let Some((n, ety)) = try_extract_array_broadcast_len(b, iter_core) {
                        let (av, _) = lower_expr(b, iter_core);
                        (false, av, b.const_int(0), b.const_int(n as i64), ety)
                    } else {
                        let (av, _) = lower_expr(b, iter_core);
                        (false, av, b.const_int(0), b.const_int(0), IrType::I64)
                    };

                let idx_name = format!("__for_in_idx_{}", b.func.num_locals);
                let arr_name = format!("__for_in_arr_{}", b.func.num_locals + 1);
                let off_name = format!("__for_in_off_{}", b.func.num_locals + 2);
                let len_name = format!("__for_in_len_{}", b.func.num_locals + 3);
                let zero = b.const_int(0);
                b.alloc_slot(&idx_name, IrType::I64, zero);
                b.alloc_slot(
                    &arr_name,
                    if is_arena {
                        IrType::I64
                    } else {
                        IrType::Tensor
                    },
                    arr_v,
                );
                b.alloc_slot(&off_name, IrType::I64, off_v);
                b.alloc_slot(&len_name, IrType::I64, len_v);

                let saved_var = b.locals.get(var).copied();
                let init_elem = if elem_ty == IrType::F64 {
                    b.const_float(0.0)
                } else {
                    b.const_int(0)
                };
                b.alloc_slot(var, elem_ty, init_elem);

                let header_bb = b.new_block("for_in_header");
                let body_bb = b.new_block("for_in_body");
                let step_bb = b.new_block("for_in_step");
                let exit_bb = b.new_block("for_in_exit");
                b.emit(OpCode::Jump, IrType::Void, 0, header_bb, 0);

                b.cur_bb = header_bb;
                reload_slots(b);
                let (cur_i, _) = b.read_var(&idx_name);
                let (cur_len, _) = b.read_var(&len_name);
                let cond = b.emit(OpCode::Lt, IrType::Bool, 0, cur_i, cur_len);
                let br_idx = b.func.branches.len() as u32;
                b.func.branches.push(BranchExtra {
                    cond,
                    then_bb: body_bb,
                    else_bb: exit_bb,
                });
                b.emit(OpCode::BranchIf, IrType::Void, 0, br_idx, 0);

                b.cur_bb = body_bb;
                let (cur_arr, _) = b.read_var(&arr_name);
                let (cur_off, _) = b.read_var(&off_name);
                let (cur_idx, _) = b.read_var(&idx_name);
                let eff_idx = b.emit(OpCode::Add, IrType::I64, 0, cur_off, cur_idx);
                let elem_v = if is_arena {
                    let gidx = b.func.calls.len() as u32;
                    b.func.calls.push(CallExtra {
                        callee: "arena_get".to_string(),
                        args: vec![cur_arr, eff_idx],
                        inout_slots: Vec::new(),
                    });
                    b.emit(OpCode::Call, IrType::I64, 0, gidx, 0)
                } else {
                    b.emit(OpCode::ArrayGet, elem_ty, 0, cur_arr, eff_idx)
                };
                if let Some(&(vslot, _)) = b.locals.get(var) {
                    b.emit(OpCode::Move, elem_ty, 0, vslot, elem_v);
                    b.slot_values.insert(vslot, elem_v);
                }

                let loop_defer_base = b.defer_stack.len();
                b.loop_stack
                    .push((label.clone(), step_bb, exit_bb, loop_defer_base));
                lower_stmts(b, body);
                b.loop_stack.pop();
                if !b.is_terminated(b.cur_bb) {
                    b.emit(OpCode::Jump, IrType::Void, 0, step_bb, 0);
                }

                b.cur_bb = step_bb;
                reload_slots(b);
                let (ci, _) = b.read_var(&idx_name);
                let one = b.const_int(1);
                let next_i = b.emit(OpCode::Add, IrType::I64, 0, ci, one);
                if let Some(&(islot, _)) = b.locals.get(&idx_name) {
                    b.emit(OpCode::Move, IrType::I64, 0, islot, next_i);
                    b.slot_values.insert(islot, next_i);
                }
                b.emit(OpCode::Jump, IrType::Void, 0, header_bb, 0);

                b.cur_bb = exit_bb;
                if let Some(prev) = saved_var {
                    b.locals.insert(var.clone(), prev);
                } else {
                    b.locals.remove(var);
                }
                b.locals.remove(&idx_name);
                b.locals.remove(&arr_name);
                b.locals.remove(&off_name);
                b.locals.remove(&len_name);
                reload_slots(b);
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
                ..
            } => {
                let merge_bb = b.new_block("merge");
                let mut cur_cond: &Expr = cond;
                let mut cur_then: &[Stmt] = then_body;
                let mut cur_else: &[Stmt] = else_body;
                loop {
                    let (cval, _) = lower_expr(b, cur_cond);
                    let then_bb = b.new_block("then");
                    let else_bb = b.new_block("else");
                    let br_idx = b.func.branches.len() as u32;
                    b.func.branches.push(BranchExtra {
                        cond: cval,
                        then_bb,
                        else_bb,
                    });
                    b.emit(OpCode::BranchIf, IrType::Void, 0, br_idx, 0);

                    let pre_slots = b.slot_values.clone();

                    b.cur_bb = then_bb;
                    lower_stmts(b, cur_then);
                    if !b.is_terminated(b.cur_bb) {
                        b.emit(OpCode::Jump, IrType::Void, 0, merge_bb, 0);
                    }

                    b.slot_values = pre_slots;
                    b.cur_bb = else_bb;
                    if cur_else.len() == 1 {
                        if let Stmt::If {
                            cond: ec,
                            then_body: et,
                            else_body: ee,
                            ..
                        } = &cur_else[0]
                        {
                            cur_cond = ec;
                            cur_then = et;
                            cur_else = ee;
                            continue;
                        }
                    }
                    lower_stmts(b, cur_else);
                    if !b.is_terminated(b.cur_bb) {
                        b.emit(OpCode::Jump, IrType::Void, 0, merge_bb, 0);
                    }
                    break;
                }

                b.cur_bb = merge_bb;
                reload_slots(b);
            }
            Stmt::Guard {
                cond, else_body, ..
            } => {
                let (cval, _) = lower_expr(b, cond);
                let else_bb = b.new_block("guard_else");
                let cont_bb = b.new_block("guard_cont");
                let br_idx = b.func.branches.len() as u32;
                b.func.branches.push(BranchExtra {
                    cond: cval,
                    then_bb: cont_bb,
                    else_bb,
                });
                b.emit(OpCode::BranchIf, IrType::Void, 0, br_idx, 0);

                b.cur_bb = else_bb;
                lower_stmts(b, else_body);
                if !b.is_terminated(b.cur_bb) {
                    b.emit(OpCode::Jump, IrType::Void, 0, cont_bb, 0);
                }

                b.cur_bb = cont_bb;
                reload_slots(b);
            }
            Stmt::While {
                label, cond, body, ..
            } => {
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
                let loop_defer_base = b.defer_stack.len();
                b.loop_stack
                    .push((label.clone(), header_bb, exit_bb, loop_defer_base));
                lower_stmts(b, body);
                b.loop_stack.pop();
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

                    if let Some(cond) = emit_pattern_cond(b, &arm.pattern, scrut_v) {
                        let br_idx = b.func.branches.len() as u32;
                        b.func.branches.push(BranchExtra {
                            cond,
                            then_bb: arm_bb,
                            else_bb: next_bb,
                        });
                        b.emit(OpCode::BranchIf, IrType::Void, 0, br_idx, 0);
                    } else {
                        b.emit(OpCode::Jump, IrType::Void, 0, arm_bb, 0);
                    }

                    let saved_locals = b.locals.clone();
                    let saved_slots = b.slot_values.clone();
                    b.cur_bb = arm_bb;

                    match &arm.pattern {
                        Pattern::Ident(bind_name, _) => {
                            b.alloc_slot(bind_name, scrut_ty, scrut_v);
                        }
                        Pattern::Variant { path, bindings, .. } => {
                            let tag_name = path.join(".");
                            if matches!(tag_name.as_str(), "Ok" | "Err" | "Some") {
                                if let Some(bind_name) = bindings.first() {
                                    let payload = unpack_tagged_signed(b, scrut_v);
                                    b.alloc_slot(bind_name, IrType::I64, payload);
                                }
                            } else if let Some(&(_, has_payload)) =
                                b.tagged_enum_variants.get(&tag_name)
                            {
                                if has_payload {
                                    if let Some(bind_name) = bindings.first() {
                                        let payload = unpack_enum_payload_signed(b, scrut_v);
                                        b.alloc_slot(bind_name, IrType::I64, payload);
                                    }
                                }
                            } else if tag_name != "None"
                                && !b.unit_enum_tags.contains_key(&tag_name)
                            {
                                for field_name in bindings {
                                    let fidx = b.intern_str(field_name);
                                    let fv =
                                        b.emit(OpCode::FieldGet, IrType::F64, 0, scrut_v, fidx);
                                    b.alloc_slot(field_name, IrType::F64, fv);
                                }
                            }
                        }
                        Pattern::BitString { segments, .. } => {
                            let mut rem_shift: u32 = segments.iter().map(|s| s.width).sum();
                            for seg in segments {
                                rem_shift -= seg.width;
                                if let apsis_core::ast::BitPatKind::Bind(bind_name) = &seg.kind {
                                    let extracted =
                                        extract_bit_seg(b, scrut_v, rem_shift, seg.width);
                                    b.alloc_slot(bind_name, IrType::I64, extracted);
                                }
                            }
                        }
                        _ => {}
                    }

                    if let Some(guard) = &arm.guard {
                        let body_bb = b.new_block(format!("match_guard_ok_{idx}"));
                        let (gcond, _) = lower_expr(b, guard);
                        let br_idx = b.func.branches.len() as u32;
                        b.func.branches.push(BranchExtra {
                            cond: gcond,
                            then_bb: body_bb,
                            else_bb: next_bb,
                        });
                        b.emit(OpCode::BranchIf, IrType::Void, 0, br_idx, 0);
                        b.cur_bb = body_bb;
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
                if let Some((merge_bb, dest_slots, defer_base)) = b.inline_ret_struct.clone() {
                    if let Some(e) = expr {
                        let _ = try_lower_expr_into_struct_slots(b, e, &dest_slots);
                    }
                    let active_defers: Vec<Expr> = b.defer_stack[defer_base..]
                        .iter()
                        .rev()
                        .flat_map(|scope| scope.iter().rev().cloned())
                        .collect();
                    for de in active_defers {
                        let _ = lower_expr(b, &de);
                    }
                    b.emit(OpCode::Jump, IrType::Void, 0, merge_bb, 0);
                } else {
                    // Evaluate return value first, then run active `okdefer`/`errdefer`/`defer`s in LIFO order!
                    let ret_val = expr.as_ref().map(|e| lower_expr(b, e));
                    if let Some((merge_bb, ret_slot, defer_base)) = b.inline_ret {
                        let active_errdefers: Vec<Expr> = b.errdefer_stack[defer_base..]
                            .iter()
                            .rev()
                            .flat_map(|scope| scope.iter().rev().cloned())
                            .collect();
                        let active_okdefers: Vec<Expr> = b.okdefer_stack[defer_base..]
                            .iter()
                            .rev()
                            .flat_map(|scope| scope.iter().rev().cloned())
                            .collect();
                        let mut final_ret = ret_val;
                        if !active_errdefers.is_empty() || !active_okdefers.is_empty() {
                            if let Some((v, IrType::I64)) = ret_val {
                                let tmp_slot = b.func.num_locals;
                                b.func.num_locals += 1;
                                b.emit(OpCode::Move, IrType::I64, 0, tmp_slot, v);
                                let is_ok = tagged_is_ok(b, v);
                                let ok_bb = b.new_block("inl_ret_okdefer");
                                let err_bb = b.new_block("inl_ret_errdefer");
                                let done_bb = b.new_block("inl_ret_defer_join");
                                let br_idx = b.func.branches.len() as u32;
                                b.func.branches.push(BranchExtra {
                                    cond: is_ok,
                                    then_bb: ok_bb,
                                    else_bb: err_bb,
                                });
                                b.emit(OpCode::BranchIf, IrType::Void, 0, br_idx, 0);

                                let pre_slots = b.slot_values.clone();
                                b.cur_bb = ok_bb;
                                for de in active_okdefers {
                                    let _ = lower_expr(b, &de);
                                }
                                b.emit(OpCode::Jump, IrType::Void, 0, done_bb, 0);

                                b.slot_values = pre_slots;
                                b.cur_bb = err_bb;
                                for de in active_errdefers {
                                    let _ = lower_expr(b, &de);
                                }
                                b.emit(OpCode::Jump, IrType::Void, 0, done_bb, 0);

                                b.cur_bb = done_bb;
                                reload_slots(b);
                                let rv = b.emit(OpCode::Move, IrType::I64, 1, tmp_slot, 0);
                                final_ret = Some((rv, IrType::I64));
                            }
                        }
                        let active_defers: Vec<Expr> = b.defer_stack[defer_base..]
                            .iter()
                            .rev()
                            .flat_map(|scope| scope.iter().rev().cloned())
                            .collect();
                        for de in active_defers {
                            let _ = lower_expr(b, &de);
                        }
                        if let (Some((v, ty)), Some(rs)) = (final_ret, ret_slot) {
                            b.emit(OpCode::Move, ty, 0, rs, v);
                        }
                        b.emit(OpCode::Jump, IrType::Void, 0, merge_bb, 0);
                    } else {
                        let mut final_ret = ret_val;
                        if let Some((v, IrType::I64)) = ret_val {
                            if has_active_errdefers(b) || has_active_okdefers(b) {
                                let tmp_slot = b.func.num_locals;
                                b.func.num_locals += 1;
                                b.emit(OpCode::Move, IrType::I64, 0, tmp_slot, v);
                                let is_ok = tagged_is_ok(b, v);
                                let ok_bb = b.new_block("ret_okdefer");
                                let err_bb = b.new_block("ret_errdefer");
                                let done_bb = b.new_block("ret_defer_join");
                                let br_idx = b.func.branches.len() as u32;
                                b.func.branches.push(BranchExtra {
                                    cond: is_ok,
                                    then_bb: ok_bb,
                                    else_bb: err_bb,
                                });
                                b.emit(OpCode::BranchIf, IrType::Void, 0, br_idx, 0);

                                let pre_slots = b.slot_values.clone();
                                b.cur_bb = ok_bb;
                                emit_active_okdefers(b);
                                b.emit(OpCode::Jump, IrType::Void, 0, done_bb, 0);

                                b.slot_values = pre_slots;
                                b.cur_bb = err_bb;
                                emit_active_errdefers(b);
                                b.emit(OpCode::Jump, IrType::Void, 0, done_bb, 0);

                                b.cur_bb = done_bb;
                                reload_slots(b);
                                let rv = b.emit(OpCode::Move, IrType::I64, 1, tmp_slot, 0);
                                final_ret = Some((rv, IrType::I64));
                            }
                        }
                        emit_active_defers(b);
                        if let Some((v, ty)) = final_ret {
                            b.emit(OpCode::Ret, ty, 0, v, 0);
                        } else {
                            b.emit(OpCode::RetVoid, IrType::Void, 0, 0, 0);
                        }
                    }
                }
            }
            Stmt::Defer { expr, .. } => {
                if let Some(top) = b.defer_stack.last_mut() {
                    top.push((**expr).clone());
                }
            }
            Stmt::ErrDefer { expr, .. } => {
                if let Some(top) = b.errdefer_stack.last_mut() {
                    top.push((**expr).clone());
                }
            }
            Stmt::OkDefer { expr, .. } => {
                if let Some(top) = b.okdefer_stack.last_mut() {
                    top.push((**expr).clone());
                }
            }
            Stmt::StaticIf { .. } | Stmt::StaticFor { .. } => {}
            Stmt::Break { label, .. } => {
                let target = if let Some(lbl) = label {
                    b.loop_stack
                        .iter()
                        .rev()
                        .find(|(l, _, _, _)| l.as_deref() == Some(lbl.as_str()))
                        .cloned()
                } else {
                    b.loop_stack.last().cloned()
                };
                if let Some((_, _, break_bb, defer_base)) = target {
                    let active_okdefers: Vec<Expr> = b.okdefer_stack[defer_base..]
                        .iter()
                        .rev()
                        .flat_map(|scope| scope.iter().rev().cloned())
                        .collect();
                    for de in active_okdefers {
                        let _ = lower_expr(b, &de);
                    }
                    let active_defers: Vec<Expr> = b.defer_stack[defer_base..]
                        .iter()
                        .rev()
                        .flat_map(|scope| scope.iter().rev().cloned())
                        .collect();
                    for de in active_defers {
                        let _ = lower_expr(b, &de);
                    }
                    b.emit(OpCode::Jump, IrType::Void, 0, break_bb, 0);
                }
            }
            Stmt::Continue { label, .. } => {
                let target = if let Some(lbl) = label {
                    b.loop_stack
                        .iter()
                        .rev()
                        .find(|(l, _, _, _)| l.as_deref() == Some(lbl.as_str()))
                        .cloned()
                } else {
                    b.loop_stack.last().cloned()
                };
                if let Some((_, cont_bb, _, defer_base)) = target {
                    let active_okdefers: Vec<Expr> = b.okdefer_stack[defer_base..]
                        .iter()
                        .rev()
                        .flat_map(|scope| scope.iter().rev().cloned())
                        .collect();
                    for de in active_okdefers {
                        let _ = lower_expr(b, &de);
                    }
                    let active_defers: Vec<Expr> = b.defer_stack[defer_base..]
                        .iter()
                        .rev()
                        .flat_map(|scope| scope.iter().rev().cloned())
                        .collect();
                    for de in active_defers {
                        let _ = lower_expr(b, &de);
                    }
                    b.emit(OpCode::Jump, IrType::Void, 0, cont_bb, 0);
                }
            }
            Stmt::GhostBlock { .. } => {
                // 100% zero-op erased from ApsisIR, VM, native, Wasm, and GPU codegen!
            }
            Stmt::Expr { expr, .. } => {
                if let Expr::Call {
                    callee, args, span, ..
                } = expr.as_ref()
                {
                    if let Expr::Path { segments, .. } = callee.as_ref() {
                        if b.runtime_assertions
                            && segments.as_slice() == ["assert"]
                            && args.len() == 1
                        {
                            let (condition, _) = lower_expr(b, &args[0].expr);
                            let line = b.const_int(span.line as i64);
                            let col = b.const_int(span.col as i64);
                            let index = b.func.calls.len() as u32;
                            b.func.calls.push(CallExtra {
                                callee: "@test.assert".into(),
                                args: vec![condition, line, col],
                                inout_slots: Vec::new(),
                            });
                            b.emit(OpCode::Call, IrType::Void, 0, index, 0);
                            continue;
                        }
                        if segments.len() == 1
                            && matches!(
                                segments[0].as_str(),
                                "ghost_assert"
                                    | "assert"
                                    | "assume"
                                    | "loop_invariant"
                                    | "loop_variant"
                            )
                        {
                            continue;
                        }
                    }
                }
                let _ = lower_expr(b, expr);
            }
        }
    }
    let _ = b.errdefer_stack.pop();
    if let Some(scope_okdefers) = b.okdefer_stack.pop() {
        if !b.is_terminated(b.cur_bb) {
            for de in scope_okdefers.into_iter().rev() {
                let _ = lower_expr(b, &de);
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

fn has_active_okdefers(b: &FnBuilder<'_>) -> bool {
    b.okdefer_stack.iter().any(|s| !s.is_empty())
}

fn emit_active_okdefers(b: &mut FnBuilder<'_>) {
    let active: Vec<Expr> = b
        .okdefer_stack
        .iter()
        .rev()
        .flat_map(|scope| scope.iter().rev().cloned())
        .collect();
    for de in active {
        let _ = lower_expr(b, &de);
    }
}

fn has_active_errdefers(b: &FnBuilder<'_>) -> bool {
    b.errdefer_stack.iter().any(|s| !s.is_empty())
}

fn emit_active_errdefers(b: &mut FnBuilder<'_>) {
    let active: Vec<Expr> = b
        .errdefer_stack
        .iter()
        .rev()
        .flat_map(|scope| scope.iter().rev().cloned())
        .collect();
    for de in active {
        let _ = lower_expr(b, &de);
    }
}

fn emit_active_defers(b: &mut FnBuilder<'_>) {
    let active_defers: Vec<Expr> = b
        .defer_stack
        .iter()
        .rev()
        .flat_map(|scope| scope.iter().rev().cloned())
        .collect();
    for de in active_defers {
        let _ = lower_expr(b, &de);
    }
}

/// Bit-packs a scalar `Result`/`Option` into a zero-heap 64-bit tagged word:
/// `(payload << 1) | is_ok_bit` (tag bit 0 = 1 for `Ok`/`Some`, 0 for `Err`/`None`).
/// Non-integer VM payloads (e.g. `Record`/`Str`) pass through unchanged.
fn pack_tagged(
    b: &mut FnBuilder<'_>,
    val: ValueId,
    val_ty: IrType,
    is_ok_bit: i64,
) -> (ValueId, IrType) {
    if !matches!(val_ty, IrType::I64 | IrType::Bool) {
        return (val, val_ty);
    }
    let one = b.const_int(1);
    let shifted = b.emit(OpCode::Shl, IrType::I64, 0, val, one);
    if is_ok_bit != 0 {
        let packed = b.emit(OpCode::BitOr, IrType::I64, 0, shifted, one);
        (packed, IrType::I64)
    } else {
        (shifted, IrType::I64)
    }
}

/// Exact signed 63-bit payload recovery from a bit-packed `Result`/`Option` word
/// using logical right shift + sign-bit XOR/sub: `((packed >> 1) ^ (1 << 62)) - (1 << 62)`.
fn unpack_tagged_signed(b: &mut FnBuilder<'_>, packed: ValueId) -> ValueId {
    let one = b.const_int(1);
    let u = b.emit(OpCode::Shr, IrType::I64, 0, packed, one);
    let sign_bit = b.const_int(1i64 << 62);
    let x = b.emit(OpCode::BitXor, IrType::I64, 0, u, sign_bit);
    b.emit(OpCode::Sub, IrType::I64, 0, x, sign_bit)
}

fn tagged_is_ok(b: &mut FnBuilder<'_>, packed: ValueId) -> ValueId {
    let one = b.const_int(1);
    let bit = b.emit(OpCode::BitAnd, IrType::I64, 0, packed, one);
    b.emit(OpCode::Eq, IrType::Bool, 0, bit, one)
}

/// Bit-packs a zero-heap tagged-scalar enum variant: `(payload << 8) | (tag & 0xFF)`.
fn pack_enum_payload(b: &mut FnBuilder<'_>, payload: ValueId, tag_id: i64) -> ValueId {
    let sh = b.const_int(8);
    let shifted = b.emit(OpCode::Shl, IrType::I64, 0, payload, sh);
    if tag_id != 0 {
        let tv = b.const_int(tag_id & 0xFF);
        b.emit(OpCode::BitOr, IrType::I64, 0, shifted, tv)
    } else {
        shifted
    }
}

/// Exact signed 56-bit payload recovery from a tagged-scalar enum word:
/// `((packed >> 8) ^ (1 << 55)) - (1 << 55)`.
fn unpack_enum_payload_signed(b: &mut FnBuilder<'_>, packed: ValueId) -> ValueId {
    let sh = b.const_int(8);
    let u = b.emit(OpCode::Shr, IrType::I64, 0, packed, sh);
    let sign_bit = b.const_int(1i64 << 55);
    let x = b.emit(OpCode::BitXor, IrType::I64, 0, u, sign_bit);
    b.emit(OpCode::Sub, IrType::I64, 0, x, sign_bit)
}

fn reload_slots(b: &mut FnBuilder<'_>) {
    let entries: Vec<(u32, IrType)> = b.locals.values().copied().collect();
    for (slot, ty) in entries {
        let v = b.emit(OpCode::Move, ty, 1, slot, 0);
        b.slot_values.insert(slot, v);
    }
}

fn infer_tuple_return_types(b: &FnBuilder<'_>, expr: &Expr) -> Option<Vec<IrType>> {
    if let Expr::MethodCall {
        receiver,
        method,
        args,
        ..
    } = expr
    {
        if method == "rotate_vec3" && args.len() == 3 {
            if let Some(sname) = infer_struct_return_type(b, receiver) {
                if sname == "__Quaternion_f64" {
                    return Some(vec![IrType::F64, IrType::F64, IrType::F64]);
                } else if sname == "__Quaternion_i64" {
                    return Some(vec![IrType::I64, IrType::I64, IrType::I64]);
                }
            }
        }
    }
    if let Expr::Call { callee, .. } = expr {
        if let Expr::Path { segments, .. } = callee.as_ref() {
            let cname = segments.join(".");
            if cname.starts_with("value_and_grad_") {
                return Some(vec![IrType::F64, IrType::F64]);
            }
            if let Some(fdecl) = b.user_fns.get(&cname) {
                if let Some(ret) = &fdecl.ret_ty {
                    if ret.name == "__tuple" {
                        let tys: Vec<IrType> = ret
                            .args
                            .iter()
                            .filter_map(|a| match a {
                                TypeArg::Type(inner) => Some(match inner.name.as_str() {
                                    "f32" | "f64" | "bf16" | "f16" => IrType::F64,
                                    "bool" => IrType::Bool,
                                    _ => IrType::I64,
                                }),
                                _ => None,
                            })
                            .collect();
                        if !tys.is_empty() {
                            return Some(tys);
                        }
                    }
                }
            }
        }
    }
    None
}

fn infer_struct_return_type(b: &FnBuilder<'_>, expr: &Expr) -> Option<String> {
    match unwrap_freeze(expr) {
        Expr::StructInit {
            path,
            type_args,
            base,
            ..
        } => resolve_struct_init_sroa_name(b, path, type_args, base.as_deref()),
        Expr::Path { segments, .. } if segments.len() == 1 => {
            b.struct_locals.get(&segments[0]).cloned()
        }
        Expr::Path { segments, .. } if segments.len() == 2 => {
            if let Some(sname) = b.struct_locals.get(&segments[0]) {
                if let Some((et, _)) = parse_simd_sroa_name(sname) {
                    if let Some(swiz) = simd_swizzle_lanes(&segments[1]) {
                        if matches!(swiz.len(), 2 | 4 | 8) {
                            return Some(format!("__Simd_{et}_{}", swiz.len()));
                        }
                    }
                }
            }
            None
        }
        Expr::FieldAccess {
            receiver, field, ..
        } => {
            if let Some(sname) = infer_struct_return_type(b, receiver) {
                if let Some((et, _)) = parse_simd_sroa_name(&sname) {
                    if let Some(swiz) = simd_swizzle_lanes(field) {
                        if matches!(swiz.len(), 2 | 4 | 8) {
                            return Some(format!("__Simd_{et}_{}", swiz.len()));
                        }
                    }
                }
            }
            None
        }
        Expr::Slice { receiver, .. } => {
            let ety = infer_slice_receiver_elem_ty(b, receiver);
            Some(if ety == IrType::F64 {
                "__Slice_f64".to_string()
            } else {
                "__Slice_i64".to_string()
            })
        }
        Expr::UnaryNeg { inner, .. } => infer_struct_return_type(b, inner).filter(|s| {
            s.starts_with("__Complex_")
                || s.starts_with("__Quaternion_")
                || s.starts_with("__Simd_")
        }),
        Expr::Call {
            callee,
            type_args,
            args,
            ..
        } => {
            if let Expr::Path { segments, .. } = callee.as_ref() {
                let cname = segments.join(".");
                match cname.as_str() {
                    "Complex" => {
                        let is_flt = type_args.first().is_some_and(is_float_type_arg)
                            || args.iter().any(|a| is_float_expr(b, &a.expr));
                        return Some(if is_flt {
                            "__Complex_f64".to_string()
                        } else {
                            "__Complex_i64".to_string()
                        });
                    }
                    "Quaternion" | "Quaternion.identity" => {
                        let is_flt = type_args.first().is_some_and(is_float_type_arg)
                            || args.iter().any(|a| is_float_expr(b, &a.expr));
                        return Some(if is_flt {
                            "__Quaternion_f64".to_string()
                        } else {
                            "__Quaternion_i64".to_string()
                        });
                    }
                    "Simd" => {
                        let is_flt = type_args.first().is_some_and(is_float_type_arg)
                            || args.iter().any(|a| is_float_expr(b, &a.expr));
                        let lanes = type_args
                            .get(1)
                            .and_then(|ta| eval_type_arg_i64_ir(ta, b.consts))
                            .unwrap_or(args.len() as i64)
                            as usize;
                        let et = if is_flt { "f64" } else { "i64" };
                        return Some(format!("__Simd_{et}_{lanes}"));
                    }
                    "Simd.splat" => {
                        let is_flt = type_args.first().is_some_and(is_float_type_arg)
                            || args.iter().any(|a| is_float_expr(b, &a.expr));
                        let lanes = type_args
                            .get(1)
                            .and_then(|ta| eval_type_arg_i64_ir(ta, b.consts))
                            .unwrap_or(4) as usize;
                        let et = if is_flt { "f64" } else { "i64" };
                        return Some(format!("__Simd_{et}_{lanes}"));
                    }
                    "simd_select" if args.len() == 3 => {
                        return infer_struct_return_type(b, &args[1].expr)
                            .or_else(|| infer_struct_return_type(b, &args[2].expr));
                    }
                    "BoundedVec" => {
                        return Some("__BoundedVec_i64".to_string());
                    }
                    _ => {}
                }
                b.fn_ret_structs.get(&cname).cloned()
            } else {
                None
            }
        }
        Expr::MethodCall {
            receiver, method, ..
        } => {
            if let Some(rty) = infer_struct_return_type(b, receiver) {
                if method == "conj"
                    && (rty.starts_with("__Complex_") || rty.starts_with("__Quaternion_"))
                {
                    return Some(rty);
                }
                if matches!(method.as_str(), "min" | "max") && rty.starts_with("__Simd_") {
                    return Some(rty);
                }
                if let Some((mangled, _)) = b.impl_methods.get(&(rty, method.clone())) {
                    return b.fn_ret_structs.get(mangled).cloned();
                }
            }
            b.fn_ret_structs.get(method).cloned()
        }
        Expr::Binary {
            op:
                BinOp::DotAdd
                | BinOp::DotSub
                | BinOp::DotMul
                | BinOp::DotDiv
                | BinOp::Add
                | BinOp::Sub
                | BinOp::Mul
                | BinOp::Div
                | BinOp::BitAnd
                | BinOp::BitOr
                | BinOp::BitXor,
            lhs,
            rhs,
            ..
        } => {
            let ls = infer_struct_return_type(b, lhs);
            let rs = infer_struct_return_type(b, rhs);
            if matches!(
                expr,
                Expr::Binary {
                    op: BinOp::DotAdd | BinOp::DotSub | BinOp::DotMul | BinOp::DotDiv,
                    ..
                }
            ) {
                return ls.or(rs);
            }
            ls.filter(|s| {
                s.starts_with("__Complex_")
                    || s.starts_with("__Quaternion_")
                    || s.starts_with("__Simd_")
            })
            .or_else(|| {
                rs.filter(|s| {
                    s.starts_with("__Complex_")
                        || s.starts_with("__Quaternion_")
                        || s.starts_with("__Simd_")
                })
            })
        }
        Expr::IfExpr {
            then_expr,
            else_expr,
            ..
        } => infer_struct_return_type(b, then_expr)
            .or_else(|| infer_struct_return_type(b, else_expr)),
        _ => None,
    }
}

fn lower_expr_to_temp_struct(b: &mut FnBuilder<'_>, expr: &Expr) -> Option<String> {
    let sname = infer_struct_return_type(b, expr)?;
    let sfields = b.scalar_structs.get(&sname)?.clone();
    *b.lift_counter += 1;
    let tmp_var = format!("__sret_{}", *b.lift_counter);
    b.struct_locals.insert(tmp_var.clone(), sname);
    if let Some(cap) = infer_bvec_cap_expr(b, expr) {
        b.bvec_caps.insert(tmp_var.clone(), cap);
    }
    let mut dest_slots = Vec::with_capacity(sfields.len());
    for (fname, fty) in &sfields {
        let z = b.default_val_for_ty(*fty);
        let slot_name = format!("{tmp_var}__f_{fname}");
        b.alloc_slot(&slot_name, *fty, z);
        let &(slot, _) = b.locals.get(&slot_name)?;
        dest_slots.push((fname.clone(), slot, *fty));
    }
    if try_lower_expr_into_struct_slots(b, expr, &dest_slots) {
        Some(tmp_var)
    } else {
        None
    }
}

fn try_lower_expr_into_struct_slots(
    b: &mut FnBuilder<'_>,
    expr: &Expr,
    dest_slots: &[(String, u32, IrType)],
) -> bool {
    let expr = unwrap_freeze(expr);
    match expr {
        Expr::StructInit {
            path,
            type_args,
            fields,
            base,
            span,
        } if resolve_struct_init_sroa_name(b, path, type_args, base.as_deref()).is_some() => {
            let base_tmp = base.as_deref().and_then(|be| {
                if let Expr::Path { segments, .. } = be {
                    if segments.len() == 1 && b.struct_locals.contains_key(&segments[0]) {
                        return Some(segments[0].clone());
                    }
                }
                lower_expr_to_temp_struct(b, be)
            });
            let mut staged = Vec::with_capacity(dest_slots.len());
            for (fname, slot, fty) in dest_slots {
                let fv = if let Some((_, fexpr)) = fields.iter().find(|(n, _)| n == fname) {
                    lower_expr(b, fexpr).0
                } else if let Some(bvar) = &base_tmp {
                    b.read_var(&format!("{bvar}__f_{fname}")).0
                } else if let Some(be) = base.as_deref() {
                    lower_expr(
                        b,
                        &Expr::FieldAccess {
                            receiver: Box::new(be.clone()),
                            field: fname.clone(),
                            span: *span,
                        },
                    )
                    .0
                } else {
                    b.default_val_for_ty(*fty)
                };
                staged.push((*slot, *fty, fv));
            }
            for (slot, fty, fv) in staged {
                b.emit(OpCode::Move, fty, 0, slot, fv);
                b.slot_values.insert(slot, fv);
            }
            true
        }
        val if try_lower_builtin_sroa_expr(b, val, dest_slots) => true,
        Expr::Binary {
            op: op @ (BinOp::DotAdd | BinOp::DotSub | BinOp::DotMul | BinOp::DotDiv),
            lhs,
            rhs,
            ..
        } if infer_struct_return_type(b, lhs).is_some()
            || infer_struct_return_type(b, rhs).is_some() =>
        {
            let l_struct = if infer_struct_return_type(b, lhs).is_some() {
                if let Expr::Path { segments, .. } = unwrap_freeze(lhs) {
                    if segments.len() == 1 && b.struct_locals.contains_key(&segments[0]) {
                        Some(segments[0].clone())
                    } else {
                        lower_expr_to_temp_struct(b, lhs)
                    }
                } else {
                    lower_expr_to_temp_struct(b, lhs)
                }
            } else {
                None
            };
            let l_scalar = if l_struct.is_none() {
                lower_expr(b, lhs).0
            } else {
                0
            };
            let r_struct = if infer_struct_return_type(b, rhs).is_some() {
                if let Expr::Path { segments, .. } = unwrap_freeze(rhs) {
                    if segments.len() == 1 && b.struct_locals.contains_key(&segments[0]) {
                        Some(segments[0].clone())
                    } else {
                        lower_expr_to_temp_struct(b, rhs)
                    }
                } else {
                    lower_expr_to_temp_struct(b, rhs)
                }
            } else {
                None
            };
            let r_scalar = if r_struct.is_none() {
                lower_expr(b, rhs).0
            } else {
                0
            };
            let ir_op = match op {
                BinOp::DotAdd => OpCode::Add,
                BinOp::DotSub => OpCode::Sub,
                BinOp::DotMul => OpCode::Mul,
                BinOp::DotDiv => OpCode::Div,
                _ => unreachable!(),
            };
            let mut staged = Vec::with_capacity(dest_slots.len());
            for (fname, slot, fty) in dest_slots {
                let lv = if let Some(lvar) = &l_struct {
                    b.read_var(&format!("{lvar}__f_{fname}")).0
                } else {
                    l_scalar
                };
                let rv = if let Some(rvar) = &r_struct {
                    b.read_var(&format!("{rvar}__f_{fname}")).0
                } else {
                    r_scalar
                };
                let fv = b.emit(ir_op, *fty, 0, lv, rv);
                staged.push((*slot, *fty, fv));
            }
            for (slot, fty, fv) in staged {
                b.emit(OpCode::Move, fty, 0, slot, fv);
                b.slot_values.insert(slot, fv);
            }
            true
        }
        Expr::Tuple { elements, .. } => {
            for (idx, el) in elements.iter().enumerate() {
                if let Some((_, slot, ety)) = dest_slots.get(idx) {
                    let (ev, _) = lower_expr(b, el);
                    b.emit(OpCode::Move, *ety, 0, *slot, ev);
                    b.slot_values.insert(*slot, ev);
                }
            }
            true
        }
        Expr::Path { segments, .. }
            if segments.len() == 1 && b.tuple_locals.contains_key(&segments[0]) =>
        {
            for (idx, (_, slot, ety)) in dest_slots.iter().enumerate() {
                let (ev, _) = b.read_var(&format!("{}__t_{idx}", segments[0]));
                b.emit(OpCode::Move, *ety, 0, *slot, ev);
                b.slot_values.insert(*slot, ev);
            }
            true
        }
        Expr::Path { segments, .. }
            if segments.len() == 1 && b.struct_locals.contains_key(&segments[0]) =>
        {
            for (fname, slot, fty) in dest_slots {
                let (fv, _) = b.read_var(&format!("{}__f_{fname}", segments[0]));
                b.emit(OpCode::Move, *fty, 0, *slot, fv);
                b.slot_values.insert(*slot, fv);
            }
            true
        }
        Expr::MethodCall {
            receiver,
            method,
            args,
            span,
        } => {
            let resolved = infer_struct_return_type(b, receiver)
                .and_then(|rty| b.impl_methods.get(&(rty, method.clone())).cloned())
                .or_else(|| {
                    b.user_fns.get(method).map(|f| {
                        let is_io = f.params.first().is_some_and(|p| p.mode == ParamMode::Inout);
                        (method.clone(), is_io)
                    })
                });
            let Some((mangled, self_is_inout)) = resolved else {
                return false;
            };
            let recv_expr = if matches!(
                receiver.as_ref(),
                Expr::Call { .. }
                    | Expr::MethodCall { .. }
                    | Expr::Binary {
                        op: BinOp::DotAdd | BinOp::DotSub | BinOp::DotMul | BinOp::DotDiv,
                        ..
                    }
            ) && infer_struct_return_type(b, receiver).is_some()
            {
                if let Some(tmp_var) = lower_expr_to_temp_struct(b, receiver) {
                    Expr::Path {
                        segments: vec![tmp_var],
                        span: *span,
                    }
                } else {
                    (**receiver).clone()
                }
            } else {
                (**receiver).clone()
            };
            let mut call_args = Vec::with_capacity(1 + args.len());
            call_args.push(CallArg {
                label: None,
                mode: if self_is_inout {
                    ArgMode::Inout
                } else {
                    ArgMode::Let
                },
                expr: recv_expr,
                span: *span,
            });
            call_args.extend(args.iter().cloned());
            let call_expr = Expr::Call {
                callee: Box::new(Expr::Path {
                    segments: vec![mangled],
                    span: *span,
                }),
                type_args: Vec::new(),
                args: call_args,
                span: *span,
            };
            try_lower_expr_into_struct_slots(b, &call_expr, dest_slots)
        }
        Expr::Call { callee, args, .. } => {
            if b.inline_depth >= 8 {
                return false;
            }
            let callee_name = match callee.as_ref() {
                Expr::Path { segments, .. } => segments.join("."),
                _ => return false,
            };
            if let Some(base) = callee_name.strip_prefix("value_and_grad_") {
                if dest_slots.len() == 2 && b.user_fns.contains_key(base) {
                    let arg_vals: Vec<ValueId> =
                        args.iter().map(|a| lower_expr(b, &a.expr).0).collect();
                    let c0 = b.func.calls.len() as u32;
                    b.func.calls.push(CallExtra {
                        callee: base.to_string(),
                        args: arg_vals.clone(),
                        inout_slots: Vec::new(),
                    });
                    let primal_v = b.emit(OpCode::Call, IrType::F64, 0, c0, 0);
                    let c1 = b.func.calls.len() as u32;
                    b.func.calls.push(CallExtra {
                        callee: format!("grad_{base}"),
                        args: arg_vals,
                        inout_slots: Vec::new(),
                    });
                    let grad_v = b.emit(OpCode::Call, IrType::F64, 0, c1, 0);
                    let (_, slot0, ty0) = dest_slots[0];
                    let (_, slot1, ty1) = dest_slots[1];
                    b.emit(OpCode::Move, ty0, 0, slot0, primal_v);
                    b.slot_values.insert(slot0, primal_v);
                    b.emit(OpCode::Move, ty1, 0, slot1, grad_v);
                    b.slot_values.insert(slot1, grad_v);
                    return true;
                }
            }
            let Some(target_fn) = b.user_fns.get(&callee_name).cloned() else {
                return false;
            };
            if target_fn.params.len() != args.len() {
                return false;
            }

            enum SBound {
                InoutScalar(String, u32, IrType),
                InoutStruct(String, String, Vec<(String, u32, IrType)>),
                ValScalar(String, ValueId, IrType),
                ValStruct(String, String, Vec<(String, ValueId, IrType)>),
            }

            let mut bound = Vec::with_capacity(args.len());
            for (p, a) in target_fn.params.iter().zip(args.iter()) {
                if p.mode == ParamMode::Inout {
                    let Expr::Path { segments, .. } = &a.expr else {
                        return false;
                    };
                    if segments.len() != 1 {
                        return false;
                    }
                    let var_name = &segments[0];
                    if let Some(sname) = b.struct_locals.get(var_name).cloned() {
                        let Some(sfields) = b.scalar_structs.get(&sname).cloned() else {
                            return false;
                        };
                        let mut fslots = Vec::with_capacity(sfields.len());
                        for (fname, _) in &sfields {
                            let Some(&(slot, ty)) = b.locals.get(&format!("{var_name}__f_{fname}"))
                            else {
                                return false;
                            };
                            fslots.push((fname.clone(), slot, ty));
                        }
                        bound.push(SBound::InoutStruct(p.name.clone(), sname, fslots));
                    } else {
                        let Some(&(slot, ty)) = b.locals.get(var_name) else {
                            return false;
                        };
                        bound.push(SBound::InoutScalar(p.name.clone(), slot, ty));
                    }
                } else if let Some(tmp_sname) = infer_struct_return_type(b, &a.expr) {
                    let Some(sfields) = b.scalar_structs.get(&tmp_sname).cloned() else {
                        return false;
                    };
                    let mut fvals = Vec::with_capacity(sfields.len());
                    match &a.expr {
                        Expr::Path { segments, .. } if segments.len() == 1 => {
                            for (fname, fty) in &sfields {
                                let (fv, _) = b.read_var(&format!("{}__f_{fname}", segments[0]));
                                fvals.push((fname.clone(), fv, *fty));
                            }
                        }
                        Expr::StructInit { fields, .. } => {
                            for (fname, fty) in &sfields {
                                let fv = if let Some((_, fexpr)) =
                                    fields.iter().find(|(n, _)| n == fname)
                                {
                                    lower_expr(b, fexpr).0
                                } else if *fty == IrType::F64 {
                                    b.const_float(0.0)
                                } else {
                                    b.const_int(0)
                                };
                                fvals.push((fname.clone(), fv, *fty));
                            }
                        }
                        _ => {
                            let Some(tmp_var) = lower_expr_to_temp_struct(b, &a.expr) else {
                                return false;
                            };
                            for (fname, fty) in &sfields {
                                let (fv, _) = b.read_var(&format!("{tmp_var}__f_{fname}"));
                                fvals.push((fname.clone(), fv, *fty));
                            }
                        }
                    }
                    bound.push(SBound::ValStruct(p.name.clone(), tmp_sname, fvals));
                } else {
                    let (v, ty) = lower_expr(b, &a.expr);
                    bound.push(SBound::ValScalar(p.name.clone(), v, ty));
                }
            }

            let merge_bb = b.new_block(format!("sret_{callee_name}_end"));
            let saved_locals = b.locals.clone();
            let saved_layouts = b.local_layouts.clone();
            let saved_structs = b.struct_locals.clone();
            let saved_fixed = b.fixed_locals.clone();
            let saved_arb = b.arb_int_locals.clone();
            let saved_bvec = b.bvec_caps.clone();
            let saved_grid = b.grid_dims.clone();
            let saved_inline_ret = b.inline_ret;
            let saved_inline_ret_struct = b.inline_ret_struct.clone();
            let defer_base = b.defer_stack.len();

            b.locals.clear();
            b.local_layouts.clear();
            b.struct_locals.clear();
            b.fixed_locals.clear();
            b.arb_int_locals.clear();
            b.bvec_caps.clear();
            b.grid_dims.clear();
            for p in &target_fn.params {
                if let Some(frac) = extract_fixed_frac_ir(&p.ty, b.consts) {
                    b.fixed_locals.insert(p.name.clone(), frac);
                }
                if let Some((signed, bits)) = apsis_core::checker::parse_arb_int_type(&p.ty.name) {
                    if bits < 64 {
                        b.arb_int_locals.insert(p.name.clone(), (signed, bits));
                    }
                }
                if let Some(cap) = extract_bvec_cap_ir(&p.ty, b.consts) {
                    b.bvec_caps.insert(p.name.clone(), cap);
                }
                if let Some((r, c)) = extract_grid_dims_ir(&p.ty, b.consts) {
                    b.grid_dims.insert(p.name.clone(), (r, c));
                }
            }
            for bp in bound {
                match bp {
                    SBound::InoutScalar(pname, slot, ty) => {
                        b.locals.insert(pname, (slot, ty));
                    }
                    SBound::InoutStruct(pname, sname, fslots) => {
                        b.struct_locals.insert(pname.clone(), sname);
                        for (fname, slot, ty) in fslots {
                            b.locals.insert(format!("{pname}__f_{fname}"), (slot, ty));
                        }
                    }
                    SBound::ValScalar(pname, v, ty) => {
                        b.alloc_slot(&pname, ty, v);
                    }
                    SBound::ValStruct(pname, sname, fvals) => {
                        b.struct_locals.insert(pname.clone(), sname);
                        for (fname, fv, fty) in fvals {
                            b.alloc_slot(&format!("{pname}__f_{fname}"), fty, fv);
                        }
                    }
                }
            }

            b.inline_ret = None;
            b.inline_ret_struct = Some((merge_bb, dest_slots.to_vec(), defer_base));
            b.inline_depth += 1;
            lower_stmts(b, &target_fn.body);
            if !b.is_terminated(b.cur_bb) {
                b.emit(OpCode::Jump, IrType::Void, 0, merge_bb, 0);
            }

            b.inline_depth -= 1;
            b.inline_ret = saved_inline_ret;
            b.inline_ret_struct = saved_inline_ret_struct;
            b.locals = saved_locals;
            b.local_layouts = saved_layouts;
            b.struct_locals = saved_structs;
            b.fixed_locals = saved_fixed;
            b.arb_int_locals = saved_arb;
            b.bvec_caps = saved_bvec;
            b.grid_dims = saved_grid;
            b.cur_bb = merge_bb;
            reload_slots(b);
            true
        }
        _ => false,
    }
}

/// Zero-overhead inline lowering for user-defined functions with `inout` parameters
/// (both scalar `inout x: i64` and scalarized struct `inout v: Vec2`), enabling
/// MVS `inout` mutation identically across VM, ARM64, x86_64, RISC-V, Wasm32, and GPU.
fn try_inline_inout_call(
    b: &mut FnBuilder<'_>,
    callee_name: &str,
    args: &[CallArg],
) -> Option<(ValueId, IrType)> {
    if b.inline_depth >= 8 {
        return None;
    }
    let target_fn = b.user_fns.get(callee_name)?.clone();
    if target_fn.params.len() != args.len()
        || !target_fn.params.iter().any(|p| p.mode == ParamMode::Inout)
    {
        return None;
    }
    let only_handle_inouts = target_fn
        .params
        .iter()
        .filter(|p| p.mode == ParamMode::Inout)
        .all(|p| p.ty.is_linear && matches!(p.ty.name.as_str(), "Arena" | "Place" | "Budget"));
    if only_handle_inouts {
        return None;
    }

    enum BoundParam {
        InoutScalar(String, u32, IrType),
        InoutStruct(String, String, Vec<(String, u32, IrType)>),
        ValScalar(String, ValueId, IrType),
        ValStruct(String, String, Vec<(String, ValueId, IrType)>),
    }

    let mut bound = Vec::with_capacity(args.len());
    let mut index_writebacks: Vec<(String, ValueId, u32)> = Vec::new();
    for (p, a) in target_fn.params.iter().zip(args.iter()) {
        if p.mode == ParamMode::Inout {
            match &a.expr {
                Expr::Path { segments, .. } if segments.len() == 1 => {
                    let var_name = &segments[0];
                    if let Some(sname) = b.struct_locals.get(var_name).cloned() {
                        let sfields = b.scalar_structs.get(&sname)?.clone();
                        let mut fslots = Vec::with_capacity(sfields.len());
                        for (fname, _) in &sfields {
                            let &(slot, ty) = b.locals.get(&format!("{var_name}__f_{fname}"))?;
                            fslots.push((fname.clone(), slot, ty));
                        }
                        bound.push(BoundParam::InoutStruct(p.name.clone(), sname, fslots));
                    } else {
                        let &(slot, ty) = b.locals.get(var_name)?;
                        bound.push(BoundParam::InoutScalar(p.name.clone(), slot, ty));
                    }
                }
                // Hylo mutable value projection: `inout s.field` (parsed as 2-segment `Expr::Path` or `Expr::FieldAccess`)
                Expr::Path { segments, .. } if segments.len() == 2 => {
                    if !b.struct_locals.contains_key(&segments[0]) {
                        return None;
                    }
                    let slot_name = format!("{}__f_{}", segments[0], segments[1]);
                    let &(slot, ty) = b.locals.get(&slot_name)?;
                    bound.push(BoundParam::InoutScalar(p.name.clone(), slot, ty));
                }
                Expr::FieldAccess {
                    receiver, field, ..
                } => {
                    let Expr::Path { segments, .. } = receiver.as_ref() else {
                        return None;
                    };
                    if segments.len() != 1 || !b.struct_locals.contains_key(&segments[0]) {
                        return None;
                    }
                    let slot_name = format!("{}__f_{field}", segments[0]);
                    let &(slot, ty) = b.locals.get(&slot_name)?;
                    bound.push(BoundParam::InoutScalar(p.name.clone(), slot, ty));
                }
                // Hylo mutable value projection: `inout arr[i]` (copy-in / write-back to arena)
                Expr::Index {
                    receiver, index, ..
                } => {
                    let Expr::Path { segments, .. } = receiver.as_ref() else {
                        return None;
                    };
                    if segments.len() != 1 || !b.array_arenas.contains(&segments[0]) {
                        return None;
                    }
                    let arr_name = segments[0].clone();
                    let (rv, _) = b.read_var(&arr_name);
                    let (iv, _) = lower_expr(b, index);
                    let gidx = b.func.calls.len() as u32;
                    b.func.calls.push(CallExtra {
                        callee: "arena_get".to_string(),
                        args: vec![rv, iv],
                        inout_slots: Vec::new(),
                    });
                    let cur_val = b.emit(OpCode::Call, IrType::I64, 0, gidx, 0);
                    let tmp_name = format!("__inout_proj_{}", b.func.num_locals);
                    let tmp_slot = b.alloc_slot(&tmp_name, IrType::I64, cur_val);
                    index_writebacks.push((arr_name, iv, tmp_slot));
                    bound.push(BoundParam::InoutScalar(
                        p.name.clone(),
                        tmp_slot,
                        IrType::I64,
                    ));
                }
                _ => return None,
            }
        } else if let Expr::Path { segments, .. } = &a.expr {
            if segments.len() == 1 {
                if let Some(sname) = b.struct_locals.get(&segments[0]).cloned() {
                    let sfields = b.scalar_structs.get(&sname)?.clone();
                    let mut fvals = Vec::with_capacity(sfields.len());
                    for (fname, fty) in &sfields {
                        let (fv, _) = b.read_var(&format!("{}__f_{fname}", segments[0]));
                        fvals.push((fname.clone(), fv, *fty));
                    }
                    bound.push(BoundParam::ValStruct(p.name.clone(), sname, fvals));
                    continue;
                }
            }
            let (v, ty) = lower_expr(b, &a.expr);
            bound.push(BoundParam::ValScalar(p.name.clone(), v, ty));
        } else if let Expr::StructInit { path, fields, .. } = &a.expr {
            if path.len() == 1 {
                if let Some(sfields) = b.scalar_structs.get(&path[0]).cloned() {
                    let mut fvals = Vec::with_capacity(sfields.len());
                    for (fname, fty) in &sfields {
                        let fv = if let Some((_, fexpr)) = fields.iter().find(|(n, _)| n == fname) {
                            lower_expr(b, fexpr).0
                        } else if *fty == IrType::F64 {
                            b.const_float(0.0)
                        } else {
                            b.const_int(0)
                        };
                        fvals.push((fname.clone(), fv, *fty));
                    }
                    bound.push(BoundParam::ValStruct(
                        p.name.clone(),
                        path[0].clone(),
                        fvals,
                    ));
                    continue;
                }
            }
            let (v, ty) = lower_expr(b, &a.expr);
            bound.push(BoundParam::ValScalar(p.name.clone(), v, ty));
        } else {
            let (v, ty) = lower_expr(b, &a.expr);
            bound.push(BoundParam::ValScalar(p.name.clone(), v, ty));
        }
    }

    let ret_ty = b
        .fn_ret_types
        .get(callee_name)
        .copied()
        .unwrap_or(IrType::Void);
    let merge_bb = b.new_block(format!("inline_{callee_name}_end"));
    let ret_slot = if ret_ty != IrType::Void {
        let rs = b.func.num_locals;
        b.func.num_locals += 1;
        Some(rs)
    } else {
        None
    };

    let saved_locals = b.locals.clone();
    let saved_layouts = b.local_layouts.clone();
    let saved_structs = b.struct_locals.clone();
    let saved_bitsets = b.bitset_locals.clone();
    let saved_fixed = b.fixed_locals.clone();
    let saved_arb = b.arb_int_locals.clone();
    let saved_bvec = b.bvec_caps.clone();
    let saved_grid = b.grid_dims.clone();
    let saved_inline_ret = b.inline_ret;
    let defer_base = b.defer_stack.len();

    b.locals.clear();
    b.local_layouts.clear();
    b.struct_locals.clear();
    b.bitset_locals.clear();
    b.fixed_locals.clear();
    b.arb_int_locals.clear();
    b.bvec_caps.clear();
    b.grid_dims.clear();
    for p in &target_fn.params {
        if b.layout_types.contains_key(&p.ty.name) {
            b.local_layouts.insert(p.name.clone(), p.ty.name.clone());
        }
        if p.ty.name == "BitSet" {
            b.bitset_locals.insert(p.name.clone());
        }
        if let Some(frac) = extract_fixed_frac_ir(&p.ty, b.consts) {
            b.fixed_locals.insert(p.name.clone(), frac);
        }
        if let Some((signed, bits)) = apsis_core::checker::parse_arb_int_type(&p.ty.name) {
            if bits < 64 {
                b.arb_int_locals.insert(p.name.clone(), (signed, bits));
            }
        }
        if let Some(cap) = extract_bvec_cap_ir(&p.ty, b.consts) {
            b.bvec_caps.insert(p.name.clone(), cap);
        }
        if let Some((r, c)) = extract_grid_dims_ir(&p.ty, b.consts) {
            b.grid_dims.insert(p.name.clone(), (r, c));
        }
        if let Some(sname) = resolve_sroa_type_name(&p.ty, b.scalar_structs, b.consts) {
            for (sn, fnm) in b.bitset_struct_fields.iter() {
                if sn == &sname {
                    b.bitset_locals.insert(format!("{}__f_{fnm}", p.name));
                    b.bitset_locals.insert(format!("{}.{fnm}", p.name));
                }
            }
        }
    }
    for bp in bound {
        match bp {
            BoundParam::InoutScalar(pname, slot, ty) => {
                b.locals.insert(pname, (slot, ty));
            }
            BoundParam::InoutStruct(pname, sname, fslots) => {
                b.struct_locals.insert(pname.clone(), sname);
                for (fname, slot, ty) in fslots {
                    b.locals.insert(format!("{pname}__f_{fname}"), (slot, ty));
                }
            }
            BoundParam::ValScalar(pname, v, ty) => {
                b.alloc_slot(&pname, ty, v);
            }
            BoundParam::ValStruct(pname, sname, fvals) => {
                b.struct_locals.insert(pname.clone(), sname);
                for (fname, fv, fty) in fvals {
                    b.alloc_slot(&format!("{pname}__f_{fname}"), fty, fv);
                }
            }
        }
    }

    b.inline_ret = Some((merge_bb, ret_slot, defer_base));
    b.inline_depth += 1;
    lower_stmts(b, &target_fn.body);
    if !b.is_terminated(b.cur_bb) {
        b.emit(OpCode::Jump, IrType::Void, 0, merge_bb, 0);
    }

    b.inline_depth -= 1;
    b.inline_ret = saved_inline_ret;
    b.locals = saved_locals;
    b.local_layouts = saved_layouts;
    b.struct_locals = saved_structs;
    b.bitset_locals = saved_bitsets;
    b.fixed_locals = saved_fixed;
    b.arb_int_locals = saved_arb;
    b.bvec_caps = saved_bvec;
    b.grid_dims = saved_grid;
    b.cur_bb = merge_bb;
    reload_slots(b);

    // Write back mutated `inout arr[i]` projection slots to their underlying arrays
    for (arr_name, iv, tmp_slot) in index_writebacks {
        if let Some(&(arr_slot, _)) = b.locals.get(&arr_name) {
            let new_val = b.emit(OpCode::Move, IrType::I64, 1, tmp_slot, 0);
            let (cur_a, _) = b.read_var(&arr_name);
            let sidx = b.func.calls.len() as u32;
            b.func.calls.push(CallExtra {
                callee: "arena_set".to_string(),
                args: vec![cur_a, iv, new_val],
                inout_slots: vec![(0, arr_slot)],
            });
            let _ = b.emit(OpCode::Call, IrType::Void, 0, sidx, 0);
            let reloaded = b.emit(OpCode::Move, IrType::I64, 1, arr_slot, 0);
            b.slot_values.insert(arr_slot, reloaded);
        }
    }

    if let Some(rs) = ret_slot {
        let out = b.emit(OpCode::Move, ret_ty, 1, rs, 0);
        Some((out, ret_ty))
    } else {
        Some((b.const_int(0), IrType::Void))
    }
}

fn infer_expr_layout(b: &FnBuilder<'_>, ann_ty: Option<&TypeExpr>, expr: &Expr) -> Option<String> {
    if let Some(t) = ann_ty {
        if t.name == "typeof" {
            if let Some(TypeArg::Expr(pe)) = t.args.first() {
                return infer_expr_layout(b, None, pe);
            }
        }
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
    let word = if layout.is_big_endian && matches!(layout.bits, 16 | 32 | 64) {
        emit_bswap(b, rv, layout.bits)
    } else {
        rv
    };
    let shifted = if lf.lo == 0 {
        word
    } else {
        let sh = b.const_int(i64::from(lf.lo));
        b.emit(OpCode::Shr, IrType::I64, 0, word, sh)
    };
    let mask_v = b.const_int(lf.mask as i64);
    Some(b.emit(OpCode::BitAnd, IrType::I64, 0, shifted, mask_v))
}

/// Emits portable byte-order swap (`bswap16`, `bswap32`, `bswap64`) using shifts and masks
/// so `@endian(big)` and `bswap*` work identically across all 18 targets.
fn emit_bswap(b: &mut FnBuilder<'_>, val: ValueId, bits: u32) -> ValueId {
    let ff = b.const_int(0xFF);
    let nbytes = (bits / 8).clamp(2, 8);
    let mut acc: Option<ValueId> = None;
    for i in 0..nbytes {
        let src_shift = i64::from(i * 8);
        let dst_shift = i64::from((nbytes - 1 - i) * 8);
        let shifted = if src_shift == 0 {
            val
        } else {
            let s = b.const_int(src_shift);
            b.emit(OpCode::Shr, IrType::I64, 0, val, s)
        };
        let byte = b.emit(OpCode::BitAnd, IrType::I64, 0, shifted, ff);
        let placed = if dst_shift == 0 {
            byte
        } else {
            let s = b.const_int(dst_shift);
            b.emit(OpCode::Shl, IrType::I64, 0, byte, s)
        };
        acc = Some(match acc {
            None => placed,
            Some(prev) => b.emit(OpCode::BitOr, IrType::I64, 0, prev, placed),
        });
    }
    acc.unwrap_or(val)
}

/// Emits portable saturating 64-bit signed arithmetic (`+|`, `-|`, `*|`) using standard IR ops
/// so VM, ARM64, x86_64, RV64, Wasm32, WASI, and GPU produce bit-identical clamped results.
fn emit_sat_i64(b: &mut FnBuilder<'_>, op: BinOp, lv: ValueId, rv: ValueId) -> ValueId {
    let res_slot = b.func.num_locals;
    b.func.num_locals += 1;
    let zero = b.const_int(0);
    let min_v = b.const_int(i64::MIN);
    let max_v = b.const_int(i64::MAX);

    let ovf_bb = b.new_block("sat_ovf");
    let ok_bb = b.new_block("sat_ok");
    let done_bb = b.new_block("sat_done");

    match op {
        BinOp::SatAdd => {
            let sum = b.emit(OpCode::Add, IrType::I64, 0, lv, rv);
            let x1 = b.emit(OpCode::BitXor, IrType::I64, 0, lv, sum);
            let x2 = b.emit(OpCode::BitXor, IrType::I64, 0, rv, sum);
            let both = b.emit(OpCode::BitAnd, IrType::I64, 0, x1, x2);
            let ovf = b.emit(OpCode::Lt, IrType::Bool, 0, both, zero);
            let br_idx = b.func.branches.len() as u32;
            b.func.branches.push(BranchExtra {
                cond: ovf,
                then_bb: ovf_bb,
                else_bb: ok_bb,
            });
            b.emit(OpCode::BranchIf, IrType::Void, 0, br_idx, 0);

            b.cur_bb = ovf_bb;
            let is_neg = b.emit(OpCode::Lt, IrType::Bool, 0, lv, zero);
            let neg_bb = b.new_block("sat_min");
            let pos_bb = b.new_block("sat_max");
            let br2 = b.func.branches.len() as u32;
            b.func.branches.push(BranchExtra {
                cond: is_neg,
                then_bb: neg_bb,
                else_bb: pos_bb,
            });
            b.emit(OpCode::BranchIf, IrType::Void, 0, br2, 0);

            b.cur_bb = neg_bb;
            b.emit(OpCode::Move, IrType::I64, 0, res_slot, min_v);
            b.emit(OpCode::Jump, IrType::Void, 0, done_bb, 0);

            b.cur_bb = pos_bb;
            b.emit(OpCode::Move, IrType::I64, 0, res_slot, max_v);
            b.emit(OpCode::Jump, IrType::Void, 0, done_bb, 0);

            b.cur_bb = ok_bb;
            b.emit(OpCode::Move, IrType::I64, 0, res_slot, sum);
            b.emit(OpCode::Jump, IrType::Void, 0, done_bb, 0);
        }
        BinOp::SatSub => {
            let diff = b.emit(OpCode::Sub, IrType::I64, 0, lv, rv);
            let x1 = b.emit(OpCode::BitXor, IrType::I64, 0, lv, rv);
            let x2 = b.emit(OpCode::BitXor, IrType::I64, 0, lv, diff);
            let both = b.emit(OpCode::BitAnd, IrType::I64, 0, x1, x2);
            let ovf = b.emit(OpCode::Lt, IrType::Bool, 0, both, zero);
            let br_idx = b.func.branches.len() as u32;
            b.func.branches.push(BranchExtra {
                cond: ovf,
                then_bb: ovf_bb,
                else_bb: ok_bb,
            });
            b.emit(OpCode::BranchIf, IrType::Void, 0, br_idx, 0);

            b.cur_bb = ovf_bb;
            let is_neg = b.emit(OpCode::Lt, IrType::Bool, 0, lv, zero);
            let neg_bb = b.new_block("sat_min");
            let pos_bb = b.new_block("sat_max");
            let br2 = b.func.branches.len() as u32;
            b.func.branches.push(BranchExtra {
                cond: is_neg,
                then_bb: neg_bb,
                else_bb: pos_bb,
            });
            b.emit(OpCode::BranchIf, IrType::Void, 0, br2, 0);

            b.cur_bb = neg_bb;
            b.emit(OpCode::Move, IrType::I64, 0, res_slot, min_v);
            b.emit(OpCode::Jump, IrType::Void, 0, done_bb, 0);

            b.cur_bb = pos_bb;
            b.emit(OpCode::Move, IrType::I64, 0, res_slot, max_v);
            b.emit(OpCode::Jump, IrType::Void, 0, done_bb, 0);

            b.cur_bb = ok_bb;
            b.emit(OpCode::Move, IrType::I64, 0, res_slot, diff);
            b.emit(OpCode::Jump, IrType::Void, 0, done_bb, 0);
        }
        _ => {
            // SatMul: guard rv == 0, then check (lv == MIN && rv == -1) || (prod / rv != lv)
            let rz = b.emit(OpCode::Eq, IrType::Bool, 0, rv, zero);
            let zero_bb = b.new_block("satm_zero");
            let nz_bb = b.new_block("satm_nz");
            let br0 = b.func.branches.len() as u32;
            b.func.branches.push(BranchExtra {
                cond: rz,
                then_bb: zero_bb,
                else_bb: nz_bb,
            });
            b.emit(OpCode::BranchIf, IrType::Void, 0, br0, 0);

            b.cur_bb = zero_bb;
            b.emit(OpCode::Move, IrType::I64, 0, res_slot, zero);
            b.emit(OpCode::Jump, IrType::Void, 0, done_bb, 0);

            b.cur_bb = nz_bb;
            let neg1 = b.const_int(-1);
            let l_is_min = b.emit(OpCode::Eq, IrType::Bool, 0, lv, min_v);
            let r_is_m1 = b.emit(OpCode::Eq, IrType::Bool, 0, rv, neg1);
            let special = b.emit(OpCode::And, IrType::Bool, 0, l_is_min, r_is_m1);
            let chk_bb = b.new_block("satm_chk");
            let br1 = b.func.branches.len() as u32;
            b.func.branches.push(BranchExtra {
                cond: special,
                then_bb: ovf_bb,
                else_bb: chk_bb,
            });
            b.emit(OpCode::BranchIf, IrType::Void, 0, br1, 0);

            b.cur_bb = chk_bb;
            let prod = b.emit(OpCode::Mul, IrType::I64, 0, lv, rv);
            let back = b.emit(OpCode::Div, IrType::I64, 0, prod, rv);
            let ovf = b.emit(OpCode::NotEq, IrType::Bool, 0, back, lv);
            let br2 = b.func.branches.len() as u32;
            b.func.branches.push(BranchExtra {
                cond: ovf,
                then_bb: ovf_bb,
                else_bb: ok_bb,
            });
            b.emit(OpCode::BranchIf, IrType::Void, 0, br2, 0);

            b.cur_bb = ovf_bb;
            let sgn = b.emit(OpCode::BitXor, IrType::I64, 0, lv, rv);
            let is_neg = b.emit(OpCode::Lt, IrType::Bool, 0, sgn, zero);
            let neg_bb = b.new_block("sat_min");
            let pos_bb = b.new_block("sat_max");
            let br3 = b.func.branches.len() as u32;
            b.func.branches.push(BranchExtra {
                cond: is_neg,
                then_bb: neg_bb,
                else_bb: pos_bb,
            });
            b.emit(OpCode::BranchIf, IrType::Void, 0, br3, 0);

            b.cur_bb = neg_bb;
            b.emit(OpCode::Move, IrType::I64, 0, res_slot, min_v);
            b.emit(OpCode::Jump, IrType::Void, 0, done_bb, 0);

            b.cur_bb = pos_bb;
            b.emit(OpCode::Move, IrType::I64, 0, res_slot, max_v);
            b.emit(OpCode::Jump, IrType::Void, 0, done_bb, 0);

            b.cur_bb = ok_bb;
            b.emit(OpCode::Move, IrType::I64, 0, res_slot, prod);
            b.emit(OpCode::Jump, IrType::Void, 0, done_bb, 0);
        }
    }

    b.cur_bb = done_bb;
    b.emit(OpCode::Move, IrType::I64, 1, res_slot, 0)
}

fn lower_expr(b: &mut FnBuilder<'_>, expr: &Expr) -> (ValueId, IrType) {
    match expr {
        Expr::IntLit { value, .. } => (b.const_int(*value), IrType::I64),
        Expr::CharLit { value, .. } => (b.const_int(*value as i64), IrType::I64),
        Expr::FloatLit { value, .. } => (b.const_float(*value), IrType::F64),
        Expr::BoolLit { value, .. } => (
            b.emit(OpCode::ConstBool, IrType::Bool, 0, u32::from(*value), 0),
            IrType::Bool,
        ),
        Expr::StringLit {
            prefix,
            value,
            span,
        } => {
            if let Some(pref) = prefix {
                if let Ok(packed) =
                    apsis_core::literals::validate_and_pack_literal(pref, value, *span)
                {
                    let hex: String = packed
                        .packed_bytes
                        .iter()
                        .map(|x| format!("{x:02x}"))
                        .collect();
                    let idx = b.intern_str(&format!("{}:{hex}", packed.kind));
                    return (
                        b.emit(OpCode::ConstStr, IrType::Str, 0, idx, 0),
                        IrType::Str,
                    );
                }
            }
            let idx = b.intern_str(value);
            (
                b.emit(OpCode::ConstStr, IrType::Str, 0, idx, 0),
                IrType::Str,
            )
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
        Expr::EnumArrayLit { entries, .. } => {
            let elements = order_enum_array_entries(b, entries);
            let mut vals = Vec::with_capacity(elements.len());
            let mut elem_ty = IrType::I64;
            for el in &elements {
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
        Expr::BitPack { segments, .. } => {
            let mut rem_shift: u32 = segments.iter().map(|(_, w, _)| *w).sum();
            let mut acc = b.const_int(0);
            for (seg_expr, width, _) in segments {
                rem_shift -= *width;
                let (v, _) = lower_expr(b, seg_expr);
                let masked = if *width >= 64 {
                    v
                } else {
                    let mv = b.const_int(bit_mask_i64(*width));
                    b.emit(OpCode::BitAnd, IrType::I64, 0, v, mv)
                };
                let positioned = if rem_shift == 0 {
                    masked
                } else {
                    let sh = b.const_int(i64::from(rem_shift));
                    b.emit(OpCode::Shl, IrType::I64, 0, masked, sh)
                };
                acc = b.emit(OpCode::BitOr, IrType::I64, 0, acc, positioned);
            }
            (acc, IrType::I64)
        }
        Expr::InferredVariant {
            variant, payload, ..
        } => {
            if payload.is_none() {
                if let Some((_, &tag_id)) = b
                    .unit_enum_tags
                    .iter()
                    .find(|(k, _)| k.rsplit_once('.').is_some_and(|(_, v)| v == variant))
                {
                    return (b.const_int(tag_id), IrType::I64);
                }
            }
            if let Some((k, &(tag_id, has_payload))) = b
                .tagged_enum_variants
                .iter()
                .find(|(k, _)| k.rsplit_once('.').is_some_and(|(_, v)| v == variant))
            {
                let _ = k;
                if has_payload {
                    let pv = payload
                        .as_deref()
                        .map(|p| lower_expr(b, p).0)
                        .unwrap_or_else(|| b.const_int(0));
                    return (pack_enum_payload(b, pv, tag_id), IrType::I64);
                }
                return (b.const_int(tag_id & 0xFF), IrType::I64);
            }
            (b.const_int(0), IrType::I64)
        }
        Expr::Tuple { elements, .. } => {
            let mut last = (b.const_int(0), IrType::I64);
            for el in elements {
                last = lower_expr(b, el);
            }
            last
        }
        Expr::MultiIndex {
            receiver, indices, ..
        } => {
            if indices.len() == 2 {
                let (rv_i, _) = lower_expr(b, &indices[0]);
                let (cv_i, _) = lower_expr(b, &indices[1]);
                if let Expr::Path { segments, .. } = receiver.as_ref() {
                    if segments.len() == 1 {
                        let gname = &segments[0];
                        if let Some(&(_, cols)) = b.grid_dims.get(gname) {
                            let cols_v = b.const_int(cols as i64);
                            let row_off = b.emit(OpCode::Mul, IrType::I64, 0, rv_i, cols_v);
                            let flat_iv = b.emit(OpCode::Add, IrType::I64, 0, row_off, cv_i);
                            let (gv, _) = b.read_var(gname);
                            let gidx = b.func.calls.len() as u32;
                            b.func.calls.push(CallExtra {
                                callee: "arena_get".to_string(),
                                args: vec![gv, flat_iv],
                                inout_slots: Vec::new(),
                            });
                            return (b.emit(OpCode::Call, IrType::I64, 0, gidx, 0), IrType::I64);
                        }
                        if let Some(&(_, cols, ety)) = b.nested_2d_arrays.get(gname) {
                            let cols_v = b.const_int(cols as i64);
                            let row_off = b.emit(OpCode::Mul, IrType::I64, 0, rv_i, cols_v);
                            let flat_iv = b.emit(OpCode::Add, IrType::I64, 0, row_off, cv_i);
                            let (gv, _) = b.read_var(gname);
                            if b.array_arenas.contains(gname) {
                                let gidx = b.func.calls.len() as u32;
                                b.func.calls.push(CallExtra {
                                    callee: "arena_get".to_string(),
                                    args: vec![gv, flat_iv],
                                    inout_slots: Vec::new(),
                                });
                                return (
                                    b.emit(OpCode::Call, IrType::I64, 0, gidx, 0),
                                    IrType::I64,
                                );
                            }
                            return (b.emit(OpCode::ArrayGet, ety, 0, gv, flat_iv), ety);
                        }
                    }
                }
                let (gv, _) = lower_expr(b, receiver);
                let cidx = b.func.calls.len() as u32;
                b.func.calls.push(CallExtra {
                    callee: "tensor_get".to_string(),
                    args: vec![gv, rv_i, cv_i],
                    inout_slots: Vec::new(),
                });
                return (b.emit(OpCode::Call, IrType::F64, 0, cidx, 0), IrType::F64);
            }
            (b.const_int(0), IrType::I64)
        }
        Expr::Slice { .. } => {
            let _ = lower_expr_to_temp_struct(b, expr);
            (b.const_int(0), IrType::I64)
        }
        Expr::DynamicField { receiver, .. } => lower_expr(b, receiver),
        Expr::Index {
            receiver, index, ..
        } => {
            if let Expr::Path { segments, .. } = receiver.as_ref() {
                if segments.len() == 1 {
                    let rname = &segments[0];
                    if let Some(sname) = b.struct_locals.get(rname).cloned() {
                        if matches!(sname.as_str(), "__Slice_i64" | "__Slice_f64") {
                            let ety = if sname == "__Slice_f64" {
                                IrType::F64
                            } else {
                                IrType::I64
                            };
                            let (bv, _) = b.read_var(&format!("{rname}__f_base"));
                            let (ov, _) = b.read_var(&format!("{rname}__f_off"));
                            let (iv, _) = lower_expr(b, index);
                            let eff = b.emit(OpCode::Add, IrType::I64, 0, ov, iv);
                            return (b.emit(OpCode::ArrayGet, ety, 0, bv, eff), ety);
                        }
                        if sname == "__BoundedVec_i64" {
                            let (bv, _) = b.read_var(&format!("{rname}__f_buf"));
                            let (iv, _) = lower_expr(b, index);
                            let gidx = b.func.calls.len() as u32;
                            b.func.calls.push(CallExtra {
                                callee: "arena_get".to_string(),
                                args: vec![bv, iv],
                                inout_slots: Vec::new(),
                            });
                            return (b.emit(OpCode::Call, IrType::I64, 0, gidx, 0), IrType::I64);
                        }
                        if let Some((et_str, lanes)) = parse_simd_sroa_name(&sname) {
                            let ety = if et_str == "f64" {
                                IrType::F64
                            } else {
                                IrType::I64
                            };
                            if let Some(k) = eval_const_i64_ir(b, index) {
                                if k >= 0 && (k as usize) < lanes {
                                    return b.read_var(&format!("{rname}__f_x{k}"));
                                }
                            }
                            let mut vals = Vec::with_capacity(lanes);
                            for i in 0..lanes {
                                vals.push(b.read_var(&format!("{rname}__f_x{i}")).0);
                            }
                            let aidx = b.func.arrays.len() as u32;
                            b.func.arrays.push(vals);
                            let av = b.emit(
                                OpCode::ArrayLit,
                                IrType::Tensor,
                                u32::from(ety == IrType::F64),
                                aidx,
                                0,
                            );
                            let (iv, _) = lower_expr(b, index);
                            return (b.emit(OpCode::ArrayGet, ety, 0, av, iv), ety);
                        }
                    }
                }
                if segments.len() == 1 && b.array_arenas.contains(&segments[0]) {
                    let (rv, _) = b.read_var(&segments[0]);
                    let (iv, _) = lower_expr(b, index);
                    let gidx = b.func.calls.len() as u32;
                    b.func.calls.push(CallExtra {
                        callee: "arena_get".to_string(),
                        args: vec![rv, iv],
                        inout_slots: Vec::new(),
                    });
                    return (b.emit(OpCode::Call, IrType::I64, 0, gidx, 0), IrType::I64);
                }
                if segments.len() == 1 {
                    if let Some(&(_, ety)) = b.array_lens.get(&segments[0]) {
                        let (rv, _) = b.read_var(&segments[0]);
                        let (iv, _) = lower_expr(b, index);
                        return (b.emit(OpCode::ArrayGet, ety, 0, rv, iv), ety);
                    }
                } else if segments.len() == 2 {
                    if let Some(sname) = b.struct_locals.get(&segments[0]).cloned() {
                        if let Some(&(_, ety)) =
                            b.array_struct_fields.get(&(sname, segments[1].clone()))
                        {
                            let slot_name = format!("{}__f_{}", segments[0], segments[1]);
                            let (rv, _) = b.read_var(&slot_name);
                            let (iv, _) = lower_expr(b, index);
                            return (b.emit(OpCode::ArrayGet, ety, 0, rv, iv), ety);
                        }
                    }
                }
            } else if matches!(receiver.as_ref(), Expr::Slice { .. }) {
                if let Some(tmp_s) = lower_expr_to_temp_struct(b, receiver) {
                    let ety =
                        if b.struct_locals.get(&tmp_s).map(String::as_str) == Some("__Slice_f64") {
                            IrType::F64
                        } else {
                            IrType::I64
                        };
                    let (bv, _) = b.read_var(&format!("{tmp_s}__f_base"));
                    let (ov, _) = b.read_var(&format!("{tmp_s}__f_off"));
                    let (iv, _) = lower_expr(b, index);
                    let eff = b.emit(OpCode::Add, IrType::I64, 0, ov, iv);
                    return (b.emit(OpCode::ArrayGet, ety, 0, bv, eff), ety);
                }
            }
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
            (b.emit(OpCode::ArrayGet, elem_ty, 0, rv, iv), elem_ty)
        }
        Expr::StructInit {
            path, fields, base, ..
        } => {
            let mut tag = path.join(".");
            if tag.is_empty() {
                if let Some(be) = base.as_deref() {
                    if let Some(lname) = infer_expr_layout(b, None, be) {
                        tag = lname;
                    }
                }
            }
            if let Some(&(tag_id, has_payload)) = b.tagged_enum_variants.get(&tag) {
                if has_payload {
                    let payload = if let Some((_, fexpr)) = fields.first() {
                        lower_expr(b, fexpr).0
                    } else {
                        b.const_int(0)
                    };
                    return (pack_enum_payload(b, payload, tag_id), IrType::I64);
                } else {
                    return (b.const_int(tag_id & 0xFF), IrType::I64);
                }
            }
            if let Some(layout) = b.layout_types.get(&tag).cloned() {
                let base_word = base.as_deref().map(|be| lower_expr(b, be).0);
                let mut acc = b.const_int(0);
                for lf in &layout.fields {
                    let fval = if let Some((_, fexpr)) = fields.iter().find(|(n, _)| n == &lf.name)
                    {
                        lower_expr(b, fexpr).0
                    } else if let Some(bw) = base_word {
                        lower_layout_field_get(b, bw, &tag, &lf.name)
                            .unwrap_or_else(|| b.const_int(lf.default_val))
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
                if layout.is_big_endian && matches!(layout.bits, 16 | 32 | 64) {
                    acc = emit_bswap(b, acc, layout.bits);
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
            if let Expr::Path { segments, .. } = receiver.as_ref() {
                if segments.len() == 1 && b.tuple_locals.contains_key(&segments[0]) {
                    return b.read_var(&format!("{}__t_{field}", segments[0]));
                }
                if segments.len() == 1 && b.struct_locals.contains_key(&segments[0]) {
                    if let Some(sname) = b.struct_locals.get(&segments[0]) {
                        if parse_simd_sroa_name(sname).is_some() {
                            if let Some(swiz) = simd_swizzle_lanes(field) {
                                if swiz.len() == 1 {
                                    return b.read_var(&format!("{}__f_x{}", segments[0], swiz[0]));
                                }
                            }
                        }
                    }
                    return b.read_var(&format!("{}__f_{field}", segments[0]));
                }
            }
            if let Expr::Tuple { elements, .. } = receiver.as_ref() {
                if let Ok(idx) = field.parse::<usize>() {
                    if let Some(el) = elements.get(idx) {
                        return lower_expr(b, el);
                    }
                }
            }
            if let Some(elem_tys) = infer_tuple_return_types(b, receiver) {
                if let Ok(idx) = field.parse::<usize>() {
                    if idx < elem_tys.len() {
                        let tmp = format!("__tmp_tup_{}", b.func.num_locals);
                        let mut dest_slots = Vec::with_capacity(elem_tys.len());
                        for (i, &ety) in elem_tys.iter().enumerate() {
                            let init_v = if ety == IrType::F64 {
                                b.const_float(0.0)
                            } else {
                                b.const_int(0)
                            };
                            let sname = format!("{tmp}__t_{i}");
                            b.alloc_slot(&sname, ety, init_v);
                            let &(slot, _) = b.locals.get(&sname).unwrap();
                            dest_slots.push((i.to_string(), slot, ety));
                        }
                        if try_lower_expr_into_struct_slots(b, receiver, &dest_slots) {
                            return b.read_var(&format!("{tmp}__t_{idx}"));
                        }
                    }
                }
            }
            if let Expr::StructInit {
                path,
                fields,
                base,
                span,
                ..
            } = receiver.as_ref()
            {
                if (path.len() == 1 && b.scalar_structs.contains_key(&path[0])) || base.is_some() {
                    if let Some((_, fexpr)) = fields.iter().find(|(n, _)| n == field) {
                        return lower_expr(b, fexpr);
                    }
                    if let Some(be) = base.as_deref() {
                        return lower_expr(
                            b,
                            &Expr::FieldAccess {
                                receiver: Box::new(be.clone()),
                                field: field.clone(),
                                span: *span,
                            },
                        );
                    }
                }
            }
            if let Some(tmp_var) = lower_expr_to_temp_struct(b, receiver) {
                if let Some(sname) = b.struct_locals.get(&tmp_var) {
                    if parse_simd_sroa_name(sname).is_some() {
                        if let Some(swiz) = simd_swizzle_lanes(field) {
                            if swiz.len() == 1 {
                                return b.read_var(&format!("{tmp_var}__f_x{}", swiz[0]));
                            }
                        }
                    }
                }
                return b.read_var(&format!("{tmp_var}__f_{field}"));
            }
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
                if !b.locals.contains_key(&segments[0]) {
                    if segments[0] == "None" {
                        return (b.const_int(0), IrType::I64);
                    }
                    if let Some(cexpr) = b.consts.get(&segments[0]).cloned() {
                        return lower_expr(b, &cexpr);
                    }
                }
                b.read_var(&segments[0])
            } else {
                let joined = segments.join(".");
                if let Some(&tag_id) = b.unit_enum_tags.get(&joined) {
                    return (b.const_int(tag_id), IrType::I64);
                }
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
                // Scalarized flat struct field access `p.x`!
                if segments.len() == 2 && b.struct_locals.contains_key(&segments[0]) {
                    if let Some(sname) = b.struct_locals.get(&segments[0]) {
                        if parse_simd_sroa_name(sname).is_some() {
                            if let Some(swiz) = simd_swizzle_lanes(&segments[1]) {
                                if swiz.len() == 1 {
                                    return b.read_var(&format!("{}__f_x{}", segments[0], swiz[0]));
                                }
                            }
                        }
                    }
                    return b.read_var(&format!("{}__f_{}", segments[0], segments[1]));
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
        Expr::EmbedFile { path, .. } => {
            let contents = std::fs::read_to_string(path).unwrap_or_default();
            let sidx = b.intern_str(&contents);
            (
                b.emit(OpCode::ConstStr, IrType::Str, 0, sidx, 0),
                IrType::Str,
            )
        }
        Expr::OrElse { expr, fallback, .. } => {
            let (packed, pty) = lower_expr(b, expr);
            if pty != IrType::I64 {
                return (packed, pty);
            }
            let is_ok = tagged_is_ok(b, packed);
            let res_slot = b.func.num_locals;
            b.func.num_locals += 1;
            let ok_bb = b.new_block("or_ok");
            let err_bb = b.new_block("or_err");
            let merge_bb = b.new_block("or_merge");
            let br_idx = b.func.branches.len() as u32;
            b.func.branches.push(BranchExtra {
                cond: is_ok,
                then_bb: ok_bb,
                else_bb: err_bb,
            });
            b.emit(OpCode::BranchIf, IrType::Void, 0, br_idx, 0);

            b.cur_bb = ok_bb;
            let ok_val = unpack_tagged_signed(b, packed);
            b.emit(OpCode::Move, IrType::I64, 0, res_slot, ok_val);
            b.emit(OpCode::Jump, IrType::Void, 0, merge_bb, 0);

            b.cur_bb = err_bb;
            if let Some((last, prefix)) = fallback.split_last() {
                lower_stmts(b, prefix);
                if !b.is_terminated(b.cur_bb) {
                    if let Stmt::Expr { expr: fb_expr, .. } = last {
                        let (fv, _) = lower_expr(b, fb_expr);
                        b.emit(OpCode::Move, IrType::I64, 0, res_slot, fv);
                        b.emit(OpCode::Jump, IrType::Void, 0, merge_bb, 0);
                    } else {
                        lower_stmts(b, std::slice::from_ref(last));
                        if !b.is_terminated(b.cur_bb) {
                            let z = b.const_int(0);
                            b.emit(OpCode::Move, IrType::I64, 0, res_slot, z);
                            b.emit(OpCode::Jump, IrType::Void, 0, merge_bb, 0);
                        }
                    }
                }
            } else {
                let z = b.const_int(0);
                b.emit(OpCode::Move, IrType::I64, 0, res_slot, z);
                b.emit(OpCode::Jump, IrType::Void, 0, merge_bb, 0);
            }

            b.cur_bb = merge_bb;
            let out = b.emit(OpCode::Move, IrType::I64, 1, res_slot, 0);
            (out, IrType::I64)
        }
        Expr::Try { inner, .. } => {
            let (packed, pty) = lower_expr(b, inner);
            if pty != IrType::I64 {
                return (packed, pty);
            }
            let is_ok = tagged_is_ok(b, packed);
            let ok_bb = b.new_block("try_ok");
            let err_bb = b.new_block("try_err");
            let br_idx = b.func.branches.len() as u32;
            b.func.branches.push(BranchExtra {
                cond: is_ok,
                then_bb: ok_bb,
                else_bb: err_bb,
            });
            b.emit(OpCode::BranchIf, IrType::Void, 0, br_idx, 0);

            b.cur_bb = err_bb;
            emit_active_errdefers(b);
            emit_active_defers(b);
            b.emit(OpCode::Ret, IrType::I64, 0, packed, 0);

            b.cur_bb = ok_bb;
            (unpack_tagged_signed(b, packed), IrType::I64)
        }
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
        Expr::MatchExpr {
            scrutinee, arms, ..
        } => {
            let (scrut_v, scrut_ty) = lower_expr(b, scrutinee);
            let res_slot = b.func.num_locals;
            b.func.num_locals += 1;
            let merge_bb = b.new_block("match_expr_merge");
            let mut res_ty = IrType::I64;

            for (idx, arm) in arms.iter().enumerate() {
                let arm_bb = b.new_block(format!("match_expr_arm_{idx}"));
                let next_bb = b.new_block(format!("match_expr_next_{idx}"));

                if let Some(cond) = emit_pattern_cond(b, &arm.pattern, scrut_v) {
                    let br_idx = b.func.branches.len() as u32;
                    b.func.branches.push(BranchExtra {
                        cond,
                        then_bb: arm_bb,
                        else_bb: next_bb,
                    });
                    b.emit(OpCode::BranchIf, IrType::Void, 0, br_idx, 0);
                } else {
                    b.emit(OpCode::Jump, IrType::Void, 0, arm_bb, 0);
                }

                let saved_locals = b.locals.clone();
                let saved_slots = b.slot_values.clone();
                b.cur_bb = arm_bb;

                match &arm.pattern {
                    Pattern::Ident(bind_name, _) => {
                        b.alloc_slot(bind_name, scrut_ty, scrut_v);
                    }
                    Pattern::Variant { path, bindings, .. } => {
                        let tag_name = path.join(".");
                        if matches!(tag_name.as_str(), "Ok" | "Err" | "Some") {
                            if let Some(bind_name) = bindings.first() {
                                let payload = unpack_tagged_signed(b, scrut_v);
                                b.alloc_slot(bind_name, IrType::I64, payload);
                            }
                        } else if let Some(&(_, has_payload)) =
                            b.tagged_enum_variants.get(&tag_name)
                        {
                            if has_payload {
                                if let Some(bind_name) = bindings.first() {
                                    let payload = unpack_enum_payload_signed(b, scrut_v);
                                    b.alloc_slot(bind_name, IrType::I64, payload);
                                }
                            }
                        } else if tag_name != "None" && !b.unit_enum_tags.contains_key(&tag_name) {
                            for field_name in bindings {
                                let fidx = b.intern_str(field_name);
                                let fv = b.emit(OpCode::FieldGet, IrType::F64, 0, scrut_v, fidx);
                                b.alloc_slot(field_name, IrType::F64, fv);
                            }
                        }
                    }
                    Pattern::BitString { segments, .. } => {
                        let mut rem_shift: u32 = segments.iter().map(|s| s.width).sum();
                        for seg in segments {
                            rem_shift -= seg.width;
                            if let apsis_core::ast::BitPatKind::Bind(bind_name) = &seg.kind {
                                let extracted = extract_bit_seg(b, scrut_v, rem_shift, seg.width);
                                b.alloc_slot(bind_name, IrType::I64, extracted);
                            }
                        }
                    }
                    _ => {}
                }

                if let Some(guard) = &arm.guard {
                    let body_bb = b.new_block(format!("match_expr_guard_ok_{idx}"));
                    let (gcond, _) = lower_expr(b, guard);
                    let br_idx = b.func.branches.len() as u32;
                    b.func.branches.push(BranchExtra {
                        cond: gcond,
                        then_bb: body_bb,
                        else_bb: next_bb,
                    });
                    b.emit(OpCode::BranchIf, IrType::Void, 0, br_idx, 0);
                    b.cur_bb = body_bb;
                }

                if let Some((last, init_stmts)) = arm.body.split_last() {
                    if !init_stmts.is_empty() {
                        lower_stmts(b, init_stmts);
                    }
                    if !b.is_terminated(b.cur_bb) {
                        match last {
                            Stmt::Expr { expr, .. } => {
                                let (av, aty) = lower_expr(b, expr);
                                res_ty = aty;
                                b.emit(OpCode::Move, aty, 0, res_slot, av);
                            }
                            _ => lower_stmts(b, std::slice::from_ref(last)),
                        }
                    }
                }
                if !b.is_terminated(b.cur_bb) {
                    b.emit(OpCode::Jump, IrType::Void, 0, merge_bb, 0);
                }

                b.locals = saved_locals;
                b.slot_values = saved_slots;
                b.cur_bb = next_bb;
            }

            if !b.is_terminated(b.cur_bb) {
                let zero = b.const_int(0);
                b.emit(OpCode::Move, res_ty, 0, res_slot, zero);
                b.emit(OpCode::Jump, IrType::Void, 0, merge_bb, 0);
            }
            b.cur_bb = merge_bb;
            reload_slots(b);
            let out = b.emit(OpCode::Move, res_ty, 1, res_slot, 0);
            (out, res_ty)
        }
        Expr::MethodCall {
            receiver,
            method,
            args,
            span,
        } => {
            if let Some(res) = try_lower_builtin_method_call(b, receiver, method, args) {
                return res;
            }
            // Static dispatch for `impl Type { fn method(...) }` and `impl Trait for Type`!
            let recv_type_name = match receiver.as_ref() {
                Expr::Path { segments, .. } if segments.len() == 1 => b
                    .struct_locals
                    .get(&segments[0])
                    .or_else(|| b.local_layouts.get(&segments[0]))
                    .or_else(|| b.local_type_names.get(&segments[0]))
                    .cloned(),
                Expr::StructInit { path, .. } if path.len() == 1 => Some(path[0].clone()),
                Expr::Call { callee, .. } => match callee.as_ref() {
                    Expr::Path { segments, .. }
                        if segments.len() == 1 && b.distinct_types.contains_key(&segments[0]) =>
                    {
                        Some(segments[0].clone())
                    }
                    _ => infer_struct_return_type(b, receiver)
                        .or_else(|| infer_expr_layout(b, None, receiver)),
                },
                Expr::MethodCall { .. } => infer_struct_return_type(b, receiver)
                    .or_else(|| infer_expr_layout(b, None, receiver)),
                _ => None,
            };
            if let Some(tname) = recv_type_name {
                if let Some((mangled, self_is_inout)) =
                    b.impl_methods.get(&(tname, method.clone())).cloned()
                {
                    let recv_expr = if matches!(
                        receiver.as_ref(),
                        Expr::Call { .. } | Expr::MethodCall { .. }
                    ) && infer_struct_return_type(b, receiver).is_some()
                    {
                        if let Some(tmp_var) = lower_expr_to_temp_struct(b, receiver) {
                            Expr::Path {
                                segments: vec![tmp_var],
                                span: *span,
                            }
                        } else {
                            (**receiver).clone()
                        }
                    } else {
                        (**receiver).clone()
                    };
                    let mut call_args = Vec::with_capacity(1 + args.len());
                    call_args.push(CallArg {
                        label: None,
                        mode: if self_is_inout {
                            ArgMode::Inout
                        } else {
                            ArgMode::Let
                        },
                        expr: recv_expr,
                        span: *span,
                    });
                    call_args.extend(args.iter().cloned());
                    return lower_expr(
                        b,
                        &Expr::Call {
                            callee: Box::new(Expr::Path {
                                segments: vec![mangled],
                                span: *span,
                            }),
                            type_args: Vec::new(),
                            args: call_args,
                            span: *span,
                        },
                    );
                }
            }
            // Uniform Function Call Syntax (UFCS): `x.free_fn(a, b)` -> `free_fn(x, a, b)`
            // when `method` is not a built-in trust/result method and matches a free function or builtin!
            if !matches!(
                method.as_str(),
                "verify_or"
                    | "sanitize"
                    | "sanitize_with"
                    | "declassify"
                    | "raw"
                    | "is_ok"
                    | "is_some"
                    | "is_err"
                    | "is_none"
                    | "unwrap_or"
                    | "unwrap_err_or"
            ) && (b.user_fns.contains_key(method)
                || b.fn_ret_types.contains_key(method)
                || matches!(
                    method.as_str(),
                    "freeze"
                        | "len"
                        | "println"
                        | "print"
                        | "bswap16"
                        | "bswap32"
                        | "bswap64"
                        | "str_len"
                        | "str_eq"
                        | "str_starts_with"
                        | "str_contains"
                        | "str_parse_i64"
                        | "str_byte_at"
                        | "arena_push"
                        | "arena_get"
                        | "arena_set"
                        | "arena_len"
                        | "arena_cap"
                        | "arena_reset"
                ))
            {
                let first_mode = b
                    .user_fns
                    .get(method)
                    .and_then(|f| f.params.first())
                    .map(|p| match p.mode {
                        ParamMode::Inout => ArgMode::Inout,
                        ParamMode::Take => ArgMode::Take,
                        ParamMode::Let | ParamMode::Mut => ArgMode::Let,
                    })
                    .unwrap_or_else(|| {
                        if matches!(method.as_str(), "arena_push" | "arena_set" | "arena_reset") {
                            ArgMode::Inout
                        } else {
                            ArgMode::Let
                        }
                    });
                let recv_expr = if matches!(
                    receiver.as_ref(),
                    Expr::Call { .. }
                        | Expr::MethodCall { .. }
                        | Expr::Binary {
                            op: BinOp::DotAdd | BinOp::DotSub | BinOp::DotMul | BinOp::DotDiv,
                            ..
                        }
                ) && infer_struct_return_type(b, receiver).is_some()
                {
                    if let Some(tmp_var) = lower_expr_to_temp_struct(b, receiver) {
                        Expr::Path {
                            segments: vec![tmp_var],
                            span: *span,
                        }
                    } else {
                        (**receiver).clone()
                    }
                } else {
                    (**receiver).clone()
                };
                let mut call_args = Vec::with_capacity(1 + args.len());
                call_args.push(CallArg {
                    label: None,
                    mode: first_mode,
                    expr: recv_expr,
                    span: *span,
                });
                call_args.extend(args.iter().cloned());
                return lower_expr(
                    b,
                    &Expr::Call {
                        callee: Box::new(Expr::Path {
                            segments: vec![method.clone()],
                            span: *span,
                        }),
                        type_args: Vec::new(),
                        args: call_args,
                        span: *span,
                    },
                );
            }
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
                            default: None,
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
                                default: None,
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
                                is_ghost: false,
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
            if method == "raw" && args.is_empty() {
                return (recv_v, recv_ty);
            }
            if matches!(method.as_str(), "is_ok" | "is_some") && args.is_empty() {
                return (tagged_is_ok(b, recv_v), IrType::Bool);
            }
            if matches!(method.as_str(), "is_err" | "is_none") && args.is_empty() {
                let ok = tagged_is_ok(b, recv_v);
                return (b.emit(OpCode::Not, IrType::Bool, 0, ok, 0), IrType::Bool);
            }
            if matches!(method.as_str(), "unwrap_or" | "unwrap_err_or") && args.len() == 1 {
                let want_ok = method == "unwrap_or";
                let is_ok = tagged_is_ok(b, recv_v);
                let res_slot = b.func.num_locals;
                b.func.num_locals += 1;
                let ok_bb = b.new_block("unwrap_ok");
                let fb_bb = b.new_block("unwrap_fb");
                let merge_bb = b.new_block("unwrap_merge");
                let br_idx = b.func.branches.len() as u32;
                b.func.branches.push(BranchExtra {
                    cond: is_ok,
                    then_bb: if want_ok { ok_bb } else { fb_bb },
                    else_bb: if want_ok { fb_bb } else { ok_bb },
                });
                b.emit(OpCode::BranchIf, IrType::Void, 0, br_idx, 0);

                b.cur_bb = ok_bb;
                let unpacked = unpack_tagged_signed(b, recv_v);
                b.emit(OpCode::Move, IrType::I64, 0, res_slot, unpacked);
                b.emit(OpCode::Jump, IrType::Void, 0, merge_bb, 0);

                b.cur_bb = fb_bb;
                let (fb_v, _) = lower_expr(b, &args[0].expr);
                b.emit(OpCode::Move, IrType::I64, 0, res_slot, fb_v);
                b.emit(OpCode::Jump, IrType::Void, 0, merge_bb, 0);

                b.cur_bb = merge_bb;
                let out = b.emit(OpCode::Move, IrType::I64, 1, res_slot, 0);
                return (out, IrType::I64);
            }
            (recv_v, IrType::I64)
        }
        Expr::Call {
            callee,
            type_args,
            args,
            ..
        } => {
            let callee_name = match callee.as_ref() {
                Expr::Path { segments, .. } => segments.join("."),
                _ => String::new(),
            };

            if matches!(callee_name.as_str(), "forall" | "exists") && args.len() == 3 {
                if let Expr::Closure { params, body, .. } = &args[2].expr {
                    if let Some(bvar) = params.first() {
                        let is_all = callee_name == "forall";
                        let (lo_v, _) = lower_expr(b, &args[0].expr);
                        let (hi_v, _) = lower_expr(b, &args[1].expr);
                        let saved_var = b.locals.get(bvar).copied();
                        let idx_slot = b.alloc_slot(bvar, IrType::I64, lo_v);
                        let end_name = format!("__quant_hi_{}", b.func.num_locals);
                        b.alloc_slot(&end_name, IrType::I64, hi_v);
                        let res_name = format!("__quant_res_{}", b.func.num_locals);
                        let init_res =
                            b.emit(OpCode::ConstBool, IrType::Bool, 0, u32::from(is_all), 0);
                        let res_slot = b.alloc_slot(&res_name, IrType::Bool, init_res);

                        let hdr_bb = b.new_block("quant_hdr");
                        let body_bb = b.new_block("quant_body");
                        let step_bb = b.new_block("quant_step");
                        let short_bb = b.new_block("quant_short");
                        let exit_bb = b.new_block("quant_exit");
                        b.emit(OpCode::Jump, IrType::Void, 0, hdr_bb, 0);

                        b.cur_bb = hdr_bb;
                        reload_slots(b);
                        let (cur_i, _) = b.read_var(bvar);
                        let (cur_hi, _) = b.read_var(&end_name);
                        let in_bounds = b.emit(OpCode::Lt, IrType::Bool, 0, cur_i, cur_hi);
                        let br1 = b.func.branches.len() as u32;
                        b.func.branches.push(BranchExtra {
                            cond: in_bounds,
                            then_bb: body_bb,
                            else_bb: exit_bb,
                        });
                        b.emit(OpCode::BranchIf, IrType::Void, 0, br1, 0);

                        b.cur_bb = body_bb;
                        reload_slots(b);
                        let (pv, _) = lower_expr(b, body);
                        let br2 = b.func.branches.len() as u32;
                        b.func.branches.push(BranchExtra {
                            cond: pv,
                            then_bb: if is_all { step_bb } else { short_bb },
                            else_bb: if is_all { short_bb } else { step_bb },
                        });
                        b.emit(OpCode::BranchIf, IrType::Void, 0, br2, 0);

                        b.cur_bb = short_bb;
                        let short_val =
                            b.emit(OpCode::ConstBool, IrType::Bool, 0, u32::from(!is_all), 0);
                        b.emit(OpCode::Move, IrType::Bool, 0, res_slot, short_val);
                        b.slot_values.insert(res_slot, short_val);
                        b.emit(OpCode::Jump, IrType::Void, 0, exit_bb, 0);

                        b.cur_bb = step_bb;
                        reload_slots(b);
                        let (cur_i2, _) = b.read_var(bvar);
                        let one = b.const_int(1);
                        let next_i = b.emit(OpCode::Add, IrType::I64, 0, cur_i2, one);
                        b.emit(OpCode::Move, IrType::I64, 0, idx_slot, next_i);
                        b.slot_values.insert(idx_slot, next_i);
                        b.emit(OpCode::Jump, IrType::Void, 0, hdr_bb, 0);

                        b.cur_bb = exit_bb;
                        match saved_var {
                            Some(old) => {
                                b.locals.insert(bvar.clone(), old);
                            }
                            None => {
                                b.locals.remove(bvar);
                            }
                        }
                        b.locals.remove(&end_name);
                        reload_slots(b);
                        let (out, _) = b.read_var(&res_name);
                        b.locals.remove(&res_name);
                        return (out, IrType::Bool);
                    }
                }
            }

            if let Some(res) = try_lower_builtin_call(b, &callee_name, type_args, args) {
                return res;
            }

            if matches!(callee_name.as_str(), "unreachable" | "proof_hole") && args.is_empty() {
                return (b.const_int(0), IrType::Void);
            }
            if callee_name == "freeze" && args.len() == 1 {
                return lower_expr(b, &args[0].expr);
            }

            if callee_name.starts_with("__bitset_lit.") {
                if args.is_empty() {
                    return (b.const_int(0), IrType::I64);
                }
                let one = b.const_int(1);
                let mut acc: Option<ValueId> = None;
                for a in args {
                    let (ev, _) = lower_expr(b, &a.expr);
                    let bit = b.emit(OpCode::Shl, IrType::I64, 0, one, ev);
                    acc = Some(match acc {
                        None => bit,
                        Some(prev) => b.emit(OpCode::BitOr, IrType::I64, 0, prev, bit),
                    });
                }
                return (acc.unwrap_or_else(|| b.const_int(0)), IrType::I64);
            }

            if callee_name == "ord" && args.len() == 1 {
                let (v, ty) = lower_expr(b, &args[0].expr);
                if ty == IrType::Bool {
                    let res_slot = b.func.num_locals;
                    b.func.num_locals += 1;
                    let t_bb = b.new_block("ord_true");
                    let f_bb = b.new_block("ord_false");
                    let m_bb = b.new_block("ord_merge");
                    let br = b.func.branches.len() as u32;
                    b.func.branches.push(BranchExtra {
                        cond: v,
                        then_bb: t_bb,
                        else_bb: f_bb,
                    });
                    b.emit(OpCode::BranchIf, IrType::Void, 0, br, 0);
                    b.cur_bb = t_bb;
                    let one = b.const_int(1);
                    b.emit(OpCode::Move, IrType::I64, 0, res_slot, one);
                    b.emit(OpCode::Jump, IrType::Void, 0, m_bb, 0);
                    b.cur_bb = f_bb;
                    let zero = b.const_int(0);
                    b.emit(OpCode::Move, IrType::I64, 0, res_slot, zero);
                    b.emit(OpCode::Jump, IrType::Void, 0, m_bb, 0);
                    b.cur_bb = m_bb;
                    return (
                        b.emit(OpCode::Move, IrType::I64, 1, res_slot, 0),
                        IrType::I64,
                    );
                }
                return (v, IrType::I64);
            }
            if callee_name == "succ" && args.len() == 1 {
                let (v, _) = lower_expr(b, &args[0].expr);
                let one = b.const_int(1);
                return (b.emit(OpCode::Add, IrType::I64, 0, v, one), IrType::I64);
            }
            if callee_name == "pred" && args.len() == 1 {
                let (v, _) = lower_expr(b, &args[0].expr);
                let one = b.const_int(1);
                return (b.emit(OpCode::Sub, IrType::I64, 0, v, one), IrType::I64);
            }
            if matches!(callee_name.as_str(), "low" | "high") && args.len() == 1 {
                let is_low = callee_name == "low";
                if let Expr::Index {
                    receiver: irecv,
                    index: iidx,
                    ..
                } = &args[0].expr
                {
                    if matches!(
                        irecv.as_ref(),
                        Expr::Path { segments, .. } if segments.len() == 1 && segments[0] == "Fin" && !b.locals.contains_key("Fin")
                    ) {
                        if let Some(n) = eval_const_i64_ir(b, iidx) {
                            return (
                                b.const_int(if is_low { 0 } else { (n - 1).max(0) }),
                                IrType::I64,
                            );
                        }
                    }
                }
                if let Expr::Path { segments, .. } = &args[0].expr {
                    if segments.len() == 1 && !b.locals.contains_key(&segments[0]) {
                        let tname = &segments[0];
                        if tname == "char" {
                            return (b.const_int(if is_low { 0 } else { 0x10FFFF }), IrType::I64);
                        }
                        if let Some(&cnt) = b.enum_variant_counts.get(tname) {
                            let v = if is_low { 0 } else { (cnt as i64) - 1 };
                            return (b.const_int(v), IrType::I64);
                        }
                        if let Some((lo_e, hi_e)) = b.alias_refinements.get(tname).cloned() {
                            return lower_expr(b, if is_low { &lo_e } else { &hi_e });
                        }
                        if let Some((lo, hi)) = apsis_core::checker::bounded_int_min_max_i64(tname)
                        {
                            return (b.const_int(if is_low { lo } else { hi }), IrType::I64);
                        }
                    }
                }
                if is_low {
                    return (b.const_int(0), IrType::I64);
                }
                match &args[0].expr {
                    Expr::Path { segments, .. } if segments.len() == 1 => {
                        let vname = &segments[0];
                        if let Some(&(n, _)) = b.array_lens.get(vname) {
                            return (b.const_int((n as i64) - 1), IrType::I64);
                        }
                        if let Some(en) = b
                            .local_type_names
                            .get(vname)
                            .and_then(|s| s.strip_prefix("EnumArray:"))
                        {
                            let cnt = b.enum_variant_counts.get(en).copied().unwrap_or(1);
                            return (b.const_int((cnt as i64) - 1), IrType::I64);
                        }
                        if b.array_arenas.contains(vname) {
                            let (av, _) = b.read_var(vname);
                            let lidx = b.func.calls.len() as u32;
                            b.func.calls.push(CallExtra {
                                callee: "arena_len".to_string(),
                                args: vec![av],
                                inout_slots: Vec::new(),
                            });
                            let lv = b.emit(OpCode::Call, IrType::I64, 0, lidx, 0);
                            let one = b.const_int(1);
                            return (b.emit(OpCode::Sub, IrType::I64, 0, lv, one), IrType::I64);
                        }
                    }
                    Expr::ArrayLit { elements, .. } => {
                        return (b.const_int((elements.len() as i64) - 1), IrType::I64);
                    }
                    Expr::EnumArrayLit { entries, .. } => {
                        return (b.const_int((entries.len() as i64) - 1), IrType::I64);
                    }
                    _ => {}
                }
                return (b.const_int(0), IrType::I64);
            }

            if matches!(callee_name.as_str(), "bswap16" | "bswap32" | "bswap64") && args.len() == 1
            {
                let (v, _) = lower_expr(b, &args[0].expr);
                let bits = match callee_name.as_str() {
                    "bswap16" => 16,
                    "bswap32" => 32,
                    _ => 64,
                };
                return (emit_bswap(b, v, bits), IrType::I64);
            }

            if callee_name == "with_ancilla" && args.len() == 1 {
                if let Expr::Closure { params, body, .. } = &args[0].expr {
                    if let Some(p) = params.first() {
                        // 1. Allocate scratch ancilla qubit in |0>
                        let alloc_idx = b.func.calls.len() as u32;
                        b.func.calls.push(CallExtra {
                            callee: "alloc_zero_qubit".to_string(),
                            args: Vec::new(),
                            inout_slots: Vec::new(),
                        });
                        let anc_val = b.emit(OpCode::EffectCall, IrType::I64, 0, alloc_idx, 0);
                        let prev_binding = b.locals.get(p).copied();
                        let anc_slot = b.alloc_slot(p, IrType::I64, anc_val);

                        // 2. Forward pass: lower closure body
                        match body.as_ref() {
                            Expr::Block { stmts, .. } => {
                                lower_stmts(b, stmts);
                                // 3. Automatic reverse-order adjoint uncomputation
                                let inv_stmts: Vec<Stmt> =
                                    stmts.iter().rev().map(invert_stmt).collect();
                                lower_stmts(b, &inv_stmts);
                            }
                            other => {
                                let _ = lower_expr(b, other);
                                let inv = invert_expr(other);
                                let _ = lower_expr(b, &inv);
                            }
                        }

                        // 4. Verify & release disentangled ancilla qubit back to |0>
                        let anc_cur = b.emit(OpCode::Move, IrType::I64, 1, anc_slot, 0);
                        let free_idx = b.func.calls.len() as u32;
                        b.func.calls.push(CallExtra {
                            callee: "uncompute_zero_qubit".to_string(),
                            args: vec![anc_cur],
                            inout_slots: Vec::new(),
                        });
                        let _ = b.emit(OpCode::EffectCall, IrType::Void, 0, free_idx, 0);

                        if let Some(prev) = prev_binding {
                            b.locals.insert(p.clone(), prev);
                        } else {
                            b.locals.remove(p);
                        }
                        return (b.const_int(0), IrType::Void);
                    }
                }
            }

            if matches!(callee_name.as_str(), "Ok" | "Some") && args.len() == 1 {
                let (v, vty) = lower_expr(b, &args[0].expr);
                return pack_tagged(b, v, vty, 1);
            }
            if callee_name == "Err" && args.len() == 1 {
                let (v, vty) = lower_expr(b, &args[0].expr);
                return pack_tagged(b, v, vty, 0);
            }
            if b.distinct_types.contains_key(&callee_name) && args.len() == 1 {
                return lower_expr(b, &args[0].expr);
            }

            if let Some(inlined) = try_inline_inout_call(b, &callee_name, args) {
                return inlined;
            }

            if matches!(callee_name.as_str(), "len" | "__index_len") && args.len() == 1 {
                if callee_name == "len" && is_bitset_expr(b, &args[0].expr) {
                    let (wv, _) = lower_expr(b, &args[0].expr);
                    return (emit_popcount_i64(b, wv), IrType::I64);
                }
                if let Expr::Path { segments, .. } = &args[0].expr {
                    if segments.len() == 1 {
                        if let Some(sname) = b.struct_locals.get(&segments[0]).cloned() {
                            if matches!(
                                sname.as_str(),
                                "__Slice_i64" | "__Slice_f64" | "__BoundedVec_i64"
                            ) {
                                return b.read_var(&format!("{}__f_len", segments[0]));
                            }
                            if let Some((_, lanes)) = parse_simd_sroa_name(&sname) {
                                return (b.const_int(lanes as i64), IrType::I64);
                            }
                        }
                        if let Some(&(rows, cols)) = b.grid_dims.get(&segments[0]) {
                            return (b.const_int((rows * cols) as i64), IrType::I64);
                        }
                        if let Some(&(n, _)) = b.array_lens.get(&segments[0]) {
                            return (b.const_int(n as i64), IrType::I64);
                        }
                    }
                    if segments.len() == 1 && b.array_arenas.contains(&segments[0]) {
                        let (av, _) = b.read_var(&segments[0]);
                        let lidx = b.func.calls.len() as u32;
                        b.func.calls.push(CallExtra {
                            callee: "arena_len".to_string(),
                            args: vec![av],
                            inout_slots: Vec::new(),
                        });
                        return (b.emit(OpCode::Call, IrType::I64, 0, lidx, 0), IrType::I64);
                    }
                    if segments.len() == 1 {
                        if let Some(&(n, _)) = b.array_lens.get(&segments[0]) {
                            return (b.const_int(n as i64), IrType::I64);
                        }
                        if let Some(s) = b.str_lits.get(&segments[0]) {
                            return (b.const_int(s.len() as i64), IrType::I64);
                        }
                        if let Some(tname) = b.local_type_names.get(&segments[0]).cloned() {
                            if let Some(en) = tname.strip_prefix("EnumArray:") {
                                if let Some(&cnt) = b.enum_variant_counts.get(en) {
                                    return (b.const_int(cnt as i64), IrType::I64);
                                }
                            }
                            let region_fn = match tname.as_str() {
                                "Arena" => Some("arena_len"),
                                "Place" => Some("place_len"),
                                "SecretBuf" => Some("secret_buf_len"),
                                _ => None,
                            };
                            if let Some(rfn) = region_fn {
                                let (av, _) = b.read_var(&segments[0]);
                                let lidx = b.func.calls.len() as u32;
                                b.func.calls.push(CallExtra {
                                    callee: rfn.to_string(),
                                    args: vec![av],
                                    inout_slots: Vec::new(),
                                });
                                return (
                                    b.emit(OpCode::Call, IrType::I64, 0, lidx, 0),
                                    IrType::I64,
                                );
                            }
                        }
                    }
                } else if let Expr::ArrayLit { elements, .. } = &args[0].expr {
                    return (b.const_int(elements.len() as i64), IrType::I64);
                } else if let Expr::EnumArrayLit { entries, .. } = &args[0].expr {
                    return (b.const_int(entries.len() as i64), IrType::I64);
                } else if let Some((n, _)) = try_extract_array_broadcast_len(b, &args[0].expr) {
                    return (b.const_int(n as i64), IrType::I64);
                } else if let Expr::StringLit { value, .. } = &args[0].expr {
                    return (b.const_int(value.len() as i64), IrType::I64);
                } else if matches!(&args[0].expr, Expr::Slice { .. }) {
                    if let Some(tmp_s) = lower_expr_to_temp_struct(b, &args[0].expr) {
                        return b.read_var(&format!("{tmp_s}__f_len"));
                    }
                }
            }
            if callee_name == "str_len" && args.len() == 1 {
                if let Some(s) = resolve_known_str(b, &args[0].expr) {
                    return (b.const_int(s.len() as i64), IrType::I64);
                }
            }
            if callee_name == "str_eq" && args.len() == 2 {
                if let (Some(a), Some(c)) = (
                    resolve_known_str(b, &args[0].expr),
                    resolve_known_str(b, &args[1].expr),
                ) {
                    return (
                        b.emit(OpCode::ConstBool, IrType::Bool, 0, u32::from(a == c), 0),
                        IrType::Bool,
                    );
                }
            }
            if callee_name == "str_starts_with" && args.len() == 2 {
                if let (Some(a), Some(p)) = (
                    resolve_known_str(b, &args[0].expr),
                    resolve_known_str(b, &args[1].expr),
                ) {
                    return (
                        b.emit(
                            OpCode::ConstBool,
                            IrType::Bool,
                            0,
                            u32::from(a.starts_with(p.as_str())),
                            0,
                        ),
                        IrType::Bool,
                    );
                }
            }
            if callee_name == "str_contains" && args.len() == 2 {
                if let (Some(a), Some(needle)) = (
                    resolve_known_str(b, &args[0].expr),
                    resolve_known_str(b, &args[1].expr),
                ) {
                    return (
                        b.emit(
                            OpCode::ConstBool,
                            IrType::Bool,
                            0,
                            u32::from(a.contains(needle.as_str())),
                            0,
                        ),
                        IrType::Bool,
                    );
                }
            }
            if callee_name == "str_parse_i64" && args.len() == 1 {
                if let Some(s) = resolve_known_str(b, &args[0].expr) {
                    let v = s.trim().parse::<i64>().unwrap_or(0);
                    return (b.const_int(v), IrType::I64);
                }
            }
            if callee_name == "str_byte_at" && args.len() == 2 {
                if let Some(s) = resolve_known_str(b, &args[0].expr) {
                    if let Expr::IntLit { value: idx, .. } = &args[1].expr {
                        let byte = if *idx < 0 {
                            0
                        } else {
                            s.as_bytes().get(*idx as usize).copied().unwrap_or(0) as i64
                        };
                        return (b.const_int(byte), IrType::I64);
                    }
                    if let Expr::Path { segments, .. } = &args[0].expr {
                        if segments.len() == 1 {
                            let buf_name = format!("__str_bytes_{}", segments[0]);
                            if b.locals.contains_key(&buf_name) {
                                let slen = s.len() as i64;
                                let (iv, _) = lower_expr(b, &args[1].expr);
                                let zero = b.const_int(0);
                                let len_v = b.const_int(slen);
                                let ge0 = b.emit(OpCode::GtEq, IrType::Bool, 0, iv, zero);
                                let lt_n = b.emit(OpCode::Lt, IrType::Bool, 0, iv, len_v);
                                let in_bounds = b.emit(OpCode::And, IrType::Bool, 0, ge0, lt_n);

                                let res_slot = b.func.num_locals;
                                b.func.num_locals += 1;
                                let ok_bb = b.new_block("str_idx_ok");
                                let oob_bb = b.new_block("str_idx_oob");
                                let merge_bb = b.new_block("str_idx_merge");
                                let br_idx = b.func.branches.len() as u32;
                                b.func.branches.push(BranchExtra {
                                    cond: in_bounds,
                                    then_bb: ok_bb,
                                    else_bb: oob_bb,
                                });
                                b.emit(OpCode::BranchIf, IrType::Void, 0, br_idx, 0);

                                b.cur_bb = ok_bb;
                                let (rv, _) = b.read_var(&buf_name);
                                let gidx = b.func.calls.len() as u32;
                                b.func.calls.push(CallExtra {
                                    callee: "arena_get".to_string(),
                                    args: vec![rv, iv],
                                    inout_slots: Vec::new(),
                                });
                                let ch = b.emit(OpCode::Call, IrType::I64, 0, gidx, 0);
                                b.emit(OpCode::Move, IrType::I64, 0, res_slot, ch);
                                b.emit(OpCode::Jump, IrType::Void, 0, merge_bb, 0);

                                b.cur_bb = oob_bb;
                                let z = b.const_int(0);
                                b.emit(OpCode::Move, IrType::I64, 0, res_slot, z);
                                b.emit(OpCode::Jump, IrType::Void, 0, merge_bb, 0);

                                b.cur_bb = merge_bb;
                                let out = b.emit(OpCode::Move, IrType::I64, 1, res_slot, 0);
                                return (out, IrType::I64);
                            }
                        }
                    }
                }
            }

            if callee_name == "tx_begin" {
                return (b.const_int(1), IrType::I64);
            }
            if callee_name == "tx_commit" {
                return (b.const_int(1), IrType::I64);
            }
            if callee_name == "tx_rollback" {
                return (b.const_int(0), IrType::I64);
            }
            if callee_name == "claim" && args.len() == 1 {
                let (v, vty) = lower_expr(b, &args[0].expr);
                return (b.emit(OpCode::ClaimWrap, vty, 0, v, 0), vty);
            }
            if callee_name == "consume_linear" && args.len() == 1 {
                return (b.const_int(0), IrType::Void);
            }
            if matches!(
                callee_name.as_str(),
                "untrusted" | "secret" | "grant_issue" | "grant_consume"
            ) && args.len() == 1
            {
                return lower_expr(b, &args[0].expr);
            }

            // Reorder named arguments and fill omitted default parameter values for user functions
            let resolved_args_owned: Vec<CallArg>;
            let args: &[CallArg] = if let Some(fdecl) = b.user_fns.get(&callee_name) {
                let needs_resolve =
                    args.iter().any(|a| a.label.is_some()) || args.len() < fdecl.params.len();
                if needs_resolve && !fdecl.params.is_empty() {
                    let mut slots: Vec<Option<CallArg>> = vec![None; fdecl.params.len()];
                    for (idx, a) in args.iter().enumerate() {
                        let pidx = if let Some(lbl) = &a.label {
                            fdecl
                                .params
                                .iter()
                                .position(|p| &p.name == lbl)
                                .unwrap_or(idx)
                        } else {
                            idx
                        };
                        if pidx < slots.len() {
                            slots[pidx] = Some(a.clone());
                        }
                    }
                    let mut filled = Vec::with_capacity(fdecl.params.len());
                    for (pi, slot) in slots.into_iter().enumerate() {
                        if let Some(arg) = slot {
                            filled.push(arg);
                        } else if let Some(def_expr) = &fdecl.params[pi].default {
                            filled.push(CallArg {
                                label: None,
                                mode: ArgMode::Let,
                                expr: def_expr.clone(),
                                span: def_expr.span(),
                            });
                        }
                    }
                    resolved_args_owned = filled;
                    &resolved_args_owned
                } else {
                    args
                }
            } else {
                args
            };

            let mut arg_vals = Vec::new();
            let mut inout_slots = Vec::new();
            let mut index_writebacks: Vec<(String, ValueId, u32)> = Vec::new();
            for (idx, a) in args.iter().enumerate() {
                let is_fn_ref_arg = (idx == 0
                    && matches!(callee_name.as_str(), "task_spawn" | "task_par_sum"))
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
                // Expand scalarized struct arguments (including `inout` struct args!)
                if let Expr::Path { segments, .. } = &a.expr {
                    if segments.len() == 1 {
                        if let Some(sname) = b.struct_locals.get(&segments[0]).cloned() {
                            if let Some(sfields) = b.scalar_structs.get(&sname).cloned() {
                                for (fname, _) in &sfields {
                                    let slot_name = format!("{}__f_{fname}", segments[0]);
                                    if matches!(
                                        &a.expr,
                                        Expr::Call { .. } | Expr::MethodCall { .. }
                                    ) {
                                        if let Some(tmp_var) = lower_expr_to_temp_struct(b, &a.expr)
                                        {
                                            if let Some(sname) =
                                                b.struct_locals.get(&tmp_var).cloned()
                                            {
                                                if let Some(sfields) =
                                                    b.scalar_structs.get(&sname).cloned()
                                                {
                                                    for (fname, _) in &sfields {
                                                        let (fv, _) = b.read_var(&format!(
                                                            "{tmp_var}__f_{fname}"
                                                        ));
                                                        arg_vals.push(fv);
                                                    }
                                                    continue;
                                                }
                                            }
                                        }
                                    }
                                    if a.mode == ArgMode::Inout {
                                        if let Some(&(slot, _)) = b.locals.get(&slot_name) {
                                            inout_slots.push((arg_vals.len(), slot));
                                        }
                                    }
                                    let (fv, _) = b.read_var(&slot_name);
                                    arg_vals.push(fv);
                                }
                                continue;
                            }
                        }
                    }
                }
                if let Expr::StructInit {
                    path,
                    fields,
                    base,
                    span: sspan,
                    ..
                } = &a.expr
                {
                    let sname_opt = if path.len() == 1 && !path[0].is_empty() {
                        Some(path[0].clone())
                    } else {
                        base.as_deref()
                            .and_then(|be| infer_struct_return_type(b, be))
                    };
                    if let Some(sname) = sname_opt {
                        if let Some(sfields) = b.scalar_structs.get(&sname).cloned() {
                            let base_tmp = base.as_deref().and_then(|be| {
                                if let Expr::Path { segments, .. } = be {
                                    if segments.len() == 1
                                        && b.struct_locals.contains_key(&segments[0])
                                    {
                                        return Some(segments[0].clone());
                                    }
                                }
                                lower_expr_to_temp_struct(b, be)
                            });
                            for (fname, fty) in &sfields {
                                let fv = if let Some((_, fexpr)) =
                                    fields.iter().find(|(n, _)| n == fname)
                                {
                                    lower_expr(b, fexpr).0
                                } else if let Some(bvar) = &base_tmp {
                                    b.read_var(&format!("{bvar}__f_{fname}")).0
                                } else if let Some(be) = base.as_deref() {
                                    lower_expr(
                                        b,
                                        &Expr::FieldAccess {
                                            receiver: Box::new(be.clone()),
                                            field: fname.clone(),
                                            span: *sspan,
                                        },
                                    )
                                    .0
                                } else if *fty == IrType::F64 {
                                    b.const_float(0.0)
                                } else {
                                    b.const_int(0)
                                };
                                arg_vals.push(fv);
                            }
                            continue;
                        }
                    }
                }
                if matches!(
                    &a.expr,
                    Expr::Call { .. }
                        | Expr::MethodCall { .. }
                        | Expr::Slice { .. }
                        | Expr::IfExpr { .. }
                        | Expr::UnaryNeg { .. }
                        | Expr::FieldAccess { .. }
                        | Expr::Binary {
                            op: BinOp::DotAdd | BinOp::DotSub | BinOp::DotMul | BinOp::DotDiv,
                            ..
                        }
                ) {
                    if let Some(tmp_var) = lower_expr_to_temp_struct(b, &a.expr) {
                        if let Some(sname) = b.struct_locals.get(&tmp_var).cloned() {
                            if let Some(sfields) = b.scalar_structs.get(&sname).cloned() {
                                for (fname, _) in &sfields {
                                    let (fv, _) = b.read_var(&format!("{tmp_var}__f_{fname}"));
                                    arg_vals.push(fv);
                                }
                                continue;
                            }
                        }
                    }
                }
                if a.mode == ArgMode::Inout {
                    match &a.expr {
                        Expr::Path { segments, .. } if segments.len() == 1 => {
                            if let Some(&(slot, _)) = b.locals.get(&segments[0]) {
                                inout_slots.push((arg_vals.len(), slot));
                            }
                        }
                        // Hylo mutable value projection: `inout s.field` (2-segment `Expr::Path` or `Expr::FieldAccess`)
                        Expr::Path { segments, .. } if segments.len() == 2 => {
                            if b.struct_locals.contains_key(&segments[0]) {
                                let slot_name = format!("{}__f_{}", segments[0], segments[1]);
                                if let Some(&(slot, _)) = b.locals.get(&slot_name) {
                                    inout_slots.push((arg_vals.len(), slot));
                                    let (fv, _) = b.read_var(&slot_name);
                                    arg_vals.push(fv);
                                    continue;
                                }
                            }
                        }
                        Expr::FieldAccess {
                            receiver, field, ..
                        } => {
                            if let Expr::Path { segments, .. } = receiver.as_ref() {
                                if segments.len() == 1 && b.struct_locals.contains_key(&segments[0])
                                {
                                    let slot_name = format!("{}__f_{field}", segments[0]);
                                    if let Some(&(slot, _)) = b.locals.get(&slot_name) {
                                        inout_slots.push((arg_vals.len(), slot));
                                        let (fv, _) = b.read_var(&slot_name);
                                        arg_vals.push(fv);
                                        continue;
                                    }
                                }
                            }
                        }
                        // Hylo mutable value projection: `inout arr[i]` (copy-in / write-back to arena)
                        Expr::Index {
                            receiver, index, ..
                        } => {
                            if let Expr::Path { segments, .. } = receiver.as_ref() {
                                if segments.len() == 1 && b.array_arenas.contains(&segments[0]) {
                                    let arr_name = segments[0].clone();
                                    let (rv, _) = b.read_var(&arr_name);
                                    let (iv, _) = lower_expr(b, index);
                                    let gidx = b.func.calls.len() as u32;
                                    b.func.calls.push(CallExtra {
                                        callee: "arena_get".to_string(),
                                        args: vec![rv, iv],
                                        inout_slots: Vec::new(),
                                    });
                                    let cur_val = b.emit(OpCode::Call, IrType::I64, 0, gidx, 0);
                                    let tmp_name = format!("__inout_proj_{}", b.func.num_locals);
                                    let tmp_slot = b.alloc_slot(&tmp_name, IrType::I64, cur_val);
                                    inout_slots.push((arg_vals.len(), tmp_slot));
                                    index_writebacks.push((arr_name, iv, tmp_slot));
                                    arg_vals.push(cur_val);
                                    continue;
                                }
                            }
                        }
                        _ => {}
                    }
                }
                let (av, _) = lower_expr(b, &a.expr);
                arg_vals.push(av);
            }

            let callee_name =
                if matches!(callee_name.as_str(), "println" | "print") && arg_vals.len() == 1 {
                    match b.func.ops[arg_vals[0] as usize].ty {
                        IrType::Str => "print_str".to_string(),
                        IrType::F64 => "print_f64".to_string(),
                        _ => "print_i64".to_string(),
                    }
                } else {
                    match callee_name.as_str() {
                        "dp_budget_new" => "budget_new".to_string(),
                        "dp_try_spend" => "budget_try_spend".to_string(),
                        "dp_remaining" => "budget_remaining".to_string(),
                        "dp_close" => "budget_close".to_string(),
                        _ => callee_name,
                    }
                };

            let is_effect = matches!(
                callee_name.as_str(),
                "print_i64"
                    | "uart_write_byte"
                    | "print_f64"
                    | "print_str"
                    | "job_io"
                    | "fs_write_str"
                    | "fs_read_len"
                    | "fs_read_byte"
                    | "fs_exists"
                    | "fs_read_arena_u8"
                    | "fs_write_arena_u32"
                    | "fs_write_arena_u8"
                    | "fs_read_path_arena_u8"
                    | "fs_write_path_arena_u8"
                    | "cli_argc"
                    | "cli_arg_arena_u8"
                    | "sensor_read_f64"
                    | "clock_now_us"
                    | "infer_f64"
                    | "actuate_f64"
            );

            let ret_ty = match callee_name.as_str() {
                "tensor_2d" | "matmul" | "elem_mul" | "grad_mse" => IrType::Tensor,
                "pose_translate" | "pose_rot_z" | "point3" | "vec3" => IrType::Record,
                "mse_loss" | "tensor_sum" | "tensor_reduce_sum" | "tensor_reduce_mean"
                | "tensor_get" | "vec3_x" | "vec3_y" | "vec3_z" => IrType::F64,
                "infer_f64" | "measure_z_expectation" | "simulate_best_thrust" => IrType::Claim,
                _ if callee_name.starts_with("grad_")
                    || callee_name.starts_with("grad2_")
                    || callee_name.ends_with("_f64") =>
                {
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

            // Write back mutated `inout arr[i]` projection slots to their underlying arrays
            for (arr_name, iv, tmp_slot) in index_writebacks {
                if let (Some(&new_val), Some(&(arr_slot, _))) =
                    (b.slot_values.get(&tmp_slot), b.locals.get(&arr_name))
                {
                    let (cur_a, _) = b.read_var(&arr_name);
                    let sidx = b.func.calls.len() as u32;
                    b.func.calls.push(CallExtra {
                        callee: "arena_set".to_string(),
                        args: vec![cur_a, iv, new_val],
                        inout_slots: vec![(0, arr_slot)],
                    });
                    let _ = b.emit(OpCode::Call, IrType::Void, 0, sidx, 0);
                    let reloaded = b.emit(OpCode::Move, IrType::I64, 1, arr_slot, 0);
                    b.slot_values.insert(arr_slot, reloaded);
                }
            }

            (res, ret_ty)
        }
        Expr::Binary { op, lhs, rhs, span } => {
            if *op == BinOp::Pipe {
                if let Some(tp) = apsis_core::ast::extract_transducer_pipeline(expr) {
                    let sum_is_float = infer_transducer_sum_is_float(b, &tp);
                    let fused = tp.desugar_to_fused_block(sum_is_float);
                    return lower_expr(b, &fused);
                }
                if let Some(final_expr) = apsis_core::ast::desugar_pipe_expr(lhs, rhs, *span) {
                    return lower_expr(b, &final_expr);
                }
            }
            if matches!(
                op,
                BinOp::DotAdd | BinOp::DotSub | BinOp::DotMul | BinOp::DotDiv
            ) {
                if let Some((n, _)) = try_extract_array_broadcast_len(b, expr) {
                    let (vals, elem_ty) = eval_array_broadcast_lanes(b, expr, n);
                    let aidx = b.func.arrays.len() as u32;
                    b.func.arrays.push(vals);
                    let flags = u32::from(elem_ty == IrType::F64);
                    return (
                        b.emit(OpCode::ArrayLit, IrType::Tensor, flags, aidx, 0),
                        IrType::Tensor,
                    );
                }
            }
            if *op == BinOp::In {
                let (elem_v, _) = lower_expr(b, lhs);
                let (set_v, _) = lower_expr(b, rhs);
                let shifted = b.emit(OpCode::Shr, IrType::I64, 0, set_v, elem_v);
                let one = b.const_int(1);
                let zero = b.const_int(0);
                let bit = b.emit(OpCode::BitAnd, IrType::I64, 0, shifted, one);
                return (
                    b.emit(OpCode::NotEq, IrType::Bool, 0, bit, zero),
                    IrType::Bool,
                );
            }
            if is_bitset_expr(b, lhs) || is_bitset_expr(b, rhs) {
                let (lv, _) = lower_expr(b, lhs);
                let (rv, _) = lower_expr(b, rhs);
                match op {
                    BinOp::Add | BinOp::BitOr => {
                        return (b.emit(OpCode::BitOr, IrType::I64, 0, lv, rv), IrType::I64);
                    }
                    BinOp::BitAnd => {
                        return (b.emit(OpCode::BitAnd, IrType::I64, 0, lv, rv), IrType::I64);
                    }
                    BinOp::BitXor => {
                        return (b.emit(OpCode::BitXor, IrType::I64, 0, lv, rv), IrType::I64);
                    }
                    BinOp::Sub => {
                        let neg1 = b.const_int(-1);
                        let inv = b.emit(OpCode::BitXor, IrType::I64, 0, rv, neg1);
                        return (b.emit(OpCode::BitAnd, IrType::I64, 0, lv, inv), IrType::I64);
                    }
                    BinOp::Eq => {
                        return (b.emit(OpCode::Eq, IrType::Bool, 0, lv, rv), IrType::Bool);
                    }
                    BinOp::NotEq => {
                        return (b.emit(OpCode::NotEq, IrType::Bool, 0, lv, rv), IrType::Bool);
                    }
                    BinOp::LtEq => {
                        let inter = b.emit(OpCode::BitAnd, IrType::I64, 0, lv, rv);
                        return (b.emit(OpCode::Eq, IrType::Bool, 0, inter, lv), IrType::Bool);
                    }
                    BinOp::GtEq => {
                        let inter = b.emit(OpCode::BitAnd, IrType::I64, 0, lv, rv);
                        return (b.emit(OpCode::Eq, IrType::Bool, 0, inter, rv), IrType::Bool);
                    }
                    BinOp::Lt => {
                        let inter = b.emit(OpCode::BitAnd, IrType::I64, 0, lv, rv);
                        let sub = b.emit(OpCode::Eq, IrType::Bool, 0, inter, lv);
                        let ne = b.emit(OpCode::NotEq, IrType::Bool, 0, lv, rv);
                        return (b.emit(OpCode::And, IrType::Bool, 0, sub, ne), IrType::Bool);
                    }
                    BinOp::Gt => {
                        let inter = b.emit(OpCode::BitAnd, IrType::I64, 0, lv, rv);
                        let sup = b.emit(OpCode::Eq, IrType::Bool, 0, inter, rv);
                        let ne = b.emit(OpCode::NotEq, IrType::Bool, 0, lv, rv);
                        return (b.emit(OpCode::And, IrType::Bool, 0, sup, ne), IrType::Bool);
                    }
                    _ => {}
                }
            }
            if matches!(op, BinOp::Eq | BinOp::NotEq) {
                if let Some(eq_res) = try_lower_sroa_struct_equality(b, *op, lhs, rhs) {
                    return (eq_res, IrType::Bool);
                }
            }
            if matches!(op, BinOp::Mul | BinOp::Div) {
                if let Some(frac) = infer_fixed_frac(b, lhs).or_else(|| infer_fixed_frac(b, rhs)) {
                    let (lv, _) = lower_expr(b, lhs);
                    let (rv, _) = lower_expr(b, rhs);
                    if *op == BinOp::Mul {
                        let prod = b.emit(OpCode::Mul, IrType::I64, 0, lv, rv);
                        return (emit_arith_shr_i64(b, prod, frac), IrType::I64);
                    } else {
                        let sh = b.const_int(i64::from(frac));
                        let scaled = b.emit(OpCode::Shl, IrType::I64, 0, lv, sh);
                        return (b.emit(OpCode::Div, IrType::I64, 0, scaled, rv), IrType::I64);
                    }
                }
            }
            if matches!(op, BinOp::And | BinOp::Or) && expr_needs_short_circuit(rhs) {
                let (lv, _) = lower_expr(b, lhs);
                let res_slot = b.func.num_locals;
                b.func.num_locals += 1;
                let rhs_bb = b.new_block("sc_rhs");
                let skip_bb = b.new_block("sc_skip");
                let merge_bb = b.new_block("sc_merge");
                let (then_bb, else_bb, skip_val) = if *op == BinOp::And {
                    (rhs_bb, skip_bb, false)
                } else {
                    (skip_bb, rhs_bb, true)
                };
                let br_idx = b.func.branches.len() as u32;
                b.func.branches.push(BranchExtra {
                    cond: lv,
                    then_bb,
                    else_bb,
                });
                b.emit(OpCode::BranchIf, IrType::Void, 0, br_idx, 0);

                let pre_slots = b.slot_values.clone();
                b.cur_bb = rhs_bb;
                let (rv, _) = lower_expr(b, rhs);
                b.emit(OpCode::Move, IrType::Bool, 0, res_slot, rv);
                if !b.is_terminated(b.cur_bb) {
                    b.emit(OpCode::Jump, IrType::Void, 0, merge_bb, 0);
                }
                let rhs_changed_slots = b.slot_values != pre_slots;

                b.slot_values = pre_slots;
                b.cur_bb = skip_bb;
                let sv = b.emit(OpCode::ConstBool, IrType::Bool, 0, u32::from(skip_val), 0);
                b.emit(OpCode::Move, IrType::Bool, 0, res_slot, sv);
                b.emit(OpCode::Jump, IrType::Void, 0, merge_bb, 0);

                b.cur_bb = merge_bb;
                if rhs_changed_slots {
                    reload_slots(b);
                }
                let out = b.emit(OpCode::Move, IrType::Bool, 1, res_slot, 0);
                return (out, IrType::Bool);
            }
            let (lv, lty) = lower_expr(b, lhs);
            let (rv, rty) = lower_expr(b, rhs);
            let num_ty = if lty == IrType::F64 || rty == IrType::F64 {
                IrType::F64
            } else {
                IrType::I64
            };
            if matches!(op, BinOp::SatAdd | BinOp::SatSub | BinOp::SatMul) {
                return (emit_sat_i64(b, *op, lv, rv), IrType::I64);
            }
            let (ir_op, out_ty) = match op {
                BinOp::Add | BinOp::WrapAdd | BinOp::DotAdd => (OpCode::Add, num_ty),
                BinOp::Sub | BinOp::WrapSub | BinOp::DotSub => (OpCode::Sub, num_ty),
                BinOp::Mul | BinOp::WrapMul | BinOp::DotMul => (OpCode::Mul, num_ty),
                BinOp::SatAdd | BinOp::SatSub | BinOp::SatMul => (OpCode::Add, IrType::I64),
                BinOp::Div | BinOp::DotDiv => (OpCode::Div, num_ty),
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
                BinOp::In => (OpCode::Eq, IrType::Bool),
                BinOp::Pipe => (OpCode::Add, num_ty),
            };
            let raw_out = b.emit(ir_op, out_ty, 0, lv, rv);
            if matches!(op, BinOp::WrapAdd | BinOp::WrapSub | BinOp::WrapMul) {
                if let Some((signed, bits)) =
                    infer_arb_int_width(b, lhs).or_else(|| infer_arb_int_width(b, rhs))
                {
                    if bits < 64 {
                        return (emit_wrap_subword_i64(b, raw_out, signed, bits), IrType::I64);
                    }
                }
            }
            (raw_out, out_ty)
        }
        Expr::Handle {
            expr, arms, span, ..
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
                let op_name = arm.op.clone().unwrap_or_else(|| match arm.effect.as_str() {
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
                        default: None,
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
                                default: None,
                                span: arm.span,
                            });
                        }
                    }
                }

                *b.lift_counter += 1;
                let hname = format!("__effect_handler_{}_{}", b.func.name, *b.lift_counter);
                b.lifted.push(FnDecl {
                    attrs: Vec::new(),
                    is_ghost: false,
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
        Expr::Block { stmts, .. } => {
            if let Some((
                Stmt::Expr {
                    expr: tail_expr, ..
                },
                prefix,
            )) = stmts.split_last()
            {
                let saved_locals = b.locals.clone();
                if !prefix.is_empty() {
                    lower_stmts(b, prefix);
                }
                let res = if !b.is_terminated(b.cur_bb) {
                    lower_expr(b, tail_expr)
                } else {
                    (b.const_int(0), IrType::Void)
                };
                b.locals = saved_locals;
                res
            } else {
                lower_stmts(b, stmts);
                (b.const_int(0), IrType::Void)
            }
        }
        _ => (b.const_int(0), IrType::I64),
    }
}

/// Returns `true` when `expr` contains an operation whose eager evaluation across `&&` / `||`
/// could mutate state (`inout` / calls), trap (division/remainder/try), or index memory/arenas.
fn expr_needs_short_circuit(expr: &Expr) -> bool {
    match expr {
        Expr::Call { .. }
        | Expr::MethodCall { .. }
        | Expr::Index { .. }
        | Expr::Slice { .. }
        | Expr::MultiIndex { .. }
        | Expr::Try { .. }
        | Expr::OrElse { .. }
        | Expr::Block { .. }
        | Expr::IfExpr { .. }
        | Expr::MatchExpr { .. }
        | Expr::Handle { .. } => true,
        Expr::Binary { op, lhs, rhs, .. } => {
            matches!(op, BinOp::Div | BinOp::Rem | BinOp::DotDiv)
                || expr_needs_short_circuit(lhs)
                || expr_needs_short_circuit(rhs)
        }
        Expr::UnaryNeg { inner, .. } | Expr::UnaryNot { inner, .. } => {
            expr_needs_short_circuit(inner)
        }
        Expr::FieldAccess { receiver, .. } | Expr::DynamicField { receiver, .. } => {
            expr_needs_short_circuit(receiver)
        }
        Expr::ArrayLit { elements, .. } | Expr::Tuple { elements, .. } => {
            elements.iter().any(expr_needs_short_circuit)
        }
        Expr::StructInit { fields, base, .. } => {
            base.as_deref().is_some_and(expr_needs_short_circuit)
                || fields.iter().any(|(_, e)| expr_needs_short_circuit(e))
        }
        _ => false,
    }
}

/// Emit a boolean condition SSA id for matching `pat` against `scrut_v`.
/// Returns `None` if `pat` is irrefutable (matches unconditionally).
fn emit_pattern_cond(b: &mut FnBuilder<'_>, pat: &Pattern, scrut_v: u32) -> Option<u32> {
    match pat {
        Pattern::Wildcard(_) | Pattern::Ident(_, _) => None,
        Pattern::IntLit(v, _) => {
            let cv = b.const_int(*v);
            Some(b.emit(OpCode::Eq, IrType::Bool, 0, scrut_v, cv))
        }
        Pattern::Range {
            start,
            end,
            inclusive,
            ..
        } => {
            let lo = b.const_int(*start);
            let hi = b.const_int(*end);
            let ge_lo = b.emit(OpCode::GtEq, IrType::Bool, 0, scrut_v, lo);
            let hi_op = if *inclusive { OpCode::LtEq } else { OpCode::Lt };
            let cmp_hi = b.emit(hi_op, IrType::Bool, 0, scrut_v, hi);
            Some(b.emit(OpCode::And, IrType::Bool, 0, ge_lo, cmp_hi))
        }
        Pattern::Or(alts, _) => {
            let mut acc: Option<u32> = None;
            for alt in alts {
                let c = emit_pattern_cond(b, alt, scrut_v)?;
                acc = Some(match acc {
                    Some(prev) => b.emit(OpCode::Or, IrType::Bool, 0, prev, c),
                    None => c,
                });
            }
            acc
        }
        Pattern::Variant { path, .. } => {
            let tag_name = path.join(".");
            let cond = if matches!(tag_name.as_str(), "Ok" | "Some") {
                tagged_is_ok(b, scrut_v)
            } else if matches!(tag_name.as_str(), "Err" | "None") {
                let ok = tagged_is_ok(b, scrut_v);
                b.emit(OpCode::Not, IrType::Bool, 0, ok, 0)
            } else if let Some(&(tag_id, _)) = b.tagged_enum_variants.get(&tag_name) {
                let mask = b.const_int(0xFF);
                let got_tag = b.emit(OpCode::BitAnd, IrType::I64, 0, scrut_v, mask);
                let cv = b.const_int(tag_id);
                b.emit(OpCode::Eq, IrType::Bool, 0, got_tag, cv)
            } else if let Some(&tag_id) = b.unit_enum_tags.get(&tag_name) {
                let cv = b.const_int(tag_id);
                b.emit(OpCode::Eq, IrType::Bool, 0, scrut_v, cv)
            } else {
                let sidx = b.intern_str(&tag_name);
                b.emit(OpCode::VariantTagEq, IrType::Bool, 0, scrut_v, sidx)
            };
            Some(cond)
        }
        Pattern::BitString { segments, .. } => {
            let mut rem_shift: u32 = segments.iter().map(|s| s.width).sum();
            let mut acc: Option<u32> = None;
            for seg in segments {
                rem_shift -= seg.width;
                if let apsis_core::ast::BitPatKind::Int(expected) = seg.kind {
                    let got = extract_bit_seg(b, scrut_v, rem_shift, seg.width);
                    let exp_masked = expected & bit_mask_i64(seg.width);
                    let cv = b.const_int(exp_masked);
                    let eq = b.emit(OpCode::Eq, IrType::Bool, 0, got, cv);
                    acc = Some(match acc {
                        Some(prev) => b.emit(OpCode::And, IrType::Bool, 0, prev, eq),
                        None => eq,
                    });
                }
            }
            acc
        }
    }
}

fn unwrap_freeze(mut expr: &Expr) -> &Expr {
    while let Expr::Call { callee, args, .. } = expr {
        if args.len() == 1
            && matches!(callee.as_ref(), Expr::Path { segments, .. } if segments.len() == 1 && segments[0] == "freeze")
        {
            expr = &args[0].expr;
        } else {
            break;
        }
    }
    expr
}

fn bit_mask_i64(width: u32) -> i64 {
    if width >= 64 {
        -1i64
    } else {
        ((1u64 << width) - 1) as i64
    }
}

fn extract_bit_seg(b: &mut FnBuilder<'_>, word_v: ValueId, rem_shift: u32, width: u32) -> ValueId {
    let shifted = if rem_shift == 0 {
        word_v
    } else {
        let sh = b.const_int(i64::from(rem_shift));
        b.emit(OpCode::Shr, IrType::I64, 0, word_v, sh)
    };
    if width >= 64 {
        shifted
    } else {
        let mv = b.const_int(bit_mask_i64(width));
        b.emit(OpCode::BitAnd, IrType::I64, 0, shifted, mv)
    }
}

fn order_enum_array_entries(
    b: &FnBuilder<'_>,
    entries: &[(Vec<String>, Expr, apsis_core::diag::Span)],
) -> Vec<Expr> {
    let mut tagged: Vec<(i64, Expr)> = entries
        .iter()
        .enumerate()
        .map(|(idx, (kpath, vexpr, _))| {
            let tag = if kpath.len() >= 2 {
                b.unit_enum_tags
                    .get(&kpath.join("."))
                    .copied()
                    .unwrap_or(idx as i64)
            } else if kpath.len() == 1 {
                b.unit_enum_tags
                    .iter()
                    .find(|(k, _)| k.rsplit_once('.').is_some_and(|(_, v)| v == kpath[0]))
                    .map(|(_, &t)| t)
                    .unwrap_or(idx as i64)
            } else {
                idx as i64
            };
            (tag, vexpr.clone())
        })
        .collect();
    tagged.sort_by_key(|(t, _)| *t);
    tagged.into_iter().map(|(_, e)| e).collect()
}

fn is_float_expr(b: &FnBuilder<'_>, expr: &Expr) -> bool {
    match unwrap_freeze(expr) {
        Expr::FloatLit { .. } => true,
        Expr::Path { segments, .. } if segments.len() == 1 => b
            .locals
            .get(&segments[0])
            .is_some_and(|&(_, ty)| ty == IrType::F64),
        Expr::UnaryNeg { inner, .. } => is_float_expr(b, inner),
        Expr::Binary {
            op:
                BinOp::Add
                | BinOp::Sub
                | BinOp::Mul
                | BinOp::Div
                | BinOp::Rem
                | BinOp::DotAdd
                | BinOp::DotSub
                | BinOp::DotMul
                | BinOp::DotDiv,
            lhs,
            rhs,
            ..
        } => is_float_expr(b, lhs) || is_float_expr(b, rhs),
        Expr::Call { callee, .. } => match callee.as_ref() {
            Expr::Path { segments, .. } if segments.len() == 1 => {
                let c = segments[0].as_str();
                c == "i64_to_f64"
                    || c.ends_with("_f64")
                    || b.fn_ret_types.get(c) == Some(&IrType::F64)
            }
            _ => false,
        },
        _ => false,
    }
}

fn try_extract_array_broadcast_len(b: &FnBuilder<'_>, expr: &Expr) -> Option<(usize, IrType)> {
    match unwrap_freeze(expr) {
        Expr::ArrayLit { elements, .. } => {
            let ety = if elements.iter().any(|e| is_float_expr(b, e)) {
                IrType::F64
            } else {
                IrType::I64
            };
            Some((elements.len(), ety))
        }
        Expr::EnumArrayLit { entries, .. } => {
            let ety = if entries.iter().any(|(_, e, _)| is_float_expr(b, e)) {
                IrType::F64
            } else {
                IrType::I64
            };
            Some((entries.len(), ety))
        }
        Expr::Path { segments, .. } if segments.len() == 1 => {
            if b.struct_locals.get(&segments[0]).map(String::as_str) == Some("__Slice_f64") {
                return Some((0, IrType::F64));
            }
            b.array_lens.get(&segments[0]).copied()
        }
        Expr::Slice { receiver, .. } => Some((0, infer_slice_receiver_elem_ty(b, receiver))),
        Expr::Binary {
            op: BinOp::DotAdd | BinOp::DotSub | BinOp::DotMul | BinOp::DotDiv,
            lhs,
            rhs,
            ..
        } => match (
            try_extract_array_broadcast_len(b, lhs),
            try_extract_array_broadcast_len(b, rhs),
        ) {
            (Some((ln, lty)), Some((_, rty))) => Some((
                ln,
                if lty == IrType::F64 || rty == IrType::F64 {
                    IrType::F64
                } else {
                    IrType::I64
                },
            )),
            (Some((ln, lty)), None) => Some((
                ln,
                if lty == IrType::F64 || is_float_expr(b, rhs) {
                    IrType::F64
                } else {
                    IrType::I64
                },
            )),
            (None, Some((rn, rty))) => Some((
                rn,
                if rty == IrType::F64 || is_float_expr(b, lhs) {
                    IrType::F64
                } else {
                    IrType::I64
                },
            )),
            (None, None) => None,
        },
        _ => None,
    }
}

fn eval_array_broadcast_lanes(
    b: &mut FnBuilder<'_>,
    expr: &Expr,
    n: usize,
) -> (Vec<ValueId>, IrType) {
    let expr = unwrap_freeze(expr);
    match expr {
        Expr::Binary {
            op: op @ (BinOp::DotAdd | BinOp::DotSub | BinOp::DotMul | BinOp::DotDiv),
            lhs,
            rhs,
            ..
        } => {
            let (lvals, lty) = if try_extract_array_broadcast_len(b, lhs).is_some() {
                eval_array_broadcast_lanes(b, lhs, n)
            } else {
                let (lv, t) = lower_expr(b, lhs);
                (vec![lv; n], t)
            };
            let (rvals, rty) = if try_extract_array_broadcast_len(b, rhs).is_some() {
                eval_array_broadcast_lanes(b, rhs, n)
            } else {
                let (rv, t) = lower_expr(b, rhs);
                (vec![rv; n], t)
            };
            let out_ty = if lty == IrType::F64 || rty == IrType::F64 {
                IrType::F64
            } else {
                IrType::I64
            };
            let ir_op = match op {
                BinOp::DotAdd => OpCode::Add,
                BinOp::DotSub => OpCode::Sub,
                BinOp::DotMul => OpCode::Mul,
                BinOp::DotDiv => OpCode::Div,
                _ => unreachable!(),
            };
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                out.push(b.emit(ir_op, out_ty, 0, lvals[i], rvals[i]));
            }
            (out, out_ty)
        }
        Expr::ArrayLit { elements, .. } => {
            let mut vals = Vec::with_capacity(n);
            let mut ety = IrType::I64;
            for el in elements.iter().take(n) {
                let (v, t) = lower_expr(b, el);
                if t == IrType::F64 {
                    ety = IrType::F64;
                }
                vals.push(v);
            }
            (vals, ety)
        }
        Expr::EnumArrayLit { entries, .. } => {
            let elems = order_enum_array_entries(b, entries);
            let mut vals = Vec::with_capacity(n);
            let mut ety = IrType::I64;
            for el in elems.iter().take(n) {
                let (v, t) = lower_expr(b, el);
                if t == IrType::F64 {
                    ety = IrType::F64;
                }
                vals.push(v);
            }
            (vals, ety)
        }
        Expr::Path { segments, .. } if segments.len() == 1 => {
            let vname = &segments[0];
            let is_arena = b.array_arenas.contains(vname);
            let (_, ety) = b.array_lens.get(vname).copied().unwrap_or((n, IrType::I64));
            let (av, _) = b.read_var(vname);
            let mut vals = Vec::with_capacity(n);
            for i in 0..n {
                let iv = b.const_int(i as i64);
                let ev = if is_arena {
                    let gidx = b.func.calls.len() as u32;
                    b.func.calls.push(CallExtra {
                        callee: "arena_get".to_string(),
                        args: vec![av, iv],
                        inout_slots: Vec::new(),
                    });
                    b.emit(OpCode::Call, IrType::I64, 0, gidx, 0)
                } else {
                    b.emit(OpCode::ArrayGet, ety, 0, av, iv)
                };
                vals.push(ev);
            }
            (vals, ety)
        }
        _ => {
            let (av, _) = lower_expr(b, expr);
            let mut vals = Vec::with_capacity(n);
            for i in 0..n {
                let iv = b.const_int(i as i64);
                vals.push(b.emit(OpCode::ArrayGet, IrType::I64, 0, av, iv));
            }
            (vals, IrType::I64)
        }
    }
}

fn infer_transducer_sum_is_float(
    b: &FnBuilder<'_>,
    tp: &apsis_core::ast::TransducerPipeline,
) -> bool {
    fn expr_is_flt_with_param(
        b: &FnBuilder<'_>,
        expr: &Expr,
        param: &str,
        param_is_flt: bool,
    ) -> bool {
        match unwrap_freeze(expr) {
            Expr::FloatLit { .. } => true,
            Expr::Path { segments, .. } if segments.len() == 1 => {
                if segments[0] == param {
                    param_is_flt
                } else {
                    b.locals
                        .get(&segments[0])
                        .is_some_and(|&(_, ty)| ty == IrType::F64)
                }
            }
            Expr::UnaryNeg { inner, .. } => expr_is_flt_with_param(b, inner, param, param_is_flt),
            Expr::IfExpr {
                then_expr,
                else_expr,
                ..
            } => {
                expr_is_flt_with_param(b, then_expr, param, param_is_flt)
                    || expr_is_flt_with_param(b, else_expr, param, param_is_flt)
            }
            Expr::Binary {
                op:
                    BinOp::Add
                    | BinOp::Sub
                    | BinOp::Mul
                    | BinOp::Div
                    | BinOp::Rem
                    | BinOp::DotAdd
                    | BinOp::DotSub
                    | BinOp::DotMul
                    | BinOp::DotDiv,
                lhs,
                rhs,
                ..
            } => {
                expr_is_flt_with_param(b, lhs, param, param_is_flt)
                    || expr_is_flt_with_param(b, rhs, param, param_is_flt)
            }
            Expr::Call { callee, .. } => match callee.as_ref() {
                Expr::Path { segments, .. } if segments.len() == 1 => {
                    let c = segments[0].as_str();
                    c == "i64_to_f64"
                        || c.ends_with("_f64")
                        || b.fn_ret_types.get(c) == Some(&IrType::F64)
                }
                _ => false,
            },
            _ => false,
        }
    }

    let mut cur_is_flt = match &tp.source {
        apsis_core::ast::TransducerSource::Range { .. } => false,
        apsis_core::ast::TransducerSource::Array(src) => {
            try_extract_array_broadcast_len(b, src).is_some_and(|(_, ty)| ty == IrType::F64)
        }
    };
    for st in &tp.stages {
        if let apsis_core::ast::TransducerStage::Map { param, body, .. } = st {
            cur_is_flt = expr_is_flt_with_param(b, body, param, cur_is_flt);
        }
    }
    cur_is_flt
}

fn parse_loop_unroll_attrs(attrs: &[Attribute]) -> (bool, Option<usize>) {
    let has_simd = attrs.iter().any(|a| a.name == "simd");
    let unroll_n = attrs
        .iter()
        .find(|a| a.name == "unroll")
        .and_then(|a| a.args.first())
        .and_then(|(_, e)| match e {
            Expr::IntLit { value, .. } if *value >= 1 => Some(*value as usize),
            _ => None,
        });
    (has_simd, unroll_n)
}

fn eval_const_i64_ir(b: &FnBuilder<'_>, expr: &Expr) -> Option<i64> {
    match expr {
        Expr::IntLit { value, .. } => Some(*value),
        Expr::CharLit { value, .. } => Some(*value as i64),
        Expr::UnaryNeg { inner, .. } => eval_const_i64_ir(b, inner)?.checked_neg(),
        Expr::Path { segments, .. } if segments.len() == 1 => b
            .consts
            .get(&segments[0])
            .and_then(|ce| eval_const_i64_ir(b, ce)),
        Expr::Binary { op, lhs, rhs, .. } => {
            let l = eval_const_i64_ir(b, lhs)?;
            let r = eval_const_i64_ir(b, rhs)?;
            match op {
                BinOp::Add => l.checked_add(r),
                BinOp::Sub => l.checked_sub(r),
                BinOp::Mul => l.checked_mul(r),
                _ => None,
            }
        }
        _ => None,
    }
}

fn stmts_have_loop_jump(stmts: &[Stmt]) -> bool {
    for s in stmts {
        match s {
            Stmt::Break { .. } | Stmt::Continue { .. } => return true,
            Stmt::If {
                then_body,
                else_body,
                ..
            } => {
                if stmts_have_loop_jump(then_body) || stmts_have_loop_jump(else_body) {
                    return true;
                }
            }
            Stmt::Guard { else_body, .. } => {
                if stmts_have_loop_jump(else_body) {
                    return true;
                }
            }
            Stmt::Match { arms, .. } if arms.iter().any(|a| stmts_have_loop_jump(&a.body)) => {
                return true;
            }
            _ => {}
        }
    }
    false
}

fn resolve_known_str(b: &FnBuilder<'_>, expr: &Expr) -> Option<String> {
    match expr {
        Expr::StringLit { value, .. } => Some(value.clone()),
        Expr::Path { segments, .. } if segments.len() == 1 => b.str_lits.get(&segments[0]).cloned(),
        _ => None,
    }
}

fn collect_str_indexed_vars(stmts: &[Stmt], out: &mut BTreeSet<String>) {
    fn visit_expr(e: &Expr, out: &mut BTreeSet<String>) {
        match e {
            Expr::Call { callee, args, .. } => {
                if let Expr::Path { segments, .. } = callee.as_ref() {
                    if segments.len() == 1 && segments[0] == "str_byte_at" && !args.is_empty() {
                        if let Expr::Path { segments: s, .. } = &args[0].expr {
                            if s.len() == 1 {
                                out.insert(s[0].clone());
                            }
                        }
                    }
                }
                visit_expr(callee, out);
                for a in args {
                    visit_expr(&a.expr, out);
                }
            }
            Expr::MethodCall { receiver, args, .. } => {
                visit_expr(receiver, out);
                for a in args {
                    visit_expr(&a.expr, out);
                }
            }
            Expr::Binary { lhs, rhs, .. } => {
                visit_expr(lhs, out);
                visit_expr(rhs, out);
            }
            Expr::UnaryNeg { inner: expr, .. }
            | Expr::UnaryNot { inner: expr, .. }
            | Expr::Try { inner: expr, .. }
            | Expr::FieldAccess { receiver: expr, .. } => visit_expr(expr, out),
            Expr::Index {
                receiver, index, ..
            } => {
                visit_expr(receiver, out);
                visit_expr(index, out);
            }
            Expr::Slice {
                receiver,
                start,
                end,
                ..
            } => {
                visit_expr(receiver, out);
                visit_expr(start, out);
                visit_expr(end, out);
            }
            Expr::MultiIndex {
                receiver, indices, ..
            } => {
                visit_expr(receiver, out);
                for idx in indices {
                    visit_expr(idx, out);
                }
            }
            Expr::DynamicField { receiver, .. } => visit_expr(receiver, out),
            Expr::IfExpr {
                cond,
                then_expr,
                else_expr,
                ..
            } => {
                visit_expr(cond, out);
                visit_expr(then_expr, out);
                visit_expr(else_expr, out);
            }
            Expr::MatchExpr {
                scrutinee, arms, ..
            } => {
                visit_expr(scrutinee, out);
                for arm in arms {
                    if let Some(g) = &arm.guard {
                        visit_expr(g, out);
                    }
                    collect_str_indexed_vars(&arm.body, out);
                }
            }
            Expr::ArrayLit { elements, .. } | Expr::Tuple { elements, .. } => {
                for el in elements {
                    visit_expr(el, out);
                }
            }
            Expr::StructInit { fields, base, .. } => {
                if let Some(be) = base {
                    visit_expr(be, out);
                }
                for (_, fe) in fields {
                    visit_expr(fe, out);
                }
            }
            Expr::EnumArrayLit { entries, .. } => {
                for (_, ve, _) in entries {
                    visit_expr(ve, out);
                }
            }
            Expr::BitPack { segments, .. } => {
                for (se, _, _) in segments {
                    visit_expr(se, out);
                }
            }
            Expr::OrElse { expr, fallback, .. } => {
                visit_expr(expr, out);
                collect_str_indexed_vars(fallback, out);
            }
            Expr::Closure { body, .. } => visit_expr(body, out),
            _ => {}
        }
    }

    for s in stmts {
        match s {
            Stmt::Let { init, .. }
            | Stmt::ArrayLet { init, .. }
            | Stmt::BitLet { init, .. }
            | Stmt::Assign { value: init, .. }
            | Stmt::IndexAssign { value: init, .. }
            | Stmt::MultiIndexAssign { value: init, .. }
            | Stmt::DynamicFieldAssign { value: init, .. }
            | Stmt::Expr { expr: init, .. }
            | Stmt::Defer { expr: init, .. }
            | Stmt::ErrDefer { expr: init, .. }
            | Stmt::OkDefer { expr: init, .. } => visit_expr(init, out),
            Stmt::Return { expr: Some(e), .. } => visit_expr(e, out),
            Stmt::If {
                cond,
                then_body,
                else_body,
                ..
            } => {
                visit_expr(cond, out);
                collect_str_indexed_vars(then_body, out);
                collect_str_indexed_vars(else_body, out);
            }
            Stmt::Guard {
                cond, else_body, ..
            } => {
                visit_expr(cond, out);
                collect_str_indexed_vars(else_body, out);
            }
            Stmt::While { cond, body, .. } => {
                visit_expr(cond, out);
                collect_str_indexed_vars(body, out);
            }
            Stmt::ForRange {
                start, end, body, ..
            } => {
                visit_expr(start, out);
                visit_expr(end, out);
                collect_str_indexed_vars(body, out);
            }
            Stmt::ForIn { iter, body, .. } => {
                visit_expr(iter, out);
                collect_str_indexed_vars(body, out);
            }
            Stmt::Match {
                scrutinee, arms, ..
            } => {
                visit_expr(scrutinee, out);
                for arm in arms {
                    if let Some(g) = &arm.guard {
                        visit_expr(g, out);
                    }
                    collect_str_indexed_vars(&arm.body, out);
                }
            }
            Stmt::GhostBlock { body, .. } => collect_str_indexed_vars(body, out),
            _ => {}
        }
    }
}

fn is_bitset_expr(b: &FnBuilder<'_>, expr: &Expr) -> bool {
    match unwrap_freeze(expr) {
        Expr::Path { segments, .. } if segments.len() == 1 => {
            b.bitset_locals.contains(&segments[0])
        }
        Expr::Path { segments, .. } if segments.len() == 2 => {
            b.bitset_locals
                .contains(&format!("{}.{}", segments[0], segments[1]))
                || b.struct_locals.get(&segments[0]).is_some_and(|sn| {
                    b.bitset_struct_fields
                        .contains(&(sn.clone(), segments[1].clone()))
                })
        }
        Expr::FieldAccess {
            receiver, field, ..
        } => infer_struct_return_type(b, receiver)
            .is_some_and(|sn| b.bitset_struct_fields.contains(&(sn, field.clone()))),
        Expr::Call { callee, .. } => match callee.as_ref() {
            Expr::Path { segments, .. } if segments.len() == 2 => segments[0] == "__bitset_lit",
            Expr::Path { segments, .. } if segments.len() == 1 => {
                b.fn_ret_bitsets.contains(&segments[0])
            }
            _ => false,
        },
        Expr::MethodCall { method, .. } => b.fn_ret_bitsets.contains(method),
        Expr::Binary {
            op: BinOp::BitOr | BinOp::BitAnd | BinOp::BitXor | BinOp::Add | BinOp::Sub,
            lhs,
            rhs,
            ..
        } => is_bitset_expr(b, lhs) || is_bitset_expr(b, rhs),
        Expr::IfExpr {
            then_expr,
            else_expr,
            ..
        } => is_bitset_expr(b, then_expr) || is_bitset_expr(b, else_expr),
        _ => false,
    }
}

/// Portable 64-bit SWAR population count (`popcount`) for `len(BitSet[Enum])` (bits `0..=62`).
fn emit_popcount_i64(b: &mut FnBuilder<'_>, word: ValueId) -> ValueId {
    let sh1 = b.const_int(1);
    let sh2 = b.const_int(2);
    let sh4 = b.const_int(4);
    let sh8 = b.const_int(8);
    let sh16 = b.const_int(16);
    let sh32 = b.const_int(32);
    let m55 = b.const_int(0x5555_5555_5555_5555);
    let m33 = b.const_int(0x3333_3333_3333_3333);
    let m0f = b.const_int(0x0F0F_0F0F_0F0F_0F0F);
    let m7f = b.const_int(0x7F);

    let t1 = b.emit(OpCode::Shr, IrType::I64, 0, word, sh1);
    let t2 = b.emit(OpCode::BitAnd, IrType::I64, 0, t1, m55);
    let x1 = b.emit(OpCode::Sub, IrType::I64, 0, word, t2);

    let l2 = b.emit(OpCode::BitAnd, IrType::I64, 0, x1, m33);
    let r2_sh = b.emit(OpCode::Shr, IrType::I64, 0, x1, sh2);
    let r2 = b.emit(OpCode::BitAnd, IrType::I64, 0, r2_sh, m33);
    let x2 = b.emit(OpCode::Add, IrType::I64, 0, l2, r2);

    let x2_sh = b.emit(OpCode::Shr, IrType::I64, 0, x2, sh4);
    let x3_sum = b.emit(OpCode::Add, IrType::I64, 0, x2, x2_sh);
    let x3 = b.emit(OpCode::BitAnd, IrType::I64, 0, x3_sum, m0f);

    let x4_sh = b.emit(OpCode::Shr, IrType::I64, 0, x3, sh8);
    let x4 = b.emit(OpCode::Add, IrType::I64, 0, x3, x4_sh);

    let x5_sh = b.emit(OpCode::Shr, IrType::I64, 0, x4, sh16);
    let x5 = b.emit(OpCode::Add, IrType::I64, 0, x4, x5_sh);

    let x6_sh = b.emit(OpCode::Shr, IrType::I64, 0, x5, sh32);
    let x6 = b.emit(OpCode::Add, IrType::I64, 0, x5, x6_sh);
    b.emit(OpCode::BitAnd, IrType::I64, 0, x6, m7f)
}

fn eval_const_expr_map(expr: &Expr, consts: &BTreeMap<String, Expr>) -> Option<i64> {
    match expr {
        Expr::IntLit { value, .. } => Some(*value),
        Expr::CharLit { value, .. } => Some(*value as i64),
        Expr::UnaryNeg { inner, .. } => eval_const_expr_map(inner, consts)?.checked_neg(),
        Expr::Path { segments, .. } if segments.len() == 1 => consts
            .get(&segments[0])
            .and_then(|ce| eval_const_expr_map(ce, consts)),
        Expr::Binary { op, lhs, rhs, .. } => {
            let l = eval_const_expr_map(lhs, consts)?;
            let r = eval_const_expr_map(rhs, consts)?;
            match op {
                BinOp::Add => l.checked_add(r),
                BinOp::Sub => l.checked_sub(r),
                BinOp::Mul => l.checked_mul(r),
                BinOp::Div if r != 0 => l.checked_div(r),
                _ => None,
            }
        }
        _ => None,
    }
}

fn eval_type_arg_i64_ir(ta: &TypeArg, consts: &BTreeMap<String, Expr>) -> Option<i64> {
    match ta {
        TypeArg::ConstInt(n) => Some(*n),
        TypeArg::Type(te) if te.args.is_empty() => consts
            .get(&te.name)
            .and_then(|ce| eval_const_expr_map(ce, consts)),
        TypeArg::Expr(e) => eval_const_expr_map(e, consts),
        _ => None,
    }
}

fn is_float_type_arg(ta: &TypeArg) -> bool {
    matches!(
        ta,
        TypeArg::Type(te) if matches!(te.name.as_str(), "f64" | "f32" | "bf16" | "f16")
    )
}

fn resolve_sroa_type_name(
    te: &TypeExpr,
    scalar_structs: &BTreeMap<String, Vec<(String, IrType)>>,
    consts: &BTreeMap<String, Expr>,
) -> Option<String> {
    if scalar_structs.contains_key(&te.name) {
        return Some(te.name.clone());
    }
    match te.name.as_str() {
        "Complex" => {
            let is_flt = te.args.first().is_some_and(is_float_type_arg);
            Some(if is_flt {
                "__Complex_f64".to_string()
            } else {
                "__Complex_i64".to_string()
            })
        }
        "Quaternion" => {
            let is_flt = te.args.first().is_some_and(is_float_type_arg);
            Some(if is_flt {
                "__Quaternion_f64".to_string()
            } else {
                "__Quaternion_i64".to_string()
            })
        }
        "Simd" => {
            let is_flt = te.args.first().is_some_and(is_float_type_arg);
            let lanes = te
                .args
                .get(1)
                .and_then(|ta| eval_type_arg_i64_ir(ta, consts))
                .unwrap_or(4) as usize;
            let et = if is_flt { "f64" } else { "i64" };
            let name = format!("__Simd_{et}_{lanes}");
            scalar_structs.contains_key(&name).then_some(name)
        }
        "Slice" => {
            let is_flt = te.args.first().is_some_and(is_float_type_arg);
            Some(if is_flt {
                "__Slice_f64".to_string()
            } else {
                "__Slice_i64".to_string()
            })
        }
        "BoundedVec" => Some("__BoundedVec_i64".to_string()),
        _ => None,
    }
}

fn extract_fixed_frac_ir(te: &TypeExpr, consts: &BTreeMap<String, Expr>) -> Option<u32> {
    if te.name == "Fixed" && te.args.len() >= 2 {
        let frac = eval_type_arg_i64_ir(&te.args[1], consts)?;
        if (1..64).contains(&frac) {
            return Some(frac as u32);
        }
    }
    None
}

fn extract_bvec_cap_ir(te: &TypeExpr, consts: &BTreeMap<String, Expr>) -> Option<usize> {
    if te.name == "BoundedVec" && te.args.len() == 2 {
        let cap = eval_type_arg_i64_ir(&te.args[1], consts)?;
        if cap >= 1 {
            return Some(cap as usize);
        }
    }
    None
}

fn extract_grid_dims_ir(te: &TypeExpr, consts: &BTreeMap<String, Expr>) -> Option<(usize, usize)> {
    if matches!(te.name.as_str(), "Grid" | "Matrix") && te.args.len() == 3 {
        let r = eval_type_arg_i64_ir(&te.args[1], consts)?;
        let c = eval_type_arg_i64_ir(&te.args[2], consts)?;
        if r >= 1 && c >= 1 {
            return Some((r as usize, c as usize));
        }
    }
    None
}

fn resolve_struct_init_sroa_name(
    b: &FnBuilder<'_>,
    path: &[String],
    type_args: &[TypeArg],
    base: Option<&Expr>,
) -> Option<String> {
    if path.len() == 1 && !path[0].is_empty() {
        if b.scalar_structs.contains_key(&path[0]) {
            return Some(path[0].clone());
        }
        if path[0] == "Complex" {
            let is_flt = type_args.first().is_some_and(is_float_type_arg);
            return Some(if is_flt {
                "__Complex_f64".to_string()
            } else {
                "__Complex_i64".to_string()
            });
        }
        if path[0] == "Quaternion" {
            let is_flt = type_args.first().is_some_and(is_float_type_arg);
            return Some(if is_flt {
                "__Quaternion_f64".to_string()
            } else {
                "__Quaternion_i64".to_string()
            });
        }
    }
    base.and_then(|be| infer_struct_return_type(b, be))
}

fn parse_simd_sroa_name(sname: &str) -> Option<(&'static str, usize)> {
    let rest = sname.strip_prefix("__Simd_")?;
    let (et, lstr) = rest.split_once('_')?;
    let elem = match et {
        "f64" => "f64",
        "i64" => "i64",
        _ => return None,
    };
    let lanes = lstr.parse::<usize>().ok()?;
    Some((elem, lanes))
}

fn simd_swizzle_lanes(field: &str) -> Option<Vec<usize>> {
    if !matches!(field.len(), 1 | 2 | 4 | 8) {
        return None;
    }
    let is_xyzw = field.chars().all(|c| matches!(c, 'x' | 'y' | 'z' | 'w'));
    let is_rgba = field.chars().all(|c| matches!(c, 'r' | 'g' | 'b' | 'a'));
    if !is_xyzw && !is_rgba {
        return None;
    }
    field
        .chars()
        .map(|c| match c {
            'x' | 'r' => Some(0),
            'y' | 'g' => Some(1),
            'z' | 'b' => Some(2),
            'w' | 'a' => Some(3),
            _ => None,
        })
        .collect()
}

fn infer_slice_receiver_elem_ty(b: &FnBuilder<'_>, receiver: &Expr) -> IrType {
    match unwrap_freeze(receiver) {
        Expr::Path { segments, .. } if segments.len() == 1 => {
            if b.struct_locals.get(&segments[0]).map(String::as_str) == Some("__Slice_f64") {
                return IrType::F64;
            }
            b.array_lens
                .get(&segments[0])
                .map(|&(_, ty)| ty)
                .unwrap_or(IrType::I64)
        }
        Expr::ArrayLit { elements, .. } => {
            if elements.iter().any(|e| is_float_expr(b, e)) {
                IrType::F64
            } else {
                IrType::I64
            }
        }
        Expr::EnumArrayLit { entries, .. } => {
            if entries.iter().any(|(_, e, _)| is_float_expr(b, e)) {
                IrType::F64
            } else {
                IrType::I64
            }
        }
        Expr::Slice {
            receiver: inner, ..
        } => infer_slice_receiver_elem_ty(b, inner),
        _ => IrType::I64,
    }
}

fn infer_fixed_frac(b: &FnBuilder<'_>, expr: &Expr) -> Option<u32> {
    match unwrap_freeze(expr) {
        Expr::Path { segments, .. } if segments.len() == 1 => {
            b.fixed_locals.get(&segments[0]).copied()
        }
        Expr::UnaryNeg { inner, .. } => infer_fixed_frac(b, inner),
        Expr::Call {
            callee, type_args, ..
        } => {
            if let Expr::Path { segments, .. } = callee.as_ref() {
                let cname = segments.join(".");
                if matches!(cname.as_str(), "Fixed" | "fixed_from_raw") && type_args.len() >= 2 {
                    if let Some(frac) = eval_type_arg_i64_ir(&type_args[1], b.consts) {
                        if (1..64).contains(&frac) {
                            return Some(frac as u32);
                        }
                    }
                }
                return b.fn_ret_fixed.get(&cname).copied();
            }
            None
        }
        Expr::MethodCall {
            receiver, method, ..
        } => {
            if method == "abs" {
                return infer_fixed_frac(b, receiver);
            }
            b.fn_ret_fixed.get(method).copied()
        }
        Expr::Binary {
            op: BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div,
            lhs,
            rhs,
            ..
        } => infer_fixed_frac(b, lhs).or_else(|| infer_fixed_frac(b, rhs)),
        Expr::IfExpr {
            then_expr,
            else_expr,
            ..
        } => infer_fixed_frac(b, then_expr).or_else(|| infer_fixed_frac(b, else_expr)),
        _ => None,
    }
}

fn infer_bvec_cap_expr(b: &FnBuilder<'_>, expr: &Expr) -> Option<usize> {
    match unwrap_freeze(expr) {
        Expr::Call {
            callee, type_args, ..
        } => {
            if let Expr::Path { segments, .. } = callee.as_ref() {
                if segments.len() == 1 && segments[0] == "BoundedVec" && type_args.len() == 2 {
                    if let Some(c) = eval_type_arg_i64_ir(&type_args[1], b.consts) {
                        if c >= 1 {
                            return Some(c as usize);
                        }
                    }
                }
            }
            None
        }
        Expr::Path { segments, .. } if segments.len() == 1 => {
            b.bvec_caps.get(&segments[0]).copied()
        }
        _ => None,
    }
}

fn infer_arb_int_width(b: &FnBuilder<'_>, expr: &Expr) -> Option<(bool, u32)> {
    match unwrap_freeze(expr) {
        Expr::Path { segments, .. } if segments.len() == 1 => {
            b.arb_int_locals.get(&segments[0]).copied()
        }
        Expr::UnaryNeg { inner, .. } => infer_arb_int_width(b, inner),
        Expr::Binary { lhs, rhs, .. } => {
            infer_arb_int_width(b, lhs).or_else(|| infer_arb_int_width(b, rhs))
        }
        _ => None,
    }
}

/// Exact 64-bit signed arithmetic right shift using logical `OpCode::Shr` + sign-bit XOR/sub:
/// `((val >> shift) ^ (1 << (63 - shift))) - (1 << (63 - shift))`.
fn emit_arith_shr_i64(b: &mut FnBuilder<'_>, val: ValueId, shift: u32) -> ValueId {
    let shift = shift.clamp(1, 62);
    let sh = b.const_int(i64::from(shift));
    let u = b.emit(OpCode::Shr, IrType::I64, 0, val, sh);
    let sign_bit = b.const_int(1i64 << (63 - shift));
    let x = b.emit(OpCode::BitXor, IrType::I64, 0, u, sign_bit);
    b.emit(OpCode::Sub, IrType::I64, 0, x, sign_bit)
}

fn emit_wrap_subword_i64(b: &mut FnBuilder<'_>, val: ValueId, signed: bool, bits: u32) -> ValueId {
    let mask_v = b.const_int(bit_mask_i64(bits));
    let masked = b.emit(OpCode::BitAnd, IrType::I64, 0, val, mask_v);
    if signed && (1..64).contains(&bits) {
        let sign_bit = b.const_int(1i64 << (bits - 1));
        let x = b.emit(OpCode::BitXor, IrType::I64, 0, masked, sign_bit);
        b.emit(OpCode::Sub, IrType::I64, 0, x, sign_bit)
    } else {
        masked
    }
}

fn emit_compound_assign_i64(
    b: &mut FnBuilder<'_>,
    op: AssignOp,
    cur: ValueId,
    rhs: ValueId,
) -> ValueId {
    match op {
        AssignOp::AddAssign => b.emit(OpCode::Add, IrType::I64, 0, cur, rhs),
        AssignOp::SubAssign => b.emit(OpCode::Sub, IrType::I64, 0, cur, rhs),
        AssignOp::MulAssign => b.emit(OpCode::Mul, IrType::I64, 0, cur, rhs),
        AssignOp::DivAssign => b.emit(OpCode::Div, IrType::I64, 0, cur, rhs),
        AssignOp::BitAndAssign => b.emit(OpCode::BitAnd, IrType::I64, 0, cur, rhs),
        AssignOp::BitOrAssign => b.emit(OpCode::BitOr, IrType::I64, 0, cur, rhs),
        AssignOp::BitXorAssign => b.emit(OpCode::BitXor, IrType::I64, 0, cur, rhs),
        AssignOp::ShlAssign => b.emit(OpCode::Shl, IrType::I64, 0, cur, rhs),
        AssignOp::ShrAssign => b.emit(OpCode::Shr, IrType::I64, 0, cur, rhs),
        AssignOp::Assign => rhs,
    }
}

fn emit_select_val(
    b: &mut FnBuilder<'_>,
    cond: ValueId,
    tv: ValueId,
    fv: ValueId,
    ty: IrType,
) -> ValueId {
    let res_slot = b.func.num_locals;
    b.func.num_locals += 1;
    let t_bb = b.new_block("sel_t");
    let f_bb = b.new_block("sel_f");
    let m_bb = b.new_block("sel_m");
    let br = b.func.branches.len() as u32;
    b.func.branches.push(BranchExtra {
        cond,
        then_bb: t_bb,
        else_bb: f_bb,
    });
    b.emit(OpCode::BranchIf, IrType::Void, 0, br, 0);
    b.cur_bb = t_bb;
    b.emit(OpCode::Move, ty, 0, res_slot, tv);
    b.emit(OpCode::Jump, IrType::Void, 0, m_bb, 0);
    b.cur_bb = f_bb;
    b.emit(OpCode::Move, ty, 0, res_slot, fv);
    b.emit(OpCode::Jump, IrType::Void, 0, m_bb, 0);
    b.cur_bb = m_bb;
    b.emit(OpCode::Move, ty, 1, res_slot, 0)
}

fn read_or_materialize_sroa(b: &mut FnBuilder<'_>, expr: &Expr) -> Option<String> {
    if let Expr::Path { segments, .. } = unwrap_freeze(expr) {
        if segments.len() == 1 && b.struct_locals.contains_key(&segments[0]) {
            return Some(segments[0].clone());
        }
    }
    lower_expr_to_temp_struct(b, expr)
}

fn coerce_val_to_ty(b: &mut FnBuilder<'_>, val: ValueId, from: IrType, to: IrType) -> ValueId {
    if from == to {
        return val;
    }
    if from == IrType::I64 && to == IrType::F64 {
        let cidx = b.func.calls.len() as u32;
        b.func.calls.push(CallExtra {
            callee: "i64_to_f64".to_string(),
            args: vec![val],
            inout_slots: Vec::new(),
        });
        return b.emit(OpCode::Call, IrType::F64, 0, cidx, 0);
    }
    val
}

fn write_staged_slots(
    b: &mut FnBuilder<'_>,
    dest_slots: &[(String, u32, IrType)],
    vals: &[ValueId],
) {
    for ((_, slot, fty), &fv) in dest_slots.iter().zip(vals.iter()) {
        b.emit(OpCode::Move, *fty, 0, *slot, fv);
        b.slot_values.insert(*slot, fv);
    }
}

fn try_lower_builtin_sroa_expr(
    b: &mut FnBuilder<'_>,
    expr: &Expr,
    dest_slots: &[(String, u32, IrType)],
) -> bool {
    match expr {
        // Multi-lane SIMD swizzle: `v.yx`, `v.wzyx`, `v.rgba`, `(a + b).yx`
        Expr::Path { segments, .. } if segments.len() == 2 => {
            if let Some(sname) = b.struct_locals.get(&segments[0]).cloned() {
                if parse_simd_sroa_name(&sname).is_some() {
                    if let Some(swiz) = simd_swizzle_lanes(&segments[1]) {
                        if swiz.len() == dest_slots.len() && swiz.len() >= 2 {
                            let vals: Vec<ValueId> = swiz
                                .iter()
                                .map(|&i| b.read_var(&format!("{}__f_x{i}", segments[0])).0)
                                .collect();
                            write_staged_slots(b, dest_slots, &vals);
                            return true;
                        }
                    }
                }
            }
            false
        }
        Expr::FieldAccess {
            receiver, field, ..
        } => {
            if let Some(swiz) = simd_swizzle_lanes(field) {
                if swiz.len() == dest_slots.len() && swiz.len() >= 2 {
                    if let Some(src_var) = read_or_materialize_sroa(b, receiver) {
                        if b.struct_locals
                            .get(&src_var)
                            .is_some_and(|sn| parse_simd_sroa_name(sn).is_some())
                        {
                            let vals: Vec<ValueId> = swiz
                                .iter()
                                .map(|&i| b.read_var(&format!("{src_var}__f_x{i}")).0)
                                .collect();
                            write_staged_slots(b, dest_slots, &vals);
                            return true;
                        }
                    }
                }
            }
            false
        }
        Expr::Slice {
            receiver,
            start,
            end,
            inclusive,
            ..
        } if dest_slots.len() == 3 => {
            let (sv, _) = lower_expr(b, start);
            let (eraw, _) = lower_expr(b, end);
            let ev = if *inclusive {
                let one = b.const_int(1);
                b.emit(OpCode::Add, IrType::I64, 0, eraw, one)
            } else {
                eraw
            };
            let len_v = b.emit(OpCode::Sub, IrType::I64, 0, ev, sv);
            let (base_v, off_v) = match unwrap_freeze(receiver) {
                Expr::Path { segments, .. } if segments.len() == 1 => {
                    let rname = &segments[0];
                    if matches!(
                        b.struct_locals.get(rname).map(String::as_str),
                        Some("__Slice_i64" | "__Slice_f64")
                    ) {
                        let (bv, _) = b.read_var(&format!("{rname}__f_base"));
                        let (ov, _) = b.read_var(&format!("{rname}__f_off"));
                        let combined = b.emit(OpCode::Add, IrType::I64, 0, ov, sv);
                        (bv, combined)
                    } else if b.struct_locals.get(rname).map(String::as_str)
                        == Some("__BoundedVec_i64")
                    {
                        let cap = b.bvec_caps.get(rname).copied().unwrap_or(8);
                        let (buf_v, _) = b.read_var(&format!("{rname}__f_buf"));
                        let mut elems = Vec::with_capacity(cap);
                        for i in 0..cap {
                            let iv = b.const_int(i as i64);
                            let gidx = b.func.calls.len() as u32;
                            b.func.calls.push(CallExtra {
                                callee: "arena_get".to_string(),
                                args: vec![buf_v, iv],
                                inout_slots: Vec::new(),
                            });
                            elems.push(b.emit(OpCode::Call, IrType::I64, 0, gidx, 0));
                        }
                        let aidx = b.func.arrays.len() as u32;
                        b.func.arrays.push(elems);
                        let av = b.emit(OpCode::ArrayLit, IrType::Tensor, 0, aidx, 0);
                        (av, sv)
                    } else if b.array_arenas.contains(rname) {
                        let n = b.array_lens.get(rname).map(|&(n, _)| n).unwrap_or(8);
                        let (buf_v, _) = b.read_var(rname);
                        let mut elems = Vec::with_capacity(n);
                        for i in 0..n {
                            let iv = b.const_int(i as i64);
                            let gidx = b.func.calls.len() as u32;
                            b.func.calls.push(CallExtra {
                                callee: "arena_get".to_string(),
                                args: vec![buf_v, iv],
                                inout_slots: Vec::new(),
                            });
                            elems.push(b.emit(OpCode::Call, IrType::I64, 0, gidx, 0));
                        }
                        let aidx = b.func.arrays.len() as u32;
                        b.func.arrays.push(elems);
                        let av = b.emit(OpCode::ArrayLit, IrType::Tensor, 0, aidx, 0);
                        (av, sv)
                    } else {
                        let (bv, _) = lower_expr(b, receiver);
                        (bv, sv)
                    }
                }
                Expr::Slice { .. } => {
                    if let Some(tmp_s) = lower_expr_to_temp_struct(b, receiver) {
                        let (bv, _) = b.read_var(&format!("{tmp_s}__f_base"));
                        let (ov, _) = b.read_var(&format!("{tmp_s}__f_off"));
                        let combined = b.emit(OpCode::Add, IrType::I64, 0, ov, sv);
                        (bv, combined)
                    } else {
                        (b.default_val_for_ty(IrType::Tensor), sv)
                    }
                }
                _ => {
                    let (bv, _) = lower_expr(b, receiver);
                    (bv, sv)
                }
            };
            write_staged_slots(b, dest_slots, &[base_v, off_v, len_v]);
            true
        }
        Expr::UnaryNeg { inner, .. } => {
            let Some(src_var) = read_or_materialize_sroa(b, inner) else {
                return false;
            };
            let Some(sname) = b.struct_locals.get(&src_var).cloned() else {
                return false;
            };
            if !(sname.starts_with("__Complex_")
                || sname.starts_with("__Quaternion_")
                || sname.starts_with("__Simd_"))
            {
                return false;
            }
            let mut vals = Vec::with_capacity(dest_slots.len());
            for (fname, _, fty) in dest_slots {
                let (fv, _) = b.read_var(&format!("{src_var}__f_{fname}"));
                vals.push(b.emit(OpCode::Neg, *fty, 0, fv, 0));
            }
            write_staged_slots(b, dest_slots, &vals);
            true
        }
        Expr::Call {
            callee,
            type_args,
            args,
            ..
        } => {
            let Expr::Path { segments, .. } = callee.as_ref() else {
                return false;
            };
            let cname = segments.join(".");
            match cname.as_str() {
                "Complex" if args.len() == 2 && dest_slots.len() == 2 => {
                    let fty = dest_slots[0].2;
                    let (r0, r0_ty) = lower_expr(b, &args[0].expr);
                    let (i0, i0_ty) = lower_expr(b, &args[1].expr);
                    let rv = coerce_val_to_ty(b, r0, r0_ty, fty);
                    let iv = coerce_val_to_ty(b, i0, i0_ty, fty);
                    write_staged_slots(b, dest_slots, &[rv, iv]);
                    true
                }
                "Quaternion" if args.len() == 4 && dest_slots.len() == 4 => {
                    let fty = dest_slots[0].2;
                    let mut vals = Vec::with_capacity(4);
                    for a in args {
                        let (v, vty) = lower_expr(b, &a.expr);
                        vals.push(coerce_val_to_ty(b, v, vty, fty));
                    }
                    write_staged_slots(b, dest_slots, &vals);
                    true
                }
                "Quaternion.identity" if args.is_empty() && dest_slots.len() == 4 => {
                    let fty = dest_slots[0].2;
                    let one = if fty == IrType::F64 {
                        b.const_float(1.0)
                    } else {
                        b.const_int(1)
                    };
                    let zero = if fty == IrType::F64 {
                        b.const_float(0.0)
                    } else {
                        b.const_int(0)
                    };
                    write_staged_slots(b, dest_slots, &[one, zero, zero, zero]);
                    true
                }
                "Simd" if args.len() == dest_slots.len() => {
                    let fty = dest_slots[0].2;
                    let mut vals = Vec::with_capacity(args.len());
                    for a in args {
                        let (v, vty) = lower_expr(b, &a.expr);
                        vals.push(coerce_val_to_ty(b, v, vty, fty));
                    }
                    write_staged_slots(b, dest_slots, &vals);
                    true
                }
                "Simd.splat" if args.len() == 1 && !dest_slots.is_empty() => {
                    let fty = dest_slots[0].2;
                    let (v, vty) = lower_expr(b, &args[0].expr);
                    let cv = coerce_val_to_ty(b, v, vty, fty);
                    let vals = vec![cv; dest_slots.len()];
                    write_staged_slots(b, dest_slots, &vals);
                    true
                }
                "simd_select" if args.len() == 3 && !dest_slots.is_empty() => {
                    let Some(avar) = read_or_materialize_sroa(b, &args[1].expr) else {
                        return false;
                    };
                    let Some(bvar) = read_or_materialize_sroa(b, &args[2].expr) else {
                        return false;
                    };
                    let m_struct = if infer_struct_return_type(b, &args[0].expr).is_some() {
                        read_or_materialize_sroa(b, &args[0].expr)
                    } else {
                        None
                    };
                    let m_scalar = if m_struct.is_none() {
                        Some(lower_expr(b, &args[0].expr).0)
                    } else {
                        None
                    };
                    let mut vals = Vec::with_capacity(dest_slots.len());
                    for (fname, _, fty) in dest_slots {
                        let (av, _) = b.read_var(&format!("{avar}__f_{fname}"));
                        let (bv, _) = b.read_var(&format!("{bvar}__f_{fname}"));
                        let cond = if let Some(mv) = &m_struct {
                            let (lane_m, _) = b.read_var(&format!("{mv}__f_{fname}"));
                            let z = b.const_int(0);
                            b.emit(OpCode::NotEq, IrType::Bool, 0, lane_m, z)
                        } else {
                            m_scalar.unwrap()
                        };
                        vals.push(emit_select_val(b, cond, av, bv, *fty));
                    }
                    write_staged_slots(b, dest_slots, &vals);
                    true
                }
                "BoundedVec" if dest_slots.len() == 2 => {
                    let cap = type_args
                        .get(1)
                        .and_then(|ta| eval_type_arg_i64_ir(ta, b.consts))
                        .unwrap_or(8)
                        .max(1) as usize;
                    let cap_v = b.const_int(cap as i64);
                    let cidx = b.func.calls.len() as u32;
                    b.func.calls.push(CallExtra {
                        callee: "arena_new".to_string(),
                        args: vec![cap_v],
                        inout_slots: Vec::new(),
                    });
                    let av = b.emit(OpCode::Call, IrType::I64, 0, cidx, 0);
                    *b.lift_counter += 1;
                    let tmp_buf = format!("__bvec_init_{}", *b.lift_counter);
                    let buf_slot = b.alloc_slot(&tmp_buf, IrType::I64, av);
                    let init_elems: &[Expr] = match args.first().map(|a| &a.expr) {
                        Some(Expr::ArrayLit { elements, .. }) => elements.as_slice(),
                        _ => &[],
                    };
                    let init_len = init_elems.len().min(cap);
                    for i in 0..cap {
                        let ev = if let Some(el) = init_elems.get(i) {
                            lower_expr(b, el).0
                        } else {
                            b.const_int(0)
                        };
                        let (cur_a, _) = b.read_var(&tmp_buf);
                        let pidx = b.func.calls.len() as u32;
                        b.func.calls.push(CallExtra {
                            callee: "arena_push".to_string(),
                            args: vec![cur_a, ev],
                            inout_slots: vec![(0, buf_slot)],
                        });
                        let _ = b.emit(OpCode::Call, IrType::I64, 0, pidx, 0);
                        let reloaded = b.emit(OpCode::Move, IrType::I64, 1, buf_slot, 0);
                        b.slot_values.insert(buf_slot, reloaded);
                    }
                    let (final_buf, _) = b.read_var(&tmp_buf);
                    let len_v = b.const_int(init_len as i64);
                    write_staged_slots(b, dest_slots, &[final_buf, len_v]);
                    true
                }
                _ => false,
            }
        }
        Expr::MethodCall {
            receiver,
            method,
            args,
            ..
        } => {
            if method == "conj" && args.is_empty() {
                let Some(rvar) = read_or_materialize_sroa(b, receiver) else {
                    return false;
                };
                let Some(sname) = b.struct_locals.get(&rvar).cloned() else {
                    return false;
                };
                if sname.starts_with("__Complex_") && dest_slots.len() == 2 {
                    let fty = dest_slots[0].2;
                    let (re, _) = b.read_var(&format!("{rvar}__f_re"));
                    let (im, _) = b.read_var(&format!("{rvar}__f_im"));
                    let neg_im = b.emit(OpCode::Neg, fty, 0, im, 0);
                    write_staged_slots(b, dest_slots, &[re, neg_im]);
                    return true;
                }
                if sname.starts_with("__Quaternion_") && dest_slots.len() == 4 {
                    let fty = dest_slots[0].2;
                    let (qw, _) = b.read_var(&format!("{rvar}__f_w"));
                    let (qx, _) = b.read_var(&format!("{rvar}__f_x"));
                    let (qy, _) = b.read_var(&format!("{rvar}__f_y"));
                    let (qz, _) = b.read_var(&format!("{rvar}__f_z"));
                    let nx = b.emit(OpCode::Neg, fty, 0, qx, 0);
                    let ny = b.emit(OpCode::Neg, fty, 0, qy, 0);
                    let nz = b.emit(OpCode::Neg, fty, 0, qz, 0);
                    write_staged_slots(b, dest_slots, &[qw, nx, ny, nz]);
                    return true;
                }
            }
            if method == "rotate_vec3" && args.len() == 3 && dest_slots.len() == 3 {
                let Some(qvar) = read_or_materialize_sroa(b, receiver) else {
                    return false;
                };
                let Some(sname) = b.struct_locals.get(&qvar).cloned() else {
                    return false;
                };
                if !sname.starts_with("__Quaternion_") {
                    return false;
                }
                let fty = dest_slots[0].2;
                let (qw, _) = b.read_var(&format!("{qvar}__f_w"));
                let (qx, _) = b.read_var(&format!("{qvar}__f_x"));
                let (qy, _) = b.read_var(&format!("{qvar}__f_y"));
                let (qz, _) = b.read_var(&format!("{qvar}__f_z"));
                let (vx0, vx_ty) = lower_expr(b, &args[0].expr);
                let (vy0, vy_ty) = lower_expr(b, &args[1].expr);
                let (vz0, vz_ty) = lower_expr(b, &args[2].expr);
                let vx = coerce_val_to_ty(b, vx0, vx_ty, fty);
                let vy = coerce_val_to_ty(b, vy0, vy_ty, fty);
                let vz = coerce_val_to_ty(b, vz0, vz_ty, fty);
                let two = if fty == IrType::F64 {
                    b.const_float(2.0)
                } else {
                    b.const_int(2)
                };
                // t = 2 * (q_xyz x v)
                let qy_vz = b.emit(OpCode::Mul, fty, 0, qy, vz);
                let qz_vy = b.emit(OpCode::Mul, fty, 0, qz, vy);
                let c0x = b.emit(OpCode::Sub, fty, 0, qy_vz, qz_vy);
                let tx = b.emit(OpCode::Mul, fty, 0, two, c0x);

                let qz_vx = b.emit(OpCode::Mul, fty, 0, qz, vx);
                let qx_vz = b.emit(OpCode::Mul, fty, 0, qx, vz);
                let c0y = b.emit(OpCode::Sub, fty, 0, qz_vx, qx_vz);
                let ty = b.emit(OpCode::Mul, fty, 0, two, c0y);

                let qx_vy = b.emit(OpCode::Mul, fty, 0, qx, vy);
                let qy_vx = b.emit(OpCode::Mul, fty, 0, qy, vx);
                let c0z = b.emit(OpCode::Sub, fty, 0, qx_vy, qy_vx);
                let tz = b.emit(OpCode::Mul, fty, 0, two, c0z);

                // c = q_xyz x t; v' = v + qw * t + c
                let qy_tz = b.emit(OpCode::Mul, fty, 0, qy, tz);
                let qz_ty = b.emit(OpCode::Mul, fty, 0, qz, ty);
                let cx = b.emit(OpCode::Sub, fty, 0, qy_tz, qz_ty);
                let qw_tx = b.emit(OpCode::Mul, fty, 0, qw, tx);
                let ox0 = b.emit(OpCode::Add, fty, 0, vx, qw_tx);
                let ox = b.emit(OpCode::Add, fty, 0, ox0, cx);

                let qz_tx = b.emit(OpCode::Mul, fty, 0, qz, tx);
                let qx_tz = b.emit(OpCode::Mul, fty, 0, qx, tz);
                let cy = b.emit(OpCode::Sub, fty, 0, qz_tx, qx_tz);
                let qw_ty = b.emit(OpCode::Mul, fty, 0, qw, ty);
                let oy0 = b.emit(OpCode::Add, fty, 0, vy, qw_ty);
                let oy = b.emit(OpCode::Add, fty, 0, oy0, cy);

                let qx_ty = b.emit(OpCode::Mul, fty, 0, qx, ty);
                let qy_tx = b.emit(OpCode::Mul, fty, 0, qy, tx);
                let cz = b.emit(OpCode::Sub, fty, 0, qx_ty, qy_tx);
                let qw_tz = b.emit(OpCode::Mul, fty, 0, qw, tz);
                let oz0 = b.emit(OpCode::Add, fty, 0, vz, qw_tz);
                let oz = b.emit(OpCode::Add, fty, 0, oz0, cz);

                write_staged_slots(b, dest_slots, &[ox, oy, oz]);
                return true;
            }
            if matches!(method.as_str(), "min" | "max") && args.len() == 1 {
                let Some(avar) = read_or_materialize_sroa(b, receiver) else {
                    return false;
                };
                if !b
                    .struct_locals
                    .get(&avar)
                    .is_some_and(|s| s.starts_with("__Simd_"))
                {
                    return false;
                }
                let Some(bvar) = read_or_materialize_sroa(b, &args[0].expr) else {
                    return false;
                };
                let cmp = if method == "min" {
                    OpCode::Lt
                } else {
                    OpCode::Gt
                };
                let mut vals = Vec::with_capacity(dest_slots.len());
                for (fname, _, fty) in dest_slots {
                    let (av, _) = b.read_var(&format!("{avar}__f_{fname}"));
                    let (bv, _) = b.read_var(&format!("{bvar}__f_{fname}"));
                    let cond = b.emit(cmp, IrType::Bool, 0, av, bv);
                    vals.push(emit_select_val(b, cond, av, bv, *fty));
                }
                write_staged_slots(b, dest_slots, &vals);
                return true;
            }
            false
        }
        Expr::Binary { op, lhs, rhs, .. }
            if matches!(
                op,
                BinOp::Add
                    | BinOp::Sub
                    | BinOp::Mul
                    | BinOp::Div
                    | BinOp::BitAnd
                    | BinOp::BitOr
                    | BinOp::BitXor
            ) =>
        {
            let ls = infer_struct_return_type(b, lhs);
            let rs = infer_struct_return_type(b, rhs);
            let Some(sname) = ls.clone().or_else(|| rs.clone()) else {
                return false;
            };
            if sname.starts_with("__Complex_") && dest_slots.len() == 2 {
                let fty = dest_slots[0].2;
                let zero = if fty == IrType::F64 {
                    b.const_float(0.0)
                } else {
                    b.const_int(0)
                };
                let (ar, ai) = if ls.is_some() {
                    let Some(lv) = read_or_materialize_sroa(b, lhs) else {
                        return false;
                    };
                    (
                        b.read_var(&format!("{lv}__f_re")).0,
                        b.read_var(&format!("{lv}__f_im")).0,
                    )
                } else {
                    let (sv, sty) = lower_expr(b, lhs);
                    (coerce_val_to_ty(b, sv, sty, fty), zero)
                };
                let (br, bi) = if rs.is_some() {
                    let Some(rv) = read_or_materialize_sroa(b, rhs) else {
                        return false;
                    };
                    (
                        b.read_var(&format!("{rv}__f_re")).0,
                        b.read_var(&format!("{rv}__f_im")).0,
                    )
                } else {
                    let (sv, sty) = lower_expr(b, rhs);
                    (coerce_val_to_ty(b, sv, sty, fty), zero)
                };
                let (orr, oii) = match op {
                    BinOp::Add => (
                        b.emit(OpCode::Add, fty, 0, ar, br),
                        b.emit(OpCode::Add, fty, 0, ai, bi),
                    ),
                    BinOp::Sub => (
                        b.emit(OpCode::Sub, fty, 0, ar, br),
                        b.emit(OpCode::Sub, fty, 0, ai, bi),
                    ),
                    BinOp::Mul => {
                        let p1 = b.emit(OpCode::Mul, fty, 0, ar, br);
                        let p2 = b.emit(OpCode::Mul, fty, 0, ai, bi);
                        let p3 = b.emit(OpCode::Mul, fty, 0, ar, bi);
                        let p4 = b.emit(OpCode::Mul, fty, 0, ai, br);
                        (
                            b.emit(OpCode::Sub, fty, 0, p1, p2),
                            b.emit(OpCode::Add, fty, 0, p3, p4),
                        )
                    }
                    BinOp::Div => {
                        let br2 = b.emit(OpCode::Mul, fty, 0, br, br);
                        let bi2 = b.emit(OpCode::Mul, fty, 0, bi, bi);
                        let den = b.emit(OpCode::Add, fty, 0, br2, bi2);
                        let n1 = b.emit(OpCode::Mul, fty, 0, ar, br);
                        let n2 = b.emit(OpCode::Mul, fty, 0, ai, bi);
                        let nr = b.emit(OpCode::Add, fty, 0, n1, n2);
                        let n3 = b.emit(OpCode::Mul, fty, 0, ai, br);
                        let n4 = b.emit(OpCode::Mul, fty, 0, ar, bi);
                        let ni = b.emit(OpCode::Sub, fty, 0, n3, n4);
                        (
                            b.emit(OpCode::Div, fty, 0, nr, den),
                            b.emit(OpCode::Div, fty, 0, ni, den),
                        )
                    }
                    _ => return false,
                };
                write_staged_slots(b, dest_slots, &[orr, oii]);
                return true;
            }
            if sname.starts_with("__Quaternion_") && dest_slots.len() == 4 {
                let fty = dest_slots[0].2;
                let zero = if fty == IrType::F64 {
                    b.const_float(0.0)
                } else {
                    b.const_int(0)
                };
                let (aw, ax, ay, az) = if ls.is_some() {
                    let Some(lv) = read_or_materialize_sroa(b, lhs) else {
                        return false;
                    };
                    (
                        b.read_var(&format!("{lv}__f_w")).0,
                        b.read_var(&format!("{lv}__f_x")).0,
                        b.read_var(&format!("{lv}__f_y")).0,
                        b.read_var(&format!("{lv}__f_z")).0,
                    )
                } else {
                    let (sv, sty) = lower_expr(b, lhs);
                    (coerce_val_to_ty(b, sv, sty, fty), zero, zero, zero)
                };
                let (bw, bx, by, bz) = if rs.is_some() {
                    let Some(rv) = read_or_materialize_sroa(b, rhs) else {
                        return false;
                    };
                    (
                        b.read_var(&format!("{rv}__f_w")).0,
                        b.read_var(&format!("{rv}__f_x")).0,
                        b.read_var(&format!("{rv}__f_y")).0,
                        b.read_var(&format!("{rv}__f_z")).0,
                    )
                } else {
                    let (sv, sty) = lower_expr(b, rhs);
                    (coerce_val_to_ty(b, sv, sty, fty), zero, zero, zero)
                };
                let vals = match op {
                    BinOp::Add => vec![
                        b.emit(OpCode::Add, fty, 0, aw, bw),
                        b.emit(OpCode::Add, fty, 0, ax, bx),
                        b.emit(OpCode::Add, fty, 0, ay, by),
                        b.emit(OpCode::Add, fty, 0, az, bz),
                    ],
                    BinOp::Sub => vec![
                        b.emit(OpCode::Sub, fty, 0, aw, bw),
                        b.emit(OpCode::Sub, fty, 0, ax, bx),
                        b.emit(OpCode::Sub, fty, 0, ay, by),
                        b.emit(OpCode::Sub, fty, 0, az, bz),
                    ],
                    BinOp::Mul => {
                        // Hamilton product:
                        // w = aw*bw - ax*bx - ay*by - az*bz
                        let ww = b.emit(OpCode::Mul, fty, 0, aw, bw);
                        let xx = b.emit(OpCode::Mul, fty, 0, ax, bx);
                        let yy = b.emit(OpCode::Mul, fty, 0, ay, by);
                        let zz = b.emit(OpCode::Mul, fty, 0, az, bz);
                        let w1 = b.emit(OpCode::Sub, fty, 0, ww, xx);
                        let w2 = b.emit(OpCode::Sub, fty, 0, w1, yy);
                        let rw = b.emit(OpCode::Sub, fty, 0, w2, zz);
                        // x = aw*bx + ax*bw + ay*bz - az*by
                        let x0 = b.emit(OpCode::Mul, fty, 0, aw, bx);
                        let x1 = b.emit(OpCode::Mul, fty, 0, ax, bw);
                        let x2 = b.emit(OpCode::Mul, fty, 0, ay, bz);
                        let x3 = b.emit(OpCode::Mul, fty, 0, az, by);
                        let xa = b.emit(OpCode::Add, fty, 0, x0, x1);
                        let xb = b.emit(OpCode::Add, fty, 0, xa, x2);
                        let rx = b.emit(OpCode::Sub, fty, 0, xb, x3);
                        // y = aw*by - ax*bz + ay*bw + az*bx
                        let y0 = b.emit(OpCode::Mul, fty, 0, aw, by);
                        let y1 = b.emit(OpCode::Mul, fty, 0, ax, bz);
                        let y2 = b.emit(OpCode::Mul, fty, 0, ay, bw);
                        let y3 = b.emit(OpCode::Mul, fty, 0, az, bx);
                        let ya = b.emit(OpCode::Sub, fty, 0, y0, y1);
                        let yb = b.emit(OpCode::Add, fty, 0, ya, y2);
                        let ry = b.emit(OpCode::Add, fty, 0, yb, y3);
                        // z = aw*bz + ax*by - ay*bx + az*bw
                        let z0 = b.emit(OpCode::Mul, fty, 0, aw, bz);
                        let z1 = b.emit(OpCode::Mul, fty, 0, ax, by);
                        let z2 = b.emit(OpCode::Mul, fty, 0, ay, bx);
                        let z3 = b.emit(OpCode::Mul, fty, 0, az, bw);
                        let za = b.emit(OpCode::Add, fty, 0, z0, z1);
                        let zb = b.emit(OpCode::Sub, fty, 0, za, z2);
                        let rz = b.emit(OpCode::Add, fty, 0, zb, z3);
                        vec![rw, rx, ry, rz]
                    }
                    _ => return false,
                };
                write_staged_slots(b, dest_slots, &vals);
                return true;
            }
            if sname.starts_with("__Simd_") && !dest_slots.is_empty() {
                let fty = dest_slots[0].2;
                let l_var = if ls.is_some() {
                    read_or_materialize_sroa(b, lhs)
                } else {
                    None
                };
                let l_sc = if l_var.is_none() {
                    let (sv, sty) = lower_expr(b, lhs);
                    Some(coerce_val_to_ty(b, sv, sty, fty))
                } else {
                    None
                };
                let r_var = if rs.is_some() {
                    read_or_materialize_sroa(b, rhs)
                } else {
                    None
                };
                let r_sc = if r_var.is_none() {
                    let (sv, sty) = lower_expr(b, rhs);
                    Some(coerce_val_to_ty(b, sv, sty, fty))
                } else {
                    None
                };
                let ir_op = match op {
                    BinOp::Add => OpCode::Add,
                    BinOp::Sub => OpCode::Sub,
                    BinOp::Mul => OpCode::Mul,
                    BinOp::Div => OpCode::Div,
                    BinOp::BitAnd => OpCode::BitAnd,
                    BinOp::BitOr => OpCode::BitOr,
                    BinOp::BitXor => OpCode::BitXor,
                    _ => return false,
                };
                let mut vals = Vec::with_capacity(dest_slots.len());
                for (fname, _, _) in dest_slots {
                    let lv = if let Some(v) = &l_var {
                        b.read_var(&format!("{v}__f_{fname}")).0
                    } else {
                        l_sc.unwrap()
                    };
                    let rv = if let Some(v) = &r_var {
                        b.read_var(&format!("{v}__f_{fname}")).0
                    } else {
                        r_sc.unwrap()
                    };
                    vals.push(b.emit(ir_op, fty, 0, lv, rv));
                }
                write_staged_slots(b, dest_slots, &vals);
                return true;
            }
            false
        }
        Expr::IfExpr {
            cond,
            then_expr,
            else_expr,
            ..
        } if infer_struct_return_type(b, then_expr).is_some()
            || infer_struct_return_type(b, else_expr).is_some() =>
        {
            let (cv, _) = lower_expr(b, cond);
            let t_bb = b.new_block("sroa_if_t");
            let e_bb = b.new_block("sroa_if_e");
            let m_bb = b.new_block("sroa_if_m");
            let br = b.func.branches.len() as u32;
            b.func.branches.push(BranchExtra {
                cond: cv,
                then_bb: t_bb,
                else_bb: e_bb,
            });
            b.emit(OpCode::BranchIf, IrType::Void, 0, br, 0);
            let pre = b.slot_values.clone();
            b.cur_bb = t_bb;
            let _ = try_lower_expr_into_struct_slots(b, then_expr, dest_slots);
            if !b.is_terminated(b.cur_bb) {
                b.emit(OpCode::Jump, IrType::Void, 0, m_bb, 0);
            }
            b.slot_values = pre;
            b.cur_bb = e_bb;
            let _ = try_lower_expr_into_struct_slots(b, else_expr, dest_slots);
            if !b.is_terminated(b.cur_bb) {
                b.emit(OpCode::Jump, IrType::Void, 0, m_bb, 0);
            }
            b.cur_bb = m_bb;
            reload_slots(b);
            true
        }
        _ => false,
    }
}

fn try_lower_sroa_struct_equality(
    b: &mut FnBuilder<'_>,
    op: BinOp,
    lhs: &Expr,
    rhs: &Expr,
) -> Option<ValueId> {
    let sname = infer_struct_return_type(b, lhs)?;
    if !(sname.starts_with("__Complex_")
        || sname.starts_with("__Quaternion_")
        || sname.starts_with("__Simd_"))
    {
        return None;
    }
    let sfields = b.scalar_structs.get(&sname)?.clone();
    let lvar = read_or_materialize_sroa(b, lhs)?;
    let rvar = read_or_materialize_sroa(b, rhs)?;
    let mut acc: Option<ValueId> = None;
    for (fname, _) in &sfields {
        let (lv, _) = b.read_var(&format!("{lvar}__f_{fname}"));
        let (rv, _) = b.read_var(&format!("{rvar}__f_{fname}"));
        let eq = b.emit(OpCode::Eq, IrType::Bool, 0, lv, rv);
        acc = Some(match acc {
            None => eq,
            Some(prev) => b.emit(OpCode::And, IrType::Bool, 0, prev, eq),
        });
    }
    let all_eq = acc?;
    Some(if op == BinOp::NotEq {
        b.emit(OpCode::Not, IrType::Bool, 0, all_eq, 0)
    } else {
        all_eq
    })
}

fn try_lower_builtin_method_call(
    b: &mut FnBuilder<'_>,
    receiver: &Expr,
    method: &str,
    args: &[CallArg],
) -> Option<(ValueId, IrType)> {
    // 1. BoundedVec & Slice & Grid methods on named variables
    if let Expr::Path { segments, .. } = receiver {
        if segments.len() == 1 {
            let rname = &segments[0];
            if b.struct_locals.get(rname).map(String::as_str) == Some("__BoundedVec_i64") {
                match method {
                    "push" if args.len() == 1 => {
                        let (ev, _) = lower_expr(b, &args[0].expr);
                        let buf_name = format!("{rname}__f_buf");
                        let len_name = format!("{rname}__f_len");
                        let &(buf_slot, _) = b.locals.get(&buf_name)?;
                        let &(len_slot, _) = b.locals.get(&len_name)?;
                        let (buf_v, _) = b.read_var(&buf_name);
                        let (len_v, _) = b.read_var(&len_name);
                        let sidx = b.func.calls.len() as u32;
                        b.func.calls.push(CallExtra {
                            callee: "arena_set".to_string(),
                            args: vec![buf_v, len_v, ev],
                            inout_slots: vec![(0, buf_slot)],
                        });
                        let _ = b.emit(OpCode::Call, IrType::Void, 0, sidx, 0);
                        let reloaded_buf = b.emit(OpCode::Move, IrType::I64, 1, buf_slot, 0);
                        b.slot_values.insert(buf_slot, reloaded_buf);
                        let one = b.const_int(1);
                        let next_len = b.emit(OpCode::Add, IrType::I64, 0, len_v, one);
                        b.emit(OpCode::Move, IrType::I64, 0, len_slot, next_len);
                        b.slot_values.insert(len_slot, next_len);
                        return Some((b.const_int(0), IrType::Void));
                    }
                    "pop" if args.is_empty() => {
                        let buf_name = format!("{rname}__f_buf");
                        let len_name = format!("{rname}__f_len");
                        let &(len_slot, _) = b.locals.get(&len_name)?;
                        let (len_v, _) = b.read_var(&len_name);
                        let one = b.const_int(1);
                        let next_len = b.emit(OpCode::Sub, IrType::I64, 0, len_v, one);
                        b.emit(OpCode::Move, IrType::I64, 0, len_slot, next_len);
                        b.slot_values.insert(len_slot, next_len);
                        let (buf_v, _) = b.read_var(&buf_name);
                        let gidx = b.func.calls.len() as u32;
                        b.func.calls.push(CallExtra {
                            callee: "arena_get".to_string(),
                            args: vec![buf_v, next_len],
                            inout_slots: Vec::new(),
                        });
                        return Some((b.emit(OpCode::Call, IrType::I64, 0, gidx, 0), IrType::I64));
                    }
                    "clear" if args.is_empty() => {
                        let len_name = format!("{rname}__f_len");
                        let &(len_slot, _) = b.locals.get(&len_name)?;
                        let zero = b.const_int(0);
                        b.emit(OpCode::Move, IrType::I64, 0, len_slot, zero);
                        b.slot_values.insert(len_slot, zero);
                        return Some((zero, IrType::Void));
                    }
                    "len" if args.is_empty() => {
                        return Some(b.read_var(&format!("{rname}__f_len")));
                    }
                    "capacity" if args.is_empty() => {
                        let cap = b.bvec_caps.get(rname).copied().unwrap_or(0);
                        return Some((b.const_int(cap as i64), IrType::I64));
                    }
                    "is_empty" if args.is_empty() => {
                        let (lv, _) = b.read_var(&format!("{rname}__f_len"));
                        let z = b.const_int(0);
                        return Some((b.emit(OpCode::Eq, IrType::Bool, 0, lv, z), IrType::Bool));
                    }
                    "is_full" if args.is_empty() => {
                        let (lv, _) = b.read_var(&format!("{rname}__f_len"));
                        let cap = b.bvec_caps.get(rname).copied().unwrap_or(0);
                        let cv = b.const_int(cap as i64);
                        return Some((b.emit(OpCode::Eq, IrType::Bool, 0, lv, cv), IrType::Bool));
                    }
                    _ => {}
                }
            }
            if matches!(
                b.struct_locals.get(rname).map(String::as_str),
                Some("__Slice_i64" | "__Slice_f64")
            ) && args.is_empty()
            {
                match method {
                    "len" => return Some(b.read_var(&format!("{rname}__f_len"))),
                    "is_empty" => {
                        let (lv, _) = b.read_var(&format!("{rname}__f_len"));
                        let z = b.const_int(0);
                        return Some((b.emit(OpCode::Eq, IrType::Bool, 0, lv, z), IrType::Bool));
                    }
                    _ => {}
                }
            }
            if let Some(&(rows, cols)) = b.grid_dims.get(rname) {
                if args.is_empty() {
                    match method {
                        "rows" => return Some((b.const_int(rows as i64), IrType::I64)),
                        "cols" => return Some((b.const_int(cols as i64), IrType::I64)),
                        _ => {}
                    }
                }
            }
        }
    }

    // 2. Slice expression `.len()` / `.is_empty()`
    if matches!(receiver, Expr::Slice { .. })
        && args.is_empty()
        && matches!(method, "len" | "is_empty")
    {
        let tmp = lower_expr_to_temp_struct(b, receiver)?;
        let (lv, _) = b.read_var(&format!("{tmp}__f_len"));
        if method == "len" {
            return Some((lv, IrType::I64));
        }
        let z = b.const_int(0);
        return Some((b.emit(OpCode::Eq, IrType::Bool, 0, lv, z), IrType::Bool));
    }

    // 2b. Built-in `.at(idx)` / `.at(r, c)` zero-bounds-check verified indexing
    if method == "at" {
        let user_impl_at = if let Expr::Path { segments, .. } = receiver {
            segments.len() == 1
                && b.struct_locals
                    .get(&segments[0])
                    .is_some_and(|sn| b.impl_methods.contains_key(&(sn.clone(), "at".to_string())))
        } else {
            infer_struct_return_type(b, receiver)
                .is_some_and(|sn| b.impl_methods.contains_key(&(sn, "at".to_string())))
        };
        if !user_impl_at {
            if args.len() == 1 {
                let sp = receiver.span();
                return Some(lower_expr(
                    b,
                    &Expr::Index {
                        receiver: Box::new(receiver.clone()),
                        index: Box::new(args[0].expr.clone()),
                        span: sp,
                    },
                ));
            } else if args.len() == 2 {
                let sp = receiver.span();
                return Some(lower_expr(
                    b,
                    &Expr::MultiIndex {
                        receiver: Box::new(receiver.clone()),
                        indices: vec![args[0].expr.clone(), args[1].expr.clone()],
                        span: sp,
                    },
                ));
            }
        }
    }

    // 3. Fixed[Bits, Frac] scalar methods
    if let Some(frac) = infer_fixed_frac(b, receiver) {
        if args.is_empty() {
            match method {
                "raw" => return Some(lower_expr(b, receiver)),
                "to_i64" | "to_int" => {
                    let (rv, _) = lower_expr(b, receiver);
                    let scale = b.const_int(1i64 << frac);
                    return Some((b.emit(OpCode::Div, IrType::I64, 0, rv, scale), IrType::I64));
                }
                "to_f64" => {
                    let (rv, _) = lower_expr(b, receiver);
                    let cidx = b.func.calls.len() as u32;
                    b.func.calls.push(CallExtra {
                        callee: "i64_to_f64".to_string(),
                        args: vec![rv],
                        inout_slots: Vec::new(),
                    });
                    let fv = b.emit(OpCode::Call, IrType::F64, 0, cidx, 0);
                    let scale_f = b.const_float((1u64 << frac) as f64);
                    return Some((
                        b.emit(OpCode::Div, IrType::F64, 0, fv, scale_f),
                        IrType::F64,
                    ));
                }
                "frac_bits" => return Some((b.const_int(i64::from(frac)), IrType::I64)),
                "abs" => {
                    let (rv, _) = lower_expr(b, receiver);
                    let z = b.const_int(0);
                    let is_neg = b.emit(OpCode::Lt, IrType::Bool, 0, rv, z);
                    let neg_v = b.emit(OpCode::Neg, IrType::I64, 0, rv, 0);
                    return Some((
                        emit_select_val(b, is_neg, neg_v, rv, IrType::I64),
                        IrType::I64,
                    ));
                }
                _ => {}
            }
        }
    }

    // 4. Complex / Quaternion / Simd scalar-returning methods (`.norm_sq()`, `.reduce_*()`, `.dot()`)
    if let Some(sname) = infer_struct_return_type(b, receiver) {
        if method == "norm_sq"
            && args.is_empty()
            && (sname.starts_with("__Complex_") || sname.starts_with("__Quaternion_"))
        {
            let rvar = read_or_materialize_sroa(b, receiver)?;
            let sfields = b.scalar_structs.get(&sname)?.clone();
            let fty = sfields[0].1;
            let mut acc: Option<ValueId> = None;
            for (fname, _) in &sfields {
                let (fv, _) = b.read_var(&format!("{rvar}__f_{fname}"));
                let sq = b.emit(OpCode::Mul, fty, 0, fv, fv);
                acc = Some(match acc {
                    None => sq,
                    Some(prev) => b.emit(OpCode::Add, fty, 0, prev, sq),
                });
            }
            return Some((acc?, fty));
        }
        if let Some((et_str, lanes)) = parse_simd_sroa_name(&sname) {
            let fty = if et_str == "f64" {
                IrType::F64
            } else {
                IrType::I64
            };
            match method {
                "reduce_add" | "reduce_mul" | "reduce_min" | "reduce_max" if args.is_empty() => {
                    let rvar = read_or_materialize_sroa(b, receiver)?;
                    let (first, _) = b.read_var(&format!("{rvar}__f_x0"));
                    let mut acc = first;
                    for i in 1..lanes {
                        let (lv, _) = b.read_var(&format!("{rvar}__f_x{i}"));
                        acc = match method {
                            "reduce_add" => b.emit(OpCode::Add, fty, 0, acc, lv),
                            "reduce_mul" => b.emit(OpCode::Mul, fty, 0, acc, lv),
                            "reduce_min" => {
                                let c = b.emit(OpCode::Lt, IrType::Bool, 0, lv, acc);
                                emit_select_val(b, c, lv, acc, fty)
                            }
                            _ => {
                                let c = b.emit(OpCode::Gt, IrType::Bool, 0, lv, acc);
                                emit_select_val(b, c, lv, acc, fty)
                            }
                        };
                    }
                    return Some((acc, fty));
                }
                "dot" if args.len() == 1 => {
                    let avar = read_or_materialize_sroa(b, receiver)?;
                    let bvar = read_or_materialize_sroa(b, &args[0].expr)?;
                    let mut acc: Option<ValueId> = None;
                    for i in 0..lanes {
                        let (av, _) = b.read_var(&format!("{avar}__f_x{i}"));
                        let (bv, _) = b.read_var(&format!("{bvar}__f_x{i}"));
                        let p = b.emit(OpCode::Mul, fty, 0, av, bv);
                        acc = Some(match acc {
                            None => p,
                            Some(prev) => b.emit(OpCode::Add, fty, 0, prev, p),
                        });
                    }
                    return Some((acc?, fty));
                }
                _ => {}
            }
        }
    }

    // 5. `char` Unicode scalar methods
    if args.is_empty()
        && matches!(
            method,
            "to_u32"
                | "is_ascii_digit"
                | "is_ascii_alpha"
                | "is_ascii_alphanumeric"
                | "is_whitespace"
                | "to_ascii_upper"
                | "to_ascii_lower"
        )
    {
        let (cv, _) = lower_expr(b, receiver);
        match method {
            "to_u32" => return Some((cv, IrType::I64)),
            "is_ascii_digit" => {
                let c0 = b.const_int(i64::from(b'0'));
                let c9 = b.const_int(i64::from(b'9'));
                let ge = b.emit(OpCode::GtEq, IrType::Bool, 0, cv, c0);
                let le = b.emit(OpCode::LtEq, IrType::Bool, 0, cv, c9);
                return Some((b.emit(OpCode::And, IrType::Bool, 0, ge, le), IrType::Bool));
            }
            "is_ascii_alpha" => {
                let ua = b.const_int(i64::from(b'A'));
                let uz = b.const_int(i64::from(b'Z'));
                let la = b.const_int(i64::from(b'a'));
                let lz = b.const_int(i64::from(b'z'));
                let u1 = b.emit(OpCode::GtEq, IrType::Bool, 0, cv, ua);
                let u2 = b.emit(OpCode::LtEq, IrType::Bool, 0, cv, uz);
                let is_u = b.emit(OpCode::And, IrType::Bool, 0, u1, u2);
                let l1 = b.emit(OpCode::GtEq, IrType::Bool, 0, cv, la);
                let l2 = b.emit(OpCode::LtEq, IrType::Bool, 0, cv, lz);
                let is_l = b.emit(OpCode::And, IrType::Bool, 0, l1, l2);
                return Some((
                    b.emit(OpCode::Or, IrType::Bool, 0, is_u, is_l),
                    IrType::Bool,
                ));
            }
            "is_ascii_alphanumeric" => {
                let c0 = b.const_int(i64::from(b'0'));
                let c9 = b.const_int(i64::from(b'9'));
                let d1 = b.emit(OpCode::GtEq, IrType::Bool, 0, cv, c0);
                let d2 = b.emit(OpCode::LtEq, IrType::Bool, 0, cv, c9);
                let is_d = b.emit(OpCode::And, IrType::Bool, 0, d1, d2);
                let ua = b.const_int(i64::from(b'A'));
                let uz = b.const_int(i64::from(b'Z'));
                let la = b.const_int(i64::from(b'a'));
                let lz = b.const_int(i64::from(b'z'));
                let u1 = b.emit(OpCode::GtEq, IrType::Bool, 0, cv, ua);
                let u2 = b.emit(OpCode::LtEq, IrType::Bool, 0, cv, uz);
                let is_u = b.emit(OpCode::And, IrType::Bool, 0, u1, u2);
                let l1 = b.emit(OpCode::GtEq, IrType::Bool, 0, cv, la);
                let l2 = b.emit(OpCode::LtEq, IrType::Bool, 0, cv, lz);
                let is_l = b.emit(OpCode::And, IrType::Bool, 0, l1, l2);
                let is_a = b.emit(OpCode::Or, IrType::Bool, 0, is_u, is_l);
                return Some((
                    b.emit(OpCode::Or, IrType::Bool, 0, is_d, is_a),
                    IrType::Bool,
                ));
            }
            "is_whitespace" => {
                let sp = b.const_int(32);
                let t0 = b.const_int(9);
                let t1 = b.const_int(13);
                let is_sp = b.emit(OpCode::Eq, IrType::Bool, 0, cv, sp);
                let r1 = b.emit(OpCode::GtEq, IrType::Bool, 0, cv, t0);
                let r2 = b.emit(OpCode::LtEq, IrType::Bool, 0, cv, t1);
                let is_ctl = b.emit(OpCode::And, IrType::Bool, 0, r1, r2);
                return Some((
                    b.emit(OpCode::Or, IrType::Bool, 0, is_sp, is_ctl),
                    IrType::Bool,
                ));
            }
            "to_ascii_upper" => {
                let la = b.const_int(i64::from(b'a'));
                let lz = b.const_int(i64::from(b'z'));
                let l1 = b.emit(OpCode::GtEq, IrType::Bool, 0, cv, la);
                let l2 = b.emit(OpCode::LtEq, IrType::Bool, 0, cv, lz);
                let is_l = b.emit(OpCode::And, IrType::Bool, 0, l1, l2);
                let d32 = b.const_int(32);
                let up = b.emit(OpCode::Sub, IrType::I64, 0, cv, d32);
                return Some((emit_select_val(b, is_l, up, cv, IrType::I64), IrType::I64));
            }
            "to_ascii_lower" => {
                let ua = b.const_int(i64::from(b'A'));
                let uz = b.const_int(i64::from(b'Z'));
                let u1 = b.emit(OpCode::GtEq, IrType::Bool, 0, cv, ua);
                let u2 = b.emit(OpCode::LtEq, IrType::Bool, 0, cv, uz);
                let is_u = b.emit(OpCode::And, IrType::Bool, 0, u1, u2);
                let d32 = b.const_int(32);
                let lo = b.emit(OpCode::Add, IrType::I64, 0, cv, d32);
                return Some((emit_select_val(b, is_u, lo, cv, IrType::I64), IrType::I64));
            }
            _ => {}
        }
    }

    None
}

fn try_lower_builtin_call(
    b: &mut FnBuilder<'_>,
    callee_name: &str,
    type_args: &[TypeArg],
    args: &[CallArg],
) -> Option<(ValueId, IrType)> {
    match callee_name {
        "Fixed" if type_args.len() >= 2 && args.len() == 1 => {
            let frac = eval_type_arg_i64_ir(&type_args[1], b.consts)?.clamp(1, 62) as u32;
            let scale_f = (1i64 << frac) as f64;
            match &args[0].expr {
                Expr::FloatLit { value, .. } => {
                    return Some((b.const_int((*value * scale_f).round() as i64), IrType::I64));
                }
                Expr::UnaryNeg { inner, .. } if matches!(inner.as_ref(), Expr::FloatLit { .. }) => {
                    if let Expr::FloatLit { value, .. } = inner.as_ref() {
                        return Some((
                            b.const_int((-*value * scale_f).round() as i64),
                            IrType::I64,
                        ));
                    }
                }
                _ => {}
            }
            let (av, aty) = lower_expr(b, &args[0].expr);
            if aty == IrType::F64 {
                let sf = b.const_float(scale_f);
                let prod = b.emit(OpCode::Mul, IrType::F64, 0, av, sf);
                let cidx = b.func.calls.len() as u32;
                b.func.calls.push(CallExtra {
                    callee: "f64_to_i64".to_string(),
                    args: vec![prod],
                    inout_slots: Vec::new(),
                });
                return Some((b.emit(OpCode::Call, IrType::I64, 0, cidx, 0), IrType::I64));
            }
            let sh = b.const_int(i64::from(frac));
            Some((b.emit(OpCode::Shl, IrType::I64, 0, av, sh), IrType::I64))
        }
        "fixed_from_raw" if args.len() == 1 => Some(lower_expr(b, &args[0].expr)),
        "Fin" if args.len() == 1 => Some(lower_expr(b, &args[0].expr)),
        "Fin.of_mod" if !type_args.is_empty() && args.len() == 1 => {
            let n = eval_type_arg_i64_ir(&type_args[0], b.consts)?.max(1);
            let (xv, _) = lower_expr(b, &args[0].expr);
            let nv = b.const_int(n);
            let r1 = b.emit(OpCode::Rem, IrType::I64, 0, xv, nv);
            let r2 = b.emit(OpCode::Add, IrType::I64, 0, r1, nv);
            Some((b.emit(OpCode::Rem, IrType::I64, 0, r2, nv), IrType::I64))
        }
        "char_from_u32" if args.len() == 1 => Some(lower_expr(b, &args[0].expr)),
        "field_count" => {
            if args.len() == 1 {
                if let Expr::Path { segments, .. } = &args[0].expr {
                    if segments.len() == 1 {
                        if let Some(&cnt) = b.struct_field_counts.get(&segments[0]) {
                            return Some((b.const_int(cnt as i64), IrType::I64));
                        }
                    }
                }
            }
            if type_args.len() == 1 && args.is_empty() {
                if let TypeArg::Type(te) = &type_args[0] {
                    if let Some(&cnt) = b.struct_field_counts.get(&te.name) {
                        return Some((b.const_int(cnt as i64), IrType::I64));
                    }
                }
            }
            Some((b.const_int(0), IrType::I64))
        }
        "__dim_len" if args.len() == 2 => {
            let axis = eval_const_i64_ir(b, &args[1].expr).unwrap_or(0);
            if let Expr::Path { segments, .. } = &args[0].expr {
                if segments.len() == 1 {
                    if let Some(&(rows, cols)) = b.grid_dims.get(&segments[0]) {
                        let d = if axis == 0 { rows } else { cols };
                        return Some((b.const_int(d as i64), IrType::I64));
                    }
                    if let Some(&(rows, cols, _)) = b.nested_2d_arrays.get(&segments[0]) {
                        let d = if axis == 0 { rows } else { cols };
                        return Some((b.const_int(d as i64), IrType::I64));
                    }
                }
            }
            Some((b.const_int(0), IrType::I64))
        }
        "low" | "high" if type_args.len() == 1 && args.is_empty() => {
            let is_low = callee_name == "low";
            if let TypeArg::Type(te) = &type_args[0] {
                if te.name == "Fin" && !te.args.is_empty() {
                    if let Some(n) = eval_type_arg_i64_ir(&te.args[0], b.consts) {
                        return Some((
                            b.const_int(if is_low { 0 } else { (n - 1).max(0) }),
                            IrType::I64,
                        ));
                    }
                }
                if te.name == "char" {
                    return Some((b.const_int(if is_low { 0 } else { 0x10FFFF }), IrType::I64));
                }
                if let Some((lo, hi)) = apsis_core::checker::bounded_int_min_max_i64(&te.name) {
                    return Some((b.const_int(if is_low { lo } else { hi }), IrType::I64));
                }
            }
            None
        }
        _ => None,
    }
}
