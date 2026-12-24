use crate::ast::*;
use crate::diag::{Diagnostic, Span};
use crate::smt;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Default)]
pub struct CheckSummary {
    pub units: usize,
    pub spaces: usize,
    pub types: usize,
    pub functions: usize,
    pub contracts_verified: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Ty {
    Scalar {
        base: String,
        unit: UnitMap,
    },
    Pose {
        from: String,
        to: String,
        unit: UnitMap,
    },
    SpatialVec {
        kind: String,
        space: String,
        unit: UnitMap,
    },
    Tensor {
        dtype: String,
        shape: Vec<String>,
    },
    Claim(Box<Ty>),
    Untrusted(Box<Ty>),
    Secret(Box<Ty>),
    Result(Box<Ty>, Box<Ty>),
    Option(Box<Ty>),
    Linear {
        name: String,
    },
    DynTrait {
        name: String,
    },
    Named {
        name: String,
    },
    Array {
        elem: Box<Ty>,
        len: Option<usize>,
    },
    EnumArray {
        enum_name: String,
        elem: Box<Ty>,
    },
    BitSet {
        enum_name: String,
    },
    Fixed {
        bits: u32,
        frac: u32,
        unit: UnitMap,
    },
    Complex {
        elem: String,
    },
    Quaternion {
        elem: String,
    },
    Slice {
        elem: Box<Ty>,
    },
    BoundedVec {
        elem: Box<Ty>,
        cap: usize,
    },
    Fin {
        bound: usize,
    },
    Simd {
        elem: String,
        lanes: usize,
    },
    Grid {
        elem: Box<Ty>,
        rows: usize,
        cols: usize,
    },
    Never,
    Tuple(Vec<Ty>),
    UnitVoid,
    Unknown,
}

impl Ty {
    pub fn is_linear(&self) -> bool {
        matches!(self, Ty::Linear { .. })
    }

    pub fn is_epistemically_unverified(&self) -> bool {
        matches!(self, Ty::Claim(_) | Ty::Untrusted(_))
    }

    pub fn is_secret(&self) -> bool {
        matches!(self, Ty::Secret(_))
    }
}

#[derive(Debug, Clone)]
struct FnSigInfo {
    params: Vec<(ParamMode, Ty)>,
    param_names: Vec<String>,
    has_default: Vec<bool>,
    ret: Ty,
    effects: BTreeSet<String>,
    effect_vars: BTreeSet<String>,
    envelope: EnvelopeSpec,
    is_enclave: bool,
    is_ghost: bool,
    is_total: bool,
    safety_profile: Option<String>,
    authorize_role: Option<String>,
}

#[derive(Debug, Clone)]
struct VarBinding {
    ty: Ty,
    is_mutable: bool,
    is_ghost: bool,
    owned_linear: bool,
    consumed_at: Option<Span>,
    decl_span: Span,
}

pub struct Checker {
    pub units: BTreeSet<String>,
    pub spaces: BTreeSet<String>,
    pub types: BTreeSet<String>,
    enums: BTreeMap<String, Vec<String>>,
    payload_enums: BTreeSet<String>,
    linear_structs: BTreeSet<String>,
    const_ints: BTreeMap<String, i64>,
    refinement_aliases: BTreeSet<String>,
    prop_getters: BTreeSet<(String, String)>,
    prop_setters: BTreeSet<(String, String)>,
    traits: BTreeMap<String, Vec<String>>,
    impl_methods: BTreeMap<(String, String), FnSigInfo>,
    distinct_types: BTreeMap<String, Ty>,
    type_aliases: BTreeMap<String, Ty>,
    struct_fields: BTreeMap<String, BTreeMap<String, Ty>>,
    consts: BTreeMap<String, Ty>,
    module_profiles: BTreeSet<String>,
    module_no_ambient_effects: bool,
    fns: BTreeMap<String, FnSigInfo>,
    call_graph: BTreeMap<String, BTreeSet<String>>,
    pub diagnostics: Vec<Diagnostic>,
    /// When set, the fast heuristic contract checker is skipped (used by `apsis prove`,
    /// whose sound deductive engine subsumes it).
    pub skip_heuristic_smt: bool,
}

impl Default for Checker {
    fn default() -> Self {
        Self::new()
    }
}

impl Checker {
    pub fn new() -> Self {
        Self {
            units: BTreeSet::new(),
            spaces: BTreeSet::new(),
            types: BTreeSet::new(),
            enums: BTreeMap::new(),
            payload_enums: BTreeSet::new(),
            linear_structs: BTreeSet::new(),
            const_ints: BTreeMap::new(),
            refinement_aliases: BTreeSet::new(),
            prop_getters: BTreeSet::new(),
            prop_setters: BTreeSet::new(),
            traits: BTreeMap::new(),
            impl_methods: BTreeMap::new(),
            distinct_types: BTreeMap::new(),
            type_aliases: BTreeMap::new(),
            struct_fields: BTreeMap::new(),
            consts: BTreeMap::new(),
            module_profiles: BTreeSet::new(),
            module_no_ambient_effects: false,
            fns: BTreeMap::new(),
            call_graph: BTreeMap::new(),
            diagnostics: Vec::new(),
            skip_heuristic_smt: false,
        }
    }

    pub fn check_module(&mut self, module: &Module) -> Result<CheckSummary, Vec<Diagnostic>> {
        self.module_profiles = collect_profiles(&module.attrs);
        self.module_no_ambient_effects =
            module.attrs.iter().any(|a| a.name == "no_ambient_effects");
        for item in &module.items {
            match item {
                Item::UnitDecl { name, .. } => {
                    self.units.insert(name.clone());
                }
                Item::SpaceDecl { name, .. } => {
                    self.spaces.insert(name.clone());
                }
                Item::TypeDecl {
                    attrs,
                    name,
                    body,
                    span,
                    ..
                } => {
                    self.types.insert(name.clone());
                    if let TypeDefBody::Struct(fields) = body {
                        self.check_layout_attrs(attrs, fields, *span);
                    }
                }
                Item::EnumDecl { name, variants, .. } => {
                    self.types.insert(name.clone());
                    if variants.iter().any(|v| !v.fields.is_empty()) {
                        self.payload_enums.insert(name.clone());
                    }
                    self.enums.insert(
                        name.clone(),
                        variants.iter().map(|v| v.name.clone()).collect(),
                    );
                }
                Item::TraitDecl { name, methods, .. } => {
                    self.types.insert(name.clone());
                    self.traits.insert(
                        name.clone(),
                        methods.iter().map(|m| m.name.clone()).collect(),
                    );
                }
                Item::ImportDecl { .. }
                | Item::ConstDecl { .. }
                | Item::ImplDecl { .. }
                | Item::FnDecl(_) => {}
            }
        }

        for item in &module.items {
            if let Item::TypeDecl {
                is_distinct,
                is_linear,
                name,
                body,
                ..
            } = item
            {
                if *is_linear {
                    self.linear_structs.insert(name.clone());
                }
                match body {
                    TypeDefBody::Alias(inner) => {
                        if inner.refinement.is_some() {
                            self.refinement_aliases.insert(name.clone());
                        }
                        let underlying = self.lower_type(inner);
                        if *is_distinct {
                            self.distinct_types.insert(name.clone(), underlying);
                        } else {
                            self.type_aliases.insert(name.clone(), underlying);
                        }
                    }
                    TypeDefBody::Struct(fields) => {
                        let mut fmap = BTreeMap::new();
                        for f in fields {
                            fmap.insert(f.name.clone(), self.lower_type(&f.ty));
                        }
                        self.struct_fields.insert(name.clone(), fmap);
                    }
                }
            }
        }

        let mut const_vals: BTreeMap<String, i64> = BTreeMap::new();
        for item in &module.items {
            if let Item::ConstDecl {
                name,
                ty,
                value,
                span,
            } = item
            {
                let declared_ty = self.lower_type(ty);
                let mut empty_scope = BTreeMap::new();
                let const_ctx = FnCheckCtx {
                    fn_name: format!("const {name}"),
                    expected_ret: declared_ty.clone(),
                    expected_expr_ty: Some(declared_ty.clone()),
                    ensures_summary: None,
                    caller_effects: BTreeSet::new(),
                    has_wcet: false,
                    has_zero_heap: true,
                    is_total: false,
                    in_loop: false,
                    loop_labels: Vec::new(),
                    in_ghost: false,
                    is_enclave: false,
                    authorize_role: None,
                    envelope: EnvelopeSpec::default(),
                };
                let val_ty = self.check_expr(value, &mut empty_scope, &const_ctx);
                self.verify_assignable(&declared_ty, &val_ty, *span);
                self.consts.insert(name.clone(), declared_ty);
                if let Some(v) = eval_static_const_i64(value, &const_vals) {
                    const_vals.insert(name.clone(), v);
                }
            }
        }
        self.const_ints = const_vals.clone();

        // Module-level compile-time `@static_assert(cond)` verification (E0516)
        for attr in &module.attrs {
            if attr.name == "static_assert" {
                if let Some((_, cond)) = attr.args.first() {
                    match eval_static_const_bool(cond, &const_vals) {
                        Some(true) => {}
                        Some(false) => {
                            self.diagnostics.push(Diagnostic::error(
                                "E0516",
                                "compile-time `@static_assert` condition evaluated to `false`",
                                attr.span,
                            ));
                        }
                        None => {
                            self.diagnostics.push(Diagnostic::error(
                                "E0516",
                                "compile-time `@static_assert` condition is not a constant boolean expression",
                                attr.span,
                            ));
                        }
                    }
                }
            }
        }

        let mut fn_count = 0usize;
        for item in &module.items {
            if let Item::FnDecl(f) = item {
                fn_count += 1;
                if let Some(pattr) = f.attrs.iter().find(|a| a.name == "property") {
                    self.diagnostics.push(Diagnostic::error(
                        "E0324",
                        format!(
                            "`@property` on free function `{}` is invalid; `@property` getters and setters must be declared inside an `impl` block",
                            f.name
                        ),
                        pattr.span,
                    ));
                }
                self.register_fn_sig(f);
            } else if let Item::ImplDecl {
                trait_name,
                target_ty,
                methods,
                span,
                ..
            } = item
            {
                if let Some(tname) = trait_name {
                    if let Some(required) = self.traits.get(tname).cloned() {
                        let provided: BTreeSet<&str> =
                            methods.iter().map(|m| m.name.as_str()).collect();
                        for req in required {
                            if !provided.contains(req.as_str()) {
                                self.diagnostics.push(Diagnostic::error(
                                    "E0601",
                                    format!(
                                        "incomplete trait implementation: `impl {tname} for {}` is missing required method `{req}`",
                                        target_ty.name
                                    ),
                                    *span,
                                ));
                            }
                        }
                    }
                }
                for m in methods {
                    fn_count += 1;
                    if let Some(pattr) = m.attrs.iter().find(|a| a.name == "property") {
                        match m.params.as_slice() {
                            [p0] => {
                                if p0.name != "self"
                                    || p0.mode != ParamMode::Let
                                    || m.ret_ty.is_none()
                                {
                                    self.diagnostics.push(Diagnostic::error(
                                        "E0324",
                                        format!(
                                            "`@property` getter `{}` on `{}` must take `(self)` by value and declare a non-void return type",
                                            m.name, target_ty.name
                                        ),
                                        pattr.span,
                                    ));
                                } else {
                                    self.prop_getters
                                        .insert((target_ty.name.clone(), m.name.clone()));
                                }
                            }
                            [p0, _] => {
                                if p0.name != "self"
                                    || p0.mode != ParamMode::Inout
                                    || m.ret_ty.is_some()
                                {
                                    self.diagnostics.push(Diagnostic::error(
                                        "E0324",
                                        format!(
                                            "`@property` setter `{}` on `{}` must take `(inout self, value: T)` and return void",
                                            m.name, target_ty.name
                                        ),
                                        pattr.span,
                                    ));
                                } else {
                                    let prop = m
                                        .name
                                        .strip_prefix("__set_")
                                        .or_else(|| m.name.strip_prefix("set_"))
                                        .unwrap_or(m.name.as_str())
                                        .to_string();
                                    self.prop_setters.insert((target_ty.name.clone(), prop));
                                }
                            }
                            _ => {
                                self.diagnostics.push(Diagnostic::error(
                                    "E0324",
                                    format!(
                                        "`@property` method `{}` on `{}` must be a 1-parameter getter `(self) -> T` or 2-parameter setter `(inout self, value: T)`",
                                        m.name, target_ty.name
                                    ),
                                    pattr.span,
                                ));
                            }
                        }
                    }
                    self.register_fn_sig(m);
                    if let Some(sig) = self.fns.get(&m.name).cloned() {
                        self.impl_methods
                            .insert((target_ty.name.clone(), m.name.clone()), sig);
                    }
                }
            }
        }

        let refinement_ctx = smt::RefinementCtx::from_module(module);
        let mut contracts_verified = 0usize;
        for item in &module.items {
            if let Item::FnDecl(f) = item {
                contracts_verified += f.requires.len() + f.ensures.len();
                self.check_fn(f);
                if !self.skip_heuristic_smt {
                    smt::verify_fn_contracts_with_ctx(f, &refinement_ctx, &mut self.diagnostics);
                }
            } else if let Item::ImplDecl { methods, .. } = item {
                for m in methods {
                    contracts_verified += m.requires.len() + m.ensures.len();
                    self.check_fn(m);
                    if !self.skip_heuristic_smt {
                        smt::verify_fn_contracts_with_ctx(
                            m,
                            &refinement_ctx,
                            &mut self.diagnostics,
                        );
                    }
                }
            }
        }

        // Verify `@total`, `@envelope(wcet: ...)`, and safety-certified (`do178c_a` / `iso26262_d`) call graphs are strictly non-recursive
        let mut all_checked_fns: Vec<&FnDecl> = Vec::new();
        for item in &module.items {
            match item {
                Item::FnDecl(f) => all_checked_fns.push(f),
                Item::ImplDecl { methods, .. } => all_checked_fns.extend(methods.iter()),
                _ => {}
            }
        }
        for f in all_checked_fns {
            if let Some(sig) = self.fns.get(&f.name).cloned() {
                if self.reaches_cycle(&f.name) {
                    if sig.is_total {
                        self.diagnostics.push(Diagnostic::error(
                            "E0432",
                            format!(
                                "`@total` function `{}` participates in recursion; mathematical totality requires an acyclic call graph",
                                f.name
                            ),
                            f.span,
                        ));
                    } else if let Some(prof) = &sig.safety_profile {
                        self.diagnostics.push(Diagnostic::error(
                            "E0421",
                            format!(
                                "`@profile({prof})` function `{}` participates in recursion; safety certification requires an acyclic call graph",
                                f.name
                            ),
                            f.span,
                        ));
                    } else if sig.envelope.has_wcet {
                        self.diagnostics.push(Diagnostic::error(
                            "E0410",
                            format!(
                                "`@envelope(wcet)` function `{}` participates in recursion; static WCET proof requires an acyclic call graph",
                                f.name
                            ),
                            f.span,
                        ));
                    }
                }
            }
        }

        let summary = CheckSummary {
            units: self.units.len(),
            spaces: self.spaces.len(),
            types: self.types.len(),
            functions: fn_count,
            contracts_verified,
        };
        if self.diagnostics.is_empty() {
            Ok(summary)
        } else {
            Err(std::mem::take(&mut self.diagnostics))
        }
    }

    fn register_fn_sig(&mut self, f: &FnDecl) {
        let mut envelope = parse_envelope_spec(&f.attrs);
        let mut profiles = self.module_profiles.clone();
        profiles.extend(collect_profiles(&f.attrs));
        let is_enclave = f.attrs.iter().any(|a| a.name == "enclave");
        let isr_attr = f.attrs.iter().find(|a| a.name == "isr");
        let is_isr = isr_attr.is_some();
        let perceive_attr = f.attrs.iter().find(|a| a.name == "perceive");
        let is_perceive = perceive_attr.is_some();
        let is_freestanding = profiles.contains("freestanding");
        let safety_profile = [
            "do178c_a",       // Commercial & Military Aviation (DO-178C DAL-A)
            "do278a_al1",     // Air Traffic Control CNS/ATM (DO-278A Assurance Level 1)
            "ecss_cat_b",     // ESA Launchers & Deep-Space Probes (ECSS-E-ST-40C Cat B)
            "nasa_class_a",   // NASA Human-Rated / Flagship GN&C (NPR 7150.2 Class A)
            "iso26262_d",     // Autonomous & Automotive Safety (ISO 26262 ASIL-D)
            "iec62304_c",     // Life-Supporting Medical Devices (IEC 62304 Class C)
            "en50128_sil4",   // High-Speed Rail Signaling & ATO (CENELEC EN 50128 SIL-4)
            "iec61508_sil4",  // Industrial Safety Systems (IEC 61508 SIL-4)
            "enterprise_eft", // Banking & Electronic Funds Transfer (Zero-Float Deterministic EFT)
        ]
        .into_iter()
        .find(|p| profiles.contains(*p))
        .map(str::to_string);

        if is_freestanding || safety_profile.is_some() || is_enclave || is_isr || is_perceive {
            envelope.has_zero_heap = true;
        }
        if safety_profile.is_some() || is_isr {
            envelope.has_wcet = true;
        }
        if let Some(isr) = isr_attr {
            for (k, v) in &isr.args {
                if k.as_deref() == Some("irq") || k.is_none() {
                    if let Some(value) = eval_static_const_i64(v, &BTreeMap::new()) {
                        if value < 0 {
                            self.diagnostics.push(Diagnostic::error(
                                "E0427",
                                format!(
                                    "`@isr` violation on `{}`: IRQ line `{value}` must be non-negative",
                                    f.name
                                ),
                                isr.span,
                            ));
                        }
                    }
                }
            }
            for eff in &f.effects {
                if matches!(
                    eff.as_str(),
                    "IO" | "FS" | "Net" | "DB" | "Infer" | "Alloc" | "GPU" | "QPU"
                ) {
                    self.diagnostics.push(Diagnostic::error(
                        "E0427",
                        format!(
                            "`@isr` interrupt-safety violation on `{}`: blocking or host effect `!{eff}` is forbidden inside an interrupt service routine",
                            f.name
                        ),
                        f.span,
                    ));
                }
            }
        }

        if let Some(perc) = perceive_attr {
            let has_sensor_eff = f
                .effects
                .iter()
                .any(|e| matches!(e.as_str(), "Sensor" | "MMIO" | "DMA"));
            if !has_sensor_eff {
                self.diagnostics.push(Diagnostic::error(
                    "E0428",
                    format!(
                        "`@perceive` sensor stream `{}` must declare `with !Sensor` (or `!MMIO`/`!DMA`)",
                        f.name
                    ),
                    perc.span,
                ));
            }
            let returns_claim = f.ret_ty.as_ref().is_some_and(|rt| rt.name == "Claim");
            if !returns_claim {
                self.diagnostics.push(Diagnostic::error(
                    "E0428",
                    format!(
                        "`@perceive` sensor stream `{}` must return `Claim[...]` so raw sensor frames cannot bypass `.verify(...)` epistemic gates",
                        f.name
                    ),
                    perc.span,
                ));
            }
        }

        if let Some(wcet_us) = envelope.wcet_us {
            let cycles = estimate_stmts_wcet_cycles(&f.body);
            let est_us = (cycles as f64) / 1_000.0; // 1 GHz baseline = 1000 cycles/us
            if est_us > wcet_us {
                self.diagnostics.push(Diagnostic::error(
                    "E0416",
                    format!(
                        "`@envelope(wcet)` budget exceeded in `{}`: estimated worst-case {cycles} cycles ({est_us:.2} us @ 1 GHz) exceeds declared limit {wcet_us:.2} us",
                        f.name
                    ),
                    f.span,
                ));
            }
        }

        if is_freestanding {
            for eff in &f.effects {
                if matches!(eff.as_str(), "IO" | "FS" | "Net" | "DB" | "Infer" | "Alloc") {
                    self.diagnostics.push(Diagnostic::error(
                        "E0420",
                        format!(
                            "`@profile(freestanding)` violation on `{}`: host effect `!{eff}` is forbidden in freestanding bare-metal code",
                            f.name
                        ),
                        f.span,
                    ));
                }
            }
        }
        if let Some(prof) = &safety_profile {
            for eff in &f.effects {
                let forbidden = if prof == "enterprise_eft" {
                    matches!(eff.as_str(), "Infer" | "Entropy" | "Unsafe" | "Alloc")
                } else {
                    matches!(
                        eff.as_str(),
                        "Infer" | "Entropy" | "Unsafe" | "Alloc" | "Net"
                    )
                };
                if forbidden {
                    self.diagnostics.push(Diagnostic::error(
                        "E0421",
                        format!(
                            "`@profile({prof})` violation on `{}`: non-deterministic or unsafe effect `!{eff}` is forbidden under safety certification",
                            f.name
                        ),
                        f.span,
                    ));
                }
            }
        }
        if is_enclave {
            for eff in &f.effects {
                if matches!(eff.as_str(), "IO" | "FS" | "Net" | "DB" | "Infer" | "Alloc") {
                    self.diagnostics.push(Diagnostic::error(
                        "E0422",
                        format!(
                            "`@enclave` isolation violation on `{}`: untrusted host effect `!{eff}` is forbidden inside a hardware enclave",
                            f.name
                        ),
                        f.span,
                    ));
                }
            }
        }
        let no_ambient = self.module_no_ambient_effects
            || f.attrs.iter().any(|a| a.name == "no_ambient_effects");
        if no_ambient {
            for eff in &f.effects {
                if matches!(eff.as_str(), "Net" | "FS" | "Actuator" | "DB" | "MMIO") {
                    self.diagnostics.push(Diagnostic::error(
                        "E0426",
                        format!(
                            "Austral capability firewall violation on `{}`: ambient authority effect `!{eff}` is forbidden under `@no_ambient_effects`",
                            f.name
                        ),
                        f.span,
                    ));
                }
            }
        }
        if let (Some(wcet), Some(period)) = (envelope.wcet_us, envelope.period_us()) {
            if wcet > period {
                self.diagnostics.push(Diagnostic::error(
                    "E0414",
                    format!(
                        "`@rate` violation on `{}`: WCET `{wcet} us` exceeds loop period `{period:.1} us` ({} Hz)",
                        f.name,
                        envelope.rate_hz.unwrap_or(0.0)
                    ),
                    f.span,
                ));
            }
        }
        if envelope.strict_determinism {
            for eff in &f.effects {
                if matches!(eff.as_str(), "Clock" | "Sensor" | "Net" | "Infer") {
                    self.diagnostics.push(Diagnostic::error(
                        "E0415",
                        format!(
                            "`@envelope(determinism: strict)` function `{}` cannot declare non-deterministic effect `!{eff}`; discharge it with `handle ... with`",
                            f.name
                        ),
                        f.span,
                    ));
                }
            }
        }
        let params: Vec<(ParamMode, Ty)> = f
            .params
            .iter()
            .map(|p| {
                let ty = self.lower_type(&p.ty);
                if matches!(ty, Ty::DynTrait { .. }) {
                    if let Some(prof) = &safety_profile {
                        self.diagnostics.push(Diagnostic::error(
                            "E0421",
                            format!(
                                "`@profile({prof})` function `{}` cannot accept `dyn` existential parameter `{}`",
                                f.name, p.name
                            ),
                            p.span,
                        ));
                    } else if is_freestanding {
                        self.diagnostics.push(Diagnostic::error(
                            "E0420",
                            format!(
                                "`@profile(freestanding)` function `{}` cannot accept `dyn` existential parameter `{}`",
                                f.name, p.name
                            ),
                            p.span,
                        ));
                    } else if envelope.has_wcet {
                        self.diagnostics.push(Diagnostic::error(
                            "E0411",
                            format!(
                                "`@envelope(wcet)` function `{}` cannot accept `dyn` existential parameter `{}`; indirect vtable calls prevent static WCET bounds",
                                f.name, p.name
                            ),
                            p.span,
                        ));
                    }
                }
                if is_enclave && ty.is_epistemically_unverified() {
                    self.diagnostics.push(Diagnostic::error(
                        "E0403",
                        format!(
                            "Epistemic Gate violation: `@enclave` function `{}` cannot accept unverified `Claim`/`Untrusted` parameter `{}`",
                            f.name, p.name
                        ),
                        p.span,
                    ));
                }
                (p.mode, ty)
            })
            .collect();
        let ret = f
            .ret_ty
            .as_ref()
            .map(|t| self.lower_type(t))
            .unwrap_or(Ty::UnitVoid);
        if safety_profile.as_deref() == Some("enterprise_eft") {
            let is_binary_float = |ty: &Ty| {
                matches!(
                    ty,
                    Ty::Scalar { base, .. }
                        if matches!(base.as_str(), "f16" | "bf16" | "f32" | "f64")
                )
            };
            for (p, (_, pty)) in f.params.iter().zip(params.iter()) {
                if is_binary_float(pty) {
                    self.diagnostics.push(Diagnostic::error(
                        "E0433",
                        format!(
                            "`@profile(enterprise_eft)` financial precision violation on `{}`: binary floating-point parameter `{}` is forbidden in EFT/ledger settlement (use exact minor-unit `i64` or `Fixed` decimal math)",
                            f.name, p.name
                        ),
                        p.span,
                    ));
                }
            }
            if is_binary_float(&ret) {
                self.diagnostics.push(Diagnostic::error(
                    "E0433",
                    format!(
                        "`@profile(enterprise_eft)` financial precision violation on `{}`: binary floating-point return type is forbidden in EFT/ledger settlement (use exact minor-unit `i64` or `Fixed` decimal math)",
                        f.name
                    ),
                    f.span,
                ));
            }
        }
        for attr in &f.attrs {
            if attr.name == "shard" {
                let mut tp_factor: Option<i64> = None;
                for (k, v) in &attr.args {
                    if let Expr::IntLit { value, span, .. } = v {
                        if *value <= 0 || (*value & (*value - 1)) != 0 {
                            self.diagnostics.push(Diagnostic::error(
                                "E0424",
                                format!(
                                    "`@shard` mesh axis `{}` on `{}` must be a positive power of two (got `{value}`)",
                                    k.as_deref().unwrap_or("mesh"),
                                    f.name
                                ),
                                *span,
                            ));
                        } else if k.as_deref() == Some("tp") {
                            tp_factor = Some(*value);
                        }
                    }
                }
                if let Some(tp) = tp_factor {
                    if tp > 1 {
                        for (p, (_, pty)) in f.params.iter().zip(params.iter()) {
                            if let Ty::Tensor { shape, .. } = pty {
                                if let Some(last_dim) =
                                    shape.last().and_then(|d| d.parse::<i64>().ok())
                                {
                                    if last_dim % tp != 0 {
                                        self.diagnostics.push(Diagnostic::error(
                                            "E0424",
                                            format!(
                                                "`@shard(tp: {tp})` violation on `{}`: parameter `{}` last tensor dimension `{last_dim}` is not divisible by `tp={tp}`",
                                                f.name, p.name
                                            ),
                                            p.span,
                                        ));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        let effects = f.effects.iter().cloned().collect();
        let effect_vars: BTreeSet<String> = f
            .generics
            .iter()
            .filter_map(|(g, _)| g.strip_prefix('!').map(str::to_string))
            .collect();
        let is_total = f.attrs.iter().any(|a| a.name == "total");
        let authorize_role = extract_authorize_role(&f.attrs);
        let param_names = f.params.iter().map(|p| p.name.clone()).collect();
        let has_default = f.params.iter().map(|p| p.default.is_some()).collect();
        if f.name.contains("__mm__") && self.fns.contains_key(&f.name) {
            let base = f.name.split("__mm__").next().unwrap_or(&f.name);
            self.diagnostics.push(Diagnostic::error(
                "E0215",
                format!(
                    "duplicate `@multimethod` overload for `{base}` with identical parameter types (`{}`)",
                    f.name
                ),
                f.span,
            ));
        }
        self.fns.insert(
            f.name.clone(),
            FnSigInfo {
                params,
                param_names,
                has_default,
                ret,
                effects,
                effect_vars,
                envelope,
                is_enclave,
                is_ghost: f.is_ghost,
                is_total,
                safety_profile,
                authorize_role,
            },
        );
    }

    fn reaches_cycle(&self, root: &str) -> bool {
        fn dfs<'a>(
            cur: &'a str,
            target: &str,
            graph: &'a BTreeMap<String, BTreeSet<String>>,
            visited: &mut BTreeSet<&'a str>,
        ) -> bool {
            let Some(callees) = graph.get(cur) else {
                return false;
            };
            for next in callees {
                if next == target {
                    return true;
                }
                if visited.insert(next.as_str()) && dfs(next, target, graph, visited) {
                    return true;
                }
            }
            false
        }
        let mut visited = BTreeSet::new();
        dfs(root, root, &self.call_graph, &mut visited)
    }

    fn check_layout_attrs(&mut self, attrs: &[Attribute], fields: &[FieldDecl], span: Span) {
        for attr in attrs {
            if attr.name == "soa" {
                if fields.is_empty() {
                    self.diagnostics.push(Diagnostic::error(
                        "E0423",
                        "`@soa` struct must declare at least one fixed-size scalar field",
                        span,
                    ));
                }
                for (k, v) in &attr.args {
                    if k.as_deref() == Some("align") {
                        if let Expr::IntLit {
                            value, span: vspan, ..
                        } = v
                        {
                            if *value <= 0 || (*value & (*value - 1)) != 0 {
                                self.diagnostics.push(Diagnostic::error(
                                    "E0423",
                                    format!("`@soa(align: {value})` alignment must be a positive power of two"),
                                    *vspan,
                                ));
                            }
                        }
                    }
                }
                for field in fields {
                    let is_scalar_lane = !field.ty.is_linear
                        && (parse_arb_int_type(&field.ty.name).is_some()
                            || matches!(
                                field.ty.name.as_str(),
                                "f16"
                                    | "bf16"
                                    | "f32"
                                    | "f64"
                                    | "fp8_e4m3"
                                    | "fp8_e5m2"
                                    | "bool"
                                    | "char"
                                    | "Fixed"
                            ));
                    if !is_scalar_lane {
                        self.diagnostics.push(Diagnostic::error(
                            "E0423",
                            format!(
                                "`@soa` field `{}` has non-vectorizable type `{}` (all `@soa` lanes must be fixed-size scalar/numeric types)",
                                field.name, field.ty.name
                            ),
                            field.span,
                        ));
                    }
                }
            }
        }
        let mut total_bits: Option<i64> = None;
        for attr in attrs {
            if attr.name == "layout" {
                for (k, v) in &attr.args {
                    if k.as_deref() == Some("bits") {
                        if let Expr::IntLit { value, .. } = v {
                            total_bits = Some(*value);
                        }
                    }
                }
            } else if attr.name == "endian" {
                let valid = attr.args.first().is_some_and(|(_, v)| match v {
                    Expr::Path { segments, .. } if segments.len() == 1 => {
                        matches!(segments[0].as_str(), "big" | "little")
                    }
                    Expr::StringLit { value, .. } => matches!(value.as_str(), "big" | "little"),
                    _ => false,
                });
                if !valid {
                    self.diagnostics.push(Diagnostic::error(
                        "E0429",
                        "`@endian(...)` requires `big` or `little`",
                        attr.span,
                    ));
                }
            }
        }
        let Some(limit) = total_bits else {
            return;
        };

        let mut occupied: Vec<(i64, i64, String)> = Vec::new();
        for field in fields {
            if let Some((lo, hi)) = field.bit_range {
                if lo < 0 || hi <= lo || hi > limit {
                    self.diagnostics.push(Diagnostic::error(
                        "E0101",
                        format!(
                            "`@layout` field `{}` bit range `{}..{}` exceeds `{limit}`-bit register",
                            field.name, lo, hi
                        ),
                        field.span,
                    ));
                } else if let Some((_, declared_bits)) = parse_arb_int_type(&field.ty.name) {
                    if !matches!(field.ty.name.as_str(), "usize" | "isize")
                        && i64::from(declared_bits) > (hi - lo)
                    {
                        self.diagnostics.push(Diagnostic::error(
                            "E0325",
                            format!(
                                "`@layout` field `{}` has `{}` ({declared_bits} bits), which exceeds bit slice `{lo}..{hi}` ({} bits)",
                                field.name,
                                field.ty.name,
                                hi - lo
                            ),
                            field.span,
                        ));
                    }
                }
                for (prev_lo, prev_hi, prev_name) in &occupied {
                    if lo < *prev_hi && hi > *prev_lo {
                        self.diagnostics.push(Diagnostic::error(
                            "E0102",
                            format!(
                                "`@layout` field `{}` (`{}..{}`) overlaps field `{}` (`{}..{}`)",
                                field.name, lo, hi, prev_name, prev_lo, prev_hi
                            ),
                            field.span,
                        ));
                    }
                }
                occupied.push((lo, hi, field.name.clone()));
            } else {
                self.diagnostics.push(Diagnostic::error(
                    "E0103",
                    format!(
                        "`@layout` struct field `{}` must specify `@ lo..hi` bit offset",
                        field.name
                    ),
                    span,
                ));
            }
        }
    }

    pub fn lower_type(&mut self, te: &TypeExpr) -> Ty {
        if te.is_linear {
            let is_builtin_linear = matches!(
                te.name.as_str(),
                "Budget"
                    | "PrivacyBudget"
                    | "Arena"
                    | "Place"
                    | "Grant"
                    | "Task"
                    | "Chan"
                    | "Qubit"
                    | "Tx"
                    | "SecretBuf"
                    | "Cap"
            );
            if !is_builtin_linear && !te.args.is_empty() {
                let states: Vec<String> = te
                    .args
                    .iter()
                    .map(|a| match a {
                        TypeArg::Type(inner) => inner.name.clone(),
                        TypeArg::ConstInt(n) => format!("c{n}"),
                        _ => "S".to_string(),
                    })
                    .collect();
                return Ty::Linear {
                    name: format!("{}__{}", te.name, states.join("_")),
                };
            }
            return Ty::Linear {
                name: te.name.clone(),
            };
        }
        if te.is_dyn {
            return Ty::DynTrait {
                name: te.name.clone(),
            };
        }

        if looks_like_invalid_arb_int(&te.name)
            && !self.types.contains(&te.name)
            && !self.type_aliases.contains_key(&te.name)
        {
            self.diagnostics.push(Diagnostic::error(
                "E0325",
                format!(
                    "invalid integer bit-width `{}`: supported bit-exact integer primitives are `u1..=u64`, `i1..=i64`, `usize`, `isize`, `u128`, and `i128`",
                    te.name
                ),
                te.span,
            ));
            return Ty::Scalar {
                base: "i64".to_string(),
                unit: UnitMap::new(),
            };
        }

        if parse_arb_int_type(&te.name).is_some() {
            let unit = if let Some(first) = te.args.first() {
                self.extract_unit_arg(first, te.span)
            } else {
                UnitMap::new()
            };
            return Ty::Scalar {
                base: te.name.clone(),
                unit,
            };
        }

        match te.name.as_str() {
            "never" => Ty::Never,
            "char" => Ty::Scalar {
                base: "char".to_string(),
                unit: UnitMap::new(),
            },
            "__tuple" => {
                let elems = te
                    .args
                    .iter()
                    .filter_map(|a| match a {
                        TypeArg::Type(inner) => Some(self.lower_type(inner)),
                        _ => None,
                    })
                    .collect();
                Ty::Tuple(elems)
            }
            "f32" | "f64" | "bf16" | "f16" | "fp8_e4m3" | "fp8_e5m2" | "mxfp4" => {
                let unit = if let Some(first) = te.args.first() {
                    self.extract_unit_arg(first, te.span)
                } else {
                    UnitMap::new()
                };
                Ty::Scalar {
                    base: te.name.clone(),
                    unit,
                }
            }
            "Fixed" => {
                let bits = te.args.first().and_then(|a| self.eval_type_arg_i64(a));
                let frac = te.args.get(1).and_then(|a| self.eval_type_arg_i64(a));
                let (Some(b), Some(f)) = (bits, frac) else {
                    self.diagnostics.push(Diagnostic::error(
                        "E0327",
                        "`Fixed[Bits, Frac]` requires two constant integer parameters (e.g. `Fixed[32, 16]`)",
                        te.span,
                    ));
                    return Ty::Unknown;
                };
                if !matches!(b, 16 | 32 | 64) || f <= 0 || f >= b {
                    self.diagnostics.push(Diagnostic::error(
                        "E0327",
                        format!(
                            "invalid `Fixed[{b}, {f}]`: `Bits` must be 16, 32, or 64 and `1 <= Frac < Bits`"
                        ),
                        te.span,
                    ));
                    return Ty::Unknown;
                }
                let unit = te
                    .args
                    .get(2)
                    .map(|a| self.extract_unit_arg(a, te.span))
                    .unwrap_or_default();
                Ty::Fixed {
                    bits: b as u32,
                    frac: f as u32,
                    unit,
                }
            }
            "Complex" => {
                let elem = match te.args.first() {
                    Some(TypeArg::Type(t)) => t.name.clone(),
                    _ => String::new(),
                };
                if !matches!(elem.as_str(), "f64" | "f32" | "i64" | "i32") {
                    self.diagnostics.push(Diagnostic::error(
                        "E0328",
                        format!(
                            "`Complex[T]` requires numeric scalar `f64`, `f32`, `i64`, or `i32`, found `{elem}`"
                        ),
                        te.span,
                    ));
                    return Ty::Unknown;
                }
                Ty::Complex { elem }
            }
            "Quaternion" => {
                let elem = match te.args.first() {
                    Some(TypeArg::Type(t)) => t.name.clone(),
                    _ => String::new(),
                };
                if !matches!(elem.as_str(), "f64" | "f32" | "i64" | "i32") {
                    self.diagnostics.push(Diagnostic::error(
                        "E0328",
                        format!(
                            "`Quaternion[T]` requires numeric scalar `f64`, `f32`, `i64`, or `i32`, found `{elem}`"
                        ),
                        te.span,
                    ));
                    return Ty::Unknown;
                }
                Ty::Quaternion { elem }
            }
            "Slice" => {
                let Some(TypeArg::Type(inner)) = te.args.first() else {
                    self.diagnostics.push(Diagnostic::error(
                        "E0329",
                        "`Slice[T]` requires an element type parameter (e.g. `Slice[i64]`)",
                        te.span,
                    ));
                    return Ty::Unknown;
                };
                Ty::Slice {
                    elem: Box::new(self.lower_type(inner)),
                }
            }
            "BoundedVec" => {
                let elem = match te.args.first() {
                    Some(TypeArg::Type(inner)) => self.lower_type(inner),
                    _ => {
                        self.diagnostics.push(Diagnostic::error(
                            "E0330",
                            "`BoundedVec[T, Cap]` requires element type `T` and constant capacity `Cap`",
                            te.span,
                        ));
                        return Ty::Unknown;
                    }
                };
                let Some(cap) = te.args.get(1).and_then(|a| self.eval_type_arg_i64(a)) else {
                    self.diagnostics.push(Diagnostic::error(
                        "E0330",
                        "`BoundedVec[T, Cap]` requires a compile-time constant integer capacity `Cap`",
                        te.span,
                    ));
                    return Ty::Unknown;
                };
                if !(1..=64).contains(&cap) {
                    self.diagnostics.push(Diagnostic::error(
                        "E0330",
                        format!("`BoundedVec[T, {cap}]` stack-inline capacity must be in `1..=64`"),
                        te.span,
                    ));
                    return Ty::Unknown;
                }
                if elem.is_linear() {
                    self.diagnostics.push(Diagnostic::error(
                        "E0330",
                        "`BoundedVec[T, Cap]` element type cannot be linear (`~T`)",
                        te.span,
                    ));
                }
                Ty::BoundedVec {
                    elem: Box::new(elem),
                    cap: cap as usize,
                }
            }
            "Fin" => {
                let Some(n) = te.args.first().and_then(|a| self.eval_type_arg_i64(a)) else {
                    self.diagnostics.push(Diagnostic::error(
                        "E0331",
                        "`Fin[N]` requires a positive compile-time constant integer bound `N`",
                        te.span,
                    ));
                    return Ty::Unknown;
                };
                if n < 1 {
                    self.diagnostics.push(Diagnostic::error(
                        "E0331",
                        format!("`Fin[{n}]` upper bound must be `>= 1` (`Fin[0]` is uninhabited)"),
                        te.span,
                    ));
                    return Ty::Unknown;
                }
                Ty::Fin { bound: n as usize }
            }
            "Simd" => {
                let elem = match te.args.first() {
                    Some(TypeArg::Type(t)) => t.name.clone(),
                    _ => String::new(),
                };
                let lanes = te
                    .args
                    .get(1)
                    .and_then(|a| self.eval_type_arg_i64(a))
                    .unwrap_or(-1);
                if !matches!(elem.as_str(), "i64" | "i32" | "f64" | "f32")
                    || !matches!(lanes, 2 | 4 | 8)
                {
                    self.diagnostics.push(Diagnostic::error(
                        "E0332",
                        format!(
                            "invalid `Simd[{elem}, {lanes}]`: element type must be `i64`/`i32`/`f64`/`f32` and lanes must be `2`, `4`, or `8`"
                        ),
                        te.span,
                    ));
                    return Ty::Unknown;
                }
                Ty::Simd {
                    elem,
                    lanes: lanes as usize,
                }
            }
            "Grid" | "Matrix" => {
                let elem = match te.args.first() {
                    Some(TypeArg::Type(inner)) => self.lower_type(inner),
                    _ => {
                        self.diagnostics.push(Diagnostic::error(
                            "E0333",
                            format!("`{}[T, Rows, Cols]` requires element type and 2 positive constant dimensions", te.name),
                            te.span,
                        ));
                        return Ty::Unknown;
                    }
                };
                let rows = te.args.get(1).and_then(|a| self.eval_type_arg_i64(a));
                let cols = te.args.get(2).and_then(|a| self.eval_type_arg_i64(a));
                let (Some(r), Some(c)) = (rows, cols) else {
                    self.diagnostics.push(Diagnostic::error(
                        "E0333",
                        format!(
                            "`{}[T, Rows, Cols]` requires compile-time constant integer `Rows` and `Cols`",
                            te.name
                        ),
                        te.span,
                    ));
                    return Ty::Unknown;
                };
                if r < 1 || c < 1 || r.saturating_mul(c) > 256 {
                    self.diagnostics.push(Diagnostic::error(
                        "E0333",
                        format!(
                            "`{}[T, {r}, {c}]` dimensions must satisfy `Rows >= 1`, `Cols >= 1`, and `Rows * Cols <= 256`",
                            te.name
                        ),
                        te.span,
                    ));
                    return Ty::Unknown;
                }
                Ty::Grid {
                    elem: Box::new(elem),
                    rows: r as usize,
                    cols: c as usize,
                }
            }
            "Pose" => {
                let mut from = String::from("Unknown");
                let mut to = String::from("Unknown");
                let mut unit = UnitMap::new();
                if let Some(TypeArg::FrameTransform { from: f, to: t }) = te.args.first() {
                    from = f.clone();
                    to = t.clone();
                }
                if let Some(second) = te.args.get(1) {
                    unit = self.extract_unit_arg(second, te.span);
                }
                Ty::Pose { from, to, unit }
            }
            "Point3" | "Vec3" => {
                let space = match te.args.first() {
                    Some(TypeArg::Type(inner)) => inner.name.clone(),
                    _ => String::from("Unknown"),
                };
                let unit = te
                    .args
                    .get(1)
                    .map(|a| self.extract_unit_arg(a, te.span))
                    .unwrap_or_default();
                Ty::SpatialVec {
                    kind: te.name.clone(),
                    space,
                    unit,
                }
            }
            "Tensor" => {
                let dtype = match te.args.first() {
                    Some(TypeArg::Type(inner)) => inner.name.clone(),
                    _ => String::from("f32"),
                };
                let shape = match te.args.get(1) {
                    Some(TypeArg::Shape(dims)) => dims.clone(),
                    _ => Vec::new(),
                };
                Ty::Tensor { dtype, shape }
            }
            "Claim" => {
                let inner = match te.args.first() {
                    Some(TypeArg::Type(t)) => self.lower_type(t),
                    _ => Ty::Unknown,
                };
                Ty::Claim(Box::new(inner))
            }
            "Untrusted" => {
                let inner = match te.args.first() {
                    Some(TypeArg::Type(t)) => self.lower_type(t),
                    _ => Ty::Unknown,
                };
                Ty::Untrusted(Box::new(inner))
            }
            "Secret" => {
                let inner = match te.args.first() {
                    Some(TypeArg::Type(t)) => self.lower_type(t),
                    _ => Ty::Unknown,
                };
                Ty::Secret(Box::new(inner))
            }
            "Result" => {
                let ok = match te.args.first() {
                    Some(TypeArg::Type(t)) => self.lower_type(t),
                    _ => Ty::Unknown,
                };
                let err = match te.args.get(1) {
                    Some(TypeArg::Type(t)) => self.lower_type(t),
                    _ => Ty::Unknown,
                };
                Ty::Result(Box::new(ok), Box::new(err))
            }
            "Option" => {
                let inner = match te.args.first() {
                    Some(TypeArg::Type(t)) => self.lower_type(t),
                    _ => Ty::Unknown,
                };
                Ty::Option(Box::new(inner))
            }
            "Array" => {
                let elem = match te.args.first() {
                    Some(TypeArg::Type(t)) => self.lower_type(t),
                    _ => Ty::Unknown,
                };
                let len = te
                    .args
                    .get(1)
                    .and_then(|a| self.eval_type_arg_i64(a))
                    .filter(|&n| n >= 0)
                    .map(|n| n as usize);
                Ty::Array {
                    elem: Box::new(elem),
                    len,
                }
            }
            "EnumArray" => {
                let enum_name = match te.args.first() {
                    Some(TypeArg::Type(t)) => t.name.clone(),
                    _ => String::new(),
                };
                let elem = match te.args.get(1) {
                    Some(TypeArg::Type(t)) => self.lower_type(t),
                    _ => Ty::Unknown,
                };
                if !enum_name.is_empty() && !self.enums.contains_key(&enum_name) {
                    self.diagnostics.push(Diagnostic::error(
                        "E0319",
                        format!(
                            "enum-indexed array `[{enum_name}]...` requires a declared unit `enum`, found `{enum_name}`"
                        ),
                        te.span,
                    ));
                }
                Ty::EnumArray {
                    enum_name,
                    elem: Box::new(elem),
                }
            }
            "BitSet" => {
                let enum_name = match te.args.first() {
                    Some(TypeArg::Type(t)) => t.name.clone(),
                    _ => String::new(),
                };
                if enum_name.is_empty()
                    || !self.enums.contains_key(&enum_name)
                    || self.payload_enums.contains(&enum_name)
                {
                    self.diagnostics.push(Diagnostic::error(
                        "E0320",
                        format!(
                            "`BitSet[...]` requires a declared unit `enum` without payload variants, found `{enum_name}`"
                        ),
                        te.span,
                    ));
                } else if let Some(vs) = self.enums.get(&enum_name) {
                    if vs.is_empty() || vs.len() > 63 {
                        self.diagnostics.push(Diagnostic::error(
                            "E0320",
                            format!(
                                "`BitSet[{enum_name}]` supports unit enums with `1..=63` variants (found {})",
                                vs.len()
                            ),
                            te.span,
                        ));
                    }
                }
                Ty::BitSet { enum_name }
            }
            "typeof" => {
                if let Some(TypeArg::Expr(probe)) = te.args.first() {
                    let mut empty_scope = BTreeMap::new();
                    let probe_ctx = FnCheckCtx {
                        fn_name: "typeof".to_string(),
                        expected_ret: Ty::Unknown,
                        expected_expr_ty: None,
                        ensures_summary: None,
                        caller_effects: BTreeSet::new(),
                        has_wcet: false,
                        has_zero_heap: false,
                        is_total: false,
                        in_loop: false,
                        loop_labels: Vec::new(),
                        in_ghost: true,
                        is_enclave: false,
                        authorize_role: None,
                        envelope: EnvelopeSpec::default(),
                    };
                    self.check_expr(probe, &mut empty_scope, &probe_ctx)
                } else {
                    self.diagnostics.push(Diagnostic::error(
                        "E0322",
                        "`typeof(...)` requires an expression argument",
                        te.span,
                    ));
                    Ty::Unknown
                }
            }
            _ => {
                if let Some(aliased) = self.type_aliases.get(&te.name) {
                    aliased.clone()
                } else {
                    Ty::Named {
                        name: te.name.clone(),
                    }
                }
            }
        }
    }

    fn lower_type_in_scope(
        &mut self,
        te: &TypeExpr,
        scope: &BTreeMap<String, VarBinding>,
        ctx: &FnCheckCtx,
    ) -> Ty {
        if te.name == "typeof" && !te.is_linear && !te.is_dyn {
            if let Some(TypeArg::Expr(probe)) = te.args.first() {
                let mut probe_scope = scope.clone();
                return self.check_expr(probe, &mut probe_scope, ctx);
            }
        }
        if te
            .args
            .iter()
            .any(|a| matches!(a, TypeArg::Type(inner) if inner.name == "typeof"))
        {
            match te.name.as_str() {
                "Option" => {
                    if let Some(TypeArg::Type(t)) = te.args.first() {
                        return Ty::Option(Box::new(self.lower_type_in_scope(t, scope, ctx)));
                    }
                }
                "Claim" => {
                    if let Some(TypeArg::Type(t)) = te.args.first() {
                        return Ty::Claim(Box::new(self.lower_type_in_scope(t, scope, ctx)));
                    }
                }
                "Result" => {
                    let ok = te
                        .args
                        .first()
                        .and_then(|a| match a {
                            TypeArg::Type(t) => Some(self.lower_type_in_scope(t, scope, ctx)),
                            _ => None,
                        })
                        .unwrap_or(Ty::Unknown);
                    let err = te
                        .args
                        .get(1)
                        .and_then(|a| match a {
                            TypeArg::Type(t) => Some(self.lower_type_in_scope(t, scope, ctx)),
                            _ => None,
                        })
                        .unwrap_or(Ty::Unknown);
                    return Ty::Result(Box::new(ok), Box::new(err));
                }
                _ => {}
            }
        }
        self.lower_type(te)
    }

    fn eval_type_arg_i64(&self, arg: &TypeArg) -> Option<i64> {
        match arg {
            TypeArg::ConstInt(n) => Some(*n),
            TypeArg::Type(t) if t.args.is_empty() => self.const_ints.get(&t.name).copied(),
            TypeArg::Expr(e) => eval_static_const_i64(e, &self.const_ints),
            _ => None,
        }
    }

    fn check_simd_swizzle(&mut self, elem: &str, lanes: usize, swiz: &str, span: Span) -> Ty {
        let indices: Option<Vec<usize>> = swiz
            .chars()
            .map(|c| match c {
                'x' | 'r' => Some(0),
                'y' | 'g' => Some(1),
                'z' | 'b' => Some(2),
                'w' | 'a' => Some(3),
                _ => None,
            })
            .collect();
        let Some(idxs) = indices else {
            self.diagnostics.push(Diagnostic::error(
                "E0332",
                format!(
                    "`Simd[{elem}, {lanes}]` has no field or swizzle `.{swiz}` (valid swizzle characters are `x, y, z, w` or `r, g, b, a`)"
                ),
                span,
            ));
            return Ty::Unknown;
        };
        if idxs.is_empty() || !matches!(idxs.len(), 1 | 2 | 4 | 8) {
            self.diagnostics.push(Diagnostic::error(
                "E0332",
                format!(
                    "invalid SIMD swizzle `.{swiz}` length {}: swizzles must produce 1 scalar or 2, 4, or 8 SIMD lanes",
                    idxs.len()
                ),
                span,
            ));
            return Ty::Unknown;
        }
        if let Some(&bad) = idxs.iter().find(|&&i| i >= lanes) {
            self.diagnostics.push(Diagnostic::error(
                "E0332",
                format!(
                    "SIMD swizzle `.{swiz}` accesses lane {bad}, which is out of bounds for `Simd[{elem}, {lanes}]`"
                ),
                span,
            ));
            return Ty::Unknown;
        }
        if idxs.len() == 1 {
            Ty::Scalar {
                base: elem.to_string(),
                unit: UnitMap::new(),
            }
        } else {
            Ty::Simd {
                elem: elem.to_string(),
                lanes: idxs.len(),
            }
        }
    }

    fn check_simd_binary(&mut self, lt: &Ty, rt: &Ty, span: Span) -> Ty {
        match (lt, rt) {
            (
                Ty::Simd {
                    elem: e1,
                    lanes: l1,
                },
                Ty::Simd {
                    elem: e2,
                    lanes: l2,
                },
            ) => {
                if e1 != e2 || l1 != l2 {
                    self.diagnostics.push(Diagnostic::error(
                        "E0332",
                        format!(
                            "cannot combine mismatched SIMD vectors `Simd[{e1}, {l1}]` and `Simd[{e2}, {l2}]`"
                        ),
                        span,
                    ));
                }
                Ty::Simd {
                    elem: e1.clone(),
                    lanes: *l1,
                }
            }
            (Ty::Simd { elem, lanes }, Ty::Unknown) | (Ty::Unknown, Ty::Simd { elem, lanes }) => {
                Ty::Simd {
                    elem: elem.clone(),
                    lanes: *lanes,
                }
            }
            _ => {
                self.diagnostics.push(Diagnostic::error(
                    "E0332",
                    format!("cannot combine SIMD vector `{lt:?}` with `{rt:?}`"),
                    span,
                ));
                Ty::Unknown
            }
        }
    }

    fn extract_unit_arg(&mut self, arg: &TypeArg, span: Span) -> UnitMap {
        match arg {
            TypeArg::Unit(m) => m.clone(),
            TypeArg::Type(t) if t.args.is_empty() => {
                let mut m = UnitMap::new();
                m.insert(t.name.clone(), 1);
                m
            }
            _ => {
                self.diagnostics.push(Diagnostic::error(
                    "E0201",
                    "invalid dimensional unit parameter",
                    span,
                ));
                UnitMap::new()
            }
        }
    }

    fn check_fn(&mut self, f: &FnDecl) {
        if f.is_ghost && !f.effects.is_empty() {
            self.diagnostics.push(Diagnostic::error(
                "E0505",
                format!(
                    "ghost function `{}` must be pure and cannot declare effects (`with !{}`)",
                    f.name,
                    f.effects.join(", !")
                ),
                f.span,
            ));
        }
        if f.attrs.iter().any(|a| a.name == "const") && !f.effects.is_empty() {
            self.diagnostics.push(Diagnostic::error(
                "E0314",
                format!(
                    "`const fn {}` must be pure and cannot declare effects (`with !{}`)",
                    f.name,
                    f.effects.join(", !")
                ),
                f.span,
            ));
        }
        let mut scope: BTreeMap<String, VarBinding> = BTreeMap::new();
        let caller_effects: BTreeSet<String> = f.effects.iter().cloned().collect();
        let expected_ret = f
            .ret_ty
            .as_ref()
            .map(|t| self.lower_type(t))
            .unwrap_or(Ty::UnitVoid);
        let envelope = self
            .fns
            .get(&f.name)
            .map(|s| s.envelope.clone())
            .unwrap_or_else(|| parse_envelope_spec(&f.attrs));

        for p in &f.params {
            let ty = self.lower_type(&p.ty);
            let owned_linear = ty.is_linear() && p.mode != ParamMode::Inout;
            let is_mutable = matches!(p.mode, ParamMode::Inout | ParamMode::Mut);
            scope.insert(
                p.name.clone(),
                VarBinding {
                    ty,
                    is_mutable,
                    is_ghost: f.is_ghost,
                    owned_linear,
                    consumed_at: None,
                    decl_span: p.span,
                },
            );
        }

        let is_total = f.attrs.iter().any(|a| a.name == "total");
        if is_total && f.effects.iter().any(|e| e != "Pure") {
            self.diagnostics.push(Diagnostic::error(
                "E0432",
                format!(
                    "`@total` function `{}` must be pure and cannot declare side effects (`with !{}`)",
                    f.name,
                    f.effects.join(", !")
                ),
                f.span,
            ));
        }
        let is_enclave = f.attrs.iter().any(|a| a.name == "enclave");
        let authorize_role = extract_authorize_role(&f.attrs);
        let ensures_summary = if f.ensures.is_empty() {
            None
        } else {
            Some(
                f.ensures
                    .iter()
                    .map(fmt_contract_brief_for_agent)
                    .collect::<Vec<_>>()
                    .join(" && "),
            )
        };
        let ctx = FnCheckCtx {
            fn_name: f.name.clone(),
            expected_ret,
            expected_expr_ty: None,
            ensures_summary,
            caller_effects,
            has_wcet: envelope.has_wcet,
            has_zero_heap: envelope.has_zero_heap || is_total,
            is_total,
            in_loop: false,
            loop_labels: Vec::new(),
            in_ghost: f.is_ghost,
            is_enclave,
            authorize_role,
            envelope,
        };
        for attr in &f.attrs {
            if attr.name == "decreases" {
                if let Some((_, dexpr)) = attr.args.first() {
                    let mut dec_scope = scope.clone();
                    let mut dec_ctx = ctx.clone();
                    dec_ctx.in_ghost = true;
                    let dty = self.check_expr(dexpr, &mut dec_scope, &dec_ctx);
                    let is_int = matches!(
                        &dty,
                        Ty::Scalar { base, .. }
                            if parse_arb_int_type(base).is_some()
                    );
                    if !is_int {
                        self.diagnostics.push(Diagnostic::error(
                            "E0512",
                            format!(
                                "`decreases` termination measure on `{}` must be an integer expression, found `{dty:?}`",
                                f.name
                            ),
                            dexpr.span(),
                        ));
                    }
                }
            }
        }
        self.check_stmts(&f.body, &mut scope, &ctx);

        if matches!(ctx.expected_ret, Ty::Never) && !stmts_always_diverge(&f.body, &self.fns) {
            self.diagnostics.push(Diagnostic::error(
                "E0326",
                format!(
                    "function `{}` returning `never` (`!`) may fall through without diverging",
                    f.name
                ),
                f.span,
            ));
        }

        for (name, binding) in &scope {
            if binding.owned_linear && binding.consumed_at.is_none() {
                self.diagnostics.push(Diagnostic::error(
                    "E0302",
                    format!(
                        "linear resource `{name}` is dropped at end of `{}` without being consumed via `take`",
                        f.name
                    ),
                    binding.decl_span,
                ));
            }
        }

        // V-inspired strict unused-local lint (`E0515`) under `@strict_unused` or safety certification profiles
        let strict_unused = f.attrs.iter().any(|a| a.name == "strict_unused")
            || self
                .fns
                .get(&f.name)
                .and_then(|s| s.safety_profile.as_ref())
                .is_some();
        if strict_unused {
            let mut declared: Vec<(String, Span)> = Vec::new();
            let mut referenced: BTreeSet<String> = BTreeSet::new();
            collect_declared_and_used_locals(&f.body, &mut declared, &mut referenced);
            for (name, span) in declared {
                if !name.starts_with('_') && !referenced.contains(&name) {
                    self.diagnostics.push(Diagnostic::error(
                        "E0515",
                        format!(
                            "unused local variable `{name}` in `{}` (prefix with `_{name}` to opt out)",
                            f.name
                        ),
                        span,
                    ));
                }
            }
        }
    }

    fn check_stmts(
        &mut self,
        stmts: &[Stmt],
        scope: &mut BTreeMap<String, VarBinding>,
        ctx: &FnCheckCtx,
    ) {
        let mut deferred: Vec<&Expr> = Vec::new();
        for stmt in stmts {
            match stmt {
                Stmt::Let {
                    is_mut,
                    is_ghost,
                    name,
                    ty,
                    init,
                    span,
                } => {
                    let is_ghost_binding = *is_ghost || ctx.in_ghost;
                    let mut init_ctx = ctx.clone();
                    if is_ghost_binding {
                        init_ctx.in_ghost = true;
                    }
                    if let Expr::Path {
                        segments,
                        span: pspan,
                    } = init.as_ref()
                    {
                        if segments.len() == 1 {
                            if let Some(b) = scope.get(&segments[0]) {
                                if b.ty.is_linear() {
                                    self.diagnostics.push(Diagnostic::error(
                                        "E0301",
                                        format!(
                                            "cannot duplicate linear value `{}` (`~{}` violates No-Cloning / linearity; use `take`)",
                                            segments[0],
                                            match &b.ty {
                                                Ty::Linear { name } => name.as_str(),
                                                _ => "Linear",
                                            }
                                        ),
                                        *pspan,
                                    ));
                                }
                            }
                        }
                    }

                    let declared_opt = ty
                        .as_ref()
                        .map(|ann| self.lower_type_in_scope(ann, scope, &init_ctx));
                    init_ctx.expected_expr_ty = declared_opt.clone();
                    let inferred = self.check_expr(init, scope, &init_ctx);
                    let final_ty = if let Some(declared) = declared_opt {
                        if let (
                            Ty::EnumArray {
                                enum_name,
                                elem: exp_elem,
                            },
                            Ty::Array {
                                elem: act_elem,
                                len: Some(alen),
                            },
                        ) = (&declared, &inferred)
                        {
                            let expected_len =
                                self.enums.get(enum_name).map(|v| v.len()).unwrap_or(0);
                            if expected_len > 0 && *alen != expected_len {
                                self.diagnostics.push(Diagnostic::error(
                                    "E0319",
                                    format!(
                                        "enum-indexed array `[{enum_name}]` requires {expected_len} element(s) (one per variant), found {alen}"
                                    ),
                                    *span,
                                ));
                            }
                            self.verify_assignable(exp_elem, act_elem, *span);
                        } else if let (
                            Ty::Simd { elem, lanes },
                            Ty::Array {
                                elem: act_elem,
                                len: Some(alen),
                            },
                        ) = (&declared, &inferred)
                        {
                            if *alen != *lanes {
                                self.diagnostics.push(Diagnostic::error(
                                    "E0332",
                                    format!(
                                        "`Simd[{elem}, {lanes}]` initializer requires {lanes} lane(s), found {alen}"
                                    ),
                                    *span,
                                ));
                            }
                            self.verify_assignable(
                                &Ty::Scalar {
                                    base: elem.clone(),
                                    unit: UnitMap::new(),
                                },
                                act_elem,
                                *span,
                            );
                        } else {
                            self.verify_assignable(&declared, &inferred, *span);
                        }
                        declared
                    } else {
                        inferred
                    };

                    let owned_linear = final_ty.is_linear() && !is_ghost_binding;
                    scope.insert(
                        name.clone(),
                        VarBinding {
                            ty: final_ty,
                            is_mutable: *is_mut,
                            is_ghost: is_ghost_binding,
                            owned_linear,
                            consumed_at: None,
                            decl_span: *span,
                        },
                    );
                }
                Stmt::TupleLet { names, init, span } => {
                    let init_ty = self.check_expr(init, scope, ctx);
                    let elem_tys = match init_ty {
                        Ty::Tuple(elems) => {
                            if elems.len() != names.len() {
                                self.diagnostics.push(Diagnostic::error(
                                    "E0308",
                                    format!(
                                        "tuple destructuring arity mismatch: expected {} element(s), found {}",
                                        names.len(),
                                        elems.len()
                                    ),
                                    *span,
                                ));
                            }
                            elems
                        }
                        _ => vec![Ty::Unknown; names.len()],
                    };
                    for (i, n) in names.iter().enumerate() {
                        if n == "_" {
                            continue;
                        }
                        let ty = elem_tys.get(i).cloned().unwrap_or(Ty::Unknown);
                        let owned_linear = ty.is_linear() && !ctx.in_ghost;
                        scope.insert(
                            n.clone(),
                            VarBinding {
                                ty,
                                is_mutable: false,
                                is_ghost: ctx.in_ghost,
                                owned_linear,
                                consumed_at: None,
                                decl_span: *span,
                            },
                        );
                    }
                }
                Stmt::ArrayLet {
                    is_mut,
                    names,
                    has_rest,
                    init,
                    span,
                } => {
                    let init_ty = self.check_expr(init, scope, ctx);
                    let (elem_ty, known_len) = match init_ty {
                        Ty::Array { elem, len } => (*elem, len),
                        Ty::EnumArray { enum_name, elem } => {
                            let elen = self.enums.get(&enum_name).map(|v| v.len());
                            (*elem, elen)
                        }
                        _ => (Ty::Unknown, None),
                    };
                    if let Some(alen) = known_len {
                        let bad = if *has_rest {
                            alen < names.len()
                        } else {
                            alen != names.len()
                        };
                        if bad {
                            self.diagnostics.push(Diagnostic::error(
                                "E0212",
                                format!(
                                    "array destructuring length mismatch: pattern expects {}{} element(s), found {alen}",
                                    if *has_rest { "at least " } else { "" },
                                    names.len()
                                ),
                                *span,
                            ));
                        }
                    }
                    for n in names {
                        if n == "_" {
                            continue;
                        }
                        scope.insert(
                            n.clone(),
                            VarBinding {
                                ty: elem_ty.clone(),
                                is_mutable: *is_mut,
                                is_ghost: ctx.in_ghost,
                                owned_linear: elem_ty.is_linear() && !ctx.in_ghost,
                                consumed_at: None,
                                decl_span: *span,
                            },
                        );
                    }
                }
                Stmt::BitLet {
                    is_mut,
                    segments,
                    init,
                    span,
                } => {
                    let _ = self.check_expr(init, scope, ctx);
                    let mut total_bits: u32 = 0;
                    for (bname, w, sspan) in segments {
                        if *w == 0 || *w > 64 {
                            self.diagnostics.push(Diagnostic::error(
                                "E0430",
                                format!(
                                    "bitstring segment `{bname}:{w}` width must be in `1..=64`"
                                ),
                                *sspan,
                            ));
                        }
                        total_bits = total_bits.saturating_add(*w);
                    }
                    if total_bits == 0 || total_bits > 64 {
                        self.diagnostics.push(Diagnostic::error(
                            "E0430",
                            format!("bitstring total width must be in `1..=64` bits (found {total_bits})"),
                            *span,
                        ));
                    }
                    for (bname, _, _) in segments {
                        if bname == "_" {
                            continue;
                        }
                        scope.insert(
                            bname.clone(),
                            VarBinding {
                                ty: Ty::Scalar {
                                    base: "i64".to_string(),
                                    unit: UnitMap::new(),
                                },
                                is_mutable: *is_mut,
                                is_ghost: ctx.in_ghost,
                                owned_linear: false,
                                consumed_at: None,
                                decl_span: *span,
                            },
                        );
                    }
                }
                Stmt::Calc {
                    start_expr, steps, ..
                } => {
                    let mut gctx = ctx.clone();
                    gctx.in_ghost = true;
                    let _ = self.check_expr(start_expr, scope, &gctx);
                    for (_, rhs, _) in steps {
                        let _ = self.check_expr(rhs, scope, &gctx);
                    }
                }
                Stmt::Assign {
                    target,
                    value,
                    span,
                    ..
                } => {
                    let rhs_ty = self.check_expr(value, scope, ctx);
                    if let Some((root, field)) = target.split_once('.') {
                        if let Some(b) = scope.get(root).cloned() {
                            if ctx.in_ghost && !b.is_ghost {
                                self.diagnostics.push(Diagnostic::error(
                                    "E0505",
                                    format!(
                                        "Ghost isolation violation: cannot mutate runtime binding `{target}` inside a `ghost` block or `ghost fn`"
                                    ),
                                    *span,
                                ));
                            }
                            if !b.is_mutable {
                                self.diagnostics.push(Diagnostic::error(
                                    "E0305",
                                    format!(
                                        "cannot mutate field `{target}` of immutable binding `{root}`; declare with `mut {root}` or `inout {root}`"
                                    ),
                                    *span,
                                ));
                            }
                            let sname_opt = match &b.ty {
                                Ty::Named { name } | Ty::Linear { name } => Some(name),
                                _ => None,
                            };
                            if let Some(sname) = sname_opt {
                                if let Some(fty) = self
                                    .struct_fields
                                    .get(sname)
                                    .and_then(|m| m.get(field))
                                    .cloned()
                                {
                                    self.verify_assignable(&fty, &rhs_ty, *span);
                                } else if self
                                    .prop_getters
                                    .contains(&(sname.clone(), field.to_string()))
                                    && !self
                                        .prop_setters
                                        .contains(&(sname.clone(), field.to_string()))
                                {
                                    self.diagnostics.push(Diagnostic::error(
                                        "E0324",
                                        format!(
                                            "cannot assign to read-only `@property` `{sname}.{field}` (no `@property` setter defined)"
                                        ),
                                        *span,
                                    ));
                                }
                            }
                        } else {
                            self.diagnostics.push(Diagnostic::error(
                                "E0306",
                                format!("assignment to undeclared variable `{root}`"),
                                *span,
                            ));
                        }
                    } else if let Some(b) = scope.get(target).cloned() {
                        if b.consumed_at.is_some() {
                            self.diagnostics.push(Diagnostic::error(
                                "E0301",
                                format!(
                                    "cannot mutate `{target}` after ownership was transferred via `take`"
                                ),
                                *span,
                            ));
                        }
                        if ctx.in_ghost && !b.is_ghost {
                            self.diagnostics.push(Diagnostic::error(
                                "E0505",
                                format!(
                                    "Ghost isolation violation: cannot mutate runtime binding `{target}` inside a `ghost` block or `ghost fn`"
                                ),
                                *span,
                            ));
                        }
                        if !b.is_mutable {
                            self.diagnostics.push(Diagnostic::error(
                                "E0305",
                                format!(
                                    "cannot mutate immutable binding `{target}`; declare with `mut {target}` or `inout {target}`"
                                ),
                                *span,
                            ));
                        }
                        self.verify_assignable(&b.ty, &rhs_ty, *span);
                    } else {
                        let typo_hint =
                            crate::docgen::closest_symbol(target, scope.keys().map(String::as_str))
                                .map(|cand| format!("did you mean `{cand}`? Or "))
                                .unwrap_or_default();
                        self.diagnostics.push(
                            Diagnostic::error(
                                "E0306",
                                format!("assignment to undeclared variable `{target}`"),
                                *span,
                            )
                            .with_help(format!(
                                "{typo_hint}to declare a new variable, write `{target} := expr` (or `mut {target} := expr` if mutable)"
                            )),
                        );
                    }
                }
                Stmt::IndexAssign {
                    target,
                    index,
                    value,
                    span,
                    ..
                } => {
                    let idx_ty = self.check_expr(index, scope, ctx);
                    if idx_ty.is_secret() {
                        self.diagnostics.push(Diagnostic::error(
                            "E0406",
                            "Constant-Time violation: cannot index memory with `Secret` offset (cache-timing leak)",
                            *span,
                        ));
                    }
                    let val_ty = self.check_expr(value, scope, ctx);
                    if let Some(b) = scope.get(target).cloned() {
                        if b.consumed_at.is_some() {
                            self.diagnostics.push(Diagnostic::error(
                                "E0301",
                                format!(
                                    "cannot mutate element of `{target}` after ownership was transferred via `take`"
                                ),
                                *span,
                            ));
                        }
                        if !b.is_mutable {
                            self.diagnostics.push(Diagnostic::error(
                                "E0305",
                                format!(
                                    "cannot mutate element of immutable array `{target}`; declare with `mut {target}` or `inout {target}`"
                                ),
                                *span,
                            ));
                        }
                        match &b.ty {
                            Ty::EnumArray { enum_name, elem } => {
                                let ok_idx = matches!(&idx_ty, Ty::Named { name } if name == enum_name)
                                    || matches!(idx_ty, Ty::Unknown);
                                if !ok_idx {
                                    self.diagnostics.push(Diagnostic::error(
                                        "E0319",
                                        format!(
                                            "enum-indexed array `[{enum_name}]` must be indexed by `{enum_name}`, found `{idx_ty:?}`"
                                        ),
                                        index.span(),
                                    ));
                                }
                                self.verify_assignable(elem, &val_ty, *span);
                            }
                            Ty::Array { elem, .. } | Ty::BoundedVec { elem, .. } => {
                                self.verify_assignable(elem, &val_ty, *span);
                            }
                            Ty::Slice { .. } => {
                                self.diagnostics.push(Diagnostic::error(
                                    "E0329",
                                    "cannot mutate elements through a read-only `Slice[T]` view",
                                    *span,
                                ));
                            }
                            Ty::Grid { .. } => {
                                self.diagnostics.push(Diagnostic::error(
                                    "E0333",
                                    "2D `Grid` indexed assignment requires 2 indices `grid[r, c] = val`",
                                    *span,
                                ));
                            }
                            _ => {}
                        }
                    } else {
                        self.diagnostics.push(Diagnostic::error(
                            "E0306",
                            format!("indexed assignment to undeclared variable `{target}`"),
                            *span,
                        ));
                    }
                }
                Stmt::MultiIndexAssign {
                    target,
                    indices,
                    value,
                    span,
                    ..
                } => {
                    for idx in indices.iter() {
                        let it = self.check_expr(idx, scope, ctx);
                        if it.is_secret() {
                            self.diagnostics.push(Diagnostic::error(
                                "E0406",
                                "Constant-Time violation: cannot index memory with `Secret` offset (cache-timing leak)",
                                *span,
                            ));
                        }
                    }
                    let val_ty = self.check_expr(value, scope, ctx);
                    if let Some(b) = scope.get(target).cloned() {
                        if !b.is_mutable {
                            self.diagnostics.push(Diagnostic::error(
                                "E0305",
                                format!(
                                    "cannot mutate element of immutable grid `{target}`; declare with `mut {target}` or `inout {target}`"
                                ),
                                *span,
                            ));
                        }
                        match &b.ty {
                            Ty::Grid { elem, .. } => {
                                if indices.len() != 2 {
                                    self.diagnostics.push(Diagnostic::error(
                                        "E0333",
                                        format!(
                                            "2D `Grid` requires 2 indices `grid[r, c]`, found {}",
                                            indices.len()
                                        ),
                                        *span,
                                    ));
                                }
                                self.verify_assignable(elem, &val_ty, *span);
                            }
                            Ty::Unknown => {}
                            other => {
                                self.diagnostics.push(Diagnostic::error(
                                    "E0333",
                                    format!(
                                        "multi-dimensional indexed assignment `{target}[...]` requires a `Grid[T, R, C]`, found `{other:?}`"
                                    ),
                                    *span,
                                ));
                            }
                        }
                    } else {
                        self.diagnostics.push(Diagnostic::error(
                            "E0306",
                            format!("indexed assignment to undeclared variable `{target}`"),
                            *span,
                        ));
                    }
                }
                Stmt::DynamicFieldAssign {
                    field_var,
                    value,
                    span,
                    ..
                } => {
                    let _ = self.check_expr(value, scope, ctx);
                    self.diagnostics.push(Diagnostic::error(
                        "E0322",
                        format!(
                            "dynamic field projection `.({field_var})` is only valid inside `static for {field_var} in fields_of(StructType)`"
                        ),
                        *span,
                    ));
                }
                Stmt::ForRange {
                    attrs,
                    label,
                    var,
                    start,
                    end,
                    inclusive,
                    body,
                    span,
                } => {
                    let static_trips = match (
                        eval_static_const_i64(start, &BTreeMap::new()),
                        eval_static_const_i64(end, &BTreeMap::new()),
                    ) {
                        (Some(lo), Some(hi)) => {
                            let d = if *inclusive { hi - lo + 1 } else { hi - lo };
                            Some(d.max(0) as usize)
                        }
                        _ => None,
                    };
                    self.verify_loop_contracts(attrs, Some(var.as_str()), static_trips, body);
                    let st_ty = self.check_expr(start, scope, ctx);
                    let en_ty = self.check_expr(end, scope, ctx);
                    if st_ty.is_secret() || en_ty.is_secret() {
                        self.diagnostics.push(Diagnostic::error(
                            "E0406",
                            "Constant-Time violation: cannot use `Secret` bound in `for` loop (control-flow timing leak)",
                            *span,
                        ));
                    }
                    let mut loop_scope = scope.clone();
                    loop_scope.insert(
                        var.clone(),
                        VarBinding {
                            ty: Ty::Scalar {
                                base: "i64".to_string(),
                                unit: UnitMap::new(),
                            },
                            is_mutable: false,
                            is_ghost: ctx.in_ghost,
                            owned_linear: false,
                            consumed_at: None,
                            decl_span: *span,
                        },
                    );
                    let mut loop_ctx = ctx.clone();
                    loop_ctx.in_loop = true;
                    loop_ctx.loop_labels.push(label.clone());
                    self.check_stmts(body, &mut loop_scope, &loop_ctx);
                }
                Stmt::ForIn {
                    attrs,
                    label,
                    var,
                    iter,
                    body,
                    span,
                } => {
                    let it_ty = self.check_expr(iter, scope, ctx);
                    let static_trips = match &it_ty {
                        Ty::Array { len, .. } => *len,
                        Ty::EnumArray { enum_name, .. } => {
                            self.enums.get(enum_name).map(|v| v.len())
                        }
                        _ => None,
                    };
                    self.verify_loop_contracts(attrs, Some(var.as_str()), static_trips, body);
                    if it_ty.is_secret() {
                        self.diagnostics.push(Diagnostic::error(
                            "E0406",
                            "Constant-Time violation: cannot iterate over `Secret` collection in `for` loop",
                            *span,
                        ));
                    }
                    let elem_ty = match &it_ty {
                        Ty::Tensor { dtype, .. } => Ty::Scalar {
                            base: dtype.clone(),
                            unit: UnitMap::new(),
                        },
                        Ty::Array { elem, .. }
                        | Ty::EnumArray { elem, .. }
                        | Ty::Slice { elem }
                        | Ty::BoundedVec { elem, .. } => (**elem).clone(),
                        _ => Ty::Unknown,
                    };
                    let mut loop_scope = scope.clone();
                    loop_scope.insert(
                        var.clone(),
                        VarBinding {
                            ty: elem_ty,
                            is_mutable: false,
                            is_ghost: ctx.in_ghost,
                            owned_linear: false,
                            consumed_at: None,
                            decl_span: *span,
                        },
                    );
                    let mut loop_ctx = ctx.clone();
                    loop_ctx.in_loop = true;
                    loop_ctx.loop_labels.push(label.clone());
                    self.check_stmts(body, &mut loop_scope, &loop_ctx);
                }
                Stmt::If {
                    cond,
                    then_body,
                    else_body,
                    span,
                } => {
                    let mut arms: Vec<(&Expr, &[Stmt], Span)> = vec![(cond, then_body, *span)];
                    let mut tail_else: &[Stmt] = else_body;
                    while tail_else.len() == 1 {
                        if let Stmt::If {
                            cond: ec,
                            then_body: et,
                            else_body: ee,
                            span: es,
                        } = &tail_else[0]
                        {
                            arms.push((ec, et, *es));
                            tail_else = ee;
                        } else {
                            break;
                        }
                    }

                    let mut branch_scopes: Vec<BTreeMap<String, VarBinding>> =
                        Vec::with_capacity(arms.len() + 1);
                    for &(acond, athen, aspan) in &arms {
                        let cond_ty = self.check_expr(acond, scope, ctx);
                        if cond_ty.is_secret() {
                            self.diagnostics.push(Diagnostic::error(
                                "E0406",
                                "Constant-Time violation: cannot branch on `Secret` condition (control-flow timing leak); use branchless `ct_select_secret`",
                                aspan,
                            ));
                        }
                        let mut arm_scope = scope.clone();
                        self.check_stmts(athen, &mut arm_scope, ctx);
                        branch_scopes.push(arm_scope);
                    }
                    let mut else_scope = scope.clone();
                    self.check_stmts(tail_else, &mut else_scope, ctx);
                    branch_scopes.push(else_scope);

                    // Enforce linear consumption consistency across all branches
                    for (name, orig) in scope.iter_mut() {
                        if orig.owned_linear && orig.consumed_at.is_none() {
                            let mut first_some = None;
                            let mut any_none = false;
                            for bs in &branch_scopes {
                                match bs.get(name).and_then(|b| b.consumed_at) {
                                    Some(s) => {
                                        if first_some.is_none() {
                                            first_some = Some(s);
                                        }
                                    }
                                    None => any_none = true,
                                }
                            }
                            if let Some(s) = first_some {
                                if any_none {
                                    self.diagnostics.push(Diagnostic::error(
                                        "E0307",
                                        format!(
                                            "linear resource `{name}` is consumed in only one branch of `if/else`"
                                        ),
                                        *span,
                                    ));
                                }
                                orig.consumed_at = Some(s);
                            }
                        }
                    }
                }
                Stmt::Guard {
                    cond,
                    else_body,
                    span,
                } => {
                    let cond_ty = self.check_expr(cond, scope, ctx);
                    if cond_ty.is_secret() {
                        self.diagnostics.push(Diagnostic::error(
                            "E0406",
                            "Constant-Time violation: cannot branch on `Secret` condition in `guard`",
                            *span,
                        ));
                    }
                    let diverges = else_body.last().is_some_and(|last| match last {
                        Stmt::Return { .. } | Stmt::Break { .. } | Stmt::Continue { .. } => true,
                        Stmt::Expr { expr, .. } => expr_diverges(expr, &self.fns),
                        _ => false,
                    });
                    if !diverges {
                        self.diagnostics.push(Diagnostic::error(
                            "E0315",
                            "`guard ... else { ... }` body must diverge (`return`, `break`, `continue`, or `unreachable()`)",
                            *span,
                        ));
                    }
                    let mut else_scope = scope.clone();
                    self.check_stmts(else_body, &mut else_scope, ctx);
                }
                Stmt::While {
                    attrs,
                    label,
                    cond,
                    invariant,
                    decreases,
                    body,
                    span,
                } => {
                    self.verify_loop_contracts(attrs, None, None, body);
                    if ctx.is_total && decreases.is_none() {
                        self.diagnostics.push(Diagnostic::error(
                            "E0512",
                            format!(
                                "`while` loop inside `@total` function `{}` must specify a proven `decreases` termination measure",
                                ctx.fn_name
                            ),
                            *span,
                        ));
                    } else if ctx.has_wcet && decreases.is_none() {
                        self.diagnostics.push(Diagnostic::error(
                            "E0412",
                            format!(
                                "`while` loop inside `@envelope(wcet)` function `{}` must specify a `decreases` bound",
                                ctx.fn_name
                            ),
                            *span,
                        ));
                    }
                    let cond_ty = self.check_expr(cond, scope, ctx);
                    if cond_ty.is_secret() {
                        self.diagnostics.push(Diagnostic::error(
                            "E0406",
                            "Constant-Time violation: cannot loop on `Secret` condition (control-flow timing leak)",
                            *span,
                        ));
                    }
                    if let Some(inv) = invariant {
                        let inv_ty = self.check_expr(inv, scope, ctx);
                        self.verify_assignable(
                            &Ty::Named {
                                name: "bool".to_string(),
                            },
                            &inv_ty,
                            inv.span(),
                        );
                    }
                    if let Some(dec) = decreases {
                        let _ = self.check_expr(dec, scope, ctx);
                    }
                    let mut loop_scope = scope.clone();
                    let mut loop_ctx = ctx.clone();
                    loop_ctx.in_loop = true;
                    loop_ctx.loop_labels.push(label.clone());
                    self.check_stmts(body, &mut loop_scope, &loop_ctx);
                }
                Stmt::Match {
                    scrutinee,
                    arms,
                    span,
                } => {
                    let scrut_ty = self.check_expr(scrutinee, scope, ctx);
                    if scrut_ty.is_secret() {
                        self.diagnostics.push(Diagnostic::error(
                            "E0406",
                            "Constant-Time violation: cannot `match` on `Secret` value (control-flow timing leak)",
                            *span,
                        ));
                    }
                    // Exhaustiveness check for known `enum` types (Rust/OCaml/Gleam-style E0310)
                    let mut has_wildcard = false;
                    let mut covered: BTreeSet<String> = BTreeSet::new();
                    let mut inferred_enum: Option<String> = match &scrut_ty {
                        Ty::Named { name } if self.enums.contains_key(name) => Some(name.clone()),
                        _ => None,
                    };
                    for arm in arms {
                        let mut stack = vec![&arm.pattern];
                        while let Some(pat) = stack.pop() {
                            match pat {
                                Pattern::Wildcard(_) | Pattern::Ident(_, _) => {
                                    if arm.guard.is_none() {
                                        has_wildcard = true;
                                    }
                                }
                                Pattern::Variant { path, .. } => {
                                    if arm.guard.is_none() {
                                        if let Some(vname) = path.last() {
                                            covered.insert(vname.clone());
                                        }
                                    }
                                    if inferred_enum.is_none()
                                        && path.len() >= 2
                                        && self.enums.contains_key(&path[0])
                                    {
                                        inferred_enum = Some(path[0].clone());
                                    }
                                }
                                Pattern::Or(alts, _) => {
                                    for a in alts {
                                        stack.push(a);
                                    }
                                }
                                Pattern::IntLit(_, _)
                                | Pattern::Range { .. }
                                | Pattern::BitString { .. } => {}
                            }
                        }
                    }
                    if !has_wildcard {
                        match &scrut_ty {
                            Ty::Result(_, _) => {
                                let missing: Vec<&str> = ["Ok", "Err"]
                                    .into_iter()
                                    .filter(|v| !covered.contains(*v))
                                    .collect();
                                if !missing.is_empty() {
                                    self.diagnostics.push(Diagnostic::error(
                                        "E0310",
                                        format!(
                                            "non-exhaustive `match` on `Result`: missing variant(s) {}",
                                            missing
                                                .iter()
                                                .map(|v| format!("`{v}`"))
                                                .collect::<Vec<_>>()
                                                .join(", ")
                                        ),
                                        *span,
                                    ));
                                }
                            }
                            Ty::Option(_) => {
                                let missing: Vec<&str> = ["Some", "None"]
                                    .into_iter()
                                    .filter(|v| !covered.contains(*v))
                                    .collect();
                                if !missing.is_empty() {
                                    self.diagnostics.push(Diagnostic::error(
                                        "E0310",
                                        format!(
                                            "non-exhaustive `match` on `Option`: missing variant(s) {}",
                                            missing
                                                .iter()
                                                .map(|v| format!("`{v}`"))
                                                .collect::<Vec<_>>()
                                                .join(", ")
                                        ),
                                        *span,
                                    ));
                                }
                            }
                            _ => {
                                if let Some(enum_name) = inferred_enum {
                                    if let Some(all_variants) = self.enums.get(&enum_name) {
                                        let missing: Vec<&str> = all_variants
                                            .iter()
                                            .filter(|v| !covered.contains(v.as_str()))
                                            .map(String::as_str)
                                            .collect();
                                        if !missing.is_empty() {
                                            self.diagnostics.push(Diagnostic::error(
                                                "E0310",
                                                format!(
                                                    "non-exhaustive `match` on enum `{enum_name}`: missing variant(s) {}",
                                                    missing
                                                        .iter()
                                                        .map(|v| format!("`{enum_name}.{v}`"))
                                                        .collect::<Vec<_>>()
                                                        .join(", ")
                                                ),
                                                *span,
                                            ));
                                        }
                                    }
                                }
                            }
                        }
                    }
                    for arm in arms {
                        let mut arm_scope = scope.clone();
                        if let Pattern::Variant { path, bindings, .. } = &arm.pattern {
                            let tag = path.last().map(String::as_str).unwrap_or("");
                            let payload_ty = match (&scrut_ty, tag) {
                                (Ty::Result(ok, _), "Ok") => (**ok).clone(),
                                (Ty::Result(_, err), "Err") => (**err).clone(),
                                (Ty::Option(inner), "Some") => (**inner).clone(),
                                _ => Ty::Unknown,
                            };
                            for b in bindings {
                                arm_scope.insert(
                                    b.clone(),
                                    VarBinding {
                                        ty: payload_ty.clone(),
                                        is_mutable: false,
                                        is_ghost: ctx.in_ghost,
                                        owned_linear: false,
                                        consumed_at: None,
                                        decl_span: arm.span,
                                    },
                                );
                            }
                        } else if let Pattern::BitString {
                            segments,
                            span: pspan,
                        } = &arm.pattern
                        {
                            self.verify_bitpat_segments(
                                segments,
                                *pspan,
                                &mut arm_scope,
                                ctx.in_ghost,
                            );
                        } else if let Pattern::Ident(b, pspan) = &arm.pattern {
                            arm_scope.insert(
                                b.clone(),
                                VarBinding {
                                    ty: scrut_ty.clone(),
                                    is_mutable: false,
                                    is_ghost: ctx.in_ghost,
                                    owned_linear: false,
                                    consumed_at: None,
                                    decl_span: *pspan,
                                },
                            );
                        }
                        if let Some(guard) = &arm.guard {
                            let gty = self.check_expr(guard, &mut arm_scope, ctx);
                            if gty.is_secret() {
                                self.diagnostics.push(Diagnostic::error(
                                    "E0406",
                                    "Constant-Time violation: cannot branch on `Secret` `match` guard (control-flow timing leak)",
                                    guard.span(),
                                ));
                            }
                            self.verify_assignable(
                                &Ty::Named {
                                    name: "bool".to_string(),
                                },
                                &gty,
                                guard.span(),
                            );
                        }
                        self.check_stmts(&arm.body, &mut arm_scope, ctx);
                    }
                }
                Stmt::Return { expr, span } => {
                    let mut ret_ctx = ctx.clone();
                    ret_ctx.expected_expr_ty = Some(ctx.expected_ret.clone());
                    let actual = expr
                        .as_ref()
                        .map(|e| self.check_expr(e, scope, &ret_ctx))
                        .unwrap_or(Ty::UnitVoid);
                    if ctx.expected_ret.is_linear() {
                        if let Some(Expr::Path { segments, .. }) = expr.as_deref() {
                            if segments.len() == 1 {
                                if let Some(b) = scope.get_mut(&segments[0]) {
                                    b.consumed_at = Some(*span);
                                }
                            }
                        }
                    }
                    self.verify_assignable(&ctx.expected_ret, &actual, *span);
                }
                Stmt::Defer { expr, .. } => {
                    deferred.push(expr.as_ref());
                }
                Stmt::ErrDefer { expr, span } => {
                    if !matches!(ctx.expected_ret, Ty::Result { .. } | Ty::Option(_)) {
                        self.diagnostics.push(Diagnostic::error(
                            "E0316",
                            "`errdefer` is only allowed in functions returning `Result[T, E]` or `Option[T]`",
                            *span,
                        ));
                    }
                    let mut ed_scope = scope.clone();
                    self.check_expr(expr, &mut ed_scope, ctx);
                }
                Stmt::OkDefer { expr, span } => {
                    if !matches!(ctx.expected_ret, Ty::Result { .. } | Ty::Option(_)) {
                        self.diagnostics.push(Diagnostic::error(
                            "E0316",
                            "`okdefer` is only allowed in functions returning `Result[T, E]` or `Option[T]`",
                            *span,
                        ));
                    }
                    let mut od_scope = scope.clone();
                    self.check_expr(expr, &mut od_scope, ctx);
                }
                Stmt::StaticIf { .. } | Stmt::StaticFor { .. } => {}
                Stmt::Break { label, span } => {
                    if !ctx.in_loop {
                        self.diagnostics.push(Diagnostic::error(
                            "E0311",
                            "`break` statement is only allowed inside a `while` or `for` loop",
                            *span,
                        ));
                    } else if let Some(lbl) = label {
                        if !ctx
                            .loop_labels
                            .iter()
                            .any(|l| l.as_deref() == Some(lbl.as_str()))
                        {
                            self.diagnostics.push(Diagnostic::error(
                                "E0317",
                                format!("unknown loop label `'{lbl}` in `break`"),
                                *span,
                            ));
                        }
                    }
                }
                Stmt::Continue { label, span } => {
                    if !ctx.in_loop {
                        self.diagnostics.push(Diagnostic::error(
                            "E0311",
                            "`continue` statement is only allowed inside a `while` or `for` loop",
                            *span,
                        ));
                    } else if let Some(lbl) = label {
                        if !ctx
                            .loop_labels
                            .iter()
                            .any(|l| l.as_deref() == Some(lbl.as_str()))
                        {
                            self.diagnostics.push(Diagnostic::error(
                                "E0317",
                                format!("unknown loop label `'{lbl}` in `continue`"),
                                *span,
                            ));
                        }
                    }
                }
                Stmt::GhostBlock { body, .. } => {
                    let mut ghost_scope = scope.clone();
                    let mut ghost_ctx = ctx.clone();
                    ghost_ctx.in_ghost = true;
                    ghost_ctx.caller_effects.clear();
                    self.check_stmts(body, &mut ghost_scope, &ghost_ctx);
                }
                Stmt::Expr { expr, .. } => {
                    self.check_expr(expr, scope, ctx);
                }
            }
        }
        // Check deferred statements in LIFO order at scope exit (consumes `take` linear resources!)
        for def_expr in deferred.into_iter().rev() {
            self.check_expr(def_expr, scope, ctx);
        }
    }

    fn verify_assignable(&mut self, expected: &Ty, actual: &Ty, span: Span) {
        if matches!(expected, Ty::Unknown)
            || matches!(actual, Ty::Unknown)
            || matches!(actual, Ty::Never)
        {
            return;
        }
        if matches!(expected, Ty::Never) {
            self.diagnostics.push(Diagnostic::error(
                "E0326",
                format!("type mismatch: expected uninhabited `never` (`!`), found `{actual:?}`"),
                span,
            ));
            return;
        }
        match (expected, actual) {
            (Ty::Scalar { base: b_exp, .. }, Ty::Scalar { base: b_act, .. })
                if (b_exp == "char" && b_act != "char" && b_act != "char_lit")
                    || (b_act == "char" && b_exp != "char") =>
            {
                self.diagnostics.push(Diagnostic::error(
                    "E0326",
                    format!(
                        "`char` type mismatch: expected `{b_exp}`, found `{b_act}` (`char` is a distinct Unicode scalar; use `ord(c)` / `char_from_u32(x)`)"
                    ),
                    span,
                ));
            }
            (Ty::Scalar { .. }, Ty::Fin { .. }) | (Ty::Fin { .. }, Ty::Scalar { .. }) => {}
            (Ty::Fin { bound: n_exp }, Ty::Fin { bound: n_act }) => {
                if n_act > n_exp {
                    self.diagnostics.push(Diagnostic::error(
                        "E0331",
                        format!(
                            "dependent finite index `Fin[{n_act}]` may exceed `Fin[{n_exp}]` (`{n_act} > {n_exp}`)"
                        ),
                        span,
                    ));
                }
            }
            (Ty::Linear { name: exp_l }, Ty::Linear { name: act_l }) => {
                if exp_l != act_l {
                    self.diagnostics.push(Diagnostic::error(
                        "E0431",
                        format!(
                            "linear typestate mismatch: expected `~{}`, found `~{}`",
                            format_typestate_name(exp_l),
                            format_typestate_name(act_l)
                        ),
                        span,
                    ));
                }
            }
            (
                Ty::Fixed {
                    bits: b1,
                    frac: f1,
                    unit: u1,
                },
                Ty::Fixed {
                    bits: b2,
                    frac: f2,
                    unit: u2,
                },
            ) => {
                if b1 != b2 || f1 != f2 {
                    self.diagnostics.push(Diagnostic::error(
                        "E0327",
                        format!(
                            "fixed-point representation mismatch: expected `Fixed[{b1}, {f1}]`, found `Fixed[{b2}, {f2}]`"
                        ),
                        span,
                    ));
                } else if u1 != u2 {
                    self.diagnostics.push(Diagnostic::error(
                        "E0204",
                        format!(
                            "SI unit mismatch on `Fixed[{b1}, {f1}]`: expected `{u1:?}`, found `{u2:?}`"
                        ),
                        span,
                    ));
                }
            }
            (Ty::Fixed { bits, frac, .. }, other) | (other, Ty::Fixed { bits, frac, .. }) => {
                self.diagnostics.push(Diagnostic::error(
                    "E0327",
                    format!(
                        "type mismatch: cannot implicitly mix `Fixed[{bits}, {frac}]` with `{other:?}`"
                    ),
                    span,
                ));
            }
            (Ty::Complex { elem: e1 }, Ty::Complex { elem: e2 }) => {
                if e1 != e2 {
                    self.diagnostics.push(Diagnostic::error(
                        "E0328",
                        format!("complex type mismatch: expected `Complex[{e1}]`, found `Complex[{e2}]`"),
                        span,
                    ));
                }
            }
            (Ty::Complex { elem }, other) | (other, Ty::Complex { elem }) => {
                self.diagnostics.push(Diagnostic::error(
                    "E0328",
                    format!("type mismatch: expected `Complex[{elem}]`, found `{other:?}`"),
                    span,
                ));
            }
            (Ty::Quaternion { elem: e1 }, Ty::Quaternion { elem: e2 }) => {
                if e1 != e2 {
                    self.diagnostics.push(Diagnostic::error(
                        "E0328",
                        format!(
                            "quaternion type mismatch: expected `Quaternion[{e1}]`, found `Quaternion[{e2}]`"
                        ),
                        span,
                    ));
                }
            }
            (Ty::Quaternion { elem }, other) | (other, Ty::Quaternion { elem }) => {
                self.diagnostics.push(Diagnostic::error(
                    "E0328",
                    format!("type mismatch: expected `Quaternion[{elem}]`, found `{other:?}`"),
                    span,
                ));
            }
            (Ty::Slice { elem: e1 }, Ty::Slice { elem: e2 }) => {
                self.verify_assignable(e1, e2, span);
            }
            (Ty::Slice { elem }, other) => {
                self.diagnostics.push(Diagnostic::error(
                    "E0329",
                    format!("type mismatch: expected `Slice[{elem:?}]`, found `{other:?}`"),
                    span,
                ));
            }
            (Ty::BoundedVec { elem: e1, cap: c1 }, Ty::BoundedVec { elem: e2, cap: c2 }) => {
                if c1 != c2 {
                    self.diagnostics.push(Diagnostic::error(
                        "E0330",
                        format!(
                            "`BoundedVec` capacity mismatch: expected `BoundedVec[_, {c1}]`, found `BoundedVec[_, {c2}]`"
                        ),
                        span,
                    ));
                }
                self.verify_assignable(e1, e2, span);
            }
            (
                Ty::Simd {
                    elem: e1,
                    lanes: l1,
                },
                Ty::Simd {
                    elem: e2,
                    lanes: l2,
                },
            ) => {
                if e1 != e2 || l1 != l2 {
                    self.diagnostics.push(Diagnostic::error(
                        "E0332",
                        format!(
                            "SIMD vector mismatch: expected `Simd[{e1}, {l1}]`, found `Simd[{e2}, {l2}]`"
                        ),
                        span,
                    ));
                }
            }
            (Ty::Simd { elem, lanes }, other) | (other, Ty::Simd { elem, lanes }) => {
                self.diagnostics.push(Diagnostic::error(
                    "E0332",
                    format!("type mismatch: cannot mix `Simd[{elem}, {lanes}]` with `{other:?}`"),
                    span,
                ));
            }
            (
                Ty::Grid {
                    elem: e1,
                    rows: r1,
                    cols: c1,
                },
                Ty::Grid {
                    elem: e2,
                    rows: r2,
                    cols: c2,
                },
            ) => {
                if r1 != r2 || c1 != c2 {
                    self.diagnostics.push(Diagnostic::error(
                        "E0333",
                        format!(
                            "`Grid` dimension mismatch: expected `Grid[_, {r1}, {c1}]`, found `Grid[_, {r2}, {c2}]`"
                        ),
                        span,
                    ));
                }
                self.verify_assignable(e1, e2, span);
            }
            (Ty::Scalar { unit: u_exp, .. }, Ty::Scalar { unit: u_act, .. }) if u_exp != u_act => {
                self.diagnostics.push(Diagnostic::error(
                    "E0204",
                    format!(
                        "SI unit mismatch: expected `{:?}`, found `{:?}`",
                        u_exp, u_act
                    ),
                    span,
                ));
            }
            (
                Ty::Pose {
                    from: f1,
                    to: t1,
                    unit: u1,
                },
                Ty::Pose {
                    from: f2,
                    to: t2,
                    unit: u2,
                },
            ) if f1 != f2 || t1 != t2 || u1 != u2 => {
                self.diagnostics.push(Diagnostic::error(
                    "E0205",
                    format!(
                        "coordinate frame mismatch: expected `Pose[{f1} -> {t1}]`, found `Pose[{f2} -> {t2}]`"
                    ),
                    span,
                ));
            }
            (
                Ty::SpatialVec {
                    kind: k1,
                    space: s1,
                    unit: u1,
                },
                Ty::SpatialVec {
                    kind: k2,
                    space: s2,
                    unit: u2,
                },
            ) if k1 != k2 || s1 != s2 || u1 != u2 => {
                self.diagnostics.push(Diagnostic::error(
                    "E0205",
                    format!("spatial frame mismatch: expected `{k1}[{s1}]`, found `{k2}[{s2}]`"),
                    span,
                ));
            }
            (
                Ty::Tensor {
                    dtype: d1,
                    shape: s1,
                },
                Ty::Tensor {
                    dtype: d2,
                    shape: s2,
                },
            ) if d1 != d2 || s1 != s2 => {
                self.diagnostics.push(Diagnostic::error(
                    "E0211",
                    format!(
                        "tensor shape/dtype mismatch: expected `Tensor[{d1}, {:?}]`, found `Tensor[{d2}, {:?}]`",
                        s1, s2
                    ),
                    span,
                ));
            }
            (exp, Ty::Untrusted(_)) if !matches!(exp, Ty::Untrusted(_)) => {
                self.diagnostics.push(Diagnostic::error(
                    "E0403",
                    "Taint Isolation violation: cannot assign `Untrusted` value to trusted type without `.sanitize(...)` or `.sanitize_with(...)`".to_string(),
                    span,
                ));
            }
            (exp, Ty::Secret(_)) if !matches!(exp, Ty::Secret(_)) => {
                self.diagnostics.push(Diagnostic::error(
                    "E0406",
                    "Constant-Time violation: cannot assign `Secret` value to non-secret type without explicit `.declassify()`".to_string(),
                    span,
                ));
            }
            (Ty::Secret(e_in), Ty::Secret(a_in)) => {
                self.verify_assignable(e_in, a_in, span);
            }
            (
                Ty::EnumArray {
                    enum_name: e1,
                    elem: el1,
                },
                Ty::EnumArray {
                    enum_name: e2,
                    elem: el2,
                },
            ) => {
                if e1 != e2 {
                    self.diagnostics.push(Diagnostic::error(
                        "E0319",
                        format!(
                            "enum-indexed array type mismatch: expected `[{e1}]`, found `[{e2}]`"
                        ),
                        span,
                    ));
                }
                self.verify_assignable(el1, el2, span);
            }
            (Ty::Array { elem: e1, .. }, Ty::Array { elem: e2, .. }) => {
                self.verify_assignable(e1, e2, span);
            }
            (Ty::BitSet { enum_name: e1 }, Ty::BitSet { enum_name: e2 }) => {
                if e1 != e2 {
                    self.diagnostics.push(Diagnostic::error(
                        "E0320",
                        format!(
                            "enum bitset type mismatch: expected `BitSet[{e1}]`, found `BitSet[{e2}]`"
                        ),
                        span,
                    ));
                }
            }
            (Ty::BitSet { enum_name }, other) => {
                self.diagnostics.push(Diagnostic::error(
                    "E0320",
                    format!("type mismatch: expected `BitSet[{enum_name}]`, found `{other:?}`"),
                    span,
                ));
            }
            (other, Ty::BitSet { enum_name }) => {
                self.diagnostics.push(Diagnostic::error(
                    "E0320",
                    format!("type mismatch: expected `{other:?}`, found `BitSet[{enum_name}]`"),
                    span,
                ));
            }
            (Ty::Result(e_ok, e_err), Ty::Result(a_ok, a_err)) => {
                self.verify_assignable(e_ok, a_ok, span);
                self.verify_assignable(e_err, a_err, span);
            }
            (Ty::Option(e_in), Ty::Option(a_in)) => {
                self.verify_assignable(e_in, a_in, span);
            }
            (Ty::Result(_, _), Ty::Option(_)) | (Ty::Option(_), Ty::Result(_, _)) => {
                self.diagnostics.push(Diagnostic::error(
                    "E0208",
                    "type mismatch: cannot mix `Result` and `Option`".to_string(),
                    span,
                ));
            }
            (Ty::Named { name: e_name }, actual_ty) if self.distinct_types.contains_key(e_name) => {
                let same = matches!(actual_ty, Ty::Named { name: a_name } if a_name == e_name);
                if !same {
                    self.diagnostics.push(Diagnostic::error(
                        "E0207",
                        format!(
                            "nominal `distinct` type mismatch: expected `{e_name}`, found `{actual_ty:?}` (construct explicitly with `{e_name}(...)`)"
                        ),
                        span,
                    ));
                }
            }
            (expected_ty, Ty::Named { name: a_name })
                if self.distinct_types.contains_key(a_name) =>
            {
                let same = matches!(expected_ty, Ty::Named { name: e_name } if e_name == a_name);
                if !same {
                    self.diagnostics.push(Diagnostic::error(
                        "E0207",
                        format!(
                            "nominal `distinct` type mismatch: cannot implicitly convert `{a_name}` to `{expected_ty:?}` (unwrap explicitly with `.raw()`)"
                        ),
                        span,
                    ));
                }
            }
            _ => {}
        }
    }

    fn check_expr(
        &mut self,
        expr: &Expr,
        scope: &mut BTreeMap<String, VarBinding>,
        ctx: &FnCheckCtx,
    ) -> Ty {
        match expr {
            Expr::IntLit { unit, .. } => {
                let mut u = UnitMap::new();
                if let Some(u_name) = unit {
                    u.insert(u_name.clone(), 1);
                }
                Ty::Scalar {
                    base: "i64".to_string(),
                    unit: u,
                }
            }
            Expr::FloatLit { unit, .. } => {
                let mut u = UnitMap::new();
                if let Some(u_name) = unit {
                    u.insert(u_name.clone(), 1);
                }
                Ty::Scalar {
                    base: "f64".to_string(),
                    unit: u,
                }
            }
            Expr::CharLit { .. } => Ty::Scalar {
                base: "char_lit".to_string(),
                unit: UnitMap::new(),
            },
            Expr::DynamicField {
                receiver,
                field_var,
                span,
            } => {
                let _ = self.check_expr(receiver, scope, ctx);
                self.diagnostics.push(Diagnostic::error(
                    "E0322",
                    format!(
                        "dynamic field projection `.({field_var})` is only valid inside `static for {field_var} in fields_of(StructType)`"
                    ),
                    *span,
                ));
                Ty::Unknown
            }
            Expr::StringLit {
                prefix,
                value,
                span,
            } => {
                if let Some(pref) = prefix {
                    match crate::literals::validate_and_pack_literal(pref, value, *span) {
                        Ok(packed) => {
                            return Ty::Named { name: packed.kind };
                        }
                        Err(diag) => {
                            self.diagnostics.push(diag);
                        }
                    }
                }
                Ty::Named {
                    name: "Str".to_string(),
                }
            }
            Expr::BoolLit { .. } => Ty::Named {
                name: "bool".to_string(),
            },
            Expr::ArrayLit { elements, .. } => {
                let mut elem_ty = Ty::Unknown;
                for e in elements {
                    let t = self.check_expr(e, scope, ctx);
                    if matches!(elem_ty, Ty::Unknown) {
                        elem_ty = t;
                    } else {
                        self.verify_assignable(&elem_ty, &t, e.span());
                    }
                }
                Ty::Array {
                    elem: Box::new(elem_ty),
                    len: Some(elements.len()),
                }
            }
            Expr::EnumArrayLit { entries, span } => {
                let mut inferred_enum: Option<String> = None;
                for (kpath, _, _) in entries {
                    if kpath.len() == 2 && self.enums.contains_key(&kpath[0]) {
                        inferred_enum = Some(kpath[0].clone());
                        break;
                    }
                }
                if inferred_enum.is_none() {
                    if let Some((first_k, _, _)) = entries.first() {
                        if let Some(vname) = first_k.last() {
                            let matches_en: Vec<&String> = self
                                .enums
                                .iter()
                                .filter(|(_, vs)| vs.contains(vname))
                                .map(|(en, _)| en)
                                .collect();
                            if matches_en.len() == 1 {
                                inferred_enum = Some(matches_en[0].clone());
                            }
                        }
                    }
                }
                let mut elem_ty = Ty::Unknown;
                let mut seen_variants: BTreeSet<String> = BTreeSet::new();
                for (kpath, vexpr, kspan) in entries {
                    let vt = self.check_expr(vexpr, scope, ctx);
                    if matches!(elem_ty, Ty::Unknown) {
                        elem_ty = vt;
                    } else {
                        self.verify_assignable(&elem_ty, &vt, vexpr.span());
                    }
                    let vname = kpath.last().cloned().unwrap_or_default();
                    if !seen_variants.insert(vname.clone()) {
                        self.diagnostics.push(Diagnostic::error(
                            "E0319",
                            format!(
                                "duplicate enum variant `{vname}` in enum-indexed array literal"
                            ),
                            *kspan,
                        ));
                    }
                    if let Some(en) = &inferred_enum {
                        if let Some(vs) = self.enums.get(en) {
                            if !vs.contains(&vname) {
                                self.diagnostics.push(Diagnostic::error(
                                    "E0319",
                                    format!("`{vname}` is not a variant of enum `{en}`"),
                                    *kspan,
                                ));
                            }
                        }
                    }
                }
                if let Some(en) = inferred_enum {
                    if let Some(vs) = self.enums.get(&en) {
                        let missing: Vec<&str> = vs
                            .iter()
                            .filter(|v| !seen_variants.contains(v.as_str()))
                            .map(String::as_str)
                            .collect();
                        if !missing.is_empty() {
                            self.diagnostics.push(Diagnostic::error(
                                "E0319",
                                format!(
                                    "non-exhaustive enum-indexed array for `{en}`: missing variant(s) {}",
                                    missing.join(", ")
                                ),
                                *span,
                            ));
                        }
                    }
                    Ty::EnumArray {
                        enum_name: en,
                        elem: Box::new(elem_ty),
                    }
                } else {
                    self.diagnostics.push(Diagnostic::error(
                        "E0319",
                        "cannot infer enum type for enum-keyed array literal; add type `[EnumName]T` or qualify `[EnumName.Variant: ...]`",
                        *span,
                    ));
                    Ty::Unknown
                }
            }
            Expr::BitPack { segments, span } => {
                let mut total_bits: u32 = 0;
                for (vexpr, w, sspan) in segments {
                    let _ = self.check_expr(vexpr, scope, ctx);
                    if *w == 0 || *w > 64 {
                        self.diagnostics.push(Diagnostic::error(
                            "E0430",
                            format!("bitstring pack segment width `{w}` must be in `1..=64`"),
                            *sspan,
                        ));
                    }
                    total_bits = total_bits.saturating_add(*w);
                }
                if total_bits == 0 || total_bits > 64 {
                    self.diagnostics.push(Diagnostic::error(
                        "E0430",
                        format!("bitstring pack total width must be in `1..=64` bits (found {total_bits})"),
                        *span,
                    ));
                }
                Ty::Scalar {
                    base: "i64".to_string(),
                    unit: UnitMap::new(),
                }
            }
            Expr::Tuple { elements, .. } => {
                let elem_tys = elements
                    .iter()
                    .map(|el| self.check_expr(el, scope, ctx))
                    .collect();
                Ty::Tuple(elem_tys)
            }
            Expr::InferredVariant { variant, span, .. } => {
                self.diagnostics.push(Diagnostic::error(
                    "E0210",
                    format!(
                        "cannot infer enum type for shorthand `.{variant}`; add an explicit type annotation or qualify `EnumName.{variant}`"
                    ),
                    *span,
                ));
                Ty::Unknown
            }
            Expr::IndexDollar { span } => {
                self.diagnostics.push(Diagnostic::error(
                    "E0323",
                    "`$` length shorthand is only valid inside an index expression `arr[...]`",
                    *span,
                ));
                Ty::Scalar {
                    base: "i64".to_string(),
                    unit: UnitMap::new(),
                }
            }
            Expr::Path { segments, span } => {
                if segments.len() == 1 {
                    if let Some(b) = scope.get(&segments[0]) {
                        if b.is_ghost && !ctx.in_ghost {
                            self.diagnostics.push(Diagnostic::error(
                                "E0505",
                                format!(
                                    "ghost variable `{}` cannot be used in runtime code (ghost state is erased at compile time)",
                                    segments[0]
                                ),
                                *span,
                            ));
                        }
                        if b.consumed_at.is_some() {
                            self.diagnostics.push(Diagnostic::error(
                                "E0303",
                                format!("use of moved/consumed value `{}`", segments[0]),
                                *span,
                            ));
                        }
                        return b.ty.clone();
                    }
                    if segments[0] == "None" {
                        return Ty::Option(Box::new(Ty::Unknown));
                    }
                    if let Some(cty) = self.consts.get(&segments[0]) {
                        return cty.clone();
                    }
                    if let Some((std_mod, sig, _)) = crate::docgen::lookup_std_symbol(&segments[0])
                    {
                        self.diagnostics.push(
                            Diagnostic::error(
                                "E0215",
                                format!(
                                    "unresolved standard library symbol `{}` (`{sig}` is defined in `{std_mod}`)",
                                    segments[0]
                                ),
                                *span,
                            )
                            .with_help(format!(
                                "add `import {std_mod}` at the top of the file (or run `apsis repair <file.apsis> --apply`)"
                            )),
                        );
                    } else if !self.fns.contains_key(&segments[0])
                        && !self.types.contains(&segments[0])
                    {
                        self.diagnostics.push(Diagnostic::error(
                            "E0216",
                            format!("unresolved value `{}`", segments[0]),
                            *span,
                        ));
                    }
                } else if segments.len() == 2 {
                    if self.enums.contains_key(&segments[0]) {
                        return Ty::Named {
                            name: segments[0].clone(),
                        };
                    }
                    if let Some(b) = scope.get(&segments[0]) {
                        let sname_opt = match &b.ty {
                            Ty::Named { name } | Ty::Linear { name } => Some(name.clone()),
                            Ty::Complex { elem } => {
                                if matches!(segments[1].as_str(), "re" | "im") {
                                    return Ty::Scalar {
                                        base: elem.clone(),
                                        unit: UnitMap::new(),
                                    };
                                }
                                None
                            }
                            Ty::Quaternion { elem } => {
                                if matches!(segments[1].as_str(), "w" | "x" | "y" | "z") {
                                    return Ty::Scalar {
                                        base: elem.clone(),
                                        unit: UnitMap::new(),
                                    };
                                }
                                None
                            }
                            Ty::Simd { elem, lanes } => {
                                return self.check_simd_swizzle(elem, *lanes, &segments[1], *span);
                            }
                            _ => None,
                        };
                        if let Some(sname) = sname_opt {
                            if let Some(fty) = self
                                .struct_fields
                                .get(&sname)
                                .and_then(|m| m.get(&segments[1]))
                            {
                                return fty.clone();
                            }
                        }
                    }
                }
                Ty::Unknown
            }
            Expr::StructInit {
                path,
                type_args,
                fields,
                base,
                span,
            } => {
                if path.len() == 1 && (path[0] == "Complex" || path[0] == "Quaternion") {
                    let elem = type_args
                        .first()
                        .and_then(|a| match a {
                            TypeArg::Type(t) => Some(t.name.clone()),
                            _ => None,
                        })
                        .unwrap_or_else(|| "f64".to_string());
                    if !matches!(elem.as_str(), "f64" | "f32" | "i64" | "i32") {
                        self.diagnostics.push(Diagnostic::error(
                            "E0328",
                            format!(
                                "`{}[{elem}]` requires `f64`, `f32`, `i64`, or `i32`",
                                path[0]
                            ),
                            *span,
                        ));
                    }
                    let elem_ty = Ty::Scalar {
                        base: elem.clone(),
                        unit: UnitMap::new(),
                    };
                    for (_, fe) in fields {
                        let ft = self.check_expr(fe, scope, ctx);
                        self.verify_assignable(&elem_ty, &ft, fe.span());
                    }
                    return if path[0] == "Complex" {
                        Ty::Complex { elem }
                    } else {
                        Ty::Quaternion { elem }
                    };
                }
                let base_ty = base.as_deref().map(|b| self.check_expr(b, scope, ctx));
                let mut resolved_sname = path.first().cloned().unwrap_or_default();
                if resolved_sname.is_empty() {
                    if let Some(Ty::Named { name }) = &base_ty {
                        if self.struct_fields.contains_key(name) {
                            resolved_sname = name.clone();
                        }
                    }
                }
                if resolved_sname.is_empty() {
                    self.diagnostics.push(Diagnostic::error(
                        "E0209",
                        "cannot infer struct type for `.{ ... }` literal; add an explicit type annotation or struct name",
                        *span,
                    ));
                    for (_, fe) in fields {
                        let _ = self.check_expr(fe, scope, ctx);
                    }
                    return Ty::Unknown;
                }
                if let Some(bty) = &base_ty {
                    if !matches!(bty, Ty::Unknown)
                        && !matches!(bty, Ty::Named { name } if name == &resolved_sname)
                    {
                        self.diagnostics.push(Diagnostic::error(
                            "E0214",
                            format!(
                                "struct update base `..` must have type `{resolved_sname}`, found `{bty:?}`"
                            ),
                            *span,
                        ));
                    }
                }
                let expected_fields = if path.len() <= 1 {
                    self.struct_fields.get(&resolved_sname).cloned()
                } else {
                    None
                };
                for (fname, fe) in fields {
                    let fty = self.check_expr(fe, scope, ctx);
                    if let Some(ef_map) = expected_fields.as_ref() {
                        if let Some(ef) = ef_map.get(fname) {
                            self.verify_assignable(ef, &fty, fe.span());
                        } else if base.is_some() {
                            self.diagnostics.push(Diagnostic::error(
                                "E0214",
                                format!("unknown field `{fname}` in struct update of `{resolved_sname}`"),
                                fe.span(),
                            ));
                        }
                    }
                }
                if self.linear_structs.contains(&resolved_sname) {
                    Ty::Linear {
                        name: resolved_sname,
                    }
                } else {
                    Ty::Named {
                        name: resolved_sname,
                    }
                }
            }
            Expr::FieldAccess {
                receiver,
                field,
                span,
            } => {
                let rty = self.check_expr(receiver, scope, ctx);
                if field == "now" {
                    let has_real_now = matches!(&rty, Ty::Named { name } | Ty::Linear { name }
                        if self.struct_fields.get(name).is_some_and(|m| m.contains_key("now")));
                    if !has_real_now {
                        return rty;
                    }
                }
                if let Ty::Tuple(elems) = rty {
                    if let Ok(idx) = field.parse::<usize>() {
                        if let Some(et) = elems.get(idx) {
                            return et.clone();
                        }
                        self.diagnostics.push(Diagnostic::error(
                            "E0308",
                            format!(
                                "tuple index `.{idx}` out of bounds for tuple of length {}",
                                elems.len()
                            ),
                            *span,
                        ));
                    }
                    return Ty::Unknown;
                }
                if let Ty::Complex { elem } = &rty {
                    if matches!(field.as_str(), "re" | "im") {
                        return Ty::Scalar {
                            base: elem.clone(),
                            unit: UnitMap::new(),
                        };
                    }
                    self.diagnostics.push(Diagnostic::error(
                        "E0328",
                        format!(
                            "`Complex[{elem}]` has no field `.{field}` (expected `.re` or `.im`)"
                        ),
                        *span,
                    ));
                    return Ty::Unknown;
                }
                if let Ty::Quaternion { elem } = &rty {
                    if matches!(field.as_str(), "w" | "x" | "y" | "z") {
                        return Ty::Scalar {
                            base: elem.clone(),
                            unit: UnitMap::new(),
                        };
                    }
                    self.diagnostics.push(Diagnostic::error(
                        "E0328",
                        format!(
                            "`Quaternion[{elem}]` has no field `.{field}` (expected `.w`, `.x`, `.y`, or `.z`)"
                        ),
                        *span,
                    ));
                    return Ty::Unknown;
                }
                if let Ty::Simd { elem, lanes } = &rty {
                    return self.check_simd_swizzle(elem, *lanes, field, *span);
                }
                if let Ty::Named { name: sname } | Ty::Linear { name: sname } = rty {
                    if let Some(fty) = self.struct_fields.get(&sname).and_then(|m| m.get(field)) {
                        return fty.clone();
                    }
                }
                Ty::Unknown
            }
            Expr::Index {
                receiver,
                index,
                span,
            } => {
                let recv_ty = self.check_expr(receiver, scope, ctx);
                let idx_ty = self.check_expr(index, scope, ctx);
                if idx_ty.is_secret() {
                    self.diagnostics.push(Diagnostic::error(
                        "E0406",
                        "Constant-Time violation: cannot index memory with `Secret` offset (cache-timing leak)",
                        *span,
                    ));
                }
                match recv_ty {
                    Ty::EnumArray { enum_name, elem } => {
                        let ok_idx = matches!(&idx_ty, Ty::Named { name } if name == &enum_name)
                            || matches!(idx_ty, Ty::Unknown);
                        if !ok_idx {
                            self.diagnostics.push(Diagnostic::error(
                                "E0319",
                                format!(
                                    "enum-indexed array `[{enum_name}]` must be indexed by `{enum_name}`, found `{idx_ty:?}`"
                                ),
                                index.span(),
                            ));
                        }
                        *elem
                    }
                    Ty::Array { elem, .. } | Ty::Slice { elem } | Ty::BoundedVec { elem, .. } => {
                        *elem
                    }
                    Ty::Simd { elem, .. } => Ty::Scalar {
                        base: elem,
                        unit: UnitMap::new(),
                    },
                    Ty::Grid { .. } => {
                        self.diagnostics.push(Diagnostic::error(
                            "E0333",
                            "2D `Grid` indexing requires 2 indices `grid[r, c]`, found 1",
                            *span,
                        ));
                        Ty::Unknown
                    }
                    _ => Ty::Unknown,
                }
            }
            Expr::MultiIndex {
                receiver,
                indices,
                span,
            } => {
                let recv_ty = self.check_expr(receiver, scope, ctx);
                for idx in indices {
                    let it = self.check_expr(idx, scope, ctx);
                    if it.is_secret() {
                        self.diagnostics.push(Diagnostic::error(
                            "E0406",
                            "Constant-Time violation: cannot index memory with `Secret` offset (cache-timing leak)",
                            *span,
                        ));
                    }
                }
                match recv_ty {
                    Ty::Grid { elem, .. } => {
                        if indices.len() != 2 {
                            self.diagnostics.push(Diagnostic::error(
                                "E0333",
                                format!(
                                    "2D `Grid` requires 2 indices `grid[r, c]`, found {}",
                                    indices.len()
                                ),
                                *span,
                            ));
                        }
                        *elem
                    }
                    Ty::Array { elem, .. } => {
                        let mut cur = *elem;
                        for (axis, _) in indices.iter().enumerate().skip(1) {
                            match cur {
                                Ty::Array { elem: next, .. } => cur = *next,
                                other => {
                                    self.diagnostics.push(Diagnostic::error(
                                        "E0333",
                                        format!(
                                            "too many indices ({}) for array: axis {axis} has non-array type `{other:?}`",
                                            indices.len()
                                        ),
                                        *span,
                                    ));
                                    return Ty::Unknown;
                                }
                            }
                        }
                        cur
                    }
                    Ty::Tensor { dtype, shape } => {
                        if !shape.is_empty() && indices.len() != shape.len() {
                            self.diagnostics.push(Diagnostic::error(
                                "E0333",
                                format!(
                                    "`Tensor[{dtype}, {:?}]` rank mismatch: expected {} indices, found {}",
                                    shape,
                                    shape.len(),
                                    indices.len()
                                ),
                                *span,
                            ));
                        }
                        Ty::Scalar {
                            base: dtype,
                            unit: UnitMap::new(),
                        }
                    }
                    Ty::Unknown => Ty::Unknown,
                    other => {
                        self.diagnostics.push(Diagnostic::error(
                            "E0333",
                            format!(
                                "multi-dimensional indexing `[i, j]` requires `Grid[T, R, C]`, multi-dimensional array, or `Tensor`, found `{other:?}`"
                            ),
                            *span,
                        ));
                        Ty::Unknown
                    }
                }
            }
            Expr::Slice {
                receiver,
                start,
                end,
                span,
                ..
            } => {
                let recv_ty = self.check_expr(receiver, scope, ctx);
                let st = self.check_expr(start, scope, ctx);
                let et = self.check_expr(end, scope, ctx);
                if st.is_secret() || et.is_secret() {
                    self.diagnostics.push(Diagnostic::error(
                        "E0406",
                        "Constant-Time violation: cannot slice memory with `Secret` bounds",
                        *span,
                    ));
                }
                match recv_ty {
                    Ty::Array { elem, .. }
                    | Ty::EnumArray { elem, .. }
                    | Ty::Slice { elem }
                    | Ty::BoundedVec { elem, .. } => Ty::Slice { elem },
                    Ty::Unknown => Ty::Slice {
                        elem: Box::new(Ty::Unknown),
                    },
                    other => {
                        self.diagnostics.push(Diagnostic::error(
                            "E0329",
                            format!(
                                "range slicing `[lo..hi]` requires an array, enum-array, `Slice[T]`, or `BoundedVec[T, Cap]`, found `{other:?}`"
                            ),
                            *span,
                        ));
                        Ty::Unknown
                    }
                }
            }
            Expr::EmbedFile { .. } => Ty::Named {
                name: "Str".to_string(),
            },
            Expr::OrElse {
                expr,
                fallback,
                span,
            } => {
                let inner_ty = self.check_expr(expr, scope, ctx);
                let ok_ty = match inner_ty {
                    Ty::Result(ok, _) => *ok,
                    Ty::Option(some) => *some,
                    Ty::Unknown => Ty::Unknown,
                    other => {
                        self.diagnostics.push(Diagnostic::error(
                            "E0208",
                            format!(
                                "`or {{ ... }}` requires `Result[T, E]` or `Option[T]`, found `{other:?}`"
                            ),
                            *span,
                        ));
                        Ty::Unknown
                    }
                };
                let mut fb_scope = scope.clone();
                if let Some((last, prefix)) = fallback.split_last() {
                    self.check_stmts(prefix, &mut fb_scope, ctx);
                    match last {
                        Stmt::Expr {
                            expr: fb_expr,
                            span: fb_span,
                        } => {
                            let fb_ty = self.check_expr(fb_expr, &mut fb_scope, ctx);
                            self.verify_assignable(&ok_ty, &fb_ty, *fb_span);
                        }
                        other => {
                            self.check_stmts(std::slice::from_ref(other), &mut fb_scope, ctx);
                        }
                    }
                }
                ok_ty
            }
            Expr::Try { inner, span } => {
                let inner_ty = self.check_expr(inner, scope, ctx);
                match inner_ty {
                    Ty::Result(ok, err) => {
                        match &ctx.expected_ret {
                            Ty::Result(_, fn_err) => {
                                self.verify_assignable(fn_err, &err, *span);
                            }
                            Ty::Unknown => {}
                            _ => {
                                self.diagnostics.push(Diagnostic::error(
                                    "E0208",
                                    format!(
                                        "`?` operator on `Result` requires enclosing function `{}` to return `Result[_, E]`",
                                        ctx.fn_name
                                    ),
                                    *span,
                                ));
                            }
                        }
                        *ok
                    }
                    Ty::Option(some) => {
                        if !matches!(ctx.expected_ret, Ty::Option(_) | Ty::Unknown) {
                            self.diagnostics.push(Diagnostic::error(
                                "E0208",
                                format!(
                                    "`?` operator on `Option` requires enclosing function `{}` to return `Option[_]`",
                                    ctx.fn_name
                                ),
                                *span,
                            ));
                        }
                        *some
                    }
                    Ty::Unknown => Ty::Unknown,
                    other => {
                        self.diagnostics.push(Diagnostic::error(
                            "E0208",
                            format!(
                                "`?` operator requires `Result[T, E]` or `Option[T]`, found `{other:?}`"
                            ),
                            *span,
                        ));
                        Ty::Unknown
                    }
                }
            }
            Expr::UnaryNeg { inner, span } => {
                let it = self.check_expr(inner, scope, ctx);
                if matches!(&it, Ty::Scalar { base, .. } if base == "char") {
                    self.diagnostics.push(Diagnostic::error(
                        "E0326",
                        "cannot negate Unicode `char` value",
                        *span,
                    ));
                }
                it
            }
            Expr::UnaryNot { inner, .. } => {
                let it = self.check_expr(inner, scope, ctx);
                let b = Ty::Named {
                    name: "bool".to_string(),
                };
                if it.is_secret() {
                    Ty::Secret(Box::new(b))
                } else {
                    b
                }
            }
            Expr::IfExpr {
                cond,
                then_expr,
                else_expr,
                span,
            } => {
                let cond_ty = self.check_expr(cond, scope, ctx);
                if cond_ty.is_secret() {
                    self.diagnostics.push(Diagnostic::error(
                        "E0406",
                        "Constant-Time violation: cannot branch on `Secret` condition in `if` expression (control-flow timing leak)",
                        *span,
                    ));
                }
                let lt = self.check_expr(then_expr, scope, ctx);
                let rt = self.check_expr(else_expr, scope, ctx);
                if matches!(lt, Ty::Never) {
                    return rt;
                }
                if matches!(rt, Ty::Never) {
                    return lt;
                }
                self.verify_assignable(&lt, &rt, *span);
                lt
            }
            Expr::MatchExpr {
                scrutinee,
                arms,
                span,
            } => {
                let scrut_ty = self.check_expr(scrutinee, scope, ctx);
                if scrut_ty.is_secret() {
                    self.diagnostics.push(Diagnostic::error(
                        "E0406",
                        "Constant-Time violation: cannot `match` on `Secret` value (control-flow timing leak)",
                        *span,
                    ));
                }
                let mut has_wildcard = false;
                let mut covered: BTreeSet<String> = BTreeSet::new();
                let mut inferred_enum: Option<String> = match &scrut_ty {
                    Ty::Named { name } if self.enums.contains_key(name) => Some(name.clone()),
                    _ => None,
                };
                for arm in arms {
                    let mut stack = vec![&arm.pattern];
                    while let Some(pat) = stack.pop() {
                        match pat {
                            Pattern::Wildcard(_) | Pattern::Ident(_, _) => {
                                if arm.guard.is_none() {
                                    has_wildcard = true;
                                }
                            }
                            Pattern::Variant { path, .. } => {
                                if arm.guard.is_none() {
                                    if let Some(last) = path.last() {
                                        covered.insert(last.clone());
                                    }
                                }
                                if inferred_enum.is_none()
                                    && path.len() >= 2
                                    && self.enums.contains_key(&path[0])
                                {
                                    inferred_enum = Some(path[0].clone());
                                }
                            }
                            Pattern::Or(alts, _) => {
                                for a in alts {
                                    stack.push(a);
                                }
                            }
                            Pattern::IntLit(_, _)
                            | Pattern::Range { .. }
                            | Pattern::BitString { .. } => {}
                        }
                    }
                }
                if !has_wildcard {
                    match &scrut_ty {
                        Ty::Result(_, _) => {
                            if !covered.contains("Ok") || !covered.contains("Err") {
                                self.diagnostics.push(Diagnostic::error(
                                    "E0310",
                                    "non-exhaustive `match` expression on `Result`: must cover both `Ok` and `Err` (or `_`)",
                                    *span,
                                ));
                            }
                        }
                        Ty::Option(_) => {
                            if !covered.contains("Some") || !covered.contains("None") {
                                self.diagnostics.push(Diagnostic::error(
                                    "E0310",
                                    "non-exhaustive `match` expression on `Option`: must cover both `Some` and `None` (or `_`)",
                                    *span,
                                ));
                            }
                        }
                        _ => {
                            if let Some(enum_name) = inferred_enum {
                                if let Some(all_variants) = self.enums.get(&enum_name) {
                                    let missing: Vec<&str> = all_variants
                                        .iter()
                                        .filter(|v| !covered.contains(v.as_str()))
                                        .map(String::as_str)
                                        .collect();
                                    if !missing.is_empty() {
                                        self.diagnostics.push(Diagnostic::error(
                                            "E0310",
                                            format!(
                                                "non-exhaustive `match` expression on enum `{enum_name}`: missing variant(s) {}",
                                                missing
                                                    .iter()
                                                    .map(|v| format!("`{enum_name}.{v}`"))
                                                    .collect::<Vec<_>>()
                                                    .join(", ")
                                            ),
                                            *span,
                                        ));
                                    }
                                }
                            }
                        }
                    }
                }
                let mut result_ty = Ty::Unknown;
                for arm in arms {
                    let mut arm_scope = scope.clone();
                    if let Pattern::Variant { path, bindings, .. } = &arm.pattern {
                        let tag = path.last().map(String::as_str).unwrap_or("");
                        let payload_ty = match (&scrut_ty, tag) {
                            (Ty::Result(ok_ty, _), "Ok") => ok_ty.as_ref().clone(),
                            (Ty::Result(_, err_ty), "Err") => err_ty.as_ref().clone(),
                            (Ty::Option(inner), "Some") => inner.as_ref().clone(),
                            _ => Ty::Unknown,
                        };
                        for b in bindings {
                            arm_scope.insert(
                                b.clone(),
                                VarBinding {
                                    ty: payload_ty.clone(),
                                    is_mutable: false,
                                    is_ghost: ctx.in_ghost,
                                    owned_linear: false,
                                    consumed_at: None,
                                    decl_span: arm.span,
                                },
                            );
                        }
                    } else if let Pattern::BitString {
                        segments,
                        span: pspan,
                    } = &arm.pattern
                    {
                        self.verify_bitpat_segments(segments, *pspan, &mut arm_scope, ctx.in_ghost);
                    } else if let Pattern::Ident(b, pspan) = &arm.pattern {
                        arm_scope.insert(
                            b.clone(),
                            VarBinding {
                                ty: scrut_ty.clone(),
                                is_mutable: false,
                                is_ghost: ctx.in_ghost,
                                owned_linear: false,
                                consumed_at: None,
                                decl_span: *pspan,
                            },
                        );
                    }
                    if let Some(guard) = &arm.guard {
                        let gty = self.check_expr(guard, &mut arm_scope, ctx);
                        if gty.is_secret() {
                            self.diagnostics.push(Diagnostic::error(
                                "E0406",
                                "Constant-Time violation: cannot branch on `Secret` `match` guard (control-flow timing leak)",
                                guard.span(),
                            ));
                        }
                        self.verify_assignable(
                            &Ty::Named {
                                name: "bool".to_string(),
                            },
                            &gty,
                            guard.span(),
                        );
                    }
                    if let Some((last, init_stmts)) = arm.body.split_last() {
                        self.check_stmts(init_stmts, &mut arm_scope, ctx);
                        let arm_ty = match last {
                            Stmt::Expr { expr, .. } => self.check_expr(expr, &mut arm_scope, ctx),
                            _ => {
                                self.check_stmts(std::slice::from_ref(last), &mut arm_scope, ctx);
                                Ty::Unknown
                            }
                        };
                        if matches!(result_ty, Ty::Unknown | Ty::Never) {
                            result_ty = arm_ty;
                        } else if !matches!(arm_ty, Ty::Unknown | Ty::Never) {
                            self.verify_assignable(&result_ty, &arm_ty, arm.span);
                        }
                    }
                }
                result_ty
            }
            Expr::Handle {
                expr,
                arms,
                handler,
                ..
            } => {
                let mut handled_ctx = ctx.clone();
                if !arms.is_empty() {
                    // Discharge ONLY the effects explicitly handled by `arms`.
                    for arm in arms {
                        handled_ctx.caller_effects.insert(arm.effect.clone());
                    }
                } else {
                    // Legacy `handle expr with HandlerExpr` discharges replayable effects.
                    for eff in ["Sensor", "Infer", "Clock", "Net", "IO"] {
                        handled_ctx.caller_effects.insert(eff.to_string());
                    }
                }
                let res = self.check_expr(expr, scope, &handled_ctx);
                for arm in arms {
                    let mut arm_scope = scope.clone();
                    for v in arm_scope.values_mut() {
                        v.owned_linear = false;
                    }
                    let op_name = arm.op.as_deref().unwrap_or(match arm.effect.as_str() {
                        "Sensor" => "sensor_read_f64",
                        "Clock" => "clock_now_us",
                        "Infer" => "infer_f64",
                        "IO" => "print_i64",
                        _ => "",
                    });
                    let param_tys: Vec<Ty> = if let Some(sig) = self.fns.get(op_name) {
                        sig.params.iter().map(|(_, t)| t.clone()).collect()
                    } else {
                        match op_name {
                            "sensor_read_f64" | "infer_f64" | "print_f64" => vec![Ty::Scalar {
                                base: "f64".to_string(),
                                unit: BTreeMap::new(),
                            }],
                            "print_i64" => vec![Ty::Scalar {
                                base: "i64".to_string(),
                                unit: BTreeMap::new(),
                            }],
                            _ => Vec::new(),
                        }
                    };
                    for (idx, pname) in arm.params.iter().enumerate() {
                        let pty = param_tys.get(idx).cloned().unwrap_or(Ty::Unknown);
                        arm_scope.insert(
                            pname.clone(),
                            VarBinding {
                                ty: pty,
                                is_mutable: false,
                                is_ghost: ctx.in_ghost,
                                owned_linear: false,
                                consumed_at: None,
                                decl_span: arm.span,
                            },
                        );
                    }
                    self.check_expr(&arm.body, &mut arm_scope, ctx);
                }
                if let Some(h) = handler {
                    self.check_expr(h, scope, ctx);
                }
                res
            }
            Expr::Block { stmts, .. } => {
                let mut inner = scope.clone();
                if let Some((Stmt::Expr { expr: tail, .. }, prefix)) = stmts.split_last() {
                    self.check_stmts(prefix, &mut inner, ctx);
                    return self.check_expr(tail, &mut inner, ctx);
                }
                self.check_stmts(stmts, &mut inner, ctx);
                Ty::UnitVoid
            }
            Expr::Closure { params, body, span } => {
                let mut child_scope = scope.clone();
                for param in params {
                    child_scope.insert(
                        param.clone(),
                        VarBinding {
                            ty: Ty::Unknown,
                            is_mutable: false,
                            is_ghost: ctx.in_ghost,
                            owned_linear: false,
                            consumed_at: None,
                            decl_span: *span,
                        },
                    );
                }
                for v in child_scope.values_mut() {
                    v.owned_linear = false;
                }
                self.check_expr(body, &mut child_scope, ctx)
            }
            Expr::MethodCall {
                receiver,
                method,
                args,
                span,
            } => {
                // A namespace such as mmio or db is not a standalone value.
                let recv_ty = match receiver.as_ref() {
                    Expr::Path { segments, .. }
                        if segments.len() == 1
                            && !scope.contains_key(&segments[0])
                            && !self.consts.contains_key(&segments[0])
                            && matches!(segments[0].as_str(), "mmio" | "db") =>
                    {
                        Ty::Unknown
                    }
                    _ => self.check_expr(receiver, scope, ctx),
                };

                let mut arg_tys = Vec::new();
                for a in args {
                    arg_tys.push((a.span, self.check_call_arg(a, scope, ctx)));
                }

                if let Ty::Claim(inner) = recv_ty {
                    if method == "verify_or" {
                        return *inner;
                    }
                    if method == "verify" {
                        return Ty::Result(
                            inner,
                            Box::new(Ty::Named {
                                name: "VerifyError".to_string(),
                            }),
                        );
                    }
                } else if let Ty::Untrusted(inner) = recv_ty {
                    if matches!(method.as_str(), "sanitize" | "verify_or") {
                        return *inner;
                    }
                    if method == "sanitize_with" && args.len() == 1 {
                        if let Expr::Path { segments, .. } = &args[0].expr {
                            if segments.len() == 1 {
                                if let Some(sig) = self.fns.get(&segments[0]) {
                                    if !sig.effects.is_empty() {
                                        self.diagnostics.push(Diagnostic::error(
                                            "E0404",
                                            format!(
                                                "sanitizer `{}` must be pure (found effects {:?})",
                                                segments[0], sig.effects
                                            ),
                                            args[0].span,
                                        ));
                                    }
                                    return sig.ret.clone();
                                }
                            }
                        }
                        return *inner;
                    }
                } else if let Ty::Secret(inner) = recv_ty {
                    if method == "declassify" && args.is_empty() {
                        return *inner;
                    }
                } else if let Ty::Result(ok, err) = recv_ty {
                    match method.as_str() {
                        "is_ok" | "is_err" if args.is_empty() => {
                            return Ty::Named {
                                name: "bool".to_string(),
                            };
                        }
                        "unwrap_or" if arg_tys.len() == 1 => {
                            self.verify_assignable(&ok, &arg_tys[0].1, arg_tys[0].0);
                            return *ok;
                        }
                        "unwrap_err_or" if arg_tys.len() == 1 => {
                            self.verify_assignable(&err, &arg_tys[0].1, arg_tys[0].0);
                            return *err;
                        }
                        _ => {}
                    }
                } else if let Ty::Option(inner) = recv_ty {
                    match method.as_str() {
                        "is_some" | "is_none" if args.is_empty() => {
                            return Ty::Named {
                                name: "bool".to_string(),
                            };
                        }
                        "unwrap_or" if arg_tys.len() == 1 => {
                            self.verify_assignable(&inner, &arg_tys[0].1, arg_tys[0].0);
                            return *inner;
                        }
                        _ => {}
                    }
                } else if let Ty::Scalar { base, .. } = &recv_ty {
                    if matches!(base.as_str(), "char" | "char_lit") && args.is_empty() {
                        match method.as_str() {
                            "is_ascii_digit"
                            | "is_ascii_alpha"
                            | "is_whitespace"
                            | "is_ascii_alphanumeric" => {
                                return Ty::Named {
                                    name: "bool".to_string(),
                                };
                            }
                            "to_ascii_upper" | "to_ascii_lower" => {
                                return Ty::Scalar {
                                    base: "char".to_string(),
                                    unit: UnitMap::new(),
                                };
                            }
                            "to_u32" => {
                                return Ty::Scalar {
                                    base: "u32".to_string(),
                                    unit: UnitMap::new(),
                                };
                            }
                            _ => {}
                        }
                    }
                } else if let Ty::Fixed { bits, frac, unit } = &recv_ty {
                    if args.is_empty() {
                        match method.as_str() {
                            "raw" | "to_i64" | "frac_bits" => {
                                return Ty::Scalar {
                                    base: "i64".to_string(),
                                    unit: UnitMap::new(),
                                };
                            }
                            "abs" => {
                                return Ty::Fixed {
                                    bits: *bits,
                                    frac: *frac,
                                    unit: unit.clone(),
                                };
                            }
                            _ => {}
                        }
                    }
                } else if let Ty::Complex { elem } = &recv_ty {
                    match method.as_str() {
                        "conj" if args.is_empty() => {
                            return Ty::Complex { elem: elem.clone() };
                        }
                        "norm_sq" if args.is_empty() => {
                            return Ty::Scalar {
                                base: elem.clone(),
                                unit: UnitMap::new(),
                            };
                        }
                        _ => {}
                    }
                } else if let Ty::Quaternion { elem } = &recv_ty {
                    match method.as_str() {
                        "conj" if args.is_empty() => {
                            return Ty::Quaternion { elem: elem.clone() };
                        }
                        "norm_sq" if args.is_empty() => {
                            return Ty::Scalar {
                                base: elem.clone(),
                                unit: UnitMap::new(),
                            };
                        }
                        "rotate_vec3" if arg_tys.len() == 3 => {
                            let st = Ty::Scalar {
                                base: elem.clone(),
                                unit: UnitMap::new(),
                            };
                            for (asp, aty) in &arg_tys {
                                self.verify_assignable(&st, aty, *asp);
                            }
                            return Ty::Tuple(vec![st.clone(), st.clone(), st]);
                        }
                        _ => {}
                    }
                } else if let Ty::Array { elem, .. } | Ty::EnumArray { elem, .. } = &recv_ty {
                    match method.as_str() {
                        "at" if arg_tys.len() == 1 => {
                            if arg_tys[0].1.is_secret() {
                                self.diagnostics.push(Diagnostic::error(
                                    "E0406",
                                    "Constant-Time violation: cannot index memory with `Secret` offset (cache-timing leak)",
                                    arg_tys[0].0,
                                ));
                            }
                            return (**elem).clone();
                        }
                        "len" if args.is_empty() => {
                            return Ty::Scalar {
                                base: "i64".to_string(),
                                unit: UnitMap::new(),
                            };
                        }
                        "is_empty" if args.is_empty() => {
                            return Ty::Named {
                                name: "bool".to_string(),
                            };
                        }
                        _ => {}
                    }
                } else if let Ty::Slice { elem } = &recv_ty {
                    if method == "at" && arg_tys.len() == 1 {
                        if arg_tys[0].1.is_secret() {
                            self.diagnostics.push(Diagnostic::error(
                                "E0406",
                                "Constant-Time violation: cannot index memory with `Secret` offset (cache-timing leak)",
                                arg_tys[0].0,
                            ));
                        }
                        return (**elem).clone();
                    }
                    if args.is_empty() {
                        match method.as_str() {
                            "len" => {
                                return Ty::Scalar {
                                    base: "i64".to_string(),
                                    unit: UnitMap::new(),
                                };
                            }
                            "is_empty" => {
                                return Ty::Named {
                                    name: "bool".to_string(),
                                };
                            }
                            _ => {}
                        }
                    }
                } else if let Ty::BoundedVec { elem, .. } = &recv_ty {
                    if method == "at" && arg_tys.len() == 1 {
                        if arg_tys[0].1.is_secret() {
                            self.diagnostics.push(Diagnostic::error(
                                "E0406",
                                "Constant-Time violation: cannot index memory with `Secret` offset (cache-timing leak)",
                                arg_tys[0].0,
                            ));
                        }
                        return (**elem).clone();
                    }
                    let check_mut = |this: &mut Self| {
                        if let Expr::Path { segments, .. } = receiver.as_ref() {
                            if segments.len() == 1 {
                                if let Some(b) = scope.get(&segments[0]) {
                                    if !b.is_mutable {
                                        this.diagnostics.push(Diagnostic::error(
                                            "E0305",
                                            format!(
                                                "cannot mutate immutable `BoundedVec` `{}` via `.{method}(...)`; declare with `mut {}`",
                                                segments[0], segments[0]
                                            ),
                                            *span,
                                        ));
                                    }
                                }
                            }
                        }
                    };
                    match method.as_str() {
                        "push" if arg_tys.len() == 1 => {
                            check_mut(self);
                            self.verify_assignable(elem, &arg_tys[0].1, arg_tys[0].0);
                            return Ty::UnitVoid;
                        }
                        "pop" if args.is_empty() => {
                            check_mut(self);
                            return (**elem).clone();
                        }
                        "clear" if args.is_empty() => {
                            check_mut(self);
                            return Ty::UnitVoid;
                        }
                        "len" | "capacity" if args.is_empty() => {
                            return Ty::Scalar {
                                base: "i64".to_string(),
                                unit: UnitMap::new(),
                            };
                        }
                        "is_empty" | "is_full" if args.is_empty() => {
                            return Ty::Named {
                                name: "bool".to_string(),
                            };
                        }
                        _ => {}
                    }
                } else if let Ty::Simd { elem, lanes } = &recv_ty {
                    match method.as_str() {
                        "reduce_add" | "reduce_mul" | "reduce_min" | "reduce_max"
                            if args.is_empty() =>
                        {
                            return Ty::Scalar {
                                base: elem.clone(),
                                unit: UnitMap::new(),
                            };
                        }
                        "dot" if arg_tys.len() == 1 => {
                            self.verify_assignable(&recv_ty, &arg_tys[0].1, arg_tys[0].0);
                            return Ty::Scalar {
                                base: elem.clone(),
                                unit: UnitMap::new(),
                            };
                        }
                        "min" | "max" if arg_tys.len() == 1 => {
                            self.verify_assignable(&recv_ty, &arg_tys[0].1, arg_tys[0].0);
                            return Ty::Simd {
                                elem: elem.clone(),
                                lanes: *lanes,
                            };
                        }
                        _ => {}
                    }
                } else if let Ty::Grid { elem, .. } = &recv_ty {
                    if method == "at" && arg_tys.len() == 2 {
                        if arg_tys[0].1.is_secret() || arg_tys[1].1.is_secret() {
                            self.diagnostics.push(Diagnostic::error(
                                "E0406",
                                "Constant-Time violation: cannot index memory with `Secret` offset (cache-timing leak)",
                                *span,
                            ));
                        }
                        return (**elem).clone();
                    }
                    if args.is_empty() && matches!(method.as_str(), "rows" | "cols" | "len") {
                        return Ty::Scalar {
                            base: "i64".to_string(),
                            unit: UnitMap::new(),
                        };
                    }
                } else if let Ty::Named { name } | Ty::Linear { name } = &recv_ty {
                    if method == "raw" && args.is_empty() {
                        if let Some(underlying) = self.distinct_types.get(name) {
                            return underlying.clone();
                        }
                    }
                    if let Some(sig) = self
                        .impl_methods
                        .get(&(name.clone(), method.clone()))
                        .cloned()
                    {
                        self.call_graph
                            .entry(ctx.fn_name.clone())
                            .or_default()
                            .insert(method.clone());
                        for (idx, ((aspan, aty), _)) in arg_tys.iter().zip(args.iter()).enumerate()
                        {
                            if let Some((_, pty)) = sig.params.get(idx + 1) {
                                self.verify_assignable(pty, aty, *aspan);
                            }
                        }
                        for eff in &sig.effects {
                            if !ctx.caller_effects.contains(eff) {
                                self.diagnostics.push(Diagnostic::error(
                                    "E0401",
                                    format!(
                                        "calling `{name}.{method}` requires `with !{eff}` capability on enclosing function `{}`",
                                        ctx.fn_name
                                    ),
                                    *span,
                                ));
                            }
                        }
                        if sig
                            .params
                            .first()
                            .is_some_and(|(mode, _)| *mode == ParamMode::Inout)
                        {
                            if let Expr::Path { segments, .. } = receiver.as_ref() {
                                if segments.len() == 1 {
                                    if let Some(b) = scope.get(&segments[0]) {
                                        if !b.is_mutable {
                                            self.diagnostics.push(Diagnostic::error(
                                                "E0305",
                                                format!(
                                                    "cannot call `inout` method `{name}.{method}` on immutable binding `{}`",
                                                    segments[0]
                                                ),
                                                *span,
                                            ));
                                        }
                                    }
                                }
                            }
                        }
                        for (idx, (aspan, aty)) in arg_tys.iter().enumerate() {
                            if let Some((_, pty)) = sig.params.get(idx + 1) {
                                self.verify_assignable(pty, aty, *aspan);
                            }
                        }
                        return sig.ret;
                    }
                }
                // D / Nim Uniform Function Call Syntax (UFCS): `x.fn_name(a, b)` -> `fn_name(x, a, b)`
                if self.fns.contains_key(method)
                    || matches!(
                        method.as_str(),
                        "freeze"
                            | "println"
                            | "print"
                            | "bswap16"
                            | "bswap32"
                            | "bswap64"
                            | "arena_push"
                            | "arena_get"
                            | "arena_set"
                            | "arena_len"
                            | "arena_reset"
                    )
                {
                    let first_mode = self
                        .fns
                        .get(method)
                        .and_then(|s| s.params.first().map(|(m, _)| *m))
                        .map(|m| match m {
                            ParamMode::Inout => ArgMode::Inout,
                            ParamMode::Take => ArgMode::Take,
                            ParamMode::Let | ParamMode::Mut => ArgMode::Let,
                        })
                        .unwrap_or_else(|| {
                            if matches!(method.as_str(), "arena_push" | "arena_set" | "arena_reset")
                            {
                                ArgMode::Inout
                            } else {
                                ArgMode::Let
                            }
                        });
                    if first_mode == ArgMode::Inout {
                        if let Expr::Path { segments, .. } = receiver.as_ref() {
                            if segments.len() == 1 {
                                if let Some(b) = scope.get(&segments[0]) {
                                    if !b.is_mutable {
                                        self.diagnostics.push(Diagnostic::error(
                                            "E0305",
                                            format!(
                                                "cannot call `inout` UFCS function `{method}` on immutable binding `{}`",
                                                segments[0]
                                            ),
                                            *span,
                                        ));
                                    }
                                }
                            }
                        }
                    }
                    let mut ufcs_args = Vec::with_capacity(args.len() + 1);
                    ufcs_args.push(CallArg {
                        label: None,
                        mode: first_mode,
                        expr: (**receiver).clone(),
                        span: receiver.span(),
                    });
                    ufcs_args.extend(args.clone());
                    let ufcs_call = Expr::Call {
                        callee: Box::new(Expr::Path {
                            segments: vec![method.clone()],
                            span: *span,
                        }),
                        type_args: Vec::new(),
                        args: ufcs_args,
                        span: *span,
                    };
                    return self.check_expr(&ufcs_call, scope, ctx);
                }
                Ty::Unknown
            }
            Expr::Call {
                callee,
                type_args,
                args,
                span,
            } => {
                let mut inout_places: Vec<PlacePath> = Vec::new();
                for a in args {
                    if a.mode == ArgMode::Inout {
                        if let Some(place) = extract_place_path(&a.expr) {
                            if let Some(prev) = inout_places
                                .iter()
                                .find(|p| place_paths_may_overlap(p, &place))
                            {
                                self.diagnostics.push(Diagnostic::error(
                                    "E0304",
                                    format!(
                                        "overlapping `inout` access to `{}` and `{}` violates Mutable Value Semantics exclusivity",
                                        prev.display, place.display
                                    ),
                                    a.span,
                                ));
                            } else {
                                inout_places.push(place);
                            }
                        }
                    }
                }

                let callee_name = match callee.as_ref() {
                    Expr::Path { segments, .. } => segments.join("."),
                    _ => String::new(),
                };

                if matches!(
                    callee_name.as_str(),
                    "is_at" | "specs.IsAt" | "specs.is_at" | "specs_is_at"
                ) && args.len() == 3
                {
                    let seq_ty = self.check_call_arg(&args[0], scope, ctx);
                    let _ = self.check_call_arg(&args[1], scope, ctx);
                    let elem_ty = self.check_call_arg(&args[2], scope, ctx);
                    if let Ty::Array { elem, .. }
                    | Ty::EnumArray { elem, .. }
                    | Ty::Slice { elem }
                    | Ty::BoundedVec { elem, .. } = &seq_ty
                    {
                        self.verify_assignable(elem, &elem_ty, args[2].span);
                    }
                    return Ty::Named {
                        name: "bool".to_string(),
                    };
                }

                if callee_name == "length" && args.len() == 1 {
                    let _ = self.check_call_arg(&args[0], scope, ctx);
                    return Ty::Scalar {
                        base: "i64".to_string(),
                        unit: UnitMap::new(),
                    };
                }

                if callee_name == "ghost_assert" {
                    let mut gctx = ctx.clone();
                    gctx.in_ghost = true;
                    for a in args {
                        let _ = self.check_call_arg(a, scope, &gctx);
                    }
                    return Ty::UnitVoid;
                }

                if callee_name == "unreachable" && args.is_empty() {
                    return Ty::Never;
                }

                if callee_name == "char_from_u32" && args.len() == 1 {
                    let _ = self.check_call_arg(&args[0], scope, ctx);
                    return Ty::Scalar {
                        base: "char".to_string(),
                        unit: UnitMap::new(),
                    };
                }

                if callee_name == "field_count" {
                    if args.len() == 1 {
                        if let Expr::Path { segments, .. } = &args[0].expr {
                            if segments.len() == 1 && self.struct_fields.contains_key(&segments[0])
                            {
                                return Ty::Scalar {
                                    base: "i64".to_string(),
                                    unit: UnitMap::new(),
                                };
                            }
                        }
                    }
                    self.diagnostics.push(Diagnostic::error(
                        "E0322",
                        "`field_count(T)` requires a declared struct type `T`",
                        *span,
                    ));
                    return Ty::Unknown;
                }

                if matches!(callee_name.as_str(), "Fixed" | "fixed_from_raw") && args.len() == 1 {
                    let _ = self.check_call_arg(&args[0], scope, ctx);
                    let te = TypeExpr {
                        is_linear: false,
                        is_dyn: false,
                        name: "Fixed".to_string(),
                        args: type_args.clone(),
                        refinement: None,
                        span: *span,
                    };
                    return self.lower_type(&te);
                }

                if callee_name == "Complex" && args.len() == 2 {
                    let a0 = self.check_call_arg(&args[0], scope, ctx);
                    let a1 = self.check_call_arg(&args[1], scope, ctx);
                    let elem = type_args
                        .first()
                        .and_then(|a| match a {
                            TypeArg::Type(t) => Some(t.name.clone()),
                            _ => None,
                        })
                        .unwrap_or_else(|| match &a0 {
                            Ty::Scalar { base, .. } if matches!(base.as_str(), "f64" | "f32") => {
                                base.clone()
                            }
                            _ => "i64".to_string(),
                        });
                    if !matches!(elem.as_str(), "f64" | "f32" | "i64" | "i32") {
                        self.diagnostics.push(Diagnostic::error(
                            "E0328",
                            format!("`Complex[{elem}]` requires `f64`, `f32`, `i64`, or `i32`"),
                            *span,
                        ));
                        return Ty::Unknown;
                    }
                    let ety = Ty::Scalar {
                        base: elem.clone(),
                        unit: UnitMap::new(),
                    };
                    self.verify_assignable(&ety, &a0, args[0].span);
                    self.verify_assignable(&ety, &a1, args[1].span);
                    return Ty::Complex { elem };
                }

                if callee_name == "Quaternion.identity" && args.is_empty() {
                    let elem = type_args
                        .first()
                        .and_then(|a| match a {
                            TypeArg::Type(t) => Some(t.name.clone()),
                            _ => None,
                        })
                        .unwrap_or_else(|| "f64".to_string());
                    return Ty::Quaternion { elem };
                }

                if callee_name == "Quaternion" && args.len() == 4 {
                    let mut atys = Vec::with_capacity(4);
                    for a in args {
                        atys.push((a.span, self.check_call_arg(a, scope, ctx)));
                    }
                    let elem = type_args
                        .first()
                        .and_then(|a| match a {
                            TypeArg::Type(t) => Some(t.name.clone()),
                            _ => None,
                        })
                        .unwrap_or_else(|| match &atys[0].1 {
                            Ty::Scalar { base, .. } if matches!(base.as_str(), "f64" | "f32") => {
                                base.clone()
                            }
                            _ => "i64".to_string(),
                        });
                    if !matches!(elem.as_str(), "f64" | "f32" | "i64" | "i32") {
                        self.diagnostics.push(Diagnostic::error(
                            "E0328",
                            format!("`Quaternion[{elem}]` requires `f64`, `f32`, `i64`, or `i32`"),
                            *span,
                        ));
                        return Ty::Unknown;
                    }
                    let ety = Ty::Scalar {
                        base: elem.clone(),
                        unit: UnitMap::new(),
                    };
                    for (asp, aty) in &atys {
                        self.verify_assignable(&ety, aty, *asp);
                    }
                    return Ty::Quaternion { elem };
                }

                if callee_name == "BoundedVec" && args.len() <= 1 {
                    let te = TypeExpr {
                        is_linear: false,
                        is_dyn: false,
                        name: "BoundedVec".to_string(),
                        args: type_args.clone(),
                        refinement: None,
                        span: *span,
                    };
                    let bty = self.lower_type(&te);
                    if let (Some(init_arg), Ty::BoundedVec { elem, cap }) = (args.first(), &bty) {
                        let ity = self.check_call_arg(init_arg, scope, ctx);
                        if let Ty::Array {
                            elem: act_el,
                            len: Some(alen),
                        } = &ity
                        {
                            self.verify_assignable(elem, act_el, init_arg.span);
                            if alen > cap {
                                self.diagnostics.push(Diagnostic::error(
                                    "E0522",
                                    format!(
                                        "`BoundedVec[_, {cap}]` initializer has {alen} elements, exceeding static capacity {cap}"
                                    ),
                                    init_arg.span,
                                ));
                            }
                        } else {
                            self.diagnostics.push(Diagnostic::error(
                                "E0330",
                                "`BoundedVec[T, Cap](...)` initializer must be empty or an array literal `[...]`",
                                init_arg.span,
                            ));
                        }
                    }
                    return bty;
                }

                if matches!(callee_name.as_str(), "Fin" | "Fin.of_mod") && args.len() == 1 {
                    let _ = self.check_call_arg(&args[0], scope, ctx);
                    let te = TypeExpr {
                        is_linear: false,
                        is_dyn: false,
                        name: "Fin".to_string(),
                        args: type_args.clone(),
                        refinement: None,
                        span: *span,
                    };
                    return self.lower_type(&te);
                }

                if callee_name == "Simd.splat" && args.len() == 1 {
                    let aty = self.check_call_arg(&args[0], scope, ctx);
                    let te = TypeExpr {
                        is_linear: false,
                        is_dyn: false,
                        name: "Simd".to_string(),
                        args: type_args.clone(),
                        refinement: None,
                        span: *span,
                    };
                    let sty = self.lower_type(&te);
                    if let Ty::Simd { elem, .. } = &sty {
                        self.verify_assignable(
                            &Ty::Scalar {
                                base: elem.clone(),
                                unit: UnitMap::new(),
                            },
                            &aty,
                            args[0].span,
                        );
                    }
                    return sty;
                }

                if callee_name == "Simd" {
                    let te = TypeExpr {
                        is_linear: false,
                        is_dyn: false,
                        name: "Simd".to_string(),
                        args: type_args.clone(),
                        refinement: None,
                        span: *span,
                    };
                    let sty = self.lower_type(&te);
                    if let Ty::Simd { elem, lanes } = &sty {
                        if args.len() != *lanes {
                            self.diagnostics.push(Diagnostic::error(
                                "E0332",
                                format!(
                                    "`Simd[{elem}, {lanes}](...)` constructor requires {lanes} arguments, found {}",
                                    args.len()
                                ),
                                *span,
                            ));
                        }
                        let ety = Ty::Scalar {
                            base: elem.clone(),
                            unit: UnitMap::new(),
                        };
                        for a in args {
                            let at = self.check_call_arg(a, scope, ctx);
                            self.verify_assignable(&ety, &at, a.span);
                        }
                    }
                    return sty;
                }

                if callee_name == "simd_select" && args.len() == 3 {
                    let cty = self.check_call_arg(&args[0], scope, ctx);
                    let aty = self.check_call_arg(&args[1], scope, ctx);
                    let bty = self.check_call_arg(&args[2], scope, ctx);
                    self.verify_assignable(
                        &Ty::Named {
                            name: "bool".to_string(),
                        },
                        &cty,
                        args[0].span,
                    );
                    self.verify_assignable(&aty, &bty, args[2].span);
                    return aty;
                }

                if matches!(callee_name.as_str(), "Grid" | "Matrix") && args.len() == 1 {
                    let te = TypeExpr {
                        is_linear: false,
                        is_dyn: false,
                        name: callee_name.clone(),
                        args: type_args.clone(),
                        refinement: None,
                        span: *span,
                    };
                    let gty = self.lower_type(&te);
                    let aty = self.check_call_arg(&args[0], scope, ctx);
                    if let Ty::Grid { elem, rows, cols } = &gty {
                        if let Ty::Array {
                            elem: act_el,
                            len: Some(alen),
                        } = &aty
                        {
                            self.verify_assignable(elem, act_el, args[0].span);
                            let expected = rows * cols;
                            if *alen != expected {
                                self.diagnostics.push(Diagnostic::error(
                                    "E0333",
                                    format!(
                                        "`{callee_name}[_, {rows}, {cols}]` array initializer requires {expected} element(s), found {alen}"
                                    ),
                                    args[0].span,
                                ));
                            }
                        } else {
                            self.verify_assignable(elem, &aty, args[0].span);
                        }
                    }
                    return gty;
                }

                if callee_name == "clamp_i64" && args.len() == 3 {
                    let t0 = self.check_call_arg(&args[0], scope, ctx);
                    let t1 = self.check_call_arg(&args[1], scope, ctx);
                    let t2 = self.check_call_arg(&args[2], scope, ctx);
                    let i64_ty = Ty::Scalar {
                        base: "i64".to_string(),
                        unit: UnitMap::new(),
                    };
                    self.verify_assignable(&i64_ty, &t0, args[0].span);
                    self.verify_assignable(&i64_ty, &t1, args[1].span);
                    self.verify_assignable(&i64_ty, &t2, args[2].span);
                    return i64_ty;
                }
                if callee_name == "clamp_f64" && args.len() == 3 {
                    let t0 = self.check_call_arg(&args[0], scope, ctx);
                    let t1 = self.check_call_arg(&args[1], scope, ctx);
                    let t2 = self.check_call_arg(&args[2], scope, ctx);
                    let f64_ty = Ty::Scalar {
                        base: "f64".to_string(),
                        unit: UnitMap::new(),
                    };
                    self.verify_assignable(&f64_ty, &t0, args[0].span);
                    self.verify_assignable(&f64_ty, &t1, args[1].span);
                    self.verify_assignable(&f64_ty, &t2, args[2].span);
                    return f64_ty;
                }

                if callee_name == "proof_hole" && args.is_empty() {
                    return Ty::UnitVoid;
                }

                // Typed expression hole (`todo()`, `todo("goal")`, `?goal`, `???`) -> `[E0523]`
                if callee_name == "todo" && args.len() <= 1 {
                    let hole_label = args
                        .first()
                        .and_then(|a| match &a.expr {
                            Expr::StringLit { value, .. } => Some(value.as_str()),
                            _ => None,
                        })
                        .unwrap_or("?");
                    let target_ty = ctx.expected_expr_ty.as_ref().unwrap_or(&ctx.expected_ret);
                    let target_str = ctx
                        .expected_expr_ty
                        .as_ref()
                        .map(format_ty_for_agent)
                        .unwrap_or_else(|| {
                            format!(
                                "(inferred; `{}` returns `{}`)",
                                ctx.fn_name,
                                format_ty_for_agent(&ctx.expected_ret)
                            )
                        });
                    let mut matching_locals = Vec::new();
                    let mut other_locals = Vec::new();
                    for (vname, vb) in scope.iter() {
                        if vname.starts_with("__") || vb.consumed_at.is_some() {
                            continue;
                        }
                        let vty_str = format_ty_for_agent(&vb.ty);
                        let entry = format!("{vname}: {vty_str}");
                        if !matches!(target_ty, Ty::Unknown | Ty::UnitVoid) && &vb.ty == target_ty {
                            matching_locals.push(vname.clone());
                            other_locals.insert(0, format!("*{entry}"));
                        } else {
                            other_locals.push(entry);
                        }
                    }
                    let locals_str = if other_locals.is_empty() {
                        "(none)".to_string()
                    } else {
                        other_locals.join(", ")
                    };
                    let eff_str = if ctx.is_total {
                        "@total (pure)".to_string()
                    } else if ctx.caller_effects.is_empty() {
                        "pure".to_string()
                    } else {
                        format!(
                            "with !{}",
                            ctx.caller_effects
                                .iter()
                                .cloned()
                                .collect::<Vec<_>>()
                                .join(", !")
                        )
                    };
                    let goal_part = ctx
                        .ensures_summary
                        .as_deref()
                        .map(|g| format!(" | ensures: {g}"))
                        .unwrap_or_default();
                    let candidate_help = if !matching_locals.is_empty() {
                        format!(
                            "replace hole with an expression of type `{}` (type-matching locals in scope: `{}`)",
                            format_ty_for_agent(target_ty),
                            matching_locals.join("`, `")
                        )
                    } else {
                        format!(
                            "replace hole with an expression of type `{}`",
                            format_ty_for_agent(target_ty)
                        )
                    };
                    self.diagnostics.push(
                        Diagnostic::error(
                            "E0523",
                            format!(
                                "typed hole `{hole_label}` in `{}` — expected: {target_str} | locals: {{{locals_str}}} | effects: {eff_str}{goal_part}",
                                ctx.fn_name
                            ),
                            *span,
                        )
                        .with_help(candidate_help),
                    );
                    return ctx.expected_expr_ty.clone().unwrap_or(Ty::Unknown);
                }

                if callee_name == "freeze" && args.len() == 1 {
                    return self.check_call_arg(&args[0], scope, ctx);
                }

                if let Some(enum_name) = callee_name.strip_prefix("__bitset_lit.") {
                    for a in args {
                        let aty = self.check_call_arg(a, scope, ctx);
                        let ok = matches!(&aty, Ty::Named { name } if name == enum_name)
                            || matches!(aty, Ty::Unknown);
                        if !ok {
                            self.diagnostics.push(Diagnostic::error(
                                "E0320",
                                format!(
                                    "`BitSet[{enum_name}]` literal element must have enum type `{enum_name}`, found `{aty:?}`"
                                ),
                                a.span,
                            ));
                        }
                    }
                    return Ty::BitSet {
                        enum_name: enum_name.to_string(),
                    };
                }

                if callee_name == "__dim_len" && args.len() == 2 {
                    let _ = self.check_call_arg(&args[0], scope, ctx);
                    let _ = self.check_call_arg(&args[1], scope, ctx);
                    return Ty::Scalar {
                        base: "i64".to_string(),
                        unit: UnitMap::new(),
                    };
                }

                if callee_name == "__index_len" && args.len() == 1 {
                    let aty = self.check_call_arg(&args[0], scope, ctx);
                    let ok = matches!(
                        &aty,
                        Ty::Array { .. }
                            | Ty::EnumArray { .. }
                            | Ty::Slice { .. }
                            | Ty::BoundedVec { .. }
                            | Ty::Simd { .. }
                            | Ty::Grid { .. }
                            | Ty::Tensor { .. }
                            | Ty::Unknown
                    ) || matches!(&aty, Ty::Named { name } if name == "Str")
                        || matches!(
                            &aty,
                            Ty::Linear { name }
                                if matches!(name.as_str(), "Arena" | "Place" | "SecretBuf")
                        );
                    if !ok {
                        self.diagnostics.push(Diagnostic::error(
                            "E0323",
                            format!(
                                "`$` length shorthand inside `[...]` requires an array, enum-array, tensor, string, or region (`~Arena`/`~Place`), found `{aty:?}`"
                            ),
                            *span,
                        ));
                    }
                    return Ty::Scalar {
                        base: "i64".to_string(),
                        unit: UnitMap::new(),
                    };
                }

                if matches!(callee_name.as_str(), "low" | "high") {
                    if type_args.len() == 1 && args.is_empty() {
                        if let TypeArg::Type(te) = &type_args[0] {
                            let lty = self.lower_type(te);
                            if matches!(lty, Ty::Fin { .. } | Ty::Scalar { .. } | Ty::Named { .. })
                            {
                                return lty;
                            }
                        }
                    }
                    if args.len() != 1 {
                        self.diagnostics.push(Diagnostic::error(
                            "E0321",
                            format!(
                                "`{callee_name}(...)` requires 1 argument (a unit `enum`, `Fin[N]`, refinement alias, bounded integer type, or fixed/enum array)"
                            ),
                            *span,
                        ));
                        return Ty::Unknown;
                    }
                    if let Expr::Index {
                        receiver: irecv,
                        index: iidx,
                        ..
                    } = &args[0].expr
                    {
                        if matches!(
                            irecv.as_ref(),
                            Expr::Path { segments, .. } if segments.len() == 1 && segments[0] == "Fin" && !scope.contains_key("Fin")
                        ) {
                            if let Some(n) = eval_static_const_i64(iidx, &self.const_ints) {
                                if n >= 1 {
                                    return Ty::Fin { bound: n as usize };
                                }
                            }
                            self.diagnostics.push(Diagnostic::error(
                                "E0331",
                                format!(
                                    "`{callee_name}(Fin[N])` requires a positive compile-time integer bound `N >= 1`"
                                ),
                                *span,
                            ));
                            return Ty::Unknown;
                        }
                    }
                    if let Expr::Path { segments, .. } = &args[0].expr {
                        if segments.len() == 1
                            && !scope.contains_key(&segments[0])
                            && !self.consts.contains_key(&segments[0])
                        {
                            let tname = &segments[0];
                            if self.enums.contains_key(tname) {
                                if self.payload_enums.contains(tname)
                                    || self.enums.get(tname).is_none_or(|v| v.is_empty())
                                {
                                    self.diagnostics.push(Diagnostic::error(
                                        "E0321",
                                        format!(
                                            "`{callee_name}({tname})` requires a non-empty unit `enum` without payload variants"
                                        ),
                                        *span,
                                    ));
                                    return Ty::Unknown;
                                }
                                return Ty::Named {
                                    name: tname.clone(),
                                };
                            }
                            if let Some(aliased) = self.type_aliases.get(tname).cloned() {
                                if self.refinement_aliases.contains(tname) {
                                    return aliased;
                                }
                                if let Ty::Scalar { base, unit } = &aliased {
                                    if unit.is_empty() && is_bounded_int_type_name(base) {
                                        return aliased;
                                    }
                                }
                                self.diagnostics.push(Diagnostic::error(
                                    "E0321",
                                    format!(
                                        "`{callee_name}({tname})` requires a refinement subtype alias (`in lo..=hi`), unit `enum`, or bounded integer type"
                                    ),
                                    *span,
                                ));
                                return Ty::Unknown;
                            }
                            if tname == "char" {
                                return Ty::Scalar {
                                    base: "char".to_string(),
                                    unit: UnitMap::new(),
                                };
                            }
                            if is_bounded_int_type_name(tname) {
                                return Ty::Scalar {
                                    base: tname.clone(),
                                    unit: UnitMap::new(),
                                };
                            }
                            self.diagnostics.push(Diagnostic::error(
                                "E0321",
                                format!(
                                    "`{callee_name}({tname})` requires a declared unit `enum`, refinement subtype alias, bounded integer type, or fixed/enum array"
                                ),
                                *span,
                            ));
                            return Ty::Unknown;
                        }
                    }
                    let aty = self.check_call_arg(&args[0], scope, ctx);
                    return match aty {
                        Ty::Array { len: Some(n), .. } => {
                            if n == 0 {
                                self.diagnostics.push(Diagnostic::error(
                                    "E0321",
                                    format!(
                                        "`{callee_name}(...)` cannot be applied to an empty array"
                                    ),
                                    *span,
                                ));
                                Ty::Unknown
                            } else {
                                Ty::Scalar {
                                    base: "i64".to_string(),
                                    unit: UnitMap::new(),
                                }
                            }
                        }
                        Ty::EnumArray { enum_name, .. } => Ty::Named { name: enum_name },
                        Ty::Unknown => Ty::Unknown,
                        other => {
                            self.diagnostics.push(Diagnostic::error(
                                "E0321",
                                format!(
                                    "`{callee_name}(...)` requires a unit `enum`, refinement alias, bounded integer type, or fixed/enum array, found `{other:?}`"
                                ),
                                *span,
                            ));
                            Ty::Unknown
                        }
                    };
                }

                if callee_name == "ord" {
                    if !type_args.is_empty()
                        && args.is_empty()
                        && matches!(&callee.as_ref(), Expr::Path { segments, .. } if segments.len() == 1 && segments[0] == "Fin")
                    {
                        let te = TypeExpr {
                            is_linear: false,
                            is_dyn: false,
                            name: "Fin".to_string(),
                            args: type_args.clone(),
                            refinement: None,
                            span: *span,
                        };
                        return self.lower_type(&te);
                    }
                    if args.len() != 1 {
                        self.diagnostics.push(Diagnostic::error(
                            "E0321",
                            "`ord(...)` requires 1 ordinal argument",
                            *span,
                        ));
                        return Ty::Unknown;
                    }
                    let aty = self.check_call_arg(&args[0], scope, ctx);
                    let ok = match &aty {
                        Ty::Named { name } => {
                            name == "bool"
                                || (self.enums.contains_key(name)
                                    && !self.payload_enums.contains(name))
                        }
                        Ty::Scalar { base, unit } => {
                            unit.is_empty()
                                && (is_int_scalar_base(base)
                                    || matches!(base.as_str(), "char" | "char_lit"))
                        }
                        Ty::Fin { .. } => true,
                        Ty::Unknown => true,
                        _ => false,
                    };
                    if !ok {
                        self.diagnostics.push(Diagnostic::error(
                            "E0321",
                            format!(
                                "`ord(...)` requires an ordinal value (unit `enum`, `bool`, or dimensionless integer), found `{aty:?}`"
                            ),
                            *span,
                        ));
                    }
                    return Ty::Scalar {
                        base: "i64".to_string(),
                        unit: UnitMap::new(),
                    };
                }

                if matches!(callee_name.as_str(), "succ" | "pred") {
                    if !type_args.is_empty()
                        && args.is_empty()
                        && matches!(&callee.as_ref(), Expr::Path { segments, .. } if segments.len() == 1 && segments[0] == "Fin")
                    {
                        let te = TypeExpr {
                            is_linear: false,
                            is_dyn: false,
                            name: "Fin".to_string(),
                            args: type_args.clone(),
                            refinement: None,
                            span: *span,
                        };
                        return self.lower_type(&te);
                    }
                    if args.len() != 1 {
                        self.diagnostics.push(Diagnostic::error(
                            "E0321",
                            format!("`{callee_name}(...)` requires 1 ordinal argument"),
                            *span,
                        ));
                        return Ty::Unknown;
                    }
                    let aty = self.check_call_arg(&args[0], scope, ctx);
                    return match aty {
                        Ty::Named { name }
                            if self.enums.contains_key(&name)
                                && !self.payload_enums.contains(&name) =>
                        {
                            Ty::Named { name }
                        }
                        Ty::Scalar { base, unit }
                            if unit.is_empty()
                                && (is_int_scalar_base(&base)
                                    || matches!(base.as_str(), "char" | "char_lit")) =>
                        {
                            Ty::Scalar {
                                base: if base == "char_lit" {
                                    "char".to_string()
                                } else {
                                    base
                                },
                                unit,
                            }
                        }
                        Ty::Fin { bound } => Ty::Fin { bound },
                        Ty::Unknown => Ty::Unknown,
                        other => {
                            self.diagnostics.push(Diagnostic::error(
                                "E0321",
                                format!(
                                    "`{callee_name}(...)` requires a unit `enum` or dimensionless integer ordinal value, found `{other:?}`"
                                ),
                                *span,
                            ));
                            Ty::Unknown
                        }
                    };
                }

                if matches!(callee_name.as_str(), "__range_excl" | "__range_incl")
                    && args.len() == 2
                {
                    let _ = self.check_call_arg(&args[0], scope, ctx);
                    let _ = self.check_call_arg(&args[1], scope, ctx);
                    return Ty::Array {
                        elem: Box::new(Ty::Scalar {
                            base: "i64".to_string(),
                            unit: UnitMap::new(),
                        }),
                        len: None,
                    };
                }

                if matches!(callee_name.as_str(), "bswap16" | "bswap32" | "bswap64")
                    && args.len() == 1
                {
                    let _ = self.check_call_arg(&args[0], scope, ctx);
                    return Ty::Scalar {
                        base: "i64".to_string(),
                        unit: UnitMap::new(),
                    };
                }

                if callee_name == "with_ancilla" {
                    if !ctx.caller_effects.contains("QPU") {
                        self.diagnostics.push(Diagnostic::error(
                            "E0401",
                            format!(
                                "function `{}` invokes `with_ancilla` requiring `!QPU` without declaring it in `with !...`",
                                ctx.fn_name
                            ),
                            *span,
                        ));
                    }
                    if args.len() == 1 {
                        if let Expr::Closure { params, body, .. } = &args[0].expr {
                            let mut inner_scope = scope.clone();
                            for p in params {
                                inner_scope.insert(
                                    p.clone(),
                                    VarBinding {
                                        ty: Ty::Linear {
                                            name: "Qubit".to_string(),
                                        },
                                        is_mutable: true,
                                        is_ghost: false,
                                        owned_linear: false,
                                        consumed_at: None,
                                        decl_span: *span,
                                    },
                                );
                            }
                            let _ = self.check_expr(body, &mut inner_scope, ctx);
                            return Ty::UnitVoid;
                        }
                    }
                    for a in args {
                        let _ = self.check_call_arg(a, scope, ctx);
                    }
                    return Ty::UnitVoid;
                }

                if matches!(callee_name.as_str(), "forall" | "exists") && args.len() == 3 {
                    let lo_ty = self.check_call_arg(&args[0], scope, ctx);
                    let hi_ty = self.check_call_arg(&args[1], scope, ctx);
                    let i64_ty = Ty::Scalar {
                        base: "i64".to_string(),
                        unit: BTreeMap::new(),
                    };
                    self.verify_assignable(&i64_ty, &lo_ty, args[0].span);
                    self.verify_assignable(&i64_ty, &hi_ty, args[1].span);
                    if let Expr::Closure { params, body, .. } = &args[2].expr {
                        let mut inner_scope = scope.clone();
                        for p in params {
                            inner_scope.insert(
                                p.clone(),
                                VarBinding {
                                    ty: i64_ty.clone(),
                                    is_mutable: false,
                                    is_ghost: ctx.in_ghost,
                                    owned_linear: false,
                                    consumed_at: None,
                                    decl_span: args[2].span,
                                },
                            );
                        }
                        let body_ty = self.check_expr(body, &mut inner_scope, ctx);
                        self.verify_assignable(
                            &Ty::Named {
                                name: "bool".to_string(),
                            },
                            &body_ty,
                            args[2].span,
                        );
                    } else {
                        self.diagnostics.push(Diagnostic::error(
                            "E0312",
                            format!(
                                "`{callee_name}(lo, hi, |i| pred)` expects a single-parameter boolean closure as its third argument"
                            ),
                            args[2].span,
                        ));
                    }
                    return Ty::Named {
                        name: "bool".to_string(),
                    };
                }

                let mut arg_tys = Vec::new();
                for a in args {
                    arg_tys.push((a.span, self.check_call_arg(a, scope, ctx)));
                }

                if !callee_name.is_empty() {
                    self.call_graph
                        .entry(ctx.fn_name.clone())
                        .or_default()
                        .insert(callee_name.clone());
                }

                if ctx.has_zero_heap
                    && matches!(callee_name.as_str(), "Vec.new" | "Map.new" | "heap.alloc")
                {
                    self.diagnostics.push(Diagnostic::error(
                        "E0413",
                        format!(
                            "`@envelope(max_heap: 0_B)` function `{}` cannot invoke heap-allocating `{callee_name}`",
                            ctx.fn_name
                        ),
                        *span,
                    ));
                }

                // Built-in `infer[T](...)` returns `Claim[T]`
                if callee_name == "infer" || callee_name == "infer_f64" {
                    if ctx.envelope.max_tokens == Some(0) {
                        self.diagnostics.push(Diagnostic::error(
                            "E0414",
                            format!(
                                "token envelope exceeded: `@envelope(max_tokens: 0)` function `{}` cannot invoke `{callee_name}`",
                                ctx.fn_name
                            ),
                            *span,
                        ));
                    }
                    if callee_name == "infer" {
                        if let Some(TypeArg::Type(t)) = type_args.first() {
                            return Ty::Claim(Box::new(self.lower_type(t)));
                        }
                    }
                }
                // Built-in `claim(x)` -> `Claim[T]` and `untrusted(x)` -> `Untrusted[T]`
                if callee_name == "claim" && arg_tys.len() == 1 {
                    return Ty::Claim(Box::new(arg_tys[0].1.clone()));
                }
                if callee_name == "old" && arg_tys.len() == 1 {
                    return arg_tys[0].1.clone();
                }
                if matches!(callee_name.as_str(), "assert" | "assume" | "loop_invariant")
                    && arg_tys.len() == 1
                {
                    self.verify_assignable(
                        &Ty::Named {
                            name: "bool".to_string(),
                        },
                        &arg_tys[0].1,
                        arg_tys[0].0,
                    );
                    return Ty::UnitVoid;
                }
                if callee_name == "loop_variant" && arg_tys.len() == 1 {
                    return Ty::UnitVoid;
                }
                if callee_name == "tx_begin" {
                    return Ty::Linear {
                        name: "Tx".to_string(),
                    };
                }
                if matches!(callee_name.as_str(), "tx_commit" | "tx_rollback") {
                    return Ty::Scalar {
                        base: "i64".to_string(),
                        unit: UnitMap::new(),
                    };
                }
                if callee_name == "untrusted" && arg_tys.len() == 1 {
                    return Ty::Untrusted(Box::new(arg_tys[0].1.clone()));
                }
                if callee_name == "secret" && arg_tys.len() == 1 {
                    return Ty::Secret(Box::new(arg_tys[0].1.clone()));
                }
                if matches!(
                    callee_name.as_str(),
                    "print_i64" | "print_f64" | "print_str" | "print" | "println"
                ) {
                    for (aspan, aty) in &arg_tys {
                        if aty.is_secret() {
                            self.diagnostics.push(Diagnostic::error(
                                "E0406",
                                format!(
                                    "Constant-Time violation: cannot leak `Secret` value to `{callee_name}` without explicit `.declassify()`"
                                ),
                                *aspan,
                            ));
                        }
                    }
                }
                // Deterministic linear region arenas (`~Arena`)
                match callee_name.as_str() {
                    "arena_new" if arg_tys.len() == 1 => {
                        if let (Some(limit), Expr::IntLit { value, .. }) =
                            (ctx.envelope.max_stack_bytes, &args[0].expr)
                        {
                            let bytes = (2 + (*value).max(0)) * 8;
                            if bytes > limit {
                                self.diagnostics.push(Diagnostic::error(
                                    "E0414",
                                    format!(
                                        "stack envelope exceeded: `arena_new({value})` needs {bytes} B > `@envelope(max_stack: {limit}_B)` on `{}`",
                                        ctx.fn_name
                                    ),
                                    *span,
                                ));
                            }
                        }
                        return Ty::Linear {
                            name: "Arena".to_string(),
                        };
                    }
                    // Native `!FS` file I/O & process CLI args (capability-gated, blocked by @no_ambient_effects / @enclave / freestanding)
                    "job_io"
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
                    | "cli_arg_arena_u8" => {
                        if callee_name == "job_io" {
                            let valid = arg_tys.len() == 5 && args[2].mode == ArgMode::Inout &&
                                arg_tys.iter().enumerate().all(|(i,(_,ty))| match i {
                                    0 | 1 => matches!(ty, Ty::Named { name } if name=="Str"),
                                    2 => matches!(ty, Ty::Linear { name } if name=="Arena"),
                                    _ => matches!(ty, Ty::Scalar {base,unit} if is_int_scalar_base(base) && unit.is_empty()),
                                });
                            if !valid {
                                self.diagnostics.push(Diagnostic::error(
                                    "E0304",
                                    "job_io expects two strings, an inout arena and two integers",
                                    *span,
                                ));
                            }
                        }
                        if !ctx.caller_effects.contains("FS") {
                            self.diagnostics.push(Diagnostic::error(
                                "E0401",
                                format!(
                                    "calling `{callee_name}` requires `with !FS` capability on enclosing function `{}`",
                                    ctx.fn_name
                                ),
                                *span,
                            ));
                        }
                        for (aspan, aty) in &arg_tys {
                            if aty.is_epistemically_unverified() {
                                self.diagnostics.push(Diagnostic::error(
                                    "E0403",
                                    format!(
                                        "Epistemic Gate violation: unverified `Claim`/`Untrusted` value cannot reach `!FS` sink `{callee_name}`"
                                    ),
                                    *aspan,
                                ));
                            }
                        }
                        return Ty::Scalar {
                            base: "i64".to_string(),
                            unit: BTreeMap::new(),
                        };
                    }
                    "str_eq" | "str_starts_with" | "str_contains" if arg_tys.len() == 2 => {
                        return Ty::Named {
                            name: "bool".to_string(),
                        };
                    }
                    "str_parse_i64" if arg_tys.len() == 1 => {
                        return Ty::Scalar {
                            base: "i64".to_string(),
                            unit: BTreeMap::new(),
                        };
                    }
                    "arena_push" | "arena_get" | "arena_len" | "arena_cap" | "len" | "str_len"
                    | "str_byte_at" => {
                        if callee_name == "arena_get"
                            && arg_tys.len() >= 2
                            && arg_tys[1].1.is_secret()
                        {
                            self.diagnostics.push(Diagnostic::error(
                                "E0406",
                                "Constant-Time violation: cannot index `~Arena` with `Secret` offset (cache-timing leak)",
                                arg_tys[1].0,
                            ));
                        }
                        return Ty::Scalar {
                            base: "i64".to_string(),
                            unit: BTreeMap::new(),
                        };
                    }
                    "arena_set" | "arena_reset" | "arena_free" => {
                        if callee_name == "arena_set"
                            && arg_tys.len() >= 2
                            && arg_tys[1].1.is_secret()
                        {
                            self.diagnostics.push(Diagnostic::error(
                                "E0406",
                                "Constant-Time violation: cannot index `~Arena` with `Secret` offset (cache-timing leak)",
                                arg_tys[1].0,
                            ));
                        }
                        return Ty::UnitVoid;
                    }
                    // Linear hardware-tier `~Place` DMA regions (SRAM / DRAM)
                    "place_sram" | "place_dram" if arg_tys.len() == 1 => {
                        return Ty::Linear {
                            name: "Place".to_string(),
                        };
                    }
                    "place_push" | "place_get" | "place_len" | "place_cap" | "place_dma_copy" => {
                        if callee_name == "place_get"
                            && arg_tys.len() >= 2
                            && arg_tys[1].1.is_secret()
                        {
                            self.diagnostics.push(Diagnostic::error(
                                "E0406",
                                "Constant-Time violation: cannot index `~Place` with `Secret` offset (cache-timing leak)",
                                arg_tys[1].0,
                            ));
                        }
                        return Ty::Scalar {
                            base: "i64".to_string(),
                            unit: BTreeMap::new(),
                        };
                    }
                    "place_set" | "place_reset" | "place_free" => {
                        if callee_name == "place_set"
                            && arg_tys.len() >= 2
                            && arg_tys[1].1.is_secret()
                        {
                            self.diagnostics.push(Diagnostic::error(
                                "E0406",
                                "Constant-Time violation: cannot index `~Place` with `Secret` offset (cache-timing leak)",
                                arg_tys[1].0,
                            ));
                        }
                        return Ty::UnitVoid;
                    }
                    // Linear zeroize-on-consume PQC secret buffer (`~SecretBuf`)
                    "secret_buf_new" if arg_tys.len() == 1 => {
                        return Ty::Linear {
                            name: "SecretBuf".to_string(),
                        };
                    }
                    "secret_buf_push" | "secret_buf_len" => {
                        return Ty::Scalar {
                            base: "i64".to_string(),
                            unit: BTreeMap::new(),
                        };
                    }
                    "secret_buf_get" if arg_tys.len() == 2 => {
                        if arg_tys[1].1.is_secret() {
                            self.diagnostics.push(Diagnostic::error(
                                "E0406",
                                "Constant-Time violation: cannot index `~SecretBuf` with `Secret` offset (cache-timing leak)",
                                arg_tys[1].0,
                            ));
                        }
                        return Ty::Secret(Box::new(Ty::Scalar {
                            base: "i64".to_string(),
                            unit: BTreeMap::new(),
                        }));
                    }
                    "secret_buf_zeroize" if arg_tys.len() == 1 => {
                        return Ty::UnitVoid;
                    }
                    // Structured concurrency (`~Task`) & ownership-transfer channels (`~Chan`)
                    "task_spawn" if !args.is_empty() => {
                        if let Expr::Path { segments, .. } = &args[0].expr {
                            if segments.len() == 1 {
                                if let Some(sig) = self.fns.get(&segments[0]) {
                                    let unsafe_eff = sig.effects.iter().any(|e| {
                                        matches!(e.as_str(), "Actuator" | "MMIO" | "Unsafe")
                                    });
                                    if unsafe_eff {
                                        self.diagnostics.push(Diagnostic::error(
                                            "E0405",
                                            format!(
                                                "cannot spawn `{}` with non-thread-safe effects {:?}",
                                                segments[0], sig.effects
                                            ),
                                            args[0].span,
                                        ));
                                    }
                                }
                            }
                        }
                        return Ty::Linear {
                            name: "Task".to_string(),
                        };
                    }
                    "task_join" if arg_tys.len() == 1 => {
                        return Ty::Scalar {
                            base: "i64".to_string(),
                            unit: BTreeMap::new(),
                        };
                    }
                    "task_cancel" if arg_tys.len() == 1 => {
                        return Ty::UnitVoid;
                    }
                    "task_yield" if args.is_empty() => {
                        return Ty::UnitVoid;
                    }
                    "task_race" if args.len() == 4 => {
                        for &arg_idx in &[0usize, 2usize] {
                            if let Expr::Path { segments, .. } = &args[arg_idx].expr {
                                if segments.len() == 1 {
                                    if let Some(sig) = self.fns.get(&segments[0]) {
                                        let unsafe_eff = sig.effects.iter().any(|e| {
                                            matches!(e.as_str(), "Actuator" | "MMIO" | "Unsafe")
                                        });
                                        if unsafe_eff {
                                            self.diagnostics.push(Diagnostic::error(
                                                "E0405",
                                                format!(
                                                    "cannot race `{}` with non-thread-safe effects {:?}",
                                                    segments[0], sig.effects
                                                ),
                                                args[arg_idx].span,
                                            ));
                                        }
                                    }
                                }
                            }
                        }
                        return Ty::Scalar {
                            base: "i64".to_string(),
                            unit: BTreeMap::new(),
                        };
                    }
                    "task_par_sum" if args.len() == 3 => {
                        if let Expr::Path { segments, .. } = &args[0].expr {
                            if segments.len() == 1 {
                                if let Some(sig) = self.fns.get(&segments[0]) {
                                    if !sig.effects.is_empty() {
                                        self.diagnostics.push(Diagnostic::error(
                                            "E0405",
                                            format!(
                                                "`task_par_sum` worker `{}` must be pure (found effects {:?})",
                                                segments[0], sig.effects
                                            ),
                                            args[0].span,
                                        ));
                                    }
                                }
                            }
                        }
                        return Ty::Scalar {
                            base: "i64".to_string(),
                            unit: BTreeMap::new(),
                        };
                    }
                    "chan_new" if args.is_empty() => {
                        return Ty::Linear {
                            name: "Chan".to_string(),
                        };
                    }
                    "chan_bounded" if arg_tys.len() == 1 => {
                        return Ty::Linear {
                            name: "Chan".to_string(),
                        };
                    }
                    "chan_try_send" if arg_tys.len() == 2 => {
                        return Ty::Named {
                            name: "bool".to_string(),
                        };
                    }
                    "chan_recv" | "chan_len" if arg_tys.len() == 1 => {
                        return Ty::Scalar {
                            base: "i64".to_string(),
                            unit: BTreeMap::new(),
                        };
                    }
                    "chan_select2" if arg_tys.len() == 2 => {
                        return Ty::Scalar {
                            base: "i64".to_string(),
                            unit: BTreeMap::new(),
                        };
                    }
                    "chan_send" | "chan_close" => {
                        return Ty::UnitVoid;
                    }
                    // Linear Differential Privacy conservation (`~PrivacyBudget`)
                    "dp_budget_new" if arg_tys.len() == 1 => {
                        return Ty::Linear {
                            name: "PrivacyBudget".to_string(),
                        };
                    }
                    "dp_try_spend" if arg_tys.len() == 2 => {
                        return Ty::Named {
                            name: "bool".to_string(),
                        };
                    }
                    "dp_remaining" if arg_tys.len() == 1 => {
                        return Ty::Scalar {
                            base: "i64".to_string(),
                            unit: BTreeMap::new(),
                        };
                    }
                    "dp_close" if arg_tys.len() == 1 => {
                        return Ty::UnitVoid;
                    }
                    // Academic AURA: linear principal authorization tokens (`~Grant`)
                    "grant_issue" if arg_tys.len() == 1 => {
                        return Ty::Linear {
                            name: "Grant".to_string(),
                        };
                    }
                    "grant_consume" if arg_tys.len() == 1 => {
                        return Ty::Scalar {
                            base: "i64".to_string(),
                            unit: BTreeMap::new(),
                        };
                    }
                    "consume_linear" if arg_tys.len() == 1 => {
                        if args[0].mode != ArgMode::Take {
                            self.diagnostics.push(Diagnostic::error(
                                "E0303",
                                "`consume_linear(...)` requires ownership transfer via `take` (`consume_linear(take x)`)",
                                args[0].span,
                            ));
                        }
                        let ok_linear_struct = match &arg_tys[0].1 {
                            Ty::Linear { name } if self.linear_structs.contains(name) => self
                                .struct_fields
                                .get(name)
                                .is_none_or(|fields| fields.values().all(|ft| !ft.is_linear())),
                            Ty::Unknown => true,
                            _ => false,
                        };
                        if !ok_linear_struct {
                            self.diagnostics.push(Diagnostic::error(
                                "E0302",
                                format!(
                                    "`consume_linear` can only retire a user-defined `linear type` struct with non-linear fields (found `{:?}`)",
                                    arg_tys[0].1
                                ),
                                *span,
                            ));
                        }
                        return Ty::UnitVoid;
                    }
                    // Linear token/latency conservation (`~Budget`)
                    "budget_new" if arg_tys.len() == 1 => {
                        return Ty::Linear {
                            name: "Budget".to_string(),
                        };
                    }
                    "budget_try_spend" if arg_tys.len() == 2 => {
                        return Ty::Named {
                            name: "bool".to_string(),
                        };
                    }
                    "budget_remaining" if arg_tys.len() == 1 => {
                        return Ty::Scalar {
                            base: "i64".to_string(),
                            unit: BTreeMap::new(),
                        };
                    }
                    "budget_spend" | "budget_close" => {
                        return Ty::UnitVoid;
                    }
                    "rom_byte" | "rom_f32_as_f64" | "rom_len" | "uart_write_byte" => {
                        let uart = callee_name == "uart_write_byte";
                        let expected = usize::from(callee_name != "rom_len");
                        if arg_tys.len()!=expected || arg_tys.iter().any(|(_,ty)|!matches!(ty,Ty::Scalar{base,unit} if is_int_scalar_base(base) && unit.is_empty())) {
                            self.diagnostics.push(Diagnostic::error("E0304",format!("`{callee_name}` expects {expected} plain integer argument(s)"),*span));
                        }
                        if uart {
                            if !ctx.caller_effects.contains("IO") {
                                self.diagnostics.push(Diagnostic::error(
                                    "E0401",
                                    "uart_write_byte requires with !IO",
                                    *span,
                                ));
                            }
                            return Ty::UnitVoid;
                        }
                        return Ty::Scalar {
                            base: if callee_name == "rom_f32_as_f64" {
                                "f64"
                            } else {
                                "i64"
                            }
                            .into(),
                            unit: UnitMap::new(),
                        };
                    }
                    "i64_to_f64" if arg_tys.len() == 1 => {
                        return Ty::Scalar {
                            base: "f64".to_string(),
                            unit: BTreeMap::new(),
                        };
                    }
                    "f64_to_i64" if arg_tys.len() == 1 => {
                        return Ty::Scalar {
                            base: "i64".to_string(),
                            unit: BTreeMap::new(),
                        };
                    }
                    _ => {}
                }

                if callee_name == "matmul" && arg_tys.len() == 2 {
                    if let (
                        Ty::Tensor {
                            dtype: dt1,
                            shape: s1,
                        },
                        Ty::Tensor {
                            dtype: dt2,
                            shape: s2,
                        },
                    ) = (&arg_tys[0].1, &arg_tys[1].1)
                    {
                        if s1.len() == 2 && s2.len() == 2 {
                            if dt1 != dt2 || s1[1] != s2[0] {
                                self.diagnostics.push(Diagnostic::error(
                                    "E0211",
                                    format!(
                                        "`matmul` shape/dtype mismatch: `Tensor[{dt1}, [{}, {}]]` vs `Tensor[{dt2}, [{}, {}]]`",
                                        s1[0], s1[1], s2[0], s2[1]
                                    ),
                                    *span,
                                ));
                            }
                            return Ty::Tensor {
                                dtype: dt1.clone(),
                                shape: vec![s1[0].clone(), s2[1].clone()],
                            };
                        }
                        if s1.len() == 2 && s2.len() == 1 {
                            if dt1 != dt2 || s1[1] != s2[0] {
                                self.diagnostics.push(Diagnostic::error(
                                    "E0211",
                                    format!(
                                        "`matmul` shape/dtype mismatch: `Tensor[{dt1}, [{}, {}]]` vs `Tensor[{dt2}, [{}]]`",
                                        s1[0], s1[1], s2[0]
                                    ),
                                    *span,
                                ));
                            }
                            return Ty::Tensor {
                                dtype: dt1.clone(),
                                shape: vec![s1[0].clone()],
                            };
                        }
                    }
                }
                if matches!(
                    callee_name.as_str(),
                    "elem_mul" | "elem_add" | "elem_sub" | "elem_div"
                ) && arg_tys.len() == 2
                {
                    if let (
                        Ty::Tensor {
                            dtype: dt1,
                            shape: s1,
                        },
                        Ty::Tensor {
                            dtype: dt2,
                            shape: s2,
                        },
                    ) = (&arg_tys[0].1, &arg_tys[1].1)
                    {
                        if dt1 != dt2 || s1 != s2 {
                            self.diagnostics.push(Diagnostic::error(
                                "E0211",
                                format!(
                                    "`{callee_name}` shape/dtype mismatch: `Tensor[{dt1}, {:?}]` vs `Tensor[{dt2}, {:?}]`",
                                    s1, s2
                                ),
                                *span,
                            ));
                        }
                        return Ty::Tensor {
                            dtype: dt1.clone(),
                            shape: s1.clone(),
                        };
                    }
                    if let Ty::Tensor { dtype, shape } = &arg_tys[0].1 {
                        return Ty::Tensor {
                            dtype: dtype.clone(),
                            shape: shape.clone(),
                        };
                    }
                }
                if callee_name == "transpose" && arg_tys.len() == 1 {
                    if let Ty::Tensor { dtype, shape } = &arg_tys[0].1 {
                        if shape.len() == 2 {
                            return Ty::Tensor {
                                dtype: dtype.clone(),
                                shape: vec![shape[1].clone(), shape[0].clone()],
                            };
                        }
                        self.diagnostics.push(Diagnostic::error(
                            "E0211",
                            format!(
                                "`transpose` requires a rank-2 tensor, found shape {:?}",
                                shape
                            ),
                            *span,
                        ));
                    }
                }
                if callee_name == "dot" && arg_tys.len() == 2 {
                    if let (
                        Ty::Tensor {
                            dtype: dt1,
                            shape: s1,
                        },
                        Ty::Tensor {
                            dtype: dt2,
                            shape: s2,
                        },
                    ) = (&arg_tys[0].1, &arg_tys[1].1)
                    {
                        if dt1 != dt2 || s1.len() != 1 || s2.len() != 1 || s1[0] != s2[0] {
                            self.diagnostics.push(Diagnostic::error(
                                "E0211",
                                format!(
                                    "`dot` shape/dtype mismatch: `Tensor[{dt1}, {:?}]` vs `Tensor[{dt2}, {:?}]`",
                                    s1, s2
                                ),
                                *span,
                            ));
                        }
                        return Ty::Scalar {
                            base: dt1.clone(),
                            unit: BTreeMap::new(),
                        };
                    }
                }
                if matches!(
                    callee_name.as_str(),
                    "relu" | "softmax" | "gelu" | "silu" | "layer_norm"
                ) && !arg_tys.is_empty()
                {
                    if let Ty::Tensor { dtype, shape } = &arg_tys[0].1 {
                        return Ty::Tensor {
                            dtype: dtype.clone(),
                            shape: shape.clone(),
                        };
                    }
                }
                if matches!(callee_name.as_str(), "reduce_sum" | "reduce_mean")
                    && arg_tys.len() == 1
                {
                    if let Ty::Tensor { dtype, .. } = &arg_tys[0].1 {
                        return Ty::Scalar {
                            base: dtype.clone(),
                            unit: BTreeMap::new(),
                        };
                    }
                }

                if callee_name == "Ok" && arg_tys.len() == 1 {
                    return Ty::Result(Box::new(arg_tys[0].1.clone()), Box::new(Ty::Unknown));
                }
                if callee_name == "Err" && arg_tys.len() == 1 {
                    return Ty::Result(Box::new(Ty::Unknown), Box::new(arg_tys[0].1.clone()));
                }
                if callee_name == "Some" && arg_tys.len() == 1 {
                    return Ty::Option(Box::new(arg_tys[0].1.clone()));
                }
                if let Some(underlying) = self.distinct_types.get(&callee_name).cloned() {
                    if arg_tys.len() == 1 {
                        self.verify_assignable(&underlying, &arg_tys[0].1, arg_tys[0].0);
                    }
                    return Ty::Named { name: callee_name };
                }

                if let Some(base) = callee_name.strip_prefix("adjoint_") {
                    if let Some(sig) = self.fns.get(base).cloned() {
                        return sig.ret;
                    }
                }
                if let Some(base) = callee_name.strip_prefix("grad2_") {
                    if let Some(sig) = self.fns.get(base).cloned() {
                        return sig.ret;
                    }
                }
                if let Some(base) = callee_name.strip_prefix("value_and_grad_") {
                    if let Some(sig) = self.fns.get(base).cloned() {
                        return Ty::Tuple(vec![sig.ret.clone(), sig.ret]);
                    }
                }
                if let Some(sig) = self.fns.get(&callee_name).cloned() {
                    if sig.is_ghost && !ctx.in_ghost {
                        self.diagnostics.push(Diagnostic::error(
                            "E0505",
                            format!(
                                "ghost function `{callee_name}` cannot be called from runtime code (use inside `ghost`, `ghost_assert`, `requires`, or `ensures`)"
                            ),
                            *span,
                        ));
                    }
                    if ctx.has_zero_heap
                        && !sig.envelope.has_zero_heap
                        && sig.effects.contains("Alloc")
                    {
                        self.diagnostics.push(Diagnostic::error(
                            "E0413",
                            format!(
                                "`@envelope(max_heap: 0_B)` function `{}` cannot call allocating `{callee_name}`",
                                ctx.fn_name
                            ),
                            *span,
                        ));
                    }
                    self.check_envelope_call(
                        &ctx.fn_name,
                        &ctx.envelope,
                        &callee_name,
                        &sig,
                        *span,
                    );

                    // Academic AURA: `@authorize(Role)` principal authorization gate (E0425)
                    if let Some(req_role) = &sig.authorize_role {
                        let caller_authorized = ctx.is_enclave
                            || ctx.authorize_role.as_deref() == Some(req_role.as_str())
                            || arg_tys.iter().any(
                                |(_, ty)| matches!(ty, Ty::Linear { name } if name == "Grant"),
                            );
                        if !caller_authorized {
                            self.diagnostics.push(Diagnostic::error(
                                "E0425",
                                format!(
                                    "AURA authorization violation: calling `@authorize({req_role})` function `{callee_name}` from `{}` requires a linear `~Grant` token or matching `@authorize({req_role})` / `@enclave` context",
                                    ctx.fn_name
                                ),
                                *span,
                            ));
                        }
                    }

                    for eff in &sig.effects {
                        if sig.effect_vars.contains(eff) {
                            continue;
                        }
                        if !ctx.caller_effects.contains(eff) {
                            self.diagnostics.push(Diagnostic::error(
                                "E0401",
                                format!(
                                    "calling `{callee_name}` requires `with !{eff}` capability on enclosing function `{}`",
                                    ctx.fn_name
                                ),
                                *span,
                            ));
                        }
                    }

                    let touches_world = sig.is_enclave
                        || sig
                            .effects
                            .iter()
                            .any(|e| matches!(e.as_str(), "Actuator" | "DB" | "Net" | "MMIO"));

                    let mut provided = vec![false; sig.params.len()];
                    for (idx, ((aspan, aty), call_arg)) in
                        arg_tys.iter().zip(args.iter()).enumerate()
                    {
                        let pidx = if let Some(lbl) = &call_arg.label {
                            match sig.param_names.iter().position(|n| n == lbl) {
                                Some(pos) => pos,
                                None => {
                                    self.diagnostics.push(
                                        Diagnostic::error(
                                            "E0312",
                                            format!(
                                                "unknown named argument `{lbl}` in call to `{callee_name}`"
                                            ),
                                            *aspan,
                                        )
                                        .with_help(format!(
                                            "valid parameter names for `{callee_name}`: ({})",
                                            sig.param_names.join(", ")
                                        )),
                                    );
                                    continue;
                                }
                            }
                        } else {
                            idx
                        };
                        if pidx < provided.len() {
                            if provided[pidx] {
                                self.diagnostics.push(Diagnostic::error(
                                    "E0312",
                                    format!(
                                        "duplicate argument for parameter `{}` in call to `{callee_name}`",
                                        sig.param_names[pidx]
                                    ),
                                    *aspan,
                                ));
                            }
                            provided[pidx] = true;
                        }
                        let param_expects_claim = sig
                            .params
                            .get(pidx)
                            .map(|(_, pty)| pty.is_epistemically_unverified())
                            .unwrap_or(false);

                        if touches_world
                            && aty.is_epistemically_unverified()
                            && !param_expects_claim
                        {
                            self.diagnostics.push(Diagnostic::error(
                                "E0403",
                                format!(
                                    "Epistemic Gate violation: cannot pass unverified `Claim`/`Untrusted` value to side-effecting function `{callee_name}`; unwrap with `.verify(...)` first"
                                ),
                                *aspan,
                            ));
                        }

                        let param_expects_secret = sig
                            .params
                            .get(pidx)
                            .map(|(_, pty)| pty.is_secret())
                            .unwrap_or(false);
                        if let Some((pmode, pty)) = sig.params.get(pidx) {
                            let pname = sig
                                .param_names
                                .get(pidx)
                                .map(String::as_str)
                                .unwrap_or("param");
                            if *pmode == ParamMode::Inout && call_arg.mode != ArgMode::Inout {
                                self.diagnostics.push(
                                    Diagnostic::error(
                                        "E0305",
                                        format!(
                                            "parameter `{pname}` of `{callee_name}` requires `inout` at call site"
                                        ),
                                        *aspan,
                                    )
                                    .with_help(format!(
                                        "prefix argument with `inout ` in call to `{callee_name}` (or run `apsis repair <file.apsis> --apply`)"
                                    )),
                                );
                            } else if *pmode == ParamMode::Take
                                && pty.is_linear()
                                && call_arg.mode != ArgMode::Take
                            {
                                self.diagnostics.push(
                                    Diagnostic::error(
                                        "E0303",
                                        format!(
                                            "linear parameter `{pname}` of `{callee_name}` requires `take` ownership transfer at call site"
                                        ),
                                        *aspan,
                                    )
                                    .with_help(format!(
                                        "prefix argument with `take ` in call to `{callee_name}` (or run `apsis repair <file.apsis> --apply`)"
                                    )),
                                );
                            }
                        }

                        if aty.is_secret() && !param_expects_secret {
                            self.diagnostics.push(Diagnostic::error(
                                "E0406",
                                format!(
                                    "Constant-Time violation: cannot pass `Secret` value to non-secret parameter of `{callee_name}` without explicit `.declassify()`"
                                ),
                                *aspan,
                            ));
                        } else if let Some((_, pty)) = sig.params.get(pidx) {
                            self.verify_assignable(pty, aty, *aspan);
                        }
                    }
                    // Verify all required (non-defaulted) parameters were supplied
                    if !sig.param_names.is_empty() && args.len() < sig.params.len() {
                        for (pi, &was_set) in provided.iter().enumerate() {
                            if !was_set && !sig.has_default.get(pi).copied().unwrap_or(false) {
                                self.diagnostics.push(Diagnostic::error(
                                    "E0313",
                                    format!(
                                        "missing required argument `{}` in call to `{callee_name}`",
                                        sig.param_names[pi]
                                    ),
                                    *span,
                                ));
                            }
                        }
                    }

                    return sig.ret;
                }

                // Helpful missing-import (`std.*`), `@multimethod`, and `@total` / typo diagnostics
                if !callee_name.is_empty() && !callee_name.starts_with("__") {
                    let mm_prefix = format!("{callee_name}__mm__");
                    let mm_cands: Vec<String> = self
                        .fns
                        .keys()
                        .filter_map(|k| {
                            k.strip_prefix(&mm_prefix)
                                .map(|s| format!("{callee_name}({})", s.replace("__", ", ")))
                        })
                        .collect();
                    if !mm_cands.is_empty() {
                        self.diagnostics.push(Diagnostic::error(
                            "E0215",
                            format!(
                                "no matching `@multimethod` overload for `{callee_name}` with given argument types; available overloads: {}",
                                mm_cands.join(", ")
                            ),
                            *span,
                        ));
                    } else if let Some((std_mod, sig_str, _)) =
                        crate::docgen::lookup_std_symbol(&callee_name)
                    {
                        self.diagnostics.push(
                            Diagnostic::error(
                                "E0215",
                                format!(
                                    "unresolved standard library function `{callee_name}` (`{sig_str}` is defined in `{std_mod}`)"
                                ),
                                *span,
                            )
                            .with_help(format!(
                                "add `import {std_mod}` at the top of the file (or run `apsis repair <file.apsis> --apply`)"
                            )),
                        );
                    } else if ctx.is_total {
                        let suggestion = crate::docgen::closest_symbol(
                            &callee_name,
                            self.fns.keys().map(String::as_str),
                        )
                        .map(|c| format!("did you mean `{c}`?"))
                        .or_else(|| {
                            crate::docgen::search_std_symbols(&callee_name, 1)
                                .into_iter()
                                .next()
                                .map(|(m, sym, _, _)| {
                                    format!("did you mean `{sym}` from `{m}` (`import {m}`)?")
                                })
                        })
                        .unwrap_or_else(|| {
                            "`@total` functions can only call verified functions in scope"
                                .to_string()
                        });
                        self.diagnostics.push(
                            Diagnostic::error(
                                "E0215",
                                format!(
                                    "unresolved function `{callee_name}` called inside `@total` function `{}`",
                                    ctx.fn_name
                                ),
                                *span,
                            )
                            .with_help(suggestion),
                        );
                    }
                }

                Ty::Unknown
            }
            Expr::Binary { op, lhs, rhs, span } => {
                if *op == BinOp::Pipe {
                    if let Some(tp) = extract_transducer_pipeline(expr) {
                        return self.check_transducer_pipeline(&tp, scope, ctx);
                    }
                    if let Some(final_expr) = desugar_pipe_expr(lhs, rhs, *span) {
                        return self.check_expr(&final_expr, scope, ctx);
                    }
                }
                let lt = self.check_expr(lhs, scope, ctx);
                let rt = self.check_expr(rhs, scope, ctx);
                self.check_binary(*op, lt, rt, *span)
            }
        }
    }

    fn check_call_arg(
        &mut self,
        arg: &CallArg,
        scope: &mut BTreeMap<String, VarBinding>,
        ctx: &FnCheckCtx,
    ) -> Ty {
        let ty = self.check_expr(&arg.expr, scope, ctx);
        if arg.mode == ArgMode::Take {
            if let Expr::Path { segments, .. } = &arg.expr {
                if segments.len() == 1 {
                    if let Some(b) = scope.get_mut(&segments[0]) {
                        b.consumed_at = Some(arg.span);
                    }
                }
            }
        }
        ty
    }

    fn check_binary(&mut self, op: BinOp, lt: Ty, rt: Ty, span: Span) -> Ty {
        let is_secret = lt.is_secret() || rt.is_secret();
        let lt_s = match lt {
            Ty::Secret(inner) => *inner,
            other => other,
        };
        let rt_s = match rt {
            Ty::Secret(inner) => *inner,
            other => other,
        };
        if is_secret && matches!(op, BinOp::Div | BinOp::Rem) {
            self.diagnostics.push(Diagnostic::error(
                "E0406",
                "Constant-Time violation: integer division/remainder on `Secret` values has data-dependent hardware latency",
                span,
            ));
        }
        let tainted = matches!(lt_s, Ty::Untrusted(_)) || matches!(rt_s, Ty::Untrusted(_));
        let lt_u = match lt_s {
            Ty::Untrusted(inner) => *inner,
            other => other,
        };
        let rt_u = match rt_s {
            Ty::Untrusted(inner) => *inner,
            other => other,
        };
        let mut res = self.check_binary_inner(op, lt_u, rt_u, span);
        if tainted
            && matches!(
                op,
                BinOp::Add
                    | BinOp::Sub
                    | BinOp::Mul
                    | BinOp::Div
                    | BinOp::Rem
                    | BinOp::BitAnd
                    | BinOp::BitOr
                    | BinOp::BitXor
                    | BinOp::Shl
                    | BinOp::Shr
            )
        {
            res = Ty::Untrusted(Box::new(res));
        }
        if is_secret && !matches!(op, BinOp::Pipe) {
            Ty::Secret(Box::new(res))
        } else {
            res
        }
    }

    fn check_binary_inner(&mut self, op: BinOp, lt: Ty, rt: Ty, span: Span) -> Ty {
        match op {
            BinOp::Add
            | BinOp::Sub
            | BinOp::WrapAdd
            | BinOp::WrapSub
            | BinOp::SatAdd
            | BinOp::SatSub => {
                if matches!(op, BinOp::Add | BinOp::Sub)
                    && (matches!(lt, Ty::BitSet { .. }) || matches!(rt, Ty::BitSet { .. }))
                {
                    return match (&lt, &rt) {
                        (Ty::BitSet { enum_name: e1 }, Ty::BitSet { enum_name: e2 }) => {
                            if e1 != e2 {
                                self.diagnostics.push(Diagnostic::error(
                                    "E0320",
                                    format!(
                                        "cannot combine mismatched enum bitsets `BitSet[{e1}]` and `BitSet[{e2}]`"
                                    ),
                                    span,
                                ));
                            }
                            Ty::BitSet {
                                enum_name: e1.clone(),
                            }
                        }
                        (Ty::BitSet { enum_name }, Ty::Unknown)
                        | (Ty::Unknown, Ty::BitSet { enum_name }) => Ty::BitSet {
                            enum_name: enum_name.clone(),
                        },
                        (Ty::BitSet { enum_name }, other) | (other, Ty::BitSet { enum_name }) => {
                            self.diagnostics.push(Diagnostic::error(
                                "E0320",
                                format!(
                                    "cannot apply set operator `{op:?}` between `BitSet[{enum_name}]` and `{other:?}`"
                                ),
                                span,
                            ));
                            Ty::BitSet {
                                enum_name: enum_name.clone(),
                            }
                        }
                        _ => unreachable!(),
                    };
                }
                if let (Ty::Scalar { base: b1, unit: u1 }, Ty::Scalar { base: b2, unit: u2 }) =
                    (&lt, &rt)
                {
                    if b1 == "char" || b2 == "char" {
                        self.diagnostics.push(Diagnostic::error(
                            "E0326",
                            "cannot apply arithmetic `+`/`-` directly to Unicode `char` (use `succ`/`pred` or `ord(c)`)",
                            span,
                        ));
                    }
                    if u1 != u2 {
                        self.diagnostics.push(Diagnostic::error(
                            "E0204",
                            format!(
                                "cannot add/subtract scalars with incompatible units `{:?}` and `{:?}`",
                                u1, u2
                            ),
                            span,
                        ));
                    }
                    return Ty::Scalar {
                        base: if b1 == "char_lit" {
                            b2.clone()
                        } else {
                            b1.clone()
                        },
                        unit: u1.clone(),
                    };
                }
                if let (
                    Ty::Fixed {
                        bits: b1,
                        frac: f1,
                        unit: u1,
                    },
                    Ty::Fixed {
                        bits: b2,
                        frac: f2,
                        unit: u2,
                    },
                ) = (&lt, &rt)
                {
                    if b1 != b2 || f1 != f2 {
                        self.diagnostics.push(Diagnostic::error(
                            "E0327",
                            format!(
                                "cannot add/subtract mismatched fixed-point types `Fixed[{b1}, {f1}]` and `Fixed[{b2}, {f2}]`"
                            ),
                            span,
                        ));
                    }
                    if u1 != u2 {
                        self.diagnostics.push(Diagnostic::error(
                            "E0204",
                            format!(
                                "cannot add/subtract `Fixed` values with incompatible units `{u1:?}` and `{u2:?}`"
                            ),
                            span,
                        ));
                    }
                    return Ty::Fixed {
                        bits: *b1,
                        frac: *f1,
                        unit: u1.clone(),
                    };
                }
                if matches!(lt, Ty::Complex { .. }) || matches!(rt, Ty::Complex { .. }) {
                    return match (&lt, &rt) {
                        (Ty::Complex { elem: e1 }, Ty::Complex { elem: e2 }) => {
                            if e1 != e2 {
                                self.diagnostics.push(Diagnostic::error(
                                    "E0328",
                                    format!(
                                        "cannot add/subtract `Complex[{e1}]` and `Complex[{e2}]`"
                                    ),
                                    span,
                                ));
                            }
                            Ty::Complex { elem: e1.clone() }
                        }
                        (Ty::Complex { elem }, Ty::Scalar { base, unit })
                        | (Ty::Scalar { base, unit }, Ty::Complex { elem })
                            if unit.is_empty() && scalar_compatible_with_complex(elem, base) =>
                        {
                            Ty::Complex { elem: elem.clone() }
                        }
                        _ => {
                            self.diagnostics.push(Diagnostic::error(
                                "E0328",
                                format!("invalid `Complex` addition/subtraction between `{lt:?}` and `{rt:?}`"),
                                span,
                            ));
                            Ty::Unknown
                        }
                    };
                }
                if matches!(lt, Ty::Quaternion { .. }) || matches!(rt, Ty::Quaternion { .. }) {
                    return match (&lt, &rt) {
                        (Ty::Quaternion { elem: e1 }, Ty::Quaternion { elem: e2 }) => {
                            if e1 != e2 {
                                self.diagnostics.push(Diagnostic::error(
                                    "E0328",
                                    format!(
                                        "cannot add/subtract `Quaternion[{e1}]` and `Quaternion[{e2}]`"
                                    ),
                                    span,
                                ));
                            }
                            Ty::Quaternion { elem: e1.clone() }
                        }
                        _ => {
                            self.diagnostics.push(Diagnostic::error(
                                "E0328",
                                format!(
                                    "invalid `Quaternion` addition/subtraction between `{lt:?}` and `{rt:?}`"
                                ),
                                span,
                            ));
                            Ty::Unknown
                        }
                    };
                }
                if matches!(lt, Ty::Simd { .. }) || matches!(rt, Ty::Simd { .. }) {
                    return self.check_simd_binary(&lt, &rt, span);
                }
                if let (
                    Ty::Tensor {
                        dtype: dt1,
                        shape: s1,
                    },
                    Ty::Tensor {
                        dtype: dt2,
                        shape: s2,
                    },
                ) = (&lt, &rt)
                {
                    if dt1 != dt2 || s1 != s2 {
                        self.diagnostics.push(Diagnostic::error(
                            "E0211",
                            format!(
                                "cannot add/subtract tensors with mismatched shape/dtype: `Tensor[{dt1}, {:?}]` vs `Tensor[{dt2}, {:?}]`",
                                s1, s2
                            ),
                            span,
                        ));
                    }
                    return Ty::Tensor {
                        dtype: dt1.clone(),
                        shape: s1.clone(),
                    };
                }
                lt
            }
            BinOp::Mul | BinOp::WrapMul | BinOp::SatMul => match (&lt, &rt) {
                (Ty::Scalar { base: b1, unit: u1 }, Ty::Scalar { base: b2, unit: u2 }) => {
                    if b1 == "char" || b2 == "char" {
                        self.diagnostics.push(Diagnostic::error(
                            "E0326",
                            "cannot multiply Unicode `char` directly",
                            span,
                        ));
                    }
                    Ty::Scalar {
                        base: b1.clone(),
                        unit: combine_units(u1, u2, 1),
                    }
                }
                (
                    Ty::Fixed {
                        bits: b1,
                        frac: f1,
                        unit: u1,
                    },
                    Ty::Fixed {
                        bits: b2,
                        frac: f2,
                        unit: u2,
                    },
                ) => {
                    if b1 != b2 || f1 != f2 {
                        self.diagnostics.push(Diagnostic::error(
                            "E0327",
                            format!(
                                "cannot multiply mismatched fixed-point types `Fixed[{b1}, {f1}]` and `Fixed[{b2}, {f2}]`"
                            ),
                            span,
                        ));
                    }
                    Ty::Fixed {
                        bits: *b1,
                        frac: *f1,
                        unit: combine_units(u1, u2, 1),
                    }
                }
                (Ty::Complex { elem: e1 }, Ty::Complex { elem: e2 }) => {
                    if e1 != e2 {
                        self.diagnostics.push(Diagnostic::error(
                            "E0328",
                            format!("cannot multiply `Complex[{e1}]` and `Complex[{e2}]`"),
                            span,
                        ));
                    }
                    Ty::Complex { elem: e1.clone() }
                }
                (Ty::Complex { elem }, Ty::Scalar { base, unit })
                | (Ty::Scalar { base, unit }, Ty::Complex { elem })
                    if unit.is_empty() && scalar_compatible_with_complex(elem, base) =>
                {
                    Ty::Complex { elem: elem.clone() }
                }
                (Ty::Quaternion { elem: e1 }, Ty::Quaternion { elem: e2 }) => {
                    if e1 != e2 {
                        self.diagnostics.push(Diagnostic::error(
                            "E0328",
                            format!("cannot multiply `Quaternion[{e1}]` and `Quaternion[{e2}]`"),
                            span,
                        ));
                    }
                    Ty::Quaternion { elem: e1.clone() }
                }
                (Ty::Simd { .. }, _) | (_, Ty::Simd { .. }) => {
                    self.check_simd_binary(&lt, &rt, span)
                }
                (
                    Ty::Pose {
                        from: lhs_from,
                        to: lhs_to,
                        unit: u1,
                    },
                    Ty::Pose {
                        from: rhs_from,
                        to: rhs_to,
                        unit: u2,
                    },
                ) => {
                    if lhs_from != rhs_to || u1 != u2 {
                        self.diagnostics.push(Diagnostic::error(
                            "E0205",
                            format!(
                                "invalid rigid-body transform chain: `Pose[{lhs_from} -> {lhs_to}] * Pose[{rhs_from} -> {rhs_to}]` (`{lhs_from}` != `{rhs_to}`)"
                            ),
                            span,
                        ));
                    }
                    Ty::Pose {
                        from: rhs_from.clone(),
                        to: lhs_to.clone(),
                        unit: u1.clone(),
                    }
                }
                (
                    Ty::Pose { from, to, unit: u1 },
                    Ty::SpatialVec {
                        kind,
                        space,
                        unit: u2,
                    },
                ) => {
                    if from != space || u1 != u2 {
                        self.diagnostics.push(Diagnostic::error(
                            "E0205",
                            format!(
                                "cannot transform `{kind}[{space}]` by `Pose[{from} -> {to}]` (`{from}` != `{space}`)"
                            ),
                            span,
                        ));
                    }
                    Ty::SpatialVec {
                        kind: kind.clone(),
                        space: to.clone(),
                        unit: u1.clone(),
                    }
                }
                (
                    Ty::Tensor {
                        dtype: dt1,
                        shape: s1,
                    },
                    Ty::Tensor {
                        dtype: dt2,
                        shape: s2,
                    },
                ) => {
                    if dt1 != dt2 || s1 != s2 {
                        self.diagnostics.push(Diagnostic::error(
                            "E0211",
                            format!(
                                "cannot elementwise-multiply tensors with mismatched shape/dtype: `Tensor[{dt1}, {:?}]` vs `Tensor[{dt2}, {:?}]`",
                                s1, s2
                            ),
                            span,
                        ));
                    }
                    Ty::Tensor {
                        dtype: dt1.clone(),
                        shape: s1.clone(),
                    }
                }
                (Ty::Tensor { dtype, shape }, Ty::Scalar { .. })
                | (Ty::Scalar { .. }, Ty::Tensor { dtype, shape }) => Ty::Tensor {
                    dtype: dtype.clone(),
                    shape: shape.clone(),
                },
                _ => Ty::Unknown,
            },
            BinOp::Div => {
                if let (Ty::Scalar { base: b1, unit: u1 }, Ty::Scalar { base: b2, unit: u2 }) =
                    (&lt, &rt)
                {
                    if b1 == "char" || b2 == "char" {
                        self.diagnostics.push(Diagnostic::error(
                            "E0326",
                            "cannot divide Unicode `char` directly",
                            span,
                        ));
                    }
                    return Ty::Scalar {
                        base: b1.clone(),
                        unit: combine_units(u1, u2, -1),
                    };
                }
                if let (
                    Ty::Fixed {
                        bits: b1,
                        frac: f1,
                        unit: u1,
                    },
                    Ty::Fixed {
                        bits: b2,
                        frac: f2,
                        unit: u2,
                    },
                ) = (&lt, &rt)
                {
                    if b1 != b2 || f1 != f2 {
                        self.diagnostics.push(Diagnostic::error(
                            "E0327",
                            format!(
                                "cannot divide mismatched fixed-point types `Fixed[{b1}, {f1}]` and `Fixed[{b2}, {f2}]`"
                            ),
                            span,
                        ));
                    }
                    return Ty::Fixed {
                        bits: *b1,
                        frac: *f1,
                        unit: combine_units(u1, u2, -1),
                    };
                }
                if let (Ty::Complex { elem: e1 }, Ty::Complex { elem: e2 }) = (&lt, &rt) {
                    if e1 != e2 {
                        self.diagnostics.push(Diagnostic::error(
                            "E0328",
                            format!("cannot divide `Complex[{e1}]` by `Complex[{e2}]`"),
                            span,
                        ));
                    }
                    return Ty::Complex { elem: e1.clone() };
                }
                if matches!(lt, Ty::Simd { .. }) || matches!(rt, Ty::Simd { .. }) {
                    return self.check_simd_binary(&lt, &rt, span);
                }
                Ty::Unknown
            }
            BinOp::DotAdd | BinOp::DotSub | BinOp::DotMul | BinOp::DotDiv => {
                let scalar_op = match op {
                    BinOp::DotAdd => BinOp::Add,
                    BinOp::DotSub => BinOp::Sub,
                    BinOp::DotMul => BinOp::Mul,
                    _ => BinOp::Div,
                };
                match (&lt, &rt) {
                    (Ty::Array { elem: e1, len: l1 }, Ty::Array { elem: e2, len: l2 }) => {
                        if let (Some(n1), Some(n2)) = (l1, l2) {
                            if n1 != n2 {
                                self.diagnostics.push(Diagnostic::error(
                                    "E0213",
                                    format!(
                                        "broadcast operator `{op:?}` array length mismatch: `{n1}` vs `{n2}`"
                                    ),
                                    span,
                                ));
                            }
                        }
                        let res_elem = self.check_binary_inner(
                            scalar_op,
                            (**e1).clone(),
                            (**e2).clone(),
                            span,
                        );
                        Ty::Array {
                            elem: Box::new(res_elem),
                            len: l1.or(*l2),
                        }
                    }
                    (Ty::Array { elem, len }, other) => {
                        let res_elem = self.check_binary_inner(
                            scalar_op,
                            (**elem).clone(),
                            other.clone(),
                            span,
                        );
                        Ty::Array {
                            elem: Box::new(res_elem),
                            len: *len,
                        }
                    }
                    (other, Ty::Array { elem, len }) => {
                        let res_elem = self.check_binary_inner(
                            scalar_op,
                            other.clone(),
                            (**elem).clone(),
                            span,
                        );
                        Ty::Array {
                            elem: Box::new(res_elem),
                            len: *len,
                        }
                    }
                    (Ty::Named { name: n1 }, Ty::Named { name: n2 })
                        if self.struct_fields.contains_key(n1) =>
                    {
                        if n1 != n2 {
                            self.diagnostics.push(Diagnostic::error(
                                "E0213",
                                format!("broadcast struct mismatch: `{n1}` vs `{n2}`"),
                                span,
                            ));
                        }
                        Ty::Named { name: n1.clone() }
                    }
                    (Ty::Named { name }, Ty::Scalar { .. })
                    | (Ty::Scalar { .. }, Ty::Named { name })
                        if self.struct_fields.contains_key(name) =>
                    {
                        Ty::Named { name: name.clone() }
                    }
                    _ => self.check_binary_inner(scalar_op, lt, rt, span),
                }
            }
            BinOp::Rem | BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor | BinOp::Shl | BinOp::Shr => {
                if matches!(lt, Ty::BitSet { .. }) || matches!(rt, Ty::BitSet { .. }) {
                    if !matches!(op, BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor) {
                        self.diagnostics.push(Diagnostic::error(
                            "E0320",
                            format!("operator `{op:?}` is not supported on `BitSet`"),
                            span,
                        ));
                    }
                    return match (&lt, &rt) {
                        (Ty::BitSet { enum_name: e1 }, Ty::BitSet { enum_name: e2 }) => {
                            if e1 != e2 {
                                self.diagnostics.push(Diagnostic::error(
                                    "E0320",
                                    format!(
                                        "cannot combine mismatched enum bitsets `BitSet[{e1}]` and `BitSet[{e2}]`"
                                    ),
                                    span,
                                ));
                            }
                            Ty::BitSet {
                                enum_name: e1.clone(),
                            }
                        }
                        (Ty::BitSet { enum_name }, Ty::Unknown)
                        | (Ty::Unknown, Ty::BitSet { enum_name }) => Ty::BitSet {
                            enum_name: enum_name.clone(),
                        },
                        (Ty::BitSet { enum_name }, other) | (other, Ty::BitSet { enum_name }) => {
                            self.diagnostics.push(Diagnostic::error(
                                "E0320",
                                format!("cannot combine `BitSet[{enum_name}]` with `{other:?}`"),
                                span,
                            ));
                            Ty::BitSet {
                                enum_name: enum_name.clone(),
                            }
                        }
                        _ => unreachable!(),
                    };
                }
                if matches!(lt, Ty::Simd { .. }) || matches!(rt, Ty::Simd { .. }) {
                    if !matches!(op, BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor) {
                        self.diagnostics.push(Diagnostic::error(
                            "E0332",
                            format!("operator `{op:?}` is not supported on `Simd`"),
                            span,
                        ));
                    }
                    return self.check_simd_binary(&lt, &rt, span);
                }
                lt
            }
            BinOp::In => {
                match (&lt, &rt) {
                    (Ty::Named { name }, Ty::BitSet { enum_name }) if name == enum_name => {}
                    (Ty::Unknown, Ty::BitSet { .. }) | (_, Ty::Unknown) => {}
                    (other_l, Ty::BitSet { enum_name }) => {
                        self.diagnostics.push(Diagnostic::error(
                            "E0320",
                            format!(
                                "`in` membership test on `BitSet[{enum_name}]` requires left operand of type `{enum_name}`, found `{other_l:?}`"
                            ),
                            span,
                        ));
                    }
                    (_, other_r) => {
                        self.diagnostics.push(Diagnostic::error(
                            "E0320",
                            format!(
                                "`in` membership operator requires `BitSet[Enum]` on the right-hand side, found `{other_r:?}`"
                            ),
                            span,
                        ));
                    }
                }
                Ty::Named {
                    name: "bool".to_string(),
                }
            }
            BinOp::Eq
            | BinOp::NotEq
            | BinOp::Lt
            | BinOp::LtEq
            | BinOp::Gt
            | BinOp::GtEq
            | BinOp::And
            | BinOp::Or => {
                if matches!(lt, Ty::BitSet { .. }) || matches!(rt, Ty::BitSet { .. }) {
                    match (&lt, &rt) {
                        (Ty::BitSet { enum_name: e1 }, Ty::BitSet { enum_name: e2 })
                            if !matches!(op, BinOp::And | BinOp::Or) =>
                        {
                            if e1 != e2 {
                                self.diagnostics.push(Diagnostic::error(
                                    "E0320",
                                    format!(
                                        "cannot compare mismatched enum bitsets `BitSet[{e1}]` and `BitSet[{e2}]`"
                                    ),
                                    span,
                                ));
                            }
                        }
                        (Ty::BitSet { .. }, Ty::Unknown) | (Ty::Unknown, Ty::BitSet { .. }) => {}
                        _ => {
                            self.diagnostics.push(Diagnostic::error(
                                "E0320",
                                format!(
                                    "invalid comparison `{op:?}` between `{lt:?}` and `{rt:?}`"
                                ),
                                span,
                            ));
                        }
                    }
                }
                if matches!(
                    (&lt, &rt),
                    (Ty::Complex { .. }, _)
                        | (_, Ty::Complex { .. })
                        | (Ty::Quaternion { .. }, _)
                        | (_, Ty::Quaternion { .. })
                ) && (!matches!(op, BinOp::Eq | BinOp::NotEq) || lt != rt)
                {
                    self.diagnostics.push(Diagnostic::error(
                        "E0328",
                        format!(
                            "`Complex` and `Quaternion` only support equality (`==`, `!=`) between identical types, not `{op:?}` on `{lt:?}` vs `{rt:?}`"
                        ),
                        span,
                    ));
                }
                if matches!((&lt, &rt), (Ty::Fixed { .. }, _) | (_, Ty::Fixed { .. })) {
                    match (&lt, &rt) {
                        (
                            Ty::Fixed {
                                bits: b1,
                                frac: f1,
                                unit: u1,
                            },
                            Ty::Fixed {
                                bits: b2,
                                frac: f2,
                                unit: u2,
                            },
                        ) => {
                            if b1 != b2 || f1 != f2 || u1 != u2 {
                                self.diagnostics.push(Diagnostic::error(
                                    "E0327",
                                    format!(
                                        "cannot compare mismatched fixed-point types `Fixed[{b1}, {f1}]` and `Fixed[{b2}, {f2}]`"
                                    ),
                                    span,
                                ));
                            }
                        }
                        (Ty::Fixed { .. }, Ty::Unknown) | (Ty::Unknown, Ty::Fixed { .. }) => {}
                        _ => {
                            self.diagnostics.push(Diagnostic::error(
                                "E0327",
                                format!(
                                    "cannot compare fixed-point `{lt:?}` directly with `{rt:?}`"
                                ),
                                span,
                            ));
                        }
                    }
                }
                if matches!((&lt, &rt), (Ty::Simd { .. }, _) | (_, Ty::Simd { .. }))
                    && (!matches!(op, BinOp::Eq | BinOp::NotEq) || lt != rt)
                {
                    self.diagnostics.push(Diagnostic::error(
                        "E0332",
                        format!(
                            "`Simd` comparison requires `==` or `!=` on matching `Simd[T, Lanes]`, found `{op:?}` on `{lt:?}` vs `{rt:?}`"
                        ),
                        span,
                    ));
                }
                Ty::Named {
                    name: "bool".to_string(),
                }
            }
            BinOp::Pipe => rt,
        }
    }
    fn verify_bitpat_segments(
        &mut self,
        segments: &[BitPatSeg],
        span: Span,
        arm_scope: &mut BTreeMap<String, VarBinding>,
        in_ghost: bool,
    ) {
        let mut total_bits: u32 = 0;
        for seg in segments {
            if seg.width == 0 || seg.width > 64 {
                self.diagnostics.push(Diagnostic::error(
                    "E0430",
                    format!(
                        "bitstring pattern segment width `{}` must be in `1..=64`",
                        seg.width
                    ),
                    seg.span,
                ));
            }
            total_bits = total_bits.saturating_add(seg.width);
            if let BitPatKind::Bind(bname) = &seg.kind {
                arm_scope.insert(
                    bname.clone(),
                    VarBinding {
                        ty: Ty::Scalar {
                            base: "i64".to_string(),
                            unit: UnitMap::new(),
                        },
                        is_mutable: false,
                        is_ghost: in_ghost,
                        owned_linear: false,
                        consumed_at: None,
                        decl_span: seg.span,
                    },
                );
            }
        }
        if total_bits == 0 || total_bits > 64 {
            self.diagnostics.push(Diagnostic::error(
                "E0430",
                format!(
                    "bitstring pattern total width must be in `1..=64` bits (found {total_bits})"
                ),
                span,
            ));
        }
    }

    fn verify_loop_contracts(
        &mut self,
        attrs: &[Attribute],
        iv: Option<&str>,
        static_trips: Option<usize>,
        body: &[Stmt],
    ) {
        for attr in attrs {
            match attr.name.as_str() {
                "unroll" => {
                    let factor = attr.args.first().and_then(|(_, e)| match e {
                        Expr::IntLit { value, .. } => Some(*value),
                        _ => None,
                    });
                    match factor {
                        Some(n) if (1..=32).contains(&n) => {
                            if let Some(trips) = static_trips {
                                if trips > 0 && trips % (n as usize) != 0 {
                                    self.diagnostics.push(Diagnostic::error(
                                        "E0520",
                                        format!(
                                            "`@unroll({n})` factor `{n}` does not evenly divide static trip count `{trips}`"
                                        ),
                                        attr.span,
                                    ));
                                }
                            }
                        }
                        _ => {
                            self.diagnostics.push(Diagnostic::error(
                                "E0520",
                                "`@unroll(N)` requires an integer unroll factor `N` in `1..=32`",
                                attr.span,
                            ));
                        }
                    }
                }
                "simd" => {
                    fn expr_reads_shifted_index(
                        e: &Expr,
                        target_arr: &str,
                        iv_name: Option<&str>,
                    ) -> bool {
                        match e {
                            Expr::Index {
                                receiver, index, ..
                            } => {
                                let same_arr = matches!(
                                    receiver.as_ref(),
                                    Expr::Path { segments, .. } if segments.len() == 1 && segments[0] == target_arr
                                );
                                let same_iv = matches!(
                                    (iv_name, index.as_ref()),
                                    (Some(v), Expr::Path { segments, .. }) if segments.len() == 1 && segments[0] == v
                                );
                                if same_arr && !same_iv {
                                    return true;
                                }
                                expr_reads_shifted_index(receiver, target_arr, iv_name)
                                    || expr_reads_shifted_index(index, target_arr, iv_name)
                            }
                            Expr::Binary { lhs, rhs, .. } => {
                                expr_reads_shifted_index(lhs, target_arr, iv_name)
                                    || expr_reads_shifted_index(rhs, target_arr, iv_name)
                            }
                            Expr::UnaryNeg { inner, .. }
                            | Expr::UnaryNot { inner, .. }
                            | Expr::Try { inner, .. } => {
                                expr_reads_shifted_index(inner, target_arr, iv_name)
                            }
                            Expr::Call { callee, args, .. } => {
                                expr_reads_shifted_index(callee, target_arr, iv_name)
                                    || args.iter().any(|a| {
                                        expr_reads_shifted_index(&a.expr, target_arr, iv_name)
                                    })
                            }
                            Expr::MethodCall { receiver, args, .. } => {
                                expr_reads_shifted_index(receiver, target_arr, iv_name)
                                    || args.iter().any(|a| {
                                        expr_reads_shifted_index(&a.expr, target_arr, iv_name)
                                    })
                            }
                            _ => false,
                        }
                    }

                    for st in body {
                        match st {
                            Stmt::Break { span, .. }
                            | Stmt::Continue { span, .. }
                            | Stmt::Return { span, .. } => {
                                self.diagnostics.push(Diagnostic::error(
                                    "E0520",
                                    "`@simd` loop cannot contain early control-flow exits (`break`, `continue`, `return`)",
                                    *span,
                                ));
                            }
                            Stmt::IndexAssign {
                                target,
                                index,
                                value,
                                span,
                                ..
                            } => {
                                let direct_iv = matches!(
                                    (iv, index.as_ref()),
                                    (Some(v), Expr::Path { segments, .. }) if segments.len() == 1 && segments[0] == v
                                );
                                if !direct_iv || expr_reads_shifted_index(value, target, iv) {
                                    self.diagnostics.push(Diagnostic::error(
                                        "E0520",
                                        format!(
                                            "`@simd` loop has loop-carried dependency on array `{target}`"
                                        ),
                                        *span,
                                    ));
                                }
                            }
                            Stmt::Assign { op, span, .. } if *op == AssignOp::Assign => {
                                self.diagnostics.push(Diagnostic::error(
                                    "E0520",
                                    "`@simd` loop cannot overwrite outer scalar binding with `=`; use an associative reduction (`+=`, `|=`, `^=`, `&=`) or lane-indexed write",
                                    *span,
                                ));
                            }
                            _ => {}
                        }
                    }
                }
                other => {
                    self.diagnostics.push(Diagnostic::error(
                        "E0520",
                        format!(
                            "unknown loop attribute `@{other}` (expected `@simd` or `@unroll(N)`)"
                        ),
                        attr.span,
                    ));
                }
            }
        }
    }

    fn check_transducer_pipeline(
        &mut self,
        tp: &TransducerPipeline,
        scope: &mut BTreeMap<String, VarBinding>,
        ctx: &FnCheckCtx,
    ) -> Ty {
        let mut cur_elem = match &tp.source {
            TransducerSource::Range { start, end, .. } => {
                let _ = self.check_expr(start, scope, ctx);
                let _ = self.check_expr(end, scope, ctx);
                Ty::Scalar {
                    base: "i64".to_string(),
                    unit: UnitMap::new(),
                }
            }
            TransducerSource::Array(arr) => match self.check_expr(arr, scope, ctx) {
                Ty::Array { elem, .. }
                | Ty::EnumArray { elem, .. }
                | Ty::Slice { elem }
                | Ty::BoundedVec { elem, .. } => *elem,
                Ty::Tensor { dtype, .. } => Ty::Scalar {
                    base: dtype,
                    unit: UnitMap::new(),
                },
                _ => Ty::Scalar {
                    base: "i64".to_string(),
                    unit: UnitMap::new(),
                },
            },
        };
        let bool_ty = Ty::Named {
            name: "bool".to_string(),
        };
        for st in &tp.stages {
            match st {
                TransducerStage::Filter { param, pred, span }
                | TransducerStage::TakeWhile { param, pred, span }
                | TransducerStage::DropWhile { param, pred, span } => {
                    let mut cscope = scope.clone();
                    cscope.insert(
                        param.clone(),
                        VarBinding {
                            ty: cur_elem.clone(),
                            is_mutable: false,
                            is_ghost: ctx.in_ghost,
                            owned_linear: false,
                            consumed_at: None,
                            decl_span: *span,
                        },
                    );
                    let pty = self.check_expr(pred, &mut cscope, ctx);
                    self.verify_assignable(&bool_ty, &pty, pred.span());
                }
                TransducerStage::Map { param, body, span } => {
                    let mut cscope = scope.clone();
                    cscope.insert(
                        param.clone(),
                        VarBinding {
                            ty: cur_elem.clone(),
                            is_mutable: false,
                            is_ghost: ctx.in_ghost,
                            owned_linear: false,
                            consumed_at: None,
                            decl_span: *span,
                        },
                    );
                    cur_elem = self.check_expr(body, &mut cscope, ctx);
                }
            }
        }
        match &tp.term {
            TransducerTerm::Fold {
                init,
                acc_param,
                elem_param,
                body,
                span,
            } => {
                let init_ty = self.check_expr(init, scope, ctx);
                let mut cscope = scope.clone();
                cscope.insert(
                    acc_param.clone(),
                    VarBinding {
                        ty: init_ty.clone(),
                        is_mutable: false,
                        is_ghost: ctx.in_ghost,
                        owned_linear: false,
                        consumed_at: None,
                        decl_span: *span,
                    },
                );
                cscope.insert(
                    elem_param.clone(),
                    VarBinding {
                        ty: cur_elem,
                        is_mutable: false,
                        is_ghost: ctx.in_ghost,
                        owned_linear: false,
                        consumed_at: None,
                        decl_span: *span,
                    },
                );
                let bty = self.check_expr(body, &mut cscope, ctx);
                self.verify_assignable(&init_ty, &bty, body.span());
                init_ty
            }
            TransducerTerm::Sum(_) => cur_elem,
            TransducerTerm::Count(_) => Ty::Scalar {
                base: "i64".to_string(),
                unit: UnitMap::new(),
            },
            TransducerTerm::Any { param, pred, span }
            | TransducerTerm::All { param, pred, span } => {
                let mut cscope = scope.clone();
                cscope.insert(
                    param.clone(),
                    VarBinding {
                        ty: cur_elem,
                        is_mutable: false,
                        is_ghost: ctx.in_ghost,
                        owned_linear: false,
                        consumed_at: None,
                        decl_span: *span,
                    },
                );
                let pty = self.check_expr(pred, &mut cscope, ctx);
                self.verify_assignable(&bool_ty, &pty, pred.span());
                bool_ty
            }
        }
    }

    fn check_envelope_call(
        &mut self,
        caller_name: &str,
        caller: &EnvelopeSpec,
        callee_name: &str,
        callee_sig: &FnSigInfo,
        span: Span,
    ) {
        let callee = &callee_sig.envelope;
        if let (Some(c), Some(k)) = (caller.watts, callee.watts) {
            if k > c {
                self.diagnostics.push(Diagnostic::error(
                    "E0414",
                    format!(
                        "power envelope exceeded: `{caller_name}` allows `{c} W`, but `{callee_name}` requires `{k} W`"
                    ),
                    span,
                ));
            }
        }
        if let (Some(c), Some(k)) = (caller.joules, callee.joules) {
            if k > c {
                self.diagnostics.push(Diagnostic::error(
                    "E0414",
                    format!(
                        "energy envelope exceeded: `{caller_name}` allows `{c} J`, but `{callee_name}` requires `{k} J`"
                    ),
                    span,
                ));
            }
        }
        if let (Some(c), Some(k)) = (caller.max_temp_k, callee.max_temp_k) {
            if k > c {
                self.diagnostics.push(Diagnostic::error(
                    "E0414",
                    format!(
                        "thermal envelope exceeded: `{caller_name}` ceiling is `{c} K`, but `{callee_name}` requires `{k} K`"
                    ),
                    span,
                ));
            }
        }
        if let (Some(c), Some(k)) = (caller.max_stack_bytes, callee.max_stack_bytes) {
            if k > c {
                self.diagnostics.push(Diagnostic::error(
                    "E0414",
                    format!(
                        "stack envelope exceeded: `{caller_name}` allows `{c} B`, but `{callee_name}` requires `{k} B`"
                    ),
                    span,
                ));
            }
        }
        if let (Some(c), Some(k)) = (caller.max_tokens, callee.max_tokens) {
            if k > c {
                self.diagnostics.push(Diagnostic::error(
                    "E0414",
                    format!(
                        "token envelope exceeded: `{caller_name}` allows `{c}` tokens, but `{callee_name}` requires `{k}`"
                    ),
                    span,
                ));
            }
        }
        if caller.max_tokens == Some(0) && callee_sig.effects.contains("Infer") {
            self.diagnostics.push(Diagnostic::error(
                "E0414",
                format!(
                    "token envelope exceeded: `@envelope(max_tokens: 0)` function `{caller_name}` cannot call `!Infer` function `{callee_name}`"
                ),
                span,
            ));
        }
        if let (Some(limit_us), Some(k_us)) = (caller.effective_time_ceiling_us(), callee.wcet_us) {
            if k_us > limit_us {
                self.diagnostics.push(Diagnostic::error(
                    "E0414",
                    format!(
                        "timing envelope exceeded: `{caller_name}` allows `{limit_us:.1} us`, but `{callee_name}` requires `{k_us:.1} us`"
                    ),
                    span,
                ));
            }
        }
    }
}

#[derive(Debug, Clone, Default)]
struct EnvelopeSpec {
    has_wcet: bool,
    wcet_us: Option<f64>,
    has_zero_heap: bool,
    watts: Option<f64>,
    joules: Option<f64>,
    max_temp_k: Option<f64>,
    max_stack_bytes: Option<i64>,
    max_tokens: Option<i64>,
    strict_determinism: bool,
    rate_hz: Option<f64>,
}

impl EnvelopeSpec {
    fn period_us(&self) -> Option<f64> {
        self.rate_hz
            .filter(|&hz| hz > 0.0)
            .map(|hz| 1_000_000.0 / hz)
    }

    fn effective_time_ceiling_us(&self) -> Option<f64> {
        match (self.wcet_us, self.period_us()) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    }
}

#[derive(Debug, Clone)]
struct FnCheckCtx {
    fn_name: String,
    expected_ret: Ty,
    expected_expr_ty: Option<Ty>,
    ensures_summary: Option<String>,
    caller_effects: BTreeSet<String>,
    has_wcet: bool,
    has_zero_heap: bool,
    is_total: bool,
    in_loop: bool,
    loop_labels: Vec<Option<String>>,
    in_ghost: bool,
    is_enclave: bool,
    authorize_role: Option<String>,
    envelope: EnvelopeSpec,
}

fn format_ty_for_agent(ty: &Ty) -> String {
    match ty {
        Ty::Unknown => "_".to_string(),
        Ty::UnitVoid => "()".to_string(),
        Ty::Never => "never".to_string(),
        Ty::Scalar { base, unit } => {
            if unit.is_empty() {
                base.clone()
            } else {
                let mut pos = Vec::new();
                let mut neg = Vec::new();
                for (u, &e) in unit {
                    if e > 1 {
                        pos.push(format!("{u}^{e}"));
                    } else if e == 1 {
                        pos.push(u.clone());
                    } else if e == -1 {
                        neg.push(u.clone());
                    } else if e < -1 {
                        neg.push(format!("{u}^{}", -e));
                    }
                }
                let lhs = if pos.is_empty() {
                    "1".to_string()
                } else {
                    pos.join(" * ")
                };
                if neg.is_empty() {
                    format!("{base}[{lhs}]")
                } else {
                    format!("{base}[{lhs} / {}]", neg.join(" * "))
                }
            }
        }
        Ty::Fixed { bits, frac, .. } => format!("Fixed[{bits}, {frac}]"),
        Ty::Complex { elem } => format!("Complex[{elem}]"),
        Ty::Quaternion { elem } => format!("Quaternion[{elem}]"),
        Ty::Named { name } => name.clone(),
        Ty::DynTrait { name } => format!("dyn {name}"),
        Ty::Linear { name } => format!("~{}", format_typestate_name(name)),
        Ty::Claim(inner) => format!("Claim[{}]", format_ty_for_agent(inner)),
        Ty::Untrusted(inner) => format!("Untrusted[{}]", format_ty_for_agent(inner)),
        Ty::Secret(inner) => format!("Secret[{}]", format_ty_for_agent(inner)),
        Ty::Option(inner) => format!("Option[{}]", format_ty_for_agent(inner)),
        Ty::Result(ok, err) => format!(
            "Result[{}, {}]",
            format_ty_for_agent(ok),
            format_ty_for_agent(err)
        ),
        Ty::Tuple(elems) => format!(
            "({})",
            elems
                .iter()
                .map(format_ty_for_agent)
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Ty::Array { elem, len } => match len {
            Some(n) => format!("[{n}]{}", format_ty_for_agent(elem)),
            None => format!("[]{}", format_ty_for_agent(elem)),
        },
        Ty::Slice { elem } => format!("Slice[{}]", format_ty_for_agent(elem)),
        Ty::BoundedVec { elem, cap } => {
            format!("BoundedVec[{}, {cap}]", format_ty_for_agent(elem))
        }
        Ty::Fin { bound } => format!("Fin[{bound}]"),
        Ty::Simd { elem, lanes } => format!("Simd[{elem}, {lanes}]"),
        Ty::Grid { elem, rows, cols } => {
            format!("Grid[{}, {rows}, {cols}]", format_ty_for_agent(elem))
        }
        Ty::EnumArray { enum_name, elem } => {
            format!("[{enum_name}]{}", format_ty_for_agent(elem))
        }
        Ty::BitSet { enum_name } => format!("BitSet[{enum_name}]"),
        Ty::Pose { from, to, .. } => format!("Pose[{from} -> {to}]"),
        Ty::SpatialVec { kind, space, .. } => format!("{kind}[{space}]"),
        Ty::Tensor { dtype, shape } => format!("Tensor[{dtype}, [{}]]", shape.join(", ")),
    }
}

fn fmt_contract_brief_for_agent(e: &Expr) -> String {
    match e {
        Expr::IntLit { value, .. } => value.to_string(),
        Expr::FloatLit { value, .. } => format!("{value}"),
        Expr::BoolLit { value, .. } => value.to_string(),
        Expr::Path { segments, .. } => segments.join("."),
        Expr::FieldAccess {
            receiver, field, ..
        } => format!("{}.{field}", fmt_contract_brief_for_agent(receiver)),
        Expr::UnaryNeg { inner, .. } => format!("-{}", fmt_contract_brief_for_agent(inner)),
        Expr::UnaryNot { inner, .. } => format!("!{}", fmt_contract_brief_for_agent(inner)),
        Expr::Closure { params, body, .. } => {
            format!(
                "|{}| {}",
                params.join(", "),
                fmt_contract_brief_for_agent(body)
            )
        }
        Expr::Binary { op, lhs, rhs, .. } => {
            let sym = match op {
                BinOp::Add => "+",
                BinOp::Sub => "-",
                BinOp::Mul => "*",
                BinOp::Div => "/",
                BinOp::Rem => "%",
                BinOp::Eq => "==",
                BinOp::NotEq => "!=",
                BinOp::Lt => "<",
                BinOp::LtEq => "<=",
                BinOp::Gt => ">",
                BinOp::GtEq => ">=",
                BinOp::And => "&&",
                BinOp::Or => "||",
                _ => "?",
            };
            format!(
                "{} {sym} {}",
                fmt_contract_brief_for_agent(lhs),
                fmt_contract_brief_for_agent(rhs)
            )
        }
        Expr::Call { callee, args, .. } => {
            let a = args
                .iter()
                .map(|x| fmt_contract_brief_for_agent(&x.expr))
                .collect::<Vec<_>>()
                .join(", ");
            format!("{}({a})", fmt_contract_brief_for_agent(callee))
        }
        _ => "<expr>".to_string(),
    }
}

fn extract_authorize_role(attrs: &[Attribute]) -> Option<String> {
    for a in attrs {
        if a.name == "authorize" {
            if let Some((_, expr)) = a.args.first() {
                match expr {
                    Expr::Path { segments, .. } if !segments.is_empty() => {
                        return Some(segments.join("."));
                    }
                    Expr::StringLit { value, .. } => {
                        return Some(value.clone());
                    }
                    _ => {}
                }
            }
        }
    }
    None
}

fn expr_to_num_and_unit(v: &Expr) -> Option<(f64, Option<&str>)> {
    match v {
        Expr::IntLit { value, unit, .. } => Some((*value as f64, unit.as_deref())),
        Expr::FloatLit { value, unit, .. } => Some((*value, unit.as_deref())),
        _ => None,
    }
}

fn parse_envelope_spec(attrs: &[Attribute]) -> EnvelopeSpec {
    let mut spec = EnvelopeSpec::default();
    for a in attrs {
        if a.name == "envelope" {
            for (k, v) in &a.args {
                match k.as_deref() {
                    Some("wcet") => {
                        spec.has_wcet = true;
                        if let Some((val, unit)) = expr_to_num_and_unit(v) {
                            let us = match unit {
                                Some("ns") => val * 1e-3,
                                Some("ms") => val * 1_000.0,
                                Some("s") => val * 1_000_000.0,
                                _ => val, // default us
                            };
                            spec.wcet_us = Some(us);
                        }
                    }
                    Some("max_heap") => {
                        if let Expr::IntLit { value: 0, .. } = v {
                            spec.has_zero_heap = true;
                        }
                    }
                    Some("watts") => {
                        if let Some((val, unit)) = expr_to_num_and_unit(v) {
                            let w = match unit {
                                Some("mW") => val * 1e-3,
                                Some("kW") => val * 1_000.0,
                                _ => val,
                            };
                            spec.watts = Some(w);
                        }
                    }
                    Some("joules") => {
                        if let Some((val, unit)) = expr_to_num_and_unit(v) {
                            let j = match unit {
                                Some("mJ") => val * 1e-3,
                                Some("kJ") => val * 1_000.0,
                                _ => val,
                            };
                            spec.joules = Some(j);
                        }
                    }
                    Some("max_temp") => {
                        if let Some((val, _)) = expr_to_num_and_unit(v) {
                            spec.max_temp_k = Some(val);
                        }
                    }
                    Some("max_stack") => {
                        if let Some((val, unit)) = expr_to_num_and_unit(v) {
                            let bytes = match unit {
                                Some("KB") => (val * 1024.0) as i64,
                                Some("MB") => (val * 1024.0 * 1024.0) as i64,
                                _ => val as i64,
                            };
                            spec.max_stack_bytes = Some(bytes);
                        }
                    }
                    Some("max_tokens") => {
                        if let Some((val, _)) = expr_to_num_and_unit(v) {
                            spec.max_tokens = Some(val as i64);
                        }
                    }
                    Some("determinism") => {
                        if let Expr::Path { segments, .. } = v {
                            if segments.first().map(String::as_str) == Some("strict") {
                                spec.strict_determinism = true;
                            }
                        }
                    }
                    _ => {}
                }
            }
        } else if a.name == "rate" {
            for (k, v) in &a.args {
                if k.is_none() || k.as_deref() == Some("hz") {
                    if let Some((val, unit)) = expr_to_num_and_unit(v) {
                        let hz = match unit {
                            Some("kHz") => val * 1_000.0,
                            _ => val,
                        };
                        spec.rate_hz = Some(hz);
                    }
                }
            }
        } else if a.name == "isr" {
            spec.has_zero_heap = true;
        }
    }
    spec
}

fn collect_profiles(attrs: &[Attribute]) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for a in attrs {
        if a.name == "profile" {
            for (_, v) in &a.args {
                if let Expr::Path { segments, .. } = v {
                    if let Some(p) = segments.first() {
                        out.insert(p.clone());
                    }
                }
            }
        }
    }
    out
}

fn combine_units(lhs: &UnitMap, rhs: &UnitMap, rhs_sign: i32) -> UnitMap {
    let mut out = lhs.clone();
    for (u, exp) in rhs {
        let entry = out.entry(u.clone()).or_insert(0);
        *entry += rhs_sign * (*exp);
    }
    out.retain(|_, v| *v != 0);
    out
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ProjSeg {
    Field(String),
    IndexConst(i64),
    IndexDynamic,
}

#[derive(Debug, Clone)]
struct PlacePath {
    root: String,
    segs: Vec<ProjSeg>,
    display: String,
}

fn extract_place_path(expr: &Expr) -> Option<PlacePath> {
    match expr {
        Expr::Path { segments, .. } if !segments.is_empty() => {
            let root = segments[0].clone();
            let segs = segments[1..].iter().cloned().map(ProjSeg::Field).collect();
            Some(PlacePath {
                root,
                segs,
                display: segments.join("."),
            })
        }
        Expr::FieldAccess {
            receiver, field, ..
        } => {
            let mut base = extract_place_path(receiver)?;
            base.segs.push(ProjSeg::Field(field.clone()));
            base.display.push('.');
            base.display.push_str(field);
            Some(base)
        }
        Expr::Index {
            receiver, index, ..
        } => {
            let mut base = extract_place_path(receiver)?;
            match index.as_ref() {
                Expr::IntLit { value, .. } => {
                    base.segs.push(ProjSeg::IndexConst(*value));
                    base.display.push_str(&format!("[{value}]"));
                }
                Expr::Path { segments, .. } => {
                    base.segs.push(ProjSeg::IndexDynamic);
                    base.display.push_str(&format!("[{}]", segments.join(".")));
                }
                _ => {
                    base.segs.push(ProjSeg::IndexDynamic);
                    base.display.push_str("[*]");
                }
            }
            Some(base)
        }
        _ => None,
    }
}

fn eval_static_const_i64(expr: &Expr, env: &BTreeMap<String, i64>) -> Option<i64> {
    match expr {
        Expr::IntLit { value, .. } => Some(*value),
        Expr::BoolLit { value, .. } => Some(i64::from(*value)),
        Expr::Path { segments, .. } if segments.len() == 1 => env.get(&segments[0]).copied(),
        Expr::UnaryNeg { inner, .. } => eval_static_const_i64(inner, env)?.checked_neg(),
        Expr::Binary { op, lhs, rhs, .. } => {
            let l = eval_static_const_i64(lhs, env)?;
            let r = eval_static_const_i64(rhs, env)?;
            match op {
                BinOp::Add => l.checked_add(r),
                BinOp::Sub => l.checked_sub(r),
                BinOp::Mul => l.checked_mul(r),
                BinOp::Div => {
                    if r == 0 {
                        None
                    } else {
                        l.checked_div(r)
                    }
                }
                BinOp::Rem => {
                    if r == 0 {
                        None
                    } else {
                        l.checked_rem(r)
                    }
                }
                BinOp::BitAnd => Some(l & r),
                BinOp::BitOr => Some(l | r),
                BinOp::BitXor => Some(l ^ r),
                BinOp::Shl => Some(l.wrapping_shl(r as u32)),
                BinOp::Shr => Some(l.wrapping_shr(r as u32)),
                _ => None,
            }
        }
        _ => None,
    }
}

fn eval_static_const_bool(expr: &Expr, env: &BTreeMap<String, i64>) -> Option<bool> {
    match expr {
        Expr::BoolLit { value, .. } => Some(*value),
        Expr::UnaryNot { inner, .. } => Some(!eval_static_const_bool(inner, env)?),
        Expr::Binary { op, lhs, rhs, .. } => match op {
            BinOp::And => {
                Some(eval_static_const_bool(lhs, env)? && eval_static_const_bool(rhs, env)?)
            }
            BinOp::Or => {
                Some(eval_static_const_bool(lhs, env)? || eval_static_const_bool(rhs, env)?)
            }
            BinOp::Eq | BinOp::NotEq | BinOp::Lt | BinOp::LtEq | BinOp::Gt | BinOp::GtEq => {
                let l = eval_static_const_i64(lhs, env)?;
                let r = eval_static_const_i64(rhs, env)?;
                Some(match op {
                    BinOp::Eq => l == r,
                    BinOp::NotEq => l != r,
                    BinOp::Lt => l < r,
                    BinOp::LtEq => l <= r,
                    BinOp::Gt => l > r,
                    BinOp::GtEq => l >= r,
                    _ => unreachable!(),
                })
            }
            _ => None,
        },
        _ => None,
    }
}

fn collect_declared_and_used_locals(
    stmts: &[Stmt],
    declared: &mut Vec<(String, Span)>,
    used: &mut BTreeSet<String>,
) {
    fn visit_expr(e: &Expr, declared: &mut Vec<(String, Span)>, used: &mut BTreeSet<String>) {
        match e {
            Expr::Path { segments, .. } if !segments.is_empty() => {
                used.insert(segments[0].clone());
            }
            Expr::ArrayLit { elements, .. } | Expr::Tuple { elements, .. } => {
                for el in elements {
                    visit_expr(el, declared, used);
                }
            }
            Expr::StructInit { fields, base, .. } => {
                if let Some(b) = base {
                    visit_expr(b, declared, used);
                }
                for (_, fe) in fields {
                    visit_expr(fe, declared, used);
                }
            }
            Expr::EnumArrayLit { entries, .. } => {
                for (_, fe, _) in entries {
                    visit_expr(fe, declared, used);
                }
            }
            Expr::BitPack { segments, .. } => {
                for (fe, _, _) in segments {
                    visit_expr(fe, declared, used);
                }
            }
            Expr::Call { callee, args, .. } => {
                visit_expr(callee, declared, used);
                for a in args {
                    visit_expr(&a.expr, declared, used);
                }
            }
            Expr::MethodCall { receiver, args, .. } => {
                visit_expr(receiver, declared, used);
                for a in args {
                    visit_expr(&a.expr, declared, used);
                }
            }
            Expr::FieldAccess { receiver, .. } => visit_expr(receiver, declared, used),
            Expr::Index {
                receiver, index, ..
            } => {
                visit_expr(receiver, declared, used);
                visit_expr(index, declared, used);
            }
            Expr::Try { inner, .. }
            | Expr::UnaryNeg { inner, .. }
            | Expr::UnaryNot { inner, .. } => visit_expr(inner, declared, used),
            Expr::Binary { lhs, rhs, .. } => {
                visit_expr(lhs, declared, used);
                visit_expr(rhs, declared, used);
            }
            Expr::Closure { body, .. } => visit_expr(body, declared, used),
            Expr::IfExpr {
                cond,
                then_expr,
                else_expr,
                ..
            } => {
                visit_expr(cond, declared, used);
                visit_expr(then_expr, declared, used);
                visit_expr(else_expr, declared, used);
            }
            Expr::MatchExpr {
                scrutinee, arms, ..
            } => {
                visit_expr(scrutinee, declared, used);
                for arm in arms {
                    if let Some(g) = &arm.guard {
                        visit_expr(g, declared, used);
                    }
                    collect_declared_and_used_locals(&arm.body, declared, used);
                }
            }
            Expr::OrElse { expr, fallback, .. } => {
                visit_expr(expr, declared, used);
                collect_declared_and_used_locals(fallback, declared, used);
            }
            Expr::Handle {
                expr,
                arms,
                handler,
                ..
            } => {
                visit_expr(expr, declared, used);
                for a in arms {
                    visit_expr(&a.body, declared, used);
                }
                if let Some(h) = handler {
                    visit_expr(h, declared, used);
                }
            }
            _ => {}
        }
    }

    for s in stmts {
        match s {
            Stmt::Let {
                is_ghost,
                name,
                init,
                span,
                ..
            } => {
                visit_expr(init, declared, used);
                if !*is_ghost {
                    declared.push((name.clone(), *span));
                }
            }
            Stmt::ArrayLet {
                names, init, span, ..
            } => {
                visit_expr(init, declared, used);
                for n in names {
                    if n != "_" {
                        declared.push((n.clone(), *span));
                    }
                }
            }
            Stmt::BitLet { segments, init, .. } => {
                visit_expr(init, declared, used);
                for (n, _, sp) in segments {
                    if n != "_" {
                        declared.push((n.clone(), *sp));
                    }
                }
            }
            Stmt::Calc {
                start_expr, steps, ..
            } => {
                visit_expr(start_expr, declared, used);
                for (_, e, _) in steps {
                    visit_expr(e, declared, used);
                }
            }
            Stmt::Assign { target, value, .. } => {
                used.insert(target.split('.').next().unwrap_or(target).to_string());
                visit_expr(value, declared, used);
            }
            Stmt::IndexAssign {
                target,
                index,
                value,
                ..
            } => {
                used.insert(target.clone());
                visit_expr(index, declared, used);
                visit_expr(value, declared, used);
            }
            Stmt::MultiIndexAssign {
                target,
                indices,
                value,
                ..
            } => {
                used.insert(target.clone());
                for idx in indices {
                    visit_expr(idx, declared, used);
                }
                visit_expr(value, declared, used);
            }
            Stmt::DynamicFieldAssign { target, value, .. } => {
                used.insert(target.clone());
                visit_expr(value, declared, used);
            }
            Stmt::Expr { expr, .. }
            | Stmt::Defer { expr, .. }
            | Stmt::ErrDefer { expr, .. }
            | Stmt::OkDefer { expr, .. } => visit_expr(expr, declared, used),
            Stmt::Return { expr: Some(e), .. } => visit_expr(e, declared, used),
            Stmt::If {
                cond,
                then_body,
                else_body,
                ..
            } => {
                visit_expr(cond, declared, used);
                collect_declared_and_used_locals(then_body, declared, used);
                collect_declared_and_used_locals(else_body, declared, used);
            }
            Stmt::While { cond, body, .. } => {
                visit_expr(cond, declared, used);
                collect_declared_and_used_locals(body, declared, used);
            }
            Stmt::ForRange {
                start, end, body, ..
            } => {
                visit_expr(start, declared, used);
                visit_expr(end, declared, used);
                collect_declared_and_used_locals(body, declared, used);
            }
            Stmt::ForIn { iter, body, .. } => {
                visit_expr(iter, declared, used);
                collect_declared_and_used_locals(body, declared, used);
            }
            Stmt::Match {
                scrutinee, arms, ..
            } => {
                visit_expr(scrutinee, declared, used);
                for arm in arms {
                    if let Some(g) = &arm.guard {
                        visit_expr(g, declared, used);
                    }
                    collect_declared_and_used_locals(&arm.body, declared, used);
                }
            }
            Stmt::GhostBlock { body, .. } => {
                collect_declared_and_used_locals(body, declared, used);
            }
            _ => {}
        }
    }
}

fn place_paths_may_overlap(a: &PlacePath, b: &PlacePath) -> bool {
    if a.root != b.root {
        return false;
    }
    for (sa, sb) in a.segs.iter().zip(b.segs.iter()) {
        match (sa, sb) {
            (ProjSeg::Field(f1), ProjSeg::Field(f2)) if f1 != f2 => return false,
            (ProjSeg::IndexConst(i1), ProjSeg::IndexConst(i2)) if i1 != i2 => return false,
            _ => {}
        }
    }
    true
}

/// Static worst-case execution time (WCET) cycle estimator (1 GHz baseline = 1000 cycles/us).
/// Sums worst-case path ALU/FPU/branch/call costs and multiplies bounded `for` loop bodies
/// by their static trip counts; `ghost` blocks cost 0 cycles.
pub fn estimate_stmts_wcet_cycles(stmts: &[Stmt]) -> u64 {
    let mut total: u64 = 0;
    for st in stmts {
        total = total.saturating_add(estimate_stmt_cycles(st));
    }
    total
}

fn estimate_stmt_cycles(st: &Stmt) -> u64 {
    match st {
        Stmt::GhostBlock { .. } | Stmt::Calc { .. } => 0,
        Stmt::Let { init, .. }
        | Stmt::TupleLet { init, .. }
        | Stmt::ArrayLet { init, .. }
        | Stmt::BitLet { init, .. } => 1 + estimate_expr_cycles(init),
        Stmt::Assign { value, .. } => 1 + estimate_expr_cycles(value),
        Stmt::IndexAssign { index, value, .. } => {
            2 + estimate_expr_cycles(index) + estimate_expr_cycles(value)
        }
        Stmt::MultiIndexAssign { indices, value, .. } => {
            3 + indices.iter().map(estimate_expr_cycles).sum::<u64>() + estimate_expr_cycles(value)
        }
        Stmt::DynamicFieldAssign { value, .. } => 1 + estimate_expr_cycles(value),
        Stmt::Return { expr, .. } => 2 + expr.as_ref().map_or(0, |e| estimate_expr_cycles(e)),
        Stmt::Defer { expr, .. }
        | Stmt::ErrDefer { expr, .. }
        | Stmt::OkDefer { expr, .. }
        | Stmt::Expr { expr, .. } => estimate_expr_cycles(expr),
        Stmt::StaticIf { .. } | Stmt::StaticFor { .. } => 0,
        Stmt::Guard {
            cond, else_body, ..
        } => 2 + estimate_expr_cycles(cond) + estimate_stmts_wcet_cycles(else_body),
        Stmt::Break { .. } | Stmt::Continue { .. } => 1,
        Stmt::If {
            cond,
            then_body,
            else_body,
            ..
        } => {
            let tc = estimate_stmts_wcet_cycles(then_body);
            let ec = estimate_stmts_wcet_cycles(else_body);
            2 + estimate_expr_cycles(cond) + tc.max(ec)
        }
        Stmt::While { cond, body, .. } => {
            let iter_cost = 2 + estimate_expr_cycles(cond) + estimate_stmts_wcet_cycles(body);
            iter_cost.saturating_mul(16)
        }
        Stmt::ForRange {
            start,
            end,
            inclusive,
            body,
            ..
        } => {
            let trips: u64 = match (
                eval_static_const_i64(start, &BTreeMap::new()),
                eval_static_const_i64(end, &BTreeMap::new()),
            ) {
                (Some(lo), Some(hi)) => {
                    let span = if *inclusive { hi - lo + 1 } else { hi - lo };
                    span.max(0) as u64
                }
                _ => 16,
            };
            let iter_cost = 2 + estimate_stmts_wcet_cycles(body);
            trips.saturating_mul(iter_cost)
        }
        Stmt::ForIn { iter, body, .. } => {
            let trips: u64 = match iter.as_ref() {
                Expr::ArrayLit { elements, .. } => elements.len() as u64,
                Expr::EnumArrayLit { entries, .. } => entries.len() as u64,
                _ => 16,
            };
            trips.saturating_mul(2 + estimate_stmts_wcet_cycles(body))
        }
        Stmt::Match {
            scrutinee, arms, ..
        } => {
            let max_arm = arms
                .iter()
                .map(|a| {
                    a.guard.as_ref().map_or(0, |g| estimate_expr_cycles(g))
                        + estimate_stmts_wcet_cycles(&a.body)
                })
                .max()
                .unwrap_or(0);
            2 + estimate_expr_cycles(scrutinee) + max_arm
        }
    }
}

fn estimate_expr_cycles(expr: &Expr) -> u64 {
    match expr {
        Expr::IntLit { .. }
        | Expr::FloatLit { .. }
        | Expr::CharLit { .. }
        | Expr::StringLit { .. }
        | Expr::BoolLit { .. }
        | Expr::Path { .. }
        | Expr::EmbedFile { .. }
        | Expr::IndexDollar { .. } => 1,
        Expr::DynamicField { receiver, .. } => 1 + estimate_expr_cycles(receiver),
        Expr::MultiIndex {
            receiver, indices, ..
        } => {
            3 + estimate_expr_cycles(receiver)
                + indices.iter().map(estimate_expr_cycles).sum::<u64>()
        }
        Expr::Slice {
            receiver,
            start,
            end,
            ..
        } => {
            2 + estimate_expr_cycles(receiver)
                + estimate_expr_cycles(start)
                + estimate_expr_cycles(end)
        }
        Expr::UnaryNeg { inner, .. } | Expr::UnaryNot { inner, .. } | Expr::Try { inner, .. } => {
            1 + estimate_expr_cycles(inner)
        }
        Expr::Binary { op, lhs, rhs, .. } => {
            let op_cost = match op {
                BinOp::Mul => 3,
                BinOp::Div | BinOp::Rem => 12,
                _ => 1,
            };
            op_cost + estimate_expr_cycles(lhs) + estimate_expr_cycles(rhs)
        }
        Expr::Call { callee, args, .. } => {
            let is_ghost = matches!(
                callee.as_ref(),
                Expr::Path { segments, .. } if segments.len() == 1 && segments[0] == "ghost_assert"
            );
            if is_ghost {
                return 0;
            }
            let arg_cost: u64 = args.iter().map(|a| estimate_expr_cycles(&a.expr)).sum();
            8 + arg_cost
        }
        Expr::MethodCall { receiver, args, .. } => {
            let arg_cost: u64 = args.iter().map(|a| estimate_expr_cycles(&a.expr)).sum();
            8 + estimate_expr_cycles(receiver) + arg_cost
        }
        Expr::FieldAccess { receiver, .. } => 1 + estimate_expr_cycles(receiver),
        Expr::Index {
            receiver, index, ..
        } => 2 + estimate_expr_cycles(receiver) + estimate_expr_cycles(index),
        Expr::IfExpr {
            cond,
            then_expr,
            else_expr,
            ..
        } => {
            2 + estimate_expr_cycles(cond)
                + estimate_expr_cycles(then_expr).max(estimate_expr_cycles(else_expr))
        }
        Expr::MatchExpr {
            scrutinee, arms, ..
        } => {
            let max_arm = arms
                .iter()
                .map(|a| estimate_stmts_wcet_cycles(&a.body))
                .max()
                .unwrap_or(0);
            2 + estimate_expr_cycles(scrutinee) + max_arm
        }
        Expr::ArrayLit { elements, .. } | Expr::Tuple { elements, .. } => {
            elements.iter().map(estimate_expr_cycles).sum()
        }
        Expr::StructInit { fields, base, .. } => {
            base.as_ref().map_or(0, |b| estimate_expr_cycles(b))
                + fields
                    .iter()
                    .map(|(_, e)| estimate_expr_cycles(e))
                    .sum::<u64>()
        }
        Expr::EnumArrayLit { entries, .. } => entries
            .iter()
            .map(|(_, e, _)| estimate_expr_cycles(e))
            .sum(),
        Expr::BitPack { segments, .. } => segments
            .iter()
            .map(|(e, _, _)| 2 + estimate_expr_cycles(e))
            .sum(),
        Expr::InferredVariant { payload, .. } => {
            1 + payload.as_ref().map_or(0, |p| estimate_expr_cycles(p))
        }
        Expr::Block { stmts, .. } => estimate_stmts_wcet_cycles(stmts),
        Expr::Closure { body, .. } => estimate_expr_cycles(body),
        Expr::Handle { expr, .. } => 4 + estimate_expr_cycles(expr),
        Expr::OrElse { expr, fallback, .. } => {
            2 + estimate_expr_cycles(expr) + estimate_stmts_wcet_cycles(fallback)
        }
    }
}

pub fn parse_arb_int_type(base: &str) -> Option<(bool, u32)> {
    match base {
        "usize" => return Some((false, 64)),
        "isize" => return Some((true, 64)),
        "u128" => return Some((false, 128)),
        "i128" => return Some((true, 128)),
        _ => {}
    }
    let (signed, digits) = if let Some(d) = base.strip_prefix('u') {
        (false, d)
    } else {
        (true, base.strip_prefix('i')?)
    };
    if digits.is_empty()
        || (digits.len() > 1 && digits.starts_with('0'))
        || !digits.chars().all(|c| c.is_ascii_digit())
    {
        return None;
    }
    let bits = digits.parse::<u32>().ok()?;
    if (1..=64).contains(&bits) {
        Some((signed, bits))
    } else {
        None
    }
}

fn looks_like_invalid_arb_int(name: &str) -> bool {
    let digits = if let Some(d) = name.strip_prefix('u') {
        d
    } else if let Some(d) = name.strip_prefix('i') {
        d
    } else {
        return false;
    };
    !digits.is_empty()
        && digits.chars().all(|c| c.is_ascii_digit())
        && parse_arb_int_type(name).is_none()
}

fn format_typestate_name(name: &str) -> String {
    if let Some((base, state)) = name.split_once("__") {
        format!("{base}[{state}]")
    } else {
        name.to_string()
    }
}

fn scalar_compatible_with_complex(complex_elem: &str, scalar_base: &str) -> bool {
    match complex_elem {
        "f64" | "f32" => matches!(scalar_base, "f64" | "f32"),
        "i64" | "i32" => parse_arb_int_type(scalar_base).is_some(),
        _ => false,
    }
}

fn expr_diverges(expr: &Expr, fns: &BTreeMap<String, FnSigInfo>) -> bool {
    match expr {
        Expr::Call { callee, .. } => {
            if let Expr::Path { segments, .. } = callee.as_ref() {
                if segments.len() == 1 {
                    if segments[0] == "unreachable" {
                        return true;
                    }
                    if let Some(sig) = fns.get(&segments[0]) {
                        return matches!(sig.ret, Ty::Never);
                    }
                }
            }
            false
        }
        Expr::IfExpr {
            then_expr,
            else_expr,
            ..
        } => expr_diverges(then_expr, fns) && expr_diverges(else_expr, fns),
        Expr::Block { stmts, .. } => stmts_always_diverge(stmts, fns),
        _ => false,
    }
}

fn stmts_always_diverge(stmts: &[Stmt], fns: &BTreeMap<String, FnSigInfo>) -> bool {
    for st in stmts {
        match st {
            Stmt::Return { expr: Some(e), .. } => {
                if expr_diverges(e, fns) {
                    return true;
                }
            }
            Stmt::Expr { expr, .. } => {
                if expr_diverges(expr, fns) {
                    return true;
                }
            }
            Stmt::If {
                then_body,
                else_body,
                ..
            } if !else_body.is_empty()
                && stmts_always_diverge(then_body, fns)
                && stmts_always_diverge(else_body, fns) =>
            {
                return true;
            }
            Stmt::While { cond, .. }
                if matches!(cond.as_ref(), Expr::BoolLit { value: true, .. }) =>
            {
                return true;
            }
            Stmt::Match { arms, .. }
                if !arms.is_empty() && arms.iter().all(|a| stmts_always_diverge(&a.body, fns)) =>
            {
                return true;
            }
            _ => {}
        }
    }
    false
}

fn is_int_scalar_base(base: &str) -> bool {
    parse_arb_int_type(base).is_some()
}

pub fn bounded_int_min_max_i64(base: &str) -> Option<(i64, i64)> {
    let (signed, bits) = parse_arb_int_type(base)?;
    if signed {
        if bits == 64 {
            Some((i64::MIN, i64::MAX))
        } else if bits < 64 {
            let half = 1i64 << (bits - 1);
            Some((-half, half - 1))
        } else {
            None
        }
    } else if bits <= 62 {
        Some((0, (1i64 << bits) - 1))
    } else {
        None
    }
}

fn is_bounded_int_type_name(base: &str) -> bool {
    bounded_int_min_max_i64(base).is_some()
}

#[derive(Clone, Default)]
struct StaticEvalEnv {
    consts: BTreeMap<String, i64>,
    bool_consts: BTreeMap<String, bool>,
    unit_enums: BTreeMap<String, Vec<String>>,
    payload_enums: BTreeSet<String>,
    alias_bounds: BTreeMap<String, (i64, i64)>,
    struct_fields_ordered: BTreeMap<String, Vec<String>>,
}

fn eval_static_i64_ext(expr: &Expr, env: &StaticEvalEnv) -> Option<i64> {
    match expr {
        Expr::IntLit { value, .. } => Some(*value),
        Expr::CharLit { value, .. } => Some(i64::from(*value)),
        Expr::BoolLit { value, .. } => Some(i64::from(*value)),
        Expr::Path { segments, .. } if segments.len() == 1 => env
            .consts
            .get(&segments[0])
            .copied()
            .or_else(|| env.bool_consts.get(&segments[0]).copied().map(i64::from)),
        Expr::Path { segments, .. } if segments.len() == 2 => env
            .unit_enums
            .get(&segments[0])
            .and_then(|vs| vs.iter().position(|v| v == &segments[1]))
            .map(|idx| idx as i64),
        Expr::UnaryNeg { inner, .. } => eval_static_i64_ext(inner, env)?.checked_neg(),
        Expr::Call { callee, args, .. } if args.len() == 1 => {
            let Expr::Path { segments, .. } = callee.as_ref() else {
                return None;
            };
            if segments.len() != 1 {
                return None;
            }
            match segments[0].as_str() {
                "ord" => eval_static_i64_ext(&args[0].expr, env),
                "succ" => eval_static_i64_ext(&args[0].expr, env)?.checked_add(1),
                "pred" => eval_static_i64_ext(&args[0].expr, env)?.checked_sub(1),
                "low" | "high" => {
                    let is_low = segments[0] == "low";
                    match &args[0].expr {
                        Expr::Path { segments: tseg, .. } if tseg.len() == 1 => {
                            let tname = &tseg[0];
                            if let Some(vs) = env.unit_enums.get(tname) {
                                if vs.is_empty() {
                                    None
                                } else if is_low {
                                    Some(0)
                                } else {
                                    Some((vs.len() as i64) - 1)
                                }
                            } else if let Some(&(lo, hi)) = env.alias_bounds.get(tname) {
                                Some(if is_low { lo } else { hi })
                            } else if let Some((lo, hi)) = bounded_int_min_max_i64(tname) {
                                Some(if is_low { lo } else { hi })
                            } else {
                                None
                            }
                        }
                        Expr::ArrayLit { elements, .. } if !elements.is_empty() => {
                            Some(if is_low {
                                0
                            } else {
                                (elements.len() as i64) - 1
                            })
                        }
                        Expr::EnumArrayLit { entries, .. } if !entries.is_empty() => {
                            Some(if is_low {
                                0
                            } else {
                                (entries.len() as i64) - 1
                            })
                        }
                        _ => None,
                    }
                }
                "len" => match &args[0].expr {
                    Expr::ArrayLit { elements, .. } => Some(elements.len() as i64),
                    Expr::EnumArrayLit { entries, .. } => Some(entries.len() as i64),
                    Expr::StringLit { value, .. } => Some(value.len() as i64),
                    Expr::Path { segments: tseg, .. } if tseg.len() == 1 => {
                        env.unit_enums.get(&tseg[0]).map(|vs| vs.len() as i64)
                    }
                    _ => None,
                },
                "field_count" => match &args[0].expr {
                    Expr::Path { segments: tseg, .. } if tseg.len() == 1 => env
                        .struct_fields_ordered
                        .get(&tseg[0])
                        .map(|fs| fs.len() as i64),
                    _ => None,
                },
                _ => None,
            }
        }
        Expr::Binary { op, lhs, rhs, .. } => {
            let l = eval_static_i64_ext(lhs, env)?;
            let r = eval_static_i64_ext(rhs, env)?;
            match op {
                BinOp::Add => l.checked_add(r),
                BinOp::Sub => l.checked_sub(r),
                BinOp::Mul => l.checked_mul(r),
                BinOp::Div => (r != 0).then(|| l.checked_div(r)).flatten(),
                BinOp::Rem => (r != 0).then(|| l.checked_rem(r)).flatten(),
                BinOp::BitAnd => Some(l & r),
                BinOp::BitOr => Some(l | r),
                BinOp::BitXor => Some(l ^ r),
                BinOp::Shl => Some(l.wrapping_shl(r as u32)),
                BinOp::Shr => Some(l.wrapping_shr(r as u32)),
                _ => None,
            }
        }
        _ => None,
    }
}

fn eval_static_bool_ext(expr: &Expr, env: &StaticEvalEnv) -> Option<bool> {
    match expr {
        Expr::BoolLit { value, .. } => Some(*value),
        Expr::Path { segments, .. } if segments.len() == 1 => {
            env.bool_consts.get(&segments[0]).copied()
        }
        Expr::UnaryNot { inner, .. } => Some(!eval_static_bool_ext(inner, env)?),
        Expr::Binary { op, lhs, rhs, .. } => match op {
            BinOp::And => Some(eval_static_bool_ext(lhs, env)? && eval_static_bool_ext(rhs, env)?),
            BinOp::Or => Some(eval_static_bool_ext(lhs, env)? || eval_static_bool_ext(rhs, env)?),
            BinOp::Eq | BinOp::NotEq | BinOp::Lt | BinOp::LtEq | BinOp::Gt | BinOp::GtEq => {
                if let (Some(lb), Some(rb)) = (
                    eval_static_bool_ext(lhs, env),
                    eval_static_bool_ext(rhs, env),
                ) {
                    if matches!(op, BinOp::Eq | BinOp::NotEq) {
                        return Some(if *op == BinOp::Eq { lb == rb } else { lb != rb });
                    }
                }
                let l = eval_static_i64_ext(lhs, env)?;
                let r = eval_static_i64_ext(rhs, env)?;
                Some(match op {
                    BinOp::Eq => l == r,
                    BinOp::NotEq => l != r,
                    BinOp::Lt => l < r,
                    BinOp::LtEq => l <= r,
                    BinOp::Gt => l > r,
                    BinOp::GtEq => l >= r,
                    _ => unreachable!(),
                })
            }
            _ => None,
        },
        _ => None,
    }
}

fn subst_static_var_in_type_expr(te: &mut TypeExpr, var: &str, replacement: &Expr) {
    for arg in &mut te.args {
        match arg {
            TypeArg::Type(inner) => subst_static_var_in_type_expr(inner, var, replacement),
            TypeArg::Expr(probe) => subst_static_var_in_expr(probe, var, replacement),
            _ => {}
        }
    }
    if let Some(bounds) = te.refinement.as_mut() {
        subst_static_var_in_expr(&mut bounds.0, var, replacement);
        subst_static_var_in_expr(&mut bounds.1, var, replacement);
    }
}

fn subst_static_var_in_expr(expr: &mut Expr, var: &str, replacement: &Expr) {
    match expr {
        Expr::Path { segments, span } if segments.len() == 1 && segments[0] == var => {
            let sp = *span;
            let mut rep = replacement.clone();
            if let Expr::IntLit { span: rsp, .. } | Expr::Path { span: rsp, .. } = &mut rep {
                *rsp = sp;
            }
            *expr = rep;
        }
        Expr::ArrayLit { elements, .. } | Expr::Tuple { elements, .. } => {
            for e in elements {
                subst_static_var_in_expr(e, var, replacement);
            }
        }
        Expr::EnumArrayLit { entries, .. } => {
            for (_, ve, _) in entries {
                subst_static_var_in_expr(ve, var, replacement);
            }
        }
        Expr::BitPack { segments, .. } => {
            for (se, _, _) in segments {
                subst_static_var_in_expr(se, var, replacement);
            }
        }
        Expr::StructInit { fields, base, .. } => {
            if let Some(b) = base {
                subst_static_var_in_expr(b, var, replacement);
            }
            for (_, fe) in fields {
                subst_static_var_in_expr(fe, var, replacement);
            }
        }
        Expr::InferredVariant {
            payload: Some(p), ..
        } => subst_static_var_in_expr(p, var, replacement),
        Expr::Call {
            callee,
            type_args,
            args,
            ..
        } => {
            subst_static_var_in_expr(callee, var, replacement);
            for ta in type_args {
                match ta {
                    TypeArg::Type(t) => subst_static_var_in_type_expr(t, var, replacement),
                    TypeArg::Expr(pe) => subst_static_var_in_expr(pe, var, replacement),
                    _ => {}
                }
            }
            for a in args {
                subst_static_var_in_expr(&mut a.expr, var, replacement);
            }
        }
        Expr::MethodCall { receiver, args, .. } => {
            subst_static_var_in_expr(receiver, var, replacement);
            for a in args {
                subst_static_var_in_expr(&mut a.expr, var, replacement);
            }
        }
        Expr::FieldAccess { receiver, .. } => subst_static_var_in_expr(receiver, var, replacement),
        Expr::Index {
            receiver, index, ..
        } => {
            subst_static_var_in_expr(receiver, var, replacement);
            subst_static_var_in_expr(index, var, replacement);
        }
        Expr::OrElse { expr, fallback, .. } => {
            subst_static_var_in_expr(expr, var, replacement);
            subst_static_var_in_stmts(fallback, var, replacement);
        }
        Expr::Try { inner, .. } | Expr::UnaryNeg { inner, .. } | Expr::UnaryNot { inner, .. } => {
            subst_static_var_in_expr(inner, var, replacement)
        }
        Expr::Binary { lhs, rhs, .. } => {
            subst_static_var_in_expr(lhs, var, replacement);
            subst_static_var_in_expr(rhs, var, replacement);
        }
        Expr::IfExpr {
            cond,
            then_expr,
            else_expr,
            ..
        } => {
            subst_static_var_in_expr(cond, var, replacement);
            subst_static_var_in_expr(then_expr, var, replacement);
            subst_static_var_in_expr(else_expr, var, replacement);
        }
        Expr::MatchExpr {
            scrutinee, arms, ..
        } => {
            subst_static_var_in_expr(scrutinee, var, replacement);
            for arm in arms {
                if let Some(g) = &mut arm.guard {
                    subst_static_var_in_expr(g, var, replacement);
                }
                subst_static_var_in_stmts(&mut arm.body, var, replacement);
            }
        }
        Expr::Closure { params, body, .. } => {
            if !params.iter().any(|p| p == var) {
                subst_static_var_in_expr(body, var, replacement);
            }
        }
        Expr::Handle {
            expr,
            arms,
            handler,
            ..
        } => {
            subst_static_var_in_expr(expr, var, replacement);
            for arm in arms {
                if !arm.params.iter().any(|p| p == var) {
                    subst_static_var_in_expr(&mut arm.body, var, replacement);
                }
            }
            if let Some(h) = handler {
                subst_static_var_in_expr(h, var, replacement);
            }
        }
        Expr::Block { stmts, .. } => subst_static_var_in_stmts(stmts, var, replacement),
        _ => {}
    }
}

fn subst_static_var_in_stmts(stmts: &mut [Stmt], var: &str, replacement: &Expr) {
    for st in stmts {
        match st {
            Stmt::Let { name, ty, init, .. } => {
                if let Some(t) = ty {
                    subst_static_var_in_type_expr(t, var, replacement);
                }
                subst_static_var_in_expr(init, var, replacement);
                if name == var {
                    return;
                }
            }
            Stmt::TupleLet { names, init, .. } | Stmt::ArrayLet { names, init, .. } => {
                subst_static_var_in_expr(init, var, replacement);
                if names.iter().any(|n| n == var) {
                    return;
                }
            }
            Stmt::BitLet { segments, init, .. } => {
                subst_static_var_in_expr(init, var, replacement);
                if segments.iter().any(|(n, _, _)| n == var) {
                    return;
                }
            }
            Stmt::Calc {
                start_expr, steps, ..
            } => {
                subst_static_var_in_expr(start_expr, var, replacement);
                for (_, e, _) in steps {
                    subst_static_var_in_expr(e, var, replacement);
                }
            }
            Stmt::Assign { value, .. } => subst_static_var_in_expr(value, var, replacement),
            Stmt::IndexAssign { index, value, .. } => {
                subst_static_var_in_expr(index, var, replacement);
                subst_static_var_in_expr(value, var, replacement);
            }
            Stmt::ForRange {
                var: iv,
                start,
                end,
                body,
                ..
            } => {
                subst_static_var_in_expr(start, var, replacement);
                subst_static_var_in_expr(end, var, replacement);
                if iv != var {
                    subst_static_var_in_stmts(body, var, replacement);
                }
            }
            Stmt::ForIn {
                var: iv,
                iter,
                body,
                ..
            } => {
                subst_static_var_in_expr(iter, var, replacement);
                if iv != var {
                    subst_static_var_in_stmts(body, var, replacement);
                }
            }
            Stmt::StaticIf {
                cond,
                then_body,
                else_body,
                ..
            } => {
                subst_static_var_in_expr(cond, var, replacement);
                subst_static_var_in_stmts(then_body, var, replacement);
                subst_static_var_in_stmts(else_body, var, replacement);
            }
            Stmt::StaticFor {
                var: iv,
                start,
                end,
                enum_iter,
                body,
                ..
            } => {
                if enum_iter.is_none() {
                    subst_static_var_in_expr(start, var, replacement);
                    subst_static_var_in_expr(end, var, replacement);
                }
                if iv != var {
                    subst_static_var_in_stmts(body, var, replacement);
                }
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
                ..
            } => {
                subst_static_var_in_expr(cond, var, replacement);
                subst_static_var_in_stmts(then_body, var, replacement);
                subst_static_var_in_stmts(else_body, var, replacement);
            }
            Stmt::Guard {
                cond, else_body, ..
            } => {
                subst_static_var_in_expr(cond, var, replacement);
                subst_static_var_in_stmts(else_body, var, replacement);
            }
            Stmt::While {
                cond,
                invariant,
                decreases,
                body,
                ..
            } => {
                subst_static_var_in_expr(cond, var, replacement);
                if let Some(inv) = invariant {
                    subst_static_var_in_expr(inv, var, replacement);
                }
                if let Some(dec) = decreases {
                    subst_static_var_in_expr(dec, var, replacement);
                }
                subst_static_var_in_stmts(body, var, replacement);
            }
            Stmt::Match {
                scrutinee, arms, ..
            } => {
                subst_static_var_in_expr(scrutinee, var, replacement);
                for arm in arms {
                    if let Some(g) = &mut arm.guard {
                        subst_static_var_in_expr(g, var, replacement);
                    }
                    subst_static_var_in_stmts(&mut arm.body, var, replacement);
                }
            }
            Stmt::Return { expr: Some(e), .. } => subst_static_var_in_expr(e, var, replacement),
            Stmt::Defer { expr, .. }
            | Stmt::ErrDefer { expr, .. }
            | Stmt::OkDefer { expr, .. }
            | Stmt::Expr { expr, .. } => subst_static_var_in_expr(expr, var, replacement),
            Stmt::GhostBlock { body, .. } => subst_static_var_in_stmts(body, var, replacement),
            Stmt::MultiIndexAssign { indices, value, .. } => {
                for idx in indices {
                    subst_static_var_in_expr(idx, var, replacement);
                }
                subst_static_var_in_expr(value, var, replacement);
            }
            Stmt::DynamicFieldAssign { value, .. } => {
                subst_static_var_in_expr(value, var, replacement);
            }
            Stmt::Return { expr: None, .. } | Stmt::Break { .. } | Stmt::Continue { .. } => {}
        }
    }
}

fn expand_static_in_expr(expr: &mut Expr, env: &StaticEvalEnv, diags: &mut Vec<Diagnostic>) {
    match expr {
        Expr::Block { stmts, .. } => {
            *stmts = expand_static_in_stmts(std::mem::take(stmts), env, diags);
        }
        Expr::OrElse { expr, fallback, .. } => {
            expand_static_in_expr(expr, env, diags);
            *fallback = expand_static_in_stmts(std::mem::take(fallback), env, diags);
        }
        Expr::MatchExpr {
            scrutinee, arms, ..
        } => {
            expand_static_in_expr(scrutinee, env, diags);
            for arm in arms {
                if let Some(g) = &mut arm.guard {
                    expand_static_in_expr(g, env, diags);
                }
                arm.body = expand_static_in_stmts(std::mem::take(&mut arm.body), env, diags);
            }
        }
        Expr::Call { callee, args, .. } => {
            expand_static_in_expr(callee, env, diags);
            for a in args {
                expand_static_in_expr(&mut a.expr, env, diags);
            }
        }
        Expr::MethodCall { receiver, args, .. } => {
            expand_static_in_expr(receiver, env, diags);
            for a in args {
                expand_static_in_expr(&mut a.expr, env, diags);
            }
        }
        Expr::Binary { lhs, rhs, .. } => {
            expand_static_in_expr(lhs, env, diags);
            expand_static_in_expr(rhs, env, diags);
        }
        Expr::UnaryNeg { inner, .. } | Expr::UnaryNot { inner, .. } | Expr::Try { inner, .. } => {
            expand_static_in_expr(inner, env, diags);
        }
        Expr::IfExpr {
            cond,
            then_expr,
            else_expr,
            ..
        } => {
            expand_static_in_expr(cond, env, diags);
            expand_static_in_expr(then_expr, env, diags);
            expand_static_in_expr(else_expr, env, diags);
        }
        Expr::Closure { body, .. } => expand_static_in_expr(body, env, diags),
        _ => {}
    }
}

fn expand_static_in_stmts(
    stmts: Vec<Stmt>,
    env: &StaticEvalEnv,
    diags: &mut Vec<Diagnostic>,
) -> Vec<Stmt> {
    let mut out = Vec::with_capacity(stmts.len());
    for mut st in stmts {
        match st {
            Stmt::StaticIf {
                cond,
                then_body,
                else_body,
                span,
            } => match eval_static_bool_ext(&cond, env) {
                Some(true) => {
                    out.extend(expand_static_in_stmts(then_body, env, diags));
                }
                Some(false) => {
                    out.extend(expand_static_in_stmts(else_body, env, diags));
                }
                None => {
                    diags.push(Diagnostic::error(
                        "E0322",
                        "`static if` condition must be a compile-time constant boolean expression",
                        span,
                    ));
                }
            },
            Stmt::StaticFor {
                var,
                start,
                end,
                inclusive,
                enum_iter,
                fields_iter,
                body,
                span,
            } => {
                if let Some(struct_name) = fields_iter {
                    let Some(fnames) = env.struct_fields_ordered.get(&struct_name).cloned() else {
                        diags.push(Diagnostic::error(
                            "E0322",
                            format!(
                                "`static for {var} in fields_of({struct_name})` requires a declared struct type"
                            ),
                            span,
                        ));
                        continue;
                    };
                    if fnames.len() > 256 {
                        diags.push(Diagnostic::error(
                            "E0322",
                            format!(
                                "`static for` over `fields_of({struct_name})` ({} fields) exceeds unroll limit of `256`",
                                fnames.len()
                            ),
                            span,
                        ));
                        continue;
                    }
                    for (f_idx, fname) in fnames.iter().enumerate() {
                        let mut iter_body = body.clone();
                        subst_reflection_field_in_stmts(&mut iter_body, &var, fname, f_idx as i64);
                        let mut sub_env = env.clone();
                        sub_env.consts.insert(format!("{var}.index"), f_idx as i64);
                        out.extend(expand_static_in_stmts(iter_body, &sub_env, diags));
                    }
                    continue;
                }
                match enum_iter {
                    None => {
                        let (Some(lo), Some(hi)) = (
                            eval_static_i64_ext(&start, env),
                            eval_static_i64_ext(&end, env),
                        ) else {
                            diags.push(Diagnostic::error(
                            "E0322",
                            "`static for` range bounds must be compile-time constant integer expressions",
                            span,
                        ));
                            continue;
                        };
                        let trips = (if inclusive { hi - lo + 1 } else { hi - lo }).max(0);
                        if trips > 256 {
                            diags.push(Diagnostic::error(
                            "E0322",
                            format!(
                                "`static for` trip count `{trips}` exceeds compile-time unroll limit of `256`"
                            ),
                            span,
                        ));
                            continue;
                        }
                        for k in 0..trips {
                            let val = lo + k;
                            let rep = Expr::IntLit {
                                value: val,
                                unit: None,
                                span,
                            };
                            let mut iter_body = body.clone();
                            subst_static_var_in_stmts(&mut iter_body, &var, &rep);
                            let mut sub_env = env.clone();
                            sub_env.consts.insert(var.clone(), val);
                            out.extend(expand_static_in_stmts(iter_body, &sub_env, diags));
                        }
                    }
                    Some(enum_name) => {
                        if env.payload_enums.contains(&enum_name) {
                            diags.push(Diagnostic::error(
                            "E0322",
                            format!(
                                "`static for` over enum `{enum_name}` requires a unit `enum` without payload variants"
                            ),
                            span,
                        ));
                            continue;
                        }
                        let Some(variants) = env.unit_enums.get(&enum_name).cloned() else {
                            diags.push(Diagnostic::error(
                                "E0322",
                                format!(
                                "`static for` target `{enum_name}` is not a declared unit `enum`"
                            ),
                                span,
                            ));
                            continue;
                        };
                        if variants.len() > 256 {
                            diags.push(Diagnostic::error(
                            "E0322",
                            format!(
                                "`static for` over `{enum_name}` ({} variants) exceeds compile-time unroll limit of `256`",
                                variants.len()
                            ),
                            span,
                        ));
                            continue;
                        }
                        for (ord_idx, vname) in variants.iter().enumerate() {
                            let rep = Expr::Path {
                                segments: vec![enum_name.clone(), vname.clone()],
                                span,
                            };
                            let mut iter_body = body.clone();
                            subst_static_var_in_stmts(&mut iter_body, &var, &rep);
                            let mut sub_env = env.clone();
                            sub_env.consts.insert(var.clone(), ord_idx as i64);
                            out.extend(expand_static_in_stmts(iter_body, &sub_env, diags));
                        }
                    }
                }
            }
            Stmt::If {
                ref mut cond,
                ref mut then_body,
                ref mut else_body,
                ..
            } => {
                expand_static_in_expr(cond, env, diags);
                *then_body = expand_static_in_stmts(std::mem::take(then_body), env, diags);
                *else_body = expand_static_in_stmts(std::mem::take(else_body), env, diags);
                out.push(st);
            }
            Stmt::Guard {
                ref mut cond,
                ref mut else_body,
                ..
            } => {
                expand_static_in_expr(cond, env, diags);
                *else_body = expand_static_in_stmts(std::mem::take(else_body), env, diags);
                out.push(st);
            }
            Stmt::While {
                ref mut cond,
                ref mut body,
                ..
            } => {
                expand_static_in_expr(cond, env, diags);
                *body = expand_static_in_stmts(std::mem::take(body), env, diags);
                out.push(st);
            }
            Stmt::ForRange {
                ref mut start,
                ref mut end,
                ref mut body,
                ..
            } => {
                expand_static_in_expr(start, env, diags);
                expand_static_in_expr(end, env, diags);
                *body = expand_static_in_stmts(std::mem::take(body), env, diags);
                out.push(st);
            }
            Stmt::ForIn {
                ref mut iter,
                ref mut body,
                ..
            } => {
                expand_static_in_expr(iter, env, diags);
                *body = expand_static_in_stmts(std::mem::take(body), env, diags);
                out.push(st);
            }
            Stmt::Match {
                ref mut scrutinee,
                ref mut arms,
                ..
            } => {
                expand_static_in_expr(scrutinee, env, diags);
                for arm in arms {
                    if let Some(g) = &mut arm.guard {
                        expand_static_in_expr(g, env, diags);
                    }
                    arm.body = expand_static_in_stmts(std::mem::take(&mut arm.body), env, diags);
                }
                out.push(st);
            }
            Stmt::GhostBlock { ref mut body, .. } => {
                *body = expand_static_in_stmts(std::mem::take(body), env, diags);
                out.push(st);
            }
            Stmt::Let { ref mut init, .. }
            | Stmt::TupleLet { ref mut init, .. }
            | Stmt::ArrayLet { ref mut init, .. }
            | Stmt::BitLet { ref mut init, .. } => {
                expand_static_in_expr(init, env, diags);
                out.push(st);
            }
            Stmt::Assign { ref mut value, .. } => {
                expand_static_in_expr(value, env, diags);
                out.push(st);
            }
            Stmt::IndexAssign {
                ref mut index,
                ref mut value,
                ..
            } => {
                expand_static_in_expr(index, env, diags);
                expand_static_in_expr(value, env, diags);
                out.push(st);
            }
            Stmt::Return {
                expr: Some(ref mut e),
                ..
            } => {
                expand_static_in_expr(e, env, diags);
                out.push(st);
            }
            Stmt::Defer { ref mut expr, .. }
            | Stmt::ErrDefer { ref mut expr, .. }
            | Stmt::OkDefer { ref mut expr, .. }
            | Stmt::Expr { ref mut expr, .. } => {
                expand_static_in_expr(expr, env, diags);
                out.push(st);
            }
            _ => out.push(st),
        }
    }
    out
}

/// Evaluates D-inspired compile-time `static if` conditional pruning and `static for`
/// unrolling (over integer ranges and unit `enum` variants) prior to typechecking and IR lowering.
pub fn expand_static_constructs(module: &mut Module) -> Result<(), Vec<Diagnostic>> {
    let mut env = StaticEvalEnv::default();
    for item in &module.items {
        match item {
            Item::EnumDecl { name, variants, .. } => {
                if variants.iter().any(|v| !v.fields.is_empty()) {
                    env.payload_enums.insert(name.clone());
                } else {
                    env.unit_enums.insert(
                        name.clone(),
                        variants.iter().map(|v| v.name.clone()).collect(),
                    );
                }
            }
            Item::TypeDecl {
                name,
                body: TypeDefBody::Struct(fields),
                ..
            } => {
                env.struct_fields_ordered.insert(
                    name.clone(),
                    fields.iter().map(|f| f.name.clone()).collect(),
                );
            }
            _ => {}
        }
    }
    for item in &module.items {
        match item {
            Item::ConstDecl {
                name, ty, value, ..
            } => {
                if ty.name == "bool" {
                    if let Some(b) = eval_static_bool_ext(value, &env) {
                        env.bool_consts.insert(name.clone(), b);
                    }
                }
                if let Some(v) = eval_static_i64_ext(value, &env) {
                    env.consts.insert(name.clone(), v);
                }
            }
            Item::TypeDecl {
                name,
                body: TypeDefBody::Alias(inner),
                ..
            } => {
                if let Some((lo_e, hi_e)) = inner.refinement.as_deref() {
                    if let (Some(lo), Some(hi)) = (
                        eval_static_i64_ext(lo_e, &env),
                        eval_static_i64_ext(hi_e, &env),
                    ) {
                        env.alias_bounds.insert(name.clone(), (lo, hi));
                    }
                }
            }
            _ => {}
        }
    }

    let mut diags = Vec::new();
    for item in &mut module.items {
        match item {
            Item::TypeDecl { invariants, .. } => {
                for inv in invariants {
                    normalize_contract_expr(inv);
                }
            }
            Item::FnDecl(f) => {
                for r in &mut f.requires {
                    normalize_contract_expr(r);
                }
                for e in &mut f.ensures {
                    normalize_contract_expr(e);
                }
                f.body = expand_static_in_stmts(std::mem::take(&mut f.body), &env, &mut diags);
                normalize_contracts_in_stmts(&mut f.body);
            }
            Item::ImplDecl { methods, .. } => {
                for m in methods {
                    for r in &mut m.requires {
                        normalize_contract_expr(r);
                    }
                    for e in &mut m.ensures {
                        normalize_contract_expr(e);
                    }
                    m.body = expand_static_in_stmts(std::mem::take(&mut m.body), &env, &mut diags);
                    normalize_contracts_in_stmts(&mut m.body);
                }
            }
            _ => {}
        }
    }
    if diags.is_empty() {
        Ok(())
    } else {
        Err(diags)
    }
}

fn normalize_contracts_in_stmts(stmts: &mut [Stmt]) {
    for st in stmts {
        match st {
            Stmt::While {
                invariant,
                decreases,
                body,
                ..
            } => {
                if let Some(inv) = invariant {
                    normalize_contract_expr(inv);
                }
                if let Some(dec) = decreases {
                    normalize_contract_expr(dec);
                }
                normalize_contracts_in_stmts(body);
            }
            Stmt::If {
                then_body,
                else_body,
                ..
            } => {
                normalize_contracts_in_stmts(then_body);
                normalize_contracts_in_stmts(else_body);
            }
            Stmt::ForRange { body, .. } | Stmt::ForIn { body, .. } => {
                normalize_contracts_in_stmts(body);
            }
            Stmt::Match { arms, .. } => {
                for arm in arms {
                    normalize_contracts_in_stmts(&mut arm.body);
                }
            }
            Stmt::GhostBlock { body, .. } => {
                for gs in body {
                    match gs {
                        Stmt::Let { init, .. } => normalize_contract_expr(init),
                        Stmt::Expr { expr, .. } => normalize_contract_expr(expr),
                        Stmt::Calc {
                            start_expr, steps, ..
                        } => {
                            normalize_contract_expr(start_expr);
                            for (_, rhs, _) in steps {
                                normalize_contract_expr(rhs);
                            }
                        }
                        _ => {}
                    }
                }
            }
            Stmt::Expr { expr, .. } => {
                if let Expr::Call { callee, args, .. } = expr.as_mut() {
                    if matches!(callee.as_ref(), Expr::Path { segments, .. } if segments.len() == 1 && matches!(segments[0].as_str(), "assert" | "ghost_assert"))
                    {
                        for a in args {
                            normalize_contract_expr(&mut a.expr);
                        }
                    }
                }
            }
            _ => {}
        }
    }
}

/// Normalizes Rattle/AnTT-style temporal & relational contract constructs into canonical Apsis AST:
/// - `x.now` / `self.now.field` / `result.now` -> `x` / `self.field` / `result`
/// - `x.old` / `x.old.field` -> `old(x)` / `old(x.field)`
/// - `length(x)` -> `len(x)`
/// - `is_at(seq, idx, val)` / `specs.IsAt(seq, idx, val)` -> `(0 <= idx && idx < len(seq)) && (val == seq[idx])`
fn normalize_contract_expr(expr: &mut Expr) {
    match expr {
        Expr::Path { segments, span } => {
            // Only a suffix is temporal. The root can itself be named `now`.
            let mut root = true;
            segments.retain(|s| std::mem::take(&mut root) || s != "now");
            if segments.len() >= 2 && segments[1] == "old" {
                let mut target_segs = vec![segments[0].clone()];
                target_segs.extend_from_slice(&segments[2..]);
                let sp = *span;
                *expr = Expr::Call {
                    callee: Box::new(Expr::Path {
                        segments: vec!["old".to_string()],
                        span: sp,
                    }),
                    type_args: Vec::new(),
                    args: vec![CallArg {
                        label: None,
                        mode: ArgMode::Let,
                        expr: Expr::Path {
                            segments: target_segs,
                            span: sp,
                        },
                        span: sp,
                    }],
                    span: sp,
                };
            }
        }
        Expr::FieldAccess {
            receiver,
            field,
            span,
        } => {
            normalize_contract_expr(receiver);
            if field == "now" {
                *expr = (**receiver).clone();
            } else if field == "old" {
                let sp = *span;
                let inner = (**receiver).clone();
                *expr = Expr::Call {
                    callee: Box::new(Expr::Path {
                        segments: vec!["old".to_string()],
                        span: sp,
                    }),
                    type_args: Vec::new(),
                    args: vec![CallArg {
                        label: None,
                        mode: ArgMode::Let,
                        expr: inner,
                        span: sp,
                    }],
                    span: sp,
                };
            }
        }
        Expr::UnaryNeg { inner, .. } | Expr::UnaryNot { inner, .. } | Expr::Try { inner, .. } => {
            normalize_contract_expr(inner)
        }
        Expr::Binary { lhs, rhs, .. } => {
            normalize_contract_expr(lhs);
            normalize_contract_expr(rhs);
        }
        Expr::Index {
            receiver, index, ..
        } => {
            normalize_contract_expr(receiver);
            normalize_contract_expr(index);
        }
        Expr::MultiIndex {
            receiver, indices, ..
        } => {
            normalize_contract_expr(receiver);
            for ix in indices {
                normalize_contract_expr(ix);
            }
        }
        Expr::Slice {
            receiver,
            start,
            end,
            ..
        } => {
            normalize_contract_expr(receiver);
            normalize_contract_expr(start);
            normalize_contract_expr(end);
        }
        Expr::IfExpr {
            cond,
            then_expr,
            else_expr,
            ..
        } => {
            normalize_contract_expr(cond);
            normalize_contract_expr(then_expr);
            normalize_contract_expr(else_expr);
        }
        Expr::Closure { body, .. } => normalize_contract_expr(body),
        Expr::MethodCall {
            receiver,
            method,
            args,
            span,
        } => {
            normalize_contract_expr(receiver);
            for a in args.iter_mut() {
                normalize_contract_expr(&mut a.expr);
            }
            if matches!(method.as_str(), "IsAt" | "is_at")
                && args.len() == 3
                && matches!(receiver.as_ref(), Expr::Path { segments, .. } if segments.len() == 1 && segments[0] == "specs")
            {
                let sp = *span;
                let seq = args[0].expr.clone();
                let idx = args[1].expr.clone();
                let val = args[2].expr.clone();
                *expr = build_is_at_predicate(seq, idx, val, sp);
            }
        }
        Expr::Call {
            callee, args, span, ..
        } => {
            normalize_contract_expr(callee);
            for a in args.iter_mut() {
                normalize_contract_expr(&mut a.expr);
            }
            let cname = match callee.as_ref() {
                Expr::Path { segments, .. } => segments.join("."),
                _ => String::new(),
            };
            if cname == "length" && args.len() == 1 {
                if let Expr::Path { segments, .. } = callee.as_mut() {
                    *segments = vec!["len".to_string()];
                }
            } else if matches!(
                cname.as_str(),
                "is_at" | "specs.IsAt" | "specs.is_at" | "specs_is_at"
            ) && args.len() == 3
            {
                let sp = *span;
                let seq = args[0].expr.clone();
                let idx = args[1].expr.clone();
                let val = args[2].expr.clone();
                *expr = build_is_at_predicate(seq, idx, val, sp);
            }
        }
        _ => {}
    }
}

fn build_is_at_predicate(seq: Expr, idx: Expr, val: Expr, sp: Span) -> Expr {
    let ge_zero = Expr::Binary {
        op: BinOp::GtEq,
        lhs: Box::new(idx.clone()),
        rhs: Box::new(Expr::IntLit {
            value: 0,
            unit: None,
            span: sp,
        }),
        span: sp,
    };
    let seq_len = Expr::Call {
        callee: Box::new(Expr::Path {
            segments: vec!["len".to_string()],
            span: sp,
        }),
        type_args: Vec::new(),
        args: vec![CallArg {
            label: None,
            mode: ArgMode::Let,
            expr: seq.clone(),
            span: sp,
        }],
        span: sp,
    };
    let lt_len = Expr::Binary {
        op: BinOp::Lt,
        lhs: Box::new(idx.clone()),
        rhs: Box::new(seq_len),
        span: sp,
    };
    let in_bounds = Expr::Binary {
        op: BinOp::And,
        lhs: Box::new(ge_zero),
        rhs: Box::new(lt_len),
        span: sp,
    };
    let elem_eq = Expr::Binary {
        op: BinOp::Eq,
        lhs: Box::new(val),
        rhs: Box::new(Expr::Index {
            receiver: Box::new(seq),
            index: Box::new(idx),
            span: sp,
        }),
        span: sp,
    };
    Expr::Binary {
        op: BinOp::And,
        lhs: Box::new(in_bounds),
        rhs: Box::new(elem_eq),
        span: sp,
    }
}

fn encode_type_hint(te: &TypeExpr) -> String {
    match te.name.as_str() {
        "EnumArray" => match te.args.first() {
            Some(TypeArg::Type(k)) => format!("[{}]", k.name),
            _ => te.name.clone(),
        },
        "BitSet" => match te.args.first() {
            Some(TypeArg::Type(k)) => format!("BitSet:{}", k.name),
            _ => te.name.clone(),
        },
        _ => te.name.clone(),
    }
}

fn rewrite_index_dollar_in_expr(expr: &mut Expr, dollar_rep: Option<&Expr>) {
    match expr {
        Expr::IndexDollar { span } => {
            if let Some(rep) = dollar_rep {
                let mut cloned = rep.clone();
                if let Expr::Call { span: csp, .. } = &mut cloned {
                    *csp = *span;
                }
                *expr = cloned;
            }
        }
        Expr::Index {
            receiver,
            index,
            span,
        } => {
            rewrite_index_dollar_in_expr(receiver, dollar_rep);
            let inner_rep = Expr::Call {
                callee: Box::new(Expr::Path {
                    segments: vec!["__index_len".to_string()],
                    span: *span,
                }),
                type_args: Vec::new(),
                args: vec![CallArg {
                    label: None,
                    mode: ArgMode::Let,
                    expr: (**receiver).clone(),
                    span: *span,
                }],
                span: *span,
            };
            rewrite_index_dollar_in_expr(index, Some(&inner_rep));
        }
        Expr::Slice {
            receiver,
            start,
            end,
            span,
            ..
        } => {
            rewrite_index_dollar_in_expr(receiver, dollar_rep);
            let inner_rep = Expr::Call {
                callee: Box::new(Expr::Path {
                    segments: vec!["__index_len".to_string()],
                    span: *span,
                }),
                type_args: Vec::new(),
                args: vec![CallArg {
                    label: None,
                    mode: ArgMode::Let,
                    expr: (**receiver).clone(),
                    span: *span,
                }],
                span: *span,
            };
            rewrite_index_dollar_in_expr(start, Some(&inner_rep));
            rewrite_index_dollar_in_expr(end, Some(&inner_rep));
        }
        Expr::MultiIndex {
            receiver,
            indices,
            span,
        } => {
            rewrite_index_dollar_in_expr(receiver, dollar_rep);
            for (axis, idx) in indices.iter_mut().enumerate() {
                let axis_rep = Expr::Call {
                    callee: Box::new(Expr::Path {
                        segments: vec!["__dim_len".to_string()],
                        span: *span,
                    }),
                    type_args: Vec::new(),
                    args: vec![
                        CallArg {
                            label: None,
                            mode: ArgMode::Let,
                            expr: (**receiver).clone(),
                            span: *span,
                        },
                        CallArg {
                            label: None,
                            mode: ArgMode::Let,
                            expr: Expr::IntLit {
                                value: axis as i64,
                                unit: None,
                                span: *span,
                            },
                            span: *span,
                        },
                    ],
                    span: *span,
                };
                rewrite_index_dollar_in_expr(idx, Some(&axis_rep));
            }
        }
        Expr::ArrayLit { elements, .. } | Expr::Tuple { elements, .. } => {
            for e in elements {
                rewrite_index_dollar_in_expr(e, dollar_rep);
            }
        }
        Expr::EnumArrayLit { entries, .. } => {
            for (_, ve, _) in entries {
                rewrite_index_dollar_in_expr(ve, dollar_rep);
            }
        }
        Expr::BitPack { segments, .. } => {
            for (se, _, _) in segments {
                rewrite_index_dollar_in_expr(se, dollar_rep);
            }
        }
        Expr::StructInit { fields, base, .. } => {
            if let Some(b) = base {
                rewrite_index_dollar_in_expr(b, dollar_rep);
            }
            for (_, fe) in fields {
                rewrite_index_dollar_in_expr(fe, dollar_rep);
            }
        }
        Expr::InferredVariant {
            payload: Some(p), ..
        } => rewrite_index_dollar_in_expr(p, dollar_rep),
        Expr::Call {
            callee,
            type_args,
            args,
            ..
        } => {
            rewrite_index_dollar_in_expr(callee, dollar_rep);
            for ta in type_args {
                if let TypeArg::Expr(pe) = ta {
                    rewrite_index_dollar_in_expr(pe, dollar_rep);
                }
            }
            for a in args {
                rewrite_index_dollar_in_expr(&mut a.expr, dollar_rep);
            }
        }
        Expr::MethodCall { receiver, args, .. } => {
            rewrite_index_dollar_in_expr(receiver, dollar_rep);
            for a in args {
                rewrite_index_dollar_in_expr(&mut a.expr, dollar_rep);
            }
        }
        Expr::FieldAccess { receiver, .. } => rewrite_index_dollar_in_expr(receiver, dollar_rep),
        Expr::OrElse { expr, fallback, .. } => {
            rewrite_index_dollar_in_expr(expr, dollar_rep);
            rewrite_index_dollar_in_stmts(fallback);
        }
        Expr::Try { inner, .. } | Expr::UnaryNeg { inner, .. } | Expr::UnaryNot { inner, .. } => {
            rewrite_index_dollar_in_expr(inner, dollar_rep)
        }
        Expr::Binary { lhs, rhs, .. } => {
            rewrite_index_dollar_in_expr(lhs, dollar_rep);
            rewrite_index_dollar_in_expr(rhs, dollar_rep);
        }
        Expr::IfExpr {
            cond,
            then_expr,
            else_expr,
            ..
        } => {
            rewrite_index_dollar_in_expr(cond, dollar_rep);
            rewrite_index_dollar_in_expr(then_expr, dollar_rep);
            rewrite_index_dollar_in_expr(else_expr, dollar_rep);
        }
        Expr::MatchExpr {
            scrutinee, arms, ..
        } => {
            rewrite_index_dollar_in_expr(scrutinee, dollar_rep);
            for arm in arms {
                if let Some(g) = &mut arm.guard {
                    rewrite_index_dollar_in_expr(g, dollar_rep);
                }
                rewrite_index_dollar_in_stmts(&mut arm.body);
            }
        }
        Expr::Closure { body, .. } => rewrite_index_dollar_in_expr(body, dollar_rep),
        Expr::Handle {
            expr,
            arms,
            handler,
            ..
        } => {
            rewrite_index_dollar_in_expr(expr, dollar_rep);
            for arm in arms {
                rewrite_index_dollar_in_expr(&mut arm.body, dollar_rep);
            }
            if let Some(h) = handler {
                rewrite_index_dollar_in_expr(h, dollar_rep);
            }
        }
        Expr::Block { stmts, .. } => rewrite_index_dollar_in_stmts(stmts),
        _ => {}
    }
}

fn rewrite_index_dollar_in_stmts(stmts: &mut [Stmt]) {
    for st in stmts {
        match st {
            Stmt::Let { ty, init, .. } => {
                if let Some(t) = ty {
                    for ta in &mut t.args {
                        if let TypeArg::Expr(pe) = ta {
                            rewrite_index_dollar_in_expr(pe, None);
                        }
                    }
                }
                rewrite_index_dollar_in_expr(init, None);
            }
            Stmt::TupleLet { init, .. }
            | Stmt::ArrayLet { init, .. }
            | Stmt::BitLet { init, .. } => rewrite_index_dollar_in_expr(init, None),
            Stmt::Calc {
                start_expr, steps, ..
            } => {
                rewrite_index_dollar_in_expr(start_expr, None);
                for (_, e, _) in steps {
                    rewrite_index_dollar_in_expr(e, None);
                }
            }
            Stmt::Assign { value, .. } => rewrite_index_dollar_in_expr(value, None),
            Stmt::IndexAssign {
                target,
                index,
                value,
                span,
                ..
            } => {
                let target_rep = Expr::Call {
                    callee: Box::new(Expr::Path {
                        segments: vec!["__index_len".to_string()],
                        span: *span,
                    }),
                    type_args: Vec::new(),
                    args: vec![CallArg {
                        label: None,
                        mode: ArgMode::Let,
                        expr: Expr::Path {
                            segments: vec![target.clone()],
                            span: *span,
                        },
                        span: *span,
                    }],
                    span: *span,
                };
                rewrite_index_dollar_in_expr(index, Some(&target_rep));
                rewrite_index_dollar_in_expr(value, None);
            }
            Stmt::MultiIndexAssign {
                target,
                indices,
                value,
                span,
                ..
            } => {
                for (axis, idx) in indices.iter_mut().enumerate() {
                    let axis_rep = Expr::Call {
                        callee: Box::new(Expr::Path {
                            segments: vec!["__dim_len".to_string()],
                            span: *span,
                        }),
                        type_args: Vec::new(),
                        args: vec![
                            CallArg {
                                label: None,
                                mode: ArgMode::Let,
                                expr: Expr::Path {
                                    segments: vec![target.clone()],
                                    span: *span,
                                },
                                span: *span,
                            },
                            CallArg {
                                label: None,
                                mode: ArgMode::Let,
                                expr: Expr::IntLit {
                                    value: axis as i64,
                                    unit: None,
                                    span: *span,
                                },
                                span: *span,
                            },
                        ],
                        span: *span,
                    };
                    rewrite_index_dollar_in_expr(idx, Some(&axis_rep));
                }
                rewrite_index_dollar_in_expr(value, None);
            }
            Stmt::Return { expr: Some(e), .. } => rewrite_index_dollar_in_expr(e, None),
            Stmt::Defer { expr, .. }
            | Stmt::ErrDefer { expr, .. }
            | Stmt::OkDefer { expr, .. }
            | Stmt::Expr { expr, .. } => rewrite_index_dollar_in_expr(expr, None),
            Stmt::If {
                cond,
                then_body,
                else_body,
                ..
            } => {
                rewrite_index_dollar_in_expr(cond, None);
                rewrite_index_dollar_in_stmts(then_body);
                rewrite_index_dollar_in_stmts(else_body);
            }
            Stmt::Guard {
                cond, else_body, ..
            } => {
                rewrite_index_dollar_in_expr(cond, None);
                rewrite_index_dollar_in_stmts(else_body);
            }
            Stmt::While {
                cond,
                invariant,
                decreases,
                body,
                ..
            } => {
                rewrite_index_dollar_in_expr(cond, None);
                if let Some(inv) = invariant {
                    rewrite_index_dollar_in_expr(inv, None);
                }
                if let Some(dec) = decreases {
                    rewrite_index_dollar_in_expr(dec, None);
                }
                rewrite_index_dollar_in_stmts(body);
            }
            Stmt::ForRange {
                start, end, body, ..
            } => {
                rewrite_index_dollar_in_expr(start, None);
                rewrite_index_dollar_in_expr(end, None);
                rewrite_index_dollar_in_stmts(body);
            }
            Stmt::ForIn { iter, body, .. } => {
                rewrite_index_dollar_in_expr(iter, None);
                rewrite_index_dollar_in_stmts(body);
            }
            Stmt::Match {
                scrutinee, arms, ..
            } => {
                rewrite_index_dollar_in_expr(scrutinee, None);
                for arm in arms {
                    if let Some(g) = &mut arm.guard {
                        rewrite_index_dollar_in_expr(g, None);
                    }
                    rewrite_index_dollar_in_stmts(&mut arm.body);
                }
            }
            Stmt::GhostBlock { body, .. } => rewrite_index_dollar_in_stmts(body),
            _ => {}
        }
    }
}

fn assign_op_to_bin_op(op: AssignOp) -> Option<BinOp> {
    match op {
        AssignOp::Assign => None,
        AssignOp::AddAssign => Some(BinOp::Add),
        AssignOp::SubAssign => Some(BinOp::Sub),
        AssignOp::MulAssign => Some(BinOp::Mul),
        AssignOp::DivAssign => Some(BinOp::Div),
        AssignOp::BitAndAssign => Some(BinOp::BitAnd),
        AssignOp::BitOrAssign => Some(BinOp::BitOr),
        AssignOp::BitXorAssign => Some(BinOp::BitXor),
        AssignOp::ShlAssign => Some(BinOp::Shl),
        AssignOp::ShrAssign => Some(BinOp::Shr),
    }
}

/// Resolves inferred composite struct literals (`.{ field: val, ... }`), enum variant
/// shorthands (`.Variant` / `.Variant(arg)`), `BitSet[Enum]` set literals (`[.Armed, ...]`),
/// D `$` collection-length indexing (`arr[$ - 1]`), and Delphi/D `@property` getters & setters.
pub fn resolve_inferred_struct_inits(module: &mut Module) {
    let mut struct_fields: BTreeMap<String, BTreeMap<String, String>> = BTreeMap::new();
    let mut enum_names: BTreeSet<String> = BTreeSet::new();
    let mut type_names: BTreeSet<String> = BTreeSet::new();
    let mut bitset_tags: BTreeMap<String, String> = BTreeMap::new();
    let mut prop_getters: BTreeMap<(String, String), String> = BTreeMap::new();
    let mut prop_setters: BTreeMap<(String, String), String> = BTreeMap::new();
    enum_names.insert("Result".to_string());
    enum_names.insert("Option".to_string());
    let mut fn_params: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut fn_rets: BTreeMap<String, String> = BTreeMap::new();

    for item in &mut module.items {
        match item {
            Item::TypeDecl { name, body, .. } => {
                type_names.insert(name.clone());
                if let TypeDefBody::Struct(fields) = body {
                    let mut fmp = BTreeMap::new();
                    for f in fields {
                        fmp.insert(f.name.clone(), encode_type_hint(&f.ty));
                    }
                    struct_fields.insert(name.clone(), fmp);
                }
            }
            Item::EnumDecl { name, .. } => {
                enum_names.insert(name.clone());
                type_names.insert(name.clone());
                bitset_tags.insert(name.clone(), format!("BitSet:{name}"));
            }
            Item::FnDecl(f) => {
                fn_params.insert(
                    f.name.clone(),
                    f.params.iter().map(|p| encode_type_hint(&p.ty)).collect(),
                );
                if let Some(rt) = &f.ret_ty {
                    fn_rets.insert(f.name.clone(), encode_type_hint(rt));
                }
            }
            Item::ImplDecl {
                target_ty, methods, ..
            } => {
                type_names.insert(target_ty.name.clone());
                for m in methods {
                    if m.attrs.iter().any(|a| a.name == "property") {
                        if m.params.len() == 1
                            && m.params[0].name == "self"
                            && m.params[0].mode == ParamMode::Let
                            && m.ret_ty.is_some()
                        {
                            prop_getters
                                .insert((target_ty.name.clone(), m.name.clone()), m.name.clone());
                        } else if m.params.len() == 2
                            && m.params[0].name == "self"
                            && m.params[0].mode == ParamMode::Inout
                            && m.ret_ty.is_none()
                        {
                            let orig = m.name.clone();
                            let prop_name = orig
                                .strip_prefix("set_")
                                .unwrap_or(orig.as_str())
                                .to_string();
                            if !m.name.starts_with("set_") && !m.name.starts_with("__set_") {
                                m.name = format!("__set_{orig}");
                            }
                            prop_setters
                                .insert((target_ty.name.clone(), prop_name), m.name.clone());
                        }
                    }
                    fn_params.insert(
                        m.name.clone(),
                        m.params.iter().map(|p| encode_type_hint(&p.ty)).collect(),
                    );
                    if let Some(rt) = &m.ret_ty {
                        fn_rets.insert(m.name.clone(), encode_type_hint(rt));
                    }
                }
            }
            _ => {}
        }
    }

    let ctx = InferCtx {
        struct_fields,
        enum_names,
        type_names,
        bitset_tags,
        prop_getters,
        prop_setters,
        fn_params,
        fn_rets,
    };

    for item in &mut module.items {
        match item {
            Item::FnDecl(f) => resolve_fn_inferred(f, &ctx),
            Item::ImplDecl { methods, .. } => {
                for m in methods {
                    resolve_fn_inferred(m, &ctx);
                }
            }
            _ => {}
        }
    }
}

struct InferCtx {
    struct_fields: BTreeMap<String, BTreeMap<String, String>>,
    enum_names: BTreeSet<String>,
    type_names: BTreeSet<String>,
    bitset_tags: BTreeMap<String, String>,
    prop_getters: BTreeMap<(String, String), String>,
    prop_setters: BTreeMap<(String, String), String>,
    fn_params: BTreeMap<String, Vec<String>>,
    fn_rets: BTreeMap<String, String>,
}

impl InferCtx {
    fn is_tracked(&self, name: &str) -> bool {
        self.struct_fields.contains_key(name)
            || self.enum_names.contains(name)
            || self.type_names.contains(name)
            || name.starts_with("BitSet:")
            || (name.starts_with('[') && name.ends_with(']'))
    }

    fn infer_expr_type<'a>(
        &'a self,
        e: &'a Expr,
        locals: &'a BTreeMap<String, String>,
    ) -> Option<&'a str> {
        match e {
            Expr::Path { segments, .. } if segments.len() == 1 => {
                locals.get(&segments[0]).map(String::as_str)
            }
            Expr::Path { segments, .. } if segments.len() == 2 => {
                if self.enum_names.contains(&segments[0]) {
                    Some(segments[0].as_str())
                } else if let Some(tname) = locals.get(&segments[0]) {
                    self.struct_fields
                        .get(tname)
                        .and_then(|fm| fm.get(&segments[1]))
                        .map(String::as_str)
                        .or_else(|| {
                            self.prop_getters
                                .get(&(tname.clone(), segments[1].clone()))
                                .and_then(|g| self.fn_rets.get(g))
                                .map(String::as_str)
                        })
                } else {
                    None
                }
            }
            Expr::FieldAccess {
                receiver, field, ..
            } => {
                let tname = self.infer_expr_type(receiver, locals)?;
                self.struct_fields
                    .get(tname)
                    .and_then(|fm| fm.get(field))
                    .map(String::as_str)
                    .or_else(|| {
                        self.prop_getters
                            .get(&(tname.to_string(), field.clone()))
                            .and_then(|g| self.fn_rets.get(g))
                            .map(String::as_str)
                    })
            }
            Expr::StructInit { path, base, .. } => {
                if let Some(first) = path.first() {
                    Some(first.as_str())
                } else if let Some(b) = base.as_deref() {
                    self.infer_expr_type(b, locals)
                } else {
                    None
                }
            }
            Expr::Call { callee, args, .. } => match callee.as_ref() {
                Expr::Path { segments, .. } if segments.len() == 1 => {
                    if matches!(segments[0].as_str(), "succ" | "pred") && args.len() == 1 {
                        return self.infer_expr_type(&args[0].expr, locals);
                    }
                    if matches!(segments[0].as_str(), "low" | "high") && args.len() == 1 {
                        if let Expr::Path { segments: tseg, .. } = &args[0].expr {
                            if tseg.len() == 1 && self.enum_names.contains(&tseg[0]) {
                                return Some(tseg[0].as_str());
                            }
                        }
                    }
                    self.fn_rets
                        .get(&segments[0])
                        .map(String::as_str)
                        .or_else(|| self.type_names.get(&segments[0]).map(String::as_str))
                }
                Expr::Path { segments, .. } if segments.len() == 2 => {
                    if segments[0] == "__bitset_lit" {
                        self.bitset_tags.get(&segments[1]).map(String::as_str)
                    } else if self.enum_names.contains(&segments[0]) {
                        Some(segments[0].as_str())
                    } else {
                        None
                    }
                }
                _ => None,
            },
            Expr::MethodCall { method, .. } => self.fn_rets.get(method).map(String::as_str),
            Expr::Binary {
                op: BinOp::BitOr | BinOp::BitAnd | BinOp::BitXor | BinOp::Add | BinOp::Sub,
                lhs,
                rhs,
                ..
            } => self
                .infer_expr_type(lhs, locals)
                .or_else(|| self.infer_expr_type(rhs, locals)),
            _ => None,
        }
    }
}

fn resolve_fn_inferred(f: &mut FnDecl, ctx: &InferCtx) {
    rewrite_index_dollar_in_stmts(&mut f.body);
    let ret_hint = f.ret_ty.as_ref().map(encode_type_hint);
    let ret_ty = ret_hint.as_deref().filter(|n| ctx.is_tracked(n));
    let mut locals: BTreeMap<String, String> = BTreeMap::new();
    for p in &f.params {
        let h = encode_type_hint(&p.ty);
        if ctx.is_tracked(&h) {
            locals.insert(p.name.clone(), h);
        }
    }
    resolve_stmts_inferred(&mut f.body, ret_ty, &mut locals, ctx);
}

fn resolve_pattern_enum(pat: &mut Pattern, enum_name: &str) {
    match pat {
        Pattern::Variant { path, .. } if path.len() == 2 && path[0].is_empty() => {
            if matches!(enum_name, "Result" | "Option") {
                path.remove(0);
            } else {
                path[0] = enum_name.to_string();
            }
        }
        Pattern::Or(alts, _) => {
            for a in alts {
                resolve_pattern_enum(a, enum_name);
            }
        }
        _ => {}
    }
}

fn resolve_stmts_inferred(
    stmts: &mut [Stmt],
    ret_ty: Option<&str>,
    locals: &mut BTreeMap<String, String>,
    ctx: &InferCtx,
) {
    for st in stmts {
        match st {
            Stmt::Let { name, ty, init, .. } => {
                if let Some(ann) = ty.as_mut() {
                    for ta in &mut ann.args {
                        if let TypeArg::Expr(pe) = ta {
                            resolve_expr_inferred(pe, None, locals, ctx);
                        }
                    }
                }
                let expected_owned: Option<String> = ty.as_deref().and_then(|ann| {
                    if ann.name == "typeof" {
                        if let Some(TypeArg::Expr(pe)) = ann.args.first() {
                            return ctx.infer_expr_type(pe, locals).map(str::to_string);
                        }
                    }
                    let h = encode_type_hint(ann);
                    ctx.is_tracked(&h).then_some(h)
                });
                resolve_expr_inferred(init, expected_owned.as_deref(), locals, ctx);
                if let Some(sn) = expected_owned {
                    locals.insert(name.clone(), sn);
                } else if let Expr::EnumArrayLit { entries, .. } = init.as_ref() {
                    if let Some((k0, _, _)) = entries.first() {
                        if k0.len() == 2 && ctx.enum_names.contains(&k0[0]) {
                            locals.insert(name.clone(), format!("[{}]", k0[0]));
                        }
                    }
                } else if let Some(inferred) = ctx.infer_expr_type(init, locals) {
                    if ctx.is_tracked(inferred) {
                        locals.insert(name.clone(), inferred.to_string());
                    }
                }
            }
            Stmt::TupleLet { init, .. }
            | Stmt::ArrayLet { init, .. }
            | Stmt::BitLet { init, .. } => {
                resolve_expr_inferred(init, None, locals, ctx);
            }
            Stmt::Assign {
                target,
                op,
                value,
                span,
            } => {
                if let Some((root, prop)) = target.split_once('.') {
                    if let Some(tname) = locals.get(root).cloned() {
                        let is_real_field = ctx
                            .struct_fields
                            .get(&tname)
                            .is_some_and(|fm| fm.contains_key(prop));
                        if !is_real_field {
                            if let Some(setter) =
                                ctx.prop_setters.get(&(tname.clone(), prop.to_string()))
                            {
                                let p_expected = ctx
                                    .fn_params
                                    .get(setter)
                                    .and_then(|ps| ps.get(1))
                                    .map(String::as_str)
                                    .filter(|n| ctx.is_tracked(n));
                                resolve_expr_inferred(value, p_expected, locals, ctx);
                                let sp = *span;
                                let recv = Expr::Path {
                                    segments: vec![root.to_string()],
                                    span: sp,
                                };
                                let rhs_val = if *op == AssignOp::Assign {
                                    (**value).clone()
                                } else if let (Some(bin_op), Some(getter)) = (
                                    assign_op_to_bin_op(*op),
                                    ctx.prop_getters.get(&(tname, prop.to_string())),
                                ) {
                                    let get_call = Expr::MethodCall {
                                        receiver: Box::new(recv.clone()),
                                        method: getter.clone(),
                                        args: Vec::new(),
                                        span: sp,
                                    };
                                    Expr::Binary {
                                        op: bin_op,
                                        lhs: Box::new(get_call),
                                        rhs: value.clone(),
                                        span: sp,
                                    }
                                } else {
                                    (**value).clone()
                                };
                                *st = Stmt::Expr {
                                    expr: Box::new(Expr::MethodCall {
                                        receiver: Box::new(recv),
                                        method: setter.clone(),
                                        args: vec![CallArg {
                                            label: None,
                                            mode: ArgMode::Let,
                                            expr: rhs_val,
                                            span: sp,
                                        }],
                                        span: sp,
                                    }),
                                    span: sp,
                                };
                                continue;
                            }
                        }
                    }
                }
                let expected = locals.get(target).cloned().or_else(|| {
                    target.split_once('.').and_then(|(r, f)| {
                        let sn = locals.get(r)?;
                        ctx.struct_fields.get(sn)?.get(f).cloned()
                    })
                });
                resolve_expr_inferred(value, expected.as_deref(), locals, ctx);
            }
            Stmt::IndexAssign {
                target,
                index,
                value,
                ..
            } => {
                let idx_enum = locals
                    .get(target)
                    .and_then(|s| s.strip_prefix('[').and_then(|r| r.strip_suffix(']')))
                    .map(str::to_string);
                resolve_expr_inferred(index, idx_enum.as_deref(), locals, ctx);
                resolve_expr_inferred(value, None, locals, ctx);
            }
            Stmt::Return { expr: Some(e), .. } => {
                resolve_expr_inferred(e, ret_ty, locals, ctx);
            }
            Stmt::Expr { expr, .. }
            | Stmt::Defer { expr, .. }
            | Stmt::ErrDefer { expr, .. }
            | Stmt::OkDefer { expr, .. } => {
                resolve_expr_inferred(expr, None, locals, ctx);
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
                ..
            } => {
                resolve_expr_inferred(cond, None, locals, ctx);
                resolve_stmts_inferred(then_body, ret_ty, locals, ctx);
                let mut cur_else: &mut [Stmt] = else_body.as_mut_slice();
                while let [Stmt::If {
                    cond: ec,
                    then_body: et,
                    else_body: ee,
                    ..
                }] = cur_else
                {
                    resolve_expr_inferred(ec, None, locals, ctx);
                    resolve_stmts_inferred(et, ret_ty, locals, ctx);
                    cur_else = ee.as_mut_slice();
                }
                resolve_stmts_inferred(cur_else, ret_ty, locals, ctx);
            }
            Stmt::Guard {
                cond, else_body, ..
            } => {
                resolve_expr_inferred(cond, None, locals, ctx);
                resolve_stmts_inferred(else_body, ret_ty, locals, ctx);
            }
            Stmt::While { cond, body, .. } => {
                resolve_expr_inferred(cond, None, locals, ctx);
                resolve_stmts_inferred(body, ret_ty, locals, ctx);
            }
            Stmt::ForRange {
                start, end, body, ..
            } => {
                resolve_expr_inferred(start, None, locals, ctx);
                resolve_expr_inferred(end, None, locals, ctx);
                resolve_stmts_inferred(body, ret_ty, locals, ctx);
            }
            Stmt::ForIn { iter, body, .. } => {
                resolve_expr_inferred(iter, None, locals, ctx);
                resolve_stmts_inferred(body, ret_ty, locals, ctx);
            }
            Stmt::Match {
                scrutinee, arms, ..
            } => {
                resolve_expr_inferred(scrutinee, None, locals, ctx);
                let scrut_enum = ctx
                    .infer_expr_type(scrutinee, locals)
                    .filter(|n| ctx.enum_names.contains(*n))
                    .map(str::to_string);
                for arm in arms {
                    if let Some(en) = &scrut_enum {
                        resolve_pattern_enum(&mut arm.pattern, en);
                    }
                    if let Some(g) = &mut arm.guard {
                        resolve_expr_inferred(g, None, locals, ctx);
                    }
                    resolve_stmts_inferred(&mut arm.body, ret_ty, locals, ctx);
                }
            }
            Stmt::GhostBlock { body, .. } => {
                resolve_stmts_inferred(body, ret_ty, locals, ctx);
            }
            _ => {}
        }
    }
}

fn resolve_expr_inferred(
    expr: &mut Expr,
    expected: Option<&str>,
    locals: &BTreeMap<String, String>,
    ctx: &InferCtx,
) {
    // Rewrite `.Variant` / `.Variant(payload)` when an expected enum type is known
    if let Expr::InferredVariant {
        variant,
        payload,
        span,
    } = expr
    {
        if let Some(ename) = expected.filter(|n| ctx.enum_names.contains(*n)) {
            let vname = variant.clone();
            let sp = *span;
            let segments = if matches!(ename, "Result" | "Option") {
                vec![vname]
            } else {
                vec![ename.to_string(), vname]
            };
            if let Some(p) = payload.take() {
                let mut arg_expr = *p;
                resolve_expr_inferred(&mut arg_expr, None, locals, ctx);
                *expr = Expr::Call {
                    callee: Box::new(Expr::Path { segments, span: sp }),
                    type_args: Vec::new(),
                    args: vec![CallArg {
                        label: None,
                        mode: ArgMode::Let,
                        expr: arg_expr,
                        span: sp,
                    }],
                    span: sp,
                };
            } else {
                *expr = Expr::Path { segments, span: sp };
            }
            return;
        }
    }

    // Rewrite `[...]` set literal into `__bitset_lit.<Enum>(...)` when expected type is `BitSet[Enum]`
    if let Expr::ArrayLit { elements, span } = expr {
        if let Some(enum_name) = expected
            .and_then(|s| s.strip_prefix("BitSet:"))
            .filter(|en| ctx.enum_names.contains(*en))
        {
            let sp = *span;
            let mut call_args = Vec::with_capacity(elements.len());
            for el in elements.drain(..) {
                let mut resolved_el = el;
                resolve_expr_inferred(&mut resolved_el, Some(enum_name), locals, ctx);
                let esp = resolved_el.span();
                call_args.push(CallArg {
                    label: None,
                    mode: ArgMode::Let,
                    expr: resolved_el,
                    span: esp,
                });
            }
            *expr = Expr::Call {
                callee: Box::new(Expr::Path {
                    segments: vec!["__bitset_lit".to_string(), enum_name.to_string()],
                    span: sp,
                }),
                type_args: Vec::new(),
                args: call_args,
                span: sp,
            };
            return;
        }
    }

    match expr {
        Expr::Path { segments, span } if segments.len() == 2 => {
            if !ctx.enum_names.contains(&segments[0]) {
                if let Some(tname) = locals.get(&segments[0]) {
                    let is_real_field = ctx
                        .struct_fields
                        .get(tname)
                        .is_some_and(|fm| fm.contains_key(&segments[1]));
                    if !is_real_field {
                        if let Some(getter) =
                            ctx.prop_getters.get(&(tname.clone(), segments[1].clone()))
                        {
                            let sp = *span;
                            *expr = Expr::MethodCall {
                                receiver: Box::new(Expr::Path {
                                    segments: vec![segments[0].clone()],
                                    span: sp,
                                }),
                                method: getter.clone(),
                                args: Vec::new(),
                                span: sp,
                            };
                        }
                    }
                }
            }
        }
        Expr::StructInit {
            path, fields, base, ..
        } => {
            if let Some(b) = base.as_mut() {
                resolve_expr_inferred(b, expected, locals, ctx);
            }
            if path.is_empty() {
                if let Some(sname) = expected.filter(|n| ctx.struct_fields.contains_key(*n)) {
                    path.push(sname.to_string());
                } else if let Some(b) = base.as_deref() {
                    if let Some(sname) = ctx
                        .infer_expr_type(b, locals)
                        .filter(|n| ctx.struct_fields.contains_key(*n))
                    {
                        path.push(sname.to_string());
                    }
                }
            }
            let cur_struct = path.first().map(String::as_str);
            for (fname, fexpr) in fields {
                let f_expected = cur_struct
                    .and_then(|sn| ctx.struct_fields.get(sn))
                    .and_then(|fm| fm.get(fname))
                    .map(String::as_str)
                    .filter(|n| ctx.is_tracked(n));
                resolve_expr_inferred(fexpr, f_expected, locals, ctx);
            }
        }
        Expr::EnumArrayLit { entries, .. } => {
            let enum_hint = expected
                .and_then(|s| s.strip_prefix('[').and_then(|r| r.strip_suffix(']')))
                .filter(|en| ctx.enum_names.contains(*en))
                .map(str::to_string);
            for (kpath, vexpr, _) in entries {
                if kpath.len() == 1 {
                    if let Some(en) = &enum_hint {
                        kpath.insert(0, en.clone());
                    }
                }
                resolve_expr_inferred(vexpr, None, locals, ctx);
            }
        }
        Expr::BitPack { segments, .. } => {
            for (vexpr, _, _) in segments {
                resolve_expr_inferred(vexpr, None, locals, ctx);
            }
        }
        Expr::Call {
            callee,
            type_args,
            args,
            span,
        } => {
            resolve_expr_inferred(callee, None, locals, ctx);
            // Support explicit `BitSet[NavFlag]([.Armed, .ImuLocked])` constructor calls!
            if matches!(callee.as_ref(), Expr::Path { segments, .. } if segments.len() == 1 && segments[0] == "BitSet")
                && args.len() == 1
            {
                if let Some(TypeArg::Type(t)) = type_args.first() {
                    if ctx.enum_names.contains(&t.name) {
                        let hint = format!("BitSet:{}", t.name);
                        let mut inner = args[0].expr.clone();
                        resolve_expr_inferred(&mut inner, Some(&hint), locals, ctx);
                        let _ = span;
                        *expr = inner;
                        return;
                    }
                }
            }
            let cname = match callee.as_ref() {
                Expr::Path { segments, .. } if segments.len() == 1 => Some(segments[0].as_str()),
                _ => None,
            };
            let param_tys = cname.and_then(|n| ctx.fn_params.get(n));
            for (idx, a) in args.iter_mut().enumerate() {
                let p_expected = param_tys
                    .and_then(|ps| ps.get(idx))
                    .map(String::as_str)
                    .filter(|n| ctx.is_tracked(n));
                resolve_expr_inferred(&mut a.expr, p_expected, locals, ctx);
            }
        }
        Expr::MethodCall {
            receiver,
            method,
            args,
            ..
        } => {
            resolve_expr_inferred(receiver, None, locals, ctx);
            let param_tys = ctx.fn_params.get(method);
            for (idx, a) in args.iter_mut().enumerate() {
                let p_expected = param_tys
                    .and_then(|ps| ps.get(idx + 1))
                    .map(String::as_str)
                    .filter(|n| ctx.is_tracked(n));
                resolve_expr_inferred(&mut a.expr, p_expected, locals, ctx);
            }
        }
        Expr::IfExpr {
            cond,
            then_expr,
            else_expr,
            ..
        } => {
            resolve_expr_inferred(cond, None, locals, ctx);
            resolve_expr_inferred(then_expr, expected, locals, ctx);
            resolve_expr_inferred(else_expr, expected, locals, ctx);
        }
        Expr::MatchExpr {
            scrutinee, arms, ..
        } => {
            resolve_expr_inferred(scrutinee, None, locals, ctx);
            let scrut_enum = ctx
                .infer_expr_type(scrutinee, locals)
                .filter(|n| ctx.enum_names.contains(*n))
                .map(str::to_string);
            for arm in arms {
                if let Some(en) = &scrut_enum {
                    resolve_pattern_enum(&mut arm.pattern, en);
                }
                if let Some(g) = &mut arm.guard {
                    resolve_expr_inferred(g, None, locals, ctx);
                }
                let mut sub = locals.clone();
                // For expression-arms (single Stmt::Expr), propagate expected type!
                if arm.body.len() == 1 {
                    if let Stmt::Expr { expr: arm_e, .. } = &mut arm.body[0] {
                        resolve_expr_inferred(arm_e, expected, &sub, ctx);
                        continue;
                    }
                }
                resolve_stmts_inferred(&mut arm.body, expected, &mut sub, ctx);
            }
        }
        Expr::Binary { op, lhs, rhs, .. } => {
            if *op == BinOp::In {
                let lhs_enum = ctx
                    .infer_expr_type(lhs, locals)
                    .filter(|n| ctx.enum_names.contains(*n))
                    .map(|en| format!("BitSet:{en}"));
                resolve_expr_inferred(rhs, lhs_enum.as_deref(), locals, ctx);
                let rhs_enum = ctx
                    .infer_expr_type(rhs, locals)
                    .and_then(|s| s.strip_prefix("BitSet:"))
                    .map(str::to_string);
                resolve_expr_inferred(lhs, rhs_enum.as_deref(), locals, ctx);
            } else if matches!(
                op,
                BinOp::Eq
                    | BinOp::NotEq
                    | BinOp::LtEq
                    | BinOp::GtEq
                    | BinOp::Lt
                    | BinOp::Gt
                    | BinOp::BitOr
                    | BinOp::BitAnd
                    | BinOp::BitXor
                    | BinOp::Add
                    | BinOp::Sub
            ) {
                let lhs_ty = ctx.infer_expr_type(lhs, locals).map(str::to_string);
                let rhs_ty = ctx.infer_expr_type(rhs, locals).map(str::to_string);
                let exp_for_lhs = rhs_ty.as_deref().or(expected);
                let exp_for_rhs = lhs_ty.as_deref().or(expected);
                resolve_expr_inferred(lhs, exp_for_lhs, locals, ctx);
                let lhs_ty_after = ctx.infer_expr_type(lhs, locals).map(str::to_string);
                resolve_expr_inferred(rhs, lhs_ty_after.as_deref().or(exp_for_rhs), locals, ctx);
            } else {
                resolve_expr_inferred(lhs, None, locals, ctx);
                resolve_expr_inferred(rhs, None, locals, ctx);
            }
        }
        Expr::UnaryNeg { inner, .. } | Expr::UnaryNot { inner, .. } | Expr::Try { inner, .. } => {
            resolve_expr_inferred(inner, None, locals, ctx);
        }
        Expr::FieldAccess {
            receiver,
            field,
            span,
        } => {
            resolve_expr_inferred(receiver, None, locals, ctx);
            if let Some(tname) = ctx.infer_expr_type(receiver, locals) {
                let is_real_field = ctx
                    .struct_fields
                    .get(tname)
                    .is_some_and(|fm| fm.contains_key(field));
                if !is_real_field {
                    if let Some(getter) = ctx.prop_getters.get(&(tname.to_string(), field.clone()))
                    {
                        let sp = *span;
                        *expr = Expr::MethodCall {
                            receiver: receiver.clone(),
                            method: getter.clone(),
                            args: Vec::new(),
                            span: sp,
                        };
                    }
                }
            }
        }
        Expr::Index {
            receiver, index, ..
        } => {
            resolve_expr_inferred(receiver, None, locals, ctx);
            let idx_enum = match receiver.as_ref() {
                Expr::Path { segments, .. } if segments.len() == 1 => locals
                    .get(&segments[0])
                    .and_then(|s| s.strip_prefix('[').and_then(|r| r.strip_suffix(']')))
                    .map(str::to_string),
                _ => None,
            };
            resolve_expr_inferred(index, idx_enum.as_deref(), locals, ctx);
        }
        Expr::Slice {
            receiver,
            start,
            end,
            ..
        } => {
            resolve_expr_inferred(receiver, None, locals, ctx);
            resolve_expr_inferred(start, None, locals, ctx);
            resolve_expr_inferred(end, None, locals, ctx);
        }
        Expr::MultiIndex {
            receiver, indices, ..
        } => {
            resolve_expr_inferred(receiver, None, locals, ctx);
            for idx in indices {
                resolve_expr_inferred(idx, None, locals, ctx);
            }
        }
        Expr::ArrayLit { elements, .. } | Expr::Tuple { elements, .. } => {
            for e in elements {
                resolve_expr_inferred(e, None, locals, ctx);
            }
        }
        Expr::Closure { body, .. } => {
            resolve_expr_inferred(body, None, locals, ctx);
        }
        Expr::Block { stmts, .. } => {
            let mut sub_locals = locals.clone();
            resolve_stmts_inferred(stmts, expected, &mut sub_locals, ctx);
        }
        _ => {}
    }
}

fn subst_reflection_field_in_expr(expr: &mut Expr, var: &str, fname: &str, fidx: i64) {
    match expr {
        Expr::DynamicField {
            receiver,
            field_var,
            span,
        } => {
            subst_reflection_field_in_expr(receiver, var, fname, fidx);
            if field_var == var {
                let sp = *span;
                let recv = receiver.clone();
                *expr = Expr::FieldAccess {
                    receiver: recv,
                    field: fname.to_string(),
                    span: sp,
                };
            }
        }
        Expr::Path { segments, span } => {
            if segments.len() == 1 && segments[0] == var {
                let sp = *span;
                *expr = Expr::StringLit {
                    prefix: None,
                    value: fname.to_string(),
                    span: sp,
                };
            } else if segments.len() == 2 && segments[0] == var {
                let sp = *span;
                match segments[1].as_str() {
                    "name" => {
                        *expr = Expr::StringLit {
                            prefix: None,
                            value: fname.to_string(),
                            span: sp,
                        };
                    }
                    "index" => {
                        *expr = Expr::IntLit {
                            value: fidx,
                            unit: None,
                            span: sp,
                        };
                    }
                    _ => {}
                }
            }
        }
        Expr::FieldAccess {
            receiver,
            field,
            span,
        } => {
            if let Expr::Path { segments, .. } = receiver.as_ref() {
                if segments.len() == 1 && segments[0] == var {
                    let sp = *span;
                    if field == "name" {
                        *expr = Expr::StringLit {
                            prefix: None,
                            value: fname.to_string(),
                            span: sp,
                        };
                        return;
                    } else if field == "index" {
                        *expr = Expr::IntLit {
                            value: fidx,
                            unit: None,
                            span: sp,
                        };
                        return;
                    }
                }
            }
            subst_reflection_field_in_expr(receiver, var, fname, fidx);
        }
        Expr::ArrayLit { elements, .. } | Expr::Tuple { elements, .. } => {
            for e in elements {
                subst_reflection_field_in_expr(e, var, fname, fidx);
            }
        }
        Expr::StructInit { fields, base, .. } => {
            if let Some(b) = base {
                subst_reflection_field_in_expr(b, var, fname, fidx);
            }
            for (_, fe) in fields {
                subst_reflection_field_in_expr(fe, var, fname, fidx);
            }
        }
        Expr::Call { callee, args, .. } => {
            subst_reflection_field_in_expr(callee, var, fname, fidx);
            for a in args {
                subst_reflection_field_in_expr(&mut a.expr, var, fname, fidx);
            }
        }
        Expr::MethodCall { receiver, args, .. } => {
            subst_reflection_field_in_expr(receiver, var, fname, fidx);
            for a in args {
                subst_reflection_field_in_expr(&mut a.expr, var, fname, fidx);
            }
        }
        Expr::Index {
            receiver, index, ..
        } => {
            subst_reflection_field_in_expr(receiver, var, fname, fidx);
            subst_reflection_field_in_expr(index, var, fname, fidx);
        }
        Expr::MultiIndex {
            receiver, indices, ..
        } => {
            subst_reflection_field_in_expr(receiver, var, fname, fidx);
            for idx in indices {
                subst_reflection_field_in_expr(idx, var, fname, fidx);
            }
        }
        Expr::Slice {
            receiver,
            start,
            end,
            ..
        } => {
            subst_reflection_field_in_expr(receiver, var, fname, fidx);
            subst_reflection_field_in_expr(start, var, fname, fidx);
            subst_reflection_field_in_expr(end, var, fname, fidx);
        }
        Expr::Binary { lhs, rhs, .. } => {
            subst_reflection_field_in_expr(lhs, var, fname, fidx);
            subst_reflection_field_in_expr(rhs, var, fname, fidx);
        }
        Expr::UnaryNeg { inner, .. } | Expr::UnaryNot { inner, .. } | Expr::Try { inner, .. } => {
            subst_reflection_field_in_expr(inner, var, fname, fidx)
        }
        Expr::IfExpr {
            cond,
            then_expr,
            else_expr,
            ..
        } => {
            subst_reflection_field_in_expr(cond, var, fname, fidx);
            subst_reflection_field_in_expr(then_expr, var, fname, fidx);
            subst_reflection_field_in_expr(else_expr, var, fname, fidx);
        }
        Expr::MatchExpr {
            scrutinee, arms, ..
        } => {
            subst_reflection_field_in_expr(scrutinee, var, fname, fidx);
            for arm in arms {
                if let Some(g) = &mut arm.guard {
                    subst_reflection_field_in_expr(g, var, fname, fidx);
                }
                subst_reflection_field_in_stmts(&mut arm.body, var, fname, fidx);
            }
        }
        Expr::OrElse { expr, fallback, .. } => {
            subst_reflection_field_in_expr(expr, var, fname, fidx);
            subst_reflection_field_in_stmts(fallback, var, fname, fidx);
        }
        Expr::Closure { params, body, .. } => {
            if !params.iter().any(|p| p == var) {
                subst_reflection_field_in_expr(body, var, fname, fidx);
            }
        }
        Expr::Block { stmts, .. } => subst_reflection_field_in_stmts(stmts, var, fname, fidx),
        _ => {}
    }
}

fn subst_reflection_field_in_stmts(stmts: &mut [Stmt], var: &str, fname: &str, fidx: i64) {
    for st in stmts {
        match st {
            Stmt::DynamicFieldAssign {
                target,
                field_var,
                op,
                value,
                span,
            } => {
                let mut rhs = value.clone();
                subst_reflection_field_in_expr(&mut rhs, var, fname, fidx);
                if field_var == var {
                    let tgt = format!("{target}.{fname}");
                    let sp = *span;
                    let aop = *op;
                    *st = Stmt::Assign {
                        target: tgt,
                        op: aop,
                        value: rhs,
                        span: sp,
                    };
                } else {
                    *value = rhs;
                }
            }
            Stmt::Let { name, init, .. } => {
                subst_reflection_field_in_expr(init, var, fname, fidx);
                if name == var {
                    return;
                }
            }
            Stmt::TupleLet { init, .. }
            | Stmt::ArrayLet { init, .. }
            | Stmt::BitLet { init, .. } => {
                subst_reflection_field_in_expr(init, var, fname, fidx);
            }
            Stmt::Assign { value, .. } => {
                subst_reflection_field_in_expr(value, var, fname, fidx);
            }
            Stmt::IndexAssign { index, value, .. } => {
                subst_reflection_field_in_expr(index, var, fname, fidx);
                subst_reflection_field_in_expr(value, var, fname, fidx);
            }
            Stmt::MultiIndexAssign { indices, value, .. } => {
                for idx in indices {
                    subst_reflection_field_in_expr(idx, var, fname, fidx);
                }
                subst_reflection_field_in_expr(value, var, fname, fidx);
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
                ..
            } => {
                subst_reflection_field_in_expr(cond, var, fname, fidx);
                subst_reflection_field_in_stmts(then_body, var, fname, fidx);
                subst_reflection_field_in_stmts(else_body, var, fname, fidx);
            }
            Stmt::Guard {
                cond, else_body, ..
            } => {
                subst_reflection_field_in_expr(cond, var, fname, fidx);
                subst_reflection_field_in_stmts(else_body, var, fname, fidx);
            }
            Stmt::While {
                cond,
                invariant,
                decreases,
                body,
                ..
            } => {
                subst_reflection_field_in_expr(cond, var, fname, fidx);
                if let Some(inv) = invariant {
                    subst_reflection_field_in_expr(inv, var, fname, fidx);
                }
                if let Some(dec) = decreases {
                    subst_reflection_field_in_expr(dec, var, fname, fidx);
                }
                subst_reflection_field_in_stmts(body, var, fname, fidx);
            }
            Stmt::ForRange {
                var: iv,
                start,
                end,
                body,
                ..
            } => {
                subst_reflection_field_in_expr(start, var, fname, fidx);
                subst_reflection_field_in_expr(end, var, fname, fidx);
                if iv != var {
                    subst_reflection_field_in_stmts(body, var, fname, fidx);
                }
            }
            Stmt::ForIn {
                var: iv,
                iter,
                body,
                ..
            } => {
                subst_reflection_field_in_expr(iter, var, fname, fidx);
                if iv != var {
                    subst_reflection_field_in_stmts(body, var, fname, fidx);
                }
            }
            Stmt::StaticIf {
                cond,
                then_body,
                else_body,
                ..
            } => {
                subst_reflection_field_in_expr(cond, var, fname, fidx);
                subst_reflection_field_in_stmts(then_body, var, fname, fidx);
                subst_reflection_field_in_stmts(else_body, var, fname, fidx);
            }
            Stmt::StaticFor {
                var: iv,
                start,
                end,
                body,
                ..
            } => {
                subst_reflection_field_in_expr(start, var, fname, fidx);
                subst_reflection_field_in_expr(end, var, fname, fidx);
                if iv != var {
                    subst_reflection_field_in_stmts(body, var, fname, fidx);
                }
            }
            Stmt::Match {
                scrutinee, arms, ..
            } => {
                subst_reflection_field_in_expr(scrutinee, var, fname, fidx);
                for arm in arms {
                    if let Some(g) = &mut arm.guard {
                        subst_reflection_field_in_expr(g, var, fname, fidx);
                    }
                    subst_reflection_field_in_stmts(&mut arm.body, var, fname, fidx);
                }
            }
            Stmt::Return { expr: Some(e), .. } => {
                subst_reflection_field_in_expr(e, var, fname, fidx);
            }
            Stmt::Defer { expr, .. }
            | Stmt::ErrDefer { expr, .. }
            | Stmt::OkDefer { expr, .. }
            | Stmt::Expr { expr, .. } => {
                subst_reflection_field_in_expr(expr, var, fname, fidx);
            }
            Stmt::GhostBlock { body, .. } => {
                subst_reflection_field_in_stmts(body, var, fname, fidx);
            }
            _ => {}
        }
    }
}
