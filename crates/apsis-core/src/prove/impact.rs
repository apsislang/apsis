//! Cross-Service PR Blast-Radius, Contract Subtyping & Rolling-Deploy Skew Verifier (`apsis impact`).
//!
//! Answers the core production question in systems with dozens of independently-deployed services:
//! *"What does this PR change beyond the service it touches, and what breaks during a rolling
//! deployment when old callers talk to the new service or the new service publishes to old
//! consumers?"*
//!
//! Given a base fleet (or single service file) and a head fleet (plus optional untouched sibling
//! services in `--fleet <dir>`):
//! 1. **Semantic Filtering (`semdiff`):** Ignores comments, formatting, and internal body refactors
//!    that preserve signatures, effects, wire layouts, and contracts (`SAFE_INTERNAL`).
//! 2. **Deductive Liskov Contract Compatibility (`vcgen::check_contract_upgrade`):**
//!    - *Precondition Contravariance (`requires_v1 ⊢ requires_v2`):* Proves existing `v1` callers
//!      cannot send a request that `v2` rejects, or produces an exact breaking payload counterexample.
//!    - *Postcondition Covariance (`requires_v1 ∧ ensures_v2 ⊢ ensures_v1`):* Proves `v2` responses
//!      satisfy every guarantee downstream `v1` services rely on, or produces a breaking response.
//! 3. **Wire Schema & Enum Rolling-Skew Matrix:**
//!    - Detects removed/retyped struct fields (`BREAKING_WIRE_SCHEMA`), `@layout` bit-range shifts,
//!      added enum variants on published events (`ROLLING_SKEW_CONSUMER_FIRST`), and added optional
//!      fields (`BACKWARD_COMPATIBLE`).
//! 4. **Transitive Multi-Service Blast Radius & Safe Rollout Plan:**
//!    - Walks RPC dependencies, `@publishes("topic")` / `@consumes("topic")` event buses, and shared
//!      wire types across all services in the fleet, listing every directly and transitively affected
//!      service, a safe deployment wave ordering, and whether staging canarying / dual-versioning is
//!      mandatory before rollout.

use super::vcgen::{check_contract_upgrade, UpgradeVerdict};
use crate::ast::*;
use crate::semdiff::{diff_snapshots, fingerprint_module, DiffEntry};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum SkewClass {
    /// Internal body change only; contracts, wire types, and effects identical.
    SafeInternal,
    /// Contract relaxed/strengthened compatibly (proved by LIA + kernel) or optional trailing field.
    ProvedCompatible,
    /// Safe only if consumers/callees are deployed in a specific wave order (e.g. new enum variant).
    RollingSkewOrderRequired,
    /// Breaks mixed-version rolling deploy (`v1 <-> v2`); requires dual-versioning + staging canary.
    BreakingSkew,
}

impl SkewClass {
    pub fn as_str(self) -> &'static str {
        match self {
            SkewClass::SafeInternal => "SAFE_INTERNAL",
            SkewClass::ProvedCompatible => "PROVED_COMPATIBLE",
            SkewClass::RollingSkewOrderRequired => "ROLLING_SKEW_HAZARD",
            SkewClass::BreakingSkew => "BREAKING_BLAST_RADIUS",
        }
    }
}

#[derive(Clone, Debug)]
pub struct BoundaryFinding {
    pub service: String,
    pub item_kind: String,
    pub item_name: String,
    pub classification: SkewClass,
    pub detail: String,
    pub counterexample: Option<Vec<(String, i128)>>,
    pub affected_services: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct ServiceUnit {
    pub name: String,
    pub path: String,
    pub module: Module,
    pub rpcs_defined: BTreeSet<String>,
    pub topics_published: BTreeSet<String>,
    pub topics_consumed: BTreeSet<String>,
    pub types_defined: BTreeSet<String>,
    pub external_calls: BTreeSet<String>,
    pub external_types: BTreeSet<String>,
}

#[derive(Clone, Debug, Default)]
pub struct ImpactReport {
    pub total_services: usize,
    pub touched_services: Vec<String>,
    pub directly_impacted_untouched: Vec<String>,
    pub transitively_impacted_untouched: Vec<String>,
    pub findings: Vec<BoundaryFinding>,
    /// Directed edges `(upstream_caller_or_consumer, downstream_callee_or_publisher, reason)`.
    pub edges: Vec<(String, String, String)>,
    pub rollout_waves: Vec<Vec<String>>,
    pub requires_staging_canary: bool,
}

impl ImpactReport {
    pub fn safe_for_independent_rollout(&self) -> bool {
        !self
            .findings
            .iter()
            .any(|f| f.classification == SkewClass::BreakingSkew)
    }

    pub fn mermaid_graph(&self) -> String {
        let mut s = String::from("flowchart LR\n");
        let touched: BTreeSet<&str> = self.touched_services.iter().map(String::as_str).collect();
        let direct: BTreeSet<&str> = self
            .directly_impacted_untouched
            .iter()
            .map(String::as_str)
            .collect();
        let trans: BTreeSet<&str> = self
            .transitively_impacted_untouched
            .iter()
            .map(String::as_str)
            .collect();
        let mut nodes = BTreeSet::new();
        for n in &self.touched_services {
            nodes.insert(n.as_str());
        }
        for (a, b, _) in &self.edges {
            nodes.insert(a.as_str());
            nodes.insert(b.as_str());
        }
        for n in nodes {
            let tag = if touched.contains(n) {
                " [PR TOUCHED]"
            } else if direct.contains(n) {
                " [DIRECT BLAST]"
            } else if trans.contains(n) {
                " [TRANSITIVE]"
            } else {
                ""
            };
            let id = sanitize_id(n);
            s.push_str(&format!("  {id}[\"{n}{tag}\"]\n"));
        }
        for (from, to, why) in &self.edges {
            s.push_str(&format!(
                "  {} -->|\"{}\"| {}\n",
                sanitize_id(from),
                why.replace('"', "'"),
                sanitize_id(to)
            ));
        }
        s
    }

    pub fn to_json(&self) -> String {
        let esc = super::json_esc;
        let list = |xs: &[String]| -> String {
            xs.iter()
                .map(|x| format!("\"{}\"", esc(x)))
                .collect::<Vec<_>>()
                .join(",")
        };
        let waves: Vec<String> = self
            .rollout_waves
            .iter()
            .map(|w| format!("[{}]", list(w)))
            .collect();
        let findings_j: Vec<String> = self
            .findings
            .iter()
            .map(|f| {
                let cex = match &f.counterexample {
                    None => "null".to_string(),
                    Some(m) => {
                        let kv: Vec<String> = m
                            .iter()
                            .map(|(k, v)| format!("\"{}\":\"{}\"", esc(k), v))
                            .collect();
                        format!("{{{}}}", kv.join(","))
                    }
                };
                format!(
                    "{{\"service\":\"{}\",\"kind\":\"{}\",\"name\":\"{}\",\"classification\":\"{}\",\"detail\":\"{}\",\"counterexample\":{cex},\"affected_services\":[{}]}}",
                    esc(&f.service),
                    esc(&f.item_kind),
                    esc(&f.item_name),
                    f.classification.as_str(),
                    esc(&f.detail),
                    list(&f.affected_services)
                )
            })
            .collect();
        format!(
            "{{\"total_services\":{},\"safe_for_independent_rollout\":{},\"requires_staging_canary\":{},\"touched_services\":[{}],\"directly_impacted_untouched\":[{}],\"transitively_impacted_untouched\":[{}],\"rollout_waves\":[{}],\"findings\":[{}]}}",
            self.total_services,
            self.safe_for_independent_rollout(),
            self.requires_staging_canary,
            list(&self.touched_services),
            list(&self.directly_impacted_untouched),
            list(&self.transitively_impacted_untouched),
            waves.join(","),
            findings_j.join(",")
        )
    }
}

fn sanitize_id(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect()
}

fn attr_strings(attrs: &[Attribute], name: &str) -> Vec<String> {
    let mut out = Vec::new();
    for a in attrs {
        if a.name == name {
            for (_, e) in &a.args {
                match e {
                    Expr::StringLit { value, .. } => out.push(value.clone()),
                    Expr::Path { segments, .. } => out.push(segments.join(".")),
                    _ => {}
                }
            }
        }
    }
    out
}

pub fn build_service_unit(default_name: &str, path: &str, module: Module) -> ServiceUnit {
    let mut svc_name_opt = attr_strings(&module.attrs, "service").into_iter().next();
    let mut rpcs_defined = BTreeSet::new();
    let mut topics_published = BTreeSet::new();
    let mut topics_consumed = BTreeSet::new();
    let mut types_defined = BTreeSet::new();
    let mut external_calls = BTreeSet::new();
    let mut external_types = BTreeSet::new();

    for t in attr_strings(&module.attrs, "publishes") {
        topics_published.insert(t);
    }
    for t in attr_strings(&module.attrs, "consumes") {
        topics_consumed.insert(t);
    }

    let mut scan_item_attrs = |attrs: &[Attribute]| {
        if svc_name_opt.is_none() {
            svc_name_opt = attr_strings(attrs, "service").into_iter().next();
        }
        for t in attr_strings(attrs, "publishes") {
            topics_published.insert(t);
        }
        for t in attr_strings(attrs, "consumes") {
            topics_consumed.insert(t);
        }
    };

    for item in &module.items {
        match item {
            Item::TypeDecl {
                attrs, name, body, ..
            } => {
                scan_item_attrs(attrs);
                types_defined.insert(name.clone());
                match body {
                    TypeDefBody::Alias(t) => collect_ty_refs(t, &mut external_types),
                    TypeDefBody::Struct(fs) => {
                        for f in fs {
                            collect_ty_refs(&f.ty, &mut external_types);
                        }
                    }
                }
            }
            Item::EnumDecl {
                attrs,
                name,
                variants,
                ..
            } => {
                scan_item_attrs(attrs);
                types_defined.insert(name.clone());
                for v in variants {
                    for f in &v.fields {
                        collect_ty_refs(&f.ty, &mut external_types);
                    }
                }
            }
            Item::TraitDecl { attrs, .. } => scan_item_attrs(attrs),
            Item::FnDecl(f) => {
                scan_item_attrs(&f.attrs);
                rpcs_defined.insert(f.name.clone());
                for c in attr_strings(&f.attrs, "calls_rpc") {
                    external_calls.insert(c);
                }
                for p in &f.params {
                    collect_ty_refs(&p.ty, &mut external_types);
                }
                if let Some(rt) = &f.ret_ty {
                    collect_ty_refs(rt, &mut external_types);
                }
                collect_stmt_calls(&f.body, &mut external_calls);
            }
            Item::ImplDecl { methods, .. } => {
                for m in methods {
                    rpcs_defined.insert(m.name.clone());
                    collect_stmt_calls(&m.body, &mut external_calls);
                }
            }
            _ => {}
        }
    }

    let svc_name = svc_name_opt.unwrap_or_else(|| default_name.to_string());
    ServiceUnit {
        name: svc_name,
        path: path.to_string(),
        module,
        rpcs_defined,
        topics_published,
        topics_consumed,
        types_defined,
        external_calls,
        external_types,
    }
}

fn collect_ty_refs(t: &TypeExpr, out: &mut BTreeSet<String>) {
    out.insert(t.name.clone());
    for a in &t.args {
        if let TypeArg::Type(inner) = a {
            collect_ty_refs(inner, out);
        }
    }
}

fn collect_expr_calls(e: &Expr, out: &mut BTreeSet<String>) {
    match e {
        Expr::Call { callee, args, .. } => {
            if let Expr::Path { segments, .. } = callee.as_ref() {
                if let Some(last) = segments.last() {
                    out.insert(last.clone());
                }
                if segments.len() >= 2 {
                    out.insert(segments.join("."));
                }
            }
            for a in args {
                collect_expr_calls(&a.expr, out);
            }
        }
        Expr::MethodCall {
            receiver,
            method,
            args,
            ..
        } => {
            out.insert(method.clone());
            collect_expr_calls(receiver, out);
            for a in args {
                collect_expr_calls(&a.expr, out);
            }
        }
        Expr::Binary { lhs, rhs, .. } => {
            collect_expr_calls(lhs, out);
            collect_expr_calls(rhs, out);
        }
        Expr::UnaryNeg { inner, .. } | Expr::UnaryNot { inner, .. } | Expr::Try { inner, .. } => {
            collect_expr_calls(inner, out);
        }
        Expr::IfExpr {
            cond,
            then_expr,
            else_expr,
            ..
        } => {
            collect_expr_calls(cond, out);
            collect_expr_calls(then_expr, out);
            collect_expr_calls(else_expr, out);
        }
        Expr::StructInit { path, fields, .. } => {
            if let Some(s) = path.last() {
                out.insert(s.clone());
            }
            for (_, fe) in fields {
                collect_expr_calls(fe, out);
            }
        }
        _ => {}
    }
}

fn collect_stmt_calls(stmts: &[Stmt], out: &mut BTreeSet<String>) {
    for s in stmts {
        match s {
            Stmt::Let { ty, init, .. } => {
                if let Some(t) = ty {
                    collect_ty_refs(t, out);
                }
                collect_expr_calls(init, out);
            }
            Stmt::Assign { value, .. } => collect_expr_calls(value, out),
            Stmt::If {
                cond,
                then_body,
                else_body,
                ..
            } => {
                collect_expr_calls(cond, out);
                collect_stmt_calls(then_body, out);
                collect_stmt_calls(else_body, out);
            }
            Stmt::Guard {
                cond, else_body, ..
            } => {
                collect_expr_calls(cond, out);
                collect_stmt_calls(else_body, out);
            }
            Stmt::While { cond, body, .. } => {
                collect_expr_calls(cond, out);
                collect_stmt_calls(body, out);
            }
            Stmt::ForRange {
                start, end, body, ..
            } => {
                collect_expr_calls(start, out);
                collect_expr_calls(end, out);
                collect_stmt_calls(body, out);
            }
            Stmt::ForIn { iter, body, .. } => {
                collect_expr_calls(iter, out);
                collect_stmt_calls(body, out);
            }
            Stmt::Match {
                scrutinee, arms, ..
            } => {
                collect_expr_calls(scrutinee, out);
                for a in arms {
                    collect_stmt_calls(&a.body, out);
                }
            }
            Stmt::Return { expr: Some(e), .. } | Stmt::Expr { expr: e, .. } => {
                collect_expr_calls(e, out);
            }
            _ => {}
        }
    }
}

/// Computes the cross-service PR blast radius, contract upgrade proofs, and rolling-deploy waves.
pub fn analyze_fleet_impact(
    base_fleet: &[ServiceUnit],
    head_fleet: &[ServiceUnit],
) -> ImpactReport {
    let base_map: BTreeMap<&str, &ServiceUnit> =
        base_fleet.iter().map(|s| (s.name.as_str(), s)).collect();
    let head_map: BTreeMap<&str, &ServiceUnit> =
        head_fleet.iter().map(|s| (s.name.as_str(), s)).collect();

    let mut all_names: BTreeSet<String> = BTreeSet::new();
    for k in base_map.keys().chain(head_map.keys()) {
        all_names.insert((*k).to_string());
    }

    // Build cross-service dependency graph over head_fleet (merged with base for removed items).
    // Edge `(dependent, provider, reason)` means `dependent` relies on `provider`.
    let mut edges: Vec<(String, String, String)> = Vec::new();
    let active_units: Vec<&ServiceUnit> = all_names
        .iter()
        .filter_map(|n| {
            head_map
                .get(n.as_str())
                .or_else(|| base_map.get(n.as_str()))
                .copied()
        })
        .collect();

    for u in &active_units {
        for v in &active_units {
            if u.name == v.name {
                continue;
            }
            // 1. RPC calls from `u` into `v` (where `u` does not define the function locally)
            for call in &u.external_calls {
                let short = call.rsplit('.').next().unwrap_or(call);
                if !u.rpcs_defined.contains(short) && v.rpcs_defined.contains(short) {
                    let why = format!("rpc:{short}");
                    if !edges
                        .iter()
                        .any(|e| e.0 == u.name && e.1 == v.name && e.2 == why)
                    {
                        edges.push((u.name.clone(), v.name.clone(), why));
                    }
                }
            }
            // 2. Event topics published by `v` and consumed by `u`
            for topic in u.topics_consumed.intersection(&v.topics_published) {
                let why = format!("topic:{topic}");
                if !edges
                    .iter()
                    .any(|e| e.0 == u.name && e.1 == v.name && e.2 == why)
                {
                    edges.push((u.name.clone(), v.name.clone(), why));
                }
            }
            // 3. Shared wire types defined in `v` and referenced in `u` (and not redefined identically without coupling)
            for ty in &u.external_types {
                if !u.types_defined.contains(ty) && v.types_defined.contains(ty) {
                    let why = format!("schema:{ty}");
                    if !edges
                        .iter()
                        .any(|e| e.0 == u.name && e.1 == v.name && e.2 == why)
                    {
                        edges.push((u.name.clone(), v.name.clone(), why));
                    }
                }
            }
        }
    }

    let mut touched_services = Vec::new();
    let mut findings = Vec::new();
    let mut breaking_changed_services = BTreeSet::new();
    let mut visible_changed_services = BTreeSet::new();

    for name in &all_names {
        match (base_map.get(name.as_str()), head_map.get(name.as_str())) {
            (Some(old_u), Some(new_u)) => {
                let snap_a = fingerprint_module(&old_u.module);
                let snap_b = fingerprint_module(&new_u.module);
                if snap_a.root_hash == snap_b.root_hash {
                    continue;
                }
                touched_services.push(name.clone());
                let diffs = diff_snapshots(&snap_a, &snap_b);
                for d in diffs {
                    let finding = classify_diff_entry(old_u, new_u, &d, &edges);
                    if finding.classification != SkewClass::SafeInternal {
                        visible_changed_services.insert(name.clone());
                    }
                    if matches!(
                        finding.classification,
                        SkewClass::BreakingSkew | SkewClass::RollingSkewOrderRequired
                    ) {
                        breaking_changed_services.insert(name.clone());
                    }
                    findings.push(finding);
                }
            }
            (None, Some(new_u)) => {
                touched_services.push(name.clone());
                findings.push(BoundaryFinding {
                    service: name.clone(),
                    item_kind: "service".into(),
                    item_name: new_u.name.clone(),
                    classification: SkewClass::ProvedCompatible,
                    detail: "new service added (no existing callers in v1)".into(),
                    counterexample: None,
                    affected_services: Vec::new(),
                });
            }
            (Some(old_u), None) => {
                touched_services.push(name.clone());
                let dependents: Vec<String> = edges
                    .iter()
                    .filter(|(_, p, _)| p == name)
                    .map(|(d, _, _)| d.clone())
                    .collect::<BTreeSet<_>>()
                    .into_iter()
                    .collect();
                let cls = if dependents.is_empty() {
                    SkewClass::ProvedCompatible
                } else {
                    visible_changed_services.insert(name.clone());
                    breaking_changed_services.insert(name.clone());
                    SkewClass::BreakingSkew
                };
                findings.push(BoundaryFinding {
                    service: name.clone(),
                    item_kind: "service".into(),
                    item_name: old_u.name.clone(),
                    classification: cls,
                    detail: "service removed".into(),
                    counterexample: None,
                    affected_services: dependents,
                });
            }
            (None, None) => {}
        }
    }

    // Compute untouched direct & transitive blast radius from `visible_changed_services`.
    let touched_set: BTreeSet<String> = touched_services.iter().cloned().collect();
    let mut direct_untouched = BTreeSet::new();
    for (dep, prov, _) in &edges {
        if visible_changed_services.contains(prov) && !touched_set.contains(dep) {
            direct_untouched.insert(dep.clone());
        }
    }
    let mut transitive_untouched = BTreeSet::new();
    let mut frontier: Vec<String> = direct_untouched.iter().cloned().collect();
    let mut seen: BTreeSet<String> = touched_set.union(&direct_untouched).cloned().collect();
    while let Some(cur) = frontier.pop() {
        for (dep, prov, _) in &edges {
            if prov == &cur && seen.insert(dep.clone()) {
                transitive_untouched.insert(dep.clone());
                frontier.push(dep.clone());
            }
        }
    }

    let rollout_waves =
        compute_rollout_waves(&touched_services, &direct_untouched, &edges, &findings);
    let requires_staging_canary = findings.iter().any(|f| {
        matches!(
            f.classification,
            SkewClass::BreakingSkew | SkewClass::RollingSkewOrderRequired
        )
    }) || !direct_untouched.is_empty()
        && !breaking_changed_services.is_empty();

    ImpactReport {
        total_services: all_names.len(),
        touched_services,
        directly_impacted_untouched: direct_untouched.into_iter().collect(),
        transitively_impacted_untouched: transitive_untouched.into_iter().collect(),
        findings,
        edges,
        rollout_waves,
        requires_staging_canary,
    }
}

fn find_fn<'a>(m: &'a Module, name: &str) -> Option<&'a FnDecl> {
    for it in &m.items {
        match it {
            Item::FnDecl(f) if f.name == name => return Some(f),
            Item::ImplDecl { methods, .. } => {
                for f in methods {
                    if f.name == name {
                        return Some(f);
                    }
                }
            }
            _ => {}
        }
    }
    None
}

fn find_struct<'a>(m: &'a Module, name: &str) -> Option<&'a [FieldDecl]> {
    for it in &m.items {
        if let Item::TypeDecl {
            name: n,
            body: TypeDefBody::Struct(fs),
            ..
        } = it
        {
            if n == name {
                return Some(fs);
            }
        }
    }
    None
}

fn find_enum<'a>(m: &'a Module, name: &str) -> Option<&'a [EnumVariant]> {
    for it in &m.items {
        if let Item::EnumDecl {
            name: n, variants, ..
        } = it
        {
            if n == name {
                return Some(variants);
            }
        }
    }
    None
}

fn dependents_of_item(
    svc: &str,
    item_kind: &str,
    item_name: &str,
    svc_topics: &BTreeSet<String>,
    edges: &[(String, String, String)],
) -> Vec<String> {
    let mut out = BTreeSet::new();
    for (dep, prov, why) in edges {
        if prov != svc || dep == svc {
            continue;
        }
        let matches_item = match item_kind {
            "fn" => {
                why == &format!("rpc:{item_name}")
                    || svc_topics.iter().any(|t| why == &format!("topic:{t}"))
            }
            "type" | "enum" => {
                why == &format!("schema:{item_name}")
                    || svc_topics.iter().any(|t| why == &format!("topic:{t}"))
            }
            _ => true,
        };
        if matches_item {
            out.insert(dep.clone());
        }
    }
    out.into_iter().collect()
}

fn classify_diff_entry(
    old_u: &ServiceUnit,
    new_u: &ServiceUnit,
    d: &DiffEntry,
    edges: &[(String, String, String)],
) -> BoundaryFinding {
    match d {
        DiffEntry::BodyChanged { kind, name, .. } => BoundaryFinding {
            service: new_u.name.clone(),
            item_kind: kind.clone(),
            item_name: name.clone(),
            classification: SkewClass::SafeInternal,
            detail:
                "implementation body changed; signature, effects, and formal contracts preserved"
                    .into(),
            counterexample: None,
            affected_services: Vec::new(),
        },
        DiffEntry::Added(fp) => BoundaryFinding {
            service: new_u.name.clone(),
            item_kind: fp.kind.clone(),
            item_name: fp.name.clone(),
            classification: SkewClass::ProvedCompatible,
            detail: format!("added {} `{}` (additive API)", fp.kind, fp.name),
            counterexample: None,
            affected_services: Vec::new(),
        },
        DiffEntry::Removed(fp) => {
            let deps = dependents_of_item(
                &old_u.name,
                &fp.kind,
                &fp.name,
                &old_u.topics_published,
                edges,
            );
            BoundaryFinding {
                service: new_u.name.clone(),
                item_kind: fp.kind.clone(),
                item_name: fp.name.clone(),
                classification: SkewClass::BreakingSkew,
                detail: format!(
                    "removed {} `{}` (old callers/consumers fail during rolling deploy)",
                    fp.kind, fp.name
                ),
                counterexample: None,
                affected_services: deps,
            }
        }
        DiffEntry::InterfaceChanged {
            kind,
            name,
            old_summary,
            new_summary,
        } => {
            let deps = dependents_of_item(&old_u.name, kind, name, &new_u.topics_published, edges);
            if kind == "fn" {
                if let (Some(fo), Some(fn_new)) =
                    (find_fn(&old_u.module, name), find_fn(&new_u.module, name))
                {
                    // Check added effects
                    let added_eff: Vec<&String> = fn_new
                        .effects
                        .iter()
                        .filter(|e| !fo.effects.contains(e))
                        .collect();
                    let upg = check_contract_upgrade(&old_u.module, fo, &new_u.module, fn_new);
                    if let UpgradeVerdict::Broken(m) = upg.pre_contravariant {
                        return BoundaryFinding {
                            service: new_u.name.clone(),
                            item_kind: "fn".into(),
                            item_name: name.clone(),
                            classification: SkewClass::BreakingSkew,
                            detail: format!(
                                "strengthened `requires` precondition breaks rolling deploy (`v1` callers can send values rejected by `v2`): {old_summary} -> {new_summary}"
                            ),
                            counterexample: Some(m),
                            affected_services: deps,
                        };
                    }
                    if let UpgradeVerdict::Broken(m) = upg.post_covariant {
                        return BoundaryFinding {
                            service: new_u.name.clone(),
                            item_kind: "fn".into(),
                            item_name: name.clone(),
                            classification: SkewClass::BreakingSkew,
                            detail: format!(
                                "weakened `ensures` postcondition breaks downstream `v1` guarantees: {old_summary} -> {new_summary}"
                            ),
                            counterexample: Some(m),
                            affected_services: deps,
                        };
                    }
                    if upg.pre_contravariant == UpgradeVerdict::Proved
                        && upg.post_covariant == UpgradeVerdict::Proved
                        && added_eff.is_empty()
                    {
                        return BoundaryFinding {
                            service: new_u.name.clone(),
                            item_kind: "fn".into(),
                            item_name: name.clone(),
                            classification: SkewClass::ProvedCompatible,
                            detail: "Liskov contract subtyping PROVED (kernel-checked): weakened `requires` / strengthened `ensures` is 100% rolling-deploy compatible".into(),
                            counterexample: None,
                            affected_services: deps,
                        };
                    }
                }
            } else if kind == "type" {
                if let (Some(so), Some(sn)) = (
                    find_struct(&old_u.module, name),
                    find_struct(&new_u.module, name),
                ) {
                    return classify_struct_evolution(&new_u.name, name, so, sn, deps);
                }
            } else if kind == "enum" {
                if let (Some(eo), Some(en)) = (
                    find_enum(&old_u.module, name),
                    find_enum(&new_u.module, name),
                ) {
                    return classify_enum_evolution(&new_u.name, name, eo, en, deps);
                }
            }
            BoundaryFinding {
                service: new_u.name.clone(),
                item_kind: kind.clone(),
                item_name: name.clone(),
                classification: SkewClass::RollingSkewOrderRequired,
                detail: format!("interface changed: `{old_summary}` -> `{new_summary}`"),
                counterexample: None,
                affected_services: deps,
            }
        }
    }
}

fn classify_struct_evolution(
    svc: &str,
    name: &str,
    old_fs: &[FieldDecl],
    new_fs: &[FieldDecl],
    deps: Vec<String>,
) -> BoundaryFinding {
    let new_by_name: BTreeMap<&str, &FieldDecl> =
        new_fs.iter().map(|f| (f.name.as_str(), f)).collect();
    for of in old_fs {
        match new_by_name.get(of.name.as_str()) {
            None => {
                return BoundaryFinding {
                    service: svc.to_string(),
                    item_kind: "type".into(),
                    item_name: name.to_string(),
                    classification: SkewClass::BreakingSkew,
                    detail: format!(
                        "wire struct `{name}` removed field `{}` (breaks `v1` readers/writers)",
                        of.name
                    ),
                    counterexample: None,
                    affected_services: deps,
                }
            }
            Some(nf) => {
                if of.ty.name != nf.ty.name || of.bit_range != nf.bit_range {
                    return BoundaryFinding {
                        service: svc.to_string(),
                        item_kind: "type".into(),
                        item_name: name.to_string(),
                        classification: SkewClass::BreakingSkew,
                        detail: format!(
                            "wire struct `{name}` incompatibly changed type/bit-layout of field `{}`",
                            of.name
                        ),
                        counterexample: None,
                        affected_services: deps,
                    };
                }
            }
        }
    }
    // All old fields preserved; check added fields.
    let old_names: BTreeSet<&str> = old_fs.iter().map(|f| f.name.as_str()).collect();
    let added: Vec<&FieldDecl> = new_fs
        .iter()
        .filter(|f| !old_names.contains(f.name.as_str()))
        .collect();
    if added.iter().all(|f| f.default.is_some()) {
        BoundaryFinding {
            service: svc.to_string(),
            item_kind: "type".into(),
            item_name: name.to_string(),
            classification: SkewClass::ProvedCompatible,
            detail: format!(
                "wire struct `{name}` added {} defaulted field(s) (backward/forward rolling compatible)",
                added.len()
            ),
            counterexample: None,
            affected_services: deps,
        }
    } else {
        BoundaryFinding {
            service: svc.to_string(),
            item_kind: "type".into(),
            item_name: name.to_string(),
            classification: SkewClass::RollingSkewOrderRequired,
            detail: format!(
                "wire struct `{name}` added non-defaulted field(s); deploy readers/consumers before writers or add field defaults"
            ),
            counterexample: None,
            affected_services: deps,
        }
    }
}

fn classify_enum_evolution(
    svc: &str,
    name: &str,
    old_vs: &[EnumVariant],
    new_vs: &[EnumVariant],
    deps: Vec<String>,
) -> BoundaryFinding {
    for (i, ov) in old_vs.iter().enumerate() {
        match new_vs.get(i) {
            Some(nv) if nv.name == ov.name && nv.fields.len() == ov.fields.len() => {}
            _ => {
                return BoundaryFinding {
                    service: svc.to_string(),
                    item_kind: "enum".into(),
                    item_name: name.to_string(),
                    classification: SkewClass::BreakingSkew,
                    detail: format!(
                        "wire enum `{name}` removed, reordered, or altered existing variant `{}`",
                        ov.name
                    ),
                    counterexample: None,
                    affected_services: deps,
                }
            }
        }
    }
    let added: Vec<&str> = new_vs[old_vs.len()..]
        .iter()
        .map(|v| v.name.as_str())
        .collect();
    BoundaryFinding {
        service: svc.to_string(),
        item_kind: "enum".into(),
        item_name: name.to_string(),
        classification: SkewClass::RollingSkewOrderRequired,
        detail: format!(
            "wire enum `{name}` appended variant(s) [{}]: CONSUMER-FIRST deploy required (`v1` consumers lack match arms for new variants)",
            added.join(", ")
        ),
        counterexample: None,
        affected_services: deps,
    }
}

fn compute_rollout_waves(
    touched: &[String],
    direct_untouched: &BTreeSet<String>,
    edges: &[(String, String, String)],
    findings: &[BoundaryFinding],
) -> Vec<Vec<String>> {
    let consumer_first_providers: BTreeSet<&str> = findings
        .iter()
        .filter(|f| f.classification == SkewClass::RollingSkewOrderRequired)
        .map(|f| f.service.as_str())
        .collect();

    // Build ordering constraints `(first, second)`:
    // -Normally provider (callee) upgrades before dependent (caller) when API is additive/compatible.
    // -For `RollingSkewOrderRequired` (e.g. appended enum variant on an event), consumers MUST upgrade BEFORE publisher!
    let mut nodes: BTreeSet<String> = touched.iter().cloned().collect();
    for s in direct_untouched {
        if edges
            .iter()
            .any(|(d, p, _)| d == s && consumer_first_providers.contains(p.as_str()))
        {
            nodes.insert(s.clone());
        }
    }
    let mut before: Vec<(String, String)> = Vec::new();
    for (dep, prov, _) in edges {
        if !nodes.contains(dep) || !nodes.contains(prov) || dep == prov {
            continue;
        }
        if consumer_first_providers.contains(prov.as_str()) {
            before.push((dep.clone(), prov.clone()));
        } else {
            before.push((prov.clone(), dep.clone()));
        }
    }

    let mut remaining = nodes;
    let mut waves = Vec::new();
    while !remaining.is_empty() {
        let wave: Vec<String> = remaining
            .iter()
            .filter(|n| !before.iter().any(|(a, b)| b == *n && remaining.contains(a)))
            .cloned()
            .collect();
        if wave.is_empty() {
            // Cycle in skew constraints: emit remaining together (requires dual-version / feature flag)
            waves.push(remaining.into_iter().collect());
            break;
        }
        for w in &wave {
            remaining.remove(w);
        }
        waves.push(wave);
    }
    waves
}
