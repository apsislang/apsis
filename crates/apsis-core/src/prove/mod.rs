//! `apsis prove` — sound, modular, certificate-producing deductive verification.
//!
//! Pipeline per function (one Hoare triple at a time, callees by contract):
//! 1. [`vcgen`] symbolically executes the body and emits obligations
//!    (`hypotheses ⊢ goal`) for every run-time check and every contract.
//! 2. [`solver`] decides `hypotheses ∧ ¬goal` over exact integers.
//! 3. Every `unsat` answer is turned into an `.apc` certificate and re-checked by the
//!    independent [`kernel`] before it counts as *proved*.
//! 4. [`flow`] checks `@depends` information-flow contracts.
//!
//! Results are deterministic (resource limits are step counts, never wall-clock time),
//! cached by VC hash, and solved in parallel.

pub mod flow;
pub mod impact;
pub mod kernel;
pub mod lin;
pub mod model;
pub mod solver;
pub mod vcgen;

use crate::ast::{Expr, FnDecl, Item, Module};
use crate::diag::Span;
use lin::{encode_formula, F};
use solver::{Limits, Outcome};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use vcgen::{CheckKind, FnVcs, ModCtx};

#[derive(Clone, Debug)]
pub struct ProveOptions {
    pub limits: Limits,
    pub threads: usize,
    pub cache_dir: Option<PathBuf>,
    pub only: Option<String>,
    /// When set, only these functions are analysed; everything else (imported library
    /// code) is used through its contract/body but reported as a library dependency.
    pub focus: Option<std::collections::BTreeSet<String>>,
}

impl Default for ProveOptions {
    fn default() -> Self {
        ProveOptions {
            limits: Limits::default(),
            threads: std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1),
            cache_dir: None,
            only: None,
            focus: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Status {
    /// Proved, with a kernel-checked certificate.
    Proved,
    /// A model of `hypotheses ∧ ¬goal`. `definite` = no abstraction on the path.
    Counterexample {
        model: Vec<(String, i128)>,
        definite: bool,
    },
    /// Neither proved nor refuted within the deterministic resource limits.
    Unknown(String),
    /// Unproved but justified by a reviewed `@justify` annotation.
    Justified(String),
}

#[derive(Clone, Debug)]
pub struct ObResult {
    pub kind: CheckKind,
    pub span: Span,
    pub desc: String,
    pub status: Status,
    pub vc: String,
    pub proof: Option<String>,
    pub cached: bool,
}

#[derive(Clone, Debug)]
pub struct FnReport {
    pub name: String,
    pub span: Span,
    pub obligations: Vec<ObResult>,
    pub unsupported: Vec<(Span, String)>,
    pub assumptions: Vec<String>,
    pub flow: flow::FlowResult,
    pub must_verify: bool,
    pub is_lemma: bool,
    pub profile: Option<String>,
    pub wcet_cycles: u64,
    /// Unison/Blood-surpassing content-addressed semantic closure hash (`ca:<sha256>`):
    /// span-free AST hash of `fn` + transitive callee `sig_hash`es + module type hashes.
    pub ca_hash: String,
    pub callees: Vec<String>,
}

impl FnReport {
    pub fn fully_proved(&self) -> bool {
        self.unsupported.is_empty()
            && self.flow.violations.is_empty()
            && self
                .obligations
                .iter()
                .all(|o| matches!(o.status, Status::Proved | Status::Justified(_)))
    }
}

#[derive(Clone, Debug, Default)]
pub struct ProofReport {
    pub fns: Vec<FnReport>,
    pub cache_hits: usize,
    pub module_merkle_root: String,
}

fn collect_fns(module: &Module) -> Vec<(&FnDecl, Option<String>)> {
    let mut out = Vec::new();
    for item in &module.items {
        match item {
            Item::FnDecl(f) => out.push((f, None)),
            Item::ImplDecl {
                target_ty, methods, ..
            } => {
                for m in methods {
                    out.push((m, Some(target_ty.name.clone())));
                }
            }
            _ => {}
        }
    }
    out
}

fn justifications(f: &FnDecl) -> Vec<(Vec<CheckKind>, String)> {
    let mut out = Vec::new();
    for a in &f.attrs {
        if a.name != "justify" {
            continue;
        }
        let mut kinds = Vec::new();
        let mut reason = String::new();
        for (label, e) in &a.args {
            match (label.as_deref(), e) {
                (_, Expr::StringLit { value, .. }) => reason = value.clone(),
                (_, Expr::Path { segments, .. }) => {
                    kinds.extend(CheckKind::from_code_or_name(&segments.join(".")))
                }
                _ => {}
            }
        }
        if !reason.trim().is_empty() && !kinds.is_empty() {
            out.push((kinds, reason));
        }
    }
    out
}

/// Encodes one obligation's VC (`hyps ∧ ¬goal`) in `.apc` form (without header/id).
fn encode_vc(vcs: &FnVcs, hyps: &[F], goal: &F) -> String {
    let mut s = String::new();
    s.push_str(&format!("{}", vcs.prods.len()));
    for (p, x, y) in &vcs.prods {
        s.push_str(&format!(" {p} {x} {y}"));
    }
    s.push_str(&format!("\n{}", hyps.len() + 1));
    for h in hyps {
        s.push('\n');
        encode_formula(h, &mut s);
    }
    s.push('\n');
    encode_formula(&goal.not(), &mut s);
    s
}

fn single_cert(vc: &str, proof: &str) -> String {
    format!("{} 1 1\n0 1 {vc}\n{proof}\n", kernel::MAGIC)
}

fn cache_key(vc: &str, limits: &Limits) -> String {
    let h = crate::sha256::sha256(
        format!(
            "apsis-prove-v1|{}|{}|{vc}",
            limits.max_nodes, limits.max_fm_facts
        )
        .as_bytes(),
    );
    crate::sha256::hex_encode(&h)
}

struct Job {
    fn_idx: usize,
    ob_idx: usize,
    formulas: Vec<F>,
    vc: String,
}

fn extract_profile_names(attrs: &[crate::ast::Attribute]) -> Vec<String> {
    let mut out = Vec::new();
    for a in attrs {
        if a.name == "profile" {
            for (_, e) in &a.args {
                if let Expr::Path { segments, .. } = e {
                    if let Some(last) = segments.last() {
                        out.push(last.clone());
                    }
                }
            }
        }
    }
    out
}

fn compute_fn_ca_hash(
    fname: &str,
    callees: &std::collections::BTreeSet<String>,
    snap: &crate::semdiff::ModuleSnapshot,
    type_digest: &str,
) -> String {
    let own = snap
        .items
        .get(&format!("fn:{fname}"))
        .map(|fp| fp.full_hash.as_str())
        .unwrap_or(fname);
    let mut buf = format!("apsis-ca-v1|{own}|{type_digest}");
    for c in callees {
        let csig = snap
            .items
            .get(&format!("fn:{c}"))
            .map(|fp| fp.sig_hash.as_str())
            .unwrap_or(c.as_str());
        buf.push('|');
        buf.push_str(c);
        buf.push(':');
        buf.push_str(csig);
    }
    let hex = crate::sha256::hex_encode(&crate::sha256::sha256(buf.as_bytes()));
    format!("ca:{}", &hex[..24])
}

fn fn_cache_path(dir: &std::path::Path, ca_hash: &str, limits: &Limits) -> PathBuf {
    let tag = ca_hash.strip_prefix("ca:").unwrap_or(ca_hash);
    dir.join(format!(
        "fn_{tag}_{}_{}.fnproof",
        limits.max_nodes, limits.max_fm_facts
    ))
}

fn try_load_cached_fn_obs(
    dir: &std::path::Path,
    ca_hash: &str,
    limits: &Limits,
) -> Option<(Vec<ObResult>, Vec<String>)> {
    let raw = std::fs::read_to_string(fn_cache_path(dir, ca_hash, limits)).ok()?;
    let mut blocks = raw.split("\n===APSIS_FN_OB===\n");
    let header = blocks.next()?;
    if header != "apsis-fnproof-v1" {
        return None;
    }
    let assump_raw = blocks.next()?;
    let assumptions: Vec<String> = if assump_raw.is_empty() {
        Vec::new()
    } else {
        assump_raw.lines().map(str::to_string).collect()
    };
    let mut obs = Vec::new();
    for b in blocks {
        if b.trim().is_empty() {
            continue;
        }
        let mut parts = b.splitn(3, "\n---APSIS_PART---\n");
        let meta = parts.next()?;
        let vc = parts.next()?.to_string();
        let proof = parts.next()?.to_string();
        let mut mlines = meta.lines();
        let code = mlines.next()?;
        let line: usize = mlines.next()?.parse().ok()?;
        let col: usize = mlines.next()?.parse().ok()?;
        let desc = mlines.next()?.to_string();
        let label = mlines.next().unwrap_or("");
        let kind = CheckKind::from_code_or_name(code)
            .into_iter()
            .find(|k| label.is_empty() || k.label() == label)?;
        // Every cached function obligation is re-verified by the independent proof kernel!
        if kernel::check_certificate(&single_cert(&vc, &proof)).is_err() {
            return None;
        }
        obs.push(ObResult {
            kind,
            span: Span::new(0, 0, line, col),
            desc,
            status: Status::Proved,
            vc,
            proof: Some(proof),
            cached: true,
        });
    }
    Some((obs, assumptions))
}

fn save_cached_fn_obs(
    dir: &std::path::Path,
    ca_hash: &str,
    limits: &Limits,
    obs: &[ObResult],
    assumptions: &[String],
) {
    if !obs
        .iter()
        .all(|o| matches!(o.status, Status::Proved) && o.proof.is_some())
    {
        return;
    }
    let mut buf = String::from("apsis-fnproof-v1\n===APSIS_FN_OB===\n");
    buf.push_str(&assumptions.join("\n"));
    for o in obs {
        let Some(proof) = &o.proof else {
            return;
        };
        buf.push_str("\n===APSIS_FN_OB===\n");
        buf.push_str(&format!(
            "{}\n{}\n{}\n{}\n{}\n---APSIS_PART---\n{}\n---APSIS_PART---\n{}",
            o.kind.code(),
            o.span.line,
            o.span.col,
            o.desc.replace('\n', " "),
            o.kind.label(),
            o.vc,
            proof
        ));
    }
    let _ = std::fs::create_dir_all(dir);
    let _ = std::fs::write(fn_cache_path(dir, ca_hash, limits), buf);
}

/// Runs the full deductive verification over a checked module.
pub fn prove_module(module: &Module, opts: &ProveOptions) -> ProofReport {
    let ctx = ModCtx::new(module);
    let snap = crate::semdiff::fingerprint_module(module);
    let mut type_parts = String::new();
    for (k, fp) in &snap.items {
        if !k.starts_with("fn:") {
            type_parts.push_str(k);
            type_parts.push('=');
            type_parts.push_str(&fp.full_hash);
            type_parts.push(';');
        }
    }
    let type_digest = crate::sha256::hex_encode(&crate::sha256::sha256(type_parts.as_bytes()));
    let mod_profiles = extract_profile_names(&module.attrs);

    let fns = collect_fns(module);
    enum FnSlot<'a> {
        Cached {
            f: &'a FnDecl,
            ca_hash: String,
            callees: std::collections::BTreeSet<String>,
            obs: Vec<ObResult>,
            assumptions: Vec<String>,
        },
        Fresh {
            vcs: FnVcs,
            f: &'a FnDecl,
            ca_hash: String,
        },
    }
    let mut slots: Vec<FnSlot<'_>> = Vec::new();
    for (f, self_ty) in &fns {
        if let Some(only) = &opts.only {
            if &f.name != only {
                continue;
            }
        }
        if f.attrs
            .iter()
            .any(|a| a.name == "extern" || a.name == "trusted")
        {
            continue;
        }
        if let Some(focus) = &opts.focus {
            let base = f.name.split("__").next().unwrap_or(&f.name);
            if !focus.contains(&f.name) && !focus.contains(base) {
                continue;
            }
        }
        let ast_callees = vcgen::direct_user_callees(&ctx, f);
        let ca_hash = compute_fn_ca_hash(&f.name, &ast_callees, &snap, &type_digest);
        if let Some(dir) = &opts.cache_dir {
            if let Some((obs, assumptions)) = try_load_cached_fn_obs(dir, &ca_hash, &opts.limits) {
                slots.push(FnSlot::Cached {
                    f,
                    ca_hash,
                    callees: ast_callees,
                    obs,
                    assumptions,
                });
                continue;
            }
        }
        slots.push(FnSlot::Fresh {
            vcs: vcgen::generate(&ctx, f, self_ty.as_deref()),
            f,
            ca_hash,
        });
    }
    // Build jobs for non-cached functions.
    let mut jobs = Vec::new();
    for (fi, slot) in slots.iter().enumerate() {
        if let FnSlot::Fresh { vcs, .. } = slot {
            for (oi, ob) in vcs.obligations.iter().enumerate() {
                let mut formulas = ob.hyps.clone();
                formulas.push(ob.goal.not());
                jobs.push(Job {
                    fn_idx: fi,
                    ob_idx: oi,
                    vc: encode_vc(vcs, &ob.hyps, &ob.goal),
                    formulas,
                });
            }
        }
    }
    type JobMap = BTreeMap<(usize, usize), (Status, Option<String>, bool)>;
    let results: Mutex<JobMap> = Mutex::new(BTreeMap::new());
    let next = AtomicUsize::new(0);
    if !jobs.is_empty() {
        let threads = opts.threads.max(1).min(jobs.len().max(1));
        if threads <= 1 || cfg!(target_arch = "wasm32") {
            for job in &jobs {
                let FnSlot::Fresh { vcs, .. } = &slots[job.fn_idx] else {
                    continue;
                };
                let ob = &vcs.obligations[job.ob_idx];
                let r = solve_job(job, vcs, ob.approx, opts);
                if let Ok(mut g) = results.lock() {
                    g.insert((job.fn_idx, job.ob_idx), r);
                }
            }
        } else {
            std::thread::scope(|sc| {
                for _ in 0..threads {
                    let worker = || loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(job) = jobs.get(i) else { break };
                        let FnSlot::Fresh { vcs, .. } = &slots[job.fn_idx] else {
                            continue;
                        };
                        let ob = &vcs.obligations[job.ob_idx];
                        let r = solve_job(job, vcs, ob.approx, opts);
                        if let Ok(mut g) = results.lock() {
                            g.insert((job.fn_idx, job.ob_idx), r);
                        }
                    };
                    let _ = std::thread::Builder::new()
                        .stack_size(256 << 20)
                        .spawn_scoped(sc, worker);
                }
            });
        }
    }
    let results = results.into_inner().unwrap_or_default();
    let mut report = ProofReport {
        module_merkle_root: snap.root_hash.clone(),
        ..ProofReport::default()
    };
    for (fi, slot) in slots.into_iter().enumerate() {
        let (f, ca_hash, obs, unsupported, assumptions, callees) = match slot {
            FnSlot::Cached {
                f,
                ca_hash,
                callees,
                obs,
                assumptions,
            } => {
                report.cache_hits += obs.len();
                (f, ca_hash, obs, Vec::new(), assumptions, callees)
            }
            FnSlot::Fresh { vcs, f, ca_hash } => {
                let just = justifications(f);
                let mut obs = Vec::new();
                for (oi, ob) in vcs.obligations.iter().enumerate() {
                    let (mut status, proof, cached) = results.get(&(fi, oi)).cloned().unwrap_or((
                        Status::Unknown("not run".into()),
                        None,
                        false,
                    ));
                    if cached {
                        report.cache_hits += 1;
                    }
                    if !matches!(status, Status::Proved) {
                        if let Some((_, reason)) = just.iter().find(|(ks, _)| ks.contains(&ob.kind))
                        {
                            status = Status::Justified(reason.clone());
                        }
                    }
                    let vc = jobs
                        .iter()
                        .find(|j| j.fn_idx == fi && j.ob_idx == oi)
                        .map(|j| j.vc.clone())
                        .unwrap_or_default();
                    obs.push(ObResult {
                        kind: ob.kind,
                        span: ob.span,
                        desc: ob.desc.clone(),
                        status,
                        vc,
                        proof,
                        cached,
                    });
                }
                let mut assumptions = vcs.assumptions.clone();
                for (_, reason) in &just {
                    assumptions.push(format!(
                        "justified (reviewed) unproved checks: \"{reason}\""
                    ));
                }
                if let Some(dir) = &opts.cache_dir {
                    if vcs.unsupported.is_empty() {
                        save_cached_fn_obs(dir, &ca_hash, &opts.limits, &obs, &assumptions);
                    }
                }
                (f, ca_hash, obs, vcs.unsupported, assumptions, vcs.callees)
            }
        };
        let mut f_profs = mod_profiles.clone();
        f_profs.extend(extract_profile_names(&f.attrs));
        let active_profile = [
            "do178c_a",
            "do278a_al1",
            "ecss_cat_b",
            "nasa_class_a",
            "iso26262_d",
            "iec62304_c",
            "en50128_sil4",
            "iec61508_sil4",
            "enterprise_eft",
        ]
        .into_iter()
        .find(|p| f_profs.iter().any(|x| x == p))
        .map(str::to_string);
        let is_lemma = f.is_ghost || f.attrs.iter().any(|a| a.name == "lemma");
        let wcet_cycles = if is_lemma {
            0
        } else {
            crate::checker::estimate_stmts_wcet_cycles(&f.body)
        };
        report.fns.push(FnReport {
            name: f.name.clone(),
            span: f.span,
            obligations: obs,
            unsupported,
            assumptions,
            flow: flow::check_flow(f, &ctx.fns),
            must_verify: f
                .attrs
                .iter()
                .any(|a| a.name == "verified" || a.name == "idempotent"),
            is_lemma,
            profile: active_profile,
            wcet_cycles,
            ca_hash,
            callees: callees.into_iter().collect(),
        });
    }
    // Callee proof status becomes an explicit assumption of each caller.
    let status: BTreeMap<String, bool> = report
        .fns
        .iter()
        .map(|f| (f.name.clone(), f.fully_proved()))
        .collect();
    for f in &mut report.fns {
        for c in &f.callees {
            if c != &f.name && !status.contains_key(c) {
                let s = format!("uses library routine `{c}` (verified in its own module)");
                if !f.assumptions.contains(&s) {
                    f.assumptions.push(s);
                }
            }
            if c != &f.name && status.get(c) == Some(&false) {
                let s = format!("relies on the contract of `{c}`, which is not fully proved");
                if !f.assumptions.contains(&s) {
                    f.assumptions.push(s);
                }
            }
        }
    }
    report
}

fn solve_job(
    job: &Job,
    vcs: &FnVcs,
    approx: bool,
    opts: &ProveOptions,
) -> (Status, Option<String>, bool) {
    let key = cache_key(&job.vc, &opts.limits);
    if let Some(dir) = &opts.cache_dir {
        let path = dir.join(format!("{key}.proof"));
        if let Ok(proof) = std::fs::read_to_string(&path) {
            // Trust, but verify: cached proofs are always re-checked by the kernel.
            if kernel::check_certificate(&single_cert(&job.vc, &proof)).is_ok() {
                return (Status::Proved, Some(proof), true);
            }
        }
    }
    match solver::solve(&job.formulas, &vcs.prods, opts.limits) {
        Outcome::Unsat(node) => {
            let mut proof = String::new();
            solver::encode_node(&node, &mut proof);
            match kernel::check_certificate(&single_cert(&job.vc, &proof)) {
                Ok(_) => {
                    if let Some(dir) = &opts.cache_dir {
                        let _ = std::fs::create_dir_all(dir);
                        let _ = std::fs::write(dir.join(format!("{key}.proof")), &proof);
                    }
                    (Status::Proved, Some(proof), false)
                }
                Err(e) => (
                    Status::Unknown(format!("kernel rejected solver certificate: {e}")),
                    None,
                    false,
                ),
            }
        }
        Outcome::Sat(model) => {
            let mut m = Vec::new();
            for (name, v) in &vcs.cex_vars {
                if let Some(val) = model.get(v) {
                    m.push((name.clone(), *val));
                } else {
                    m.push((name.clone(), 0));
                }
            }
            (
                Status::Counterexample {
                    model: m,
                    definite: !approx,
                },
                None,
                false,
            )
        }
        Outcome::Unknown(r) => (Status::Unknown(r), None, false),
    }
}

// ---------------------------------------------------------------------------------------
// Reporting
// ---------------------------------------------------------------------------------------

fn json_esc(s: &str) -> String {
    let mut o = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o
}

impl ProofReport {
    pub fn totals(&self) -> (usize, usize, usize, usize, usize) {
        let (mut proved, mut cex, mut unknown, mut justified) = (0, 0, 0, 0);
        for f in &self.fns {
            for o in &f.obligations {
                match o.status {
                    Status::Proved => proved += 1,
                    Status::Counterexample { .. } => cex += 1,
                    Status::Unknown(_) => unknown += 1,
                    Status::Justified(_) => justified += 1,
                }
            }
        }
        (
            proved + cex + unknown + justified,
            proved,
            cex,
            unknown,
            justified,
        )
    }

    /// True when every analysed function is fully proved (all checks, all flow
    /// contracts, no unsupported constructs).
    pub fn all_proved(&self) -> bool {
        self.fns.iter().all(|f| f.fully_proved())
    }

    /// True when every `@verified` function is fully proved.
    pub fn verified_ok(&self) -> bool {
        self.fns
            .iter()
            .filter(|f| f.must_verify)
            .all(|f| f.fully_proved())
    }

    pub fn summary_table(&self) -> String {
        let cats = [
            "Run-time checks",
            "Assertions",
            "Functional contracts",
            "Termination",
        ];
        let mut rows: BTreeMap<&str, (usize, usize, usize, usize)> = BTreeMap::new();
        for f in &self.fns {
            for o in &f.obligations {
                let e = rows.entry(o.kind.category()).or_default();
                match o.status {
                    Status::Proved => e.0 += 1,
                    Status::Justified(_) => e.1 += 1,
                    Status::Counterexample { .. } => e.2 += 1,
                    Status::Unknown(_) => e.3 += 1,
                }
            }
        }
        let flow_total: usize = self.fns.iter().map(|f| f.flow.checked_outputs).sum();
        let flow_bad: usize = self.fns.iter().map(|f| f.flow.violations.len()).sum();
        let mut s = String::new();
        s.push_str(
            "  ┌──────────────────────┬────────┬────────┬───────────┬──────────┬─────────┐\n",
        );
        s.push_str(
            "  │ SPARK-class category │ Total  │ Proved │ Justified │ Refuted  │ Unknown │\n",
        );
        s.push_str(
            "  ├──────────────────────┼────────┼────────┼───────────┼──────────┼─────────┤\n",
        );
        s.push_str(&format!(
            "  │ {:<20} │ {:>6} │ {:>6} │ {:>9} │ {:>8} │ {:>7} │\n",
            "Data/info flow",
            flow_total,
            flow_total.saturating_sub(flow_bad),
            0,
            flow_bad,
            0
        ));
        let mut tot = (0, 0, 0, 0);
        for c in cats {
            let r = rows.get(c).copied().unwrap_or_default();
            tot.0 += r.0;
            tot.1 += r.1;
            tot.2 += r.2;
            tot.3 += r.3;
            s.push_str(&format!(
                "  │ {:<20} │ {:>6} │ {:>6} │ {:>9} │ {:>8} │ {:>7} │\n",
                c,
                r.0 + r.1 + r.2 + r.3,
                r.0,
                r.1,
                r.2,
                r.3
            ));
        }
        s.push_str(
            "  ├──────────────────────┼────────┼────────┼───────────┼──────────┼─────────┤\n",
        );
        s.push_str(&format!(
            "  │ {:<20} │ {:>6} │ {:>6} │ {:>9} │ {:>8} │ {:>7} │\n",
            "Total",
            tot.0 + tot.1 + tot.2 + tot.3 + flow_total,
            tot.0 + flow_total.saturating_sub(flow_bad),
            tot.1,
            tot.2 + flow_bad,
            tot.3
        ));
        s.push_str(
            "  └──────────────────────┴────────┴────────┴───────────┴──────────┴─────────┘\n",
        );
        s
    }

    /// Certification Traceability & Content-Addressed Proof Evidence Matrix
    /// (DO-178C DAL-A, DO-278A AL-1, ECSS Cat-B, NASA Class-A, EN 50128 SIL-4,
    /// IEC 62304 Class C, ISO 26262 ASIL-D, Enterprise EFT).
    pub fn compliance_matrix(&self) -> String {
        let mut s = String::new();
        s.push_str(&format!(
            "  Content-Addressed Module Merkle Root: {}\n",
            self.module_merkle_root
        ));
        s.push_str("  ┌──────────────────────────┬──────────────────┬──────────┬──────────┬───────────────────────────┬────────┐\n");
        s.push_str("  │ Function / Lemma         │ Standard Profile │ WCET cyc │ Obligations│ Content-Addressed Hash    │ Status │\n");
        s.push_str("  ├──────────────────────────┼──────────────────┼──────────┼──────────┼───────────────────────────┼────────┤\n");
        for f in &self.fns {
            let prof = match (&f.profile, f.is_lemma) {
                (Some(p), _) => p.as_str(),
                (None, true) => "ghost/@lemma",
                (None, false) => "standard",
            };
            let proved = f
                .obligations
                .iter()
                .filter(|o| matches!(o.status, Status::Proved | Status::Justified(_)))
                .count();
            let ob_str = format!("{proved}/{}", f.obligations.len());
            let st_str = if f.fully_proved() { "PASS" } else { "OPEN" };
            let disp_name = if f.name.len() > 24 {
                format!("{}…", &f.name[..23])
            } else {
                f.name.clone()
            };
            s.push_str(&format!(
                "  │ {:<24} │ {:<16} │ {:>8} │ {:>8} │ {:<25} │ {:<6} │\n",
                disp_name, prof, f.wcet_cycles, ob_str, f.ca_hash, st_str
            ));
        }
        s.push_str("  └──────────────────────────┴──────────────────┴──────────┴──────────┴───────────────────────────┴────────┘\n");
        s
    }

    /// Full `.apc` certificate for every obligation (proved ones carry a proof tree).
    pub fn certificate(&self, source_name: &str) -> String {
        let n: usize = self.fns.iter().map(|f| f.obligations.len()).sum();
        let mut s = format!(
            "# Apsis Proof Certificate (APC v1) for {source_name}\n# Check with: apsis prove --check-cert <file.apc>  or  apsis run selfhost/proof_kernel.apsis <file.apc>\n{} 1 {n}\n",
            kernel::MAGIC
        );
        let mut id = 0usize;
        for f in &self.fns {
            for o in &f.obligations {
                s.push_str(&format!(
                    "# {} :: {} at {}:{} :: {}\n",
                    f.name,
                    o.kind.label(),
                    o.span.line,
                    o.span.col,
                    o.desc.replace('\n', " ")
                ));
                match (&o.status, &o.proof) {
                    (Status::Proved, Some(p)) => s.push_str(&format!("{id} 1 {}\n{p}\n", o.vc)),
                    _ => s.push_str(&format!("{id} 0 {}\n", o.vc)),
                }
                id += 1;
            }
        }
        s
    }

    pub fn to_json(&self, file: &str) -> String {
        let (total, proved, cex, unknown, justified) = self.totals();
        let mut s = format!(
            "{{\"file\":\"{}\",\"sound\":true,\"merkle_root\":\"{}\",\"all_proved\":{},\"totals\":{{\"obligations\":{total},\"proved\":{proved},\"counterexamples\":{cex},\"unknown\":{unknown},\"justified\":{justified}}},\"functions\":[",
            json_esc(file),
            json_esc(&self.module_merkle_root),
            self.all_proved()
        );
        for (i, f) in self.fns.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let prof_json = match &f.profile {
                Some(p) => format!("\"{}\"", json_esc(p)),
                None => "null".to_string(),
            };
            s.push_str(&format!(
                "{{\"name\":\"{}\",\"line\":{},\"ca_hash\":\"{}\",\"profile\":{prof_json},\"is_lemma\":{},\"wcet_cycles\":{},\"fully_proved\":{},\"verified_attr\":{},\"obligations\":[",
                json_esc(&f.name),
                f.span.line,
                json_esc(&f.ca_hash),
                f.is_lemma,
                f.wcet_cycles,
                f.fully_proved(),
                f.must_verify
            ));
            for (j, o) in f.obligations.iter().enumerate() {
                if j > 0 {
                    s.push(',');
                }
                let (st, extra) = match &o.status {
                    Status::Proved => ("proved".to_string(), String::new()),
                    Status::Justified(r) => (
                        "justified".into(),
                        format!(",\"reason\":\"{}\"", json_esc(r)),
                    ),
                    Status::Unknown(r) => {
                        ("unknown".into(), format!(",\"reason\":\"{}\"", json_esc(r)))
                    }
                    Status::Counterexample { model, definite } => {
                        let m: Vec<String> = model
                            .iter()
                            .map(|(k, v)| format!("\"{}\":\"{}\"", json_esc(k), v))
                            .collect();
                        (
                            "counterexample".into(),
                            format!(",\"definite\":{definite},\"model\":{{{}}}", m.join(",")),
                        )
                    }
                };
                s.push_str(&format!(
                    "{{\"kind\":\"{}\",\"code\":\"{}\",\"line\":{},\"col\":{},\"desc\":\"{}\",\"status\":\"{st}\"{extra}}}",
                    o.kind.label(),
                    o.kind.code(),
                    o.span.line,
                    o.span.col,
                    json_esc(&o.desc)
                ));
            }
            s.push_str("],\"unsupported\":[");
            for (j, (sp, w)) in f.unsupported.iter().enumerate() {
                if j > 0 {
                    s.push(',');
                }
                s.push_str(&format!(
                    "{{\"line\":{},\"what\":\"{}\"}}",
                    sp.line,
                    json_esc(w)
                ));
            }
            s.push_str("],\"assumptions\":[");
            for (j, a) in f.assumptions.iter().enumerate() {
                if j > 0 {
                    s.push(',');
                }
                s.push_str(&format!("\"{}\"", json_esc(a)));
            }
            s.push_str("],\"flow_violations\":[");
            for (j, v) in f.flow.violations.iter().enumerate() {
                if j > 0 {
                    s.push(',');
                }
                s.push_str(&format!(
                    "{{\"output\":\"{}\",\"input\":\"{}\"}}",
                    json_esc(&v.output),
                    json_esc(&v.input)
                ));
            }
            s.push_str("]}");
        }
        s.push_str("]}");
        s
    }

    /// SARIF 2.1.0 for CI code-scanning integration.
    pub fn to_sarif(&self, file: &str) -> String {
        let mut results = Vec::new();
        for f in &self.fns {
            for o in &f.obligations {
                let (level, msg) = match &o.status {
                    Status::Proved | Status::Justified(_) => continue,
                    Status::Counterexample { model, definite } => {
                        let m: Vec<String> =
                            model.iter().map(|(k, v)| format!("{k} = {v}")).collect();
                        (
                            "error",
                            format!(
                                "{} {} in `{}`: {} ({}counterexample: {})",
                                o.kind.label(),
                                "might fail",
                                f.name,
                                o.desc,
                                if *definite { "" } else { "possible " },
                                m.join(", ")
                            ),
                        )
                    }
                    Status::Unknown(r) => (
                        "warning",
                        format!(
                            "{} not proved in `{}`: {} ({r})",
                            o.kind.label(),
                            f.name,
                            o.desc
                        ),
                    ),
                };
                results.push(format!(
                    "{{\"ruleId\":\"{}\",\"level\":\"{level}\",\"message\":{{\"text\":\"{}\"}},\"locations\":[{{\"physicalLocation\":{{\"artifactLocation\":{{\"uri\":\"{}\"}},\"region\":{{\"startLine\":{},\"startColumn\":{}}}}}}}]}}",
                    o.kind.code(),
                    json_esc(&msg),
                    json_esc(file),
                    o.span.line.max(1),
                    o.span.col.max(1)
                ));
            }
            for v in &f.flow.violations {
                results.push(format!(
                    "{{\"ruleId\":\"E0510\",\"level\":\"error\",\"message\":{{\"text\":\"information flow: `{}` of `{}` depends on undeclared input `{}`\"}},\"locations\":[{{\"physicalLocation\":{{\"artifactLocation\":{{\"uri\":\"{}\"}},\"region\":{{\"startLine\":{}}}}}}}]}}",
                    json_esc(&v.output),
                    json_esc(&f.name),
                    json_esc(&v.input),
                    json_esc(file),
                    v.span.line.max(1)
                ));
            }
            for (sp, w) in &f.unsupported {
                results.push(format!(
                    "{{\"ruleId\":\"E0525\",\"level\":\"note\",\"message\":{{\"text\":\"`{}` not fully analysed: {}\"}},\"locations\":[{{\"physicalLocation\":{{\"artifactLocation\":{{\"uri\":\"{}\"}},\"region\":{{\"startLine\":{}}}}}}}]}}",
                    json_esc(&f.name),
                    json_esc(w),
                    json_esc(file),
                    sp.line.max(1)
                ));
            }
        }
        format!(
            "{{\"$schema\":\"https://json.schemastore.org/sarif-2.1.0.json\",\"version\":\"2.1.0\",\"runs\":[{{\"tool\":{{\"driver\":{{\"name\":\"apsis prove\",\"informationUri\":\"https://apsislang.org\",\"version\":\"{}\"}}}},\"results\":[{}]}}]}}",
            env!("CARGO_PKG_VERSION"),
            results.join(",")
        )
    }
}

/// Names of the functions and methods declared directly in `source` (not imports).
pub fn local_fn_names(source: &str) -> std::collections::BTreeSet<String> {
    let mut out = std::collections::BTreeSet::new();
    if let Ok(m) = crate::parse_source(source) {
        for item in &m.items {
            match item {
                Item::FnDecl(f) => {
                    out.insert(f.name.clone());
                }
                Item::ImplDecl { methods, .. } => {
                    for f in methods {
                        out.insert(f.name.clone());
                    }
                }
                _ => {}
            }
        }
    }
    out
}

/// Re-generates VCs for `module` and checks they are identical to the obligations
/// recorded in `cert` (proof replay: the certificate still describes this source).
pub fn replay_matches(report: &ProofReport, cert: &str) -> Result<usize, String> {
    let fps = kernel::obligation_fingerprints(cert)?;
    let mine: Vec<String> = report
        .fns
        .iter()
        .flat_map(|f| f.obligations.iter())
        .map(|o| o.vc.split_whitespace().collect::<Vec<_>>().join(" "))
        .collect();
    if fps.len() != mine.len() {
        return Err(format!(
            "certificate has {} obligations but the source now generates {}",
            fps.len(),
            mine.len()
        ));
    }
    for (i, (a, b)) in fps.iter().zip(mine.iter()).enumerate() {
        if a != b {
            return Err(format!(
                "obligation #{i} differs from the certificate (source changed)"
            ));
        }
    }
    Ok(fps.len())
}

#[cfg(test)]
mod tests;
