//! `apsisd`: the always-on `@crystallize` distillation daemon.
//!
//! For every registered `@crystallize` function the daemon:
//!
//! 1. Collects verified `(x, y)` traces, either from clients (`TRACE`) or by running the function's
//!    verified slow path in the ApsisIR VM when a call misses the fast path.
//! 2. Distills a student kernel once `min_traces` traces exist. It fits on one half of the
//!    traces and calibrates a split-conformal radius `q̂` on the held-out half. Kernels whose
//!    `q̂` exceeds 15% of the output scale are refused.
//! 3. Publishes the kernel through an [`RcuCell`]. Fast-path lookups are wait-free and never
//!    block a concurrent re-distillation. Old kernels are reclaimed after a grace period.
//! 4. Shadow-verifies every `shadow_every`-th fast-path hit against the slow path and feeds the
//!    conformal p-value to an exchangeability martingale ([`DriftMonitor`]). When the martingale
//!    crosses `1/δ`, the kernel is demoted (hot-swapped to "none"), traces are reset, and the
//!    function re-learns on the new regime.
//!
//! Inputs outside the calibrated support always take the verified slow path (input-space OOD).
//! Telemetry is exported as Prometheus text and JSON.

use crate::drift::{ConformalCalibration, DriftMonitor, DriftState};
use crate::rcu::{RcuCell, RcuDomain, ReaderToken};
use apsis_ir::crystallize::{distill_traces, CrystallizeTable, DistilledKernel};
use apsis_ir::ir::IrType;
use apsis_ir::{lower_module, IrModule, Timeline, Val, Vm};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Daemon policy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrystalConfig {
    /// Conformal miscoverage level (`q̂` covers `1 - alpha` of held-out residuals).
    pub alpha: f64,
    /// Drift false-alarm budget (alarm when the martingale reaches `1/delta`).
    pub delta: f64,
    /// Refuse kernels whose `q̂` exceeds this fraction of `max |y|`.
    pub max_width_frac: f64,
    /// Shadow-verify one in this many fast-path hits (0 disables shadowing).
    pub shadow_every: u64,
    /// Most recent traces kept for (re-)distillation.
    pub window: usize,
}

impl Default for CrystalConfig {
    fn default() -> Self {
        Self {
            alpha: 0.1,
            delta: 0.01,
            max_width_frac: 0.15,
            shadow_every: 8,
            window: 4096,
        }
    }
}

/// A published kernel.
#[derive(Debug, Clone)]
pub struct KernelSnapshot {
    pub kernel: DistilledKernel,
    pub generation: u64,
    pub calibration: ConformalCalibration,
    pub traces_used: usize,
}

/// Result of a wait-free fast-path lookup.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Lookup {
    Hit {
        y: f64,
        lo: f64,
        hi: f64,
        generation: u64,
    },
    /// A kernel exists but `x` lies outside its calibrated support.
    OutOfSupport,
    /// No kernel published yet (or it was demoted).
    Cold,
}

const LAT_BUCKETS: usize = 16;

type FnRow = (String, FnStats, [u64; LAT_BUCKETS]);
type MetricDef = (&'static str, &'static str, fn(&FnStats) -> f64);

/// Counters of one function.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FnStats {
    pub hits: u64,
    pub out_of_support: u64,
    pub cold: u64,
    pub slow_calls: u64,
    pub traces: u64,
    pub shadow_checks: u64,
    pub shadow_covered: u64,
    pub promotions: u64,
    pub demotions: u64,
    pub refusals: u64,
    pub generation: u64,
    pub q_hat: f64,
    pub support: (f64, f64),
    pub drift: Option<DriftState>,
    pub rcu_swaps: u64,
}

/// Per-function state. Hold an `Arc<FnSlot>` to use the wait-free [`FnSlot::lookup`] directly.
pub struct FnSlot {
    pub name: String,
    pub min_traces: usize,
    cfg: CrystalConfig,
    cell: RcuCell<Option<KernelSnapshot>>,
    traces: Mutex<Vec<(f64, f64)>>,
    drift: Mutex<DriftMonitor>,
    generation: AtomicU64,
    live: AtomicBool,
    hits: AtomicU64,
    out_of_support: AtomicU64,
    cold: AtomicU64,
    slow_calls: AtomicU64,
    trace_count: AtomicU64,
    shadow_checks: AtomicU64,
    shadow_covered: AtomicU64,
    promotions: AtomicU64,
    demotions: AtomicU64,
    refusals: AtomicU64,
    latency: [AtomicU64; LAT_BUCKETS],
}

fn bucket_of(ns: u64) -> usize {
    (64 - ns.max(1).leading_zeros() as usize).min(LAT_BUCKETS - 1)
}

/// Fits on even-indexed traces, calibrates on odd-indexed ones.
pub fn distill_split(
    traces: &[(f64, f64)],
    alpha: f64,
    max_width_frac: f64,
) -> Result<(DistilledKernel, ConformalCalibration), String> {
    if traces.len() < 4 {
        return Err("need at least 4 traces".to_string());
    }
    let fit: Vec<(f64, f64)> = traces.iter().step_by(2).copied().collect();
    let cal: Vec<(f64, f64)> = traces.iter().skip(1).step_by(2).copied().collect();
    let mut kernel = distill_traces(&fit).ok_or("student fit rejected by the 15% guardrail")?;
    let calibration = ConformalCalibration::new(
        cal.iter()
            .map(|&(x, y)| (y - kernel.predict(x)).abs())
            .collect(),
    );
    let q = calibration.quantile(alpha);
    if !q.is_finite() {
        return Err(format!(
            "{} held-out traces cannot certify {:.1}% coverage",
            calibration.len(),
            100.0 * (1.0 - alpha)
        ));
    }
    let scale = traces.iter().map(|t| t.1.abs()).fold(1.0f64, f64::max);
    if q > max_width_frac * scale + 1e-9 {
        return Err(format!(
            "conformal radius {q:.4} exceeds {:.0}% of output scale {scale:.4}",
            max_width_frac * 100.0
        ));
    }
    let (lo, hi) = traces
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), t| {
            (l.min(t.0), h.max(t.0))
        });
    let margin = (hi - lo).abs() * 0.05;
    kernel.conformal_q_hat = q;
    kernel.conformal_min = lo - margin;
    kernel.conformal_max = hi + margin;
    Ok((kernel, calibration))
}

impl FnSlot {
    fn new(domain: &Arc<RcuDomain>, name: &str, min_traces: usize, cfg: CrystalConfig) -> Self {
        Self {
            name: name.to_string(),
            min_traces: min_traces.max(4),
            cfg,
            cell: RcuCell::new(domain, None),
            traces: Mutex::new(Vec::new()),
            drift: Mutex::new(DriftMonitor::new(cfg.delta)),
            generation: AtomicU64::new(0),
            live: AtomicBool::new(false),
            hits: AtomicU64::new(0),
            out_of_support: AtomicU64::new(0),
            cold: AtomicU64::new(0),
            slow_calls: AtomicU64::new(0),
            trace_count: AtomicU64::new(0),
            shadow_checks: AtomicU64::new(0),
            shadow_covered: AtomicU64::new(0),
            promotions: AtomicU64::new(0),
            demotions: AtomicU64::new(0),
            refusals: AtomicU64::new(0),
            latency: Default::default(),
        }
    }

    /// Wait-free fast-path lookup.
    pub fn lookup(&self, token: &mut ReaderToken, x: f64) -> Lookup {
        let t0 = Instant::now();
        let out = {
            let g = token.read(&self.cell);
            match g.as_ref() {
                None => Lookup::Cold,
                Some(s)
                    if x.is_finite()
                        && x >= s.kernel.conformal_min
                        && x <= s.kernel.conformal_max =>
                {
                    let y = s.kernel.predict(x);
                    let q = s.kernel.conformal_q_hat;
                    Lookup::Hit {
                        y,
                        lo: y - q,
                        hi: y + q,
                        generation: s.generation,
                    }
                }
                Some(_) => Lookup::OutOfSupport,
            }
        };
        let counter = match out {
            Lookup::Hit { .. } => &self.hits,
            Lookup::OutOfSupport => &self.out_of_support,
            Lookup::Cold => &self.cold,
        };
        counter.fetch_add(1, Ordering::Relaxed);
        if matches!(out, Lookup::Hit { .. }) {
            self.latency[bucket_of(t0.elapsed().as_nanos() as u64)].fetch_add(1, Ordering::Relaxed);
        }
        out
    }

    /// Records a verified trace; returns the new generation if a kernel was (re-)published.
    pub fn record_trace(&self, x: f64, y: f64) -> Result<Option<u64>, String> {
        if !x.is_finite() || !y.is_finite() {
            return Err("trace must be finite".to_string());
        }
        self.trace_count.fetch_add(1, Ordering::Relaxed);
        // The trace mutex also serializes publication, so at most one distillation runs at once.
        let mut t = self.traces.lock().map_err(|_| "trace lock poisoned")?;
        t.push((x, y));
        if t.len() > self.cfg.window {
            let excess = t.len() - self.cfg.window;
            t.drain(..excess);
        }
        let n = t.len();
        let retry_every = (self.min_traces / 4).max(1);
        if self.live.load(Ordering::Acquire)
            || n < self.min_traces
            || !(n - self.min_traces).is_multiple_of(retry_every)
        {
            return Ok(None);
        }
        match distill_split(&t, self.cfg.alpha, self.cfg.max_width_frac) {
            Ok((kernel, calibration)) => {
                let generation = self.generation.fetch_add(1, Ordering::AcqRel) + 1;
                if let Ok(mut d) = self.drift.lock() {
                    d.reset(&calibration);
                }
                self.cell.replace(Some(KernelSnapshot {
                    kernel,
                    generation,
                    calibration,
                    traces_used: n,
                }));
                self.live.store(true, Ordering::Release);
                self.promotions.fetch_add(1, Ordering::Relaxed);
                Ok(Some(generation))
            }
            Err(_) => {
                self.refusals.fetch_add(1, Ordering::Relaxed);
                Ok(None)
            }
        }
    }

    /// Whether a kernel is currently published.
    pub fn is_live(&self) -> bool {
        self.live.load(Ordering::Acquire)
    }

    /// Compares a fast-path answer with the verified result `y_true` for `x`.
    pub fn shadow(&self, token: &mut ReaderToken, x: f64, y_true: f64) -> Option<DriftState> {
        let (score, covered) = {
            let g = token.read(&self.cell);
            let s = g.as_ref()?;
            let score = (y_true - s.kernel.predict(x)).abs();
            (score, score <= s.kernel.conformal_q_hat)
        };
        self.shadow_checks.fetch_add(1, Ordering::Relaxed);
        self.shadow_covered
            .fetch_add(covered as u64, Ordering::Relaxed);
        let state = {
            let mut d = self.drift.lock().ok()?;
            d.observe_score(score, covered)
        };
        if state.alarm {
            self.demote();
        }
        Some(state)
    }

    /// Hot-swaps the kernel out (slow path for every call) and restarts trace collection.
    pub fn demote(&self) {
        if let Ok(mut t) = self.traces.lock() {
            t.clear();
            self.cell.replace(None);
            self.live.store(false, Ordering::Release);
        }
        self.demotions.fetch_add(1, Ordering::Relaxed);
    }

    pub fn stats(&self, token: &mut ReaderToken) -> FnStats {
        let (generation, q_hat, support) = {
            let g = token.read(&self.cell);
            match g.as_ref() {
                Some(s) => (
                    s.generation,
                    s.kernel.conformal_q_hat,
                    (s.kernel.conformal_min, s.kernel.conformal_max),
                ),
                None => (0, f64::NAN, (f64::NAN, f64::NAN)),
            }
        };
        let drift = self.drift.lock().ok().map(|d| d.state());
        FnStats {
            hits: self.hits.load(Ordering::Relaxed),
            out_of_support: self.out_of_support.load(Ordering::Relaxed),
            cold: self.cold.load(Ordering::Relaxed),
            slow_calls: self.slow_calls.load(Ordering::Relaxed),
            traces: self.trace_count.load(Ordering::Relaxed),
            shadow_checks: self.shadow_checks.load(Ordering::Relaxed),
            shadow_covered: self.shadow_covered.load(Ordering::Relaxed),
            promotions: self.promotions.load(Ordering::Relaxed),
            demotions: self.demotions.load(Ordering::Relaxed),
            refusals: self.refusals.load(Ordering::Relaxed),
            generation,
            q_hat,
            support,
            drift,
            rcu_swaps: self.cell.swaps(),
        }
    }

    fn latency_histogram(&self) -> [u64; LAT_BUCKETS] {
        let mut h = [0u64; LAT_BUCKETS];
        for (o, a) in h.iter_mut().zip(&self.latency) {
            *o = a.load(Ordering::Relaxed);
        }
        h
    }
}

/// Runs `@crystallize` functions' verified slow path in the ApsisIR VM.
#[derive(Default)]
pub struct Evaluator {
    modules: Vec<IrModule>,
    index: BTreeMap<String, usize>,
}

fn render_diags(diags: &[apsis_core::diag::Diagnostic]) -> String {
    diags
        .iter()
        .map(|d| format!("[{}] {} (line {})", d.kind, d.message, d.span.line))
        .collect::<Vec<_>>()
        .join("; ")
}

impl Evaluator {
    pub fn new() -> Self {
        Self::default()
    }

    fn add_module(&mut self, module: IrModule) -> Result<Vec<(String, usize)>, String> {
        if let Some(e) = module.lowering_errors.first() {
            return Err(format!("cannot execute module: {e}"));
        }
        let idx = self.modules.len();
        let found: Vec<(String, usize)> = module
            .functions
            .iter()
            .filter_map(|f| f.crystallize_min_traces.map(|n| (f.name.clone(), n)))
            .collect();
        for (name, _) in &found {
            self.index.insert(name.clone(), idx);
        }
        self.modules.push(module);
        Ok(found)
    }

    /// Type-checks and loads a file; returns its `@crystallize` functions and `min_traces`.
    pub fn load_file(&mut self, path: &Path) -> Result<Vec<(String, usize)>, String> {
        let (_, ast, _) = apsis_core::check_file(path)
            .map_err(|d| format!("{}: {}", path.display(), render_diags(&d)))?;
        self.add_module(lower_module(&ast))
    }

    /// Type-checks and loads source text.
    pub fn load_source(&mut self, src: &str) -> Result<Vec<(String, usize)>, String> {
        let (ast, _) = apsis_core::check_source(src).map_err(|d| render_diags(&d))?;
        self.add_module(lower_module(&ast))
    }

    pub fn has(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    /// Executes `name(x)` on a fresh VM with an empty crystallization table, so the result
    /// always comes from the verified slow path.
    pub fn eval(&self, name: &str, x: f64) -> Result<f64, String> {
        let m = &self.modules[*self
            .index
            .get(name)
            .ok_or_else(|| format!("`{name}` is not a loaded @crystallize function"))?];
        let f = m
            .find_fn(name)
            .ok_or_else(|| format!("`{name}` vanished"))?;
        let arg = match f.params.first().map(|p| p.1) {
            Some(IrType::I64) => Val::Int(x.round() as i64),
            _ => Val::Float(x),
        };
        let mut vm = Vm::new(m, Timeline::new_live());
        vm.crystal = CrystallizeTable::new();
        vm.call_fn(name, vec![arg]).map(|(v, _)| v.as_f64())
    }
}

/// How a call was served.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CallPath {
    Fast,
    SlowCold,
    SlowOutOfSupport,
}

impl CallPath {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Fast => "fast",
            Self::SlowCold => "slow-cold",
            Self::SlowOutOfSupport => "slow-ood",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CallOutcome {
    pub y: f64,
    pub path: CallPath,
    pub generation: u64,
    pub interval: Option<(f64, f64)>,
    pub promoted: Option<u64>,
    pub drift: Option<DriftState>,
}

/// The daemon state shared by all connections.
pub struct Daemon {
    domain: Arc<RcuDomain>,
    slots: RwLock<BTreeMap<String, Arc<FnSlot>>>,
    cfg: CrystalConfig,
    evaluator: Evaluator,
    started: Instant,
    calls: AtomicU64,
    shutdown: AtomicBool,
}

impl Daemon {
    pub fn new(cfg: CrystalConfig, evaluator: Evaluator) -> Arc<Self> {
        Arc::new(Self {
            domain: RcuDomain::new(512),
            slots: RwLock::new(BTreeMap::new()),
            cfg,
            evaluator,
            started: Instant::now(),
            calls: AtomicU64::new(0),
            shutdown: AtomicBool::new(false),
        })
    }

    /// Builds a daemon and registers every `@crystallize` function of the loaded files.
    pub fn with_files(cfg: CrystalConfig, files: &[PathBuf]) -> Result<Arc<Self>, String> {
        let mut ev = Evaluator::new();
        let mut found = Vec::new();
        for f in files {
            found.extend(ev.load_file(f)?);
        }
        let d = Self::new(cfg, ev);
        for (name, n) in found {
            d.register(&name, n);
        }
        Ok(d)
    }

    pub fn config(&self) -> CrystalConfig {
        self.cfg
    }

    /// A reader token for the calling thread.
    pub fn reader(&self) -> Option<ReaderToken> {
        self.domain.register()
    }

    pub fn register(&self, name: &str, min_traces: usize) -> Arc<FnSlot> {
        let mut map = self.slots.write().unwrap_or_else(|e| e.into_inner());
        Arc::clone(
            map.entry(name.to_string())
                .or_insert_with(|| Arc::new(FnSlot::new(&self.domain, name, min_traces, self.cfg))),
        )
    }

    pub fn slot(&self, name: &str) -> Option<Arc<FnSlot>> {
        self.slots
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(name)
            .cloned()
    }

    fn slot_or_err(&self, name: &str) -> Result<Arc<FnSlot>, String> {
        self.slot(name)
            .ok_or_else(|| format!("unknown function `{name}` (REGISTER it or --load its file)"))
    }

    pub fn function_names(&self) -> Vec<String> {
        self.slots
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .keys()
            .cloned()
            .collect()
    }

    /// Serves `name(x)`: fast path when in-distribution, otherwise the verified slow path.
    pub fn call(&self, token: &mut ReaderToken, name: &str, x: f64) -> Result<CallOutcome, String> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        let slot = self.slot_or_err(name)?;
        match slot.lookup(token, x) {
            Lookup::Hit {
                y,
                lo,
                hi,
                generation,
            } => {
                let hits = slot.hits.load(Ordering::Relaxed);
                let mut drift = None;
                if self.cfg.shadow_every > 0
                    && hits.is_multiple_of(self.cfg.shadow_every)
                    && self.evaluator.has(name)
                {
                    let truth = self.evaluator.eval(name, x)?;
                    drift = slot.shadow(token, x, truth);
                }
                Ok(CallOutcome {
                    y,
                    path: CallPath::Fast,
                    generation,
                    interval: Some((lo, hi)),
                    promoted: None,
                    drift,
                })
            }
            miss => {
                let path = if miss == Lookup::Cold {
                    CallPath::SlowCold
                } else {
                    CallPath::SlowOutOfSupport
                };
                let y = self.evaluator.eval(name, x)?;
                slot.slow_calls.fetch_add(1, Ordering::Relaxed);
                let promoted = slot.record_trace(x, y)?;
                Ok(CallOutcome {
                    y,
                    path,
                    generation: slot.generation.load(Ordering::Relaxed),
                    interval: None,
                    promoted,
                    drift: None,
                })
            }
        }
    }

    /// Prometheus text exposition (format 0.0.4).
    pub fn prometheus(&self, token: &mut ReaderToken) -> String {
        let mut s = String::new();
        let _ = writeln!(
            s,
            "# HELP apsisd_up apsisd is serving.\n# TYPE apsisd_up gauge\napsisd_up 1"
        );
        let _ = writeln!(
            s,
            "# TYPE apsisd_uptime_seconds gauge\napsisd_uptime_seconds {:.3}",
            self.started.elapsed().as_secs_f64()
        );
        let _ = writeln!(
            s,
            "# TYPE apsisd_calls_total counter\napsisd_calls_total {}",
            self.calls.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            s,
            "# TYPE apsisd_rcu_epoch gauge\napsisd_rcu_epoch {}",
            self.domain.epoch()
        );
        let slots: Vec<Arc<FnSlot>> = self
            .slots
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .cloned()
            .collect();
        let counters: [MetricDef; 10] = [
            ("apsisd_fast_path_hits_total", "counter", |f| f.hits as f64),
            ("apsisd_ood_fallbacks_total", "counter", |f| {
                f.out_of_support as f64
            }),
            ("apsisd_cold_misses_total", "counter", |f| f.cold as f64),
            ("apsisd_slow_calls_total", "counter", |f| {
                f.slow_calls as f64
            }),
            ("apsisd_traces_total", "counter", |f| f.traces as f64),
            ("apsisd_shadow_checks_total", "counter", |f| {
                f.shadow_checks as f64
            }),
            ("apsisd_promotions_total", "counter", |f| {
                f.promotions as f64
            }),
            ("apsisd_demotions_total", "counter", |f| f.demotions as f64),
            ("apsisd_kernel_generation", "gauge", |f| f.generation as f64),
            ("apsisd_rcu_swaps_total", "counter", |f| f.rcu_swaps as f64),
        ];
        let stats: Vec<FnRow> = slots
            .iter()
            .map(|sl| (sl.name.clone(), sl.stats(token), sl.latency_histogram()))
            .collect();
        for (metric, kind, get) in counters {
            let _ = writeln!(s, "# TYPE {metric} {kind}");
            for (name, st, _) in &stats {
                let _ = writeln!(s, "{metric}{{fn=\"{name}\"}} {}", get(st));
            }
        }
        let _ = writeln!(s, "# TYPE apsisd_conformal_q_hat gauge");
        let _ = writeln!(s, "# TYPE apsisd_shadow_coverage gauge");
        let _ = writeln!(s, "# TYPE apsisd_drift_log10_martingale gauge");
        let _ = writeln!(s, "# TYPE apsisd_drift_alarm gauge");
        for (name, st, _) in &stats {
            if st.q_hat.is_finite() {
                let _ = writeln!(s, "apsisd_conformal_q_hat{{fn=\"{name}\"}} {}", st.q_hat);
            }
            if let Some(d) = st.drift {
                let _ = writeln!(
                    s,
                    "apsisd_shadow_coverage{{fn=\"{name}\"}} {:.6}",
                    d.coverage
                );
                let _ = writeln!(
                    s,
                    "apsisd_drift_log10_martingale{{fn=\"{name}\"}} {:.6}",
                    d.log10_martingale
                );
                let _ = writeln!(s, "apsisd_drift_alarm{{fn=\"{name}\"}} {}", d.alarm as u8);
            }
        }
        let _ = writeln!(s, "# TYPE apsisd_fast_path_latency_seconds histogram");
        for (name, _, hist) in &stats {
            let mut cum = 0u64;
            for (b, &c) in hist.iter().enumerate() {
                cum += c;
                let le = (1u64 << b) as f64 * 1e-9;
                let _ = writeln!(
                    s,
                    "apsisd_fast_path_latency_seconds_bucket{{fn=\"{name}\",le=\"{le:e}\"}} {cum}"
                );
            }
            let _ = writeln!(
                s,
                "apsisd_fast_path_latency_seconds_bucket{{fn=\"{name}\",le=\"+Inf\"}} {cum}"
            );
            let _ = writeln!(
                s,
                "apsisd_fast_path_latency_seconds_count{{fn=\"{name}\"}} {cum}"
            );
        }
        s
    }

    /// One-line JSON status.
    pub fn stats_json(&self, token: &mut ReaderToken) -> String {
        let slots: Vec<Arc<FnSlot>> = self
            .slots
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .cloned()
            .collect();
        let num = |v: f64| {
            if v.is_finite() {
                format!("{v}")
            } else {
                "null".to_string()
            }
        };
        let fns: Vec<String> = slots
            .iter()
            .map(|sl| {
                let st = sl.stats(token);
                let drift = st
                    .drift
                    .map(|d| {
                        format!(
                            "{{\"observations\":{},\"coverage\":{},\"log10_martingale\":{},\"alarm\":{}}}",
                            d.observations,
                            num(d.coverage),
                            num(d.log10_martingale),
                            d.alarm
                        )
                    })
                    .unwrap_or_else(|| "null".to_string());
                format!(
                    "{{\"fn\":\"{}\",\"min_traces\":{},\"live\":{},\"generation\":{},\"q_hat\":{},\"support\":[{},{}],\"hits\":{},\"ood_fallbacks\":{},\"cold_misses\":{},\"slow_calls\":{},\"traces\":{},\"shadow_checks\":{},\"shadow_covered\":{},\"promotions\":{},\"demotions\":{},\"refusals\":{},\"rcu_swaps\":{},\"drift\":{}}}",
                    sl.name,
                    sl.min_traces,
                    sl.is_live(),
                    st.generation,
                    num(st.q_hat),
                    num(st.support.0),
                    num(st.support.1),
                    st.hits,
                    st.out_of_support,
                    st.cold,
                    st.slow_calls,
                    st.traces,
                    st.shadow_checks,
                    st.shadow_covered,
                    st.promotions,
                    st.demotions,
                    st.refusals,
                    st.rcu_swaps,
                    drift
                )
            })
            .collect();
        format!(
            "{{\"daemon\":\"apsisd\",\"version\":\"{VERSION}\",\"uptime_s\":{:.3},\"calls\":{},\"rcu_epoch\":{},\"alpha\":{},\"delta\":{},\"shadow_every\":{},\"functions\":[{}]}}",
            self.started.elapsed().as_secs_f64(),
            self.calls.load(Ordering::Relaxed),
            self.domain.epoch(),
            self.cfg.alpha,
            self.cfg.delta,
            self.cfg.shadow_every,
            fns.join(",")
        )
    }

    pub fn request_shutdown(&self) {
        self.shutdown.store(true, Ordering::SeqCst);
    }

    pub fn is_shutting_down(&self) -> bool {
        self.shutdown.load(Ordering::SeqCst)
    }

    /// Executes one protocol line and returns the reply (without trailing newline).
    pub fn handle_line(&self, token: &mut ReaderToken, line: &str) -> String {
        let parts: Vec<&str> = line.split_whitespace().collect();
        let Some(cmd) = parts.first() else {
            return "ERR empty command".to_string();
        };
        let num = |i: usize| -> Result<f64, String> {
            parts
                .get(i)
                .ok_or_else(|| format!("missing argument {i}"))?
                .parse::<f64>()
                .ok()
                .filter(|x| x.is_finite())
                .ok_or_else(|| format!("argument {i} must be a finite number"))
        };
        let res: Result<String, String> = match cmd.to_ascii_uppercase().as_str() {
            "PING" => Ok(format!("PONG apsisd {VERSION}")),
            "LIST" => Ok(format!("OK {}", self.function_names().join(" "))),
            "REGISTER" => parts
                .get(1)
                .ok_or_else(|| "usage: REGISTER <fn> [min_traces]".to_string())
                .map(|name| {
                    let n = parts.get(2).and_then(|v| v.parse().ok()).unwrap_or(64);
                    let s = self.register(name, n);
                    format!("OK {} min_traces={}", s.name, s.min_traces)
                }),
            "CALL" => (|| {
                let name = parts.get(1).ok_or("usage: CALL <fn> <x>")?;
                let o = self.call(token, name, num(2)?)?;
                let mut r = format!("OK {} path={} gen={}", o.y, o.path.name(), o.generation);
                if let Some((lo, hi)) = o.interval {
                    let _ = write!(r, " lo={lo} hi={hi}");
                }
                if let Some(g) = o.promoted {
                    let _ = write!(r, " promoted={g}");
                }
                if let Some(d) = o.drift {
                    let _ = write!(r, " log10M={:.3} alarm={}", d.log10_martingale, d.alarm);
                }
                Ok(r)
            })(),
            "QUERY" => (|| {
                let slot = self.slot_or_err(parts.get(1).ok_or("usage: QUERY <fn> <x>")?)?;
                Ok(match slot.lookup(token, num(2)?) {
                    Lookup::Hit {
                        y,
                        lo,
                        hi,
                        generation,
                    } => format!("HIT {y} lo={lo} hi={hi} gen={generation}"),
                    Lookup::OutOfSupport => "MISS ood".to_string(),
                    Lookup::Cold => "MISS cold".to_string(),
                })
            })(),
            "TRACE" => (|| {
                let slot = self.slot_or_err(parts.get(1).ok_or("usage: TRACE <fn> <x> <y>")?)?;
                let promoted = slot.record_trace(num(2)?, num(3)?)?;
                let st = slot.stats(token);
                Ok(match promoted {
                    Some(g) => format!("OK traces={} promoted={g}", st.traces),
                    None => format!("OK traces={} gen={}", st.traces, st.generation),
                })
            })(),
            "VERIFY" => (|| {
                let slot = self.slot_or_err(parts.get(1).ok_or("usage: VERIFY <fn> <x> <y>")?)?;
                match slot.shadow(token, num(2)?, num(3)?) {
                    Some(d) => Ok(format!(
                        "OK coverage={:.4} log10M={:.4} alarm={} observations={}",
                        d.coverage, d.log10_martingale, d.alarm, d.observations
                    )),
                    None => Err("no live kernel to verify against".to_string()),
                }
            })(),
            "DEMOTE" => self
                .slot_or_err(parts.get(1).copied().unwrap_or(""))
                .map(|s| {
                    s.demote();
                    "OK demoted".to_string()
                }),
            "STATS" => Ok(self.stats_json(token)),
            "METRICS" => Ok(format!("{}# EOF", self.prometheus(token))),
            "SHUTDOWN" => {
                self.request_shutdown();
                Ok("BYE".to_string())
            }
            other => Err(format!("unknown command `{other}`")),
        };
        res.unwrap_or_else(|e| format!("ERR {e}"))
    }
}

const MAX_COMMAND: u64 = 8192;
const CONTROL_TIMEOUT: Option<Duration> = Some(Duration::from_secs(30));

fn start_conn<S: Read + Write + Send + 'static>(daemon: &Arc<Daemon>, mut stream: S) {
    // Reserve a bounded reader slot before creating a worker.
    let Some(token) = daemon.reader() else {
        let _ = writeln!(stream, "ERR reader slots exhausted");
        return;
    };
    let d = Arc::clone(daemon);
    if let Err(e) = std::thread::Builder::new().spawn(move || serve_conn(&d, token, stream)) {
        eprintln!("apsisd: cannot start connection worker: {e}");
    }
}

fn serve_conn<S: Read + Write>(
    daemon: &Daemon,
    mut token: ReaderToken,
    stream: S,
) -> io::Result<()> {
    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    loop {
        line.clear();
        if reader.by_ref().take(MAX_COMMAND + 1).read_line(&mut line)? == 0 {
            return Ok(());
        }
        if line.len() as u64 > MAX_COMMAND || !line.ends_with('\n') {
            return writeln!(reader.get_mut(), "ERR expected newline within 8192 bytes");
        }
        let reply = daemon.handle_line(&mut token, line.trim());
        let w = reader.get_mut();
        writeln!(w, "{reply}")?;
        w.flush()?;
        if daemon.is_shutting_down() {
            return Ok(());
        }
    }
}

/// Serves the line protocol on a TCP listener until `SHUTDOWN`.
pub fn serve_tcp(daemon: Arc<Daemon>, listener: TcpListener) -> io::Result<()> {
    listener.set_nonblocking(true)?;
    while !daemon.is_shutting_down() {
        match listener.accept() {
            Ok((s, _)) => {
                s.set_nonblocking(false)?;
                s.set_read_timeout(CONTROL_TIMEOUT)?;
                s.set_write_timeout(CONTROL_TIMEOUT)?;
                start_conn(&daemon, s);
            }
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(20))
            }
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Serves the line protocol on a Unix domain socket until `SHUTDOWN`.
#[cfg(unix)]
pub fn serve_unix(daemon: Arc<Daemon>, path: &Path) -> io::Result<()> {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    use std::os::unix::net::UnixListener;
    // Existing paths (including live or stale sockets) belong to the operator.
    let listener = UnixListener::bind(path)?;
    let bound = std::fs::symlink_metadata(path)?;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))?;
    listener.set_nonblocking(true)?;
    while !daemon.is_shutting_down() {
        match listener.accept() {
            Ok((s, _)) => {
                s.set_nonblocking(false)?;
                s.set_read_timeout(CONTROL_TIMEOUT)?;
                s.set_write_timeout(CONTROL_TIMEOUT)?;
                start_conn(&daemon, s);
            }
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(20))
            }
            Err(e) => return Err(e),
        }
    }
    if let Ok(current) = std::fs::symlink_metadata(path) {
        if (current.dev(), current.ino()) == (bound.dev(), bound.ino()) {
            std::fs::remove_file(path)?;
        }
    }
    Ok(())
}

/// Minimal HTTP/1.1 endpoint: `GET /metrics` (Prometheus) and `GET /stats` (JSON).
pub fn serve_metrics(daemon: Arc<Daemon>, listener: TcpListener) -> io::Result<()> {
    listener.set_nonblocking(true)?;
    let Some(mut token) = daemon.reader() else {
        return Err(io::Error::other("reader slots exhausted"));
    };
    while !daemon.is_shutting_down() {
        let mut stream: TcpStream = match listener.accept() {
            Ok((s, _)) => s,
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(20));
                continue;
            }
            Err(e) => return Err(e),
        };
        stream.set_nonblocking(false)?;
        stream.set_read_timeout(Some(Duration::from_secs(2)))?;
        stream.set_write_timeout(Some(Duration::from_secs(2)))?;
        let mut first = String::new();
        let mut r = BufReader::new(&mut stream).take(16 * 1024);
        if r.read_line(&mut first).is_err() || !first.starts_with("GET ") {
            continue;
        }
        let mut h = String::new();
        while r.read_line(&mut h).is_ok_and(|n| n > 0) {
            if h == "\r\n" || h == "\n" {
                break;
            }
            h.clear();
        }
        if h != "\r\n" && h != "\n" {
            continue;
        }
        let path = first.split_whitespace().nth(1).unwrap_or("/");
        let (status, ctype, body) = match path {
            "/metrics" => (
                "200 OK",
                "text/plain; version=0.0.4",
                daemon.prometheus(&mut token),
            ),
            "/stats" => ("200 OK", "application/json", daemon.stats_json(&mut token)),
            _ => (
                "404 Not Found",
                "text/plain",
                "try /metrics or /stats\n".to_string(),
            ),
        };
        let _ = write!(
            stream,
            "HTTP/1.1 {status}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
    }
    Ok(())
}

/// Demo workload used by `apsisd demo` and the tests: a cubic thrust map distilled into a
/// quadratic student, then a covariate shift that concentrates calls where the student is worst.
pub const DEMO_SOURCE: &str = r#"
@crystallize(min_traces: 64)
fn thrust_map(x: f64) -> f64 {
    return 0.02 * x * x * x - 0.3 * x * x + 2.0 * x + 1.0
}
"#;

/// Result of [`run_demo`].
#[derive(Debug, Clone)]
pub struct DemoReport {
    pub log: Vec<String>,
    pub promotions: u64,
    pub demotions: u64,
    pub fast_hits: u64,
    pub shadow_coverage: f64,
    pub alarm_after_shift: Option<u64>,
}

/// Runs the self-contained crystallize → hot-swap → drift → re-distill cycle.
pub fn run_demo() -> Result<DemoReport, String> {
    let mut ev = Evaluator::new();
    ev.load_source(DEMO_SOURCE)?;
    let daemon = Daemon::new(
        CrystalConfig {
            shadow_every: 2,
            ..Default::default()
        },
        ev,
    );
    daemon.register("thrust_map", 64);
    let mut tok = daemon.reader().ok_or("no reader slot")?;
    let mut log = Vec::new();
    let mut seed = 0x5EED_u64;
    let mut rnd = || {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    // Phase 1: uniform operating range [0, 10].
    for i in 0..400 {
        let o = daemon.call(&mut tok, "thrust_map", 10.0 * rnd())?;
        if let Some(g) = o.promoted {
            log.push(format!(
                "call {i}: distilled generation {g} and hot-swapped it in via RCU"
            ));
        }
    }
    let st = daemon.slot("thrust_map").ok_or("slot")?.stats(&mut tok);
    log.push(format!(
        "uniform regime: {} fast hits, {} slow calls, q_hat={:.4}, shadow coverage={:.3}",
        st.hits,
        st.slow_calls,
        st.q_hat,
        st.drift.map(|d| d.coverage).unwrap_or(1.0)
    ));
    let coverage = st.drift.map(|d| d.coverage).unwrap_or(1.0);
    // Phase 2: covariate shift to the high-thrust corner where the quadratic student is worst.
    let mut alarm_at = None;
    for i in 0..600u64 {
        let o = daemon.call(&mut tok, "thrust_map", 9.3 + 0.7 * rnd())?;
        if alarm_at.is_none() && o.drift.is_some_and(|d| d.alarm) {
            alarm_at = Some(i);
            log.push(format!(
                "shift call {i}: conformal martingale crossed 1/delta; kernel demoted"
            ));
        }
        if let Some(g) = o.promoted {
            log.push(format!(
                "shift call {i}: re-distilled generation {g} on the new regime"
            ));
        }
    }
    let st = daemon.slot("thrust_map").ok_or("slot")?.stats(&mut tok);
    log.push(format!(
        "after shift: generation {}, q_hat={:.5}, {} promotions, {} demotions, {} RCU swaps",
        st.generation, st.q_hat, st.promotions, st.demotions, st.rcu_swaps
    ));
    Ok(DemoReport {
        log,
        promotions: st.promotions,
        demotions: st.demotions,
        fast_hits: st.hits,
        shadow_coverage: coverage,
        alarm_after_shift: alarm_at,
    })
}

fn usage() -> &'static str {
    "apsisd — always-on @crystallize distillation daemon (lock-free RCU hot-swap + conformal drift telemetry)\n\
     \n\
     USAGE:\n\
     \x20 apsisd serve [--load <file.apsis>]... [--socket <path>] [--tcp <loopback:port>] [--metrics <addr>]\n\
     \x20              [--alpha A] [--delta D] [--shadow-every N]\n\
     \x20 apsisd ctl [--socket <path> | --tcp <addr>] <COMMAND...>   e.g. `apsisd ctl STATS`\n\
     \x20 apsisd demo                                              Run the crystallize → drift → re-distill cycle\n\
     \n\
     PROTOCOL (one line per request): PING | LIST | REGISTER f [min] | CALL f x | QUERY f x |\n\
     \x20 TRACE f x y | VERIFY f x y | DEMOTE f | STATS | METRICS | SHUTDOWN"
}

#[cfg(unix)]
fn default_socket() -> PathBuf {
    std::env::var_os("XDG_RUNTIME_DIR")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .unwrap_or_else(std::env::temp_dir)
        .join("apsisd.sock")
}

fn bind_control(addr: &str) -> io::Result<TcpListener> {
    use std::net::ToSocketAddrs;
    let local: Vec<_> = addr
        .to_socket_addrs()?
        .filter(|a| a.ip().is_loopback())
        .collect();
    if local.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "unauthenticated control requires a loopback address",
        ));
    }
    TcpListener::bind(local.as_slice())
}

/// Entry point shared by the `apsisd` binary and `apsis daemon`.
pub fn run_cli(args: &[String]) -> i32 {
    match args.first().map(String::as_str) {
        None | Some("-h" | "--help" | "help") => {
            println!("{}", usage());
            0
        }
        Some("demo") => match run_demo() {
            Ok(r) => {
                for l in &r.log {
                    println!("  {l}");
                }
                0
            }
            Err(e) => {
                eprintln!("apsisd demo failed: {e}");
                1
            }
        },
        Some("ctl") => ctl(&args[1..]),
        Some("serve") => serve_cli(&args[1..]),
        Some(other) => {
            eprintln!("error: unknown apsisd command `{other}`\n\n{}", usage());
            2
        }
    }
}

fn ctl(args: &[String]) -> i32 {
    let mut socket = None;
    let mut tcp = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--socket" if i + 1 < args.len() => {
                socket = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--tcp" if i + 1 < args.len() => {
                tcp = Some(args[i + 1].clone());
                i += 2;
            }
            _ => break,
        }
    }
    let line = args[i..].join(" ");
    if line.is_empty() {
        eprintln!("usage: apsisd ctl [--socket <path> | --tcp <addr>] <COMMAND...>");
        return 2;
    }
    let result = (|| -> io::Result<String> {
        fn roundtrip<S: Read + Write>(mut s: S, line: &str) -> io::Result<String> {
            writeln!(s, "{line}")?;
            s.flush()?;
            let mut out = String::new();
            let mut r = BufReader::new(s);
            if line.trim().eq_ignore_ascii_case("METRICS") {
                let mut l = String::new();
                while r.read_line(&mut l)? > 0 {
                    if l.trim() == "# EOF" {
                        break;
                    }
                    out.push_str(&l);
                    l.clear();
                }
            } else {
                r.read_line(&mut out)?;
            }
            Ok(out.trim_end().to_string())
        }
        if let Some(addr) = &tcp {
            return roundtrip(TcpStream::connect(addr)?, &line);
        }
        #[cfg(unix)]
        {
            let p = socket.clone().unwrap_or_else(default_socket);
            roundtrip(std::os::unix::net::UnixStream::connect(p)?, &line)
        }
        #[cfg(not(unix))]
        {
            let _ = &socket;
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "use --tcp on this platform",
            ))
        }
    })();
    match result {
        Ok(reply) => {
            println!("{reply}");
            i32::from(reply.starts_with("ERR"))
        }
        Err(e) => {
            eprintln!("apsisd ctl: {e}");
            1
        }
    }
}

fn serve_cli(args: &[String]) -> i32 {
    let mut cfg = CrystalConfig::default();
    let mut files = Vec::new();
    let mut socket = None;
    let mut tcp = None;
    let mut metrics = None;
    let mut i = 0;
    while i < args.len() {
        let val = args.get(i + 1).cloned();
        let parsed: Result<(), String> = match (args[i].as_str(), val) {
            ("--load", Some(v)) => {
                files.push(PathBuf::from(v));
                Ok(())
            }
            ("--socket", Some(v)) => {
                socket = Some(PathBuf::from(v));
                Ok(())
            }
            ("--tcp", Some(v)) => {
                tcp = Some(v);
                Ok(())
            }
            ("--metrics", Some(v)) => {
                metrics = Some(v);
                Ok(())
            }
            ("--alpha", Some(v)) => v
                .parse()
                .map(|x| cfg.alpha = x)
                .map_err(|_| "bad --alpha".into()),
            ("--delta", Some(v)) => v
                .parse()
                .map(|x| cfg.delta = x)
                .map_err(|_| "bad --delta".into()),
            ("--shadow-every", Some(v)) => v
                .parse()
                .map(|x| cfg.shadow_every = x)
                .map_err(|_| "bad --shadow-every".into()),
            (flag, _) => Err(format!("unknown or incomplete flag `{flag}`")),
        };
        if let Err(e) = parsed {
            eprintln!("apsisd: {e}\n\n{}", usage());
            return 2;
        }
        i += 2;
    }
    let daemon = match Daemon::with_files(cfg, &files) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("apsisd: {e}");
            return 1;
        }
    };
    let fns = daemon.function_names();
    eprintln!(
        "apsisd {VERSION}: {} @crystallize function(s) [{}], alpha={}, delta={}, shadow 1/{}",
        fns.len(),
        fns.join(", "),
        cfg.alpha,
        cfg.delta,
        cfg.shadow_every
    );
    let mut handles = Vec::new();
    if let Some(addr) = metrics {
        match TcpListener::bind(&addr) {
            Ok(l) => {
                eprintln!("apsisd: Prometheus metrics on http://{addr}/metrics");
                let d = Arc::clone(&daemon);
                handles.push(std::thread::spawn(move || serve_metrics(d, l)));
            }
            Err(e) => {
                eprintln!("apsisd: cannot bind metrics {addr}: {e}");
                return 1;
            }
        }
    }
    if let Some(addr) = tcp {
        match bind_control(&addr) {
            Ok(l) => {
                eprintln!("apsisd: line protocol on tcp://{addr}");
                let d = Arc::clone(&daemon);
                handles.push(std::thread::spawn(move || serve_tcp(d, l)));
            }
            Err(e) => {
                eprintln!("apsisd: cannot bind {addr}: {e}");
                return 1;
            }
        }
    }
    #[cfg(unix)]
    {
        let path = socket.unwrap_or_else(default_socket);
        eprintln!("apsisd: line protocol on unix://{}", path.display());
        if let Err(e) = serve_unix(Arc::clone(&daemon), &path) {
            eprintln!("apsisd: {}: {e}", path.display());
            return 1;
        }
    }
    #[cfg(not(unix))]
    {
        let _ = socket;
        while !daemon.is_shutting_down() {
            std::thread::sleep(Duration::from_millis(50));
        }
    }
    daemon.request_shutdown();
    for h in handles {
        let _ = h.join();
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn control_rejects_nonlocal_binds_and_incomplete_commands() {
        for addr in ["0.0.0.0:0", "[::]:0"] {
            assert_eq!(
                bind_control(addr).unwrap_err().kind(),
                io::ErrorKind::InvalidInput
            );
        }
        let daemon = Daemon::new(CrystalConfig::default(), Evaluator::new());
        for line in [
            "SHUTDOWN".to_string(),
            format!("SHUTDOWN{}\n", " ".repeat(MAX_COMMAND as usize)),
        ] {
            let mut stream = io::Cursor::new(line.into_bytes());
            serve_conn(&daemon, daemon.reader().unwrap(), &mut stream).unwrap();
            assert!(!daemon.is_shutting_down());
        }
    }

    #[cfg(unix)]
    #[test]
    fn control_preserves_existing_paths() {
        let path = std::env::temp_dir().join(format!("apsisd-existing-{}", std::process::id()));
        std::fs::File::create_new(&path)
            .unwrap()
            .write_all(b"keep")
            .unwrap();
        let d = Daemon::new(CrystalConfig::default(), Evaluator::new());
        d.request_shutdown();
        assert!(serve_unix(d, &path).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), b"keep");
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn demo_promotes_shadows_detects_drift_and_redistills() {
        let r = run_demo().unwrap();
        assert!(r.fast_hits > 100, "{:?}", r.log);
        assert!(r.shadow_coverage >= 0.8, "{:?}", r.log);
        assert!(r.alarm_after_shift.is_some(), "{:?}", r.log);
        assert!(r.demotions >= 1 && r.promotions >= 2, "{:?}", r.log);
    }

    #[test]
    fn split_conformal_refuses_unfit_and_under_calibrated_kernels() {
        let lin: Vec<(f64, f64)> = (0..40).map(|i| (i as f64, 3.0 * i as f64 + 2.0)).collect();
        let (k, cal) = distill_split(&lin, 0.1, 0.15).unwrap();
        assert!((k.slope - 3.0).abs() < 1e-9 && k.conformal_q_hat < 1e-6);
        assert_eq!(cal.len(), 20);
        assert!(
            distill_split(&lin[..8], 0.1, 0.15).is_err(),
            "4 held-out traces cannot certify 90%"
        );
        let noisy: Vec<(f64, f64)> = (0..40)
            .map(|i| (i as f64, if i % 2 == 0 { 100.0 } else { -100.0 }))
            .collect();
        assert!(distill_split(&noisy, 0.1, 0.15).is_err());
    }

    #[test]
    fn protocol_round_trip_and_prometheus_export() {
        let d = Daemon::new(CrystalConfig::default(), Evaluator::new());
        let mut tok = d.reader().unwrap();
        assert!(d.handle_line(&mut tok, "PING").starts_with("PONG"));
        assert_eq!(
            d.handle_line(&mut tok, "REGISTER lift 16"),
            "OK lift min_traces=16"
        );
        assert_eq!(d.handle_line(&mut tok, "QUERY lift 1"), "MISS cold");
        let mut promoted = false;
        for i in 0..32 {
            let x = i as f64 * 0.5;
            let r = d.handle_line(&mut tok, &format!("TRACE lift {x} {}", 2.0 * x + 1.0));
            promoted |= r.contains("promoted=1");
        }
        assert!(promoted);
        let hit = d.handle_line(&mut tok, "QUERY lift 4");
        assert!(hit.starts_with("HIT 9"), "{hit}");
        assert_eq!(d.handle_line(&mut tok, "QUERY lift 1000"), "MISS ood");
        assert!(d
            .handle_line(&mut tok, "VERIFY lift 4 9")
            .contains("alarm=false"));
        assert!(d.handle_line(&mut tok, "CALL lift 2").contains("path=fast"));
        assert!(
            d.handle_line(&mut tok, "CALL lift 1000").starts_with("ERR"),
            "OOD needs an evaluator"
        );
        let json = d.handle_line(&mut tok, "STATS");
        assert!(
            json.contains("\"fn\":\"lift\"") && json.contains("\"live\":true"),
            "{json}"
        );
        let prom = d.prometheus(&mut tok);
        assert!(
            prom.contains("apsisd_fast_path_hits_total{fn=\"lift\"} 2"),
            "{prom}"
        );
        assert!(
            prom.contains("apsisd_ood_fallbacks_total{fn=\"lift\"} 2"),
            "{prom}"
        );
        assert!(prom.contains("apsisd_fast_path_latency_seconds_bucket{fn=\"lift\",le=\"+Inf\"} 2"));
        assert!(d.handle_line(&mut tok, "BOGUS").starts_with("ERR"));
        assert_eq!(d.handle_line(&mut tok, "SHUTDOWN"), "BYE");
        assert!(d.is_shutting_down());
    }

    #[test]
    fn evaluator_runs_example_02_style_crystallize_functions_from_files() {
        let path = PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../examples/02_epistemic_triage.apsis"
        ));
        let mut ev = Evaluator::new();
        let found = ev.load_file(&path).unwrap();
        assert!(found
            .iter()
            .any(|(n, m)| n == "handle_telemetry_alert" && *m == 10_000));
    }

    #[cfg(unix)]
    #[test]
    fn unix_socket_server_answers_ctl_requests() {
        let mut ev = Evaluator::new();
        ev.load_source(DEMO_SOURCE).unwrap();
        let d = Daemon::new(CrystalConfig::default(), ev);
        d.register("thrust_map", 64);
        let path = std::env::temp_dir().join(format!("apsisd-test-{}.sock", std::process::id()));
        let server = {
            let d = Arc::clone(&d);
            let p = path.clone();
            std::thread::spawn(move || serve_unix(d, &p))
        };
        let t0 = Instant::now();
        let stream = loop {
            match std::os::unix::net::UnixStream::connect(&path) {
                Ok(s) => break s,
                Err(e) if e.kind() == io::ErrorKind::PermissionDenied => {
                    eprintln!("skipping Unix socket test: connect not permitted here ({e})");
                    d.request_shutdown();
                    let _ = server.join();
                    return;
                }
                Err(_) if t0.elapsed() < Duration::from_secs(5) => {
                    std::thread::sleep(Duration::from_millis(10))
                }
                Err(e) => panic!("connect: {e}"),
            }
        };
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(
            std::fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o600
        );
        let mut w = stream.try_clone().unwrap();
        let mut r = BufReader::new(stream);
        let mut ask = |q: &str| {
            writeln!(w, "{q}").unwrap();
            let mut l = String::new();
            r.read_line(&mut l).unwrap();
            l.trim().to_string()
        };
        let first = ask("CALL thrust_map 2");
        assert!(
            first.starts_with("OK ") && first.contains("path=slow-cold"),
            "{first}"
        );
        let y: f64 = first.split_whitespace().nth(1).unwrap().parse().unwrap();
        assert!((y - (0.16 - 1.2 + 4.0 + 1.0)).abs() < 1e-9);
        assert_eq!(ask("SHUTDOWN"), "BYE");
        server.join().unwrap().unwrap();
    }
}
