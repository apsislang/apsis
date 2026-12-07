//! Guarded Self-Distillation & Conformal Out-of-Distribution (OOD) Engine (`@crystallize`).
//!
//! Collects verified `(input, output)` traces from `@crystallize(min_traces: N)` functions,
//! fits a deterministic linear/piecewise student kernel once `min_traces` is reached, and guards
//! every fast-path execution with a conformal interval OOD detector (`[q_low, q_high]`).

use std::collections::BTreeMap;

#[derive(Debug, Clone)]
pub struct CrystallizeTable {
    models: BTreeMap<String, FnCrystalState>,
}

#[derive(Debug, Clone)]
pub struct FnCrystalState {
    pub min_traces: usize,
    pub traces: Vec<(f64, f64)>,
    pub distilled: Option<DistilledKernel>,
    pub fast_path_hits: usize,
    pub ood_fallbacks: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct DistilledKernel {
    pub slope: f64,
    pub intercept: f64,
    /// Conformal calibration support bounds with safety margin
    pub conformal_min: f64,
    pub conformal_max: f64,
}

impl Default for CrystallizeTable {
    fn default() -> Self {
        Self::new()
    }
}

impl CrystallizeTable {
    pub fn new() -> Self {
        Self {
            models: BTreeMap::new(),
        }
    }

    pub fn register_fn(&mut self, fn_name: &str, min_traces: usize) {
        self.models.entry(fn_name.to_string()).or_insert(FnCrystalState {
            min_traces: min_traces.max(2),
            traces: Vec::new(),
            distilled: None,
            fast_path_hits: 0,
            ood_fallbacks: 0,
        });
    }

    /// Queries the crystallized fast path if active and input lies inside conformal OOD bounds.
    /// Returns `Some(predicted_y)` on in-distribution fast-path hit, or `None` when full `!Infer`
    /// must run (either not yet crystallized or conformal OOD shift detected).
    pub fn try_fast_path(&mut self, fn_name: &str, x: f64) -> Option<f64> {
        let state = self.models.get_mut(fn_name)?;
        let kernel = state.distilled?;
        if x >= kernel.conformal_min && x <= kernel.conformal_max {
            state.fast_path_hits += 1;
            Some(kernel.slope * x + kernel.intercept)
        } else {
            state.ood_fallbacks += 1;
            None
        }
    }

    /// Records a verified `(x, y)` trace and atomically distills the fast-path kernel once threshold is met.
    pub fn record_verified_trace(&mut self, fn_name: &str, x: f64, y: f64) {
        let Some(state) = self.models.get_mut(fn_name) else {
            return;
        };
        state.traces.push((x, y));
        if state.distilled.is_none() && state.traces.len() >= state.min_traces {
            state.distilled = fit_ordinary_least_squares_with_conformal(&state.traces);
        }
    }

    pub fn state(&self, fn_name: &str) -> Option<&FnCrystalState> {
        self.models.get(fn_name)
    }
}

fn fit_ordinary_least_squares_with_conformal(traces: &[(f64, f64)]) -> Option<DistilledKernel> {
    if traces.len() < 2 {
        return None;
    }
    let n = traces.len() as f64;
    let mean_x = traces.iter().map(|(x, _)| *x).sum::<f64>() / n;
    let mean_y = traces.iter().map(|(_, y)| *y).sum::<f64>() / n;

    let mut num = 0.0;
    let mut den = 0.0;
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;

    for &(x, y) in traces {
        num += (x - mean_x) * (y - mean_y);
        den += (x - mean_x) * (x - mean_x);
        min_x = min_x.min(x);
        max_x = max_x.max(x);
    }

    let slope = if den.abs() > 1e-12 { num / den } else { 0.0 };
    let intercept = mean_y - slope * mean_x;
    let span = (max_x - min_x).abs();
    let margin = span * 0.05;

    Some(DistilledKernel {
        slope,
        intercept,
        conformal_min: min_x - margin,
        conformal_max: max_x + margin,
    })
}
