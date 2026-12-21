//! Guarded Self-Distillation & Split-Conformal Out-of-Distribution (OOD) Engine (`@crystallize`).
//!
//! Collects verified `(input, output)` traces from `@crystallize(min_traces: N)` functions,
//! fits both linear and quadratic ridge-regularized student kernels once `min_traces` is reached,
//! computes finite-sample split-conformal nonconformity quantiles (`q_hat`), refuses to activate
//! poorly-fitting models, and guards every fast-path execution with conformal support bounds.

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
    /// Polynomial coefficients: `c2 * x^2 + c1 * x + c0` (`c2 == 0.0` for linear fit)
    pub c2: f64,
    pub slope: f64,
    pub intercept: f64,
    /// Finite-sample conformal residual quantile `q_hat` (95% coverage bound `|y - y_hat| <= q_hat`)
    pub conformal_q_hat: f64,
    /// Conformal calibration support bounds with safety margin
    pub conformal_min: f64,
    pub conformal_max: f64,
}

impl DistilledKernel {
    pub fn predict(&self, x: f64) -> f64 {
        self.c2 * x * x + self.slope * x + self.intercept
    }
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
        self.models
            .entry(fn_name.to_string())
            .or_insert(FnCrystalState {
                min_traces: min_traces.max(2),
                traces: Vec::new(),
                distilled: None,
                fast_path_hits: 0,
                ood_fallbacks: 0,
            });
    }

    /// Queries the crystallized fast path if active and input lies inside conformal OOD bounds.
    pub fn try_fast_path(&mut self, fn_name: &str, x: f64) -> Option<f64> {
        self.try_fast_path_with_interval(fn_name, x)
            .map(|(y_hat, _, _)| y_hat)
    }

    /// Queries the crystallized fast path and returns `(y_hat, y_hat - q_hat, y_hat + q_hat)`.
    pub fn try_fast_path_with_interval(
        &mut self,
        fn_name: &str,
        x: f64,
    ) -> Option<(f64, f64, f64)> {
        let state = self.models.get_mut(fn_name)?;
        let kernel = state.distilled?;
        if x.is_finite() && x >= kernel.conformal_min && x <= kernel.conformal_max {
            state.fast_path_hits += 1;
            let y_hat = kernel.predict(x);
            Some((
                y_hat,
                y_hat - kernel.conformal_q_hat,
                y_hat + kernel.conformal_q_hat,
            ))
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
        if !x.is_finite() || !y.is_finite() {
            return;
        }
        state.traces.push((x, y));
        if state.distilled.is_none() && state.traces.len() >= state.min_traces {
            state.distilled = fit_best_polynomial_with_conformal(&state.traces);
        }
    }

    pub fn state(&self, fn_name: &str) -> Option<&FnCrystalState> {
        self.models.get(fn_name)
    }
}

/// Distills a student kernel from verified `(x, y)` traces (linear or ridge-quadratic, whichever
/// has the tighter conformal residual), or returns `None` when the fit fails the 15% guardrail.
///
/// This is the same fitter the in-VM `@crystallize` table uses; `apsisd` calls it on the
/// fit half of a split-conformal partition and recalibrates `conformal_q_hat` on held-out traces.
pub fn distill_traces(traces: &[(f64, f64)]) -> Option<DistilledKernel> {
    fit_best_polynomial_with_conformal(traces)
}

fn fit_best_polynomial_with_conformal(traces: &[(f64, f64)]) -> Option<DistilledKernel> {
    if traces.len() < 2 {
        return None;
    }

    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_abs_y = 1.0_f64;
    for &(x, y) in traces {
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        max_abs_y = max_abs_y.max(y.abs());
    }
    let span = (max_x - min_x).abs();
    let margin = span * 0.05;

    let (lin_c1, lin_c0) = fit_linear(traces);
    let lin_q = conformal_quantile(traces, 0.0, lin_c1, lin_c0, 0.05);

    let (best_c2, best_c1, best_c0, best_q) = if traces.len() >= 3 {
        if let Some((q2, q1, q0)) = fit_quadratic_ridge(traces, 1e-9) {
            let quad_q = conformal_quantile(traces, q2, q1, q0, 0.05);
            // Prefer linear unless quadratic meaningfully reduces conformal residual
            if quad_q + 1e-9 < lin_q * 0.9 {
                (q2, q1, q0, quad_q)
            } else {
                (0.0, lin_c1, lin_c0, lin_q)
            }
        } else {
            (0.0, lin_c1, lin_c0, lin_q)
        }
    } else {
        (0.0, lin_c1, lin_c0, lin_q)
    };

    // Guardrail: refuse crystallization if conformal error exceeds 15% of output scale
    if best_q > max_abs_y * 0.15 + 1e-6 {
        return None;
    }

    Some(DistilledKernel {
        c2: best_c2,
        slope: best_c1,
        intercept: best_c0,
        conformal_q_hat: best_q,
        conformal_min: min_x - margin,
        conformal_max: max_x + margin,
    })
}

fn fit_linear(traces: &[(f64, f64)]) -> (f64, f64) {
    let n = traces.len() as f64;
    let mean_x = traces.iter().map(|(x, _)| *x).sum::<f64>() / n;
    let mean_y = traces.iter().map(|(_, y)| *y).sum::<f64>() / n;
    let mut num = 0.0;
    let mut den = 0.0;
    for &(x, y) in traces {
        let dx = x - mean_x;
        num += dx * (y - mean_y);
        den += dx * dx;
    }
    let slope = if den.abs() > 1e-12 { num / den } else { 0.0 };
    (slope, mean_y - slope * mean_x)
}

/// Solves `(X^T X + lambda I) w = X^T y` for `[c0, c1, c2]` via 3x3 Gaussian elimination with pivoting.
fn fit_quadratic_ridge(traces: &[(f64, f64)], lambda: f64) -> Option<(f64, f64, f64)> {
    let mut a = [[0.0f64; 3]; 3];
    let mut b = [0.0f64; 3];
    for &(x, y) in traces {
        let phi = [1.0, x, x * x];
        for i in 0..3 {
            b[i] += phi[i] * y;
            for j in 0..3 {
                a[i][j] += phi[i] * phi[j];
            }
        }
    }
    for (i, row) in a.iter_mut().enumerate() {
        row[i] += lambda;
    }

    // Partial-pivoting Gaussian elimination
    for col in 0..3 {
        let mut pivot = col;
        for row in (col + 1)..3 {
            if a[row][col].abs() > a[pivot][col].abs() {
                pivot = row;
            }
        }
        if a[pivot][col].abs() < 1e-15 {
            return None;
        }
        a.swap(col, pivot);
        b.swap(col, pivot);
        let diag = a[col][col];
        let pivot_row = a[col];
        for row in (col + 1)..3 {
            let factor = a[row][col] / diag;
            for (dst, &src) in a[row][col..3].iter_mut().zip(&pivot_row[col..3]) {
                *dst -= factor * src;
            }
            b[row] -= factor * b[col];
        }
    }

    let mut w = [0.0f64; 3];
    for i in (0..3).rev() {
        let mut sum = b[i];
        for j in (i + 1)..3 {
            sum -= a[i][j] * w[j];
        }
        w[i] = sum / a[i][i];
    }
    Some((w[2], w[1], w[0]))
}

/// Finite-sample conformal quantile `q_hat` at miscoverage level `alpha`.
fn conformal_quantile(traces: &[(f64, f64)], c2: f64, c1: f64, c0: f64, alpha: f64) -> f64 {
    let mut residuals: Vec<f64> = traces
        .iter()
        .map(|&(x, y)| (y - (c2 * x * x + c1 * x + c0)).abs())
        .collect();
    residuals.sort_by(|a, b| a.total_cmp(b));
    let n = residuals.len();
    let rank = (((n + 1) as f64) * (1.0 - alpha)).ceil() as usize;
    let idx = rank.saturating_sub(1).min(n.saturating_sub(1));
    residuals[idx]
}
