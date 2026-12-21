//! Split-conformal calibration and distribution-drift detection for crystallized kernels.
//!
//! * [`ConformalCalibration`] holds held-out nonconformity scores `|y - ŷ|`. It gives the
//!   finite-sample `(1 - α)` quantile `q̂`, so `P(|y - ŷ| ≤ q̂) ≥ 1 - α` under exchangeability.
//!   It also gives conformal p-values `p(s) = (1 + #{scores ≥ s}) / (n + 1)`.
//! * [`DriftMonitor`] feeds online conformal p-values into a mixture of power martingales
//!   `M_n = ∫ Π ε·p_i^(ε-1) dε` (Vovk et al., "testing exchangeability on-line"). While the live
//!   distribution matches calibration, p-values are (super-)uniform and `M_n` is a
//!   non-negative (super)martingale. By Ville's inequality, `P(sup M_n ≥ 1/δ) ≤ δ`, so the
//!   alarm `M_n ≥ 1/δ` has a false-alarm probability of at most `δ` over an unbounded horizon.
//!   The bound needs independent uniform p-values. That is why the monitor ranks each
//!   score against the calibration set *plus all earlier live scores*: online conformal
//!   prediction. Ranking against the fixed split set alone gives p-values that are only
//!   uniform on average over calibration draws, and the martingale drifts upward.
//!   Drift drives p-values toward 0 and grows `M_n` exponentially.

/// Held-out residual scores for one kernel.
#[derive(Debug, Clone, PartialEq)]
pub struct ConformalCalibration {
    scores: Vec<f64>,
}

impl ConformalCalibration {
    pub fn new(mut scores: Vec<f64>) -> Self {
        scores.retain(|s| s.is_finite());
        scores.sort_by(|a, b| a.total_cmp(b));
        Self { scores }
    }

    pub fn len(&self) -> usize {
        self.scores.len()
    }

    /// Sorted scores.
    pub fn scores(&self) -> &[f64] {
        &self.scores
    }

    pub fn is_empty(&self) -> bool {
        self.scores.is_empty()
    }

    /// Finite-sample split-conformal quantile at miscoverage `alpha`. Returns `+∞` when there
    /// are too few scores to certify the requested coverage.
    pub fn quantile(&self, alpha: f64) -> f64 {
        let n = self.scores.len();
        let rank = (((n + 1) as f64) * (1.0 - alpha)).ceil() as usize;
        if n == 0 || rank > n {
            return f64::INFINITY;
        }
        self.scores[rank.max(1) - 1]
    }

    /// Conformal p-value of a new score.
    pub fn p_value(&self, score: f64) -> f64 {
        let n = self.scores.len();
        let below = self.scores.partition_point(|&s| s < score);
        (1 + n - below) as f64 / (n + 1) as f64
    }
}

/// Exchangeability-martingale drift detector over online (transductive) conformal p-values.
///
/// Each new score is ranked against the calibration scores plus every score observed since,
/// with uniform tie-breaking, and then joins the reference bag. Under exchangeability the
/// resulting p-values are independent and exactly uniform (Vovk, Gammerman & Shafer,
/// *Algorithmic Learning in a Random World*, Thm. 8.2). That is what makes Ville's bound on
/// the power-martingale mixture hold for a single deployment, not just on average.
#[derive(Debug, Clone)]
pub struct DriftMonitor {
    eps: Vec<f64>,
    log_m: Vec<f64>,
    threshold_log: f64,
    bag: Vec<f64>,
    observations: u64,
    covered: u64,
    alarmed: bool,
    rng: u64,
}

/// Snapshot of a [`DriftMonitor`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DriftState {
    pub observations: u64,
    /// Empirical coverage of the conformal interval on shadow-verified calls.
    pub coverage: f64,
    /// `log10` of the mixture martingale.
    pub log10_martingale: f64,
    pub alarm: bool,
    /// The p-value of the latest observation.
    pub last_p: f64,
}

const MAX_BAG: usize = 1 << 16;

impl DriftMonitor {
    /// `delta` bounds the probability of ever raising a false alarm.
    pub fn new(delta: f64) -> Self {
        let eps: Vec<f64> = (1..=19).map(|k| k as f64 * 0.05).collect();
        Self {
            log_m: vec![0.0; eps.len()],
            eps,
            threshold_log: (1.0 / delta.clamp(1e-12, 0.5)).ln(),
            bag: Vec::new(),
            observations: 0,
            covered: 0,
            alarmed: false,
            rng: 0x9E37_79B9_7F4A_7C15,
        }
    }

    fn mixture_log(&self) -> f64 {
        let max = self.log_m.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let sum: f64 = self.log_m.iter().map(|l| (l - max).exp()).sum();
        max + (sum / self.log_m.len() as f64).ln()
    }

    fn uniform(&mut self) -> f64 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        ((self.rng >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    /// Smoothed conformal p-value of `score` against the current bag, then adds it to the bag.
    pub fn p_value_and_insert(&mut self, score: f64) -> f64 {
        let n = self.bag.len();
        let lo = self.bag.partition_point(|&s| s < score);
        let hi = self.bag.partition_point(|&s| s <= score);
        let theta = self.uniform();
        let p = ((n - hi) as f64 + theta * ((hi - lo) as f64 + 1.0)) / (n + 1) as f64;
        if n < MAX_BAG {
            self.bag.insert(hi, score);
        }
        p
    }

    /// Records one nonconformity score (and whether the conformal interval covered the truth).
    pub fn observe_score(&mut self, score: f64, covered: bool) -> DriftState {
        let p = self.p_value_and_insert(score).clamp(1e-300, 1.0);
        for (l, &e) in self.log_m.iter_mut().zip(&self.eps) {
            *l += e.ln() + (e - 1.0) * p.ln();
        }
        self.observations += 1;
        self.covered += covered as u64;
        if self.mixture_log() >= self.threshold_log {
            self.alarmed = true;
        }
        let mut st = self.state();
        st.last_p = p;
        st
    }

    pub fn state(&self) -> DriftState {
        DriftState {
            observations: self.observations,
            coverage: if self.observations == 0 {
                1.0
            } else {
                self.covered as f64 / self.observations as f64
            },
            log10_martingale: self.mixture_log() / std::f64::consts::LN_10,
            alarm: self.alarmed,
            last_p: f64::NAN,
        }
    }

    /// Restarts monitoring against a fresh calibration set (after a kernel is published).
    pub fn reset(&mut self, calibration: &ConformalCalibration) {
        self.log_m.iter_mut().for_each(|l| *l = 0.0);
        self.bag = calibration.scores().to_vec();
        self.observations = 0;
        self.covered = 0;
        self.alarmed = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u64) -> f64 {
        *seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (*seed >> 11) as f64 / (1u64 << 53) as f64
    }

    #[test]
    fn quantile_and_p_values_follow_the_finite_sample_definitions() {
        let cal = ConformalCalibration::new((1..=19).map(|i| i as f64).collect());
        // n = 19, alpha = 0.1: rank = ceil(20 * 0.9) = 18.
        assert_eq!(cal.quantile(0.1), 18.0);
        assert_eq!(cal.quantile(0.01), f64::INFINITY);
        assert_eq!(cal.p_value(100.0), 1.0 / 20.0);
        assert_eq!(cal.p_value(0.0), 1.0);
        assert_eq!(cal.p_value(10.0), 11.0 / 20.0);
    }

    #[test]
    fn no_alarm_under_exchangeability_and_fast_alarm_under_drift() {
        let mut seed = 7;
        let cal = ConformalCalibration::new((0..400).map(|_| lcg(&mut seed)).collect());
        let mut mon = DriftMonitor::new(0.01);
        mon.reset(&cal);
        let q = cal.quantile(0.05);
        for _ in 0..5_000 {
            let s = lcg(&mut seed);
            mon.observe_score(s, s <= q);
        }
        let st = mon.state();
        assert!(!st.alarm, "false alarm: {st:?}");
        assert!((st.coverage - 0.95).abs() < 0.02, "{st:?}");

        // Residuals triple: the martingale must cross 1/delta quickly.
        let mut steps = 0;
        while !mon.state().alarm {
            let s = 3.0 * lcg(&mut seed);
            mon.observe_score(s, s <= q);
            steps += 1;
            assert!(steps < 200, "drift not detected");
        }
        mon.reset(&cal);
        assert!(!mon.state().alarm);
    }
}
