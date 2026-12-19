//! Exact $2^n$ Complex State-Vector Quantum Simulator & Reversible Ancilla Verifier (`std.quantum`).
//!
//! Models linear `~Qubit` handles backed by a joint multi-qubit quantum register $|\Psi\rangle$,
//! enforcing exact disentanglement (`P(|1>) < 1e-9`) upon `uncompute_zero_qubit(take anc)`.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Complex {
    pub re: f64,
    pub im: f64,
}

impl Complex {
    pub const ZERO: Self = Self { re: 0.0, im: 0.0 };
    pub const ONE: Self = Self { re: 1.0, im: 0.0 };

    pub fn norm_sq(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
}

impl std::ops::Add for Complex {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }
}

impl std::ops::Mul for Complex {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }
}

#[derive(Debug, Clone)]
pub struct QuantumSimulator {
    pub num_qubits: usize,
    /// State vector of length `1 << num_qubits`
    pub amps: Vec<Complex>,
}

impl Default for QuantumSimulator {
    fn default() -> Self {
        Self::new()
    }
}

impl QuantumSimulator {
    pub fn new() -> Self {
        Self {
            num_qubits: 0,
            amps: vec![Complex::ONE],
        }
    }

    /// Tensor-products a fresh `|0>` qubit onto the register and returns its wire index.
    pub fn alloc_zero_qubit(&mut self) -> i64 {
        let q = self.num_qubits;
        if q >= 16 {
            return q as i64;
        }
        let mut next = vec![Complex::ZERO; self.amps.len() * 2];
        // Bit `q` = 0 holds previous amplitudes; bit `q` = 1 is zero-initialized
        next[..self.amps.len()].copy_from_slice(&self.amps);
        self.amps = next;
        self.num_qubits += 1;
        q as i64
    }

    pub fn apply_h(&mut self, q: usize) {
        let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
        self.apply_1q(
            q,
            [
                [
                    Complex {
                        re: inv_sqrt2,
                        im: 0.0,
                    },
                    Complex {
                        re: inv_sqrt2,
                        im: 0.0,
                    },
                ],
                [
                    Complex {
                        re: inv_sqrt2,
                        im: 0.0,
                    },
                    Complex {
                        re: -inv_sqrt2,
                        im: 0.0,
                    },
                ],
            ],
        );
    }

    pub fn apply_x(&mut self, q: usize) {
        self.apply_1q(
            q,
            [[Complex::ZERO, Complex::ONE], [Complex::ONE, Complex::ZERO]],
        );
    }

    pub fn apply_y(&mut self, q: usize) {
        self.apply_1q(
            q,
            [
                [Complex::ZERO, Complex { re: 0.0, im: -1.0 }],
                [Complex { re: 0.0, im: 1.0 }, Complex::ZERO],
            ],
        );
    }

    pub fn apply_z(&mut self, q: usize) {
        self.apply_1q(
            q,
            [
                [Complex::ONE, Complex::ZERO],
                [Complex::ZERO, Complex { re: -1.0, im: 0.0 }],
            ],
        );
    }

    pub fn apply_s(&mut self, q: usize) {
        self.apply_1q(
            q,
            [
                [Complex::ONE, Complex::ZERO],
                [Complex::ZERO, Complex { re: 0.0, im: 1.0 }],
            ],
        );
    }

    pub fn apply_t(&mut self, q: usize) {
        let s = std::f64::consts::FRAC_1_SQRT_2;
        self.apply_1q(
            q,
            [
                [Complex::ONE, Complex::ZERO],
                [Complex::ZERO, Complex { re: s, im: s }],
            ],
        );
    }

    pub fn apply_rx(&mut self, theta: f64, q: usize) {
        let c = (theta * 0.5).cos();
        let s = (theta * 0.5).sin();
        self.apply_1q(
            q,
            [
                [Complex { re: c, im: 0.0 }, Complex { re: 0.0, im: -s }],
                [Complex { re: 0.0, im: -s }, Complex { re: c, im: 0.0 }],
            ],
        );
    }

    pub fn apply_ry(&mut self, theta: f64, q: usize) {
        let c = (theta * 0.5).cos();
        let s = (theta * 0.5).sin();
        self.apply_1q(
            q,
            [
                [Complex { re: c, im: 0.0 }, Complex { re: -s, im: 0.0 }],
                [Complex { re: s, im: 0.0 }, Complex { re: c, im: 0.0 }],
            ],
        );
    }

    pub fn apply_rz(&mut self, theta: f64, q: usize) {
        let c = (theta * 0.5).cos();
        let s = (theta * 0.5).sin();
        self.apply_1q(
            q,
            [
                [Complex { re: c, im: -s }, Complex::ZERO],
                [Complex::ZERO, Complex { re: c, im: s }],
            ],
        );
    }

    pub fn apply_cnot(&mut self, ctrl: usize, target: usize) {
        if ctrl == target || ctrl >= self.num_qubits || target >= self.num_qubits {
            return;
        }
        let ctrl_mask = 1usize << ctrl;
        let tgt_mask = 1usize << target;
        for basis in 0..self.amps.len() {
            if (basis & ctrl_mask) != 0 && (basis & tgt_mask) == 0 {
                let partner = basis | tgt_mask;
                self.amps.swap(basis, partner);
            }
        }
    }

    pub fn apply_cz(&mut self, ctrl: usize, target: usize) {
        if ctrl == target || ctrl >= self.num_qubits || target >= self.num_qubits {
            return;
        }
        let both = (1usize << ctrl) | (1usize << target);
        for (basis, amp) in self.amps.iter_mut().enumerate() {
            if (basis & both) == both {
                amp.re = -amp.re;
                amp.im = -amp.im;
            }
        }
    }

    /// Verifies that ancilla wire `q` has zero `|1>` probability (`< 1e-9`) before releasing it.
    pub fn uncompute_zero_qubit(&mut self, q: usize) -> Result<(), String> {
        if q >= self.num_qubits {
            return Err(format!("invalid qubit wire `{q}`"));
        }
        let mask = 1usize << q;
        let prob_one: f64 = self
            .amps
            .iter()
            .enumerate()
            .filter(|(idx, _)| (*idx & mask) != 0)
            .map(|(_, a)| a.norm_sq())
            .sum();

        if prob_one > 1e-9 {
            return Err(format!(
                "Quantum ancilla disentanglement violation on ~Qubit({q}): P(|1>) = {prob_one:.6} > 0 (forgot adjoint uncomputation!)"
            ));
        }
        Ok(())
    }

    /// Computes exact expectation value `<Psi | Z_q | Psi> = P(q=0) - P(q=1) in [-1.0, +1.0]`.
    pub fn measure_z_expectation(&self, q: usize) -> f64 {
        if q >= self.num_qubits {
            return 1.0;
        }
        let mask = 1usize << q;
        let mut exp = 0.0;
        for (idx, a) in self.amps.iter().enumerate() {
            let p = a.norm_sq();
            if (idx & mask) == 0 {
                exp += p;
            } else {
                exp -= p;
            }
        }
        exp
    }

    fn apply_1q(&mut self, q: usize, u: [[Complex; 2]; 2]) {
        if q >= self.num_qubits {
            return;
        }
        let mask = 1usize << q;
        for i0 in 0..self.amps.len() {
            if (i0 & mask) == 0 {
                let i1 = i0 | mask;
                let a0 = self.amps[i0];
                let a1 = self.amps[i1];
                self.amps[i0] = u[0][0] * a0 + u[0][1] * a1;
                self.amps[i1] = u[1][0] * a0 + u[1][1] * a1;
            }
        }
    }
}
