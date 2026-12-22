//! Exact linear integer terms and NNF formulas shared by the VC generator and the solver.
//!
//! All arithmetic is exact `i128` with checked operations. Any overflow surfaces as `None`
//! so that callers can fall back to a sound over-approximation (fresh, unconstrained
//! variable) instead of silently wrapping.

use std::collections::BTreeMap;
use std::fmt;

pub type Var = u32;

/// `sum(coeff * var) + k`, terms sorted by variable with no zero coefficients.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub struct Lin {
    pub terms: Vec<(Var, i128)>,
    pub k: i128,
}

impl Lin {
    pub fn constant(k: i128) -> Self {
        Lin {
            terms: Vec::new(),
            k,
        }
    }

    pub fn var(v: Var) -> Self {
        Lin {
            terms: vec![(v, 1)],
            k: 0,
        }
    }

    pub fn as_const(&self) -> Option<i128> {
        if self.terms.is_empty() {
            Some(self.k)
        } else {
            None
        }
    }

    pub fn as_single_var(&self) -> Option<Var> {
        if self.k == 0 && self.terms.len() == 1 && self.terms[0].1 == 1 {
            Some(self.terms[0].0)
        } else {
            None
        }
    }

    pub fn coeff(&self, v: Var) -> i128 {
        self.terms
            .binary_search_by_key(&v, |t| t.0)
            .map(|i| self.terms[i].1)
            .unwrap_or(0)
    }

    pub fn add(&self, o: &Lin) -> Option<Lin> {
        let mut out = Vec::with_capacity(self.terms.len() + o.terms.len());
        let (mut i, mut j) = (0, 0);
        while i < self.terms.len() || j < o.terms.len() {
            if j >= o.terms.len() || (i < self.terms.len() && self.terms[i].0 < o.terms[j].0) {
                out.push(self.terms[i]);
                i += 1;
            } else if i >= self.terms.len() || o.terms[j].0 < self.terms[i].0 {
                out.push(o.terms[j]);
                j += 1;
            } else {
                let c = self.terms[i].1.checked_add(o.terms[j].1)?;
                if c != 0 {
                    out.push((self.terms[i].0, c));
                }
                i += 1;
                j += 1;
            }
        }
        Some(Lin {
            terms: out,
            k: self.k.checked_add(o.k)?,
        })
    }

    pub fn scale(&self, c: i128) -> Option<Lin> {
        if c == 0 {
            return Some(Lin::constant(0));
        }
        let mut terms = Vec::with_capacity(self.terms.len());
        for &(v, a) in &self.terms {
            terms.push((v, a.checked_mul(c)?));
        }
        Some(Lin {
            terms,
            k: self.k.checked_mul(c)?,
        })
    }

    pub fn neg(&self) -> Option<Lin> {
        self.scale(-1)
    }

    pub fn sub(&self, o: &Lin) -> Option<Lin> {
        self.add(&o.neg()?)
    }

    pub fn add_k(&self, k: i128) -> Option<Lin> {
        let mut l = self.clone();
        l.k = l.k.checked_add(k)?;
        Some(l)
    }

    pub fn vars(&self) -> impl Iterator<Item = Var> + '_ {
        self.terms.iter().map(|t| t.0)
    }

    pub fn eval(&self, model: &BTreeMap<Var, i128>) -> Option<i128> {
        let mut acc = self.k;
        for &(v, c) in &self.terms {
            let x = *model.get(&v).unwrap_or(&0);
            acc = acc.checked_add(c.checked_mul(x)?)?;
        }
        Some(acc)
    }
}

impl fmt::Display for Lin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut first = true;
        for &(v, c) in &self.terms {
            if first {
                if c == -1 {
                    write!(f, "-")?;
                } else if c != 1 {
                    write!(f, "{c}*")?;
                }
            } else if c < 0 {
                if c == -1 {
                    write!(f, " - ")?;
                } else {
                    write!(f, " - {}*", -c)?;
                }
            } else if c == 1 {
                write!(f, " + ")?;
            } else {
                write!(f, " + {c}*")?;
            }
            write!(f, "v{v}")?;
            first = false;
        }
        if first {
            write!(f, "{}", self.k)
        } else if self.k > 0 {
            write!(f, " + {}", self.k)
        } else if self.k < 0 {
            write!(f, " - {}", -self.k)
        } else {
            Ok(())
        }
    }
}

/// Negation-normal-form formula over linear integer atoms.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum F {
    True,
    False,
    /// `lin >= 0`
    Ge(Lin),
    /// `lin == 0`
    Eq(Lin),
    And(Vec<F>),
    Or(Vec<F>),
}

impl F {
    pub fn ge(l: Lin) -> F {
        match l.as_const() {
            Some(k) => F::bool(k >= 0),
            None => F::Ge(l),
        }
    }

    pub fn eq(l: Lin) -> F {
        match l.as_const() {
            Some(k) => F::bool(k == 0),
            None => F::Eq(l),
        }
    }

    pub fn bool(b: bool) -> F {
        if b {
            F::True
        } else {
            F::False
        }
    }

    /// `a <= b`
    pub fn le(a: &Lin, b: &Lin) -> Option<F> {
        Some(F::ge(b.sub(a)?))
    }

    /// `a < b`
    pub fn lt(a: &Lin, b: &Lin) -> Option<F> {
        Some(F::ge(b.sub(a)?.add_k(-1)?))
    }

    pub fn eq_terms(a: &Lin, b: &Lin) -> Option<F> {
        Some(F::eq(a.sub(b)?))
    }

    pub fn and(items: Vec<F>) -> F {
        let mut out = Vec::with_capacity(items.len());
        for it in items {
            match it {
                F::True => {}
                F::False => return F::False,
                F::And(inner) => out.extend(inner),
                other => out.push(other),
            }
        }
        match out.len() {
            0 => F::True,
            1 => out.pop().unwrap_or(F::True),
            _ => F::And(out),
        }
    }

    pub fn or(items: Vec<F>) -> F {
        let mut out = Vec::with_capacity(items.len());
        for it in items {
            match it {
                F::False => {}
                F::True => return F::True,
                F::Or(inner) => out.extend(inner),
                other => out.push(other),
            }
        }
        match out.len() {
            0 => F::False,
            1 => out.pop().unwrap_or(F::False),
            _ => F::Or(out),
        }
    }

    pub fn implies(a: F, b: F) -> F {
        F::or(vec![a.not(), b])
    }

    /// Logical negation, staying in NNF.
    ///
    /// The VC generator guarantees every coefficient and constant is bounded by
    /// [`MAX_MAG`], so `-l - 1` can never overflow `i128` here.
    pub fn not(&self) -> F {
        match self {
            F::True => F::False,
            F::False => F::True,
            F::Ge(l) => F::ge(neg_minus_one(l)),
            F::Eq(l) => F::or(vec![
                F::ge(l.add_k(-1).unwrap_or_else(|| l.clone())),
                F::ge(neg_minus_one(l)),
            ]),
            F::And(v) => F::or(v.iter().map(F::not).collect()),
            F::Or(v) => F::and(v.iter().map(F::not).collect()),
        }
    }

    pub fn eval(&self, m: &BTreeMap<Var, i128>) -> Option<bool> {
        Some(match self {
            F::True => true,
            F::False => false,
            F::Ge(l) => l.eval(m)? >= 0,
            F::Eq(l) => l.eval(m)? == 0,
            F::And(v) => {
                for x in v {
                    if !x.eval(m)? {
                        return Some(false);
                    }
                }
                true
            }
            F::Or(v) => {
                for x in v {
                    if x.eval(m)? {
                        return Some(true);
                    }
                }
                false
            }
        })
    }

    pub fn collect_vars(&self, out: &mut std::collections::BTreeSet<Var>) {
        match self {
            F::Ge(l) | F::Eq(l) => out.extend(l.vars()),
            F::And(v) | F::Or(v) => v.iter().for_each(|x| x.collect_vars(out)),
            _ => {}
        }
    }

    pub fn size(&self) -> usize {
        match self {
            F::And(v) | F::Or(v) => 1 + v.iter().map(F::size).sum::<usize>(),
            _ => 1,
        }
    }
}

/// Magnitude bound for every coefficient/constant the VC generator emits (2^100).
pub const MAX_MAG: i128 = 1 << 100;

pub fn lin_in_bounds(l: &Lin) -> bool {
    l.k.abs() <= MAX_MAG && l.terms.iter().all(|t| t.1.abs() <= MAX_MAG)
}

fn neg_minus_one(l: &Lin) -> Lin {
    Lin {
        terms: l.terms.iter().map(|&(v, c)| (v, -c)).collect(),
        k: -l.k - 1,
    }
}

pub fn gcd(a: i128, b: i128) -> i128 {
    let (mut a, mut b) = (a.unsigned_abs(), b.unsigned_abs());
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.min(i128::MAX as u128) as i128
}

pub fn floor_div(a: i128, b: i128) -> Option<i128> {
    if b == 0 {
        return None;
    }
    let q = a.checked_div(b)?;
    if (a % b != 0) && ((a < 0) != (b < 0)) {
        q.checked_sub(1)
    } else {
        Some(q)
    }
}

pub fn ceil_div(a: i128, b: i128) -> Option<i128> {
    floor_div(a.checked_neg()?, b)?.checked_neg()
}

// ---------------------------------------------------------------------------------------
// Textual encoding (`.apc` Apsis Proof Certificate integer stream)
// ---------------------------------------------------------------------------------------

pub const TAG_GE: i64 = 1;
pub const TAG_EQ: i64 = 2;
pub const TAG_AND: i64 = 3;
pub const TAG_OR: i64 = 4;
pub const TAG_TRUE: i64 = 5;
pub const TAG_FALSE: i64 = 6;

pub fn encode_lin(l: &Lin, out: &mut String) {
    out.push_str(&format!("{}", l.terms.len()));
    for &(v, c) in &l.terms {
        out.push_str(&format!(" {v} {c}"));
    }
    out.push_str(&format!(" {}", l.k));
}

pub fn encode_formula(f: &F, out: &mut String) {
    match f {
        F::Ge(l) => {
            out.push_str("1 ");
            encode_lin(l, out);
        }
        F::Eq(l) => {
            out.push_str("2 ");
            encode_lin(l, out);
        }
        F::And(v) => {
            out.push_str(&format!("3 {}", v.len()));
            for x in v {
                out.push(' ');
                encode_formula(x, out);
            }
        }
        F::Or(v) => {
            out.push_str(&format!("4 {}", v.len()));
            for x in v {
                out.push(' ');
                encode_formula(x, out);
            }
        }
        F::True => out.push('5'),
        F::False => out.push('6'),
    }
}
