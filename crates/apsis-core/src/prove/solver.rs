//! Sound decision procedure for quantifier-free linear integer arithmetic with
//! case-splitting over disjunctions, Fourier–Motzkin elimination with integer
//! (Chvátal–Gomory) tightening, branch-and-bound model search, and McCormick product
//! envelopes for nonlinear `x * y` terms.
//!
//! Every `Unsat` answer carries a *certificate* (a proof tree whose leaves are linear
//! derivations of `0 >= 1`-style contradictions). Certificates are re-checked by the
//! independent [`super::kernel`] before any obligation is reported as proved, so a bug
//! in this solver can make proofs fail but can never make a false claim pass.
//!
//! Every `Sat` answer carries an integer model that is re-validated against the full
//! formula set, so counterexamples are never spurious with respect to the VC.

use super::lin::{ceil_div, floor_div, gcd, Lin, Var, F};
use std::collections::{BTreeMap, BTreeSet, HashMap};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fact {
    pub eq: bool,
    pub lin: Lin,
}

impl Fact {
    fn ge(lin: Lin) -> Self {
        Fact { eq: false, lin }
    }
    fn contradictory(&self) -> bool {
        match self.lin.as_const() {
            Some(k) => {
                if self.eq {
                    k != 0
                } else {
                    k < 0
                }
            }
            None => false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Step {
    /// Linear combination; coefficients must be `> 0` for `>=` facts, nonzero for `==`.
    Comb(Vec<(usize, i128)>),
    /// Divide by the gcd of the variable coefficients, flooring the constant.
    Tighten(usize),
    /// Product of two (non-negative) facts, linearised through declared product variables.
    Mul(usize, usize),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Node {
    /// Case split over the pending disjunction at absolute index `idx`.
    Or { idx: usize, kids: Vec<Node> },
    /// Integer excluded middle: `lin >= 0` | `-lin - 1 >= 0`.
    Split { lin: Lin, kids: Vec<Node> },
    /// Linear derivation whose last derived fact is a contradiction.
    Leaf(Vec<Step>),
}

#[derive(Clone, Debug)]
pub enum Outcome {
    Unsat(Node),
    Sat(BTreeMap<Var, i128>),
    Unknown(String),
}

#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub max_nodes: usize,
    pub max_fm_facts: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Limits {
            max_nodes: 4000,
            max_fm_facts: 3000,
        }
    }
}

#[derive(Clone)]
struct SState {
    lits: Vec<Fact>,
    pending: Vec<(Vec<F>, bool)>,
}

fn flatten(f: &F, st: &mut SState) {
    match f {
        F::True => {}
        F::False => st.lits.push(Fact::ge(Lin::constant(-1))),
        F::Ge(l) => st.lits.push(Fact::ge(l.clone())),
        F::Eq(l) => st.lits.push(Fact {
            eq: true,
            lin: l.clone(),
        }),
        F::And(v) => v.iter().for_each(|x| flatten(x, st)),
        F::Or(v) => match v.len() {
            0 => st.lits.push(Fact::ge(Lin::constant(-1))),
            1 => flatten(&v[0], st),
            _ => st.pending.push((v.clone(), false)),
        },
    }
}

pub struct Solver<'a> {
    prods: &'a [(Var, Var, Var)],
    prod_map: HashMap<(Var, Var), Var>,
    limits: Limits,
    nodes: usize,
    depth: usize,
}

pub fn solve(formulas: &[F], prods: &[(Var, Var, Var)], limits: Limits) -> Outcome {
    let mut prod_map = HashMap::new();
    for &(p, x, y) in prods {
        prod_map.insert((x.min(y), x.max(y)), p);
    }
    let mut s = Solver {
        prods,
        prod_map,
        limits,
        nodes: 0,
        depth: 0,
    };
    let mut st = SState {
        lits: Vec::new(),
        pending: Vec::new(),
    };
    for f in formulas {
        flatten(f, &mut st);
    }
    match s.search(st) {
        Outcome::Sat(m) => match validate_model(formulas, prods, m) {
            Some(m) => Outcome::Sat(m),
            None => Outcome::Unknown("model failed re-validation (nonlinear abstraction)".into()),
        },
        other => other,
    }
}

/// Completes product variables absent from the formulas and re-checks every formula.
fn validate_model(
    formulas: &[F],
    prods: &[(Var, Var, Var)],
    mut m: BTreeMap<Var, i128>,
) -> Option<BTreeMap<Var, i128>> {
    let mut mentioned = BTreeSet::new();
    for f in formulas {
        f.collect_vars(&mut mentioned);
    }
    for _ in 0..4 {
        for &(p, x, y) in prods {
            if !mentioned.contains(&p) {
                let v = m
                    .get(&x)
                    .copied()
                    .unwrap_or(0)
                    .checked_mul(m.get(&y).copied().unwrap_or(0))?;
                m.insert(p, v);
            }
        }
    }
    for &(p, x, y) in prods {
        let want = m
            .get(&x)
            .copied()
            .unwrap_or(0)
            .checked_mul(m.get(&y).copied().unwrap_or(0))?;
        if m.get(&p).copied().unwrap_or(0) != want {
            return None;
        }
    }
    for f in formulas {
        if f.eval(&m) != Some(true) {
            return None;
        }
    }
    Some(m)
}

enum Theory {
    Unsat(Vec<Step>),
    Sat(BTreeMap<Var, i128>),
    Split(Lin),
    Unknown(String),
}

impl<'a> Solver<'a> {
    fn search(&mut self, st: SState) -> Outcome {
        self.nodes += 1;
        if self.nodes > self.limits.max_nodes {
            return Outcome::Unknown("case-split budget exhausted".into());
        }
        if self.depth > 192 {
            return Outcome::Unknown("case-split depth limit".into());
        }
        self.depth += 1;
        let r = self.search_inner(st);
        self.depth -= 1;
        r
    }

    fn search_inner(&mut self, st: SState) -> Outcome {
        match self.theory(&st.lits) {
            Theory::Unsat(steps) => Outcome::Unsat(Node::Leaf(steps)),
            Theory::Split(lin) => self.split_lit(st, lin),
            Theory::Unknown(r) => match st.pending.iter().position(|p| !p.1) {
                Some(idx) => self.split_or(st, idx),
                None => Outcome::Unknown(r),
            },
            Theory::Sat(model) => {
                for (idx, (d, removed)) in st.pending.iter().enumerate() {
                    if *removed {
                        continue;
                    }
                    let sat = d.iter().any(|x| x.eval(&model) == Some(true));
                    if !sat {
                        return self.split_or(st, idx);
                    }
                }
                // All disjunctions satisfied: check nonlinear product consistency.
                let mut used = BTreeSet::new();
                for l in &st.lits {
                    used.extend(l.lin.vars());
                }
                for (d, removed) in &st.pending {
                    if !*removed {
                        for x in d {
                            x.collect_vars(&mut used);
                        }
                    }
                }
                for &(p, x, y) in self.prods {
                    if !used.contains(&p) {
                        continue;
                    }
                    let mv = |v: Var| model.get(&v).copied().unwrap_or(0);
                    let Some(want) = mv(x).checked_mul(mv(y)) else {
                        return Outcome::Unknown("product overflow".into());
                    };
                    if mv(p) != want {
                        // Refinement order: sign splits first (they unlock McCormick
                        // sign reasoning), then pin one factor to its model value.
                        let has_bound = |v: Var, lo: i128, hi: i128| {
                            st.lits.iter().any(|f| {
                                f.lin.terms.len() == 1
                                    && f.lin.terms[0].0 == v
                                    && ((f.lin.terms[0].1 == 1 && -f.lin.k >= lo)
                                        || (f.lin.terms[0].1 == -1 && f.lin.k <= hi))
                            })
                        };
                        let sign_known = |v: Var| has_bound(v, 0, -1);
                        let lin = if !sign_known(x) {
                            Some(Lin::var(x))
                        } else if !sign_known(y) {
                            Some(Lin::var(y))
                        } else {
                            let a = mv(x);
                            let has_upper = st
                                .lits
                                .iter()
                                .any(|f| !f.eq && f.lin.terms == [(x, -1)] && f.lin.k == a);
                            if has_upper {
                                Lin::var(x).add_k(-a)
                            } else {
                                Lin::var(x).add_k(-a - 1)
                            }
                        };
                        return match lin {
                            Some(lin) => self.split_lit(st, lin),
                            None => Outcome::Unknown("product overflow".into()),
                        };
                    }
                }
                Outcome::Sat(model)
            }
        }
    }

    fn split_or(&mut self, st: SState, idx: usize) -> Outcome {
        let disj = st.pending[idx].0.clone();
        let mut kids = Vec::with_capacity(disj.len());
        let mut unknown: Option<String> = None;
        for d in &disj {
            let mut st2 = st.clone();
            st2.pending[idx].1 = true;
            flatten(d, &mut st2);
            match self.search(st2) {
                Outcome::Unsat(n) => kids.push(n),
                Outcome::Sat(m) => return Outcome::Sat(m),
                Outcome::Unknown(r) => {
                    if unknown.is_none() {
                        unknown = Some(r);
                    }
                    kids.push(Node::Leaf(vec![]));
                }
            }
        }
        match unknown {
            Some(r) => Outcome::Unknown(r),
            None => Outcome::Unsat(Node::Or { idx, kids }),
        }
    }

    fn split_lit(&mut self, st: SState, lin: Lin) -> Outcome {
        let Some(neg) = lin.neg().and_then(|n| n.add_k(-1)) else {
            return Outcome::Unknown("split overflow".into());
        };
        let mut kids = Vec::with_capacity(2);
        let mut unknown: Option<String> = None;
        for side in [lin.clone(), neg] {
            let mut st2 = st.clone();
            st2.lits.push(Fact::ge(side));
            match self.search(st2) {
                Outcome::Unsat(n) => kids.push(n),
                Outcome::Sat(m) => return Outcome::Sat(m),
                Outcome::Unknown(r) => {
                    if unknown.is_none() {
                        unknown = Some(r);
                    }
                    kids.push(Node::Leaf(vec![]));
                }
            }
        }
        match unknown {
            Some(r) => Outcome::Unknown(r),
            None => Outcome::Unsat(Node::Split { lin, kids }),
        }
    }

    fn mul_lin(&self, a: &Lin, b: &Lin) -> Option<Lin> {
        let mut acc = Lin::constant(a.k.checked_mul(b.k)?);
        for &(u, cu) in &a.terms {
            for &(v, cv) in &b.terms {
                let p = *self.prod_map.get(&(u.min(v), u.max(v)))?;
                acc = acc.add(&Lin::var(p).scale(cu.checked_mul(cv)?)?)?;
            }
            acc = acc.add(&Lin::var(u).scale(cu.checked_mul(b.k)?)?)?;
        }
        for &(v, cv) in &b.terms {
            acc = acc.add(&Lin::var(v).scale(cv.checked_mul(a.k)?)?)?;
        }
        Some(acc)
    }

    fn theory(&mut self, lits: &[Fact]) -> Theory {
        let n = lits.len();
        let mut tb = TheoryBuf {
            facts: lits.to_vec(),
            steps: Vec::new(),
            n_lits: n,
        };
        for (i, lit) in lits.iter().enumerate() {
            if lit.contradictory() {
                tb.derive(Step::Comb(vec![(i, 1)]), lit.clone());
                return Theory::Unsat(tb.steps);
            }
        }
        // O(n) fast-path Farkas certificate synthesis:
        // 1. Conflicting single-variable bounds (e.g. `x >= 5` and `x <= 3`).
        // 2. Direct opposite multi-variable inequalities (`T + k1 >= 0` and `-T + k2 >= 0` with `k1 + k2 < 0`).
        {
            let mut unit_lo: HashMap<Var, (i128, BoundRef)> = HashMap::new();
            let mut unit_hi: HashMap<Var, (i128, BoundRef)> = HashMap::new();
            for (i, f) in lits.iter().enumerate() {
                if f.lin.terms.len() == 1 {
                    let (v, c) = f.lin.terms[0];
                    let k = f.lin.k;
                    if c == 1 {
                        let b = -k;
                        if unit_lo.get(&v).is_none_or(|(cur, _)| b > *cur) {
                            unit_lo.insert(v, (b, BoundRef::Direct(i)));
                        }
                        if f.eq && unit_hi.get(&v).is_none_or(|(cur, _)| b < *cur) {
                            unit_hi.insert(v, (b, BoundRef::Negate(i)));
                        }
                    } else if c == -1 {
                        let b = k;
                        if unit_hi.get(&v).is_none_or(|(cur, _)| b < *cur) {
                            unit_hi.insert(v, (b, BoundRef::Direct(i)));
                        }
                        if f.eq && unit_lo.get(&v).is_none_or(|(cur, _)| b > *cur) {
                            unit_lo.insert(v, (b, BoundRef::Negate(i)));
                        }
                    }
                    if let (Some(&(lo_v, lo_ref)), Some(&(hi_v, hi_ref))) =
                        (unit_lo.get(&v), unit_hi.get(&v))
                    {
                        if lo_v > hi_v {
                            if let (Some(li), Some(hi_idx)) =
                                (tb.get_bound_fact(lo_ref), tb.get_bound_fact(hi_ref))
                            {
                                if let Some(sum) = tb.facts[li].lin.add(&tb.facts[hi_idx].lin) {
                                    tb.derive(
                                        Step::Comb(vec![(li, 1), (hi_idx, 1)]),
                                        Fact::ge(sum),
                                    );
                                    let final_idx = tb.facts.len() - 1;
                                    return Theory::Unsat(prune(tb.n_lits, &tb.steps, final_idx));
                                }
                            }
                        }
                    }
                }
            }
            for i in 0..n {
                if lits[i].lin.terms.len() < 2 {
                    continue;
                }
                for j in (i + 1)..n {
                    if lits[i].lin.terms.len() != lits[j].lin.terms.len() {
                        continue;
                    }
                    let same = lits[i]
                        .lin
                        .terms
                        .iter()
                        .zip(&lits[j].lin.terms)
                        .all(|(&(v1, c1), &(v2, c2))| v1 == v2 && c1 == c2);
                    let opp =
                        !same
                            && lits[i].lin.terms.iter().zip(&lits[j].lin.terms).all(
                                |(&(v1, c1), &(v2, c2))| v1 == v2 && c1.checked_neg() == Some(c2),
                            );
                    if opp {
                        if let Some(ksum) = lits[i].lin.k.checked_add(lits[j].lin.k) {
                            if ksum < 0 || ((lits[i].eq && lits[j].eq) && ksum != 0) {
                                let both_eq = lits[i].eq && lits[j].eq;
                                tb.derive(
                                    Step::Comb(vec![(i, 1), (j, 1)]),
                                    Fact {
                                        eq: both_eq,
                                        lin: Lin::constant(ksum),
                                    },
                                );
                                return Theory::Unsat(tb.steps);
                            }
                        }
                    } else if same && (lits[i].eq || lits[j].eq) {
                        // e.g. `T + k1 == 0` and `T + k2 >= 0` (negate eq so `-T - k1 + T + k2 = k2 - k1 < 0`)
                        let (eq_idx, other_idx) = if lits[i].eq { (i, j) } else { (j, i) };
                        if let Some(kdiff) = lits[other_idx].lin.k.checked_sub(lits[eq_idx].lin.k) {
                            let both_eq = lits[other_idx].eq;
                            if kdiff < 0 || (both_eq && kdiff != 0) {
                                tb.derive(
                                    Step::Comb(vec![(eq_idx, -1), (other_idx, 1)]),
                                    Fact {
                                        eq: both_eq,
                                        lin: Lin::constant(kdiff),
                                    },
                                );
                                return Theory::Unsat(tb.steps);
                            }
                        }
                    }
                }
            }
        }
        // McCormick envelopes for products whose result variable is constrained.
        let mut used = BTreeSet::new();
        for l in lits {
            used.extend(l.lin.vars());
        }
        for &(p, x, y) in self.prods {
            if !used.contains(&p) {
                continue;
            }
            let bx = tb.bounds_for(x);
            let by = if x == y { bx } else { tb.bounds_for(y) };
            let mut pairs = Vec::new();
            for fx in [bx.0, bx.1].into_iter().flatten() {
                for fy in [by.0, by.1].into_iter().flatten() {
                    pairs.push((fx, fy));
                }
            }
            for (fx, fy) in pairs {
                let (Some(lx), Some(ly)) = (tb.get_bound_fact(fx), tb.get_bound_fact(fy)) else {
                    continue;
                };
                let (ix, iy) = (lx, ly);
                if let Some(prod) = self.mul_lin(&tb.facts[ix].lin, &tb.facts[iy].lin) {
                    if super::lin::lin_in_bounds(&prod) {
                        tb.derive(Step::Mul(ix, iy), Fact::ge(prod));
                    }
                }
            }
        }
        // Products of a variable bound with a relational literal (e.g. `rate >= 0` times
        // `t - n >= 0` gives `rate*t - rate*n >= 0`): this is how congruence of products
        // under equal factors (`t == n ⇒ rate*t == rate*n`) is derived with plain `Mul`.
        if !self.prods.is_empty() {
            let mut extra = 0usize;
            let mut factor_vars: BTreeSet<Var> = BTreeSet::new();
            for &(_, x, y) in self.prods {
                factor_vars.insert(x);
                factor_vars.insert(y);
            }
            'outer: for &x in &factor_vars {
                let (lo, hi) = tb.bounds_for(x);
                let bounds: Vec<BoundRef> = [lo, hi].into_iter().flatten().collect();
                if bounds.is_empty() {
                    continue;
                }
                for (fi, f) in lits.iter().enumerate() {
                    if f.lin.terms.len() < 2 || f.lin.terms.len() > 3 || f.lin.coeff(x) != 0 {
                        continue;
                    }
                    if !f
                        .lin
                        .terms
                        .iter()
                        .all(|&(v, _)| self.prod_map.contains_key(&(x.min(v), x.max(v))))
                    {
                        continue;
                    }
                    let sides: Vec<usize> = if f.eq {
                        let neg = f.lin.neg();
                        let mut v = vec![fi];
                        if let Some(nl) = neg {
                            v.push(
                                tb.derive(Step::Comb(vec![(fi, -1)]), Fact { eq: true, lin: nl }),
                            );
                        }
                        v
                    } else {
                        vec![fi]
                    };
                    for &b in &bounds {
                        let Some(bi) = tb.get_bound_fact(b) else {
                            continue;
                        };
                        for &si in &sides {
                            if let Some(prod) = self.mul_lin(&tb.facts[bi].lin, &tb.facts[si].lin) {
                                if super::lin::lin_in_bounds(&prod) {
                                    tb.derive(Step::Mul(bi, si), Fact::ge(prod));
                                    extra += 1;
                                }
                            }
                        }
                    }
                    if extra > 256 {
                        break 'outer;
                    }
                }
            }
        }
        // Partition into variable-connected components.
        let total = tb.facts.len();
        let mut parent: HashMap<Var, Var> = HashMap::new();
        fn find(p: &mut HashMap<Var, Var>, v: Var) -> Var {
            let mut r = v;
            while let Some(&q) = p.get(&r) {
                if q == r {
                    break;
                }
                r = q;
            }
            let mut c = v;
            while let Some(&q) = p.get(&c) {
                if q == c {
                    break;
                }
                p.insert(c, r);
                c = q;
            }
            r
        }
        for i in 0..total {
            let vs: Vec<Var> = tb.facts[i].lin.vars().collect();
            for &v in &vs {
                parent.entry(v).or_insert(v);
            }
            for w in vs.windows(2) {
                let (a, b) = (find(&mut parent, w[0]), find(&mut parent, w[1]));
                if a != b {
                    parent.insert(a, b);
                }
            }
        }
        let mut comps: BTreeMap<Var, Vec<usize>> = BTreeMap::new();
        for i in 0..total {
            if let Some(v) = tb.facts[i].lin.vars().next() {
                let r = find(&mut parent, v);
                comps.entry(r).or_default().push(i);
            }
        }
        let mut model = BTreeMap::new();
        let mut pending_split: Option<Lin> = None;
        let mut unknown: Option<String> = None;
        for (_, idxs) in comps {
            match fm(&mut tb, idxs, self.limits.max_fm_facts) {
                Fm::Unsat(last) => {
                    if tb.facts.len() - 1 != last || last < tb.n_lits {
                        tb.derive(Step::Comb(vec![(last, 1)]), tb.facts[last].clone());
                    }
                    let final_idx = tb.facts.len() - 1;
                    return Theory::Unsat(prune(tb.n_lits, &tb.steps, final_idx));
                }
                Fm::Sat(m) => model.extend(m),
                Fm::Split(l) => {
                    if pending_split.is_none() {
                        pending_split = Some(l);
                    }
                }
                Fm::Unknown(r) => {
                    if unknown.is_none() {
                        unknown = Some(r);
                    }
                }
            }
        }
        if let Some(l) = pending_split {
            return Theory::Split(l);
        }
        if let Some(r) = unknown {
            return Theory::Unknown(r);
        }
        for l in lits {
            let Some(v) = l.lin.eval(&model) else {
                return Theory::Unknown("model overflow".into());
            };
            let ok = if l.eq { v == 0 } else { v >= 0 };
            if !ok {
                return Theory::Unknown("model construction failed".into());
            }
        }
        Theory::Sat(model)
    }
}

struct TheoryBuf {
    facts: Vec<Fact>,
    steps: Vec<Step>,
    n_lits: usize,
}

#[derive(Clone, Copy)]
enum BoundRef {
    /// Fact index with exact shape `x - c >= 0` (lower) or `c - x >= 0` (upper).
    Direct(usize),
    /// Equality fact `±x + k == 0` that must be negated to the needed orientation.
    Negate(usize),
}

impl TheoryBuf {
    fn derive(&mut self, step: Step, fact: Fact) -> usize {
        self.steps.push(step);
        self.facts.push(fact);
        self.facts.len() - 1
    }

    /// Tightest literal lower/upper bound facts for `x`.
    fn bounds_for(&self, x: Var) -> (Option<BoundRef>, Option<BoundRef>) {
        let mut lo: Option<(i128, BoundRef)> = None;
        let mut hi: Option<(i128, BoundRef)> = None;
        for (i, f) in self.facts.iter().enumerate() {
            if f.lin.terms.len() != 1 || f.lin.terms[0].0 != x {
                continue;
            }
            let c = f.lin.terms[0].1;
            let k = f.lin.k;
            // c*x + k >= 0 (or == 0)
            if c == 1 {
                let b = -k; // x >= b
                if lo.is_none_or(|(v, _)| b > v) {
                    lo = Some((b, BoundRef::Direct(i)));
                }
                if f.eq && hi.is_none_or(|(v, _)| b < v) {
                    hi = Some((b, BoundRef::Negate(i)));
                }
            } else if c == -1 {
                let b = k; // x <= b
                if hi.is_none_or(|(v, _)| b < v) {
                    hi = Some((b, BoundRef::Direct(i)));
                }
                if f.eq && lo.is_none_or(|(v, _)| b > v) {
                    lo = Some((b, BoundRef::Negate(i)));
                }
            }
        }
        (lo.map(|x| x.1), hi.map(|x| x.1))
    }

    fn get_bound_fact(&mut self, r: BoundRef) -> Option<usize> {
        match r {
            BoundRef::Direct(i) => Some(i),
            BoundRef::Negate(i) => {
                let lin = self.facts[i].lin.neg()?;
                Some(self.derive(Step::Comb(vec![(i, -1)]), Fact { eq: true, lin }))
            }
        }
    }

    /// Integer-normalises a fact (gcd tightening); returns the (possibly new) index.
    fn normalize(&mut self, idx: usize) -> usize {
        let f = &self.facts[idx];
        let g = f.lin.terms.iter().fold(0i128, |g, t| gcd(g, t.1));
        if g <= 1 {
            return idx;
        }
        let eq = f.eq;
        let terms: Vec<(Var, i128)> = f.lin.terms.iter().map(|&(v, c)| (v, c / g)).collect();
        let k = f.lin.k;
        let nf = if eq {
            if k % g != 0 {
                Fact::ge(Lin::constant(-1))
            } else {
                Fact {
                    eq: true,
                    lin: Lin { terms, k: k / g },
                }
            }
        } else {
            match floor_div(k, g) {
                Some(kk) => Fact::ge(Lin { terms, k: kk }),
                None => return idx,
            }
        };
        self.derive(Step::Tighten(idx), nf)
    }
}

enum Fm {
    Unsat(usize),
    Sat(BTreeMap<Var, i128>),
    Split(Lin),
    Unknown(String),
}

fn fm(tb: &mut TheoryBuf, input: Vec<usize>, limit: usize) -> Fm {
    let mut cur: Vec<usize> = input.into_iter().map(|i| tb.normalize(i)).collect();
    let mut stages: Vec<(Var, Vec<usize>)> = Vec::new();
    loop {
        // Contradictions, trivial facts, and duplicate pruning.
        let mut best_ge: HashMap<Vec<(Var, i128)>, usize> = HashMap::new();
        let mut best_eq: HashMap<Vec<(Var, i128)>, usize> = HashMap::new();
        let mut next = Vec::with_capacity(cur.len());
        for &i in &cur {
            let f = &tb.facts[i];
            if f.lin.terms.is_empty() {
                if f.contradictory() {
                    return Fm::Unsat(i);
                }
                continue;
            }
            if f.eq {
                if let Some(&j) = best_eq.get(&f.lin.terms) {
                    if tb.facts[j].lin.k != f.lin.k {
                        let k = tb.facts[i].lin.k - tb.facts[j].lin.k;
                        let idx = tb.derive(
                            Step::Comb(vec![(i, 1), (j, -1)]),
                            Fact {
                                eq: true,
                                lin: Lin::constant(k),
                            },
                        );
                        return Fm::Unsat(idx);
                    }
                    continue;
                }
                best_eq.insert(f.lin.terms.clone(), i);
                next.push(i);
            } else {
                match best_ge.get(&f.lin.terms) {
                    Some(&j) if tb.facts[j].lin.k <= f.lin.k => {}
                    _ => {
                        best_ge.insert(f.lin.terms.clone(), i);
                    }
                }
            }
        }
        next.extend(best_ge.values().copied());
        next.sort_unstable();
        cur = next;
        if cur.len() > limit {
            return Fm::Unknown("Fourier–Motzkin fact budget exhausted".into());
        }
        let mut vars: BTreeSet<Var> = BTreeSet::new();
        for &i in &cur {
            vars.extend(tb.facts[i].lin.vars());
        }
        if vars.is_empty() {
            break;
        }
        // Choose an equality to substitute (unit coefficient preferred).
        let mut eq_choice: Option<(usize, Var, i128)> = None;
        for &i in &cur {
            let f = &tb.facts[i];
            if !f.eq {
                continue;
            }
            for &(v, c) in &f.lin.terms {
                let better = match eq_choice {
                    None => true,
                    Some((_, _, bc)) => c.abs() == 1 && bc.abs() != 1,
                };
                if better {
                    eq_choice = Some((i, v, c));
                }
            }
        }
        if let Some((e, v, c)) = eq_choice {
            let involved: Vec<usize> = cur
                .iter()
                .copied()
                .filter(|&i| tb.facts[i].lin.coeff(v) != 0)
                .collect();
            stages.push((v, involved.clone()));
            let mut nc: Vec<usize> = cur
                .iter()
                .copied()
                .filter(|&i| tb.facts[i].lin.coeff(v) == 0)
                .collect();
            for f in involved {
                if f == e {
                    continue;
                }
                let d = tb.facts[f].lin.coeff(v);
                let mf = c.abs();
                let me = -d * c.signum();
                let (Some(a), Some(b)) = (tb.facts[f].lin.scale(mf), tb.facts[e].lin.scale(me))
                else {
                    return Fm::Unknown("arithmetic overflow".into());
                };
                let Some(sum) = a.add(&b) else {
                    return Fm::Unknown("arithmetic overflow".into());
                };
                let eq = tb.facts[f].eq;
                let idx = tb.derive(Step::Comb(vec![(f, mf), (e, me)]), Fact { eq, lin: sum });
                let idx = tb.normalize(idx);
                nc.push(idx);
            }
            cur = nc;
            continue;
        }
        // Pure Fourier–Motzkin on the cheapest variable.
        let mut best: Option<(Var, usize)> = None;
        for &v in &vars {
            let (mut p, mut q) = (0usize, 0usize);
            for &i in &cur {
                let c = tb.facts[i].lin.coeff(v);
                if c > 0 {
                    p += 1;
                } else if c < 0 {
                    q += 1;
                }
            }
            let cost = (p * q).saturating_sub(p + q);
            if best.is_none_or(|(_, bc)| cost < bc) {
                best = Some((v, cost));
            }
        }
        let Some((v, _)) = best else { break };
        let pos: Vec<usize> = cur
            .iter()
            .copied()
            .filter(|&i| tb.facts[i].lin.coeff(v) > 0)
            .collect();
        let neg: Vec<usize> = cur
            .iter()
            .copied()
            .filter(|&i| tb.facts[i].lin.coeff(v) < 0)
            .collect();
        let mut involved = pos.clone();
        involved.extend(neg.iter().copied());
        stages.push((v, involved));
        let mut nc: Vec<usize> = cur
            .iter()
            .copied()
            .filter(|&i| tb.facts[i].lin.coeff(v) == 0)
            .collect();
        if pos.len() * neg.len() + nc.len() > limit {
            return Fm::Unknown("Fourier–Motzkin fact budget exhausted".into());
        }
        for &p in &pos {
            for &q in &neg {
                let a = tb.facts[p].lin.coeff(v);
                let b = -tb.facts[q].lin.coeff(v);
                let g = gcd(a, b);
                let (mp, mq) = (b / g, a / g);
                let (Some(x), Some(y)) = (tb.facts[p].lin.scale(mp), tb.facts[q].lin.scale(mq))
                else {
                    return Fm::Unknown("arithmetic overflow".into());
                };
                let Some(sum) = x.add(&y) else {
                    return Fm::Unknown("arithmetic overflow".into());
                };
                let idx = tb.derive(Step::Comb(vec![(p, mp), (q, mq)]), Fact::ge(sum));
                let idx = tb.normalize(idx);
                if tb.facts[idx].contradictory() {
                    return Fm::Unsat(idx);
                }
                nc.push(idx);
            }
        }
        cur = nc;
    }
    // Back-substitution: build an integer model or request a branch-and-bound split.
    let mut model: BTreeMap<Var, i128> = BTreeMap::new();
    for (v, fs) in stages.iter().rev() {
        let mut lo: Option<i128> = None;
        let mut hi: Option<i128> = None;
        for &i in fs {
            let f = &tb.facts[i];
            let c = f.lin.coeff(*v);
            let mut r = f.lin.k;
            for &(u, cu) in &f.lin.terms {
                if u == *v {
                    continue;
                }
                let Some(t) = cu.checked_mul(*model.get(&u).unwrap_or(&0)) else {
                    return Fm::Unknown("model overflow".into());
                };
                let Some(rr) = r.checked_add(t) else {
                    return Fm::Unknown("model overflow".into());
                };
                r = rr;
            }
            // c*v + r (>= | ==) 0
            if f.eq {
                if r % c != 0 {
                    let Some(fl) = floor_div(-r, c) else {
                        return Fm::Unknown("model overflow".into());
                    };
                    return match Lin::var(*v).add_k(-fl - 1) {
                        Some(l) => Fm::Split(l),
                        None => Fm::Unknown("model overflow".into()),
                    };
                }
                let val = -r / c;
                lo = Some(lo.map_or(val, |x| x.max(val)));
                hi = Some(hi.map_or(val, |x| x.min(val)));
            } else if c > 0 {
                let Some(b) = ceil_div(-r, c) else {
                    return Fm::Unknown("model overflow".into());
                };
                lo = Some(lo.map_or(b, |x| x.max(b)));
            } else {
                let Some(b) = floor_div(r, -c) else {
                    return Fm::Unknown("model overflow".into());
                };
                hi = Some(hi.map_or(b, |x| x.min(b)));
            }
        }
        let val = match (lo, hi) {
            (Some(l), Some(h)) if l > h => {
                return match Lin::var(*v).add_k(-h - 1) {
                    Some(lin) => Fm::Split(lin),
                    None => Fm::Unknown("model overflow".into()),
                };
            }
            (Some(l), Some(h)) => 0i128.clamp(l, h),
            (Some(l), None) => l.max(0),
            (None, Some(h)) => h.min(0),
            (None, None) => 0,
        };
        model.insert(*v, val);
    }
    Fm::Sat(model)
}

/// Keeps only the derivation steps the final contradiction depends on, renumbering.
fn prune(n_lits: usize, steps: &[Step], final_idx: usize) -> Vec<Step> {
    let mut needed = vec![false; steps.len()];
    let mut stack = vec![final_idx];
    while let Some(i) = stack.pop() {
        if i < n_lits {
            continue;
        }
        let s = i - n_lits;
        if needed[s] {
            continue;
        }
        needed[s] = true;
        match &steps[s] {
            Step::Comb(v) => stack.extend(v.iter().map(|x| x.0)),
            Step::Tighten(a) => stack.push(*a),
            Step::Mul(a, b) => {
                stack.push(*a);
                stack.push(*b);
            }
        }
    }
    let mut remap = vec![usize::MAX; steps.len()];
    let mut out = Vec::new();
    let map = |i: usize, remap: &Vec<usize>| -> usize {
        if i < n_lits {
            i
        } else {
            remap[i - n_lits]
        }
    };
    for (s, step) in steps.iter().enumerate() {
        if !needed[s] {
            continue;
        }
        let ns = match step {
            Step::Comb(v) => Step::Comb(v.iter().map(|&(i, c)| (map(i, &remap), c)).collect()),
            Step::Tighten(a) => Step::Tighten(map(*a, &remap)),
            Step::Mul(a, b) => Step::Mul(map(*a, &remap), map(*b, &remap)),
        };
        remap[s] = n_lits + out.len();
        out.push(ns);
    }
    out
}

// ---------------------------------------------------------------------------------------
// Certificate serialisation
// ---------------------------------------------------------------------------------------

pub fn encode_node(n: &Node, out: &mut String) {
    match n {
        Node::Or { idx, kids } => {
            out.push_str(&format!("10 {idx} {}", kids.len()));
            for k in kids {
                out.push('\n');
                encode_node(k, out);
            }
        }
        Node::Split { lin, kids } => {
            out.push_str("11 ");
            super::lin::encode_lin(lin, out);
            for k in kids {
                out.push('\n');
                encode_node(k, out);
            }
        }
        Node::Leaf(steps) => {
            out.push_str(&format!("12 {}", steps.len()));
            for s in steps {
                match s {
                    Step::Comb(v) => {
                        out.push_str(&format!(" 20 {}", v.len()));
                        for (i, c) in v {
                            out.push_str(&format!(" {i} {c}"));
                        }
                    }
                    Step::Tighten(a) => out.push_str(&format!(" 21 {a}")),
                    Step::Mul(a, b) => out.push_str(&format!(" 22 {a} {b}")),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(x: Var) -> Lin {
        Lin::var(x)
    }

    #[test]
    fn simple_unsat_and_sat() {
        // x >= 5, x <= 3
        let f = vec![
            F::ge(v(0).add_k(-5).unwrap()),
            F::ge(v(0).neg().unwrap().add_k(3).unwrap()),
        ];
        assert!(matches!(
            solve(&f, &[], Limits::default()),
            Outcome::Unsat(_)
        ));
        let g = vec![F::ge(v(0).add_k(-5).unwrap())];
        match solve(&g, &[], Limits::default()) {
            Outcome::Sat(m) => assert!(m[&0] >= 5),
            o => panic!("{o:?}"),
        }
    }

    #[test]
    fn integer_gap_needs_tightening() {
        // 2x == 1 has no integer solution
        let f = vec![F::eq(v(0).scale(2).unwrap().add_k(-1).unwrap())];
        assert!(matches!(
            solve(&f, &[], Limits::default()),
            Outcome::Unsat(_)
        ));
        // 1 <= 3x <= 2
        let g = vec![
            F::ge(v(0).scale(3).unwrap().add_k(-1).unwrap()),
            F::ge(v(0).scale(-3).unwrap().add_k(2).unwrap()),
        ];
        assert!(matches!(
            solve(&g, &[], Limits::default()),
            Outcome::Unsat(_)
        ));
    }

    #[test]
    fn disjunction_split() {
        // (x == 1 || x == 3) && x == 2
        let f = vec![
            F::or(vec![
                F::eq(v(0).add_k(-1).unwrap()),
                F::eq(v(0).add_k(-3).unwrap()),
            ]),
            F::eq(v(0).add_k(-2).unwrap()),
        ];
        assert!(matches!(
            solve(&f, &[], Limits::default()),
            Outcome::Unsat(_)
        ));
    }

    #[test]
    fn mccormick_product_bound() {
        // 0<=x<=10, 0<=y<=10, p = x*y, p >= 101 -> unsat
        let f = vec![
            F::ge(v(0)),
            F::ge(v(0).neg().unwrap().add_k(10).unwrap()),
            F::ge(v(1)),
            F::ge(v(1).neg().unwrap().add_k(10).unwrap()),
            F::ge(v(2).add_k(-101).unwrap()),
        ];
        assert!(matches!(
            solve(&f, &[(2, 0, 1)], Limits::default()),
            Outcome::Unsat(_)
        ));
    }
}
