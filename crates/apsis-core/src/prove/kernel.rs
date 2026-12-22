//! Independent proof-certificate kernel (`.apc` checker).
//!
//! This module deliberately shares **no code** with the solver: it has its own parser,
//! its own sparse linear-form arithmetic, and its own proof-rule semantics, so that an
//! error in the VC solver cannot validate itself. It is ~300 lines and is the only
//! component that must be trusted for the claim "this VC is unsatisfiable".
//! A second, self-hosted implementation of the same rules lives in
//! `selfhost/proof_kernel.apsis`.
//!
//! ## Format (whitespace-separated signed integers; `#` starts a comment line)
//! ```text
//! 4150431 1 <n_obligations>
//! per obligation:  <id> <status 1=proved|0=open> <n_prods> (<p> <x> <y>)*
//!                  <n_formulas> <formula>*  [<node> if status == 1]
//! formula := 1 <lin>  (lin >= 0) | 2 <lin> (lin == 0) | 3 n f* (and) | 4 n f* (or) | 5 | 6
//! lin     := <n_terms> (<var> <coeff>)* <const>
//! node    := 10 <pending_idx> <n> node*            (case split over a disjunction)
//!          | 11 <lin> node node                     (lin >= 0  |  -lin-1 >= 0)
//!          | 12 <n_steps> step*                     (leaf; last fact must be absurd)
//! step    := 20 <n> (<fact> <coeff>)* | 21 <fact> | 22 <fact> <fact>
//! ```

use std::collections::{BTreeMap, HashMap};

pub const MAGIC: i128 = 4150431;

type KLin = (BTreeMap<u32, i128>, i128);

#[derive(Clone)]
enum KF {
    Ge(KLin),
    Eq(KLin),
    And(Vec<KF>),
    Or(Vec<KF>),
    True,
    False,
}

#[derive(Clone)]
struct KFact {
    eq: bool,
    lin: KLin,
}

struct Toks {
    v: Vec<i128>,
    pos: usize,
}

impl Toks {
    fn next(&mut self) -> Result<i128, String> {
        let x = self
            .v
            .get(self.pos)
            .copied()
            .ok_or_else(|| "unexpected end of certificate".to_string())?;
        self.pos += 1;
        Ok(x)
    }
    fn usize(&mut self) -> Result<usize, String> {
        let x = self.next()?;
        if !(0..=50_000_000).contains(&x) {
            return Err(format!("count/index out of range: {x}"));
        }
        Ok(x as usize)
    }
    fn var(&mut self) -> Result<u32, String> {
        let x = self.next()?;
        u32::try_from(x).map_err(|_| format!("bad variable id {x}"))
    }
}

fn tokenize(src: &str) -> Result<Vec<i128>, String> {
    let mut out = Vec::new();
    for line in src.lines() {
        let line = match line.find('#') {
            Some(i) => &line[..i],
            None => line,
        };
        for t in line.split_whitespace() {
            out.push(
                t.parse::<i128>()
                    .map_err(|_| format!("non-integer token `{t}`"))?,
            );
        }
    }
    Ok(out)
}

fn read_lin(t: &mut Toks) -> Result<KLin, String> {
    let n = t.usize()?;
    let mut m = BTreeMap::new();
    for _ in 0..n {
        let v = t.var()?;
        let c = t.next()?;
        if c != 0 {
            let e = m.entry(v).or_insert(0i128);
            *e = e.checked_add(c).ok_or("overflow")?;
            if *e == 0 {
                m.remove(&v);
            }
        }
    }
    Ok((m, t.next()?))
}

fn read_formula(t: &mut Toks, depth: usize) -> Result<KF, String> {
    if depth > 10_000 {
        return Err("formula nesting too deep".into());
    }
    Ok(match t.next()? {
        1 => KF::Ge(read_lin(t)?),
        2 => KF::Eq(read_lin(t)?),
        3 | 4 => {
            let tag_and = t.v[t.pos - 1] == 3;
            let n = t.usize()?;
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                v.push(read_formula(t, depth + 1)?);
            }
            if tag_and {
                KF::And(v)
            } else {
                KF::Or(v)
            }
        }
        5 => KF::True,
        6 => KF::False,
        x => return Err(format!("bad formula tag {x}")),
    })
}

fn absurd() -> KFact {
    KFact {
        eq: false,
        lin: (BTreeMap::new(), -1),
    }
}

#[derive(Clone)]
struct KState {
    lits: Vec<KFact>,
    pending: Vec<(Vec<KF>, bool)>,
}

fn kflatten(f: &KF, st: &mut KState) {
    match f {
        KF::True => {}
        KF::False => st.lits.push(absurd()),
        KF::Ge(l) => st.lits.push(KFact {
            eq: false,
            lin: l.clone(),
        }),
        KF::Eq(l) => st.lits.push(KFact {
            eq: true,
            lin: l.clone(),
        }),
        KF::And(v) => v.iter().for_each(|x| kflatten(x, st)),
        KF::Or(v) => match v.len() {
            0 => st.lits.push(absurd()),
            1 => kflatten(&v[0], st),
            _ => st.pending.push((v.clone(), false)),
        },
    }
}

fn lin_axpy(acc: &mut KLin, c: i128, x: &KLin) -> Result<(), String> {
    for (&v, &a) in &x.0 {
        let e = acc.0.entry(v).or_insert(0);
        *e = e
            .checked_add(a.checked_mul(c).ok_or("overflow")?)
            .ok_or("overflow")?;
        if *e == 0 {
            acc.0.remove(&v);
        }
    }
    acc.1 = acc
        .1
        .checked_add(x.1.checked_mul(c).ok_or("overflow")?)
        .ok_or("overflow")?;
    Ok(())
}

fn kgcd(a: i128, b: i128) -> i128 {
    let (mut a, mut b) = (a.unsigned_abs(), b.unsigned_abs());
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a as i128
}

fn kfloor(a: i128, b: i128) -> i128 {
    let q = a / b;
    if a % b != 0 && ((a < 0) != (b < 0)) {
        q - 1
    } else {
        q
    }
}

struct Ctx {
    prods: HashMap<(u32, u32), u32>,
}

fn check_leaf(t: &mut Toks, ctx: &Ctx, lits: &[KFact]) -> Result<(), String> {
    let n = t.usize()?;
    if n == 0 {
        return Err("empty leaf".into());
    }
    let mut facts: Vec<KFact> = lits.to_vec();
    for _ in 0..n {
        let f = match t.next()? {
            20 => {
                let m = t.usize()?;
                if m == 0 {
                    return Err("empty combination".into());
                }
                let mut acc: KLin = (BTreeMap::new(), 0);
                let mut all_eq = true;
                for _ in 0..m {
                    let i = t.usize()?;
                    let c = t.next()?;
                    let fi = facts.get(i).ok_or("fact index out of range")?;
                    if c == 0 || (!fi.eq && c < 0) {
                        return Err(format!("illegal multiplier {c} on fact {i}"));
                    }
                    all_eq &= fi.eq;
                    let lin = fi.lin.clone();
                    lin_axpy(&mut acc, c, &lin)?;
                }
                KFact {
                    eq: all_eq,
                    lin: acc,
                }
            }
            21 => {
                let i = t.usize()?;
                let fi = facts.get(i).ok_or("fact index out of range")?.clone();
                let g = fi.lin.0.values().fold(0i128, |g, &c| kgcd(g, c));
                if g <= 1 {
                    return Err("tighten without common divisor".into());
                }
                let terms: BTreeMap<u32, i128> =
                    fi.lin.0.iter().map(|(&v, &c)| (v, c / g)).collect();
                if fi.eq {
                    if fi.lin.1 % g != 0 {
                        absurd()
                    } else {
                        KFact {
                            eq: true,
                            lin: (terms, fi.lin.1 / g),
                        }
                    }
                } else {
                    KFact {
                        eq: false,
                        lin: (terms, kfloor(fi.lin.1, g)),
                    }
                }
            }
            22 => {
                let a = facts
                    .get(t.usize()?)
                    .ok_or("fact index out of range")?
                    .clone();
                let b = facts
                    .get(t.usize()?)
                    .ok_or("fact index out of range")?
                    .clone();
                // a >= 0 and b >= 0 (equalities imply >=) => a*b >= 0
                let mut acc: KLin = (
                    BTreeMap::new(),
                    a.lin.1.checked_mul(b.lin.1).ok_or("overflow")?,
                );
                for (&u, &cu) in &a.lin.0 {
                    for (&v, &cv) in &b.lin.0 {
                        let p = *ctx
                            .prods
                            .get(&(u.min(v), u.max(v)))
                            .ok_or("product of undeclared variable pair")?;
                        let mut one = BTreeMap::new();
                        one.insert(p, 1);
                        lin_axpy(&mut acc, cu.checked_mul(cv).ok_or("overflow")?, &(one, 0))?;
                    }
                    let mut one = BTreeMap::new();
                    one.insert(u, 1);
                    lin_axpy(
                        &mut acc,
                        cu.checked_mul(b.lin.1).ok_or("overflow")?,
                        &(one, 0),
                    )?;
                }
                for (&v, &cv) in &b.lin.0 {
                    let mut one = BTreeMap::new();
                    one.insert(v, 1);
                    lin_axpy(
                        &mut acc,
                        cv.checked_mul(a.lin.1).ok_or("overflow")?,
                        &(one, 0),
                    )?;
                }
                KFact {
                    eq: false,
                    lin: acc,
                }
            }
            x => return Err(format!("bad step tag {x}")),
        };
        facts.push(f);
    }
    let last = facts.last().ok_or("no facts")?;
    let ok = last.lin.0.is_empty()
        && if last.eq {
            last.lin.1 != 0
        } else {
            last.lin.1 < 0
        };
    if ok {
        Ok(())
    } else {
        Err("leaf does not end in a contradiction".into())
    }
}

fn check_node(t: &mut Toks, ctx: &Ctx, st: KState, depth: usize) -> Result<(), String> {
    if depth > 4096 {
        return Err("proof tree too deep".into());
    }
    match t.next()? {
        10 => {
            let idx = t.usize()?;
            let n = t.usize()?;
            let (disj, removed) = st.pending.get(idx).ok_or("pending index out of range")?;
            if *removed || disj.len() != n {
                return Err("disjunction split mismatch".into());
            }
            let disj = disj.clone();
            for d in &disj {
                let mut s2 = st.clone();
                s2.pending[idx].1 = true;
                kflatten(d, &mut s2);
                check_node(t, ctx, s2, depth + 1)?;
            }
            Ok(())
        }
        11 => {
            let lin = read_lin(t)?;
            let mut neg: KLin = (BTreeMap::new(), -1);
            lin_axpy(&mut neg, -1, &lin)?;
            for side in [lin, neg] {
                let mut s2 = st.clone();
                s2.lits.push(KFact {
                    eq: false,
                    lin: side,
                });
                check_node(t, ctx, s2, depth + 1)?;
            }
            Ok(())
        }
        12 => check_leaf(t, ctx, &st.lits),
        x => Err(format!("bad node tag {x}")),
    }
}

#[derive(Debug, Clone, Default)]
pub struct KernelReport {
    pub total: usize,
    pub proved_checked: usize,
    pub open: usize,
}

/// Checks every proof in a certificate. Returns an error on the first invalid proof.
pub fn check_certificate(src: &str) -> Result<KernelReport, String> {
    let mut t = Toks {
        v: tokenize(src)?,
        pos: 0,
    };
    if t.next()? != MAGIC {
        return Err("not an Apsis proof certificate (bad magic)".into());
    }
    if t.next()? != 1 {
        return Err("unsupported certificate version".into());
    }
    let n = t.usize()?;
    let mut rep = KernelReport {
        total: n,
        ..Default::default()
    };
    for _ in 0..n {
        let id = t.next()?;
        let status = t.next()?;
        let np = t.usize()?;
        let mut prods = HashMap::new();
        for _ in 0..np {
            let p = t.var()?;
            let x = t.var()?;
            let y = t.var()?;
            prods.insert((x.min(y), x.max(y)), p);
        }
        let nf = t.usize()?;
        let mut st = KState {
            lits: Vec::new(),
            pending: Vec::new(),
        };
        for _ in 0..nf {
            let f = read_formula(&mut t, 0)?;
            kflatten(&f, &mut st);
        }
        match status {
            1 => {
                check_node(&mut t, &Ctx { prods }, st, 0)
                    .map_err(|e| format!("obligation #{id}: {e}"))?;
                rep.proved_checked += 1;
            }
            0 => rep.open += 1,
            x => return Err(format!("obligation #{id}: bad status {x}")),
        }
    }
    if t.pos != t.v.len() {
        return Err("trailing data after last obligation".into());
    }
    Ok(rep)
}

/// Splits a certificate into per-obligation VC fingerprints (`id -> formula tokens`),
/// used by `apsis prove --replay` to confirm a certificate still matches the source.
pub fn obligation_fingerprints(src: &str) -> Result<Vec<String>, String> {
    let mut t = Toks {
        v: tokenize(src)?,
        pos: 0,
    };
    if t.next()? != MAGIC || t.next()? != 1 {
        return Err("bad certificate header".into());
    }
    let n = t.usize()?;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let _id = t.next()?;
        let status = t.next()?;
        let start = t.pos;
        let np = t.usize()?;
        t.pos += 3 * np;
        let nf = t.usize()?;
        for _ in 0..nf {
            read_formula(&mut t, 0)?;
        }
        let fp: Vec<String> = t.v[start..t.pos].iter().map(|x| x.to_string()).collect();
        out.push(fp.join(" "));
        if status == 1 {
            skip_node(&mut t)?;
        }
    }
    Ok(out)
}

fn skip_node(t: &mut Toks) -> Result<(), String> {
    match t.next()? {
        10 => {
            let _ = t.usize()?;
            let n = t.usize()?;
            for _ in 0..n {
                skip_node(t)?;
            }
        }
        11 => {
            read_lin(t)?;
            skip_node(t)?;
            skip_node(t)?;
        }
        12 => {
            let n = t.usize()?;
            for _ in 0..n {
                match t.next()? {
                    20 => {
                        let m = t.usize()?;
                        t.pos += 2 * m;
                    }
                    21 => t.pos += 1,
                    22 => t.pos += 2,
                    x => return Err(format!("bad step tag {x}")),
                }
            }
        }
        x => return Err(format!("bad node tag {x}")),
    }
    Ok(())
}
