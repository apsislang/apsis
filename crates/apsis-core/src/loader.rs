//! Embedded `std.*` Modular Standard Library & Multi-File Workspace `import` Resolver.
//!
//! Resolves `import std.units.{...}`, `import std.space.{...}`, `import std.quantum.{...}`,
//! `import std.nn.{...}`, `import std.bio.{...}`, and relative workspace `.apsis` modules
//! with deterministic cycle detection and zero external package-registry dependencies.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use crate::ast::{Item, Module};
use crate::diag::{Diagnostic, Span};
use crate::parse_source;

/// Returns built-in Apsis source text for embedded `std.*` modules.
pub fn builtin_std_module(path: &[String]) -> Option<&'static str> {
    let key = path.join(".");
    match key.as_str() {
        "std.units" => Some(
            r#"
            unit m
            unit s
            unit ms
            unit us
            unit kg
            unit A
            unit K
            unit V
            unit W
            unit J
            unit N
            unit Hz
            unit B
            unit rad
            "#,
        ),
        "std.space" => Some(
            r#"
            space World
            space Body
            space Camera
            space Lidar
            space Imu
            "#,
        ),
        "std.quantum" => Some(
            r#"
            unit rad
            "#,
        ),
        "std.nn" => Some(
            r#"
            fn relu_f64(x: f64) -> f64 {
                if x > 0.0 {
                    return x
                } else {
                    return 0.0
                }
            }
            fn leaky_relu_f64(x: f64, alpha: f64) -> f64 {
                if x > 0.0 {
                    return x
                } else {
                    return alpha * x
                }
            }
            fn mse_scalar_f64(pred: f64, target: f64) -> f64 {
                d := pred - target
                return d * d
            }
            fn huber_loss_f64(pred: f64, target: f64, delta: f64) -> f64 {
                mut d := pred - target
                if d < 0.0 { d = 0.0 - d }
                if d <= delta {
                    return 0.5 * d * d
                } else {
                    return delta * (d - 0.5 * delta)
                }
            }
            fn fast_sigmoid_f64(x: f64) -> f64 {
                mut ax := x
                if ax < 0.0 { ax = 0.0 - ax }
                return 0.5 * (x / (1.0 + ax) + 1.0)
            }
            "#,
        ),
        "std.math" => Some(
            r#"
            fn abs_f64(x: f64) -> f64 {
                if x < 0.0 { return 0.0 - x } else { return x }
            }
            fn abs_i64(x: i64) -> i64 {
                if x < 0 { return 0 - x } else { return x }
            }
            fn min_f64(a: f64, b: f64) -> f64 {
                if a < b { return a } else { return b }
            }
            fn max_f64(a: f64, b: f64) -> f64 {
                if a > b { return a } else { return b }
            }
            fn min_i64(a: i64, b: i64) -> i64 {
                if a < b { return a } else { return b }
            }
            fn max_i64(a: i64, b: i64) -> i64 {
                if a > b { return a } else { return b }
            }
            fn clamp_f64(x: f64, lo: f64, hi: f64) -> f64 {
                if x < lo { return lo }
                if x > hi { return hi }
                return x
            }
            fn clamp_i64(x: i64, lo: i64, hi: i64) -> i64 {
                if x < lo { return lo }
                if x > hi { return hi }
                return x
            }
            fn lerp_f64(a: f64, b: f64, t: f64) -> f64 {
                return a + (b - a) * t
            }
            fn sqrt_f64(x: f64) -> f64 {
                if x <= 0.0 { return 0.0 }
                mut g := x
                mut i := 0
                while i < 12 {
                    g = 0.5 * (g + x / g)
                    i = i + 1
                }
                return g
            }
            fn pow_i64(base: i64, exp: i64) -> i64 {
                mut acc := 1
                mut b := base
                mut e := exp
                while e > 0 {
                    if (e & 1) == 1 {
                        acc = acc * b
                    }
                    b = b * b
                    e = e >> 1
                }
                return acc
            }
            fn gcd_i64(a: i64, b: i64) -> i64 {
                mut x := abs_i64(a)
                mut y := abs_i64(b)
                while y != 0 {
                    t := x % y
                    x = y
                    y = t
                }
                return x
            }
            "#,
        ),
        "std.bits" => Some(
            r#"
            fn is_even(n: i64) -> bool {
                return (n & 1) == 0
            }
            fn is_odd(n: i64) -> bool {
                return (n & 1) != 0
            }
            fn get_bit(x: i64, bit: i64) -> i64 {
                return (x >> bit) & 1
            }
            fn set_bit(x: i64, bit: i64) -> i64 {
                return x | (1 << bit)
            }
            fn clear_bit(x: i64, bit: i64) -> i64 {
                return x & (x ^ (1 << bit))
            }
            fn toggle_bit(x: i64, bit: i64) -> i64 {
                return x ^ (1 << bit)
            }
            fn popcount_u64(x: i64) -> i64 {
                mut v := x
                mut count := 0
                while v != 0 {
                    count = count + (v & 1)
                    v = v >> 1
                }
                return count
            }
            fn align_up(n: i64, align: i64) -> i64 {
                rem := n % align
                if rem == 0 {
                    return n
                } else {
                    return n + (align - rem)
                }
            }
            "#,
        ),
        "std.crypto" => Some(
            r#"
            fn ct_select_i64(mask: i64, a: i64, b: i64) -> i64 {
                return b ^ ((a ^ b) & mask)
            }
            fn ct_is_zero_mask(x: i64) -> i64 {
                nz := (x | (0 - x)) >> 63
                return 0 - (1 - nz)
            }
            fn ct_eq_mask_i64(a: i64, b: i64) -> i64 {
                return ct_is_zero_mask(a ^ b)
            }
            fn ct_ne_mask_i64(a: i64, b: i64) -> i64 {
                return ct_eq_mask_i64(a, b) ^ (0 - 1)
            }
            fn rotl64(x: i64, r: i64) -> i64 {
                return (x << r) | (x >> (64 - r))
            }
            fn rotr64(x: i64, r: i64) -> i64 {
                return (x >> r) | (x << (64 - r))
            }
            fn ct_select_secret(mask: Secret[i64], a: Secret[i64], b: Secret[i64]) -> Secret[i64] {
                return b ^ ((a ^ b) & mask)
            }
            fn ct_eq_mask_secret(a: Secret[i64], b: Secret[i64]) -> Secret[i64] {
                diff := a ^ b
                nz := (diff | (0 - diff)) >> 63
                return 0 - (1 - nz)
            }
            fn rotl64_secret(x: Secret[i64], r: i64) -> Secret[i64] {
                return (x << r) | (x >> (64 - r))
            }
            fn rotr64_secret(x: Secret[i64], r: i64) -> Secret[i64] {
                return (x >> r) | (x << (64 - r))
            }
            // NIST FIPS 203 (ML-KEM) constant-time modular arithmetic over q = 3329
            // Zero branches, zero `/` or `%`, verified by Apsis `Secret[T]` isolation.
            fn mlkem_barrett_reduce(a: Secret[i64]) -> Secret[i64] {
                t := (a * secret(20158)) >> 26
                r := a - t * secret(3329)
                d := r - secret(3329)
                sel := secret(0) - (d >> 63)
                return ct_select_secret(sel, r, d)
            }
            fn mlkem_add_q(a: Secret[i64], b: Secret[i64]) -> Secret[i64] {
                s := a + b
                d := s - secret(3329)
                sel := secret(0) - (d >> 63)
                return ct_select_secret(sel, s, d)
            }
            fn mlkem_sub_q(a: Secret[i64], b: Secret[i64]) -> Secret[i64] {
                return mlkem_add_q(a + secret(3329) - b, secret(0))
            }
            fn mlkem_mul_q(a: Secret[i64], b: Secret[i64]) -> Secret[i64] {
                return mlkem_barrett_reduce(a * b)
            }
            fn mlkem_ntt_butterfly_lo(a: Secret[i64], b: Secret[i64], zeta: i64) -> Secret[i64] {
                t := mlkem_mul_q(b, secret(zeta))
                return mlkem_add_q(a, t)
            }
            fn mlkem_ntt_butterfly_hi(a: Secret[i64], b: Secret[i64], zeta: i64) -> Secret[i64] {
                t := mlkem_mul_q(b, secret(zeta))
                return mlkem_sub_q(a, t)
            }
            "#,
        ),
        "std.fin" => Some(
            r#"
            const BPS_SCALE: i64 = 10000
            const CENTS_PER_UNIT: i64 = 100
            fn apply_bps(amount: i64, bps: i64) -> i64 {
                return (amount * bps) / BPS_SCALE
            }
            fn net_after_fee_bps(gross: i64, fee_bps: i64) -> i64 {
                return gross - apply_bps(gross, fee_bps)
            }
            fn compound_bps(principal: i64, rate_bps: i64, periods: i64) -> i64 {
                mut acc: i64 = principal
                mut i: i64 = 0
                while i < periods {
                    acc = acc + apply_bps(acc, rate_bps)
                    i = i + 1
                }
                return acc
            }
            fn call_payoff_f64(spot: f64, strike: f64) -> f64 {
                diff := spot - strike
                if diff > 0.0 {
                    return diff
                }
                return 0.0
            }
            fn put_payoff_f64(spot: f64, strike: f64) -> f64 {
                diff := strike - spot
                if diff > 0.0 {
                    return diff
                }
                return 0.0
            }
            fn simple_yield_f64(start_val: f64, end_val: f64) -> f64 {
                return (end_val - start_val) / start_val
            }
            "#,
        ),
        "std.bio" => Some(
            r#"
            const DNA_A: i64 = 0
            const DNA_C: i64 = 1
            const DNA_G: i64 = 2
            const DNA_T: i64 = 3
            fn dna_complement_base(b: i64) -> i64 {
                return (b & 3) ^ 3
            }
            fn dna_reverse_complement_kmer(packed: i64, len: i64) -> i64 {
                mut src: i64 = packed
                mut out: i64 = 0
                mut i: i64 = 0
                while i < len {
                    base := src & 3
                    comp := base ^ 3
                    out = (out << 2) | comp
                    src = src >> 2
                    i = i + 1
                }
                return out
            }
            fn dna_gc_count_kmer(packed: i64, len: i64) -> i64 {
                mut src: i64 = packed
                mut gc: i64 = 0
                mut i: i64 = 0
                while i < len {
                    base := src & 3
                    if (base == DNA_C) || (base == DNA_G) {
                        gc = gc + 1
                    }
                    src = src >> 2
                    i = i + 1
                }
                return gc
            }
            fn dna_hamming_kmer(a: i64, b: i64, len: i64) -> i64 {
                mut x: i64 = a ^ b
                mut dist: i64 = 0
                mut i: i64 = 0
                while i < len {
                    if (x & 3) != 0 {
                        dist = dist + 1
                    }
                    x = x >> 2
                    i = i + 1
                }
                return dist
            }
            "#,
        ),
        "std.dist" => Some(
            r#"
            const RAFT_FOLLOWER: i64 = 0
            const RAFT_CANDIDATE: i64 = 1
            const RAFT_LEADER: i64 = 2
            fn raft_quorum(cluster_size: i64) -> i64 {
                return (cluster_size / 2) + 1
            }
            fn raft_has_quorum(votes: i64, cluster_size: i64) -> bool {
                return votes >= raft_quorum(cluster_size)
            }
            fn raft_log_up_to_date(cand_term: i64, cand_idx: i64, my_term: i64, my_idx: i64) -> bool {
                if cand_term != my_term {
                    return cand_term > my_term
                }
                return cand_idx >= my_idx
            }
            fn crdt_gcounter_merge(a: i64, b: i64) -> i64 {
                if a >= b {
                    return a
                }
                return b
            }
            fn crdt_pncounter_value(pos: i64, neg: i64) -> i64 {
                return pos - neg
            }
            fn crdt_lww_merge_val(ts_a: i64, val_a: i64, ts_b: i64, val_b: i64) -> i64 {
                if ts_b > ts_a {
                    return val_b
                }
                if ts_a > ts_b {
                    return val_a
                }
                if val_b >= val_a {
                    return val_b
                }
                return val_a
            }
            "#,
        ),
        "std.sync" | "std.arena" | "std.core" | "std.io" | "std.world" | "std.db" => {
            Some("")
        }
        _ => None,
    }
}

/// Parses `entry_file` and recursively splices imported `std.*` and sibling `.apsis` declarations.
pub fn load_and_resolve_file(entry_file: &Path) -> Result<(String, Module), Vec<Diagnostic>> {
    let root_src = fs::read_to_string(entry_file).map_err(|e| {
        vec![Diagnostic::error(
            "E0020",
            format!("cannot read `{}`: {e}", entry_file.display()),
            Span::default(),
        )]
    })?;
    let base_dir = entry_file.parent().unwrap_or_else(|| Path::new("."));
    let mut visited = BTreeSet::new();
    if let Ok(canon) = entry_file.canonicalize() {
        visited.insert(canon);
    }
    let module = resolve_source_with_imports(&root_src, Some(base_dir), &mut visited)?;
    Ok((root_src, module))
}

pub fn resolve_source_with_imports(
    source: &str,
    base_dir: Option<&Path>,
    visited: &mut BTreeSet<PathBuf>,
) -> Result<Module, Vec<Diagnostic>> {
    let mut root = parse_source(source).map_err(|e| vec![e])?;
    let mut merged_items: Vec<Item> = Vec::new();
    let mut seen_std = BTreeSet::new();

    for item in &root.items {
        if let Item::ImportDecl {
            path,
            members,
            span,
        } = item
        {
            if path.first().map(String::as_str) == Some("std") {
                let std_key = path.join(".");
                if seen_std.insert(std_key) {
                    if let Some(std_src) = builtin_std_module(path) {
                        if !std_src.trim().is_empty() {
                            let std_mod = parse_source(std_src).map_err(|e| vec![e])?;
                            merged_items.extend(filter_imported_items(std_mod.items, members));
                        }
                    } else {
                        return Err(vec![Diagnostic::error(
                            "E0021",
                            format!("unknown standard library module `{}`", path.join(".")),
                            *span,
                        )]);
                    }
                }
            } else if let Some(dir) = base_dir {
                let mut rel = dir.to_path_buf();
                for seg in path {
                    rel.push(seg);
                }
                rel.set_extension("apsis");

                if !rel.exists() {
                    return Err(vec![Diagnostic::error(
                        "E0022",
                        format!(
                            "cannot resolve imported module `{}` (looked for `{}`)",
                            path.join("."),
                            rel.display()
                        ),
                        *span,
                    )]);
                }

                let canon = rel.canonicalize().unwrap_or_else(|_| rel.clone());
                if visited.insert(canon) {
                    let sub_src = fs::read_to_string(&rel).map_err(|e| {
                        vec![Diagnostic::error(
                            "E0020",
                            format!("failed reading `{}`: {e}", rel.display()),
                            *span,
                        )]
                    })?;
                    let sub_dir = rel.parent().unwrap_or(dir);
                    let sub_mod = resolve_source_with_imports(&sub_src, Some(sub_dir), visited)?;
                    merged_items.extend(filter_imported_items(sub_mod.items, members));
                }
            }
        }
    }

    merged_items.append(&mut root.items);
    root.items = deduplicate_decls(merged_items);
    Ok(root)
}

fn filter_imported_items(items: Vec<Item>, members: &[String]) -> Vec<Item> {
    if members.is_empty() {
        return items;
    }
    items
        .into_iter()
        .filter(|it| match it {
            Item::UnitDecl { name, .. }
            | Item::SpaceDecl { name, .. }
            | Item::TypeDecl { name, .. }
            | Item::EnumDecl { name, .. }
            | Item::TraitDecl { name, .. }
            | Item::ConstDecl { name, .. } => members.iter().any(|m| m == name),
            Item::FnDecl(f) => members.iter().any(|m| m == &f.name),
            _ => true,
        })
        .collect()
}

fn deduplicate_decls(items: Vec<Item>) -> Vec<Item> {
    let mut seen_units = BTreeSet::new();
    let mut seen_spaces = BTreeSet::new();
    let mut out = Vec::with_capacity(items.len());
    for it in items {
        match &it {
            Item::UnitDecl { name, .. } => {
                if seen_units.insert(name.clone()) {
                    out.push(it);
                }
            }
            Item::SpaceDecl { name, .. } => {
                if seen_spaces.insert(name.clone()) {
                    out.push(it);
                }
            }
            _ => out.push(it),
        }
    }
    out
}
