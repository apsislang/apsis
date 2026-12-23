//! Soundness regression suite for `apsis prove`.
//!
//! * Every defective function must be refuted (never proved).
//! * Every correct function must be fully proved, with kernel-checked certificates.
//! * Tampered certificates must be rejected by the independent kernel.

use super::*;

fn prove_src(src: &str) -> ProofReport {
    let m = crate::check_source_for_proof(src).unwrap_or_else(|e| panic!("check failed: {e:?}"));
    let opts = ProveOptions {
        threads: 2,
        ..ProveOptions::default()
    };
    prove_module(&m, &opts)
}

fn fn_report<'a>(r: &'a ProofReport, name: &str) -> &'a FnReport {
    r.fns
        .iter()
        .find(|f| f.name == name)
        .unwrap_or_else(|| panic!("no fn {name}"))
}

#[test]
fn now_parameter_survives_temporal_contract_normalization() {
    let report = prove_src(
        r#"
        fn clock(now: i64) -> i64 ensures |r| r == now.now { return now }
        fn wrong(now: i64) -> i64 ensures |r| r > now { return now }
        "#,
    );
    assert!(fn_report(&report, "clock").fully_proved());
    assert!(!fn_report(&report, "wrong").fully_proved());
}

const GOOD: &str = r#"
type Percent = i64 in 0..=100

fn clamp_pct(x: i64) -> Percent
    ensures |r| r >= 0 && r <= 100
{
    if x < 0 { return 0 }
    if x > 100 { return 100 }
    return x
}

fn mid(lo: i64, hi: i64) -> i64
    requires lo >= 0 && lo <= hi
    ensures |m| m >= lo && m <= hi
{
    return lo + (hi - lo) / 2
}

fn sum_to(n: i64) -> i64
    requires n >= 0 && n <= 1000
    ensures |r| r >= 0 && r <= 1000000
{
    mut acc := 0
    mut i := 0
    while i < n invariant i >= 0 && i <= n && acc >= 0 && acc <= i * 1000 decreases n - i {
        acc += i
        i += 1
    }
    return acc
}

fn table_lookup(k: i64) -> i64
    requires k >= 0 && k < 4
    ensures |r| r >= 10 && r <= 40
{
    t := [10, 20, 30, 40]
    return t[k]
}

fn mul_bounded(x: i32, y: i32) -> i32
    requires x >= -1000 && x <= 1000 && y >= -1000 && y <= 1000
    ensures |r| r >= -1000000 && r <= 1000000
{
    return x * y
}

fn bump(inout c: i64, step: i64)
    requires c >= 0 && c <= 1000 && step >= 1 && step <= 10
    ensures c > old(c) && c <= old(c) + 10
{
    c += step
}

fn caller() -> i64 {
    mut c := 5
    bump(inout c, 3)
    assert(c >= 6 && c <= 15)
    return c
}

fn for_sum(xs: [i64; 8]) -> i64 {
    mut s: i64 = 0
    for i in 0..8 {
        loop_invariant(s >= 0 && s <= i * 100)
        s += clamp_pct(xs[i])
    }
    return s
}

fn quotient_bound(t: i64, m: i64) -> i64
    requires t >= 0 && m > 0
    ensures |q| q >= 0 && q <= t
{
    return t / m
}

@depends(thrust, mass)
fn accel(thrust: i64, mass: i64, tag: i64) -> i64
    requires thrust >= 0 && mass > 0
{
    _ := tag
    return thrust / mass
}
"#;

#[test]
fn correct_programs_are_fully_proved_with_certificates() {
    let r = prove_src(GOOD);
    for f in &r.fns {
        assert!(
            f.fully_proved(),
            "{} not proved: {:?} {:?}",
            f.name,
            f.obligations
                .iter()
                .filter(|o| o.status != Status::Proved)
                .map(|o| (&o.desc, &o.status))
                .collect::<Vec<_>>(),
            f.unsupported
        );
    }
    let cert = r.certificate("good");
    let k = kernel::check_certificate(&cert).expect("kernel must accept");
    let (total, proved, ..) = r.totals();
    assert_eq!(k.proved_checked, proved);
    assert_eq!(total, proved);
    assert_eq!(replay_matches(&r, &cert).ok(), Some(total));
}

const BAD: &[(&str, &str)] = &[
    ("ovf_add", "fn ovf_add(x: i64) -> i64 requires x > 0 { return x + 1 }"),
    ("idx_oob", "fn idx_oob(i: i64) -> i64 requires i >= 0 && i <= 4 { a := [1, 2, 3, 4]; return a[i] }"),
    ("div_min", "fn div_min(x: i64, y: i64) -> i64 requires y < 0 { return x / y }"),
    ("div_zero", "fn div_zero(x: i64, y: i64) -> i64 requires y >= 0 { return x / y }"),
    (
        "bad_inv",
        "fn bad_inv(n: i64) -> i64 requires n >= 0 && n <= 100000 ensures |r| r <= 5000 { mut i := 0\n while i < n invariant i >= 0 decreases n - i { i += 1 }\n return i }",
    ),
    (
        "bad_variant",
        "fn bad_variant(n: i64) -> i64 requires n >= 0 { mut i := 0\n while i < n invariant i >= 0 && i <= n decreases i { i += 1 }\n return i }",
    ),
    ("u8_ovf", "fn u8_ovf(a: u8, b: u8) -> u8 { return a + b }"),
    ("mul32", "fn mul32(x: i32, y: i32) -> i32 requires x >= 0 && y >= 0 && x <= 50000 && y <= 50000 { return x * y }"),
    ("sub_u", "fn sub_u(a: u32, b: u32) -> u32 { return a - b }"),
    ("shift_big", "fn shift_big(x: u32, k: u32) -> u32 requires x == 1 { return x << k }"),
    ("neg_min", "fn neg_min(x: i64) -> i64 { return -x }"),
    ("bad_range", "type Pct = i64 in 0..=100\nfn bad_range(x: i64) -> Pct requires x >= 0 { return x }"),
    (
        "bad_call",
        "fn callee(x: i64) -> i64 requires x > 10 { return x }\nfn bad_call(y: i64) -> i64 requires y >= 10 && y <= 20 { return callee(y) }",
    ),
    ("bad_assert", "fn bad_assert(x: i64) -> i64 requires x >= 0 && x <= 10 { assert(x * x <= 99)\n return x }"),
    ("mid_ovf", "fn mid_ovf(lo: i64, hi: i64) -> i64 requires lo <= hi { return (lo + hi) / 2 }"),
    ("reach", "fn reach(x: i64) -> i64 requires x >= 0 { if x > 5 { unreachable() }\n return x }"),
    ("for_oob", "fn for_oob(xs: [i64; 4]) -> i64 { mut s: i64 = 0\n for i in 0..=4 { s = xs[i] }\n return s }"),
    (
        "bad_post_branch",
        "fn bad_post_branch(x: i64) -> i64 requires x == 1 || x == 3 ensures |r| r != 2 { return x + 1 }",
    ),
    ("conv", "fn conv(x: i64) -> u8 requires x >= 0 && x <= 256 { return u8(x) }"),
    ("leak", "@depends(a)\nfn leak(a: i64, secret: i64) -> i64 { if secret > 0 { return 1 }\n return a }"),
    (
        "leak_implicit",
        "@depends(a)\nfn leak_implicit(a: i64, secret: i64) -> i64 { mut r := a\n if secret > 0 { r = 0 }\n return r }",
    ),
    (
        "leak_loop",
        "@depends(a)\nfn leak_loop(a: i64, s: i64) -> i64 requires s >= 0 && s <= 10 { mut r := a\n mut i := 0\n while i < s invariant i >= 0 && i <= s decreases s - i { r = 0\n i += 1 }\n return r }",
    ),
];

#[test]
fn defective_programs_are_never_proved() {
    for (name, src) in BAD {
        let r = prove_src(src);
        let f = fn_report(&r, name);
        assert!(
            !f.fully_proved(),
            "UNSOUND: defective `{name}` was reported as proved"
        );
        let refuted = !f.flow.violations.is_empty()
            || f.obligations
                .iter()
                .any(|o| matches!(o.status, Status::Counterexample { .. }));
        assert!(
            refuted,
            "`{name}` should be refuted with a counterexample: {:?}",
            f.obligations
        );
    }
}

#[test]
fn counterexamples_are_exact_for_linear_code() {
    let r = prove_src("fn f(x: i64) -> i64 requires x > 0 { return x + 1 }");
    let f = fn_report(&r, "f");
    match &f.obligations[0].status {
        Status::Counterexample { model, definite } => {
            assert!(*definite);
            assert_eq!(model, &vec![("x".to_string(), i64::MAX as i128)]);
        }
        s => panic!("expected counterexample, got {s:?}"),
    }
}

#[test]
fn kernel_rejects_tampered_certificates() {
    let r = prove_src(GOOD);
    let cert = r.certificate("good");
    assert!(kernel::check_certificate(&cert).is_ok());
    // Corrupt every proof leaf's first combination coefficient in turn: each corrupted
    // certificate must either be rejected or still be a genuinely valid proof; flipping a
    // multiplier's sign on an inequality is always illegal.
    let lines: Vec<&str> = cert.lines().collect();
    let mut rejected = 0;
    for (i, l) in lines.iter().enumerate() {
        if !l.starts_with("12 ") {
            continue;
        }
        let toks: Vec<&str> = l.split_whitespace().collect();
        if toks.len() > 5 && toks[2] == "20" {
            let mut t2: Vec<String> = toks.iter().map(|s| s.to_string()).collect();
            let c: i128 = t2[5].parse().unwrap_or(1);
            t2[5] = (-c).to_string();
            let mut ls: Vec<String> = lines.iter().map(|s| s.to_string()).collect();
            ls[i] = t2.join(" ");
            let tampered = ls.join("\n");
            if kernel::check_certificate(&tampered).is_err() {
                rejected += 1;
            }
        }
    }
    assert!(rejected > 0, "kernel accepted every tampered certificate");
    // Changing a hypothesis constant invalidates replay.
    assert!(
        replay_matches(&r, &cert.replacen("\n1 1 1 0", "\n1 1 1 1", 1)).is_err()
            || !cert.contains("\n1 1 1 0")
    );
}

#[test]
fn modular_callee_contracts_and_inlining() {
    let src = r#"
        fn sq(x: i64) -> i64 requires x >= 0 && x <= 1000 ensures |r| r == x * x { return x * x }
        fn helper(a: i64) -> i64 { return a + 1 }
        fn user(a: i64) -> i64 requires a >= 0 && a <= 10 ensures |r| r <= 122 {
            b := helper(a)
            return sq(b)
        }
    "#;
    let r = prove_src(src);
    for n in ["sq", "user"] {
        assert!(
            fn_report(&r, n).fully_proved(),
            "{n}: {:?}",
            fn_report(&r, n).obligations
        );
    }
}

#[test]
fn deterministic_results_and_cache() {
    let dir = std::env::temp_dir().join(format!("apsis-proof-test-{}", std::process::id()));
    let m = crate::check_source_for_proof(GOOD).expect("check");
    let opts = ProveOptions {
        cache_dir: Some(dir.clone()),
        ..ProveOptions::default()
    };
    let a = prove_module(&m, &opts);
    let b = prove_module(&m, &opts);
    assert_eq!(a.totals(), b.totals());
    assert!(b.cache_hits > 0);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn dafny_grade_calc_chains_lemmas_congruence_and_false_lemma_refutation() {
    let src = r#"
        @lemma
        ghost fn lemma_chain(a: i64, b: i64, c: i64) -> i64
            requires a >= b + 4
            requires b >= c + 6
            ensures a - c >= 10
        {
            calc {
                a - c;
                == (a - b) + (b - c);
                >= 4 + 6;
                == 10;
            }
            return 0
        }

        fn opaque_hash(x: i64) -> i64 {
            return (x *% 6364136223846793005) +% 17
        }

        @verified
        fn use_lemma_and_cc(x: i64, y: i64, z: i64, k1: i64, k2: i64) -> i64
            requires x >= y + 4 && y >= z + 6 && x <= 1000000 && z >= -1000000
            requires k1 == k2
            ensures |r| r >= 10
        {
            ghost _p := lemma_chain(x, y, z)
            skew := opaque_hash(k1) - opaque_hash(k2)
            assert(skew == 0)
            return (x - z) + skew
        }
    "#;
    let r = prove_src(src);
    assert!(r.all_proved(), "expected all proved: {r:?}");
    let cert = r.certificate("calc_lemma_cc");
    let k = kernel::check_certificate(&cert).expect("kernel must verify calc/lemma/cc proofs");
    assert_eq!(k.proved_checked, r.totals().1);

    // A false @lemma must be refuted and must NOT silently pass!
    let bad_lemma = r#"
        @lemma
        ghost fn false_lemma(a: i64, b: i64) -> i64
            requires a > b
            ensures a >= b + 2
        {
            return 0
        }
    "#;
    let rb = prove_src(bad_lemma);
    assert!(
        !fn_report(&rb, "false_lemma").fully_proved(),
        "UNSOUND: false @lemma was proved!"
    );
}

#[test]
fn blood_grade_content_addressed_hashes_and_eft_float_rejection() {
    let v1 = "fn fee(x: i64) -> i64 requires x >= 0 && x <= 1000 { return x * 2 }";
    let v1_reformatted =
        "// comment\nfn fee(x: i64) -> i64\n  requires x >= 0 && x <= 1000\n{\n  return x * 2\n}\n";
    let v2 = "fn fee(x: i64) -> i64 requires x >= 0 && x <= 1000 { return x * 3 }";
    let r1 = prove_src(v1);
    let r1b = prove_src(v1_reformatted);
    let r2 = prove_src(v2);
    assert_eq!(
        fn_report(&r1, "fee").ca_hash,
        fn_report(&r1b, "fee").ca_hash,
        "whitespace/comments must not alter content-addressed hash"
    );
    assert_ne!(
        fn_report(&r1, "fee").ca_hash,
        fn_report(&r2, "fee").ca_hash,
        "semantic edit must alter content-addressed hash"
    );

    // `@profile(enterprise_eft)` must reject IEEE-754 binary floats (`E0433`).
    let bad_eft = r#"
        @profile(enterprise_eft)
        fn float_settlement(amount: f64) -> f64 { return amount * 1.02 }
    "#;
    let diags = crate::check_source_for_proof(bad_eft).expect_err("expected E0433 float rejection");
    assert!(
        diags.iter().any(|d| d.kind == "E0433"),
        "expected E0433, got {diags:?}"
    );
}

#[test]
fn deductive_idempotency_proves_guarded_and_refutes_double_charge() {
    let good_idem = r#"
        type Acct = { bal: i64, last_req: i64 }
        @idempotent
        fn credit_once(inout a: Acct, req: i64, amt: i64) -> i64
            requires req > 0 && amt >= 0 && amt <= 1000 && a.bal >= 0 && a.bal <= 100000
        {
            if a.last_req == req { return a.bal }
            a.bal += amt
            a.last_req = req
            return a.bal
        }
    "#;
    let rg = prove_src(good_idem);
    assert!(fn_report(&rg, "credit_once").fully_proved());
    assert!(kernel::check_certificate(&rg.certificate("idem")).is_ok());

    let bad_idem = r#"
        type Acct = { bal: i64, last_req: i64 }
        @idempotent
        fn credit_buggy(inout a: Acct, req: i64, amt: i64) -> i64
            requires req > 0 && amt > 0 && amt <= 1000 && a.bal >= 0 && a.bal <= 100000
        {
            _ := req
            a.bal += amt
            return a.bal
        }
    "#;
    let rb = prove_src(bad_idem);
    let fb = fn_report(&rb, "credit_buggy");
    assert!(!fb.fully_proved());
    assert!(fb
        .obligations
        .iter()
        .any(|o| o.kind == vcgen::CheckKind::Idempotency
            && matches!(o.status, Status::Counterexample { .. })));
}

#[test]
fn concurrent_payment_retry_model_checker_catches_inflight_race_and_verifies_fencing() {
    // 1. Buggy workflow: checks `s.settled == 0` at start, suspends at gateway, then charges.
    // When Service B retries while Attempt #1 is still in-flight, BOTH pass `begin` and double-charge!
    let buggy_inflight = r#"
        @protocol_state
        type Pay = { settled: i64, charges: i64 }

        @step(phase: 1)
        fn begin(inout s: Pay, _actor: i64) -> i64 {
            if s.settled != 0 { return -1 }
            return 1
        }

        @step(phase: 2)
        fn charge_and_settle(inout s: Pay, _actor: i64, tok: i64) -> i64 {
            if tok <= 0 { return -1 }
            s.charges += 1
            s.settled = 1
            return 1
        }

        @protocol_invariant
        fn no_double_charge(s: Pay) -> bool {
            return s.charges <= 1
        }
    "#;
    let mb = crate::check_source_for_proof(buggy_inflight).expect("parse buggy");
    let rep_bad = model::check_protocol_model(&mb, &model::ModelOptions::default());
    assert!(
        !rep_bad.passed(),
        "must catch concurrent in-flight retry double-charge"
    );
    let viol = rep_bad.violation.as_ref().expect("violation trace");
    assert_eq!(viol.property, "no_double_charge");
    assert!(
        viol.trace.iter().any(|t| t.concurrent_inflight),
        "counterexample trace must highlight concurrent in-flight retry: {:?}",
        viol.trace
    );

    // 2. Fixed workflow with IN_FLIGHT status + monotonic Kleppmann fencing epoch across lease timeouts.
    let fenced = r#"
        @protocol_state
        type Pay = { status: i64, epoch: i64, charges: i64 }

        @step(phase: 1)
        fn begin(inout s: Pay, _actor: i64) -> i64 {
            if s.status != 0 { return -1 }
            s.status = 1
            s.epoch += 1
            return s.epoch
        }

        @fault
        fn lease_timeout(inout s: Pay) {
            if s.status == 1 { s.status = 0 }
        }

        @step(phase: 2)
        fn charge_fenced(inout s: Pay, _actor: i64, tok: i64) -> i64 {
            if tok <= 0 || s.status != 1 || tok != s.epoch || s.charges >= 1 {
                return -1
            }
            s.charges += 1
            s.status = 2
            return 1
        }

        @protocol_invariant
        fn no_double_charge(s: Pay) -> bool {
            return s.charges >= 0 && s.charges <= 1
        }
    "#;
    let mg = crate::check_source_for_proof(fenced).expect("parse fenced");
    let opts = model::ModelOptions {
        actors: 3,
        max_faults: 2,
        ..Default::default()
    };
    let rep_ok = model::check_protocol_model(&mg, &opts);
    assert!(
        rep_ok.passed(),
        "fenced retry protocol failed: {:?}",
        rep_ok.violation
    );
    assert!(rep_ok.explored_states > 50);
}

#[test]
fn cross_service_pr_blast_radius_and_rolling_deploy_skew_analysis() {
    use impact::{analyze_fleet_impact, build_service_unit, SkewClass};

    let checkout_src = r#"
        @service("checkout")
        fn submit_order(amt: i64) -> i64 {
            return authorize_payment(amt)
        }
    "#;
    let payments_v1 = r#"
        @service("payments")
        @publishes("payment.settled")
        enum SettleKind { Captured, Declined }
        fn authorize_payment(amt: i64) -> i64
            requires amt >= 0 && amt <= 100000
            ensures |r| r >= 0
        {
            return amt
        }
    "#;
    // PR A: compatibly widens `requires` (`amt >= -10`) and strengthens `ensures` (`r >= 0 && r <= 100000`)
    let payments_v2_compat = r#"
        @service("payments")
        @publishes("payment.settled")
        enum SettleKind { Captured, Declined }
        fn authorize_payment(amt: i64) -> i64
            requires amt >= -10 && amt <= 200000
            ensures |r| (r >= 0 && r <= 200000)
        {
            if amt < 0 { return 0 }
            return amt
        }
    "#;
    // PR B: BREAKING — strengthens `requires` to `amt >= 100` (old `checkout` still sends `amt = 0..99`!)
    // and appends enum variant `PartiallyRefunded` consumed by `ledger`!
    let payments_v2_breaking = r#"
        @service("payments")
        @publishes("payment.settled")
        enum SettleKind { Captured, Declined, PartiallyRefunded }
        fn authorize_payment(amt: i64) -> i64
            requires amt >= 100 && amt <= 100000
            ensures |r| r >= 0
        {
            return amt
        }
    "#;
    let ledger_src = r#"
        @service("ledger")
        @consumes("payment.settled")
        @publishes("ledger.posted")
        fn on_settled(x: i64) -> i64 { return x }
    "#;
    let reporting_src = r#"
        @service("reporting")
        @consumes("ledger.posted")
        fn on_ledger_post(x: i64) -> i64 { return x }
    "#;

    let mk = |name: &str, s: &str| build_service_unit(name, name, crate::parse_source(s).unwrap());
    let base = vec![
        mk("checkout", checkout_src),
        mk("payments", payments_v1),
        mk("ledger", ledger_src),
        mk("reporting", reporting_src),
    ];
    let head_compat = vec![
        mk("checkout", checkout_src),
        mk("payments", payments_v2_compat),
        mk("ledger", ledger_src),
        mk("reporting", reporting_src),
    ];
    let rep_ok = analyze_fleet_impact(&base, &head_compat);
    assert!(rep_ok.safe_for_independent_rollout());
    assert!(!rep_ok.requires_staging_canary);
    assert!(rep_ok
        .findings
        .iter()
        .any(|f| f.classification == SkewClass::ProvedCompatible));

    let head_break = vec![
        mk("checkout", checkout_src),
        mk("payments", payments_v2_breaking),
        mk("ledger", ledger_src),
        mk("reporting", reporting_src),
    ];
    let rep_bad = analyze_fleet_impact(&base, &head_break);
    assert!(!rep_bad.safe_for_independent_rollout());
    assert!(rep_bad.requires_staging_canary);
    assert!(rep_bad
        .directly_impacted_untouched
        .contains(&"checkout".to_string()));
    assert!(rep_bad
        .directly_impacted_untouched
        .contains(&"ledger".to_string()));
    assert!(rep_bad
        .transitively_impacted_untouched
        .contains(&"reporting".to_string()));
    // Must exhibit a concrete breaking payload counterexample (`0 <= amt < 100`)!
    let pre_break = rep_bad
        .findings
        .iter()
        .find(|f| f.item_name == "authorize_payment")
        .expect("authorize_payment finding");
    assert_eq!(pre_break.classification, SkewClass::BreakingSkew);
    let amt_cex = pre_break
        .counterexample
        .as_ref()
        .and_then(|m| m.iter().find(|(k, _)| k == "amt").map(|(_, v)| *v))
        .expect("amt counterexample");
    assert!(
        (0..100).contains(&amt_cex),
        "expected 0..100 counterexample, got {amt_cex}"
    );
}

#[test]
fn proves_bounded_forall_exists_quantifiers_and_refutes_bad_quantifier() {
    let ok_src = r#"
        @verified
        fn sorted4_peak(a: Array[i64, 4], n: i64) -> i64
            requires n >= 1 && n <= 4
            requires forall(0, 3, |i| a[i] <= a[i + 1])
            ensures |r| forall(0, n, |k| a[k] <= r) && exists(0, 4, |k| a[k] == r)
        {
            return a[3]
        }
    "#;
    let m = crate::check_source_for_proof(ok_src).expect("typecheck");
    let rep = prove_module(&m, &ProveOptions::default());
    assert!(rep.all_proved(), "expected proved: {rep:?}");
    let cert = rep.certificate("quant_test");
    kernel::check_certificate(&cert).expect("kernel checks quantifier certificate");

    let bad_src = r#"
        @verified
        fn unsorted_wrong_peak(a: Array[i64, 4]) -> i64
            ensures |r| forall(0, 4, |k| a[k] <= r)
        {
            return a[0]
        }
    "#;
    let m_bad = crate::check_source_for_proof(bad_src).expect("typecheck");
    let rep_bad = prove_module(&m_bad, &ProveOptions::default());
    assert!(!rep_bad.all_proved(), "unsorted peak must be refuted");
}

#[test]
fn proves_recursive_decreases_and_rejects_circular_lemma() {
    let ok_rec = r#"
        @verified
        fn sum_down(n: i64) -> i64
            requires n >= 0 && n <= 1000
            decreases n
            ensures |r| r >= n && r <= n * 1000
        {
            if n == 0 {
                return 0
            }
            prev := sum_down(n - 1)
            return n + prev
        }
    "#;
    let m = crate::check_source_for_proof(ok_rec).expect("typecheck");
    let rep = prove_module(&m, &ProveOptions::default());
    assert!(rep.all_proved(), "recursive sum_down should prove: {rep:?}");
    kernel::check_certificate(&rep.certificate("rec_test")).expect("kernel checks recursive proof");

    // Circular @lemma without `decreases` MUST fail so `false` cannot be proved by self-call!
    let circular = r#"
        @lemma
        fn bogus(n: i64) -> i64
            ensures 0 == 1
        {
            return bogus(n)
        }
    "#;
    let mc = crate::check_source_for_proof(circular).expect("typecheck");
    let rep_c = prove_module(&mc, &ProveOptions::default());
    assert!(
        !rep_c.all_proved(),
        "circular lemma without decreases must fail"
    );

    // Non-decreasing recursive measure must fail E0512!
    let non_dec = r#"
        @verified
        fn diverge(n: i64) -> i64
            requires n >= 0
            decreases n
        {
            if n == 0 { return 0 }
            return diverge(n)
        }
    "#;
    let md = crate::check_source_for_proof(non_dec).expect("typecheck");
    let rep_d = prove_module(&md, &ProveOptions::default());
    assert!(!rep_d.all_proved(), "non-decreasing recursion must fail");
}

#[test]
fn proves_zero_vtable_multimethods_and_fn_ca_hash_cache() {
    let mm_src = r#"
        type Circle = { r: i64 }
        type Box2D  = { w: i64, h: i64 }

        @multimethod
        @verified
        fn contact_bound(a: Circle, b: Circle) -> i64
            requires a.r >= 0 && a.r <= 5000 && b.r >= 0 && b.r <= 5000
            ensures |res| res == a.r + b.r && res >= 0
        {
            return a.r + b.r
        }

        @multimethod
        @verified
        fn contact_bound(a: Circle, b: Box2D) -> i64
            requires a.r >= 0 && a.r <= 5000 && b.w >= 0 && b.w <= 5000 && b.h >= 0 && b.h <= 5000
            ensures |res| res == a.r + b.w + b.h && res >= 0
        {
            return a.r + b.w + b.h
        }

        @verified
        fn dispatch_scene(c: Circle, bx: Box2D) -> i64
            requires c.r >= 1 && c.r <= 100 && bx.w >= 1 && bx.w <= 100 && bx.h >= 1 && bx.h <= 100
            ensures |tot| tot >= 5
        {
            d1 := contact_bound(c, c)
            d2 := contact_bound(c, bx)
            return d1 + d2
        }
    "#;
    let m = crate::check_source_for_proof(mm_src).expect("multimethods typecheck");
    let tmp_dir = std::env::temp_dir().join(format!("apsis_fnproof_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    let opts = ProveOptions {
        cache_dir: Some(tmp_dir.clone()),
        ..ProveOptions::default()
    };
    let rep1 = prove_module(&m, &opts);
    assert!(rep1.all_proved(), "multimethods must prove: {rep1:?}");
    assert_eq!(rep1.cache_hits, 0);

    // Warm run hits whole-function ca_hash cache AND still produces a kernel-valid certificate!
    let rep2 = prove_module(&m, &opts);
    assert!(rep2.all_proved());
    assert!(rep2.cache_hits >= rep1.totals().0);
    kernel::check_certificate(&rep2.certificate("mm_test")).expect("cached fn certificate valid");
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn prevents_idempotent_vacuity_and_verifies_multi_domain_retry_models() {
    // 1. Soundness regression guard: a buggy `@idempotent` function whose `requires` only holds
    //    pre-settlement (`s.settled == 0`) MUST NOT pass vacuously on retry!
    let vacuous_trap = r#"
        type Ledger = { bal: i64, settled: i64 }
        @idempotent
        fn buggy_vacuous_pay(inout s: Ledger, amt: i64)
            requires s.settled == 0 && amt > 0 && amt <= 1000 && s.bal >= 2000 && s.bal <= 100000
        {
            s.bal -= amt
            s.settled = 1
        }
    "#;
    let rv = prove_src(vacuous_trap);
    assert!(
        !fn_report(&rv, "buggy_vacuous_pay").fully_proved(),
        "UNSOUND: vacuous @idempotent precondition trap must be refuted!"
    );

    // 2. Pure value-returning `@idempotent fn(S, Cmd) -> S` proves cleanly and emits `.apc` cert!
    let pure_idem = r#"
        type ActuatorState = { pos: i64, seq: i64 }
        @idempotent
        fn step_cmd(s: ActuatorState, cmd_seq: i64, target: i64) -> ActuatorState
            requires cmd_seq > 0 && s.seq >= 0
        {
            if cmd_seq <= s.seq {
                return s
            }
            return ActuatorState { pos: target, seq: cmd_seq }
        }
    "#;
    let rp = prove_src(pure_idem);
    assert!(fn_report(&rp, "step_cmd").fully_proved());
    kernel::check_certificate(&rp.certificate("pure_idem"))
        .expect("kernel checks pure @idempotent");

    // 3. Multi-domain `examples/76_universal_retry_space_atc_rail_medical.apsis`:
    //    proves 100% of deductive obligations AND verifies all 4 concurrent retry protocols!
    let ex76_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/76_universal_retry_space_atc_rail_medical.apsis");
    let (_, m76) = crate::check_file_for_proof(&ex76_path).expect("check example 76");
    let p76 = prove_module(&m76, &ProveOptions::default());
    assert!(
        p76.all_proved(),
        "example 76 deductive proof failed: {p76:?}"
    );
    kernel::check_certificate(&p76.certificate("example76")).expect("kernel checks example 76");

    let mopts = model::ModelOptions {
        actors: 3,
        max_faults: 2,
        ..Default::default()
    };
    let mreps = model::check_protocol_models(&m76, &mopts);
    assert_eq!(
        mreps.len(),
        4,
        "expected 4 domain protocol models (Space CCSDS, ATC CPDLC, Rail ETCS, Medical Bolus)"
    );
    for mr in &mreps {
        assert!(
            mr.passed(),
            "protocol `{}` failed concurrent retry model check: {:?}",
            mr.state_type,
            mr.violation
        );
        assert!(mr.explored_states > 5);
    }
}
