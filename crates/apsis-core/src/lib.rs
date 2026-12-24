pub mod ast;
pub mod c_import;
pub mod c_lift;
pub mod checker;
pub mod cobol;
pub mod diag;
pub mod docgen;
pub mod fmt;
pub mod lexer;
pub mod literals;
pub mod loader;
pub mod lockfile;
pub mod mono;
pub mod parser;
pub mod prove;
pub mod repair;
pub mod semdiff;
pub mod sha256;
pub mod sha3;
pub mod smt;

use ast::Module;
use checker::{CheckSummary, Checker};
use diag::Diagnostic;
use parser::Parser;
use std::collections::BTreeSet;
use std::path::Path;

pub fn parse_source(source: &str) -> Result<Module, Diagnostic> {
    let tokens = lexer::tokenize(source)?;
    let mut parser = Parser::new(tokens);
    parser.parse_module()
}

pub fn check_source(source: &str) -> Result<(Module, CheckSummary), Vec<Diagnostic>> {
    let mut visited = BTreeSet::new();
    let raw_module = loader::resolve_source_with_imports(source, None, &mut visited)?;
    check_module(&raw_module)
}

pub fn check_file(path: &Path) -> Result<(String, Module, CheckSummary), Vec<Diagnostic>> {
    let (raw_src, raw_module) = loader::load_and_resolve_file(path)?;
    let (module, summary) = check_module(&raw_module)?;
    Ok((raw_src, module, summary))
}

/// Check a file from an already-read snapshot, optionally hashing its resolved inputs.
pub fn check_file_source(
    path: &Path,
    source: &str,
    digest: Option<&mut String>,
) -> Result<CheckSummary, Vec<Diagnostic>> {
    let raw_module = loader::resolve_file_source(path, source, digest)?;
    check_module(&raw_module).map(|(_, summary)| summary)
}

fn check_module(raw_module: &Module) -> Result<(Module, CheckSummary), Vec<Diagnostic>> {
    let mut module = mono::monomorphize_module(raw_module);
    checker::expand_static_constructs(&mut module)?;
    checker::resolve_inferred_struct_inits(&mut module);
    let mut checker = Checker::new();
    let summary = checker.check_module(&module)?;
    Ok((module, summary))
}

/// Loads, resolves and type-checks a file for `apsis prove`: identical to
/// [`check_file`] except that the heuristic contract checker is replaced by the sound
/// deductive engine in [`prove`].
pub fn check_file_for_proof(path: &Path) -> Result<(String, Module), Vec<Diagnostic>> {
    let (raw_src, raw_module) = loader::load_and_resolve_file(path)?;
    let mut module = mono::monomorphize_module(&raw_module);
    checker::expand_static_constructs(&mut module)?;
    checker::resolve_inferred_struct_inits(&mut module);
    let mut checker = Checker::new();
    checker.skip_heuristic_smt = true;
    checker.check_module(&module)?;
    Ok((raw_src, module))
}

/// Source-string variant of [`check_file_for_proof`].
pub fn check_source_for_proof(source: &str) -> Result<Module, Vec<Diagnostic>> {
    let mut visited = BTreeSet::new();
    let raw_module = loader::resolve_source_with_imports(source, None, &mut visited)?;
    let mut module = mono::monomorphize_module(&raw_module);
    checker::expand_static_constructs(&mut module)?;
    checker::resolve_inferred_struct_inits(&mut module);
    let mut checker = Checker::new();
    checker.skip_heuristic_smt = true;
    checker.check_module(&module)?;
    Ok(module)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verifies_si_units_and_rejects_mismatch() {
        let valid = r#"
            unit m
            unit s
            fn speed(d: f32[m], t: f32[s]) -> f32[m / s] {
                return d / t
            }
        "#;
        assert!(check_source(valid).is_ok());

        let invalid = r#"
            unit m
            unit s
            fn bad_sum(d: f32[m], t: f32[s]) -> f32[m] {
                return d + t
            }
        "#;
        let errs = check_source(invalid).unwrap_err();
        assert!(errs.iter().any(|e| e.kind == "E0204"), "got: {errs:?}");
    }

    #[test]
    fn verifies_pose_chain_and_catches_inverted_frames() {
        let valid = r#"
            unit m
            space World
            space Body
            space Camera
            fn to_world(
                t_bw: Pose[Body -> World, m],
                t_cb: Pose[Camera -> Body, m],
                p_c:  Point3[Camera, m],
            ) -> Point3[World, m] {
                return (t_bw * t_cb) * p_c
            }
        "#;
        assert!(check_source(valid).is_ok());

        let inverted = r#"
            unit m
            space World
            space Body
            space Camera
            fn inverted_frames(
                t_bw: Pose[Body -> World, m],
                t_cb: Pose[Camera -> Body, m],
            ) -> Pose[Camera -> World, m] {
                return t_cb * t_bw
            }
        "#;
        let errs = check_source(inverted).unwrap_err();
        assert!(errs.iter().any(|e| e.kind == "E0205"), "got: {errs:?}");
    }

    #[test]
    fn enforces_epistemic_claim_gate_before_actuator_or_db() {
        let unverified = r#"
            fn fire_thruster(cmd: RotorCmd) with !Actuator {
                hw_pwm(cmd)
            }
            fn unsafe_agent(proposal: Claim[RotorCmd]) with !Actuator {
                fire_thruster(proposal)
            }
        "#;
        let errs = check_source(unverified).unwrap_err();
        assert!(errs.iter().any(|e| e.kind == "E0403"), "got: {errs:?}");

        let gated = r#"
            fn fire_thruster(cmd: RotorCmd) with !Actuator {
                hw_pwm(cmd)
            }
            fn safe_agent(proposal: Claim[RotorCmd], fallback: RotorCmd) with !Actuator {
                verified := proposal.verify_or(|c| ok_bounds(c), fallback)
                fire_thruster(verified)
            }
        "#;
        assert!(check_source(gated).is_ok());
    }

    #[test]
    fn enforces_quantum_no_cloning_and_linear_consumption() {
        let cloned = r#"
            fn clone_qubit(take q1: ~Qubit) {
                q2 := q1
            }
        "#;
        let errs = check_source(cloned).unwrap_err();
        assert!(errs.iter().any(|e| e.kind == "E0301"), "got: {errs:?}");

        let leaked = r#"
            fn leak_qubit() {
                mut q_lin: ~Qubit = alloc_zero_qubit()
            }
        "#;
        let errs2 = check_source(leaked).unwrap_err();
        assert!(errs2.iter().any(|e| e.kind == "E0302"), "got: {errs2:?}");
    }

    #[test]
    fn catches_overlapping_mvs_inout_and_tensor_shape_mismatch() {
        let alias = r#"
            fn swap_bad(inout x: u32) {
                pair_mut(inout x, inout x)
            }
        "#;
        let errs = check_source(alias).unwrap_err();
        assert!(errs.iter().any(|e| e.kind == "E0304"), "got: {errs:?}");

        let bad_matmul = r#"
            fn bad_gemm[B: usize, K1: usize, K2: usize, N: usize](
                a: Tensor[bf16, [B, K1]],
                b: Tensor[bf16, [K2, N]],
            ) -> Tensor[bf16, [B, N]] {
                return matmul(a, b)
            }
        "#;
        let errs2 = check_source(bad_matmul).unwrap_err();
        assert!(errs2.iter().any(|e| e.kind == "E0211"), "got: {errs2:?}");
    }

    #[test]
    fn counterexample_sampling_respects_integer_refinements() {
        let source = r#"
            fn low(word: i64 in 0..=65535) -> i64
                ensures |b| b >= 0 && b <= 255
                ensures |b| b == word % 256
            {
                return word % 256
            }
        "#;
        check_source(source).unwrap();
        let errors = check_source(&source.replace("<= 255", "< 255")).unwrap_err();
        assert!(errors.iter().any(|e| e.kind == "E0501"));
    }

    #[test]
    fn enforces_wcet_envelopes_and_finds_contract_counterexamples() {
        let valid_contract = r#"
            unit m
            unit s
            fn safe_descent_rate(alt: f32[m] in 0.0_m..=120000.0_m) -> f32[m / s]
                requires alt > 10.0_m
                ensures |rate| rate <= 0.0_mps && rate >= -50.0_mps
            {
                target := -(alt * 0.15 / 1.0_s)
                return clamp(target, -50.0_m / 1.0_s, 0.0_m / 1.0_s)
            }
        "#;
        assert!(check_source(valid_contract).is_ok());

        // Falsifiable postcondition: forgets `clamp`, so alt = 1000 violates `rate >= -50`!
        let broken_contract = r#"
            fn broken_descent(alt: f32 in 0.0..=1000.0) -> f32
                requires alt > 10.0
                ensures |rate| rate >= -50.0
            {
                return -(alt * 0.15)
            }
        "#;
        let errs = check_source(broken_contract).unwrap_err();
        assert!(errs.iter().any(|e| e.kind == "E0501"), "got: {errs:?}");

        // Recursive `@envelope(wcet)` function is statically rejected (`E0410`)
        let rec_wcet = r#"
            unit us
            @envelope(wcet: 10_us)
            fn ping(n: i64) -> i64 {
                if n <= 0 {
                    return 0
                } else {
                    return ping(n - 1)
                }
            }
        "#;
        let errs2 = check_source(rec_wcet).unwrap_err();
        assert!(errs2.iter().any(|e| e.kind == "E0410"), "got: {errs2:?}");

        // Unbounded `while` without `decreases` in `@envelope(wcet)` is rejected (`E0412`)
        let unbounded_while = r#"
            unit us
            @envelope(wcet: 10_us)
            fn spin(n: i64) -> i64 {
                mut i := n
                while i > 0 {
                    i -= 1
                }
                return i
            }
        "#;
        let errs3 = check_source(unbounded_while).unwrap_err();
        assert!(errs3.iter().any(|e| e.kind == "E0412"), "got: {errs3:?}");
    }

    #[test]
    fn validates_compile_time_custom_literals_and_lockfile() {
        let valid_bio_sql = r#"
            fn bio_query() -> DnaSeq2Bit {
                _q := sql"SELECT id, motif FROM sequences WHERE len >= 4"
                _net := ip"10.0.42.1/24"
                _key := hex"deadbeef_0102"
                return dna"ACGTACGT"
            }
        "#;
        let (_, summary) = check_source(valid_bio_sql).expect("valid literals");
        assert_eq!(summary.functions, 1);

        let bad_dna = r#"
            fn broken_dna() -> DnaSeq2Bit {
                return dna"ACGX"
            }
        "#;
        let errs = check_source(bad_dna).unwrap_err();
        assert!(errs.iter().any(|e| e.kind == "E0602"), "got: {errs:?}");

        let bad_sql = r#"
            fn broken_sql() {
                _q := sql"SELEC (1 + 2"
            }
        "#;
        let errs2 = check_source(bad_sql).unwrap_err();
        assert!(errs2.iter().any(|e| e.kind == "E0604"), "got: {errs2:?}");

        // Verify Lockfile cache hit / miss behavior
        let mut lock = lockfile::Lockfile::new();
        lock.record("bio.apsis", valid_bio_sql, 0, 1, 0);
        let serialized = lock.serialize();
        let parsed = lockfile::Lockfile::parse(&serialized);
        assert!(parsed.check_hit("bio.apsis", valid_bio_sql).is_some());
        assert!(parsed.check_hit("bio.apsis", bad_dna).is_none());
    }

    #[test]
    fn imports_c_headers_without_clang_and_proves_rewrite_soundness() {
        let c_hdr = r#"
            /* Sensor register definitions */
            #define IMU_WHO_AM_I 0x68
            #define MAX_SAMPLES 256

            typedef struct {
                uint32_t seq;
                float accel_z;
            } ImuSample;

            int32_t imu_read(const ImuSample* dst, size_t count);
        "#;
        let imported = c_import::import_c_header(c_hdr).expect("C import ok");
        assert_eq!(imported.constants.len(), 2);
        assert_eq!(imported.structs.len(), 1);
        assert_eq!(imported.functions.len(), 1);
        // Generated Apsis bindings must parse and typecheck cleanly!
        assert!(
            check_source(&imported.rendered_apsis).is_ok(),
            "{}",
            imported.rendered_apsis
        );

        // Valid `@rewrite` equivalence + symbolic difference-logic `a > b && b >= c => a > c`
        let valid_rewrite_and_trans = r#"
            @rewrite(lhs: x + x, rhs: 2.0 * x)
            fn double_fast(x: f64) -> f64 {
                return 2.0 * x
            }

            fn transitive_bound(a: i64, b: i64, c: i64) -> i64
                requires a > b && b >= c
                ensures |res| res > c
            {
                return a
            }
        "#;
        assert!(check_source(valid_rewrite_and_trans).is_ok());

        // Unsound `@rewrite` rule must be rejected with E0502!
        let unsound_rewrite = r#"
            @rewrite(lhs: x + x, rhs: x + 1.0)
            fn broken_rule(x: f64) -> f64 {
                return x + 1.0
            }
        "#;
        let errs = check_source(unsound_rewrite).unwrap_err();
        assert!(errs.iter().any(|e| e.kind == "E0502"), "got: {errs:?}");
    }

    #[test]
    fn resolves_builtin_std_imports_and_rejects_unknown_std_module() {
        let src = r#"
            import std.units.{m, s}
            import std.space.{World, Body}
            import std.nn.{relu_f64}

            fn clipped_speed(d: f32[m], t: f32[s], p: Point3[Body, m], tf: Pose[Body -> World, m]) -> Point3[World, m] {
                _v: f32[m / s] = d / t
                _r := relu_f64(-3.5)
                return tf * p
            }
        "#;
        let (_, summary) = check_source(src).expect("std imports ok");
        assert_eq!(summary.units, 2);
        assert_eq!(summary.spaces, 2);
        assert_eq!(summary.functions, 2); // relu_f64 + clipped_speed

        let bad_std = "import std.nonexistent\nfn main() {}\n";
        let errs = check_source(bad_std).unwrap_err();
        assert!(errs.iter().any(|e| e.kind == "E0021"), "got: {errs:?}");
    }

    #[test]
    fn discharges_handled_effects_and_rejects_unhandled_effects() {
        let ok_src = r#"
            fn read_alt(seed: f64) -> f64 with !Sensor {
                return sensor_read_f64(seed)
            }
            fn pure_caller() -> f64 {
                return handle read_alt(2.0) with {
                    !Sensor.sensor_read_f64(s) => s * 5.0
                }
            }
        "#;
        assert!(check_source(ok_src).is_ok());

        let missing_clock = r#"
            fn read_and_stamp(seed: f64) -> i64 with !Sensor, !Clock {
                _a := sensor_read_f64(seed)
                return clock_now_us()
            }
            fn pure_caller() -> i64 {
                return handle read_and_stamp(2.0) with {
                    !Sensor.sensor_read_f64(s) => s * 5.0
                }
            }
        "#;
        let errs = check_source(missing_clock).unwrap_err();
        assert!(
            errs.iter().any(|e| e.message.contains("Clock")),
            "expected unhandled !Clock error, got: {errs:?}"
        );
    }

    #[test]
    fn enforces_untrusted_taint_propagation_and_sanitizers() {
        // 1. Taint propagates through arithmetic: `0 + raw` is still `Untrusted[i64]` and
        //    cannot be passed to `!DB` or assigned to a trusted `i64`!
        let laundered = r#"
            fn db_query(id: i64) -> i64 with !DB { return id }
            fn handle_req(raw: Untrusted[i64]) -> i64 with !DB {
                sneaky := 0 + raw
                return db_query(sneaky)
            }
        "#;
        let errs = check_source(laundered).unwrap_err();
        assert!(errs.iter().any(|e| e.kind == "E0403"), "got: {errs:?}");

        // 2. Direct assignment of `Untrusted[i64]` to trusted `i64` is rejected.
        let bad_assign = r#"
            fn leak(raw: Untrusted[i64]) -> i64 {
                clean: i64 = raw
                return clean
            }
        "#;
        let errs2 = check_source(bad_assign).unwrap_err();
        assert!(errs2.iter().any(|e| e.kind == "E0403"), "got: {errs2:?}");

        // 3. Impure sanitizer passed to `.sanitize_with` is rejected with E0404.
        let impure_san = r#"
            fn bad_san(v: i64) -> i64 with !IO { return v }
            fn f(raw: Untrusted[i64]) -> i64 {
                return raw.sanitize_with(bad_san)
            }
        "#;
        let errs3 = check_source(impure_san).unwrap_err();
        assert!(errs3.iter().any(|e| e.kind == "E0404"), "got: {errs3:?}");

        // 4. `.sanitize(...)` and pure `.sanitize_with(...)` safely unwrap taint for `!DB`.
        let valid = r#"
            fn clamp_port(p: i64) -> i64 {
                if p < 1024 { return 1024 }
                if p > 65535 { return 65535 }
                return p
            }
            fn db_query(id: i64) -> i64 with !DB { return id }
            fn handle_req(raw: Untrusted[i64], raw_port: Untrusted[i64]) -> i64 with !DB {
                max_id := 1000
                safe_id := (raw + 1).sanitize(|v| v > 0 && v <= max_id, 1)
                safe_port := raw_port.sanitize_with(clamp_port)
                return db_query(safe_id) + safe_port
            }
        "#;
        assert!(check_source(valid).is_ok());
    }

    #[test]
    fn enforces_linear_arena_no_leak_and_no_use_after_free() {
        // 1. Leaking `~Arena` without `arena_free(take a)` is a compile-time linearity error (E0302).
        let leak = r#"
            fn leaky() -> i64 {
                a := arena_new(16)
                _i := arena_push(inout a, 42)
                return arena_len(a)
            }
        "#;
        let errs = check_source(leak).unwrap_err();
        assert!(errs.iter().any(|e| e.kind == "E0302"), "got: {errs:?}");

        // 2. Using `~Arena` after `arena_free(take a)` is a use-after-take error (E0303).
        let uaf = r#"
            fn use_after_free() -> i64 {
                a := arena_new(16)
                arena_free(take a)
                return arena_len(a)
            }
        "#;
        let errs2 = check_source(uaf).unwrap_err();
        assert!(errs2.iter().any(|e| e.kind == "E0303"), "got: {errs2:?}");

        // 3. Proper linear lifecycle compiles cleanly.
        let ok = r#"
            fn clean() -> i64 {
                a := arena_new(16)
                idx := arena_push(inout a, 99)
                v := arena_get(a, idx)
                arena_reset(inout a)
                arena_free(take a)
                return v
            }
        "#;
        assert!(check_source(ok).is_ok());
    }

    #[test]
    fn enforces_structured_concurrency_task_join_and_purity() {
        // 1. Unjoined `~Task` violates structured concurrency (linear leak E0302).
        let unjoined = r#"
            fn work(x: i64) -> i64 { return x * 2 }
            fn bad() -> i64 {
                _t := task_spawn(work, 21)
                return 0
            }
        "#;
        let errs = check_source(unjoined).unwrap_err();
        assert!(errs.iter().any(|e| e.kind == "E0302"), "got: {errs:?}");

        // 2. Impure worker in `task_par_sum` is rejected with E0405.
        let impure_par = r#"
            fn noisy(x: i64) -> i64 with !IO {
                print_i64(x)
                return x
            }
            fn bad() -> i64 with !IO {
                return task_par_sum(noisy, 0, 10)
            }
        "#;
        let errs2 = check_source(impure_par).unwrap_err();
        assert!(errs2.iter().any(|e| e.kind == "E0405"), "got: {errs2:?}");

        // 3. Unclosed `~Chan` is rejected with E0302.
        let leaked_chan = r#"
            fn bad() -> i64 {
                c := chan_new()
                chan_send(inout c, 7)
                return chan_recv(inout c)
            }
        "#;
        let errs3 = check_source(leaked_chan).unwrap_err();
        assert!(errs3.iter().any(|e| e.kind == "E0302"), "got: {errs3:?}");
    }

    #[test]
    fn semantic_diff_ignores_formatting_and_flags_effect_or_contract_changes() {
        let v1 = r#"
            // Original version
            fn control(x: f64) -> f64 requires x >= 0.0 {
                return x * 2.0
            }
            fn helper(a: i64) -> i64 {
                return a + 1
            }
        "#;
        // Pure whitespace & comment change -> zero semantic diff!
        let v1_reformatted = r#"
            fn control(x: f64) -> f64
                requires x >= 0.0
            {
                // Added comment & newlines
                return x * 2.0
            }

            fn helper(a: i64) -> i64 { return a + 1 }
        "#;
        let m1 = parse_source(v1).unwrap();
        let m1_fmt = parse_source(v1_reformatted).unwrap();
        assert!(semdiff::diff_modules(&m1, &m1_fmt).is_empty());

        let snap1 = semdiff::fingerprint_module(&m1);
        let serialized = semdiff::serialize_snapshot(&snap1);
        let reparsed = semdiff::parse_snapshot(&serialized);
        assert_eq!(snap1, reparsed);

        // Now change `control`'s effect row (`with !Actuator`), `helper`'s body, and add `extra`:
        let v2 = r#"
            fn control(x: f64) -> f64 with !Actuator requires x >= 0.0 {
                return x * 2.0
            }
            fn helper(a: i64) -> i64 {
                return a + 2
            }
            fn extra() -> i64 { return 7 }
        "#;
        let m2 = parse_source(v2).unwrap();
        let diff = semdiff::diff_modules(&m1, &m2);
        assert!(
            diff.iter().any(|d| matches!(
                d,
                semdiff::DiffEntry::InterfaceChanged { name, .. } if name == "control"
            )),
            "expected InterfaceChanged on `control`, got: {diff:?}"
        );
        assert!(
            diff.iter().any(|d| matches!(
                d,
                semdiff::DiffEntry::BodyChanged { name, .. } if name == "helper"
            )),
            "expected BodyChanged on `helper`, got: {diff:?}"
        );
        assert!(
            diff.iter().any(|d| matches!(
                d,
                semdiff::DiffEntry::Added(fp) if fp.name == "extra"
            )),
            "expected Added `extra`, got: {diff:?}"
        );
    }

    #[test]
    fn sha256_matches_nist_fips_180_4_vectors() {
        assert_eq!(
            sha256::sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256::sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256::sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn secret_type_enforces_constant_time_and_no_leak_isolation() {
        // 1. Secret-dependent branch (`if a == b`) is rejected with E0406.
        let bad_branch = r#"
            fn check_tag(a: Secret[i64], b: Secret[i64]) -> i64 {
                if a == b {
                    return 1
                }
                return 0
            }
        "#;
        let errs = check_source(bad_branch).unwrap_err();
        assert!(errs.iter().any(|e| e.kind == "E0406"), "got: {errs:?}");

        // 2. Secret-dependent array index (`tbl[idx]`) is rejected with E0406.
        let bad_index = r#"
            fn sbox_leak(tbl: i64, k: Secret[i64]) -> i64 {
                x := tbl[k]
                return x
            }
        "#;
        let errs2 = check_source(bad_index).unwrap_err();
        assert!(errs2.iter().any(|e| e.kind == "E0406"), "got: {errs2:?}");

        // 3. Variable-time division on `Secret` is rejected with E0406.
        let bad_div = r#"
            fn div_leak(k: Secret[i64]) -> Secret[i64] {
                return k / 7
            }
        "#;
        let errs3 = check_source(bad_div).unwrap_err();
        assert!(errs3.iter().any(|e| e.kind == "E0406"), "got: {errs3:?}");

        // 4. Direct leak to `!IO` (`print_i64`) without `.declassify()` is rejected with E0406.
        let bad_leak = r#"
            fn io_leak(k: Secret[i64]) with !IO {
                print_i64(k)
            }
        "#;
        let errs4 = check_source(bad_leak).unwrap_err();
        assert!(errs4.iter().any(|e| e.kind == "E0406"), "got: {errs4:?}");

        // 4b. Secret-dependent `~Arena` / `~Place` indexing is rejected with E0406.
        let bad_arena_idx = r#"
            fn arena_cache_leak(k: Secret[i64]) -> i64 {
                a := arena_new(8)
                v := arena_get(inout a, k)
                arena_free(take a)
                return v
            }
        "#;
        let errs4b = check_source(bad_arena_idx).unwrap_err();
        assert!(errs4b.iter().any(|e| e.kind == "E0406"), "got: {errs4b:?}");

        // 5. Constant-time branchless `std.crypto` operations + explicit `.declassify()` pass!
        let good = r#"
            import std.crypto
            fn verify_mac(expected: Secret[i64], received: Secret[i64]) -> i64 {
                mixed := rotl64_secret(expected ^ secret(1337), 7)
                recv_mixed := rotl64_secret(received ^ secret(1337), 7)
                eq_mask := ct_eq_mask_secret(mixed, recv_mixed)
                out := ct_select_secret(eq_mask, secret(1), secret(0))
                return out.declassify()
            }
        "#;
        let mut visited = std::collections::BTreeSet::new();
        let resolved = loader::resolve_source_with_imports(good, None, &mut visited)
            .expect("resolve std.crypto");
        let mut checker = checker::Checker::new();
        checker
            .check_module(&resolved)
            .expect("constant-time Secret[T] code should pass");
    }

    #[test]
    fn merkle_tree_and_snapshot_inclusion_proofs_verify_and_detect_tampering() {
        for n in [1usize, 2, 3, 5, 7, 8] {
            let leaves: Vec<[u8; 32]> = (0..n)
                .map(|i| sha256::merkle_leaf(format!("leaf-{i}").as_bytes()))
                .collect();
            let root = sha256::merkle_root(&leaves);
            for (idx, &leaf) in leaves.iter().enumerate() {
                let proof = sha256::merkle_proof(&leaves, idx).expect("proof");
                assert!(sha256::verify_merkle_proof(leaf, &proof, root));
                let mut forged = leaf;
                forged[0] ^= 0x01;
                assert!(!sha256::verify_merkle_proof(forged, &proof, root));
            }
        }

        let src = r#"
            fn a(x: i64) -> i64 { return x + 1 }
            fn b(x: i64) -> i64 { return x + 2 }
            fn c(x: i64) -> i64 { return x + 3 }
        "#;
        let m = parse_source(src).unwrap();
        let snap = semdiff::fingerprint_module(&m);
        let (_, proof) = semdiff::prove_item_inclusion(&snap, "fn:b").expect("proof for fn:b");
        let fp_b = snap.items.get("fn:b").unwrap();
        assert!(semdiff::verify_item_inclusion(
            "fn:b",
            &fp_b.full_hash,
            &proof,
            &snap.root_hash
        ));
        // Tampering with item hash or key fails Merkle verification
        assert!(!semdiff::verify_item_inclusion(
            "fn:b",
            "0000000000000000000000000000000000000000000000000000000000000000",
            &proof,
            &snap.root_hash
        ));
    }

    #[test]
    fn enforces_mvs_projection_exclusivity_and_expanded_tensor_algebra() {
        // 1. Disjoint struct fields and disjoint constant array indices are allowed
        let ok_proj = r#"
            fn swap_i64(inout a: i64, inout b: i64) { return }
            fn ok(inout p: Point, inout arr: i64) {
                swap_i64(inout p.x, inout p.y)
                swap_i64(inout arr[0], inout arr[1])
            }
        "#;
        check_source(ok_proj).expect("disjoint projections should pass");

        // 2. Prefix overlap (`p` and `p.x`) is rejected with E0304
        let bad_prefix = r#"
            fn f(inout a: Point, inout b: i64) { return }
            fn bad(inout p: Point) {
                f(inout p, inout p.x)
            }
        "#;
        let errs1 = check_source(bad_prefix).unwrap_err();
        assert!(errs1.iter().any(|e| e.kind == "E0304"), "got: {errs1:?}");

        // 3. Dynamic array index aliasing (`arr[i]` and `arr[j]`) is rejected with E0304
        let bad_dyn_idx = r#"
            fn swap_i64(inout a: i64, inout b: i64) { return }
            fn bad(inout arr: i64, i: i64, j: i64) {
                swap_i64(inout arr[i], inout arr[j])
            }
        "#;
        let errs2 = check_source(bad_dyn_idx).unwrap_err();
        assert!(errs2.iter().any(|e| e.kind == "E0304"), "got: {errs2:?}");

        // 4. Expanded Tensor algebra: transpose + matmul + elementwise + dot + activation
        let ok_tensor = r#"
            fn attention_proj(
                q: Tensor[f32, [B, D]],
                k: Tensor[f32, [B, D]],
                bias: Tensor[f32, [B, B]]
            ) -> Tensor[f32, [B, B]] {
                scores := matmul(q, transpose(k))
                shifted := relu(scores + bias)
                return shifted * 0.5
            }
        "#;
        check_source(ok_tensor).expect("valid tensor algebra should pass");

        // 5. Mismatched tensor addition / elem_mul / return shape rejected with E0211
        let bad_tensor = r#"
            fn bad_add(a: Tensor[f32, [B, D]], b: Tensor[f32, [D, B]]) -> Tensor[f32, [B, D]] {
                return a + b
            }
        "#;
        let errs3 = check_source(bad_tensor).unwrap_err();
        assert!(errs3.iter().any(|e| e.kind == "E0211"), "got: {errs3:?}");
    }

    #[test]
    fn interval_abstract_interpreter_proves_and_disproves_unbounded_and_branched_contracts() {
        // 1. 4-parameter unbounded contract (exceeds 3-param sampler) proved soundly by intervals
        let proved_4p = r#"
            fn sum4(a: f64, b: f64, c: f64, d: f64) -> f64
                requires a >= 1.0
                requires b >= 2.0
                requires c >= 3.0
                requires d >= 4.0
                ensures |r| r >= 10.0
            {
                return a + b + c + d
            }
        "#;
        check_source(proved_4p).expect("interval prover should prove 4-param contract");

        // 2. 4-parameter provably impossible contract disproved soundly by intervals (`E0501`)
        let disproved_4p = r#"
            fn bad_sum4(a: f64, b: f64, c: f64, d: f64) -> f64
                requires a >= 1.0
                requires b >= 2.0
                requires c >= 3.0
                requires d >= 4.0
                ensures |r| r <= 5.0
            {
                return a + b + c + d
            }
        "#;
        let errs = check_source(disproved_4p).unwrap_err();
        assert!(errs.iter().any(|e| e.kind == "E0501"), "got: {errs:?}");

        // 3. Branch-refined `mut` assignment proves non-negative abs over all reals
        let branched_abs = r#"
            fn my_abs(x: f64) -> f64
                ensures |r| r >= 0.0
            {
                mut y := x
                if y < 0.0 {
                    y = -y
                }
                return y
            }
        "#;
        check_source(branched_abs).expect("branch-refined interval should prove my_abs >= 0");
    }

    #[test]
    fn sha3_and_shake256_match_nist_fips_202_vectors() {
        assert_eq!(
            sha3::sha3_256_hex(b""),
            "a7ffc6f8bf1ed76651c14756a061d662f580ff4de43b49fa82d80a4b80f8434a"
        );
        assert_eq!(
            sha3::sha3_256_hex(b"abc"),
            "3a985da74fe225b2045c172d6bd390bd855f086e3e9d525b46bfe24511431532"
        );
        assert_eq!(
            sha3::shake256_hex(b"", 32),
            "46b9dd2b0ba88d13233b3feb743eeb243fcd52ea62b81b82b50c27646ed5762f"
        );
        assert_eq!(
            sha3::shake256_hex(b"abc", 32),
            "483366601360a8771c6863080cc4114d8db44530f8f1e1ee4f94ea37e78b5739"
        );
    }

    #[test]
    fn secret_buf_enforces_linearity_and_constant_time_pqc_rules() {
        // 1. Dropping `~SecretBuf` without `secret_buf_zeroize(take sb)` -> E0302
        let leaked = r#"
            fn leak() -> i64 {
                sb := secret_buf_new(4)
                _0 := secret_buf_push(inout sb, secret(42))
                return 0
            }
        "#;
        let errs1 = check_source(leaked).unwrap_err();
        assert!(errs1.iter().any(|e| e.kind == "E0302"), "got: {errs1:?}");

        // 2. Cloning `~SecretBuf` -> E0301
        let cloned = r#"
            fn clone_key() -> i64 {
                sb := secret_buf_new(4)
                sb2 := sb
                secret_buf_zeroize(take sb)
                secret_buf_zeroize(take sb2)
                return 0
            }
        "#;
        let errs2 = check_source(cloned).unwrap_err();
        assert!(errs2.iter().any(|e| e.kind == "E0301"), "got: {errs2:?}");

        // 3. Branching on `secret_buf_get(sb, 0)` without `.declassify()` -> E0406
        let branch_leak = r#"
            fn bad_branch() -> i64 {
                sb := secret_buf_new(2)
                _0 := secret_buf_push(inout sb, secret(1234))
                v := secret_buf_get(sb, 0)
                secret_buf_zeroize(take sb)
                if v == secret(1234) { return 1 }
                return 0
            }
        "#;
        let errs3 = check_source(branch_leak).unwrap_err();
        assert!(errs3.iter().any(|e| e.kind == "E0406"), "got: {errs3:?}");
    }

    #[test]
    fn enforces_physical_and_ai_envelopes_watts_joules_temp_stack_tokens_rate_and_determinism() {
        // 1. Power (`watts`) exceeded: 15 W caller calling 45 W callee -> E0414
        let bad_watts = r#"
            @envelope(watts: 45_W)
            fn heavy_gpu() -> i64 { return 1 }
            @envelope(watts: 15_W)
            fn edge_drone() -> i64 { return heavy_gpu() }
        "#;
        let e1 = check_source(bad_watts).unwrap_err();
        assert!(e1.iter().any(|d| d.kind == "E0414"), "got: {e1:?}");

        // 2. Energy (`joules`) & thermal (`max_temp`) exceeded -> E0414
        let bad_thermal = r#"
            @envelope(joules: 10_J, max_temp: 360_K)
            fn thruster_burn() -> i64 { return 1 }
            @envelope(joules: 2_J, max_temp: 330_K)
            fn cruise() -> i64 { return thruster_burn() }
        "#;
        let e2 = check_source(bad_thermal).unwrap_err();
        assert!(
            e2.iter().filter(|d| d.kind == "E0414").count() >= 2,
            "got: {e2:?}"
        );

        // 3. Stack (`max_stack`) exceeded by `arena_new(64)` (528 B > 256 B) -> E0414
        let bad_stack = r#"
            @envelope(max_stack: 256_B)
            fn tiny_isr() -> i64 {
                a := arena_new(64)
                arena_free(take a)
                return 0
            }
        "#;
        let e3 = check_source(bad_stack).unwrap_err();
        assert!(e3.iter().any(|d| d.kind == "E0414"), "got: {e3:?}");

        // 4. Token ceiling (`max_tokens: 0`) calling `!Infer` -> E0414
        let bad_tokens = r#"
            fn ask_llm() -> f64 with !Infer { return 1.0 }
            @envelope(max_tokens: 0)
            fn offline_ctrl() -> f64 with !Infer { return ask_llm() }
        "#;
        let e4 = check_source(bad_tokens).unwrap_err();
        assert!(e4.iter().any(|d| d.kind == "E0414"), "got: {e4:?}");

        // 5. Real-time `@rate(hz: 1000)` (1000 us period) calling 5 ms planner -> E0414
        let bad_rate = r#"
            @envelope(wcet: 5_ms)
            fn slow_planner() -> i64 { return 1 }
            @rate(hz: 1000)
            fn inner_loop() -> i64 { return slow_planner() }
        "#;
        let e5 = check_source(bad_rate).unwrap_err();
        assert!(e5.iter().any(|d| d.kind == "E0414"), "got: {e5:?}");

        // 6. `@envelope(determinism: strict)` rejects `!Clock`, but passes when handled!
        let bad_det = r#"
            @envelope(determinism: strict)
            fn sim_step() -> i64 with !Clock { return 1 }
        "#;
        let e6 = check_source(bad_det).unwrap_err();
        assert!(e6.iter().any(|d| d.kind == "E0415"), "got: {e6:?}");

        let ok_all = r#"
            @envelope(wcet: 200_us, watts: 5_W, joules: 1_J, max_temp: 320_K, max_stack: 128_B)
            fn fast_pid() -> i64 {
                a := arena_new(8)
                arena_free(take a)
                return 1
            }
            @rate(hz: 1000)
            @envelope(watts: 15_W, joules: 2_J, max_temp: 330_K, max_stack: 256_B, determinism: strict)
            fn flight_tick() -> i64 {
                return fast_pid()
            }
        "#;
        check_source(ok_all).expect("valid physical & real-time envelopes should pass");
    }

    #[test]
    fn validates_uuid_json_semver_and_ipv6_compile_time_literals() {
        let ok = r#"
            fn cfg() -> i64 {
                _u := uuid"550e8400-e29b-41d4-a716-446655440000"
                _j := json"{\"ok\": true, \"n\": [1, 2.5, null]}"
                _v := semver"1.2.3-rc.1+build42"
                _ip6 := ip"2001:db8::1/64"
                return 0
            }
        "#;
        check_source(ok).expect("valid uuid/json/semver/ipv6 literals should pass");

        let bad_uuid = r#"fn f() { _u := uuid"not-a-uuid" }"#;
        assert!(check_source(bad_uuid)
            .unwrap_err()
            .iter()
            .any(|d| d.kind == "E0606"));

        let bad_semver = r#"fn f() { _v := semver"1.2" }"#;
        assert!(check_source(bad_semver)
            .unwrap_err()
            .iter()
            .any(|d| d.kind == "E0607"));

        let bad_json = r#"fn f() { _j := json"{\"a\": [1, 2, }" }"#;
        assert!(check_source(bad_json)
            .unwrap_err()
            .iter()
            .any(|d| d.kind == "E0608"));
    }

    #[test]
    fn docgen_renders_markdown_api_with_effects_envelopes_layout_and_merkle_root() {
        let src = r#"
            unit m
            space World
            @layout(bits: 8)
            type CtrlReg = {
                enable: u1 @ 0..1,
                mode:   u2 @ 1..3,
            }
            @rate(hz: 1000)
            @envelope(watts: 15_W, determinism: strict)
            fn step(x: f64) -> f64 requires x >= 0.0 ensures |r| r >= 0.0 {
                return x
            }
        "#;
        let (ast, _) = check_source(src).expect("check ok");
        let md = docgen::render_module_docs("ctrl.apsis", &ast);
        assert!(md.contains("Merkle Root (SHA-256):"), "got:\n{md}");
        assert!(
            md.contains("`type CtrlReg`") && md.contains("`@0..1`"),
            "got:\n{md}"
        );
        assert!(
            md.contains("`@rate(hz: 1000)`") && md.contains("watts: 15_W"),
            "got:\n{md}"
        );
        assert!(md.contains("1 req / 1 ens"), "got:\n{md}");
    }

    #[test]
    fn enforces_exhaustive_enum_match_linear_defer_and_typed_pipes() {
        // 1. Non-exhaustive enum match missing `Mode.Turbo` -> E0310
        let non_exhaustive = r#"
            enum Mode { Fast, Safe, Turbo }
            fn f(m: Mode) -> i64 {
                match m {
                    Mode.Fast => { return 1 }
                    Mode.Safe => { return 2 }
                }
                return 0
            }
        "#;
        let e1 = check_source(non_exhaustive).unwrap_err();
        assert!(
            e1.iter()
                .any(|d| d.kind == "E0310" && d.message.contains("Mode.Turbo")),
            "expected E0310 missing Mode.Turbo, got: {e1:?}"
        );

        // 2. Linear `defer arena_free(take a)` satisfies linearity across early returns
        let defer_ok = r#"
            fn f(early: bool) -> i64 {
                a := arena_new(4)
                defer arena_free(take a)
                if early { return 1 }
                return 2
            }
        "#;
        check_source(defer_ok).expect("linear defer should satisfy linearity");

        // 3. Piping `Secret[i64]` into `print_i64` is statically rejected (`E0406`)
        let bad_pipe = r#"
            fn leak(s: Secret[i64]) with !IO {
                s |> print_i64
            }
        "#;
        let e3 = check_source(bad_pipe).unwrap_err();
        assert!(
            e3.iter().any(|d| d.kind == "E0406"),
            "expected E0406, got: {e3:?}"
        );
    }

    #[test]
    fn enforces_distinct_types_try_operator_and_result_option_exhaustiveness() {
        // 1. Nominal `distinct` type mismatch (E0207)
        let bad_distinct = r#"
            distinct type PhysAddr = i64
            distinct type VirtAddr = i64
            fn read_mmio(p: PhysAddr) -> i64 { return p.raw() }
            fn bad(v: VirtAddr) -> i64 {
                return read_mmio(v)
            }
        "#;
        let e1 = check_source(bad_distinct).unwrap_err();
        assert!(
            e1.iter().any(|d| d.kind == "E0207"),
            "expected E0207, got: {e1:?}"
        );

        let bad_raw = r#"
            distinct type PhysAddr = i64
            fn bad() -> PhysAddr {
                return 4096
            }
        "#;
        let e2 = check_source(bad_raw).unwrap_err();
        assert!(
            e2.iter().any(|d| d.kind == "E0207"),
            "expected E0207, got: {e2:?}"
        );

        // 2. `?` operator misuse (E0208)
        let bad_try_ret = r#"
            fn helper() -> Result[i64, i64] { return Ok(1) }
            fn bad() -> i64 {
                x := helper()?
                return x
            }
        "#;
        let e3 = check_source(bad_try_ret).unwrap_err();
        assert!(
            e3.iter().any(|d| d.kind == "E0208"),
            "expected E0208, got: {e3:?}"
        );

        let bad_try_non_res = r#"
            fn bad(x: i64) -> Result[i64, i64] {
                y := x?
                return Ok(y)
            }
        "#;
        let e4 = check_source(bad_try_non_res).unwrap_err();
        assert!(
            e4.iter().any(|d| d.kind == "E0208"),
            "expected E0208, got: {e4:?}"
        );

        // 3. Non-exhaustive `Result` and `Option` match (E0310)
        let bad_res_match = r#"
            fn f(r: Result[i64, i64]) -> i64 {
                match r {
                    Ok(v) => { return v }
                }
                return 0
            }
        "#;
        let e5 = check_source(bad_res_match).unwrap_err();
        assert!(
            e5.iter().any(|d| d.kind == "E0310"),
            "expected E0310, got: {e5:?}"
        );

        let bad_opt_match = r#"
            fn f(o: Option[i64]) -> i64 {
                match o {
                    Some(v) => { return v }
                }
                return 0
            }
        "#;
        let e6 = check_source(bad_opt_match).unwrap_err();
        assert!(
            e6.iter().any(|d| d.kind == "E0310"),
            "expected E0310, got: {e6:?}"
        );
    }

    #[test]
    fn enforces_certification_profiles_and_enclave_isolation() {
        // 1. `@profile(freestanding)` forbids `!IO` and `dyn` (E0420)
        let bad_free = r#"
            @profile(freestanding)
            unit us
            fn bad_host() with !IO {
                print_i64(1)
            }
        "#;
        let e1 = check_source(bad_free).unwrap_err();
        assert!(
            e1.iter().any(|d| d.kind == "E0420"),
            "expected E0420, got: {e1:?}"
        );

        // 2. `@profile(do178c_a)` forbids `!Infer`, recursion (E0421), and unbounded `while` (E0412)
        let bad_do178 = r#"
            @profile(do178c_a)
            fn rec(n: i64) -> i64 {
                if n <= 0 { return 0 }
                return rec(n - 1)
            }
            @profile(iso26262_d)
            fn bad_ai() with !Infer {}
            @profile(do178c_a)
            fn unbounded(n: i64) -> i64 {
                mut i: i64 = n
                while i > 0 { i -= 1 }
                return i
            }
        "#;
        let e2 = check_source(bad_do178).unwrap_err();
        assert!(
            e2.iter().any(|d| d.kind == "E0421"),
            "expected E0421, got: {e2:?}"
        );
        assert!(
            e2.iter().any(|d| d.kind == "E0412"),
            "expected E0412, got: {e2:?}"
        );

        // 3. `@enclave` forbids host I/O (E0422) and unverified `Claim` crossing boundary (E0403)
        let bad_enclave_io = r#"
            @enclave
            fn leak_net() with !Net {}
        "#;
        let e3 = check_source(bad_enclave_io).unwrap_err();
        assert!(
            e3.iter().any(|d| d.kind == "E0422"),
            "expected E0422, got: {e3:?}"
        );

        let bad_enclave_claim = r#"
            @enclave
            fn seal(x: i64) -> i64 { return x }
            fn caller(c: Claim[i64]) -> i64 {
                return seal(c)
            }
        "#;
        let e4 = check_source(bad_enclave_claim).unwrap_err();
        assert!(
            e4.iter().any(|d| d.kind == "E0403"),
            "expected E0403, got: {e4:?}"
        );
    }

    #[test]
    fn enforces_refinement_subtypes_e0503_across_aliases_calls_and_guards() {
        // 1. Out-of-range literal on refinement alias (`let`)
        let bad_let = r#"
            type Throttle = i64 in 0..=100
            fn bad() -> i64 {
                t: Throttle = 150
                return t
            }
        "#;
        let e1 = check_source(bad_let).unwrap_err();
        assert!(
            e1.iter().any(|d| d.kind == "E0503"),
            "expected E0503, got: {e1:?}"
        );

        // 2. Unguarded parameter returned as refined type
        let bad_ret = r#"
            type Throttle = i64 in 0..=100
            fn bad(x: i64) -> Throttle {
                return x
            }
        "#;
        let e2 = check_source(bad_ret).unwrap_err();
        assert!(
            e2.iter().any(|d| d.kind == "E0503"),
            "expected E0503, got: {e2:?}"
        );

        // 3. Out-of-range call argument to refined parameter
        let bad_call = r#"
            type Throttle = i64 in 0..=100
            fn apply(t: Throttle) -> i64 { return t }
            fn caller() -> i64 {
                return apply(120)
            }
        "#;
        let e3 = check_source(bad_call).unwrap_err();
        assert!(
            e3.iter().any(|d| d.kind == "E0503"),
            "expected E0503, got: {e3:?}"
        );

        // 4. Out-of-range mutable reassignment on refined local
        let bad_assign = r#"
            type Throttle = i64 in 0..=100
            fn bad() -> i64 {
                mut t: Throttle = 60
                t += 50
                return t
            }
        "#;
        let e4 = check_source(bad_assign).unwrap_err();
        assert!(
            e4.iter().any(|d| d.kind == "E0503"),
            "expected E0503, got: {e4:?}"
        );
    }

    #[test]
    fn checks_const_declarations_and_propagates_const_values_to_refinements() {
        // 1. `const` with SI unit mismatch rejected (E0204)
        let bad_unit_const = r#"
            unit m
            unit s
            const BAD: f64[m] = 9.8_s
        "#;
        let e1 = check_source(bad_unit_const).unwrap_err();
        assert!(
            e1.iter().any(|d| d.kind == "E0204"),
            "expected E0204, got: {e1:?}"
        );

        // 2. `const` exceeding refinement subtype rejected (E0503)
        let bad_ref_const = r#"
            type Throttle = i64 in 0..=100
            const TOO_HIGH: i64 = 150
            fn bad() -> Throttle {
                return TOO_HIGH
            }
        "#;
        let e2 = check_source(bad_ref_const).unwrap_err();
        assert!(
            e2.iter().any(|d| d.kind == "E0503"),
            "expected E0503, got: {e2:?}"
        );

        // 3. Valid `const` inside refinement subtype succeeds
        let good_const = r#"
            type Throttle = i64 in 0..=100
            const CRUISE_THROTTLE: i64 = 75
            fn cruise() -> Throttle {
                return CRUISE_THROTTLE
            }
        "#;
        check_source(good_const).expect("valid const should pass");
    }

    #[test]
    fn enforces_struct_field_types_mutability_and_uppercase_const_in_conditions() {
        // 1. Immutable struct field mutation rejected (E0305)
        let bad_mut = r#"
            type Vec2 = { x: i64, y: i64 }
            fn bad() -> i64 {
                p := Vec2 { x: 1, y: 2 }
                p.x = 5
                return p.x
            }
        "#;
        let e1 = check_source(bad_mut).unwrap_err();
        assert!(
            e1.iter().any(|d| d.kind == "E0305"),
            "expected E0305, got: {e1:?}"
        );

        // 2. Struct field SI unit mismatch on StructInit and field assignment (E0204)
        let bad_field_unit = r#"
            unit m
            unit s
            type Pos = { dist: f64[m] }
            fn bad() -> f64[m] {
                mut p := Pos { dist: 1.0_s }
                p.dist = 2.0_s
                return p.dist
            }
        "#;
        let e2 = check_source(bad_field_unit).unwrap_err();
        assert!(
            e2.iter().filter(|d| d.kind == "E0204").count() >= 2,
            "expected E0204, got: {e2:?}"
        );

        // 3. Uppercase `const` directly before `{` in `if`/`while` parses cleanly
        let ok_upper = r#"
            const LIMIT: i64 = 5
            fn count_to_limit() -> i64 {
                mut i: i64 = 0
                while i < LIMIT {
                    i += 1
                }
                if i == LIMIT {
                    return 1
                }
                return 0
            }
        "#;
        check_source(ok_upper).expect("uppercase const in if/while should parse & check");
    }

    #[test]
    fn enforces_trait_conformance_and_impl_method_mutability_and_effects() {
        // 1. Missing trait method rejected (E0601)
        let bad_trait = r#"
            trait Metric {
                fn sq_norm(self: Self) -> i64
                fn manhattan(self: Self) -> i64
            }
            type Vec2 = { x: i64, y: i64 }
            impl Metric for Vec2 {
                fn sq_norm(self: Vec2) -> i64 { return self.x * self.x + self.y * self.y }
            }
        "#;
        let e1 = check_source(bad_trait).unwrap_err();
        assert!(
            e1.iter().any(|d| d.kind == "E0601"),
            "expected E0601, got: {e1:?}"
        );

        // 2. Calling `inout self` method on immutable binding rejected (E0305)
        let bad_inout_method = r#"
            type Vec2 = { x: i64, y: i64 }
            impl Vec2 {
                fn scale(inout self: Vec2, k: i64) { self.x *= k }
            }
            fn bad() -> i64 {
                v := Vec2 { x: 2, y: 3 }
                v.scale(4)
                return v.x
            }
        "#;
        let e2 = check_source(bad_inout_method).unwrap_err();
        assert!(
            e2.iter().any(|d| d.kind == "E0305"),
            "expected E0305, got: {e2:?}"
        );
    }

    #[test]
    fn enforces_type_invariant_blocks_e0504_on_struct_init() {
        let bad_inv = r#"
            type SafeAltitude = {
                alt: f64,
                min_alt: f64,
            } invariant {
                alt >= 0.0
                alt >= min_alt
            }

            fn bad() -> f64 {
                s := SafeAltitude { alt: -5.0, min_alt: 10.0 }
                return s.alt
            }
        "#;
        let err = check_source(bad_inv).unwrap_err();
        assert!(
            err.iter().any(|d| d.kind == "E0504"),
            "expected E0504, got: {err:?}"
        );

        let good_inv = r#"
            type SafeAltitude = {
                alt: f64,
                min_alt: f64,
            } invariant {
                alt >= 0.0
                alt >= min_alt
            }

            fn good() -> f64 {
                s := SafeAltitude { alt: 120.0, min_alt: 10.0 }
                return s.alt
            }
        "#;
        check_source(good_inv).expect("valid invariant should pass");
    }

    #[test]
    fn rejects_break_and_continue_outside_loops_e0311() {
        let bad_break = "fn f() -> i64 { break\n return 0 }";
        let e1 = check_source(bad_break).unwrap_err();
        assert!(
            e1.iter().any(|d| d.kind == "E0311"),
            "expected E0311, got: {e1:?}"
        );

        let bad_cont = "fn f() -> i64 { continue\n return 0 }";
        let e2 = check_source(bad_cont).unwrap_err();
        assert!(
            e2.iter().any(|d| d.kind == "E0311"),
            "expected E0311, got: {e2:?}"
        );
    }

    #[test]
    fn verifies_all_golden_examples() {
        for file in [
            "../../examples/01_uart_mmio.apsis",
            "../../examples/02_epistemic_triage.apsis",
            "../../examples/03_transformer_train.apsis",
            "../../examples/04_drone_mpc.apsis",
            "../../examples/05_quantum_vqe.apsis",
            "../../examples/06_autodiff_flight_demo.apsis",
            "../../examples/07_native_arm64_fib.apsis",
            "../../examples/08_gpu_shader_kernel.apsis",
            "../../examples/09_bio_sql_domains.apsis",
            "../../examples/10_selfhost_compiler_seed.apsis",
            "../../examples/11_selfhost_bytecode_compiler.apsis",
            "../../examples/12_sovereign_runtime.apsis",
            "../../examples/13_constant_time_crypto.apsis",
            "../../examples/14_pqc_and_envelopes.apsis",
            "../../examples/15_colorless_concurrency.apsis",
            "../../examples/16_best_of_all_worlds.apsis",
            "../../examples/17_result_option_distinct.apsis",
            "../../examples/18_enclave_and_profiles.apsis",
            "../../examples/19_refinement_subtypes.apsis",
            "../../examples/20_const_fin_bio.apsis",
            "../../examples/21_scalarized_structs.apsis",
            "../../examples/22_traits_and_impls.apsis",
            "../../examples/23_for_and_arrays.apsis",
            "../../examples/24_generics_monomorph.apsis",
            "../../examples/25_stage1_mini_compiler.apsis",
            "../../examples/26_zk_r1cs_circuit.apsis",
            "../../examples/27_reversible_adjoint.apsis",
            "../../examples/28_second_order_autodiff.apsis",
            "../../examples/29_privacy_and_rewrites.apsis",
            "../../examples/30_dist_raft_break_continue.apsis",
            "../../examples/31_safety_medical_rail_space.apsis",
            "../../examples/32_native_gui_and_mobile.apsis",
            "../../examples/33_satellite_orbit_ccsds.apsis",
            "../../examples/34_ghost_proofs_and_adts.apsis",
            "../../examples/35_os_optim_world.apsis",
            "../../examples/36_match_expr_soa_shard_db.apsis",
            "../../examples/37_chem_regex_quant_core.apsis",
            "../../examples/38_baremetal_arm64_sync_arena_io.apsis",
            "../../examples/39_dsp_net_and_ir_opt.apsis",
            "../../examples/64_omega_grind_cc_lemmas.apsis",
            "../../examples/65_clojure_and_polyglot_ten.apsis",
            "../../examples/66_orbital_safety_sim.apsis",
            "../../examples/67_dlang_and_delphi_seven.apsis",
            "../../examples/68_twelve_types_and_features.apsis",
            "../../examples/69_rattle_totality_stack_and_at.apsis",
            "../../examples/70_solana_ebpf_evm_and_chain.apsis",
            "../../examples/71_agent_native_workflow.apsis",
            "../../examples/72_sound_prove_certified_infusion.apsis",
            "../../examples/73_enterprise_payment_retry_and_eft.apsis",
            "../../examples/74_aviation_atc_space_rail_medical_auto.apsis",
            "../../examples/75_beyond_spark_dafny_blood_dovy.apsis",
            "../../examples/76_universal_retry_space_atc_rail_medical.apsis",
        ] {
            let src = std::fs::read_to_string(
                std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(file),
            )
            .expect("missing example file");
            if let Err(diags) = check_source(&src) {
                panic!("failed verifying {file}: {diags:?}");
            }
        }
    }

    #[test]
    fn enforces_ghost_isolation_and_purity() {
        // 1. Ghost variable cannot leak into runtime return
        let leak_var = r#"
            fn bad(x: i64) -> i64 {
                ghost w := x + 1
                return w
            }
        "#;
        let diags = check_source(leak_var).expect_err("ghost var leak must fail");
        assert!(diags.iter().any(|d| d.kind == "E0505"));

        // 2. Ghost function cannot be called from runtime code
        let call_ghost = r#"
            ghost fn lemma(x: i64) -> i64 { return x * 2 }
            fn bad(x: i64) -> i64 { return lemma(x) }
        "#;
        let diags = check_source(call_ghost).expect_err("ghost fn call in runtime must fail");
        assert!(diags.iter().any(|d| d.kind == "E0505"));

        // 3. Ghost function cannot declare effects
        let impure_ghost = r#"
            ghost fn bad_lemma(x: i64) -> i64 with !IO { return x }
        "#;
        let diags = check_source(impure_ghost).expect_err("impure ghost fn must fail");
        assert!(diags.iter().any(|d| d.kind == "E0505"));

        // 4. Valid ghost witness + ghost_assert passes cleanly
        let ok_src = r#"
            ghost fn non_neg(x: i64) -> bool { return x >= 0 }
            fn good(x: i64) -> i64 {
                ghost w := non_neg(x)
                ghost_assert(w)
                return x + 1
            }
        "#;
        check_source(ok_src).expect("valid ghost usage should pass");
    }

    #[test]
    fn enforces_soa_shard_match_expr_and_verifies_contract_repair() {
        // 1. @soa rejects non-scalar field (E0423)
        let bad_soa = r#"
            @soa(align: 64)
            type BadLane = { x: f64, label: Str }
        "#;
        let diags = check_source(bad_soa).expect_err("@soa with Str must fail");
        assert!(diags.iter().any(|d| d.kind == "E0423"));

        // 2. @shard rejects non-power-of-two tp and non-divisible tensor dim (E0424)
        let bad_shard = r#"
            @shard(tp: 3)
            fn f(x: Tensor[bf16, [4, 16]]) -> Tensor[bf16, [4, 16]] { return x }
        "#;
        let diags = check_source(bad_shard).expect_err("@shard(tp: 3) must fail");
        assert!(diags.iter().any(|d| d.kind == "E0424"));

        let bad_div = r#"
            @shard(tp: 8)
            fn f(x: Tensor[bf16, [4, 12]]) -> Tensor[bf16, [4, 12]] { return x }
        "#;
        let diags = check_source(bad_div).expect_err("@shard non-divisible dim must fail");
        assert!(diags.iter().any(|d| d.kind == "E0424"));

        // 3. Non-exhaustive match expression rejected (E0310)
        let bad_match = r#"
            enum Mode { A, B }
            fn f(m: Mode) -> i64 {
                x := match m { Mode.A => 1 }
                return x
            }
        "#;
        let diags = check_source(bad_match).expect_err("non-exhaustive match expr must fail");
        assert!(diags.iter().any(|d| d.kind == "E0310"));

        // 4. Counterexample-guided `apsis repair` repairs failing `ensures` and proves 0 diagnostics
        let broken_contract = r#"
            fn safe_throttle(x: i64) -> i64
                ensures |r| r >= 0 && r <= 100
            {
                return x * 2
            }
        "#;
        assert!(check_source(broken_contract).is_err());
        let rep = repair::repair_source(broken_contract).expect("repair runs");
        assert_eq!(rep.patches.len(), 1);
        assert!(rep.patches[0].after.contains("clamp_i64"));
        assert!(
            rep.verified,
            "repaired source must pass full static verification"
        );
    }

    #[test]
    fn validates_regex_and_smiles_literals_and_smt_match_expr() {
        // 1. Valid regex & smiles literals pass
        let ok_lits = r#"
            fn f() -> i64 {
                _r := regex"^(foo|bar)+[0-9]*$"
                _s1 := smiles"CC(=O)Oc1ccccc1C(=O)O"
                _s2 := smiles"ClC(Cl)Cl"
                return 1
            }
        "#;
        check_source(ok_lits).expect("valid regex & smiles literals");

        // 2. Invalid regex (unclosed paren, leading quantifier, unclosed class) -> E0610
        for bad in [
            r#"fn f() { _r := regex"(abc" }"#,
            r#"fn f() { _r := regex"*abc" }"#,
            r#"fn f() { _r := regex"[abc" }"#,
        ] {
            let diags = check_source(bad).expect_err("invalid regex must fail");
            assert!(
                diags.iter().any(|d| d.kind == "E0610"),
                "expected E0610 for {bad}"
            );
        }

        // 3. Invalid smiles (unclosed ring, invalid atom) -> E0611
        for bad in [
            r#"fn f() { _s := smiles"c1ccccc" }"#,
            r#"fn f() { _s := smiles"C(Q)C" }"#,
        ] {
            let diags = check_source(bad).expect_err("invalid smiles must fail");
            assert!(
                diags.iter().any(|d| d.kind == "E0611"),
                "expected E0611 for {bad}"
            );
        }

        // 4. apsis-smt proves `ensures` on `Expr::MatchExpr` and catches violations (`E0501`)
        let bad_match_contract = r#"
            fn bad_gain(m: i64) -> i64
                ensures |g| g >= 1 && g <= 10
            {
                return match m {
                    0 => 1,
                    1 => 50,
                    _ => 5,
                }
            }
        "#;
        let diags = check_source(bad_match_contract).expect_err("violated match ensures must fail");
        assert!(diags.iter().any(|d| d.kind == "E0501"));

        // 5. docgen renders `ghost fn` lemmas accurately
        let ghost_doc_src = r#"
            ghost fn inv_ok(x: i64) -> bool { return x >= 0 }
            fn step(x: i64) -> i64 { return x + 1 }
        "#;
        let (gast, _) = check_source(ghost_doc_src).expect("check ok");
        let md = docgen::render_module_docs("ghost_demo", &gast);
        assert!(md.contains("`ghost fn inv_ok(x: i64) -> bool`"));
        assert!(md.contains("`fn step(x: i64) -> i64`"));
    }

    #[test]
    fn enforces_match_guards_loop_invariants_and_ghost_blocks() {
        // 1. Guarded match without unguarded fallback must fail exhaustiveness (E0310)
        let non_exhaustive_guard = r#"
            enum Mode { A, B }
            fn f(m: Mode, x: i64) -> i64 {
                return match m {
                    Mode.A if x > 0 => 1,
                    Mode.B => 2,
                }
            }
        "#;
        let diags = check_source(non_exhaustive_guard)
            .expect_err("guarded arm alone does not cover Mode.A");
        assert!(diags.iter().any(|d| d.kind == "E0310"), "got {diags:?}");

        // 2. Guarded match expression with interval-proved postcondition passes
        let guarded_abs = r#"
            fn abs_val(x: i64) -> i64
                ensures |r| r >= 0
            {
                return match x {
                    v if v >= 0 => v,
                    v => -v,
                }
            }
        "#;
        check_source(guarded_abs).expect("guarded abs ensures r >= 0 should verify");

        // 3. Valid `while ... invariant` passes; violated entry or inductive invariant fails (E0506)
        let valid_loop_inv = r#"
            fn sum_to(n: i64) -> i64
                requires n >= 0
                requires n <= 20
            {
                mut acc: i64 = 0
                mut i: i64 = 0
                while i < n invariant acc >= 0 && i <= n {
                    i += 1
                    acc += i
                }
                return acc
            }
        "#;
        check_source(valid_loop_inv).expect("valid loop invariant must pass");

        let bad_entry_inv = r#"
            fn bad_entry(n: i64) -> i64
                requires n >= 0
            {
                mut acc: i64 = -5
                mut i: i64 = 0
                while i < n invariant acc >= 0 {
                    i += 1
                    acc += 1
                }
                return acc
            }
        "#;
        let diags = check_source(bad_entry_inv).expect_err("entry violation must fail");
        assert!(diags.iter().any(|d| d.kind == "E0506"), "got {diags:?}");

        let bad_step_inv = r#"
            fn bad_step(n: i64) -> i64
                requires n >= 1
                requires n <= 10
            {
                mut acc: i64 = 0
                mut i: i64 = 0
                while i < n invariant acc >= 0 {
                    i += 1
                    acc -= 1
                }
                return acc
            }
        "#;
        let diags = check_source(bad_step_inv).expect_err("inductive step violation must fail");
        assert!(diags.iter().any(|d| d.kind == "E0506"), "got {diags:?}");

        // 4. `ghost { ... }` block rejects mutating runtime variables (E0505)
        let bad_ghost_block = r#"
            fn f() -> i64 {
                mut x: i64 = 1
                ghost {
                    x = 2
                }
                return x
            }
        "#;
        let diags = check_source(bad_ghost_block)
            .expect_err("ghost block must not mutate runtime variable");
        assert!(diags.iter().any(|d| d.kind == "E0505"), "got {diags:?}");

        // 5. Tuple destructuring arity mismatch & out-of-bounds tuple index (E0308)
        let bad_tuple_arity = r#"
            fn f() -> i64 {
                t := (1, 2)
                (a, b, c) := t
                return a + b + c
            }
        "#;
        let diags = check_source(bad_tuple_arity).expect_err("tuple arity mismatch must fail");
        assert!(diags.iter().any(|d| d.kind == "E0308"), "got {diags:?}");

        let bad_tuple_idx = r#"
            fn f() -> i64 {
                t := (1, 2)
                return t.5
            }
        "#;
        let diags = check_source(bad_tuple_idx).expect_err("tuple OOB index must fail");
        assert!(diags.iter().any(|d| d.kind == "E0308"), "got {diags:?}");

        // 6. Unknown named argument (E0312) and missing required argument (E0313)
        let bad_named_arg = r#"
            fn affine(x: i64, scale: i64 = 2) -> i64 { return x * scale }
            fn main() -> i64 { return affine(x: 3, nope: 4) }
        "#;
        let diags = check_source(bad_named_arg).expect_err("unknown named arg must fail");
        assert!(diags.iter().any(|d| d.kind == "E0312"), "got {diags:?}");

        let missing_req_arg = r#"
            fn affine(x: i64, scale: i64 = 2) -> i64 { return x * scale }
            fn main() -> i64 { return affine(scale: 5) }
        "#;
        let diags = check_source(missing_req_arg).expect_err("missing required arg must fail");
        assert!(diags.iter().any(|d| d.kind == "E0313"), "got {diags:?}");
    }

    #[test]
    fn enforces_const_fn_purity_and_interprocedural_smt_preconds_and_bounds() {
        let impure_const = r#"
            const fn bad_const(x: i64) -> i64 with !IO {
                print_i64(x)
                return x
            }
        "#;
        let diags = check_source(impure_const).expect_err("const fn with !IO must fail");
        assert!(diags.iter().any(|d| d.kind == "E0314"), "got {diags:?}");

        let bad_precond = r#"
            fn thrust(pct: i64) -> i64
                requires pct >= 0
            {
                return pct * 2
            }
            fn main() -> i64 {
                return thrust(-5)
            }
        "#;
        let diags = check_source(bad_precond).expect_err("violated requires at callsite must fail");
        assert!(diags.iter().any(|d| d.kind == "E0507"), "got {diags:?}");

        let bad_bounds = r#"
            fn main() -> i64 {
                arr := [10, 20, 30]
                return arr[5]
            }
        "#;
        let diags = check_source(bad_bounds).expect_err("out-of-bounds array index must fail");
        assert!(diags.iter().any(|d| d.kind == "E0508"), "got {diags:?}");

        let valid = r#"
            fn thrust(pct: i64) -> i64
                requires pct >= 0
            {
                return pct * 2
            }
            fn main() -> i64 {
                arr := [10, 20, 30]
                return thrust(arr[2])
            }
        "#;
        check_source(valid).expect("valid callsite and in-bounds index must pass");
    }

    #[test]
    fn enforces_spark_aorte_divzero_depends_flow_and_linear_tx() {
        let div_zero = r#"
            fn boom(x: i64) -> i64 {
                d := 5 - 5
                return x / d
            }
        "#;
        let diags = check_source(div_zero).expect_err("provable divide by zero must fail E0509");
        assert!(diags.iter().any(|d| d.kind == "E0509"), "got {diags:?}");

        let bad_depends = r#"
            @depends(public_x)
            fn leaky(public_x: i64, secret_y: i64) -> i64 {
                t := public_x + secret_y
                return t
            }
        "#;
        let diags =
            check_source(bad_depends).expect_err("undeclared @depends flow must fail E0510");
        assert!(diags.iter().any(|d| d.kind == "E0510"), "got {diags:?}");

        let leaked_tx = r#"
            fn forgot_commit() -> i64 {
                tx := tx_begin()
                return 42
            }
        "#;
        let diags = check_source(leaked_tx).expect_err("unconsumed linear ~Tx must fail");
        assert!(!diags.is_empty(), "expected linear leak diagnostic");
    }

    #[test]
    fn enforces_spark_aorte_overflow_and_shift_bounds_e0511() {
        // 1. Provable `i8` addition overflow
        let i8_ovf = r#"
            fn add_i8(a: i8, b: i8) -> i8
                requires a >= 100 && b >= 50
            {
                return a + b
            }
        "#;
        let diags = check_source(i8_ovf).expect_err("i8 overflow must fail E0511");
        assert!(diags.iter().any(|d| d.kind == "E0511"), "got {diags:?}");

        // 2. Provable `u8` subtraction underflow
        let u8_udf = r#"
            fn sub_u8(a: u8, b: u8) -> u8
                requires a <= 10 && b >= 20
            {
                return a - b
            }
        "#;
        let diags = check_source(u8_udf).expect_err("u8 underflow must fail E0511");
        assert!(diags.iter().any(|d| d.kind == "E0511"), "got {diags:?}");

        // 3. Narrow typed initializer overflow
        let init_ovf = r#"
            fn bad_init() -> i8 {
                x: i8 = 200
                return x
            }
        "#;
        let diags = check_source(init_ovf).expect_err("i8 init overflow must fail E0511");
        assert!(diags.iter().any(|d| d.kind == "E0511"), "got {diags:?}");

        // 4. Exact 128-bit `i64::MAX + 1` overflow
        let i64_ovf = r#"
            fn max_plus_one() -> i64 {
                return 9223372036854775807 + 1
            }
        "#;
        let diags = check_source(i64_ovf).expect_err("i64::MAX + 1 must fail E0511");
        assert!(diags.iter().any(|d| d.kind == "E0511"), "got {diags:?}");

        // 5. Signed `MIN / -1` division overflow on `i8`
        let min_div = r#"
            fn div_min(a: i8) -> i8
                requires a == -128
            {
                return a / -1
            }
        "#;
        let diags = check_source(min_div).expect_err("i8 MIN / -1 must fail E0511");
        assert!(diags.iter().any(|d| d.kind == "E0511"), "got {diags:?}");

        // 6. Out-of-range shift (`<< 64` on `i64`, `<<= 8` on `u8`, `>> -1`)
        let bad_shl = r#"
            fn shift_boom(x: i64) -> i64 {
                return x << 64
            }
        "#;
        let diags = check_source(bad_shl).expect_err("shift by 64 must fail E0511");
        assert!(diags.iter().any(|d| d.kind == "E0511"), "got {diags:?}");

        let bad_u8_shl = r#"
            fn u8_shift_boom(mut b: u8) -> u8 {
                b <<= 8
                return b
            }
        "#;
        let diags = check_source(bad_u8_shl).expect_err("u8 shift by 8 must fail E0511");
        assert!(diags.iter().any(|d| d.kind == "E0511"), "got {diags:?}");

        let neg_shr = r#"
            fn neg_shift(x: i64) -> i64 {
                return x >> -1
            }
        "#;
        let diags = check_source(neg_shr).expect_err("negative shift must fail E0511");
        assert!(diags.iter().any(|d| d.kind == "E0511"), "got {diags:?}");

        // 7. Compound `/= 0` caught as E0509
        let div_assign_zero = r#"
            fn div_assign_boom(mut x: i64) -> i64 {
                d := 3 - 3
                x /= d
                return x
            }
        "#;
        let diags = check_source(div_assign_zero).expect_err("x /= 0 must fail E0509");
        assert!(diags.iter().any(|d| d.kind == "E0509"), "got {diags:?}");

        // 8. Valid bounded narrow arithmetic and shift pass cleanly
        let valid = r#"
            fn safe_add(a: u8, b: u8) -> u8
                requires a <= 100 && b <= 100
            {
                s := a << 1
                _ := s
                out: u8 = a + b
                return out
            }
        "#;
        check_source(valid).expect("bounded u8 arithmetic and shift must pass");
    }

    #[test]
    fn enforces_spark_decreases_termination_e0512_and_invariant_propagation() {
        // 1. Variant that fails to strictly decrease -> E0512
        let non_dec = r#"
            fn stuck_loop(n: i64) -> i64
                requires n >= 1 && n <= 10
            {
                mut i := n
                while i > 0 decreases i {
                    i = i + 0
                }
                return i
            }
        "#;
        let diags = check_source(non_dec).expect_err("non-decreasing variant must fail E0512");
        assert!(diags.iter().any(|d| d.kind == "E0512"), "got {diags:?}");

        // 2. Negative variant while loop condition holds -> E0512
        let neg_dec = r#"
            fn neg_variant(n: i64) -> i64
                requires n >= 1 && n <= 10
            {
                mut i := n
                while i > 0 decreases 0 - i {
                    i -= 1
                }
                return i
            }
        "#;
        let diags = check_source(neg_dec).expect_err("negative decreases variant must fail E0512");
        assert!(diags.iter().any(|d| d.kind == "E0512"), "got {diags:?}");

        // 3. Valid `invariant` + `decreases` proves post-loop `ensures`
        let valid = r#"
            fn countdown(start: i64) -> i64
                requires start >= 0 && start <= 20
                ensures |r| r >= 0 && r <= 0
            {
                mut rem := start
                while rem > 0 invariant rem >= 0 decreases rem {
                    rem -= 1
                }
                return rem
            }
        "#;
        check_source(valid).expect("valid invariant + decreases + post-loop ensures must pass");

        // 4. False post-loop `ensures` disproved by loop invariant + !cond
        let bad_post = r#"
            fn bad_countdown(start: i64) -> i64
                requires start >= 0 && start <= 20
                ensures |r| r > 0
            {
                mut rem := start
                while rem > 0 invariant rem >= 0 decreases rem {
                    rem -= 1
                }
                return rem
            }
        "#;
        let diags = check_source(bad_post).expect_err("false post-loop ensures must fail E0501");
        assert!(diags.iter().any(|d| d.kind == "E0501"), "got {diags:?}");
    }

    #[test]
    fn enforces_true_old_prestate_and_implicit_depends_flow() {
        // 1. True pre-state `old(x)` vs mutated `inout` post-state `x`
        let valid_old = r#"
            fn bump(inout x: i64)
                requires x >= 0 && x <= 100
                ensures x > old(x)
            {
                x += 1
            }
        "#;
        check_source(valid_old).expect("x > old(x) after x += 1 must pass");

        let invalid_old = r#"
            fn wrong_bump(inout x: i64)
                requires x >= 0 && x <= 100
                ensures x < old(x)
            {
                x += 1
            }
        "#;
        let diags = check_source(invalid_old).expect_err("x < old(x) after x += 1 must fail E0501");
        assert!(diags.iter().any(|d| d.kind == "E0501"), "got {diags:?}");

        // 2. Implicit control-flow leak under `@depends` caught as E0510
        let implicit_leak = r#"
            @depends(public_x)
            fn sneaky(public_x: i64, secret_y: i64) -> i64 {
                mut res := public_x
                if secret_y > 0 {
                    res = 1
                }
                return res
            }
        "#;
        let diags =
            check_source(implicit_leak).expect_err("implicit control-flow leak must fail E0510");
        assert!(diags.iter().any(|d| d.kind == "E0510"), "got {diags:?}");
    }

    #[test]
    fn enforces_compositional_ensures_and_static_assert_e0513() {
        // 1. Provably false `assert(...)` rejected with E0513
        let bad_assert = r#"
            fn boom(x: i64) -> i64
                requires x >= 5
            {
                assert(x < 0)
                return x
            }
        "#;
        let diags = check_source(bad_assert).expect_err("false assert must fail E0513");
        assert!(diags.iter().any(|d| d.kind == "E0513"), "got {diags:?}");

        // 2. Compositional `ensures` propagation: callee `ensures` bounds prove caller `assert`,
        //    downstream `requires`, array bounds, and caller's own `ensures`
        let valid_comp = r#"
            fn clamp_pos(x: i64) -> i64
                ensures |r| r >= 1 && r <= 4
            {
                if x < 1 { return 1 }
                if x > 4 { return 4 }
                return x
            }
            fn take_pos(d: i64) -> i64
                requires d >= 1 && d <= 4
            {
                return 100 / d
            }
            fn caller(x: i64) -> i64
                ensures |r| r >= 2 && r <= 10
            {
                d := clamp_pos(x)
                assert(d >= 1 && d <= 4)
                _ := take_pos(d)
                arr := [10, 20, 30, 40]
                _ := arr[d - 1]
                return d + 1
            }
        "#;
        check_source(valid_comp).expect("compositional ensures propagation must pass");

        // 3. Callee `ensures` bounds ALSO catch caller violations (`E0513`, `E0507`, `E0508`)
        let bad_comp = r#"
            fn clamp_pos(x: i64) -> i64
                ensures |r| r >= 1 && r <= 4
            {
                if x < 1 { return 1 }
                if x > 4 { return 4 }
                return x
            }
            fn bad_caller(x: i64) -> i64 {
                d := clamp_pos(x)
                assert(d > 10)
                return d
            }
        "#;
        let diags = check_source(bad_comp)
            .expect_err("assert contradicting callee ensures must fail E0513");
        assert!(diags.iter().any(|d| d.kind == "E0513"), "got {diags:?}");

        let bad_oob = r#"
            fn clamp_pos(x: i64) -> i64
                ensures |r| r >= 1 && r <= 4
            {
                if x < 1 { return 1 }
                if x > 4 { return 4 }
                return x
            }
            fn bad_idx(x: i64) -> i64 {
                d := clamp_pos(x)
                arr := [1, 2, 3, 4]
                return arr[d + 4]
            }
        "#;
        let diags =
            check_source(bad_oob).expect_err("OOB index from callee ensures must fail E0508");
        assert!(diags.iter().any(|d| d.kind == "E0508"), "got {diags:?}");
    }

    #[test]
    fn enforces_spark_vacuous_requires_and_strict_dead_branch_e0514() {
        // 1. Contradictory `requires` precondition -> E0514
        let vacuous = r#"
            fn impossible(x: i64) -> i64
                requires x > 10 && x < 5
            {
                return x
            }
        "#;
        let diags = check_source(vacuous).expect_err("contradictory requires must fail E0514");
        assert!(diags.iter().any(|d| d.kind == "E0514"), "got {diags:?}");

        // 2. Contradictory unsigned `requires u < 0` -> E0514
        let vacuous_u8 = r#"
            fn impossible_u8(u: u8) -> u8
                requires u < 0
            {
                return u
            }
        "#;
        let diags = check_source(vacuous_u8).expect_err("u8 < 0 requires must fail E0514");
        assert!(diags.iter().any(|d| d.kind == "E0514"), "got {diags:?}");

        // 3. Unreachable `else` branch under `@profile(do178c_a)` -> E0514
        let dead_else = r#"
            @profile(do178c_a)
            fn flight_dead(x: i64) -> i64
                requires x >= 10
            {
                if x >= 5 {
                    return x
                } else {
                    return 0
                }
            }
        "#;
        let diags = check_source(dead_else).expect_err("dead else under do178c_a must fail E0514");
        assert!(diags.iter().any(|d| d.kind == "E0514"), "got {diags:?}");

        // 4. Feasible branches under `@profile(do178c_a)` pass cleanly
        let valid_flight = r#"
            @profile(do178c_a)
            fn flight_ok(x: i64) -> i64
                requires x >= 0 && x <= 100
            {
                if x > 50 {
                    return 50
                } else {
                    return x
                }
            }
        "#;
        check_source(valid_flight).expect("feasible branches under do178c_a must pass");
    }

    #[test]
    fn enforces_aura_authorization_gates_and_linear_grants() {
        // 1. Unauthorized call to `@authorize(FlightDirector)` without `~Grant` or matching role -> E0425
        let unauthorized = r#"
            @authorize(FlightDirector)
            fn fire_stage(x: i64) -> i64 {
                return x + 1
            }
            fn rogue_caller() -> i64 {
                return fire_stage(10)
            }
        "#;
        let diags = check_source(unauthorized).expect_err("unauthorized call must fail E0425");
        assert!(diags.iter().any(|d| d.kind == "E0425"), "got {diags:?}");

        // 2. Authorized call via linear `~Grant` token (consumed once) -> passes
        let with_grant = r#"
            @authorize(FlightDirector)
            fn fire_stage(take g: ~Grant, x: i64) -> i64 {
                pid := grant_consume(take g)
                return pid + x
            }
            fn authorized_caller() -> i64 {
                g := grant_issue(7)
                return fire_stage(take g, 10)
            }
        "#;
        check_source(with_grant).expect("authorized call with linear ~Grant must pass");

        // 3. Leaked `~Grant` token -> linear conservation error E0302
        let leaked_grant = r#"
            fn leak() -> i64 {
                g := grant_issue(9)
                return 0
            }
        "#;
        let diags = check_source(leaked_grant).expect_err("leaked ~Grant must fail E0302");
        assert!(diags.iter().any(|d| d.kind == "E0302"), "got {diags:?}");
    }

    #[test]
    fn enforces_austral_capability_firewalls_and_no_ambient_effects() {
        // 1. `@no_ambient_effects` forbids ambient `!Net` / `!FS` / `!Actuator` -> E0426
        let bad_ambient = r#"
            @no_ambient_effects
            fn sneaky_net() -> i64 with !Net {
                return 1
            }
        "#;
        let diags = check_source(bad_ambient).expect_err("ambient !Net must fail E0426");
        assert!(diags.iter().any(|d| d.kind == "E0426"), "got {diags:?}");

        // 2. `import std.math.{clamp_i64} allow !Pure` succeeds through loader
        let mut visited = std::collections::BTreeSet::new();
        let pure_import = r#"
            import std.math.{clamp_i64} allow !Pure
            fn main() -> i64 {
                return clamp_i64(50, 0, 10)
            }
        "#;
        let m = loader::resolve_source_with_imports(pure_import, None, &mut visited)
            .expect("pure std.core import with allow !Pure must succeed");
        Checker::new()
            .check_module(&m)
            .expect("pure imported module must type-check");

        // 3. Sibling module declaring `with !Net` imported with `allow !Pure` -> E0426
        let tmp_dir = std::env::temp_dir().join("apsis_austral_firewall_test");
        let _ = std::fs::create_dir_all(&tmp_dir);
        let sub_path = tmp_dir.join("net_helper.apsis");
        std::fs::write(
            &sub_path,
            "fn fetch_remote() -> i64 with !Net { return 42 }\n",
        )
        .unwrap();

        let denied_src = r#"
            import net_helper.{fetch_remote} allow !Pure
            fn main() -> i64 with !Net { return fetch_remote() }
        "#;
        let mut v1 = std::collections::BTreeSet::new();
        let err = loader::resolve_source_with_imports(denied_src, Some(&tmp_dir), &mut v1)
            .expect_err("import with allow !Pure must reject !Net function with E0426");
        assert!(err.iter().any(|d| d.kind == "E0426"), "got {err:?}");

        // 4. Same sibling module imported with `allow !Net` -> succeeds
        let allowed_src = r#"
            import net_helper.{fetch_remote} allow !Net
            fn main() -> i64 with !Net { return fetch_remote() }
        "#;
        let mut v2 = std::collections::BTreeSet::new();
        let ok_mod = loader::resolve_source_with_imports(allowed_src, Some(&tmp_dir), &mut v2)
            .expect("import with allow !Net must permit !Net function");
        Checker::new()
            .check_module(&ok_mod)
            .expect("allowed !Net import must type-check");
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn supports_koka_effect_polymorphism_and_hylo_mutable_projections() {
        // 1. Koka `with !E` effect polymorphism works in both `@profile(freestanding)` and `with !IO`
        let koka_ok = r#"
            fn id_poly[T, !E](x: T) -> T with !E {
                return x
            }
            @profile(freestanding)
            fn pure_use(x: i64) -> i64 {
                return id_poly[i64](x)
            }
            fn io_use(x: i64) -> i64 with !IO {
                return id_poly[i64](x)
            }
        "#;
        check_source(koka_ok)
            .expect("Koka effect-polymorphic function must work in pure & IO callers");

        // 2. Hylo mutable projections: disjoint `inout arr[0], inout arr[1]` and `inout p.x, inout p.y` pass
        let hylo_ok = r#"
            type Pair = { x: i64, y: i64 }
            fn swap(inout a: i64, inout b: i64) {
                t := a
                a = b
                b = t
            }
            fn test_proj() -> i64 {
                mut p := Pair { x: 1, y: 2 }
                swap(inout p.x, inout p.y)
                mut arr := [10, 20, 30]
                swap(inout arr[0], inout arr[2])
                return p.x + arr[0]
            }
        "#;
        check_source(hylo_ok).expect("disjoint Hylo inout projections must pass");

        // 3. Overlapping `inout arr[0], inout arr[0]` rejected with E0304
        let hylo_overlap = r#"
            fn swap(inout a: i64, inout b: i64) {
                t := a
                a = b
                b = t
            }
            fn bad_proj() {
                mut arr := [10, 20]
                swap(inout arr[0], inout arr[0])
            }
        "#;
        let diags =
            check_source(hylo_overlap).expect_err("overlapping inout arr[0] must fail E0304");
        assert!(diags.iter().any(|d| d.kind == "E0304"), "got {diags:?}");
    }

    #[test]
    fn enforces_fs_capability_and_epistemic_gates() {
        // 1. Calling `fs_write_str` without `with !FS` -> E0401
        let no_fs = r#"
            fn bad() -> i64 {
                return fs_write_str("/tmp/x", "hi")
            }
        "#;
        let diags = check_source(no_fs).expect_err("fs_write_str without !FS must fail E0401");
        assert!(diags.iter().any(|d| d.kind == "E0401"), "got {diags:?}");

        // 2. `@no_ambient_effects` forbids `with !FS` -> E0426
        let no_ambient = r#"
            @no_ambient_effects
            fn bad_ambient() -> i64 with !FS {
                return fs_exists("/tmp/x")
            }
        "#;
        let diags =
            check_source(no_ambient).expect_err("@no_ambient_effects with !FS must fail E0426");
        assert!(diags.iter().any(|d| d.kind == "E0426"), "got {diags:?}");

        // 3. `Untrusted[Str]` path into `fs_exists` -> E0403
        let tainted_fs = r#"
            fn bad_taint(p: Untrusted[Str]) -> i64 with !FS {
                return fs_exists(p)
            }
        "#;
        let diags = check_source(tainted_fs).expect_err("untrusted path to !FS must fail E0403");
        assert!(diags.iter().any(|d| d.kind == "E0403"), "got {diags:?}");
    }

    #[test]
    fn enforces_vlang_or_blocks_embed_file_and_strict_unused_e0515() {
        // 1. `or { ... }` on non-Result/Option -> E0208
        let bad_or = r#"
            fn f(x: i64) -> i64 {
                return x or { 0 }
            }
        "#;
        let diags = check_source(bad_or).expect_err("or on i64 must fail E0208");
        assert!(diags.iter().any(|d| d.kind == "E0208"), "got {diags:?}");

        // 2. `@strict_unused` catches unused local -> E0515, allows `_prefix`
        let bad_unused = r#"
            @strict_unused
            fn f(x: i64) -> i64 {
                dead_var := 123
                return x
            }
        "#;
        let diags = check_source(bad_unused)
            .expect_err("unused local under @strict_unused must fail E0515");
        assert!(diags.iter().any(|d| d.kind == "E0515"), "got {diags:?}");

        let ok_unused = r#"
            @strict_unused
            fn f(x: i64) -> i64 {
                _ok_ignored := 123
                return x
            }
        "#;
        check_source(ok_unused).expect("_prefixed unused local must pass @strict_unused");

        // 3. `@embed_file` missing file -> E0023
        let mut visited = std::collections::BTreeSet::new();
        let bad_embed = r#"
            fn main() -> i64 {
                s := @embed_file("does_not_exist_12345.txt")
                return str_len(s)
            }
        "#;
        let err = loader::resolve_source_with_imports(bad_embed, None, &mut visited)
            .expect_err("missing @embed_file must fail E0023");
        assert!(err.iter().any(|d| d.kind == "E0023"), "got {err:?}");

        // 4. Module-level `@static_assert(cond)` passes on true and fails E0516 on false
        let good_sa = r#"
            const PAGE: i64 = 4096
            @static_assert(PAGE == 4096 && (PAGE & 4095) == 0)
            fn main() -> i64 { return PAGE }
        "#;
        check_source(good_sa).expect("valid @static_assert must pass");

        let bad_sa = r#"
            const PAGE: i64 = 1000
            @static_assert((PAGE & 4095) == 0)
            fn main() -> i64 { return PAGE }
        "#;
        let diags = check_source(bad_sa).expect_err("false @static_assert must fail E0516");
        assert!(diags.iter().any(|d| d.kind == "E0516"), "got {diags:?}");
    }

    #[test]
    fn enforces_isr_where_clauses_and_value_and_grad_spec_features() {
        // 1. `@isr` forbids blocking host effects (`!IO`, `!FS`, `!Net`) -> E0427
        let bad_isr_io = r#"
            @isr(irq: 5)
            fn bad_handler(x: i64) -> i64 with !IO {
                return x
            }
        "#;
        let diags = check_source(bad_isr_io).expect_err("@isr with !IO must fail E0427");
        assert!(diags.iter().any(|d| d.kind == "E0427"), "got {diags:?}");

        // 2. `@isr` rejects negative IRQ line -> E0427
        let bad_isr_irq = r#"
            @isr(irq: -1)
            fn bad_irq(x: i64) -> i64 {
                return x
            }
        "#;
        let diags = check_source(bad_isr_irq).expect_err("@isr with negative irq must fail E0427");
        assert!(diags.iter().any(|d| d.kind == "E0427"), "got {diags:?}");

        // 3. Valid `@isr`, `where` clause, and `value_and_grad_*` tuple destructuring pass
        let ok_spec = r#"
            @isr(irq: 14)
            fn ok_isr(x: i64) -> i64 { return x + 1 }

            fn id_w[T](x: T) -> T where T: Copy { return x }

            fn sq(x: f64) -> f64 { return x * x }

            fn main() -> i64 {
                (v, dv) := value_and_grad_sq(3.0)
                return ok_isr(0) + id_w[i64](1) + f64_to_i64(v + dv)
            }
        "#;
        check_source(ok_spec).expect("valid @isr, where clause, and value_and_grad_* must pass");
    }

    #[test]
    fn enforces_perceive_and_with_ancilla_spec_features() {
        // 1. `@perceive` without `!Sensor` and without `Claim[...]` return -> E0428
        let bad_perceive = r#"
            @perceive(source: "cam0")
            fn raw_frame(x: i64) -> i64 {
                return x
            }
        "#;
        let diags = check_source(bad_perceive)
            .expect_err("@perceive without !Sensor/Claim must fail E0428");
        assert!(
            diags.iter().filter(|d| d.kind == "E0428").count() >= 2,
            "got {diags:?}"
        );

        // 2. `with_ancilla` without `!QPU` -> E0401
        let bad_anc = r#"
            fn no_qpu() {
                with_ancilla(|inout anc| {
                    h_gate(inout anc)
                })
            }
        "#;
        let diags = check_source(bad_anc).expect_err("with_ancilla without !QPU must fail E0401");
        assert!(diags.iter().any(|d| d.kind == "E0401"), "got {diags:?}");

        // 3. Valid `@perceive` + `with_ancilla` pass cleanly
        let ok = r#"
            @perceive(source: "lidar0")
            fn read_lidar(x: i64) -> Claim[i64] with !Sensor {
                return claim_from_i64(x)
            }

            @quantum
            fn anc_demo() -> f64 with !QPU {
                mut q: ~Qubit = alloc_zero_qubit()
                with_ancilla(|inout anc| {
                    cnot_gate(inout q, inout anc)
                })
                return measure_z_expectation(take q)
            }
        "#;
        check_source(ok).expect("valid @perceive and with_ancilla must pass");
    }

    #[test]
    fn enforces_wcet_cycle_budget_and_exports_smtlib2_with_bv_nonlinear_proofs() {
        // 1. Tight `@envelope(wcet: 1_us)` (1000 cycles @ 1 GHz) rejects a 5000-iter loop -> E0416
        let too_slow = r#"
            @envelope(wcet: 1_us, max_heap: 0_B)
            fn heavy_loop() -> i64 {
                mut acc := 0
                for i in 0..5000 {
                    acc += i * 3
                }
                return acc
            }
        "#;
        let diags = check_source(too_slow).expect_err("WCET overflow must fail E0416");
        assert!(diags.iter().any(|d| d.kind == "E0416"), "got {diags:?}");

        // 2. Nonlinear square `x * x >= 0` + bitmask `arr[idx & 3]` prove statically with 0 errors
        let nonlinear_bv = r#"
            fn sq_pos(x: i64) -> i64
                ensures |r| r >= 0
            {
                return x * x
            }
            fn safe_mask(idx: i64) -> i64 {
                arr := [1, 2, 3, 4]
                return arr[idx & 3]
            }
        "#;
        let (ast, _) = check_source(nonlinear_bv).expect("nonlinear square & bitmask must verify");

        // 3. SMT-LIB2 exporter emits valid QF_NRA query for `sq_pos`
        let sq_fn = ast
            .items
            .iter()
            .find_map(|it| match it {
                ast::Item::FnDecl(f) if f.name == "sq_pos" => Some(f),
                _ => None,
            })
            .expect("sq_pos fn");
        let smt2 = smt::export_fn_contract_smtlib2(sq_fn);
        assert!(smt2.contains("(set-logic QF_NRA)"), "got:\n{smt2}");
        assert!(smt2.contains("(assert (= r (* x x)))"), "got:\n{smt2}");
        assert!(smt2.contains("(assert (not (>= r 0.0)))"), "got:\n{smt2}");
        assert!(smt2.contains("(check-sat)"), "got:\n{smt2}");
    }

    #[test]
    fn resolves_apsis_toml_workspace_path_dependencies() {
        let base = std::env::temp_dir().join(format!("apsis_ws_test_{}", std::process::id()));
        let dep_src = base.join("mylib/src");
        let app_src = base.join("myapp/src");
        std::fs::create_dir_all(&dep_src).unwrap();
        std::fs::create_dir_all(&app_src).unwrap();
        std::fs::write(
            dep_src.join("lib.apsis"),
            "fn triple(x: i64) -> i64 { return x * 3 }\n",
        )
        .unwrap();
        std::fs::write(
            base.join("myapp/apsis.toml"),
            "[package]\nname = \"myapp\"\nversion = \"0.1.0\"\nentry = \"src/main.apsis\"\n\n[dependencies]\nmylib = { path = \"../mylib\" }\n",
        )
        .unwrap();
        let main_path = app_src.join("main.apsis");
        std::fs::write(
            &main_path,
            "import mylib\nfn main() -> i64 { return triple(14) }\n",
        )
        .unwrap();

        let (root, manifest) = loader::find_workspace_manifest(&app_src).expect("find apsis.toml");
        assert_eq!(manifest.name, "myapp");
        assert_eq!(root, base.join("myapp"));
        let (_, ast) = loader::load_and_resolve_file(&main_path).expect("resolve dep import");
        let mut checker = checker::Checker::new();
        let _ = checker.check_module(&ast);
        assert!(
            checker.diagnostics.is_empty(),
            "got: {:?}",
            checker.diagnostics
        );
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn infers_composite_struct_literals_and_rejects_uninferable() {
        let ok_src = r#"
            type Vec2 = { x: i64, y: i64 }
            type Rect = { origin: Vec2, size: Vec2 }

            fn make_vec(a: i64, b: i64) -> Vec2 {
                return .{ x: a, y: b }
            }

            fn dot(a: Vec2, b: Vec2) -> i64 {
                return a.x * b.x + a.y * b.y
            }

            fn main() -> i64 {
                mut p: Vec2 = .{ x: 1, y: 2 }
                p = .{ x: 3, y: 4 }
                r: Rect = .{ origin: .{ x: 0, y: 0 }, size: .{ x: 10, y: 20 } }
                d := dot(.{ x: 2, y: 5 }, make_vec(3, 4))
                return p.x + r.size.y + d
            }
        "#;
        let (ast, summary) = check_source(ok_src).expect("inferred struct literals ok");
        assert_eq!(summary.types, 2);
        assert_eq!(summary.functions, 3);
        // Ensure no unresolved empty-path StructInit nodes remain after resolution.
        fn has_empty_struct_init(e: &ast::Expr) -> bool {
            match e {
                ast::Expr::StructInit { path, fields, .. } => {
                    path.is_empty() || fields.iter().any(|(_, v)| has_empty_struct_init(v))
                }
                ast::Expr::Call { callee, args, .. } => {
                    has_empty_struct_init(callee)
                        || args.iter().any(|a| has_empty_struct_init(&a.expr))
                }
                ast::Expr::Binary { lhs, rhs, .. } => {
                    has_empty_struct_init(lhs) || has_empty_struct_init(rhs)
                }
                _ => false,
            }
        }
        for item in &ast.items {
            if let ast::Item::FnDecl(f) = item {
                for s in &f.body {
                    match s {
                        ast::Stmt::Let { init, .. } => {
                            assert!(!has_empty_struct_init(init));
                        }
                        ast::Stmt::Assign { value, .. } => {
                            assert!(!has_empty_struct_init(value));
                        }
                        ast::Stmt::Return { expr: Some(e), .. } => {
                            assert!(!has_empty_struct_init(e));
                        }
                        _ => {}
                    }
                }
            }
        }

        let bad_src = r#"
            type Vec2 = { x: i64, y: i64 }
            fn broken() -> i64 {
                p := .{ x: 1, y: 2 }
                return 0
            }
        "#;
        let errs = check_source(bad_src).unwrap_err();
        assert!(errs.iter().any(|e| e.kind == "E0209"), "got: {errs:?}");
    }

    #[test]
    fn enforces_new_polyglot_diagnostics_e0210_e0315_e0316_e0317_e0429_e0517() {
        // E0210: uninferable `.Variant`
        let bad_variant = "enum Color { Red, Blue }\nfn f() { _c := .Red }\n";
        let e1 = check_source(bad_variant).unwrap_err();
        assert!(e1.iter().any(|e| e.kind == "E0210"), "got: {e1:?}");

        // E0315: non-diverging `guard ... else`
        let bad_guard = "fn f(x: i64) -> i64 { guard x > 0 else { _a := 1 }; return x }\n";
        let e2 = check_source(bad_guard).unwrap_err();
        assert!(e2.iter().any(|e| e.kind == "E0315"), "got: {e2:?}");

        // E0316: `errdefer` in non-Result/Option function
        let bad_errdefer = "fn f() -> i64 { mut x := 0; errdefer { x += 1 }; return x }\n";
        let e3 = check_source(bad_errdefer).unwrap_err();
        assert!(e3.iter().any(|e| e.kind == "E0316"), "got: {e3:?}");

        // E0317: unknown loop label in `break 'missing`
        let bad_label = "fn f() { 'outer: for i in 0..3 { break 'missing } }\n";
        let e4 = check_source(bad_label).unwrap_err();
        assert!(e4.iter().any(|e| e.kind == "E0317"), "got: {e4:?}");

        // E0429: invalid `@endian(...)`
        let bad_endian = "@layout(bits: 16)\n@endian(middle)\ntype Pkt = { a: u16 @0..16 }\n";
        let e5 = check_source(bad_endian).unwrap_err();
        assert!(e5.iter().any(|e| e.kind == "E0429"), "got: {e5:?}");

        // E0517: reachable `unreachable()`
        let bad_unr = "fn f(x: i64) -> i64 { if x < 0 { unreachable() }; return x }\n";
        let e6 = check_source(bad_unr).unwrap_err();
        assert!(e6.iter().any(|e| e.kind == "E0517"), "got: {e6:?}");
    }

    #[test]
    fn proves_omega_grind_cc_lemmas_and_reports_proof_hole_e0518_and_fmt_char_braces() {
        // 1. `omega` + `grind` + `cc` + `@lemma` all discharge cleanly
        let ok_proofs = r#"
            fn mix(v: i64) -> i64 { return (v *% 17) +% 3 }

            @lemma
            ghost fn gap_lemma(a: i64, b: i64, c: i64) -> i64
                requires a > b
                requires b > c
                ensures a >= c + 2
            {
                return 0
            }

            fn abs_diff(a: i64, b: i64) -> i64
                ensures |r| r >= 0
            {
                if a >= b {
                    return a - b
                } else {
                    return b - a
                }
            }

            fn cong(a: i64, b: i64) -> i64
                requires a == b
                ensures |r| r == 0
            {
                return mix(a) - mix(b)
            }

            fn use_gap(hi: i64, mid: i64, lo: i64) -> i64
                requires hi > mid
                requires mid > lo
                ensures |r| r >= 2
            {
                ghost _p := gap_lemma(hi, mid, lo)
                return hi - lo
            }
        "#;
        check_source(ok_proofs).expect("omega+grind+cc+lemma proofs must pass");

        // 2. Unsound relational postcondition is refuted with E0501
        let bad_omega = r#"
            fn bad_diff(a: i64, b: i64) -> i64
                requires a >= b
                ensures |r| r >= 1
            {
                return a - b
            }
        "#;
        let e_bad = check_source(bad_omega).unwrap_err();
        assert!(
            e_bad.iter().any(|e| e.kind == "E0501"),
            "expected E0501, got: {e_bad:?}"
        );

        // 3. `proof_hole()` reports live context and postcondition goal via E0518
        let hole_src = r#"
            fn work_in_progress(x: i64) -> i64
                requires x >= 5
                ensures |r| r >= 10
            {
                y := x + 5
                proof_hole()
                return y
            }
        "#;
        let e_hole = check_source(hole_src).unwrap_err();
        assert!(
            e_hole
                .iter()
                .any(|e| e.kind == "E0518" && e.message.contains("proof hole")),
            "expected E0518 proof hole context, got: {e_hole:?}"
        );

        // 4. Formatter ignores braces inside character literals `'{'` / `'}'` while handling `'outer:` labels
        let unformatted = "fn lex(c: i64) -> i64 {\nif c == '{' {\nreturn 1\n}\nif c == '}' {\nreturn 2\n}\n'outer: for i in 0..2 {\nbreak 'outer\n}\nreturn 0\n}\n";
        let formatted = fmt::format_source(unformatted);
        assert!(
            formatted.contains("    if c == '{' {\n        return 1\n    }\n    if c == '}' {\n        return 2\n    }\n"),
            "char literal braces corrupted indentation:\n{formatted}"
        );
        check_source(&formatted).expect("formatted char-brace code must typecheck");
    }

    #[test]
    fn enforces_all_ten_clojure_and_polyglot_diagnostics() {
        // 1. E0212: array destructuring length mismatch
        let bad_arr_let = "fn f() -> i64 { [a, b, c] := [1, 2]; return a + b + c }\n";
        let e1 = check_source(bad_arr_let).unwrap_err();
        assert!(
            e1.iter().any(|e| e.kind == "E0212"),
            "expected E0212, got: {e1:?}"
        );

        // 2. E0213: broadcast dot-operator length mismatch
        let bad_bcast = "fn f() -> i64 { _c := [1, 2, 3] .+ [4, 5]; return 0 }\n";
        let e2 = check_source(bad_bcast).unwrap_err();
        assert!(
            e2.iter().any(|e| e.kind == "E0213"),
            "expected E0213, got: {e2:?}"
        );

        // 3. E0214: struct spread `..base` with unknown field or non-struct base
        let bad_spread = "type Cfg = { a: i64, b: i64 }\nfn f() -> i64 { c := Cfg { a: 1, b: 2 }; _d := Cfg { ..c, bogus: 3 }; return 0 }\n";
        let e3 = check_source(bad_spread).unwrap_err();
        assert!(
            e3.iter().any(|e| e.kind == "E0214"),
            "expected E0214, got: {e3:?}"
        );

        // 4. E0301: reading or mutating a `draft` binding after `freeze(take draft)`
        let bad_freeze = "fn f() -> i64 { mut draft := [1, 2]; _s := freeze(take draft); draft[0] = 9; return 0 }\n";
        let e4 = check_source(bad_freeze).unwrap_err();
        assert!(
            e4.iter().any(|e| e.kind == "E0301"),
            "expected E0301, got: {e4:?}"
        );

        // 5. E0318: `cond { ... }` missing `_` or `else` fallback arm
        let bad_cond = "fn f(x: i64) -> i64 { return cond { x > 0 => 1, x < 0 => -1 } }\n";
        let e5 = check_source(bad_cond).unwrap_err();
        assert!(
            e5.iter().any(|e| e.kind == "E0318"),
            "expected E0318, got: {e5:?}"
        );

        // 6. E0319: non-exhaustive enum-indexed array literal OR integer indexing into `[Enum]T`
        let bad_enum_arr = "enum Phase { Idle, Active, Fault }\nfn f() -> i64 { _g: [Phase]i64 = [.Idle: 1, .Active: 2]; return 0 }\n";
        let e6 = check_source(bad_enum_arr).unwrap_err();
        assert!(
            e6.iter().any(|e| e.kind == "E0319"),
            "expected E0319, got: {e6:?}"
        );

        let bad_enum_idx = "enum Phase { Idle, Active }\nfn f() -> i64 { g: [Phase]i64 = [.Idle: 1, .Active: 2]; return g[0] }\n";
        let e6b = check_source(bad_enum_idx).unwrap_err();
        assert!(
            e6b.iter().any(|e| e.kind == "E0319"),
            "expected E0319 on int index, got: {e6b:?}"
        );

        // 7. E0430: bitstring pack exceeding 64-bit word limit
        let bad_bits = "fn f() -> i64 { return <<1:32, 2:32, 3:8>> }\n";
        let e7 = check_source(bad_bits).unwrap_err();
        assert!(
            e7.iter().any(|e| e.kind == "E0430"),
            "expected E0430, got: {e7:?}"
        );

        // 8. E0519: unsound `calc` proof step or conflicting relational directions
        let bad_calc = r#"
            fn f(a: i64, b: i64) -> i64
                requires a >= b
            {
                ghost calc {
                    a - b
                    >= 5
                }
                return a - b
            }
        "#;
        let e8 = check_source(bad_calc).unwrap_err();
        assert!(
            e8.iter().any(|e| e.kind == "E0519"),
            "expected E0519, got: {e8:?}"
        );

        // 9. E0520: `@unroll(N)` not dividing static trip count, or `@simd` loop-carried hazard
        let bad_unroll =
            "fn f() -> i64 { mut s := 0; @unroll(4) for i in 0..10 { s += i }; return s }\n";
        let e9 = check_source(bad_unroll).unwrap_err();
        assert!(
            e9.iter().any(|e| e.kind == "E0520"),
            "expected E0520 on @unroll, got: {e9:?}"
        );

        let bad_simd = "fn f() -> i64 { mut arr := [1, 2, 3, 4]; @simd for i in 1..4 { arr[i] = arr[i - 1] + 1 }; return arr[3] }\n";
        let e9b = check_source(bad_simd).unwrap_err();
        assert!(
            e9b.iter().any(|e| e.kind == "E0520"),
            "expected E0520 on @simd loop-carried read, got: {e9b:?}"
        );
    }

    #[test]
    fn enforces_all_seven_dlang_and_delphi_diagnostics() {
        // 1. E0320: `BitSet[...]` rejects payload enums and cross-enum bitset operations / `in`
        let bad_payload_bs =
            "enum Msg { Ping, Data { x: i64 } }\nfn f(s: BitSet[Msg]) -> i64 { return 0 }\n";
        let e1 = check_source(bad_payload_bs).unwrap_err();
        assert!(
            e1.iter().any(|e| e.kind == "E0320"),
            "expected E0320 on payload enum BitSet, got: {e1:?}"
        );

        let bad_mix_bs = "enum A { X, Y }\nenum B { P, Q }\nfn f() -> bool { s: BitSet[A] = [.X]; return B.P in s }\n";
        let e1b = check_source(bad_mix_bs).unwrap_err();
        assert!(
            e1b.iter().any(|e| e.kind == "E0320"),
            "expected E0320 on mismatched `in`, got: {e1b:?}"
        );

        // 2. E0321 & E0521: ordinal intrinsics reject non-ordinals (`E0321`) and unguarded `succ`/`pred` overflow (`E0521`)
        let bad_ord_ty = "fn f() -> i64 { return ord(3.14) }\n";
        let e2 = check_source(bad_ord_ty).unwrap_err();
        assert!(
            e2.iter().any(|e| e.kind == "E0321"),
            "expected E0321 on float ord, got: {e2:?}"
        );

        let bad_succ_ovf =
            "enum Phase { Idle, Run, Done }\nfn f() -> Phase { return succ(high(Phase)) }\n";
        let e2b = check_source(bad_succ_ovf).unwrap_err();
        assert!(
            e2b.iter().any(|e| e.kind == "E0521"),
            "expected E0521 on succ(high(Phase)), got: {e2b:?}"
        );

        let bad_pred_udf =
            "enum Phase { Idle, Run, Done }\nfn f(p: Phase) -> Phase { return pred(p) }\n";
        let e2c = check_source(bad_pred_udf).unwrap_err();
        assert!(
            e2c.iter().any(|e| e.kind == "E0521"),
            "expected E0521 on unguarded pred(p), got: {e2c:?}"
        );

        // 3. E0316: `okdefer` outside `Result`/`Option`-returning function
        let bad_okdefer = "fn f(x: i64) -> i64 { okdefer { _y := x + 1 }; return x }\n";
        let e3 = check_source(bad_okdefer).unwrap_err();
        assert!(
            e3.iter().any(|e| e.kind == "E0316"),
            "expected E0316 on okdefer in non-Result fn, got: {e3:?}"
        );

        // 4. E0322: `static if` with runtime variable & `static for` exceeding 256 trip cap
        let bad_static_if = "fn f(x: i64) -> i64 { static if x > 0 { return 1 }; return 0 }\n";
        let e4 = check_source(bad_static_if).unwrap_err();
        assert!(
            e4.iter().any(|e| e.kind == "E0322"),
            "expected E0322 on runtime static if, got: {e4:?}"
        );

        let bad_static_for =
            "fn f() -> i64 { mut s := 0; static for i in 0..300 { s += i }; return s }\n";
        let e4b = check_source(bad_static_for).unwrap_err();
        assert!(
            e4b.iter().any(|e| e.kind == "E0322"),
            "expected E0322 on >256 static for, got: {e4b:?}"
        );

        // `typeof(expr)` preserves SI unit checking (`E0204` on mismatch)
        let bad_typeof_unit =
            "unit m\nunit s\nfn f() -> i64 { d: i64[m] = 4_m; bad: typeof(d) = 2_s; return 0 }\n";
        let e4c = check_source(bad_typeof_unit).unwrap_err();
        assert!(
            e4c.iter().any(|e| e.kind == "E0204"),
            "expected E0204 on typeof SI unit mismatch, got: {e4c:?}"
        );

        // 5. E0323 & E0508: `$` outside `[...]` (`E0323`) and `arr[$]` out-of-bounds (`E0508`)
        let bad_dollar_outside = "fn f() -> i64 { return $ - 1 }\n";
        let e5 = check_source(bad_dollar_outside).unwrap_err();
        assert!(
            e5.iter().any(|e| e.kind == "E0323"),
            "expected E0323 on stray $, got: {e5:?}"
        );

        let bad_dollar_oob = "fn f() -> i64 { arr := [10, 20, 30]; return arr[$] }\n";
        let e5b = check_source(bad_dollar_oob).unwrap_err();
        assert!(
            e5b.iter().any(|e| e.kind == "E0508"),
            "expected E0508 on arr[$], got: {e5b:?}"
        );

        // 6. E0324 & E0507: invalid `@property` signature / read-only property write (`E0324`), plus setter `requires` (`E0507`)
        let bad_prop_readonly = r#"
            type Box = { w: i64 }
            impl Box {
                @property
                fn area(self) -> i64 { return self.w * self.w }
            }
            fn f() -> i64 {
                mut b := Box { w: 3 }
                b.area = 16
                return b.area
            }
        "#;
        let e6 = check_source(bad_prop_readonly).unwrap_err();
        assert!(
            e6.iter().any(|e| e.kind == "E0324"),
            "expected E0324 on read-only @property write, got: {e6:?}"
        );

        let bad_prop_contract = r#"
            type Thruster = { pct: i64 }
            impl Thruster {
                @property
                fn set_power(inout self, v: i64) requires v >= 0 && v <= 100 {
                    self.pct = v
                }
            }
            fn f() -> i64 {
                mut t := Thruster { pct: 10 }
                t.power = 150
                return t.pct
            }
        "#;
        let e6b = check_source(bad_prop_contract).unwrap_err();
        assert!(
            e6b.iter().any(|e| e.kind == "E0507"),
            "expected E0507 on @property setter contract violation, got: {e6b:?}"
        );

        // 7. E0504: `inout` mutation breaking struct `type invariant { ... }`
        let bad_inout_inv = r#"
            type Window = { lo: i64, hi: i64 }
            invariant { self.lo <= self.hi }
            impl Window {
                fn corrupt(inout self) {
                    self.lo = self.hi + 5
                }
            }
        "#;
        let e7 = check_source(bad_inout_inv).unwrap_err();
        assert!(
            e7.iter().any(|e| e.kind == "E0504"),
            "expected E0504 on inout invariant violation, got: {e7:?}"
        );
    }

    #[test]
    fn enforces_all_twelve_types_and_polyglot_diagnostics() {
        // 1. E0325: invalid arbitrary integer width (`u0`, `u65`, `@layout` field wider than slice)
        let bad_arb_int = r#"
            fn f() -> u65 {
                return 0
            }
        "#;
        let e1 = check_source(bad_arb_int).unwrap_err();
        assert!(
            e1.iter().any(|e| e.kind == "E0325"),
            "expected E0325 on u65, got: {e1:?}"
        );

        let bad_layout_width = r#"
            @layout(bits: 16)
            type Reg = {
                wide: u16 @ 0..8,
            }
            fn main() -> i64 { return 0 }
        "#;
        let e1b = check_source(bad_layout_width).unwrap_err();
        assert!(
            e1b.iter().any(|e| e.kind == "E0325"),
            "expected E0325 on layout slice overflow, got: {e1b:?}"
        );

        // 2. E0326: `char` UTF-16 surrogate rejection, `char` arithmetic rejection, & non-diverging `-> never`
        let bad_surrogate = "fn f() -> char { return '\\u{D800}' }";
        let e2a = check_source(bad_surrogate).unwrap_err();
        assert!(
            e2a.iter().any(|e| e.kind == "E0326"),
            "expected E0326 on UTF-16 surrogate char literal, got: {e2a:?}"
        );

        let bad_char_arith = r#"
            fn f(c: char) -> char {
                return c + 1
            }
        "#;
        let e2b = check_source(bad_char_arith).unwrap_err();
        assert!(
            e2b.iter().any(|e| e.kind == "E0326"),
            "expected E0326 on char + i64, got: {e2b:?}"
        );

        let bad_never_fallthrough = r#"
            fn not_diverging(flag: bool) -> never {
                if flag {
                    while true {}
                }
            }
        "#;
        let e2c = check_source(bad_never_fallthrough).unwrap_err();
        assert!(
            e2c.iter().any(|e| e.kind == "E0326"),
            "expected E0326 on non-diverging `-> never`, got: {e2c:?}"
        );

        // 3. E0327: invalid `Fixed[Bits, Frac]` parameters & mismatched scales
        let bad_fixed = r#"
            fn f() -> i64 {
                a := Fixed[32, 16](1.5)
                b := Fixed[32, 8](1.5)
                c := a + b
                return c.to_i64()
            }
        "#;
        let e3 = check_source(bad_fixed).unwrap_err();
        assert!(
            e3.iter().any(|e| e.kind == "E0327"),
            "expected E0327 on Fixed scale mismatch, got: {e3:?}"
        );

        // 4. E0328: `Complex` / `Quaternion` element mismatch & invalid `<` ordering on Complex
        let bad_complex_ord = r#"
            fn f() -> bool {
                a := 3 + 4i
                b := 1 + 2i
                return a < b
            }
        "#;
        let e4 = check_source(bad_complex_ord).unwrap_err();
        assert!(
            e4.iter().any(|e| e.kind == "E0328"),
            "expected E0328 on Complex `<` ordering, got: {e4:?}"
        );

        // 5. E0329 & E0508: `Slice[T]` read-only mutation rejection + static OOB slice range
        let bad_slice_mut = r#"
            fn f() -> i64 {
                arr := [10, 20, 30, 40]
                mut s: Slice[i64] = arr[1..3]
                s[0] = 99
                return s[0]
            }
        "#;
        let e5a = check_source(bad_slice_mut).unwrap_err();
        assert!(
            e5a.iter().any(|e| e.kind == "E0329"),
            "expected E0329 on read-only Slice write, got: {e5a:?}"
        );

        let bad_slice_oob = r#"
            fn f() -> i64 {
                arr := [10, 20, 30, 40]
                s := arr[1..6]
                return s[0]
            }
        "#;
        let e5b = check_source(bad_slice_oob).unwrap_err();
        assert!(
            e5b.iter().any(|e| e.kind == "E0508"),
            "expected E0508 on OOB slice range, got: {e5b:?}"
        );

        // 6. E0330 & E0522: `BoundedVec` invalid capacity, push overflow, and empty pop underflow
        let bad_bvec_push = r#"
            fn f() -> i64 {
                mut v := BoundedVec[i64, 2]()
                v.push(1)
                v.push(2)
                v.push(3)
                return v.len()
            }
        "#;
        let e6a = check_source(bad_bvec_push).unwrap_err();
        assert!(
            e6a.iter().any(|e| e.kind == "E0522"),
            "expected E0522 on BoundedVec push overflow, got: {e6a:?}"
        );

        let bad_bvec_pop = r#"
            fn f() -> i64 {
                mut v := BoundedVec[i64, 4]()
                return v.pop()
            }
        "#;
        let e6b = check_source(bad_bvec_pop).unwrap_err();
        assert!(
            e6b.iter().any(|e| e.kind == "E0522"),
            "expected E0522 on empty BoundedVec pop, got: {e6b:?}"
        );

        // 7. E0331 & E0503: `Fin[N]` narrowing subtyping rejection & out-of-range construction
        let bad_fin_narrow = r#"
            fn f(wide: Fin[8]) -> Fin[4] {
                return wide
            }
        "#;
        let e7a = check_source(bad_fin_narrow).unwrap_err();
        assert!(
            e7a.iter().any(|e| e.kind == "E0331"),
            "expected E0331 on Fin[8] -> Fin[4], got: {e7a:?}"
        );

        let bad_fin_oob = r#"
            fn f() -> Fin[4] {
                return Fin[4](4)
            }
        "#;
        let e7b = check_source(bad_fin_oob).unwrap_err();
        assert!(
            e7b.iter().any(|e| e.kind == "E0503"),
            "expected E0503 on Fin[4](4), got: {e7b:?}"
        );

        // 8. E0332: `Simd[T, Lanes]` invalid lane count & out-of-range swizzle `.w` on 2-lane vector
        let bad_simd_swiz = r#"
            fn f() -> i64 {
                v := Simd[i64, 2](10, 20)
                return v.w
            }
        "#;
        let e8 = check_source(bad_simd_swiz).unwrap_err();
        assert!(
            e8.iter().any(|e| e.kind == "E0332"),
            "expected E0332 on .w swizzle of 2-lane Simd, got: {e8:?}"
        );

        // 10. E0431: Linear typestate transition violation (`~Valve[Closed]` passed to `~Valve[Armed]`)
        let bad_typestate = r#"
            type Closed = { tag: i64 }
            type Armed = { tag: i64 }
            linear type Valve[State] = { id: i64 }
            fn fire(take v: ~Valve[Armed]) -> i64 {
                return v.id
            }
            fn main() -> i64 {
                v: ~Valve[Closed] = Valve[Closed] { id: 1 }
                return fire(take v)
            }
        "#;
        let e10 = check_source(bad_typestate).unwrap_err();
        assert!(
            e10.iter().any(|e| e.kind == "E0431"),
            "expected E0431 on linear typestate mismatch, got: {e10:?}"
        );

        // 11. E0333 & E0508: `Grid` 1D index arity error & static 2D column OOB
        let bad_grid_arity = r#"
            fn f() -> i64 {
                g := Grid[i64, 2, 3](0)
                return g[0, 1, 2]
            }
        "#;
        let e11a = check_source(bad_grid_arity).unwrap_err();
        assert!(
            e11a.iter().any(|e| e.kind == "E0333"),
            "expected E0333 on 3D index of 2D Grid, got: {e11a:?}"
        );

        let bad_grid_oob = r#"
            fn f() -> i64 {
                g := Grid[i64, 2, 3](0)
                return g[1, 3]
            }
        "#;
        let e11b = check_source(bad_grid_oob).unwrap_err();
        assert!(
            e11b.iter().any(|e| e.kind == "E0508"),
            "expected E0508 on OOB 2D Grid column index, got: {e11b:?}"
        );

        // 12. E0322: `fields_of(NonStruct)` rejection
        let bad_fields_of = r#"
            fn f() -> i64 {
                mut s := 0
                static for fld in fields_of(i64) {
                    s += 1
                }
                return s
            }
        "#;
        let e12 = check_source(bad_fields_of).unwrap_err();
        assert!(
            e12.iter().any(|e| e.kind == "E0322"),
            "expected E0322 on fields_of(i64), got: {e12:?}"
        );
    }

    #[test]
    fn enforces_rattle_totality_curried_contracts_and_sealed_lockfile() {
        // 1. E0432: `@total` rejects effectful functions
        let bad_total_eff = r#"
            @total
            fn impure_total(x: i64) -> i64 with !IO {
                return x
            }
        "#;
        let e1 = check_source(bad_total_eff).unwrap_err();
        assert!(
            e1.iter().any(|e| e.kind == "E0432"),
            "expected E0432 on effectful @total, got: {e1:?}"
        );

        // 2. E0432: `@total` rejects recursive call graphs
        let bad_total_rec = r#"
            @total
            fn rec_count(n: i64) -> i64 {
                if n <= 0 {
                    return 0
                }
                return rec_count(n - 1)
            }
        "#;
        let e2 = check_source(bad_total_rec).unwrap_err();
        assert!(
            e2.iter().any(|e| e.kind == "E0432"),
            "expected E0432 on recursive @total, got: {e2:?}"
        );

        // 3. E0512: `@total` requires `decreases` on `while` loops
        let bad_total_while = r#"
            @total
            fn missing_dec(n: i64 in 0..=8) -> i64 {
                mut i := 0
                while i < n {
                    i += 1
                }
                return i
            }
        "#;
        let e3 = check_source(bad_total_while).unwrap_err();
        assert!(
            e3.iter().any(|e| e.kind == "E0512"),
            "expected E0512 on @total while without decreases, got: {e3:?}"
        );

        // 4. E0507: calling a `@total` method/function without proving `requires` fails
        let bad_total_call = r#"
            type Vec4 = { data: [4]i64, used: usize in 0..=4 }
            impl Vec4 {
                @total
                fn at(self, index: usize) -> i64
                    requires { index < self.now.used }
                    ensures { specs.IsAt self.now.data index result.now }
                {
                    return self.data.at(index)
                }
            }
            fn unproved_caller(v: Vec4, idx: usize) -> i64 {
                return v.at(idx)
            }
        "#;
        let e4 = check_source(bad_total_call).unwrap_err();
        assert!(
            e4.iter().any(|e| e.kind == "E0507"),
            "expected E0507 on unproved caller requires for @total .at(), got: {e4:?}"
        );

        // 5. E0508: unproved `.at(idx)` / `arr[idx]` inside `@total` fails even when not provably OOB
        let bad_total_idx = r#"
            @total
            fn unproved_idx(arr: [4]i64, idx: usize) -> i64 {
                return arr.at(idx)
            }
        "#;
        let e5 = check_source(bad_total_idx).unwrap_err();
        assert!(
            e5.iter().any(|e| e.kind == "E0508"),
            "expected E0508 on unproved .at(idx), got: {e5:?}"
        );

        // 6. E0501: `@total` rejects unproved `ensures`
        let bad_total_ens = r#"
            @total
            fn wrong_spec(arr: [4]i64, index: usize) -> i64
                requires { index < length arr.now }
                ensures { result.now == 999 }
            {
                return arr.at(index)
            }
        "#;
        let e6 = check_source(bad_total_ens).unwrap_err();
        assert!(
            e6.iter().any(|e| e.kind == "E0501"),
            "expected E0501 on unproved @total ensures, got: {e6:?}"
        );

        // 7. Tamper-evident `SHA3-256` `Lockfile` rejects forged `seal` or edited `hash`
        let mut lf = lockfile::Lockfile::new();
        lf.record("mod.apsis", "fn main() -> i64 { return 1 }\n", 0, 1, 0);
        assert!(lf.is_authentic());
        let txt = lf.serialize();
        let parsed = lockfile::Lockfile::parse(&txt);
        assert!(parsed.is_authentic());
        let tampered = txt.replace("\t0\t1\t0", "\t0\t99\t0");
        assert_ne!(tampered, txt);
        let forged = lockfile::Lockfile::parse(&tampered);
        assert!(
            !forged.is_authentic(),
            "forged apsis.lock must fail SHA3-256 seal check"
        );
    }

    #[test]
    fn verifies_keccak256_std_chain_std_bpf_and_git_pkg_merkle_e0024() {
        // 1. Official Ethereum Keccak-256 & 4-byte selector vectors
        assert_eq!(
            sha3::keccak_256_hex(b""),
            "c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470"
        );
        assert_eq!(
            sha3::evm_selector4("transfer(address,uint256)"),
            [0xa9, 0x05, 0x9c, 0xbb]
        );

        // 2. `std.chain` linear `~Lamports` prevents silent token leaks (`E0302`) and double-spend (`E0301`)
        let leaked_lamports = r#"
            import std.chain
            fn leaky_tx() -> i64 {
                _lost: ~Lamports = lamports_mint(500)
                return 0
            }
        "#;
        let el = check_source(leaked_lamports).unwrap_err();
        assert!(
            el.iter().any(|d| d.kind == "E0302"),
            "expected E0302 on leaked ~Lamports, got: {el:?}"
        );

        let double_spend = r#"
            import std.chain
            fn dup_tx() -> i64 {
                c: ~Lamports = lamports_mint(500)
                a := lamports_settle(take c)
                b := lamports_settle(take c)
                return a + b
            }
        "#;
        let ed = check_source(double_spend).unwrap_err();
        assert!(
            ed.iter().any(|d| matches!(d.kind, "E0301" | "E0303")),
            "expected E0301/E0303 on double-spent ~Lamports, got: {ed:?}"
        );

        // 3. `apsis.toml` Git package `SHA3-256` Merkle integrity catches tampered dependency (`E0024`)
        let tmp = std::env::temp_dir().join(format!("apsis_git_merkle_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let cache_dir = tmp.join(".apsis/deps/math_pkg-a1b2c3d4e5f6");
        std::fs::create_dir_all(cache_dir.join("src")).unwrap();
        std::fs::create_dir_all(tmp.join("src")).unwrap();
        std::fs::write(
            cache_dir.join("src/lib.apsis"),
            "@total\nfn pkg_triple(x: i64 in 0..=100) -> i64 { return x * 3 }\n",
        )
        .unwrap();
        let good_sha3 = loader::compute_package_merkle_sha3(&cache_dir).unwrap();
        std::fs::write(
            tmp.join("apsis.toml"),
            format!(
                "[package]\nname = \"consumer\"\nversion = \"0.1.0\"\n\n[dependencies]\nmath_pkg = {{ git = \"https://github.com/example/math_pkg.git\", rev = \"a1b2c3d4e5f6\", sha3 = \"{good_sha3}\" }}\n"
            ),
        )
        .unwrap();
        let app_file = tmp.join("src/main.apsis");
        std::fs::write(
            &app_file,
            "import math_pkg\nfn main() -> i64 { return pkg_triple(14) }\n",
        )
        .unwrap();
        check_file(&app_file).expect("authentic SHA3-256 Git package must verify");

        // Tamper with cached package source -> must fail with `E0024`!
        std::fs::write(
            cache_dir.join("src/lib.apsis"),
            "fn pkg_triple(x: i64) -> i64 { return x * 999 }\n",
        )
        .unwrap();
        let tamper_err = check_file(&app_file).expect_err("tampered Git package must fail E0024");
        assert!(
            tamper_err.iter().any(|d| d.kind == "E0024"),
            "expected E0024 on tampered Git package, got: {tamper_err:?}"
        );
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn verifies_agent_polyglot_tolerance_typed_holes_and_self_healing_repair() {
        // 1. Polyglot agent syntax (`#!`, `/* ... */`, `use`, `::`, `#[total]`, `pub struct`, `let`, `&self`, tail returns)
        let poly_src = r#"#!/usr/bin/env apsis
            /* Outer /* nested */ comment */
            use std::math::{abs_i64}
            pub enum Mode { Fast, Safe }
            pub struct Counter { val: i64 }
            impl Counter {
                pub fn bump(&mut self, d: i64) { self.val += d }
                #[total]
                pub fn get(&self) -> i64 { self.val }
            }
            #[total]
            pub fn pick(m: Mode, x: i64) -> i64
                ensures { result.now >= 0 }
            {
                match m {
                    Mode::Fast => if x >= 0 { x } else { -x },
                    Mode::Safe => 10,
                }
            }
            pub fn main() -> i64 {
                let mut c = Counter { val: 30 }
                c.bump(2)
                let (a, b) = (4, 6)
                c.get() + pick(Mode::Safe, -5) + std::math::abs_i64(a - b) - 2
            }
        "#;
        check_source(poly_src).expect("polyglot agent syntax must verify cleanly");

        // 2. Typed expression holes (`?goal`, `todo("...")`, `???`) emit `[E0523]` with expected type, locals & ensures
        let hole_src = r#"
            unit m
            unit s
            fn compute_speed(v_nom: f64[m / s], dt: f64[s]) -> f64[m / s]
                ensures { result.now >= 0.0 }
            {
                let candidate: f64[m / s] = ?speed_hole
                return candidate
            }
        "#;
        let hole_diags = check_source(hole_src).expect_err("typed hole must report E0523");
        let h = hole_diags
            .iter()
            .find(|d| d.kind == "E0523")
            .expect("expected E0523 diagnostic");
        assert!(
            h.message.contains("speed_hole")
                && h.message.contains("f64[m / s]")
                && h.message.contains("*v_nom: f64[m / s]")
                && h.message.contains("ensures:"),
            "unexpected E0523 message: {}",
            h.message
        );
        assert!(
            h.effective_help()
                .as_deref()
                .unwrap_or("")
                .contains("v_nom"),
            "expected matching local in E0523 help hint: {:?}",
            h.effective_help()
        );

        // 3. Self-healing `repair_source` auto-imports `std.chain`, prefixes `inout` & `take`, and clamps Rattle `result.now`
        let broken_agent_src = r#"fn clamp_pct(x: i64) -> i64
    ensures { result.now >= 0 && result.now <= 100 }
{
    return x * 3
}

fn main() -> i64 {
    mut vault: ~Lamports = lamports_mint(100)
    fee: ~Lamports = lamports_split(vault, 25)
    return lamports_settle(vault) + lamports_settle(fee) + clamp_pct(14)
}
"#;
        let pre_diags = check_source(broken_agent_src).expect_err("unrepaired code must fail");
        assert!(pre_diags.iter().any(|d| d.kind == "E0215"));
        let repaired = repair::repair_source(broken_agent_src).expect("repair runs");
        assert!(
            repaired.verified,
            "self-healed code must pass check_source: {}",
            repaired.patched_source
        );
        assert!(repaired.patched_source.contains("import std.chain"));
        assert!(repaired.patched_source.contains("inout vault"));
        assert!(repaired.patched_source.contains("take vault"));
        assert!(repaired.patched_source.contains("clamp_i64(x * 3, 0, 100)"));
    }
}
