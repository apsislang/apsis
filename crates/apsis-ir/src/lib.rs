pub mod autodiff;
pub mod crystallize;
pub mod ir;
pub mod job;
pub mod opt;
pub mod quantum;
pub mod stdlib_tests;
pub mod vm;

pub use crystallize::{CrystallizeTable, DistilledKernel};
pub use ir::{lower_module, BlockId, IrFunction, IrModule, IrOp, IrType, OpCode, ValueId};
pub use opt::{optimize_module, prune_unreachable_functions, OptStats};
pub use quantum::QuantumSimulator;
pub use vm::{Timeline, Val, Vm};

/// Execute each selected test in a fresh VM. Keep assertions in tests and all
/// their callees while leaving production lowering unchanged.
pub fn run_tests(
    ast: &apsis_core::ast::Module,
    filter: Option<&str>,
) -> Vec<(String, Result<(), String>)> {
    let ir = ir::lower_test_module(ast);
    let mut results = Vec::new();
    for f in ir.functions.iter().filter(|f| f.is_test) {
        if filter.is_some_and(|s| !f.name.contains(s)) {
            continue;
        }
        let result = if !f.params.is_empty() {
            Err("@test functions must have no parameters".into())
        } else {
            let mut vm = Vm::new(&ir, Timeline::new_live());
            match vm.call_fn(&f.name, Vec::new()) {
                Ok((Val::Bool(false), _)) => Err("returned false".into()),
                Ok(_) => Ok(()),
                Err(message) => Err(message),
            }
        };
        results.push((f.name.clone(), result));
    }
    results
}

#[cfg(test)]
mod tests {
    use super::*;
    use apsis_core::check_source;

    #[test]
    fn only_test_execution_retains_runtime_assertions() {
        let (ast, _) = check_source(
            "fn is_even_test(x: i64) -> bool { return x % 2 == 0 }\n@test fn bad() { assert(is_even_test(3)) }",
        )
        .unwrap();
        assert!(!lower_module(&ast).dump().contains("@test.assert"));
        assert!(run_tests(&ast, None)[0]
            .1
            .as_ref()
            .unwrap_err()
            .contains("assertion failed"));
    }

    #[test]
    fn ir_op_is_packed_16_bytes() {
        assert_eq!(std::mem::size_of::<IrOp>(), 16);
    }

    #[test]
    fn synthesizes_exact_reverse_mode_gradient_in_apsis_ir() {
        let src = r#"
            fn sq_loss(w: f64, x: f64, target: f64) -> f64 {
                err := w * x - target
                return err * err
            }

            fn main() -> f64 {
                return grad_sq_loss(3.0, 4.0, 10.0)
            }
        "#;
        let (ast, _) = check_source(src).expect("typecheck ok");
        let ir = lower_module(&ast);
        let mut vm = Vm::new(&ir, Timeline::new_live());
        let (res, _) = vm.call_fn("main", vec![]).expect("vm run ok");
        assert!((res.as_f64() - 16.0).abs() < 1e-11, "got {res:?}");
    }

    #[test]
    fn executes_mvs_inout_loops_and_deterministic_flight_replay() {
        let src = r#"
            fn bump_counter(inout acc: i64, delta: i64) {
                acc += delta
            }

            fn main() -> i64 with !Clock {
                t0 := clock_now_us()
                mut sum := 0
                mut i := 1
                while i <= 5 {
                    bump_counter(inout sum, i)
                    i += 1
                }
                return t0 + sum
            }
        "#;
        let (ast, _) = check_source(src).expect("typecheck ok");
        let ir = lower_module(&ast);

        let mut live_vm = Vm::new(&ir, Timeline::new_live());
        let (live_val, _) = live_vm.call_fn("main", vec![]).expect("live run ok");
        let log_bytes = live_vm.timeline.to_bytes();

        let replay_tl = Timeline::from_replay_bytes(&log_bytes).expect("valid log");
        let mut replay_vm = Vm::new(&ir, replay_tl);
        let (replay_val, _) = replay_vm.call_fn("main", vec![]).expect("replay run ok");

        assert_eq!(live_val, replay_val);
    }

    #[test]
    fn executes_enum_match_2d_tensor_training_and_conformal_crystallize() {
        // 1. Multi-arm enum `match` + 2D Tensor `grad_mse` + `apply_adamw` convergence test
        let train_src = r#"
            enum Route {
                Fast { gain: f64 },
                Safe { limit: f64 },
            }

            fn eval_route(r: Route) -> f64 {
                match r {
                    Route.Fast { gain } => { return gain * 2.0 },
                    Route.Safe { limit } => { return limit },
                }
                return 0.0
            }

            fn main() -> f64 {
                mut w: Tensor[bf16, [2, 2]] = tensor_2d(2, 2, 0.1)
                x: Tensor[bf16, [2, 2]] = tensor_2d(2, 2, 1.0)
                y: Tensor[bf16, [2, 2]] = tensor_2d(2, 2, 2.0)

                loss_before := mse_loss(w, x, y)
                mut step := 0
                while step < 20 {
                    dw := grad_mse(w, x, y)
                    apply_adamw(inout w, dw, 0.08)
                    step += 1
                }
                loss_after := mse_loss(w, x, y)

                r := Route.Safe { limit: 10.0 }
                bonus := eval_route(r)
                // Return positive improvement + matched variant value (10.0)
                return (loss_before - loss_after) + bonus
            }
        "#;
        let (ast, _) = check_source(train_src).expect("check ok");
        let ir = lower_module(&ast);
        let mut vm = Vm::new(&ir, Timeline::new_live());
        let (res, _) = vm.call_fn("main", vec![]).expect("train run ok");
        assert!(
            res.as_f64() > 10.5,
            "expected MSE reduction + 10.0, got {res:?}"
        );

        // 2. `@crystallize` distills after `min_traces: 4`, hits fast-path in-distribution (0 `!Infer` calls!),
        //    and falls back to `!Infer` on out-of-distribution (OOD) shift!
        let cryst_src = r#"
            @crystallize(min_traces: 4)
            fn smart_scale(x: f64) -> f64 with !Infer {
                c: Claim[f64] = infer_f64(x)
                return c.verify_or(|v| v >= -1000.0, 0.0)
            }
        "#;
        let (c_ast, _) = check_source(cryst_src).expect("check ok");
        let c_ir = lower_module(&c_ast);
        let mut c_vm = Vm::new(&c_ir, Timeline::new_live());

        for x in [10.0, 20.0, 30.0, 40.0] {
            let _ = c_vm.call_fn("smart_scale", vec![Val::Float(x)]).unwrap();
        }
        assert_eq!(c_vm.timeline.events.len(), 4); // 4 `!Infer` calls recorded

        // 5th call in-distribution (`x = 25.0`): served by crystallized fast-path (ZERO new `!Infer` events!)
        let (pred, _) = c_vm.call_fn("smart_scale", vec![Val::Float(25.0)]).unwrap();
        assert!((pred.as_f64() - 25.0 * 0.85).abs() < 1e-9);
        assert_eq!(c_vm.timeline.events.len(), 4);
        assert_eq!(c_vm.crystal.state("smart_scale").unwrap().fast_path_hits, 1);

        // 6th call out-of-distribution (`x = 999.0`): Conformal OOD guard triggers fallback to `!Infer`!
        let _ = c_vm
            .call_fn("smart_scale", vec![Val::Float(999.0)])
            .unwrap();
        assert_eq!(c_vm.timeline.events.len(), 5);
        assert_eq!(c_vm.crystal.state("smart_scale").unwrap().ood_fallbacks, 1);
    }

    #[test]
    fn simulates_quantum_circuits_and_traps_entangled_ancilla_leaks() {
        // Ry(pi)|0> = |1> => <Z> = -1.0, with ancilla CNOT entangled and cleanly uncomputed via inverse CNOT!
        let valid_q = r#"
            unit rad
            fn main() -> f64 with !QPU {
                mut q0: ~Qubit = alloc_zero_qubit()
                mut anc: ~Qubit = alloc_zero_qubit()
                ry_gate(3.141592653589793_rad, inout q0)
                cnot_gate(q0, inout anc)
                cnot_gate(q0, inout anc)
                uncompute_zero_qubit(take anc)

                mut shots: ~Budget[Shots: 1024] = alloc_budget()
                ez: Claim[f64] = measure_z_expectation(take q0, inout shots)
                consume_budget(take shots)
                return ez.verify_or(|v| v >= -1.0, 0.0)
            }
        "#;
        let (ast, _) = check_source(valid_q).expect("check ok");
        let ir = lower_module(&ast);
        let mut vm = Vm::new(&ir, Timeline::new_live());
        let (res, _) = vm.call_fn("main", vec![]).expect("quantum sim ok");
        assert!((res.as_f64() - (-1.0)).abs() < 1e-9, "got {res:?}");

        // Forgetting the second (adjoint) CNOT leaves `anc` entangled with `q0` -> runtime trap!
        let bad_anc = r#"
            fn main() -> f64 {
                mut q0: ~Qubit = alloc_zero_qubit()
                mut anc: ~Qubit = alloc_zero_qubit()
                h_gate(inout q0)
                cnot_gate(q0, inout anc)
                uncompute_zero_qubit(take anc)
                mut shots: ~Budget[Shots: 1024] = alloc_budget()
                ez: Claim[f64] = measure_z_expectation(take q0, inout shots)
                consume_budget(take shots)
                return ez.verify_or(|v| v >= -1.0, 0.0)
            }
        "#;
        let (bast, _) = check_source(bad_anc).expect("static linearity ok");
        let bir = lower_module(&bast);
        let mut bvm = Vm::new(&bir, Timeline::new_live());
        let err = bvm.call_fn("main", vec![]).unwrap_err();
        assert!(err.contains("disentanglement violation"), "got: {err}");
    }

    #[test]
    fn executes_3d_se3_pose_chain_and_counterfactual_drone_rollouts() {
        let src = r#"
            import std.units.{m, s, V}
            import std.space.{World, Body, Camera}

            fn main() -> f64 {
                // Body is at (10, 20, 5) in World, rotated +90 deg (pi/2) around Z.
                // Camera is offset (+1, 0, +0.5) in Body -> rotated into World becomes (0, +1, +0.5),
                // so Camera origin in World = (10, 21, 5.5).
                // Obstacle at (2, 0, -1) in Camera -> in World = (10, 23, 4.5)!
                t_bw: Pose[Body -> World, m] = pose_rot_z(1.5707963267948966, 10.0, 20.0, 5.0)
                t_cb: Pose[Camera -> Body, m] = pose_translate(1.0, 0.0, 0.5)
                pt_c: Point3[Camera, m] = point3(2.0, 0.0, -1.0)

                pt_w: Point3[World, m] = (t_bw * t_cb) * pt_c
                obs_y := pt_w[1]

                // Drone at low altitude z=0.7m descending at -1.5 m/s must choose thrust > gravity (9.81)
                // to avoid violating invariant `z >= 0.5_m`!
                thrust_claim: Claim[f64] = simulate_best_thrust(0.7, -1.5, 15.8, 2.0)
                safe_thrust := thrust_claim.verify_or(|u| u >= 0.0, 9.81)
                return obs_y + safe_thrust
            }
        "#;
        let (ast, _) = check_source(src).expect("check ok");
        let ir = lower_module(&ast);
        let mut vm = Vm::new(&ir, Timeline::new_live());
        let (res, _) = vm.call_fn("main", vec![]).expect("se3 + rollout ok");
        // obs_y = 23.0, safe_thrust > 12.0 => sum > 35.0
        assert!(res.as_f64() > 35.0, "got {res:?}");
    }

    #[test]
    fn executes_algebraic_effect_handlers_with_nesting_and_captures() {
        let src = r#"
            fn sample_sensor(seed: f64) -> f64 with !Sensor {
                return sensor_read_f64(seed) + 1.0
            }

            fn telemetry_step(seed: f64) -> i64 with !Sensor, !Clock {
                s := sample_sensor(seed)
                t := clock_now_us()
                return f64_to_i64(s) + t
            }

            fn main() -> i64 {
                bias := 10.0
                base_ts := 1000
                // Outer handler provides !Clock and default !Sensor; inner handler overrides !Sensor.
                outer := handle telemetry_step(3.0) with {
                    !Sensor(x) => x * 2.0 + bias,
                    !Clock() => base_ts + 23
                }
                // outer: sample_sensor(3.0) = (3*2 + 10) + 1 = 17, t = 1023 => 1040
                nested := handle (
                    handle telemetry_step(3.0) with {
                        !Sensor(x) => x * 100.0
                    }
                ) with {
                    !Sensor(x) => x * 2.0,
                    !Clock() => 50
                }
                // nested: inner !Sensor gives 300 (+1 = 301), outer !Clock gives 50 => 351
                return outer * 1000 + nested
            }
        "#;
        let (ast, _) = check_source(src).expect("check ok");
        let ir = lower_module(&ast);
        let mut vm = Vm::new(&ir, Timeline::new_live());
        let (res, _) = vm.call_fn("main", vec![]).expect("effect handler run ok");
        assert_eq!(res, Val::Int(1_040_351));
    }

    #[test]
    fn executes_deterministic_region_arena_bump_reset_and_traps_overflow() {
        let src = r#"
            fn main() -> i64 {
                a := arena_new(4)
                i0 := arena_push(inout a, 10)
                i1 := arena_push(inout a, 25)
                arena_set(inout a, i0, 15)
                sum1 := arena_get(a, i0) + arena_get(a, i1) + arena_len(a) * 100
                // O(1) bulk reset reuses the exact same backing region
                arena_reset(inout a)
                _r0 := arena_push(inout a, 7)
                sum2 := arena_get(a, 0) + arena_len(a) * 10 + arena_cap(a)
                arena_free(take a)
                return sum1 * 1000 + sum2
            }
        "#;
        let (ast, _) = check_source(src).expect("check ok");
        let ir = lower_module(&ast);
        let mut vm = Vm::new(&ir, Timeline::new_live());
        let (res, _) = vm.call_fn("main", vec![]).expect("arena run ok");
        // sum1 = 15 + 25 + 200 = 240 ; sum2 = 7 + 10 + 4 = 21 => 240021
        assert_eq!(res, Val::Int(240_021));

        // Exceeding fixed capacity must trap deterministically (no silent heap growth).
        let overflow = r#"
            fn main() -> i64 {
                a := arena_new(2)
                _0 := arena_push(inout a, 1)
                _1 := arena_push(inout a, 2)
                _2 := arena_push(inout a, 3)
                arena_free(take a)
                return 0
            }
        "#;
        let (oast, _) = check_source(overflow).expect("check ok");
        let oir = lower_module(&oast);
        let mut ovm = Vm::new(&oir, Timeline::new_live());
        let err = ovm.call_fn("main", vec![]).unwrap_err();
        assert!(err.contains("capacity exceeded"), "got: {err}");
    }

    #[test]
    fn executes_parallel_os_threads_structured_scope_and_channels() {
        let src = r#"
            import std.sync

            fn square(n: i64) -> i64 {
                return n * n
            }

            fn producer(ch: i64, base: i64) -> i64 {
                chan_send(ch, base + 10)
                chan_send(ch, base + 20)
                return 2
            }

            fn main() -> i64 {
                // 1. Parallel fork-join across real OS threads
                t1 := task_spawn(square, 12)
                t2 := task_spawn(square, 13)
                a := task_join(take t1)
                b := task_join(take t2)

                // 2. Scoped parallel reduction (`std::thread::scope`) over 1..=10: sum(i^2) = 385
                par := task_par_sum(square, 1, 11)

                // 3. Cross-thread channel handoff
                ch := chan_new()
                tp := task_spawn(producer, ch, 100)
                m1 := chan_recv(inout ch)
                m2 := chan_recv(inout ch)
                sent := task_join(take tp)
                chan_close(take ch)

                // a=144, b=169 => 313; par=385; m1+m2+sent = 110+120+2 = 232 => total = 930
                return a + b + par + m1 + m2 + sent
            }
        "#;
        let (ast, _) = check_source(src).expect("check ok");
        let ir = lower_module(&ast);
        let mut vm = Vm::new(&ir, Timeline::new_live());
        let (res, _) = vm.call_fn("main", vec![]).expect("parallel run ok");
        assert_eq!(res, Val::Int(930));
    }

    #[test]
    fn hash_chained_flight_recorder_detects_single_bit_tampering_and_truncation() {
        let mut live = Timeline::new_live();
        live.events.push(vm::TimelineEvent {
            effect: "Sensor".into(),
            payload_bits: 12.5_f64.to_bits(),
        });
        live.events.push(vm::TimelineEvent {
            effect: "Clock".into(),
            payload_bits: 42_000,
        });
        live.events.push(vm::TimelineEvent {
            effect: "Infer".into(),
            payload_bits: 0.99_f64.to_bits(),
        });

        let tip_hex = live.chain_tip_hex();
        assert_eq!(tip_hex.len(), 64);

        let bytes = live.to_bytes();
        assert_eq!(&bytes[0..8], b"APSISLG2");

        // Intact replay verifies cleanly and preserves chain tip
        let replayed = Timeline::from_replay_bytes(&bytes).expect("intact chain verifies");
        assert_eq!(replayed.events.len(), 3);
        assert_eq!(replayed.chain_tip_hex(), tip_hex);

        // Flip 1 bit inside event #1's payload -> caught specifically at event #1!
        let mut tampered = bytes.clone();
        // Header(8) + count(4) + ev0(2 + 6 + 8 + 32 = 48) + ev1_len(2) + "Clock"(5) => payload at 67
        tampered[67] ^= 0x01;
        let err = Timeline::from_replay_bytes(&tampered).unwrap_err();
        assert!(
            err.contains("event #1") && err.contains("hash chain mismatch"),
            "unexpected error: {err}"
        );

        // Truncated trailing chain tip -> caught!
        let truncated = &bytes[..bytes.len() - 1];
        assert!(Timeline::from_replay_bytes(truncated).is_err());
    }

    #[test]
    fn optimizer_folds_rem_and_avoids_i64_min_div_overflow_panic() {
        let src = r#"
            fn main() -> i64 {
                r := 29 % 6
                // Ensure i64::MIN / -1 does not panic during constant folding
                min_like := (0 - 9223372036854775807) - 1
                if r == 999 {
                    return min_like / (0 - 1)
                }
                return r
            }
        "#;
        let (ast, _) = check_source(src).expect("check ok");
        let ir = lower_module(&ast);
        let mut vm = Vm::new(&ir, Timeline::new_live());
        let (res, _) = vm.call_fn("main", vec![]).expect("vm ok");
        assert_eq!(res, Val::Int(5));
    }

    #[test]
    fn executes_expanded_std_math_nn_and_crypto_helpers() {
        let src = r#"
            import std.math
            import std.nn
            import std.crypto
            fn main() -> i64 {
                p := pow_i64(2, 10)
                g := gcd_i64(48, 18)
                h := huber_loss_f64(3.0, 1.0, 1.0)
                s := fast_sigmoid_f64(0.0)
                ne := ct_ne_mask_i64(7, 8)
                sel := ct_select_i64(ne, 100, 0)
                // p=1024, g=6, h=1.5 -> 15, s=0.5 -> 5, sel=100 => 1024+6+15+5+100 = 1150
                return p + g + f64_to_i64(h * 10.0) + f64_to_i64(s * 10.0) + sel
            }
        "#;
        let mut visited = std::collections::BTreeSet::new();
        let ast = apsis_core::loader::resolve_source_with_imports(src, None, &mut visited)
            .expect("resolve stdlib");
        let mut checker = apsis_core::checker::Checker::new();
        checker.check_module(&ast).expect("check ok");
        let ir = lower_module(&ast);
        let mut vm = Vm::new(&ir, Timeline::new_live());
        let (res, _) = vm.call_fn("main", vec![]).expect("vm ok");
        assert_eq!(res, Val::Int(1150));
    }

    #[test]
    fn quantum_simulator_supports_full_clifford_t_and_rx_cz_gate_set() {
        // Verify: H -> T -> T (= S) -> S (= Z) -> H equals X (flips |0> to |1>, <Z> = -1.0),
        // and Rx(pi) flips |0> to |1> (<Z> = -1.0), and CZ preserves |11> phase (-1) so
        // H(q1) -> CZ(q0, q1) -> H(q1) acts as CNOT(q0, q1) flipping q1 from |0> to |1>!
        let src = r#"
            fn main() -> f64 {
                q0 := alloc_zero_qubit()
                h_gate(inout q0)
                t_gate(inout q0)
                t_gate(inout q0)
                s_gate(inout q0)
                h_gate(inout q0)
                // q0 is now |1> (<Z> = -1.0)
                q1 := alloc_zero_qubit()
                h_gate(inout q1)
                cz_gate(inout q0, inout q1)
                h_gate(inout q1)
                // q1 is now |1> (<Z> = -1.0)
                e0 := measure_z_expectation(take q0).verify_or(|v| v >= -1.01, 0.0)
                e1 := measure_z_expectation(take q1).verify_or(|v| v >= -1.01, 0.0)
                return e0 + e1
            }
        "#;
        let (ast, _) = check_source(src).expect("check ok");
        let ir = lower_module(&ast);
        let mut vm = Vm::new(&ir, Timeline::new_live());
        let (res, _) = vm.call_fn("main", vec![]).expect("vm ok");
        let v = res.as_f64();
        assert!((v - (-2.0)).abs() < 1e-9, "expected -2.0, got {v}");
    }

    #[test]
    fn crystallize_fits_quadratic_with_conformal_interval_and_rejects_noisy_unfit() {
        let mut tbl = crystallize::CrystallizeTable::new();
        tbl.register_fn("quad_fn", 5);
        for x in [0.0, 1.0, 2.0, 3.0, 4.0] {
            tbl.record_verified_trace("quad_fn", x, 2.0 * x * x - 3.0 * x + 5.0);
        }
        let (y_hat, lo, hi) = tbl
            .try_fast_path_with_interval("quad_fn", 2.5)
            .expect("in-distribution quadratic fast path");
        let exact = 2.0 * 6.25 - 7.5 + 5.0; // 10.0
        assert!(
            (y_hat - exact).abs() < 1e-4,
            "expected {exact}, got {y_hat}"
        );
        assert!(lo <= exact + 1e-4 && hi >= exact - 1e-4);
        // Out-of-distribution input triggers fallback
        assert!(tbl.try_fast_path("quad_fn", 100.0).is_none());

        // Wildly oscillatory / unfit function is refused crystallization
        tbl.register_fn("noisy_fn", 5);
        for (x, y) in [
            (0.0, 0.0),
            (1.0, 100.0),
            (2.0, -100.0),
            (3.0, 100.0),
            (4.0, -100.0),
        ] {
            tbl.record_verified_trace("noisy_fn", x, y);
        }
        assert!(tbl.try_fast_path("noisy_fn", 2.0).is_none());
    }

    #[test]
    fn ghost_functions_and_bindings_erase_completely_from_ir() {
        let with_ghost = r#"
            ghost fn proof_lemma(a: i64, b: i64) -> bool {
                return a + b >= 0
            }
            fn add_pos(a: i64, b: i64) -> i64 {
                ghost ok := proof_lemma(a, b)
                ghost sum_witness := a + b + 999
                ghost_assert(ok && sum_witness > 0)
                return a + b
            }
        "#;
        let without_ghost = r#"
            fn add_pos(a: i64, b: i64) -> i64 {
                return a + b
            }
        "#;
        let (ast_g, _) = check_source(with_ghost).expect("check with ghost");
        let (ast_plain, _) = check_source(without_ghost).expect("check without ghost");
        let ir_g = lower_module(&ast_g);
        let ir_plain = lower_module(&ast_plain);
        assert_eq!(ir_g.functions.len(), 1, "ghost fn must be erased from IR");
        assert_eq!(
            ir_g.functions[0].ops.len(),
            ir_plain.functions[0].ops.len(),
            "ghost bindings & ghost_assert must emit zero IR ops"
        );
    }

    #[test]
    fn executes_tagged_scalar_payload_enums_and_std_os_optim_world() {
        let s34 = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../examples/34_ghost_proofs_and_adts.apsis"),
        )
        .expect("read ex34");
        let (ast34, _) = check_source(&s34).expect("check ex34");
        let ir34 = lower_module(&ast34);
        assert!(
            ir34.functions.iter().all(|f| f.name != "bounded_sum"),
            "ghost fn bounded_sum must be erased"
        );
        let mut vm34 = Vm::new(&ir34, Timeline::new_live());
        let (res34, _) = vm34.call_fn("main", vec![]).expect("vm ex34");
        assert_eq!(res34, Val::Int(722));

        let s35 = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../examples/35_os_optim_world.apsis"),
        )
        .expect("read ex35");
        let (ast35, _) = check_source(&s35).expect("check ex35");
        let ir35 = lower_module(&ast35);
        let mut vm35 = Vm::new(&ir35, Timeline::new_live());
        let (res35, _) = vm35.call_fn("main", vec![]).expect("vm ex35");
        assert_eq!(res35, Val::Int(8196));
    }

    #[test]
    fn optimizer_performs_intra_block_cse_and_bitwise_identities() {
        let src = r#"
            fn k(x: i64, y: i64) -> i64 {
                a := (x + y) | 0
                b := (y + x) ^ 0
                c := (x ^ x) + (b << 0)
                return a + c
            }
            fn main() -> i64 {
                return k(10, 25)
            }
        "#;
        let (ast, _) = check_source(src).expect("check ok");
        let ir = lower_module(&ast);
        let kf = ir.functions.iter().find(|f| f.name == "k").expect("fn k");
        let live_adds = kf.blocks[0]
            .insts
            .iter()
            .filter(|&&vid| kf.ops[vid as usize].opcode == OpCode::Add)
            .count();
        let live_bitwise = kf.blocks[0]
            .insts
            .iter()
            .filter(|&&vid| {
                matches!(
                    kf.ops[vid as usize].opcode,
                    OpCode::BitOr | OpCode::BitXor | OpCode::Shl
                )
            })
            .count();
        assert_eq!(
            live_adds, 2,
            "CSE must deduplicate commutative (x+y)/(y+x) leaving only 2 Adds (`x+y` and `a+c`), got {live_adds}"
        );
        assert_eq!(
            live_bitwise, 0,
            "bitwise identities must eliminate `| 0`, `^ 0`, `^ x`, and `<< 0`"
        );
        let mut vm = Vm::new(&ir, Timeline::new_live());
        let (res, _) = vm.call_fn("main", vec![]).expect("vm ok");
        assert_eq!(res, Val::Int(70));
    }

    #[test]
    fn optimizer_folds_constant_branches_and_erases_ghost_blocks() {
        let src = r#"
            const FAST_MODE: bool = true

            fn compute(x: i64) -> i64 {
                ghost {
                    ghost check_val := x * 999
                    ghost_assert(check_val == x * 999)
                }
                mut out: i64 = 0
                if FAST_MODE {
                    out = x + 10
                } else {
                    out = x * 12345
                }
                return out
            }

            fn main() -> i64 {
                return compute(32)
            }
        "#;
        let ast = apsis_core::parse_source(src).expect("parse ok");
        let ir = lower_module(&ast);
        let cf = ir.functions.iter().find(|f| f.name == "compute").unwrap();
        let has_branch_if = cf
            .blocks
            .iter()
            .flat_map(|bb| bb.insts.iter())
            .any(|&vid| cf.ops[vid as usize].opcode == OpCode::BranchIf);
        assert!(
            !has_branch_if,
            "constant `if FAST_MODE` must fold completely to Jump with zero BranchIf remaining"
        );
        let has_jump = cf
            .blocks
            .iter()
            .flat_map(|bb| bb.insts.iter())
            .any(|&vid| cf.ops[vid as usize].opcode == OpCode::Jump);
        assert!(has_jump, "expected folded Jump terminator in compute");
        // Ghost block multiplication (999) and dead else multiplication (12345) must both be gone!
        let has_mul = cf
            .blocks
            .iter()
            .flat_map(|bb| bb.insts.iter())
            .any(|&vid| cf.ops[vid as usize].opcode == OpCode::Mul);
        assert!(
            !has_mul,
            "ghost block ops and dead-branch Mul must be completely eliminated"
        );
        let mut vm = Vm::new(&ir, Timeline::new_live());
        let (res, _) = vm.call_fn("main", vec![]).expect("vm ok");
        assert_eq!(res, Val::Int(42));
    }

    #[test]
    fn optimizer_inlines_pure_leaf_functions_and_folds_across_calls() {
        let src = r#"
            fn sq(x: i64) -> i64 {
                return x * x
            }
            fn add_bias(x: i64) -> i64 {
                return x + 7
            }
            fn main() -> i64 {
                return add_bias(sq(6))
            }
        "#;
        let ast = apsis_core::parse_source(src).expect("parse ok");
        let ir = lower_module(&ast);
        let mf = ir.functions.iter().find(|f| f.name == "main").unwrap();
        let live_calls = mf
            .blocks
            .iter()
            .flat_map(|bb| bb.insts.iter())
            .filter(|&&vid| mf.ops[vid as usize].opcode == OpCode::Call)
            .count();
        assert_eq!(
            live_calls, 0,
            "pure leaf calls `sq` and `add_bias` must be completely inlined into `main`"
        );
        let mut vm = Vm::new(&ir, Timeline::new_live());
        let (res, _) = vm.call_fn("main", vec![]).expect("vm ok");
        assert_eq!(res, Val::Int(43));

        // Store-to-load forwarding + unused-slot DSE must eliminate all Move ops in `main`!
        let live_moves = mf
            .blocks
            .iter()
            .flat_map(|bb| bb.insts.iter())
            .filter(|&&vid| mf.ops[vid as usize].opcode == OpCode::Move)
            .count();
        assert_eq!(
            live_moves, 0,
            "inlining + forwarding + DSE must eliminate all temporary Move ops in `main`, got {live_moves}"
        );
    }

    #[test]
    fn optimizer_erases_static_assert_and_folds_bool_and_self_comparisons() {
        let src = r#"
            fn compute(x: i64) -> i64 {
                assert(x == x)
                cond := (x == x) && (!(!true))
                if cond {
                    return x + 1
                }
                return 0
            }
            fn main() -> i64 {
                return compute(41)
            }
        "#;
        let ast = apsis_core::parse_source(src).expect("parse ok");
        let ir = lower_module(&ast);
        let cf = ir.functions.iter().find(|f| f.name == "compute").unwrap();
        let has_assert_call = cf.blocks.iter().flat_map(|b| b.insts.iter()).any(|&vid| {
            cf.ops[vid as usize].opcode == OpCode::Call
                && cf.calls[cf.ops[vid as usize].a as usize].callee == "assert"
        });
        assert!(
            !has_assert_call,
            "static `assert` must be zero-op erased from ApsisIR"
        );
        let live_branches = cf
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter(|&&vid| cf.ops[vid as usize].opcode == OpCode::BranchIf)
            .count();
        assert_eq!(
            live_branches, 0,
            "self-comparison & boolean identities must fold `BranchIf` away, got {live_branches}"
        );
        let mut vm = Vm::new(&ir, Timeline::new_live());
        let (res, _) = vm.call_fn("main", vec![]).expect("vm ok");
        assert_eq!(res, Val::Int(42));
    }

    #[test]
    fn prune_unreachable_functions_removes_dead_helpers_after_inlining() {
        let src = r#"
            fn dead_helper(x: i64) -> i64 {
                return x * 123
            }
            fn live_leaf(x: i64) -> i64 {
                return x + 10
            }
            fn main() -> i64 {
                return live_leaf(32)
            }
        "#;
        let ast = apsis_core::parse_source(src).expect("parse ok");
        let mut ir = lower_module(&ast);
        let pruned = prune_unreachable_functions(&mut ir, &["main"]);
        assert_eq!(
            pruned, 2,
            "both `dead_helper` and inlined `live_leaf` should be pruned when rooted at `main`"
        );
        assert_eq!(ir.functions.len(), 1);
        assert_eq!(ir.functions[0].name, "main");
        let mut vm = Vm::new(&ir, Timeline::new_live());
        let (res, _) = vm.call_fn("main", vec![]).expect("vm ok");
        assert_eq!(res, Val::Int(42));
    }

    #[test]
    fn lowers_dynamic_str_byte_at_str_len_str_eq_and_str_starts_with() {
        let src = r#"
            fn main() -> i64 {
                s := "apsis42"
                if !str_starts_with(s, "apsis") { return 1 }
                if !str_eq(s, "apsis42") { return 2 }
                if str_eq(s, "other") { return 3 }
                mut sum := 0
                for i in 0..str_len(s) {
                    b := str_byte_at(s, i)
                    if b >= 48 && b <= 57 {
                        sum = sum * 10 + (b - 48)
                    }
                }
                if str_byte_at(s, 99) != 0 { return 4 }
                return sum
            }
        "#;
        let ast = apsis_core::parse_source(src).expect("parse ok");
        apsis_core::check_source(src).expect("check ok");
        let ir = lower_module(&ast);
        let mut vm = Vm::new(&ir, Timeline::new_live());
        let (res, _) = vm.call_fn("main", vec![]).expect("vm ok");
        assert_eq!(res, Val::Int(42));
    }

    #[test]
    fn executes_generational_pool_swar_ndjson_embedded_db_multimethods_and_quantifiers() {
        let src = r#"
            import std.arena.{gen_pack, gen_pool_init, gen_pool_write, gen_pool_read, gen_pool_free}
            import std.db.{db_table_insert, db_table_get_latest, db_live_sum_above}
            import std.text.{ndjson_scan_arena_words, ASCII_NEWLINE}

            type Vec2 = { x: i64, y: i64 }
            type Box1 = { w: i64 }

            @multimethod
            fn area_mix(a: Vec2, b: Box1) -> i64 { return (a.x + a.y) * b.w }

            @multimethod
            fn area_mix(a: Box1, b: Vec2) -> i64 { return a.w + b.x * b.y }

            fn main() -> i64 {
                // 1. Generational memory pool (Blood/Vale-grade ABA prevention, zero GC)
                mut pool := arena_new(16)
                gen_pool_init(inout pool, 4)
                h1 := gen_pack(2, 1)
                _w1 := gen_pool_write(inout pool, h1, 77)
                v_live := gen_pool_read(inout pool, h1, -1)
                next_g := gen_pool_free(inout pool, h1)
                v_stale := gen_pool_read(inout pool, h1, -1)
                h2 := gen_pack(2, next_g)
                _w2 := gen_pool_write(inout pool, h2, 99)
                v_reborn := gen_pool_read(inout pool, h2, -1)
                v_still_stale := gen_pool_read(inout pool, h1, -1)
                arena_free(take pool)
                if v_live != 77 || v_stale != -1 || v_reborn != 99 || v_still_stale != -1 {
                    return 101
                }

                // 2. Embedded MVCC table & live query (Dovy-DB-surpassing zero-GC)
                mut tbl := arena_new(32)
                _r1 := db_table_insert(inout tbl, 1, 250, 1)
                _r2 := db_table_insert(inout tbl, 2, 600, 2)
                _r3 := db_table_insert(inout tbl, 1, 900, 3)
                snap2_k1 := db_table_get_latest(inout tbl, 1, 2, 0)
                snap3_k1 := db_table_get_latest(inout tbl, 1, 3, 0)
                live_sum := db_live_sum_above(inout tbl, 500, 3)
                arena_free(take tbl)
                if snap2_k1 != 250 || snap3_k1 != 900 || live_sum != 1500 {
                    return 102
                }

                // 3. 64-bit SWAR NDJSON scanner (3 newlines packed across two 8-byte words)
                mut txt := arena_new(8)
                w_two_nl := 10 + (65 * 256) + (10 * 65536)
                w_one_nl := 66 + (10 * 256)
                arena_push(inout txt, w_two_nl)
                arena_push(inout txt, w_one_nl)
                nl_cnt := ndjson_scan_arena_words(inout txt, ASCII_NEWLINE)
                arena_free(take txt)
                if nl_cnt != 3 {
                    return 103
                }

                // 4. Runtime `forall` / `exists` & compile-time `@multimethod`
                arr := [2, 4, 6, 8]
                all_even := forall(0, 4, |i| (arr[i] & 1) == 0)
                has_six  := exists(0, 4, |i| arr[i] == 6)
                if !all_even || !has_six {
                    return 104
                }
                v := Vec2 { x: 3, y: 4 }
                bx := Box1 { w: 5 }
                return area_mix(v, bx) + area_mix(bx, v)
            }
        "#;
        let (ast, _) = check_source(src).expect("check ok");
        let ir = lower_module(&ast);
        let mut vm = Vm::new(&ir, Timeline::new_live());
        let (res, _) = vm.call_fn("main", vec![]).expect("vm ok");
        // (3+4)*5 + (5 + 3*4) = 35 + 17 = 52
        assert_eq!(res, Val::Int(52));
    }
}
