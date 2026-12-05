pub mod ast;
pub mod checker;
pub mod diag;
pub mod lexer;
pub mod parser;

use ast::Module;
use checker::{CheckSummary, Checker};
use diag::Diagnostic;
use parser::Parser;

pub fn parse_source(source: &str) -> Result<Module, Diagnostic> {
    let tokens = lexer::tokenize(source)?;
    let mut parser = Parser::new(tokens);
    parser.parse_module()
}

pub fn check_source(source: &str) -> Result<(Module, CheckSummary), Vec<Diagnostic>> {
    let module = parse_source(source).map_err(|e| vec![e])?;
    let mut checker = Checker::new();
    let summary = checker.check_module(&module);
    if checker.diagnostics.is_empty() {
        Ok((module, summary))
    } else {
        Err(checker.diagnostics)
    }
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
    fn verifies_all_golden_examples() {
        for file in [
            "../../examples/01_uart_mmio.apsis",
            "../../examples/02_epistemic_triage.apsis",
            "../../examples/03_transformer_train.apsis",
            "../../examples/04_drone_mpc.apsis",
            "../../examples/05_quantum_vqe.apsis",
        ] {
            let src = std::fs::read_to_string(file).unwrap();
            assert!(check_source(&src).is_ok(), "failed checking {file}");
        }
    }
}
