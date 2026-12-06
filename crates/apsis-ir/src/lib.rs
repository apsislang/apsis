pub mod autodiff;
pub mod ir;
pub mod vm;

pub use ir::{lower_module, BlockId, IrFunction, IrModule, IrOp, IrType, OpCode, ValueId};
pub use vm::{Timeline, Val, Vm};

#[cfg(test)]
mod tests {
    use super::*;
    use apsis_core::check_source;

    #[test]
    fn ir_op_is_packed_16_bytes() {
        assert_eq!(std::mem::size_of::<IrOp>(), 16);
    }

    #[test]
    fn synthesizes_exact_reverse_mode_gradient_in_apsis_ir() {
        // L(w, x, target) = (w * x - target) * (w * x - target)
        // dL/dw = 2 * (w * x - target) * x
        // For w=3.0, x=4.0, target=10.0 => pred=12.0, err=2.0, dL/dw = 2 * 2 * 4 = 16.0!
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

        // Live run records `!Clock` into binary `.apsislog`
        let mut live_vm = Vm::new(&ir, Timeline::new_live());
        let (live_val, _) = live_vm.call_fn("main", vec![]).expect("live run ok");
        let log_bytes = live_vm.timeline.to_bytes();

        // Deterministic replay reproduces exact microsecond timestamp + loop result bit-for-bit!
        let replay_tl = Timeline::from_replay_bytes(&log_bytes).expect("valid log");
        let mut replay_vm = Vm::new(&ir, replay_tl);
        let (replay_val, _) = replay_vm.call_fn("main", vec![]).expect("replay run ok");

        assert_eq!(live_val, replay_val);
    }
}
