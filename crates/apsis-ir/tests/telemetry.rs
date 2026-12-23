use apsis_core::check_source;
use apsis_ir::{lower_module, Timeline, Val, Vm};

#[test]
fn wire_fields_match_rust_across_sign_and_byte_boundaries() {
    let (ast, _) = check_source("import std.bytes").unwrap();
    let ir = lower_module(&ast);
    let mut vm = Vm::new(&ir, Timeline::new_live());
    let mut call = |name, args: &[i64]| {
        let args = args.iter().copied().map(Val::Int).collect();
        vm.call_fn(name, args).unwrap().0.as_i64()
    };
    for value in [
        0u32,
        1,
        255,
        256,
        32767,
        32768,
        65535,
        65536,
        0x7fffff,
        0x800000,
        0xffffff,
        0x01020304,
        0x7fffffff,
        0x80000000,
        u32::MAX,
    ] {
        let [a, b, c, d] = value.to_be_bytes().map(i64::from);
        let n = i64::from(value);
        assert_eq!(call("read_be32", &[a, b, c, d]), n);
        assert_eq!(call("read_le32", &[d, c, b, a]), n);
        assert_eq!(call("read_be24", &[b, c, d]), n & 0xffffff);
        assert_eq!(call("read_le24", &[d, c, b]), n & 0xffffff);
        assert_eq!(call("high_word32", &[n]), n >> 16);
        assert_eq!(call("low_word32", &[n]), n & 0xffff);
        assert_eq!(
            call("sign_extend16", &[n & 0xffff]),
            i64::from(value as i16)
        );
        assert_eq!(
            call("sign_extend24", &[n & 0xffffff]),
            i64::from((value << 8) as i32 >> 8)
        );
        assert_eq!(call("sign_extend32", &[n]), i64::from(value as i32));
    }
}

#[test]
fn clocks_and_headings_agree_with_modular_arithmetic() {
    let (ast, _) = check_source("import std.time\nimport std.robotics").unwrap();
    let ir = lower_module(&ast);
    let mut vm = Vm::new(&ir, Timeline::new_live());
    let mut call = |name, a, b| vm.call_fn(name, vec![Val::Int(a), Val::Int(b)]).unwrap().0;
    let times = [0u32, 1, 0x7fffffff, 0x80000000, u32::MAX];
    for now in times {
        for start in times {
            let elapsed = now.wrapping_sub(start);
            let (a, b) = (i64::from(now), i64::from(start));
            assert_eq!(call("ticks_elapsed", a, b).as_i64(), (a - b).max(0));
            assert_eq!(call("ticks_elapsed32", a, b).as_i64(), i64::from(elapsed));
            assert_eq!(
                call("deadline_reached32", a, b).as_bool(),
                elapsed < 1 << 31
            );
        }
    }
    let angles = [0i64, 1, 179999, 180000, 180001, 359999];
    for current in angles {
        for goal in angles {
            let delta = call("heading_delta_mdeg", current, goal).as_i64();
            assert_eq!(delta, (goal - current + 180000).rem_euclid(360000) - 180000);
            assert_eq!(call("heading_after_mdeg", current, delta).as_i64(), goal);
        }
    }
}

#[test]
fn selective_imports_do_not_capture_caller_definitions() {
    let (ast, _) = check_source(
        r#"
        import std.hex.{hex_byte}
        import std.hex.{hex_high_digit}
        fn hex_value(b: i64) -> i64 { return 1 }
        fn main() -> i64 { return hex_byte(hex_high_digit(160, true), 66) + hex_value(0) }
    "#,
    )
    .unwrap();
    let ir = lower_module(&ast);
    let mut vm = Vm::new(&ir, Timeline::new_live());
    assert_eq!(vm.call_fn("main", vec![]).unwrap().0, Val::Int(172));
}
