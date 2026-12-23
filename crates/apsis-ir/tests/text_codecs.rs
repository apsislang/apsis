use apsis_core::check_source;
use apsis_ir::{lower_module, Timeline, Val, Vm};

#[test]
fn ascii_and_hex_match_rust_for_every_byte() {
    let (ast, _) = check_source("import std.ascii\nimport std.hex\n").unwrap();
    let ir = lower_module(&ast);
    let mut vm = Vm::new(&ir, Timeline::new_live());
    for b in 0u8..=255 {
        let mut call = |name| vm.call_fn(name, vec![Val::Int(b.into())]).unwrap().0;
        assert_eq!(call("ascii_lower"), Val::Int(b.to_ascii_lowercase().into()));
        assert_eq!(call("ascii_upper"), Val::Int(b.to_ascii_uppercase().into()));
        assert_eq!(call("ascii_is_alpha").as_bool(), b.is_ascii_alphabetic());
        assert_eq!(call("ascii_is_digit").as_bool(), b.is_ascii_digit());
        assert_eq!(call("ascii_is_alnum").as_bool(), b.is_ascii_alphanumeric());
        assert_eq!(
            call("ascii_is_printable").as_bool(),
            b == b' ' || b.is_ascii_graphic()
        );
        assert_eq!(
            call("ascii_is_ident_start").as_bool(),
            b == b'_' || b.is_ascii_alphabetic()
        );
        assert_eq!(
            call("ascii_is_ident_continue").as_bool(),
            b == b'_' || b.is_ascii_alphanumeric()
        );
        // Apsis includes vertical tab in the six ASCII whitespace characters.
        assert_eq!(
            call("ascii_is_space").as_bool(),
            b.is_ascii_whitespace() || b == 11
        );
        for (name, base) in [("ascii_digit", 10), ("hex_value", 16)] {
            let expected = char::from(b).to_digit(base).map_or(-1, i64::from);
            assert_eq!(call(name), Val::Int(expected), "{name}({b})");
        }
        for upper in [true, false] {
            let mut encode = |n: u8| {
                vm.call_fn("hex_digit", vec![Val::Int(n.into()), Val::Bool(upper)])
                    .unwrap()
                    .0
            };
            let digits = vec![encode(b >> 4), encode(b & 15)];
            for (name, expected) in ["hex_high_digit", "hex_low_digit"].into_iter().zip(&digits) {
                let actual = vm
                    .call_fn(name, vec![Val::Int(b.into()), Val::Bool(upper)])
                    .unwrap()
                    .0;
                assert_eq!(&actual, expected);
            }
            assert_eq!(
                vm.call_fn("hex_byte", digits).unwrap().0,
                Val::Int(b.into())
            );
        }
    }
}

#[test]
fn utf8_stream_matches_rust_from_every_state() {
    let (ast, _) = check_source("import std.utf8\n").unwrap();
    let ir = lower_module(&ast);
    let mut vm = Vm::new(&ir, Timeline::new_live());
    for b in 0u8..=255 {
        let byte = Val::Int(b.into());
        let cont = vm
            .call_fn("utf8_is_continuation", vec![byte.clone()])
            .unwrap()
            .0;
        assert_eq!(cont.as_bool(), b & 0xc0 == 0x80);
        let width = vm
            .call_fn("utf8_lead_width", vec![byte.clone()])
            .unwrap()
            .0
            .as_i64();
        let state = vm.call_fn("utf8_step", vec![Val::Int(0), byte]).unwrap().0;
        let remaining = vm
            .call_fn("utf8_remaining", vec![state])
            .unwrap()
            .0
            .as_i64();
        assert_eq!(width, remaining + 1, "lead byte {b:#x}");
    }
    let mut step = |state, byte: u8| {
        vm.call_fn("utf8_step", vec![Val::Int(state), Val::Int(byte.into())])
            .unwrap()
            .0
            .as_i64()
    };
    // Reach each state with a representative prefix. Compare every possible
    // next byte and probe the distinct continuation ranges for partial input.
    let prefixes: &[&[u8]] = &[
        &[0xff],
        &[],
        &[0xc2],
        &[0xe1],
        &[0xf1],
        &[0xe0],
        &[0xed],
        &[0xf0],
        &[0xf4],
    ];
    let suffixes: &[&[u8]] = &[
        &[],
        &[0x80],
        &[0x80, 0x80],
        &[0xa0, 0x80],
        &[0x80, 0x80, 0x80],
        &[0x90, 0x80, 0x80],
    ];
    for (i, &prefix) in prefixes.iter().enumerate() {
        let start = prefix.iter().copied().fold(0, &mut step);
        assert_eq!(start, i as i64 - 1);
        for byte in 0u8..=255 {
            let next = step(start, byte);
            let chunk = [prefix, &[byte]].concat();
            let invalid = std::str::from_utf8(&chunk).is_err_and(|e| e.error_len().is_some());
            assert_eq!(next == -1, invalid, "{chunk:x?}");
            if invalid {
                continue;
            }
            for &suffix in suffixes {
                let final_state = suffix.iter().copied().fold(next, &mut step);
                let bytes = [chunk.as_slice(), suffix].concat();
                assert_eq!(
                    final_state == 0,
                    std::str::from_utf8(&bytes).is_ok(),
                    "{bytes:x?}"
                );
            }
        }
    }
}
