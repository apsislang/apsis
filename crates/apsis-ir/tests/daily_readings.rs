use apsis_core::check_source;
use apsis_ir::{lower_module, Timeline, Val, Vm};

fn call(vm: &mut Vm<'_>, name: &str, args: &[i64]) -> Val {
    let inputs = args.iter().copied().map(Val::Int).collect();
    vm.call_fn(name, inputs).unwrap().0
}

#[test]
fn gregorian_calendar_covers_all_supported_years() {
    let (ast, _) = check_source("import std.calendar").unwrap();
    let ir = lower_module(&ast);
    let mut vm = Vm::new(&ir, Timeline::new_live());
    for year in 1..=9999 {
        let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
        assert_eq!(
            call(&mut vm, "is_leap_year", &[year]).as_bool(),
            leap,
            "{year}"
        );
        assert_eq!(
            call(&mut vm, "days_in_year", &[year]).as_i64(),
            if leap { 366 } else { 365 }
        );
        assert_eq!(call(&mut vm, "date_valid", &[year, 2, 29]).as_bool(), leap);
    }
    for (i, days) in [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
        .into_iter()
        .enumerate()
    {
        let month = i as i64 + 1;
        assert!(call(&mut vm, "date_valid", &[2023, month, days]).as_bool());
        assert!(!call(&mut vm, "date_valid", &[2023, month, days + 1]).as_bool());
    }
    for invalid in [
        [0, 1, 1],
        [10000, 1, 1],
        [2024, 0, 1],
        [2024, 13, 1],
        [2024, 1, 0],
    ] {
        assert!(!call(&mut vm, "date_valid", &invalid).as_bool());
    }
}

#[test]
fn csv_boundaries_survive_quotes_and_crlf_across_chunks() {
    let (ast, _) = check_source("import std.csv").unwrap();
    let ir = lower_module(&ast);
    let mut vm = Vm::new(&ir, Timeline::new_live());
    let mut scan = |chunks: &[&[u8]]| {
        let (mut state, mut commas, mut rows) = (0, 0, 0);
        for chunk in chunks {
            for &byte in *chunk {
                state = call(&mut vm, "csv_step", &[state, byte.into()]).as_i64();
                commas += i32::from(state == 0);
                rows += i32::from(state == 5);
            }
        }
        (
            call(&mut vm, "csv_complete", &[state]).as_bool(),
            commas,
            rows,
        )
    };
    let data = b"1,\"a,b\",3\r\n,\"line\nwith \"\"quotes\"\"\",\n";
    for split in 0..=data.len() {
        assert_eq!(scan(&[&data[..split], &data[split..]]), (true, 4, 2));
    }
    assert_eq!(scan(&[b"one,two,"]), (true, 2, 0));
    for invalid in ["a\"b", "\"a\"b", "\"open", "end\r", "a\rb\n"] {
        assert!(!scan(&[invalid.as_bytes()]).0, "{invalid:?}");
    }
}

#[test]
fn decimal_values_round_trip_and_invalid_fields_stay_invalid() {
    let (ast, _) = check_source("import std.decimal").unwrap();
    let ir = lower_module(&ast);
    let mut vm = Vm::new(&ir, Timeline::new_live());
    for n in [0u32, 9, 10, 99, 100, 10405060, u32::MAX] {
        let mut value = i64::from(n);
        let mut digits = Vec::new();
        loop {
            digits.push(call(&mut vm, "decimal_last_digit", &[value]).as_i64() as u8);
            value = call(&mut vm, "decimal_prefix", &[value]).as_i64();
            if value == 0 {
                break;
            }
        }
        digits.reverse();
        assert_eq!(digits, n.to_string().as_bytes());
    }
    for field in [
        "0",
        "007",
        "4294967295",
        "4294967296",
        "7x4",
        "-1",
        " 9",
        "99999999999",
    ] {
        let parsed = field.bytes().fold(0, |n, b| {
            call(&mut vm, "decimal_u32_step", &[n, b.into()]).as_i64()
        });
        assert_eq!(parsed, field.parse::<u32>().map_or(-1, i64::from));
    }
    for value in 0..=99 {
        let digits = format!("{value:02}").into_bytes();
        assert_eq!(
            call(
                &mut vm,
                "decimal_pair",
                &[digits[0].into(), digits[1].into()]
            )
            .as_i64(),
            value
        );
    }
}

#[test]
fn integer_statistics_match_sorted_reference_for_extremes_and_ties() {
    let (ast, _) = check_source("import std.stats").unwrap();
    let ir = lower_module(&ast);
    let mut vm = Vm::new(&ir, Timeline::new_live());
    let samples = [i64::from(i32::MIN), -3, -1, 0, 2, 7, i64::from(i32::MAX)];
    for a in samples {
        for b in samples {
            for c in samples {
                let values = [a, b, c];
                let mut sorted = values;
                sorted.sort();
                assert_eq!(call(&mut vm, "median3_i64", &values).as_i64(), sorted[1]);
                assert_eq!(
                    call(&mut vm, "spread3_i32", &values).as_i64(),
                    sorted[2] - sorted[0]
                );
                assert_eq!(
                    call(&mut vm, "mean3_i32", &values).as_i64(),
                    (a + b + c) / 3
                );
            }
        }
    }
    assert_eq!(
        call(&mut vm, "median3_i64", &[i64::MAX, 42, i64::MIN]).as_i64(),
        42
    );
}

#[test]
fn half_open_intervals_match_enumerated_ticks() {
    let (ast, _) = check_source("import std.interval").unwrap();
    let ir = lower_module(&ast);
    let mut vm = Vm::new(&ir, Timeline::new_live());
    for a in 0..5 {
        for b in 0..5 {
            for c in 0..5 {
                assert_eq!(
                    call(&mut vm, "interval_contains", &[a, b, c]).as_bool(),
                    (a..b).contains(&c)
                );
                for d in 0..5 {
                    let count = (a..b).filter(|i| (c..d).contains(i)).count() as i64;
                    assert_eq!(
                        call(&mut vm, "intervals_overlap", &[a, b, c, d]).as_bool(),
                        count > 0
                    );
                    assert_eq!(
                        call(&mut vm, "overlap_ticks", &[a, b, c, d]).as_i64(),
                        count
                    );
                }
            }
        }
    }
    assert_eq!(
        call(&mut vm, "overlap_ticks", &[0, i64::MAX, 0, i64::MAX]).as_i64(),
        i64::MAX
    );
}
