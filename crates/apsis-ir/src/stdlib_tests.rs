//! Each module has a self-contained suite of ordinary Apsis tests. Embed the
//! sources so an installed compiler can test itself without a checkout.
macro_rules! suites {
    ($($module:ident),+ $(,)?) => {
        pub const SUITES: &[(&str, &str)] = &[$((
            concat!("std.", stringify!($module)),
            include_str!(concat!("stdlib_tests/", stringify!($module), ".apsis")),
        )),+];

        $(
            #[test]
            fn $module() {
                let name = concat!("std.", stringify!($module));
                let (_, source) = SUITES.iter().find(|(module, _)| *module == name).unwrap();
                let (ast, _) = apsis_core::check_source(source).unwrap();
                let results = crate::run_tests(&ast, None);
                assert!(!results.is_empty(), "{name}");
                for (test, result) in results {
                    result.unwrap_or_else(|e| panic!("{name}::{test}: {e}"));
                }
            }
        )+
    };
}

suites! {
    core, math, bits, stats, interval, simd, units, space,
    orbit, safety, control, aviation, launch, recovery, ev, robotics,
    rail, medical, os, arena, vec, sync, bytes, calendar,
    time, io, net, dsp, bpf, tx, db, ascii,
    hex, utf8, csv, decimal, text, arrow, dist, nn,
    optim, world, quantum, crypto, fin, bio, chem, ui,
    chain, enterprise, testing, bank, qrbill, ledger, fx, risk,
    security, audit, can, modbus, plc, energy, telemetry, inference,
}

#[test]
fn every_standard_function_has_a_named_test_with_multiple_calls() {
    use apsis_core::ast::{Expr, Item, Stmt};
    use apsis_core::loader::{builtin_std_module, STD_MODULES};
    use std::collections::BTreeMap;

    let sources: BTreeMap<_, _> = SUITES.iter().copied().collect();
    assert_eq!(sources.len(), SUITES.len(), "duplicate suite");
    assert_eq!(sources.len(), STD_MODULES.len());
    let mut missing = Vec::new();
    for &(module, _, _) in STD_MODULES {
        let path: Vec<_> = module.split('.').map(str::to_owned).collect();
        let library = apsis_core::parse_source(builtin_std_module(&path).unwrap()).unwrap();
        let (ast, _) = apsis_core::check_source(sources[module]).unwrap();
        // Inspect executable calls before optimization. A name in a comment,
        // a proof-only block or a different test does not count as coverage.
        let ir = crate::ir::lower_test_module(&ast);
        for item in library.items {
            let Item::FnDecl(f) = item else { continue };
            let name = format!("test_{}", f.name);
            // The IR scalarizes returned records (Vec4, linear tokens) during
            // lowering. For these, inspect the original non-ghost bindings.
            let record_bindings = ast
                .items
                .iter()
                .find_map(|it| match it {
                    Item::FnDecl(test) if test.name == name => Some(
                        test.body
                            .iter()
                            .filter(|stmt| {
                                let Stmt::Let {
                                    init,
                                    is_ghost: false,
                                    ..
                                } = stmt
                                else {
                                    return false;
                                };
                                matches!(init.as_ref(), Expr::Call { callee, .. }
                                    if matches!(callee.as_ref(), Expr::Path { segments, .. }
                                        if segments.as_slice() == [f.name.as_str()]))
                            })
                            .count(),
                    ),
                    _ => None,
                })
                .unwrap_or(0);
            let covered = ir.find_fn(&name).is_some_and(|test| {
                let direct = test
                    .calls
                    .iter()
                    .filter(|call| call.callee == f.name)
                    .count();
                test.is_test && test.params.is_empty() && direct.max(record_bindings) >= 2
            });
            if !covered {
                missing.push(format!("{module}.{}", f.name));
            }
        }
    }
    assert!(missing.is_empty(), "Missing unit cases: {missing:?}");
}
