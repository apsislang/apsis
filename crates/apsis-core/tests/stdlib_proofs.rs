//! Check every embedded @verified function, including modules defined inline in the loader.
use apsis_core::ast::Item;
use apsis_core::loader::{builtin_std_module, STD_MODULES};
use apsis_core::prove::{kernel, prove_module, replay_matches, ProveOptions, Status};
use apsis_core::{check_source_for_proof, parse_source};

#[test]
fn verify_embedded_contracts_and_replay_certificates() {
    let mut failures = Vec::new();
    let mut checked = 0;
    for &(name, _, _) in STD_MODULES {
        let path: Vec<_> = name.split('.').map(str::to_owned).collect();
        let src = builtin_std_module(&path).unwrap();
        let parsed = parse_source(src).unwrap();
        let verified: Vec<_> = parsed
            .items
            .iter()
            .filter_map(|it| match it {
                Item::FnDecl(f) if f.attrs.iter().any(|a| a.name == "verified") => {
                    Some(f.name.clone())
                }
                _ => None,
            })
            .collect();
        if verified.is_empty() {
            continue;
        }
        let import = format!("import {name}.{{{}}}", verified.join(", "));
        let module =
            check_source_for_proof(&import).unwrap_or_else(|errors| panic!("{import}: {errors:?}"));
        let opts = ProveOptions {
            focus: Some(verified.iter().cloned().collect()),
            ..Default::default()
        };
        let report = prove_module(&module, &opts);
        assert_eq!(report.fns.len(), verified.len(), "{name}");
        if !report.all_proved() {
            for f in report.fns.iter().filter(|f| !f.fully_proved()) {
                let unproved: Vec<_> = f
                    .obligations
                    .iter()
                    .filter(|o| !matches!(o.status, Status::Proved))
                    .map(|o| (&o.desc, &o.status))
                    .collect();
                failures.push(format!(
                    "{name}.{}: {unproved:?} {:?} {:?}",
                    f.name, f.unsupported, f.flow.violations
                ));
            }
            continue;
        }
        let cert = report.certificate(name);
        let total = report.totals().0;
        assert_eq!(
            kernel::check_certificate(&cert).unwrap().proved_checked,
            total,
            "{name}"
        );
        assert_eq!(
            replay_matches(&prove_module(&module, &opts), &cert).unwrap(),
            total,
            "{name}"
        );
        checked += total;
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    assert!(checked > 0);
    println!("Replayed {checked} embedded proof obligations");
}
