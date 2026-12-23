use apsis_core::ast::Item;
use apsis_core::loader::{builtin_std_module, resolve_source_with_imports, STD_MODULES};
use apsis_core::{check_source, parse_source};

#[test]
fn every_standard_function_can_be_imported_individually() {
    let mut failures = Vec::new();
    for &(module, _, _) in STD_MODULES {
        let path: Vec<_> = module.split('.').map(str::to_owned).collect();
        let src = builtin_std_module(&path).unwrap();
        for item in parse_source(src).unwrap().items {
            if let Item::FnDecl(f) = item {
                let import = format!("import {module}.{{{}}}", f.name);
                if let Err(errors) = check_source(&import) {
                    failures.push(format!("{import}: {}", errors[0].message));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn repeated_selections_keep_helpers_and_constants_private() {
    let src = r#"
        import std.bytes.{read_le32}
        import std.bytes.{read_be16}
        import std.bytes.{read_le32}
        import std.units.{celsius_to_kelvin}
        import std.hex.{hex_byte}
        fn hex_value(b: i64) -> i64 { return 0 }
        fn main() -> i64 { return read_le32(1,2,3,4) + read_be16(5,6) + hex_byte(65,66) }
    "#;
    let (module, _) = check_source(src).unwrap();
    let names: Vec<_> = module
        .items
        .iter()
        .filter_map(|it| match it {
            Item::FnDecl(f) => Some(f.name.as_str()),
            Item::ConstDecl { name, .. } => Some(name.as_str()),
            _ => None,
        })
        .collect();
    for name in ["read_le32", "read_be16", "hex_byte", "hex_value"] {
        assert_eq!(names.iter().filter(|&&n| n == name).count(), 1);
    }
    for name in ["read_be32", "read_le16", "hex_digit", "KELVIN_OFFSET"] {
        assert!(!names.contains(&name));
    }
    assert!(
        check_source("import std.hex.{hex_byte}\nfn main() -> i64 { return hex_value(65) }")
            .is_err()
    );
    check_source(
        "import std.hex.{hex_byte}\nimport std.hex\nfn main() -> i64 { return hex_value(65) }",
    )
    .unwrap();
}

#[test]
fn repeated_imports_check_each_effect_boundary() {
    let path = std::env::temp_dir().join(format!("apsis-select-{}", std::process::id()));
    std::fs::create_dir_all(&path).unwrap();
    let file = path.join("helpers.apsis");
    std::fs::write(
        &file,
        r#"
        fn pure() -> i64 { return 0 }
        fn helper() -> i64 with !FS { return 1 }
        fn wrapper() -> i64 { return helper() }
    "#,
    )
    .unwrap();
    let result = resolve_source_with_imports(
        "import helpers.{pure}\nimport helpers.{wrapper} allow !Pure",
        Some(&path),
        &mut Default::default(),
    );
    std::fs::remove_file(file).unwrap();
    std::fs::remove_dir(path).unwrap();
    let errors = result.unwrap_err();
    assert!(errors
        .iter()
        .any(|e| e.kind == "E0426" && e.message.contains("helper")));
}
