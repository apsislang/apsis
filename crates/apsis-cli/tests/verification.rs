use apsis_core::lockfile::Lockfile;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

struct Workspace(PathBuf);

impl Workspace {
    fn new(name: &str) -> Self {
        let root = std::env::temp_dir().join(format!("apsis-{name}-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        Self(root)
    }

    fn write(&self, name: &str, text: &str) {
        fs::write(self.0.join(name), text).unwrap();
    }

    fn run(&self, args: &[&str], success: bool) -> String {
        let output = Command::new(env!("CARGO_BIN_EXE_apsis"))
            .current_dir(&self.0)
            .args(args)
            .output()
            .unwrap();
        assert_eq!(output.status.success(), success, "{output:?}");
        String::from_utf8(output.stdout).unwrap()
    }
}

impl Drop for Workspace {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

#[test]
fn frozen_checks_resolved_sources_and_never_updates_records() {
    let ws = Workspace::new("resolved");
    ws.write(
        "main.apsis",
        "use helper::{get}\nfn main() -> i64 { return get() }",
    );
    let helper = "fn get() -> i64 {\n s := @embed_file(\"data.txt\")\n return str_len(s)\n}";
    ws.write("helper.apsis", helper);
    ws.write("data.txt", "one");
    let frozen = ["check", "main.apsis", "--json", "--frozen"];
    ws.run(&frozen, false);
    ws.run(&["check", "main.apsis", "--lock"], true);
    let original = fs::read(ws.0.join("apsis.lock")).unwrap();
    assert!(ws.run(&frozen, true).contains("\"cache_hits\":1"));
    ws.write("data.txt", "two");
    assert!(ws.run(&frozen, false).contains("drift"));
    ws.write("data.txt", "one");
    ws.write("helper.apsis", &format!("{helper}\n"));
    assert!(ws.run(&frozen, false).contains("drift"));
    assert_eq!(fs::read(ws.0.join("apsis.lock")).unwrap(), original);
}

#[test]
fn verification_is_independent_of_cached_results() {
    let ws = Workspace::new("records");
    let name = "main.apsis";
    let valid = "fn main() -> i64 { return 1 }";
    ws.write(name, valid);
    let mut lock = Lockfile::new();
    lock.record(name, valid, 0, 2, 0);
    ws.write("apsis.lock", &lock.serialize());
    assert!(ws
        .run(&["check", name, "--frozen", "--json"], false)
        .contains("drift"));
    let invalid = "fn main() -> i64 { return ?goal }";
    ws.write(name, invalid);
    lock.record(name, invalid, 0, 1, 0);
    ws.write("apsis.lock", &lock.serialize());
    for flag in ["--lock", "--frozen"] {
        assert!(ws
            .run(&["check", name, flag, "--json"], false)
            .contains("\"failed_files\":1"));
        ws.run(&["check", "-e", valid, flag], false);
    }
    let text = lock.serialize();
    let duplicate = format!("{text}{}\n", text.lines().last().unwrap());
    assert!(!Lockfile::parse(&duplicate).is_authentic());
    assert!(!Lockfile::parse(&format!("invalid\n{text}")).is_authentic());
}

#[test]
fn lock_write_errors_are_reported() {
    let ws = Workspace::new("lock-output");
    ws.write("main.apsis", "fn main() -> i64 { return 1 }");
    fs::create_dir(ws.0.join("apsis.lock")).unwrap();
    assert!(ws
        .run(&["check", "main.apsis", "--lock", "--json"], false)
        .contains("\"ok\":false"));
}

#[test]
fn mcp_repairs_require_explicit_permission_and_a_workspace_file() {
    use std::io::Write;
    use std::process::Stdio;

    let ws = Workspace::new("repair");
    let src =
        "@synthesize\nfn pct(x: i64) -> i64 ensures |r| r >= 0 && r <= 100 {\n    return x\n}\n";
    ws.write("test.apsis", src);
    ws.write("other.txt", src);
    let call = |flags: &[&str], args: &str| {
        let mut child = Command::new(env!("CARGO_BIN_EXE_apsis"))
            .current_dir(&ws.0)
            .arg("mcp")
            .args(flags)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        writeln!(child.stdin.take().unwrap(), r#"{{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{{"name":"apsis_repair","arguments":{args}}}}}"#).unwrap();
        let output = child.wait_with_output().unwrap();
        assert!(output.status.success());
        String::from_utf8(output.stdout).unwrap()
    };
    let apply = r#"{"apply":true,"path":"test.apsis"}"#;
    let enabled = &["--allow-repair"];
    assert!(call(&[], apply).contains("\"isError\":true"));
    assert!(call(enabled, r#"{"apply":true,"path":"other.txt"}"#).contains("\"isError\":true"));
    assert!(call(
        enabled,
        r#"{"apply":true,"path":"test.apsis","source":"inline"}"#
    )
    .contains("\"isError\":true"));
    assert_eq!(fs::read_to_string(ws.0.join("test.apsis")).unwrap(), src);
    assert!(call(enabled, apply).contains("\"isError\":false"));
    let patched = fs::read_to_string(ws.0.join("test.apsis")).unwrap();
    assert_ne!(patched, src);
    apsis_core::check_source(&patched).unwrap();
}

#[test]
fn checking_rejects_missing_inputs_and_unresolved_names() {
    let ws = Workspace::new("inputs");
    ws.write("ok.apsis", "fn main() -> i64 { return 1 }");
    assert!(ws
        .run(&["check", "ok.apsis", "missing.apsis", "--json"], false)
        .contains("missing.apsis"));
    ws.write("bad.apsis", "fn main() -> i64 { return missing_value }");
    assert!(ws
        .run(&["check", "bad.apsis", "--json"], false)
        .contains("E0216"));
}

#[cfg(unix)]
#[test]
fn audit_handles_quoted_filenames_and_directory_links() {
    let ws = Workspace::new("audit");
    ws.write("a\"b.apsis", "fn main() -> i64 { return 42 }");
    std::os::unix::fs::symlink(".", ws.0.join("linked")).unwrap();
    let result = ws.run(&["audit", ".", "--json"], true);
    assert!(result.contains(r#"a\"b.apsis"#));
    assert!(result.contains("\"files\": 1"));
}

#[test]
fn standalone_cpu_builds_and_runs_use_the_selected_target() {
    let ws = Workspace::new("standalone-cpu");
    let src = "fn main() -> i64 { return 42 }";
    ws.write("main.apsis", src);
    for (name, file) in [
        ("windows-arm64", "main.exe"),
        ("freestanding-x86_64", "main.bin"),
    ] {
        ws.run(
            &["build", "main.apsis", "--target", name, "--prove-codegen"],
            true,
        );
        assert!(ws.0.join(file).is_file());
        let run = ws.run(&["run", "main.apsis", "--target", name], true);
        assert!(run.contains(name) && run.contains("42"), "{run}");
        let json = ws.run(&["run", "-e", src, "--target", name, "--json"], true);
        assert!(
            json.contains(name) && json.contains("\"result\":\"42\""),
            "{json}"
        );
        let io = "fn main() -> i64 with !IO { print_i64(7)\n return 42 }";
        let err = ws.run(&["run", "-e", io, "--target", name, "--json"], false);
        assert!(err.contains("print_i64"), "{err}");
    }
    #[cfg(all(target_os = "windows", target_arch = "aarch64"))]
    assert_eq!(
        Command::new(ws.0.join("main.exe")).status().unwrap().code(),
        Some(42)
    );
}

#[test]
fn package_tests_include_integration_files_once_and_skip_dependency_tests() {
    let ws = Workspace::new("package-tests");
    for dir in ["src", "tests/nested", "vendor/src", ".apsis/deps"] {
        fs::create_dir_all(ws.0.join(dir)).unwrap();
    }
    ws.write(
        "apsis.toml",
        r#"
        [package]
        name = "counter"
        entry = "app.apsis"
        [dependencies]
        helper = { path = "vendor" }
    "#,
    );
    ws.write(
        "vendor/src/lib.apsis",
        "fn step() -> i64 { return 1 }\n@test fn unrelated() -> bool { return false }",
    );
    ws.write(".apsis/deps/bad.apsis", "invalid cached source");
    ws.write(
        "src/lib.apsis",
        r#"
        import helper
        fn increment(x: i64) -> i64 { return x + step() }
        fn call_original() -> bool { return same_name() }
        @test fn same_name() -> bool { return increment(0) == 1 }
    "#,
    );
    ws.write("app.apsis", "@test fn entry_test() -> bool { return true }");
    ws.write(
        "tests/nested/consumer.apsis",
        r#"
        import counter
        import std.testing.{assert_eq_i64}
        @test fn same_name() { assert(call_original())
            assert_eq_i64(increment(2), 3) }
    "#,
    );
    for args in [
        &["test", "--json"][..],
        &["test", "apsis.toml", "--json"],
        &["test", ".", "src", "./tests", "app.apsis", "--json"],
    ] {
        let out = ws.run(args, true);
        assert!(out.contains(r#""passed":3"#), "{out}");
        assert_eq!(out.matches("same_name").count(), 2);
        assert!(!out.contains("unrelated"));
    }
    let out = ws.run(&["test", "tests", "--filter", "same", "--json"], true);
    assert!(out.contains(r#""passed":1"#), "{out}");
    let out = ws.run(&["test", "--filter", "missing", "--json"], false);
    assert!(out.contains("no tests matched"), "{out}");
}

#[test]
fn embedded_tests_run_without_a_checkout_and_deduplicate_selections() {
    let ws = Workspace::new("stdlib-tests");
    let out = ws.run(&["test", "std", "std.testing", "--json"], true);
    let count: usize = apsis_ir::stdlib_tests::SUITES
        .iter()
        .map(|(_, src)| {
            apsis_core::parse_source(src)
                .unwrap()
                .items
                .iter()
                .filter(|item| {
                    matches!(item, apsis_core::ast::Item::FnDecl(f)
                    if f.attrs.iter().any(|attr| attr.name == "test"))
                })
                .count()
        })
        .sum();
    assert!(
        out.contains(&format!(r#""passed":{count},"failed":0"#)),
        "{out}"
    );
    let one = ws.run(
        &[
            "test",
            "std.math",
            "std.math",
            "--filter",
            "floor_div_i64",
            "--json",
        ],
        true,
    );
    assert!(
        one.contains(r#""passed":1"#) && one.contains("test_floor_div_i64"),
        "{one}"
    );
    assert!(ws
        .run(&["test", "std.unknown", "--json"], false)
        .contains("unknown standard library"));
}

#[test]
fn unit_tests_execute_dynamic_assertions_and_keep_running_after_failures() {
    let ws = Workspace::new("runtime-assert");
    let src = r#"
        import std.testing
        fn is_even_test(x: i64) -> bool { return x % 2 == 0 }
        @test fn dynamic() { assert(is_even_test(3)) }
        @test fn unequal() { assert_eq_i64(1, 2) }
        @test fn identical() { assert_ne_i64(2, 2) }
        @test fn outside() { assert_in_range_i64(-1, 0, 5) }
        @test fn strings() { assert_eq_str("A", "a") }
        @test fn tolerance() { assert_near_f64(1.0, 1.5, 0.125) }
        @test fn negative() { assert_false(true) }
        @test fn simple() { assert_true(false) }
        @test fn explicit() -> bool { return false }
        @test fn invalid_argument(x: i64) { assert_eq_i64(x, 0) }
        @test fn good() { assert(is_even_test(2)) }
    "#;
    ws.write("sample.apsis", src);
    for args in [
        &["test", "-e", src, "--json"][..],
        &["test", "sample.apsis", "--json"],
    ] {
        let out = ws.run(args, false);
        assert!(out.contains(r#""passed":1,"failed":10"#), "{out}");
        assert!(out.contains("assertion failed in dynamic at 4:"), "{out}");
        assert!(out.contains("actual=1, expected=2"), "{out}");
        assert!(out.contains("returned false") && out.contains("no parameters"));
    }
    let out = ws.run(
        &["test", "sample.apsis", "--filter", "good", "--json"],
        true,
    );
    assert!(out.contains(r#""passed":1,"failed":0"#));
}

#[test]
fn imported_test_helpers_stay_callable_without_automatic_execution() {
    let ws = Workspace::new("imported-test");
    ws.write("runtime.apsis", "@test fn diagnostic() -> i64 { return 7 }");
    ws.write(
        "main.apsis",
        "import runtime\n@test fn probe() -> bool { return diagnostic() == 7 }",
    );
    let out = ws.run(&["test", "main.apsis", "--json"], true);
    assert!(
        out.contains(r#""passed":1"#) && !out.contains(r#""name":"diagnostic""#),
        "{out}"
    );
}

#[test]
fn cobol_copybook_import_and_settlement_lift_match_the_runnable_example() {
    let w = Workspace::new("cobol-lift");
    w.write(
        "PAYMENT.CPY",
        include_str!("../../../examples/cobol/payment.cpy"),
    );
    let bindings = w.run(&["bindgen", "PAYMENT.CPY"], true);
    assert!(bindings.contains("account_id: str") && bindings.contains("AMOUNT-CHF at byte 15"));
    assert!(bindings.contains("25 source bytes"));
    apsis_core::check_source(&bindings).unwrap();

    w.write(
        "settle.cbl",
        include_str!("../../../examples/cobol/settle.cbl"),
    );
    w.run(
        &[
            "lift",
            "settle.cbl",
            "--result",
            "closing-chf",
            "--verify",
            "-o",
            "settle.apsis",
        ],
        true,
    );
    let code = fs::read_to_string(w.0.join("settle.apsis")).unwrap();
    assert!(include_str!("../../../examples/86_cobol_settlement.apsis").starts_with(&code));
    w.write(
        "main.apsis",
        "import settle.{settle_chf}\nfn main() -> i64 { return settle_chf(50000, 12500, 50) }",
    );
    let out = w.run(&["run", "main.apsis", "--target", "all"], true);
    assert!(out.contains("37450"), "{out}");
}

#[test]
fn cobol_decimal_alignment_truncation_and_status_are_executable() {
    let w = Workspace::new("cobol-decimal");
    w.write(
        "value.cob",
        r#"identification division.
program-id. compute-value.
data division.
working-storage section.
77 amount-a pic s9(4)v9(2) value -12.34.
01 scaled-b pic 9(3) value 2.
01 total-c pic s9(6)v99.
procedure division.
    compute total-c = (amount-a + 0.01) * scaled-b
    if total-c <= -24.5 then
        add 0.019 to total-c
    else
        move zero to total-c
    end-if
    move 7 to return-code
    stop run."#,
    );
    for (field, expected) in [("total-c", "-2464"), ("return-code", "7")] {
        w.run(
            &[
                "lift",
                "value.cob",
                "--result",
                field,
                "--verify",
                "-o",
                "converted.apsis",
            ],
            true,
        );
        let out = w.run(&["run", "converted.apsis", "--target", "all"], true);
        assert!(out.contains(&format!("-> {expected} ")), "{out}");
    }
}

#[test]
fn cobol_rejects_unsupported_source_before_writing() {
    let w = Workspace::new("cobol-reject");
    w.write("keep.apsis", "unchanged");
    for statement in [
        "display 1",
        "perform missing",
        "compute return-code = 1 / 2",
        "move 1 to return-code rounded",
    ] {
        w.write(
            "bad.cob",
            &format!("id division. program-id. bad. procedure division. {statement}."),
        );
        w.run(&["lift", "bad.cob", "-o", "keep.apsis"], false);
    }
    assert_eq!(
        fs::read_to_string(w.0.join("keep.apsis")).unwrap(),
        "unchanged"
    );
    w.write("bad.cpy", "01 R. 05 BAD PIC 9(20).");
    w.run(&["bindgen", "bad.cpy", "-o", "keep.apsis"], false);
    assert_eq!(
        fs::read_to_string(w.0.join("keep.apsis")).unwrap(),
        "unchanged"
    );
}

#[test]
fn qemu_virt_board_is_opt_in_and_rejects_invalid_entries() {
    let w = Workspace::new("qemu-board");
    w.write(
        "model.apsis",
        include_str!("../../../examples/85_boot_inference.apsis"),
    );
    w.run(
        &[
            "build",
            "model.apsis",
            "--board",
            "qemu-virt",
            "--require-proof",
            "-o",
            "firmware.bin",
        ],
        true,
    );
    let image = fs::read(w.0.join("firmware.bin")).unwrap();
    assert_eq!(image[..4], 0xf140_22f3u32.to_le_bytes());
    assert!(!image
        .chunks_exact(4)
        .any(|word| word == 0x73u32.to_le_bytes()));
    w.run(
        &[
            "build",
            "model.apsis",
            "--target",
            "freestanding-riscv64",
            "--board",
            "qemu-virt",
            "-o",
            "explicit.bin",
        ],
        true,
    );
    assert_eq!(image, fs::read(w.0.join("explicit.bin")).unwrap());
    w.run(
        &[
            "build",
            "model.apsis",
            "--target",
            "freestanding-riscv64",
            "-o",
            "raw.bin",
        ],
        true,
    );
    let raw = fs::read(w.0.join("raw.bin")).unwrap();
    assert!(image.ends_with(&raw[8..]));
    assert_eq!(raw[4..8], 0x0010_0073u32.to_le_bytes());
    w.run(
        &[
            "build",
            "model.apsis",
            "--board",
            "qemu-virt",
            "--target",
            "linux-riscv64",
        ],
        false,
    );
    w.run(&["build", "model.apsis", "--board", "unknown"], false);
    w.run(
        &[
            "build",
            "model.apsis",
            "--board",
            "qemu-virt",
            "--prove-codegen",
        ],
        false,
    );
    for src in [
        "fn main(x: i64) -> i64 { return x }",
        "fn main() -> f64 { return 1.0 }",
        "fn main() -> i64 with !IO { print_i64(42)\n return 0 }",
        "fn other() -> i64 { return 1 }",
    ] {
        w.write("bad.apsis", src);
        w.run(
            &[
                "build",
                "bad.apsis",
                "--board",
                "qemu-virt",
                "-o",
                "bad.bin",
            ],
            false,
        );
        assert!(!w.0.join("bad.bin").exists());
    }
}
