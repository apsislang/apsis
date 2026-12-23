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
