//! Shared test discovery and execution for the CLI and the MCP server.
use apsis_ir::stdlib_tests::SUITES;

use crate::{collect_apsis_files, mcp::json_esc, parallel_map};
use apsis_core::{check_file, check_source, loader::find_workspace_manifest};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

enum Input {
    File(PathBuf),
    Source(String, String),
}

impl Input {
    fn label(&self) -> String {
        match self {
            Self::File(path) => path.display().to_string(),
            Self::Source(label, _) => label.clone(),
        }
    }
}

fn discover(paths: &[String]) -> Result<Vec<Input>, String> {
    let mut inputs = Vec::new();
    let mut seen_files = BTreeSet::new();
    let mut seen_std = BTreeSet::new();
    for target in paths {
        let path = Path::new(target);
        let all =
            matches!(target.as_str(), "--std" | "std.*") || (target == "std" && !path.exists());
        if all || (target.starts_with("std.") && !path.exists()) {
            let mut found = false;
            for &(name, source) in SUITES {
                if all || target == name {
                    found = true;
                    if seen_std.insert(name) {
                        inputs.push(Input::Source(name.into(), source.into()));
                    }
                }
            }
            if !found {
                return Err(format!("unknown standard library module `{target}`"));
            }
            continue;
        }

        let root = if path.file_name().is_some_and(|s| s == "apsis.toml") {
            path.parent().unwrap_or(Path::new("."))
        } else {
            path
        };
        let mut files = Vec::new();
        if root.join("apsis.toml").is_file() {
            let (_, manifest) = find_workspace_manifest(root)
                .ok_or_else(|| format!("cannot read manifest in `{}`", root.display()))?;
            let src = root.join("src");
            let tests = root.join("tests");
            // Include custom entry points even when they live outside src/.
            for dir in [&src, &tests] {
                if dir.is_dir() {
                    collect_apsis_files(dir, &mut files)
                        .map_err(|e| format!("cannot read `{}`: {e}", dir.display()))?;
                }
            }
            if manifest.entry.is_file() || files.is_empty() {
                files.push(manifest.entry);
            }
        } else {
            collect_apsis_files(path, &mut files)
                .map_err(|e| format!("cannot read `{target}`: {e}"))?;
        }
        for file in files {
            let key = file
                .canonicalize()
                .map_err(|e| format!("cannot read `{}`: {e}", file.display()))?;
            if seen_files.insert(key) {
                inputs.push(Input::File(file));
            }
        }
    }
    Ok(inputs)
}

type Results = Vec<(String, Result<(), String>)>;

fn execute(
    input: &Input,
    filter: Option<&str>,
) -> Result<Results, Vec<apsis_core::diag::Diagnostic>> {
    let ast = match input {
        Input::File(file) => check_file(file)?.1,
        Input::Source(_, source) => check_source(source)?.0,
    };
    Ok(apsis_ir::run_tests(&ast, filter))
}

fn error(message: &str, json: bool) -> (bool, String) {
    if json {
        (
            false,
            format!("{{\"ok\":false,\"error\":\"{}\"}}", json_esc(message)),
        )
    } else {
        (false, format!("error: {message}"))
    }
}

fn run(inputs: &[Input], filter: Option<&str>, json: bool) -> (bool, String) {
    let start = Instant::now();
    let outcomes = parallel_map(inputs, |input| execute(input, filter));
    let (mut passed, mut failed) = (0, 0);
    let mut tests = Vec::new();
    let mut diagnostics = Vec::new();
    for (input, outcome) in inputs.iter().zip(outcomes) {
        let file = input.label();
        let results = match outcome {
            Ok(results) => results,
            Err(diags) => {
                failed += 1;
                if json {
                    diagnostics.extend(diags.iter().map(|d| d.to_json(Some(&file))));
                } else {
                    let source = match input {
                        Input::File(path) => std::fs::read_to_string(path).unwrap_or_default(),
                        Input::Source(_, source) => source.clone(),
                    };
                    diagnostics.extend(diags.iter().map(|d| d.render(&file, &source)));
                }
                continue;
            }
        };
        for (name, result) in results {
            let ok = result.is_ok();
            if ok {
                passed += 1;
            } else {
                failed += 1;
            }
            tests.push(if json {
                let reason = result
                    .err()
                    .map(|e| format!(",\"error\":\"{}\"", json_esc(&e)))
                    .unwrap_or_default();
                format!(
                    "{{\"file\":\"{}\",\"name\":\"{}\",\"ok\":{ok}{reason}}}",
                    json_esc(&file),
                    json_esc(&name)
                )
            } else {
                match result {
                    Ok(()) => format!("  ✓ {file}::{name}"),
                    Err(e) => format!("  ✗ {file}::{name} ({e})"),
                }
            });
        }
    }
    if let Some(pattern) = filter {
        if tests.is_empty() && diagnostics.is_empty() {
            return error(&format!("no tests matched `{pattern}`"), json);
        }
    }
    let ms = start.elapsed().as_secs_f64() * 1000.0;
    let ok = failed == 0;
    let output = if json {
        let single = if inputs.len() == 1 {
            format!(",\"file\":\"{}\"", json_esc(&inputs[0].label()))
        } else {
            String::new()
        };
        format!("{{\"ok\":{ok}{single},\"passed\":{passed},\"failed\":{failed},\"tests\":[{}],\"diagnostics\":[{}],\"elapsed_ms\":{ms:.2}}}", tests.join(","), diagnostics.join(","))
    } else {
        tests.extend(diagnostics);
        tests.push(if ok {
            format!("\nTest suite passed: {passed} `@test` function(s) verified & executed in {ms:.2} ms.")
        } else {
            format!("\nTest suite failed: {failed} failed, {passed} passed.")
        });
        tests.join("\n")
    };
    (ok, output)
}

pub fn run_paths(paths: &[String], filter: Option<&str>, json: bool) -> (bool, String) {
    match discover(paths) {
        Ok(inputs) => run(&inputs, filter, json),
        Err(message) => error(&message, json),
    }
}

pub fn run_inline(
    label: String,
    source: String,
    filter: Option<&str>,
    json: bool,
) -> (bool, String) {
    run(&[Input::Source(label, source)], filter, json)
}

fn run_args(args: &[String], json: bool) -> (bool, String) {
    let mut paths = Vec::new();
    let mut filter = None;
    let mut inline = None;
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--json" => {}
            "--filter" => {
                let Some(pattern) = iter.next() else {
                    return error("--filter needs a test name", json);
                };
                filter = Some(pattern.as_str());
            }
            "-e" | "--eval" | "--stdin" | "-" => {
                if inline.is_some() {
                    return error("expected a single source", json);
                }
                let mut source_args = vec![arg.clone()];
                if matches!(arg.as_str(), "-e" | "--eval") {
                    if let Some(src) = iter.next() {
                        source_args.push(src.clone());
                    }
                }
                inline = match crate::extract_inline_or_stdin(&source_args) {
                    Ok(value) => value,
                    Err(message) => return error(&message, json),
                };
            }
            _ => paths.push(arg.clone()),
        }
    }
    if let Some((label, src)) = inline {
        if !paths.is_empty() {
            return error("cannot combine inline source and test paths", json);
        }
        return run_inline(label, src, filter, json);
    }
    if paths.is_empty() {
        let root = std::env::current_dir()
            .ok()
            .and_then(|d| find_workspace_manifest(&d))
            .map(|(root, _)| root)
            .unwrap_or_else(|| PathBuf::from("examples"));
        paths.push(root.display().to_string());
    }
    run_paths(&paths, filter, json)
}

pub fn cmd_test(args: &[String]) -> ExitCode {
    let json = args.iter().any(|a| a == "--json");
    let (ok, output) = run_args(args, json);
    if json || ok {
        println!("{output}");
    } else {
        eprintln!("{output}");
    }
    if ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
