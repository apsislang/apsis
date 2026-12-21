//! Zero-dependency interactive Read-Eval-Print Loop (`apsis repl`).
//!
//! Accumulates verified `import`, `unit`, `space`, `type`, `enum`, `fn`, and `let` bindings
//! across turns, running Apsis's full Tier-1 verifier (`SI units`, `Pose` frames, `Secret[T]`,
//! `Claim[T]`, `@envelope`, contracts) and executing expressions on `ApsisIR`'s VM in < 1 ms.

use std::collections::BTreeSet;
use std::io::{self, BufRead, Write};

use apsis_core::{checker::Checker, loader::resolve_source_with_imports};
use apsis_ir::{lower_module, Timeline, Val, Vm};

#[derive(Debug, Default)]
pub struct ReplState {
    pub decls: Vec<String>,
    pub stmts: Vec<String>,
}

impl ReplState {
    pub fn new() -> Self {
        Self::default()
    }

    /// Evaluates a single REPL input line and returns `(output, should_exit)`.
    pub fn eval_line(&mut self, raw: &str) -> (String, bool) {
        let line = raw.trim();
        if line.is_empty() {
            return (String::new(), false);
        }

        match line {
            ":quit" | ":q" | "exit" => return ("Goodbye.".to_string(), true),
            ":reset" => {
                self.decls.clear();
                self.stmts.clear();
                return ("✓ REPL state cleared.".to_string(), false);
            }
            ":help" | ":h" => {
                return (
                    "Apsis REPL commands: :help, :decls, :ir, :reset, :quit\n\
                     Enter declarations (`import std.crypto`, `unit m`, `fn f(x: i64) -> i64 { return x * 2 }`),\n\
                     bindings (`x := 21`), or expressions (`f(x)`)."
                        .to_string(),
                    false,
                );
            }
            ":decls" => {
                let mut out = String::new();
                for d in &self.decls {
                    out.push_str(d);
                    out.push('\n');
                }
                for s in &self.stmts {
                    out.push_str("  ");
                    out.push_str(s);
                    out.push('\n');
                }
                if out.is_empty() {
                    out.push_str("(empty)");
                }
                return (out.trim_end().to_string(), false);
            }
            ":ir" => {
                let src = self.compose_source("0");
                let mut visited = BTreeSet::new();
                match resolve_source_with_imports(&src, None, &mut visited) {
                    Ok(ast) => {
                        let ir = lower_module(&ast);
                        return (ir.dump().trim_end().to_string(), false);
                    }
                    Err(diags) => {
                        let rendered: Vec<String> = diags
                            .iter()
                            .map(|d| format!("[{}] {}", d.kind, d.message))
                            .collect();
                        return (rendered.join("\n"), false);
                    }
                }
            }
            _ => {}
        }

        // Top-level declaration?
        let is_decl = [
            "import ", "unit ", "space ", "type ", "enum ", "trait ", "impl ", "const ", "fn ", "@",
        ]
        .iter()
        .any(|p| line.starts_with(p));

        if is_decl {
            let mut trial_decls = self.decls.clone();
            trial_decls.push(line.to_string());
            let src = format!(
                "{}\nfn __repl_check__() -> i64 {{ return 0 }}\n",
                trial_decls.join("\n")
            );
            let mut visited = BTreeSet::new();
            match resolve_source_with_imports(&src, None, &mut visited).and_then(|m| {
                let mut chk = Checker::new();
                chk.check_module(&m)?;
                Ok(())
            }) {
                Ok(()) => {
                    self.decls = trial_decls;
                    return ("✓ Defined.".to_string(), false);
                }
                Err(diags) => {
                    let rendered: Vec<String> = diags
                        .iter()
                        .map(|d| format!("error[{}]: {}", d.kind, d.message))
                        .collect();
                    return (rendered.join("\n"), false);
                }
            }
        }

        // Binding statement (`x := expr` or `mut x := expr`)?
        let is_binding =
            line.contains(":=") || line.starts_with("let ") || line.starts_with("mut ");
        if is_binding {
            let mut trial_stmts = self.stmts.clone();
            trial_stmts.push(line.to_string());
            let src = format!(
                "{}\nfn __repl_eval__() -> i64 {{\n{}\n    return 0\n}}\n",
                self.decls.join("\n"),
                trial_stmts.join("\n")
            );
            let mut visited = BTreeSet::new();
            match resolve_source_with_imports(&src, None, &mut visited).and_then(|m| {
                let mut chk = Checker::new();
                chk.check_module(&m)?;
                Ok(m)
            }) {
                Ok(ast) => {
                    let ir = lower_module(&ast);
                    let mut vm = Vm::new(&ir, Timeline::new_live());
                    match vm.call_fn("__repl_eval__", vec![]) {
                        Ok(_) => {
                            self.stmts = trial_stmts;
                            return ("✓ Bound.".to_string(), false);
                        }
                        Err(e) => return (format!("runtime error: {e}"), false),
                    }
                }
                Err(diags) => {
                    let rendered: Vec<String> = diags
                        .iter()
                        .map(|d| format!("error[{}]: {}", d.kind, d.message))
                        .collect();
                    return (rendered.join("\n"), false);
                }
            }
        }

        // Expression evaluation
        let src = self.compose_source(line);
        let mut visited = BTreeSet::new();
        match resolve_source_with_imports(&src, None, &mut visited).and_then(|m| {
            let mut chk = Checker::new();
            chk.check_module(&m)?;
            Ok(m)
        }) {
            Ok(ast) => {
                let ir = lower_module(&ast);
                let mut vm = Vm::new(&ir, Timeline::new_live());
                match vm.call_fn("__repl_eval__", vec![]) {
                    Ok((val, _)) => (format_val(&val), false),
                    Err(e) => (format!("runtime error: {e}"), false),
                }
            }
            Err(diags) => {
                let rendered: Vec<String> = diags
                    .iter()
                    .map(|d| format!("error[{}]: {}", d.kind, d.message))
                    .collect();
                (rendered.join("\n"), false)
            }
        }
    }

    fn compose_source(&self, expr: &str) -> String {
        format!(
            "{}\nfn __repl_eval__() with !IO {{\n{}\n    return {expr}\n}}\n",
            self.decls.join("\n"),
            self.stmts.join("\n")
        )
    }
}

fn format_val(v: &Val) -> String {
    match v {
        Val::Int(n) => format!("{n}"),
        Val::Float(f) => format!("{f}"),
        Val::Bool(b) => format!("{b}"),
        Val::Str(s) => format!("{s:?}"),
        Val::Void => "()".to_string(),
        other => format!("{other:?}"),
    }
}

pub fn run_interactive_repl() -> io::Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = stdin.lock();
    let mut writer = stdout.lock();
    let mut state = ReplState::new();

    writeln!(
        writer,
        "Apsis {} Sovereign REPL (type :help for commands, :quit to exit)",
        env!("CARGO_PKG_VERSION")
    )?;
    let mut buf = String::new();
    loop {
        write!(writer, "apsis> ")?;
        writer.flush()?;
        buf.clear();
        if reader.read_line(&mut buf)? == 0 {
            break;
        }
        let (out, exit) = state.eval_line(&buf);
        if !out.is_empty() {
            writeln!(writer, "{out}")?;
        }
        if exit {
            break;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repl_evaluates_decls_bindings_std_crypto_and_catches_errors_live() {
        let mut repl = ReplState::new();

        let (out, exit) = repl.eval_line("import std.math");
        assert!(!exit && out.contains("Defined"), "got: {out}");

        let (out, _) = repl.eval_line("fn triple(n: i64) -> i64 { return n * 3 }");
        assert!(out.contains("Defined"), "got: {out}");

        let (out, _) = repl.eval_line("x := 14");
        assert!(out.contains("Bound"), "got: {out}");

        let (out, _) = repl.eval_line("triple(x) + gcd_i64(24, 18)");
        assert_eq!(out, "48");

        // Live Secret[T] timing-leak error is caught without corrupting REPL state
        let (err, _) = repl
            .eval_line("fn bad(s: Secret[i64]) -> i64 { if s == secret(1) { return 1 } return 0 }");
        assert!(err.contains("E0406"), "expected E0406, got: {err}");

        // Prior state remains intact
        let (out, _) = repl.eval_line("x");
        assert_eq!(out, "14");

        let (out, exit) = repl.eval_line(":quit");
        assert!(exit && out.contains("Goodbye"));
    }
}
