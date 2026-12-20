#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Span {
    pub start: usize,
    pub end: usize,
    pub line: usize,
    pub col: usize,
}

impl Span {
    pub fn new(start: usize, end: usize, line: usize, col: usize) -> Self {
        Self {
            start,
            end,
            line,
            col,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Diagnostic {
    pub kind: &'static str,
    pub message: String,
    pub span: Span,
    pub help: Option<String>,
    pub replacement: Option<String>,
}

impl Diagnostic {
    pub fn error(kind: &'static str, message: impl Into<String>, span: Span) -> Self {
        Self {
            kind,
            message: message.into(),
            span,
            help: None,
            replacement: None,
        }
    }

    pub fn with_help(mut self, help: impl Into<String>) -> Self {
        self.help = Some(help.into());
        self
    }

    pub fn with_replacement(mut self, replacement: impl Into<String>) -> Self {
        self.replacement = Some(replacement.into());
        self
    }

    /// Returns the explicit `help` string or an automatically inferred agent-actionable fix hint.
    pub fn effective_help(&self) -> Option<String> {
        if let Some(h) = &self.help {
            return Some(h.clone());
        }
        infer_agent_fix_hint(self.kind, &self.message)
    }

    pub fn render(&self, filename: &str, source: &str) -> String {
        let mut out = format!(
            "error[{}]: {}\n  --> {}:{}:{}\n",
            self.kind,
            self.message,
            filename,
            self.span.line.max(1),
            self.span.col.max(1)
        );
        if self.span.line >= 1 {
            if let Some(line_str) = source.lines().nth(self.span.line - 1) {
                let line_num = self.span.line;
                out.push_str(&format!("   |\n{:>2} | {}\n", line_num, line_str));
                let caret_pad = " ".repeat(self.span.col.saturating_sub(1));
                let width = self.span.end.saturating_sub(self.span.start).clamp(1, 32);
                out.push_str(&format!("   | {}{}\n", caret_pad, "^".repeat(width)));
            }
        }
        if let Some(help) = self.effective_help() {
            out.push_str(&format!("   = help: {help}\n"));
        }
        out
    }

    pub fn to_json(&self, filename: Option<&str>) -> String {
        let file_part = filename
            .map(|f| format!("\"file\":\"{}\",", json_escape(f)))
            .unwrap_or_default();
        let help_part = match self.effective_help() {
            Some(h) => format!("\"help\":\"{}\"", json_escape(&h)),
            None => "\"help\":null".to_string(),
        };
        let repl_part = match &self.replacement {
            Some(r) => format!("\"replacement\":\"{}\"", json_escape(r)),
            None => "\"replacement\":null".to_string(),
        };
        format!(
            "{{{file_part}\"code\":\"{}\",\"message\":\"{}\",\"line\":{},\"col\":{},\"start\":{},\"end\":{},{help_part},{repl_part}}}",
            json_escape(self.kind),
            json_escape(&self.message),
            self.span.line.max(1),
            self.span.col.max(1),
            self.span.start,
            self.span.end
        )
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn infer_agent_fix_hint(kind: &str, msg: &str) -> Option<String> {
    match kind {
        "E0101" | "E0204" => Some(
            "align SI unit dimensions (e.g. `10_m / 2_s` has type `i64[m / s]`) or import missing units from `std.units`".to_string(),
        ),
        "E0203" | "E0205" => Some(
            "compose 3D transforms so inner coordinate spaces cancel: `Pose[B -> C, m] * Pose[A -> B, m]` yields `Pose[A -> C, m]`".to_string(),
        ),
        "E0301" | "E0303" => Some(
            "linear (`~T`) and `take`-moved bindings are single-use; pass `inout x` to mutate in place without moving ownership".to_string(),
        ),
        "E0302" => Some(
            "every linear `~T` resource must be consumed on all paths (e.g. `take x`, `consume_linear(take x)`, `lamports_settle(take c)`, or `tx_commit(take tx)`)".to_string(),
        ),
        "E0304" => Some(
            "Mutable Value Semantics forbids overlapping `inout` projections in the same call; copy one value to a temporary or use distinct indices".to_string(),
        ),
        "E0305" => Some(
            "declare the variable with `mut` (e.g. `mut x := ...`) and pass `inout x` at mutating call sites".to_string(),
        ),
        "E0310" => Some(
            "cover all enum/`Result`/`Option` variants in `match` or add a `_ => ...` wildcard arm".to_string(),
        ),
        "E0314" => Some(
            "remove `with !...` effects from `const fn`, or drop `const` if runtime side effects are intended".to_string(),
        ),
        "E0401" if msg.contains("requires `with !") => {
            if let Some(rest) = msg.split("requires `").nth(1) {
                if let Some(cap) = rest.split('`').next() {
                    return Some(format!(
                        "add `{cap}` to the enclosing function signature (e.g. `fn foo(...) -> T {cap}`)"
                    ));
                }
            }
            Some("declare the required `with !Effect` capability on the enclosing function".to_string())
        }
        "E0402" | "E0403" if msg.contains("Untrusted") => Some(
            "sanitize tainted input first: `clean := raw.sanitize(|v| v >= lo && v <= hi, fallback)`".to_string(),
        ),
        "E0402" | "E0403" => Some(
            "gate probabilistic `Claim[T]` before effectful sinks: `safe := proposal.verify_or(|v| pred(v), fallback)`".to_string(),
        ),
        "E0406" => Some(
            "`Secret[T]` enforces constant-time execution (no secret branches, indexing, `/` `%`, or `!IO`); use branchless ops or explicit `.declassify()`".to_string(),
        ),
        "E0414" => Some(
            "increase `@envelope(max_stack: ...)` or reduce local array/spill pressure (`solana-sbpf` max 4096_B/frame, `ebpf` max 512_B total)".to_string(),
        ),
        "E0416" => Some(
            "reduce loop trip count or raise `@envelope(wcet: ...)` to fit the cycle-accurate worst-case execution budget".to_string(),
        ),
        "E0425" => Some(
            "pass a linear `~Grant` capability (`g := grant_issue(id)`) or annotate the caller with matching `@authorize(Role)`".to_string(),
        ),
        "E0431" => Some(
            "transition the linear typestate step-by-step through its state-machine functions before retiring via `consume_linear(take x)`".to_string(),
        ),
        "E0432" => Some(
            "`@total` functions must be pure (no `with !...`), non-recursive, and annotate every `while` loop with `decreases { ... }`".to_string(),
        ),
        "E0433" => Some(
            "replace floating-point types (`f64`/`f32`) with deterministic `Fixed[32, 16]`, `Fixed[64, 18]`, or `i64` for consensus/eBPF targets".to_string(),
        ),
        "E0501" => Some(
            "strengthen `requires { ... }`, clamp/guard the return value, or run `apsis repair <file.apsis> --apply` to synthesize a verified bound guard".to_string(),
        ),
        "E0503" | "E0507" => Some(
            "narrow the caller argument with `if x >= lo && x <= hi { ... }`, `clamp_i64(x, lo, hi)`, or a parameter refinement `x: i64 in lo..=hi`".to_string(),
        ),
        "E0508" => Some(
            "prove `0 <= idx && idx < len` via `Fin[N]`, bitmask `idx & (N - 1)`, `requires { idx < length xs.now }`, or an `if` guard".to_string(),
        ),
        "E0509" => Some(
            "prove the divisor is non-zero via `requires { d > 0 }`, refinement `d: i64 in 1..=MAX`, or `if d != 0 { ... }`".to_string(),
        ),
        "E0511" => Some(
            "bound operand ranges (`in lo..=hi`) or use explicit modular `+%`/`-%`/`*%` or saturating `+|`/`-|`/`*|` operators".to_string(),
        ),
        "E0512" => Some(
            "add a strictly decreasing non-negative loop variant, e.g. `while i < n invariant { 0 <= i && i <= n } decreases { n - i } { ... }`".to_string(),
        ),
        _ => None,
    }
}
