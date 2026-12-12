//! Zero-dependency WebAssembly & C-ABI bridge for the Apsis compiler, SMT verifier, and VM.
//!
//! Compile for browsers with:
//! `cargo build -p apsis-wasm --target wasm32-unknown-unknown --release`

use std::alloc::{alloc, dealloc, Layout};
use apsis_core::check_source;
use apsis_ir::{lower_module, Timeline, Val, Vm};

/// Check, SMT-verify, lower to `ApsisIR`, optimize, and execute `main()` on the Apsis VM.
/// Returns a compact JSON string with diagnostics, summary counts, stdout lines, and return value.
pub fn check_and_run_json(source: &str) -> String {
    match check_source(source) {
        Ok((ast, summary)) => {
            let ir = lower_module(&ast);
            let mut vm = Vm::new(&ir, Timeline::new_live());
            let has_main = ir.functions.iter().any(|f| f.name == "main");
            let (ret_str, run_err) = if has_main {
                match vm.call_fn("main", Vec::new()) {
                    Ok((val, _)) => (format_val(&val), None),
                    Err(e) => (String::new(), Some(e)),
                }
            } else {
                ("(no main)".to_string(), None)
            };
            let stdout_joined = vm.timeline.stdout_log.join("\n");
            format!(
                "{{\"ok\":{},\"types\":{},\"functions\":{},\"contracts\":{},\"units\":{},\"spaces\":{},\"result\":\"{}\",\"stdout\":\"{}\",\"error\":\"{}\"}}",
                run_err.is_none(),
                summary.types,
                summary.functions,
                summary.contracts_verified,
                summary.units,
                summary.spaces,
                escape_json(&ret_str),
                escape_json(&stdout_joined),
                escape_json(run_err.as_deref().unwrap_or("")),
            )
        }
        Err(diags) => {
            let rendered: Vec<String> = diags
                .iter()
                .map(|d| format!("[{}] line {}: {}", d.kind, d.span.line, d.message))
                .collect();
            format!(
                "{{\"ok\":false,\"types\":0,\"functions\":0,\"contracts\":0,\"units\":0,\"spaces\":0,\"result\":\"\",\"stdout\":\"\",\"error\":\"{}\"}}",
                escape_json(&rendered.join("\n"))
            )
        }
    }
}

fn format_val(v: &Val) -> String {
    match v {
        Val::Int(n) => n.to_string(),
        Val::Float(f) => format!("{f:.6}"),
        Val::Bool(b) => b.to_string(),
        Val::Str(s) => s.clone(),
        Val::Void => "void".to_string(),
        other => format!("{other:?}"),
    }
}

fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

/// Allocate `len` bytes in linear memory for JS host string passing.
#[no_mangle]
pub extern "C" fn apsis_alloc(len: usize) -> *mut u8 {
    let Ok(layout) = Layout::from_size_align(len.max(1), 1) else {
        return std::ptr::null_mut();
    };
    unsafe { alloc(layout) }
}

/// Free a buffer previously allocated by `apsis_alloc`.
///
/// # Safety
/// `ptr` must have been allocated by `apsis_alloc(len)`.
#[no_mangle]
pub unsafe extern "C" fn apsis_free(ptr: *mut u8, len: usize) {
    if !ptr.is_null() {
        if let Ok(layout) = Layout::from_size_align(len.max(1), 1) {
            unsafe { dealloc(ptr, layout) };
        }
    }
}

/// Compile, SMT-verify, and run UTF-8 Apsis source in linear memory.
/// Returns a packed `u64`: `(out_ptr << 32) | out_len` pointing to UTF-8 JSON.
///
/// # Safety
/// `ptr..ptr+len` must be valid UTF-8 bytes in WASM linear memory.
#[no_mangle]
pub unsafe extern "C" fn apsis_check_and_run(ptr: *const u8, len: usize) -> u64 {
    let slice = unsafe { std::slice::from_raw_parts(ptr, len) };
    let src = std::str::from_utf8(slice).unwrap_or("");
    let json = check_and_run_json(src);
    let bytes = json.as_bytes();
    let out = apsis_alloc(bytes.len());
    if !out.is_null() {
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), out, bytes.len()) };
    }
    ((out as u64) << 32) | (bytes.len() as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_const_fn_and_contracts_through_wasm_bridge() {
        let src = r#"
            const fn sq(x: i64) -> i64 { return x * x }
            fn main() -> i64 { return comptime { sq(9) } }
        "#;
        let out = check_and_run_json(src);
        assert!(out.contains("\"ok\":true"), "got {out}");
        assert!(out.contains("\"result\":\"81\""), "got {out}");
    }

    #[test]
    fn reports_smt_precondition_error_as_json() {
        let src = r#"
            fn thrust(p: i64) -> i64 requires p >= 0 { return p }
            fn main() -> i64 { return thrust(-1) }
        "#;
        let out = check_and_run_json(src);
        assert!(out.contains("\"ok\":false"), "got {out}");
        assert!(out.contains("E0507"), "got {out}");
    }
}
