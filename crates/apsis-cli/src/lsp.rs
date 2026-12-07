//! Zero-dependency stdio JSON-RPC 2.0 Language Server Protocol (`apsis lsp`).
//!
//! Delivers sub-millisecond live diagnostics (`SI units`, `Pose` frames, `Claim[T]` gates,
//! `@envelope(wcet)`, and contract counterexamples) plus `hover` summaries to any LSP editor.

use std::collections::BTreeMap;
use std::io::{self, BufRead, Write};
use apsis_core::check_source;

pub fn run_stdio_lsp() -> io::Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = stdin.lock();
    let mut writer = stdout.lock();
    let mut docs: BTreeMap<String, String> = BTreeMap::new();

    while let Some(payload) = read_lsp_frame(&mut reader)? {
        if let Some(should_exit) = handle_lsp_message(&payload, &mut docs, &mut writer)? {
            if should_exit {
                break;
            }
        }
    }
    Ok(())
}

pub fn handle_lsp_message(
    msg: &str,
    docs: &mut BTreeMap<String, String>,
    out: &mut impl Write,
) -> io::Result<Option<bool>> {
    let method = extract_json_str(msg, "method").unwrap_or_default();
    let req_id = extract_json_raw_id(msg);

    match method.as_str() {
        "initialize" => {
            let id = req_id.unwrap_or_else(|| "1".to_string());
            let body = format!(
                "{{\"jsonrpc\":\"2.0\",\"id\":{id},\"result\":{{\"capabilities\":{{\"textDocumentSync\":1,\"hoverProvider\":true}},\"serverInfo\":{{\"name\":\"apsis-lsp\",\"version\":\"0.1.0\"}}}}}}"
            );
            write_lsp_frame(out, &body)?;
        }
        "shutdown" => {
            let id = req_id.unwrap_or_else(|| "null".to_string());
            let body = format!("{{\"jsonrpc\":\"2.0\",\"id\":{id},\"result\":null}}");
            write_lsp_frame(out, &body)?;
        }
        "exit" => return Ok(Some(true)),
        "textDocument/didOpen" | "textDocument/didChange" => {
            if let (Some(uri), Some(text)) = (extract_json_str(msg, "uri"), extract_json_str(msg, "text"))
            {
                docs.insert(uri.clone(), text.clone());
                let notif = build_diagnostics_notification(&uri, &text);
                write_lsp_frame(out, &notif)?;
            }
        }
        "textDocument/hover" => {
            let id = req_id.unwrap_or_else(|| "null".to_string());
            let uri = extract_json_str(msg, "uri").unwrap_or_default();
            let md = if let Some(src) = docs.get(&uri) {
                match check_source(src) {
                    Ok((_, s)) => format!(
                        "**Apsis Verified Module** — {} types, {} fns, {} SI units, {} spaces, {} contracts",
                        s.types, s.functions, s.units, s.spaces, s.contracts_verified
                    ),
                    Err(diags) => format!("**Apsis Diagnostics:** {} active issue(s)", diags.len()),
                }
            } else {
                "**Apsis Language Server** (`https://apsislang.org`)".to_string()
            };
            let body = format!(
                "{{\"jsonrpc\":\"2.0\",\"id\":{id},\"result\":{{\"contents\":{{\"kind\":\"markdown\",\"value\":\"{}\"}}}}}}",
                escape_json(&md)
            );
            write_lsp_frame(out, &body)?;
        }
        _ => {}
    }

    Ok(Some(false))
}

pub fn build_diagnostics_notification(uri: &str, text: &str) -> String {
    let diag_items = match check_source(text) {
        Ok(_) => String::new(),
        Err(diags) => diags
            .iter()
            .map(|d| {
                let line = d.span.line.saturating_sub(1);
                let col = d.span.col.saturating_sub(1);
                let end_col = col + d.span.end.saturating_sub(d.span.start).max(1);
                format!(
                    "{{\"range\":{{\"start\":{{\"line\":{line},\"character\":{col}}},\"end\":{{\"line\":{line},\"character\":{end_col}}}}},\"severity\":1,\"code\":\"{}\",\"source\":\"apsisc\",\"message\":\"{}\"}}",
                    escape_json(d.kind),
                    escape_json(&d.message)
                )
            })
            .collect::<Vec<_>>()
            .join(","),
    };

    format!(
        "{{\"jsonrpc\":\"2.0\",\"method\":\"textDocument/publishDiagnostics\",\"params\":{{\"uri\":\"{}\",\"diagnostics\":[{diag_items}]}}}}",
        escape_json(uri)
    )
}

fn read_lsp_frame(reader: &mut impl BufRead) -> io::Result<Option<String>> {
    let mut content_len: Option<usize> = None;
    let mut header_line = String::new();

    loop {
        header_line.clear();
        let n = reader.read_line(&mut header_line)?;
        if n == 0 {
            return Ok(None);
        }
        let trimmed = header_line.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some(rest) = trimmed.strip_prefix("Content-Length:") {
            content_len = rest.trim().parse::<usize>().ok();
        }
    }

    let Some(len) = content_len else {
        return Ok(None);
    };
    let mut buf = vec![0u8; len];
    reader.read_exact(&mut buf)?;
    Ok(String::from_utf8(buf).ok())
}

fn write_lsp_frame(out: &mut impl Write, body: &str) -> io::Result<()> {
    write!(out, "Content-Length: {}\r\n\r\n{}", body.len(), body)?;
    out.flush()
}

fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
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

fn extract_json_str(json: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\"");
    let mut search_from = 0;
    while let Some(rel) = json[search_from..].find(&pat) {
        let after_key = search_from + rel + pat.len();
        let rest = json[after_key..].trim_start();
        if let Some(after_colon) = rest.strip_prefix(':') {
            let val_part = after_colon.trim_start();
            if let Some(after_quote) = val_part.strip_prefix('"') {
                return parse_unescaped_json_string(after_quote);
            }
        }
        search_from = after_key;
    }
    None
}

fn parse_unescaped_json_string(s: &str) -> Option<String> {
    let mut out = String::new();
    let mut chars = s.chars();
    while let Some(ch) = chars.next() {
        match ch {
            '"' => return Some(out),
            '\\' => match chars.next()? {
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                other => out.push(other),
            },
            c => out.push(c),
        }
    }
    None
}

fn extract_json_raw_id(json: &str) -> Option<String> {
    let idx = json.find("\"id\"")?;
    let rest = json[idx + 4..].trim_start().strip_prefix(':')?.trim_start();
    let end = rest
        .find([',', '}', ' ', '\r', '\n'])
        .unwrap_or(rest.len());
    Some(rest[..end].to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lsp_publishes_diagnostics_on_did_open_frame_error() {
        let msg = r#"{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"file:///drone.apsis","text":"unit m\nspace A\nspace B\nspace C\nfn bad(t1: Pose[A -> B, m], t2: Pose[B -> C, m]) -> Pose[A -> C, m] {\n    return t1 * t2\n}\n"}}}"#;
        let mut docs = BTreeMap::new();
        let mut out = Vec::new();
        handle_lsp_message(msg, &mut docs, &mut out).unwrap();
        let resp = String::from_utf8(out).unwrap();
        assert!(resp.contains("publishDiagnostics") && resp.contains("E0205"), "got: {resp}");
    }
}
