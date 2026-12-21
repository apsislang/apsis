//! Zero-dependency stdio JSON-RPC 2.0 Language Server Protocol (`apsis lsp`).
//!
//! Delivers sub-millisecond live diagnostics (`SI units`, `Pose` frames, `Claim[T]` gates,
//! `@envelope(wcet)`, and contract counterexamples) plus `hover` summaries to any LSP editor.

use apsis_core::{ast::*, check_source, fmt::format_source, parse_source};
use std::collections::BTreeMap;
use std::io::{self, BufRead, Write};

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
                "{{\"jsonrpc\":\"2.0\",\"id\":{id},\"result\":{{\"capabilities\":{{\"textDocumentSync\":1,\"hoverProvider\":true,\"definitionProvider\":true,\"documentSymbolProvider\":true,\"documentFormattingProvider\":true,\"inlayHintProvider\":true,\"codeActionProvider\":true,\"signatureHelpProvider\":{{\"triggerCharacters\":[\"(\",\",\"]}},\"completionProvider\":{{\"triggerCharacters\":[\".\",\"!\",\"@\"]}}}},\"serverInfo\":{{\"name\":\"apsis-lsp\",\"version\":\"{}\"}}}}}}",
                env!("CARGO_PKG_VERSION")
            );
            write_lsp_frame(out, &body)?;
        }
        "shutdown" => {
            let id = req_id.unwrap_or_else(|| "null".to_string());
            let body = format!("{{\"jsonrpc\":\"2.0\",\"id\":{id},\"result\":null}}");
            write_lsp_frame(out, &body)?;
        }
        "exit" => return Ok(Some(true)),
        "textDocument/didClose" => {
            if let Some(uri) = extract_json_str(msg, "uri") {
                docs.remove(&uri);
            }
        }
        "textDocument/didOpen" | "textDocument/didChange" => {
            if let (Some(uri), Some(text)) =
                (extract_json_str(msg, "uri"), extract_json_str(msg, "text"))
            {
                docs.insert(uri.clone(), text.clone());
                let notif = build_diagnostics_notification(&uri, &text);
                write_lsp_frame(out, &notif)?;
            }
        }
        "textDocument/hover" => {
            let id = req_id.unwrap_or_else(|| "null".to_string());
            let uri = extract_json_str(msg, "uri").unwrap_or_default();
            let line = extract_json_usize(msg, "line");
            let ch = extract_json_usize(msg, "character");
            let md = if let Some(src) = docs.get(&uri) {
                let sym_hover = match (line, ch) {
                    (Some(l), Some(c)) => word_at_position(src, l, c).and_then(|w| {
                        describe_symbol_in_source(src, &w).or_else(|| {
                            apsis_core::docgen::lookup_std_fn_doc(&w).map(|(m, sig, doc)| {
                                if doc.is_empty() {
                                    format!("```apsis\n{sig}\n```\n*(`{m}`)*")
                                } else {
                                    format!("```apsis\n{sig}\n```\n*(`{m}`)* — {doc}")
                                }
                            })
                        })
                    }),
                    _ => None,
                };
                if let Some(detail) = sym_hover {
                    detail
                } else {
                    match check_source(src) {
                        Ok((_, s)) => format!(
                            "**Apsis Verified Module** — {} types, {} fns, {} SI units, {} spaces, {} contracts",
                            s.types, s.functions, s.units, s.spaces, s.contracts_verified
                        ),
                        Err(diags) => format!("**Apsis Diagnostics:** {} active issue(s)", diags.len()),
                    }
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
        "textDocument/inlayHint" => {
            let id = req_id.unwrap_or_else(|| "null".to_string());
            let uri = extract_json_str(msg, "uri").unwrap_or_default();
            let hints = docs
                .get(&uri)
                .map(|src| collect_inlay_hints(src))
                .unwrap_or_default();
            let body = format!(
                "{{\"jsonrpc\":\"2.0\",\"id\":{id},\"result\":[{}]}}",
                hints.join(",")
            );
            write_lsp_frame(out, &body)?;
        }
        "textDocument/documentSymbol" => {
            let id = req_id.unwrap_or_else(|| "null".to_string());
            let uri = extract_json_str(msg, "uri").unwrap_or_default();
            let symbols = docs
                .get(&uri)
                .map(|src| collect_document_symbols(src))
                .unwrap_or_default();
            let items = symbols
                .iter()
                .map(|s| {
                    let ln = s.line.saturating_sub(1);
                    let col = s.col.saturating_sub(1);
                    let end_col = col + s.name.len().max(1);
                    format!(
                        "{{\"name\":\"{}\",\"kind\":{},\"range\":{{\"start\":{{\"line\":{ln},\"character\":{col}}},\"end\":{{\"line\":{ln},\"character\":{end_col}}}}},\"selectionRange\":{{\"start\":{{\"line\":{ln},\"character\":{col}}},\"end\":{{\"line\":{ln},\"character\":{end_col}}}}}}}",
                        escape_json(&s.name),
                        s.kind
                    )
                })
                .collect::<Vec<_>>()
                .join(",");
            let body = format!("{{\"jsonrpc\":\"2.0\",\"id\":{id},\"result\":[{items}]}}");
            write_lsp_frame(out, &body)?;
        }
        "textDocument/definition" => {
            let id = req_id.unwrap_or_else(|| "null".to_string());
            let uri = extract_json_str(msg, "uri").unwrap_or_default();
            let line = extract_json_usize(msg, "line").unwrap_or(0);
            let ch = extract_json_usize(msg, "character").unwrap_or(0);
            let result = docs
                .get(&uri)
                .and_then(|src| {
                    let word = word_at_position(src, line, ch)?;
                    let sym = collect_document_symbols(src)
                        .into_iter()
                        .find(|s| s.name == word)?;
                    let ln = sym.line.saturating_sub(1);
                    let col = sym.col.saturating_sub(1);
                    let end_col = col + sym.name.len().max(1);
                    Some(format!(
                        "{{\"uri\":\"{}\",\"range\":{{\"start\":{{\"line\":{ln},\"character\":{col}}},\"end\":{{\"line\":{ln},\"character\":{end_col}}}}}}}",
                        escape_json(&uri)
                    ))
                })
                .unwrap_or_else(|| "null".to_string());
            let body = format!("{{\"jsonrpc\":\"2.0\",\"id\":{id},\"result\":{result}}}");
            write_lsp_frame(out, &body)?;
        }
        "textDocument/codeAction" => {
            let id = req_id.unwrap_or_else(|| "null".to_string());
            let uri = extract_json_str(msg, "uri").unwrap_or_default();
            let req_line = extract_json_usize(msg, "line");
            let mut actions: Vec<String> = Vec::new();
            if let Some(src) = docs.get(&uri) {
                let end_line = src.lines().count();
                if let Ok(repaired) = apsis_core::repair::repair_source(src) {
                    if !repaired.patches.is_empty() && repaired.verified {
                        let fn_list = repaired
                            .patches
                            .iter()
                            .map(|p| format!("`{}`", p.fn_name))
                            .collect::<Vec<_>>()
                            .join(", ");
                        let title =
                            format!("Apsis Repair: synthesize & verify contract fix for {fn_list}");
                        actions.push(format!(
                            "{{\"title\":\"{}\",\"kind\":\"quickfix\",\"isPreferred\":true,\"edit\":{{\"changes\":{{\"{}\":[{{\"range\":{{\"start\":{{\"line\":0,\"character\":0}},\"end\":{{\"line\":{end_line},\"character\":0}}}},\"newText\":\"{}\"}}]}}}}}}",
                            escape_json(&title),
                            escape_json(&uri),
                            escape_json(&repaired.patched_source),
                        ));
                    }
                }
                if let Some(ln) = req_line {
                    if let Some(line_str) = src.lines().nth(ln) {
                        if line_str.contains("proof_hole()") {
                            actions.push(format!(
                                "{{\"title\":\"Remove `proof_hole()` inspection marker\",\"kind\":\"quickfix\",\"edit\":{{\"changes\":{{\"{}\":[{{\"range\":{{\"start\":{{\"line\":{ln},\"character\":0}},\"end\":{{\"line\":{},\"character\":0}}}},\"newText\":\"\"}}]}}}}}}",
                                escape_json(&uri),
                                ln + 1,
                            ));
                        }
                    }
                }
            }
            let body = format!(
                "{{\"jsonrpc\":\"2.0\",\"id\":{id},\"result\":[{}]}}",
                actions.join(",")
            );
            write_lsp_frame(out, &body)?;
        }
        "textDocument/signatureHelp" => {
            let id = req_id.unwrap_or_else(|| "null".to_string());
            let uri = extract_json_str(msg, "uri").unwrap_or_default();
            let line = extract_json_usize(msg, "line").unwrap_or(0);
            let ch = extract_json_usize(msg, "character").unwrap_or(0);
            let result = docs
                .get(&uri)
                .and_then(|src| build_signature_help_json(src, line, ch))
                .unwrap_or_else(|| "null".to_string());
            let body = format!("{{\"jsonrpc\":\"2.0\",\"id\":{id},\"result\":{result}}}");
            write_lsp_frame(out, &body)?;
        }
        "textDocument/completion" => {
            let id = req_id.unwrap_or_else(|| "null".to_string());
            let uri = extract_json_str(msg, "uri").unwrap_or_default();
            let mut entries: Vec<(String, u8, String)> = Vec::new();
            if let Some(src) = docs.get(&uri) {
                for sym in collect_document_symbols(src) {
                    let comp_kind = match sym.kind {
                        12 => 3,  // Function
                        5 => 22,  // Struct
                        10 => 13, // Enum
                        11 => 8,  // Interface
                        _ => 21,  // Constant
                    };
                    entries.push((sym.name, comp_kind, sym.detail));
                }
            }
            for (kw, detail) in [
                ("Secret", "Constant-time secret wrapper `Secret[T]`"),
                ("Claim", "Epistemic verification wrapper `Claim[T]`"),
                ("Untrusted", "Taint-tracked untrusted wrapper `Untrusted[T]`"),
                ("Pose", "3D SE(3) rigid-body frame transform `Pose[From -> To]`"),
                ("Tensor", "Shape-checked tensor `Tensor[dtype, [dims...]]`"),
                ("std.crypto", "Constant-time branchless crypto primitives"),
                ("std.math", "Pure floating-point & integer math helpers"),
                ("std.bits", "Bit manipulation helpers"),
                ("std.nn", "Neural activation, loss & sub-byte i4/i2 quantization primitives"),
                ("std.core", "Freestanding zero-heap core integer utilities"),
                ("std.os", "Bare-metal page alignment, SPSC ring buffer & EDF RTOS scheduler"),
                ("std.optim", "Stateless functional SGD/Momentum/AdamW optimizers"),
                ("std.world", "Differentiable contact physics & Verlet integration"),
                ("std.db", "Zero-heap hash mixer, B-tree, MVCC, WAL & Bloom primitives"),
                ("std.arrow", "64-byte SIMD Arrow columnar validity-bitmap helpers"),
                ("std.chem", "Molecular weight, Lipinski Ro5 & ideal gas helpers"),
                ("std.dsp", "Zero-heap real-time EMA, FIR & biquad IIR signal filters"),
                ("std.net", "Bare-metal IPv4 CIDR subnetting, byte-order & TCP flags"),
                ("std.sync", "Seqlock consistency, exponential backoff & barrier helpers"),
                ("std.arena", "Region arena alignment, capacity & utilization math"),
                ("std.io", "ZigZag/varint wire framing & RFC 1071 checksum fold"),
                ("std.orbit", "Vis-viva, Hohmann transfer, B-dot & CCSDS 133.0-B-2 helpers"),
                ("std.safety", "TMR majority voter, Hamming(7,4) ECC, Modbus CRC-16 & watchdog"),
                ("std.control", "PID controller, rate limiter, deadband & hysteresis"),
                ("std.ui", "Zero-GC layout, hit-testing, RGBA8888 & GPU SDF helpers"),
                ("ghost", "Compile-time proof state / `ghost fn` erased at IR lowering"),
                ("ghost_assert", "Compile-time ghost proof assertion (zero runtime cost)"),
                ("@soa", "Struct-of-Arrays SIMD lane layout verification (`E0423`)"),
                ("@shard", "SPMD device-mesh tensor sharding verification (`E0424`)"),
                ("@isr", "Zero-heap hardware Interrupt Service Routine attribute"),
                ("@synthesize", "Auditable contract-guided synthesis target for `apsis repair`"),
                ("@lemma", "Modular ghost proof lemma whose `ensures` facts import at call sites"),
                ("@endian", "Wire byte-order attribute (`@endian(big | little)`) on `@layout` structs"),
                ("@bench", "First-class benchmark target executed by `apsis bench`"),
                ("@fuzz", "First-class property/mutation fuzz target executed by `apsis fuzz`"),
                ("@perceive", "Zero-copy epistemic `!Sensor -> Claim[...]` perception function"),
                ("guard", "Early-exit refinement `guard cond else { return ... }` (`E0315`)"),
                ("errdefer", "Failure-only cleanup block executed on `Err`/`None`/`?` (`E0316`)"),
                ("unreachable", "SMT-proven impossible path (`E0517` if potentially reachable)"),
                ("proof_hole", "AnTT-style proof hole reporting live SMT facts & goal (`E0518`)"),
                ("with_ancilla", "Automatic reversible ancilla qubit allocation & adjoint uncompute"),
                ("bswap16", "16-bit byte-order swap intrinsic"),
                ("bswap32", "32-bit byte-order swap intrinsic"),
                ("bswap64", "64-bit byte-order swap intrinsic"),
                ("std.vec", "Zero-GC linear `~Arena` vector helpers"),
                ("std.simd", "4-lane SROA `Vec4` SIMD primitives"),
                ("std.tx", "Linear scoped `~Tx` transaction primitives"),
                ("handle", "Algebraic effect handler `handle ... with { ... }`"),
                ("cond", "Clojure-style flat multi-branch expression `cond { c1 => e1, _ => e2 }` (`E0318`)"),
                ("calc", "Dafny/Lean-4 equational & inequality proof chain `ghost calc { ... }` (`E0519`)"),
                ("freeze", "Seals a mutable value `freeze(take draft)` into an immutable value (`E0301`)"),
                ("map", "Zero-allocation fused transducer `|> map(|x| ...)`"),
                ("filter", "Zero-allocation fused transducer `|> filter(|x| ...)`"),
                ("take_while", "Zero-allocation fused transducer `|> take_while(|x| ...)`"),
                ("drop_while", "Zero-allocation fused transducer `|> drop_while(|x| ...)`"),
                ("fold", "Zero-allocation fused transducer terminal `|> fold(init, |acc, x| ...)`"),
                ("sum", "Zero-allocation fused transducer terminal `|> sum()`"),
                ("count", "Zero-allocation fused transducer terminal `|> count()`"),
                ("any", "Zero-allocation short-circuiting transducer terminal `|> any(|x| ...)`"),
                ("all", "Zero-allocation short-circuiting transducer terminal `|> all(|x| ...)`"),
                ("@simd", "Verified loop-independence & SIMD vectorization contract (`E0520`)"),
                ("@unroll", "Verified static loop unrolling contract `@unroll(N)` (`E0520`)"),
            ] {
                entries.push((kw.to_string(), 14, detail.to_string()));
            }
            let items = entries
                .iter()
                .map(|(label, kind, detail)| {
                    format!(
                        "{{\"label\":\"{}\",\"kind\":{kind},\"detail\":\"{}\"}}",
                        escape_json(label),
                        escape_json(detail)
                    )
                })
                .collect::<Vec<_>>()
                .join(",");
            let body = format!("{{\"jsonrpc\":\"2.0\",\"id\":{id},\"result\":[{items}]}}");
            write_lsp_frame(out, &body)?;
        }
        "textDocument/formatting" => {
            let id = req_id.unwrap_or_else(|| "null".to_string());
            let uri = extract_json_str(msg, "uri").unwrap_or_default();
            let result = if let Some(src) = docs.get(&uri) {
                let formatted = format_source(src);
                let end_line = src.lines().count();
                format!(
                    "[{{\"range\":{{\"start\":{{\"line\":0,\"character\":0}},\"end\":{{\"line\":{end_line},\"character\":0}}}},\"newText\":\"{}\"}}]",
                    escape_json(&formatted)
                )
            } else {
                "[]".to_string()
            };
            let body = format!("{{\"jsonrpc\":\"2.0\",\"id\":{id},\"result\":{result}}}");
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
                let full_msg = match d.effective_help() {
                    Some(h) => format!("{}\nhelp: {h}", d.message),
                    None => d.message.clone(),
                };
                format!(
                    "{{\"range\":{{\"start\":{{\"line\":{line},\"character\":{col}}},\"end\":{{\"line\":{line},\"character\":{end_col}}}}},\"severity\":1,\"code\":\"{}\",\"source\":\"apsisc\",\"message\":\"{}\"}}",
                    escape_json(d.kind),
                    escape_json(&full_msg)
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
    let end = rest.find([',', '}', ' ', '\r', '\n']).unwrap_or(rest.len());
    Some(rest[..end].to_string())
}

fn extract_json_usize(json: &str, key: &str) -> Option<usize> {
    let pat = format!("\"{key}\"");
    let mut search_from = 0;
    while let Some(rel) = json[search_from..].find(&pat) {
        let after_key = search_from + rel + pat.len();
        let rest = json[after_key..].trim_start();
        if let Some(after_colon) = rest.strip_prefix(':') {
            let val_part = after_colon.trim_start();
            let digits: String = val_part
                .chars()
                .take_while(|c| c.is_ascii_digit())
                .collect();
            if let Ok(n) = digits.parse::<usize>() {
                return Some(n);
            }
        }
        search_from = after_key;
    }
    None
}

fn word_at_position(src: &str, line: usize, character: usize) -> Option<String> {
    let ln = src.lines().nth(line)?;
    let bytes = ln.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    let idx = character.min(bytes.len().saturating_sub(1));
    let is_ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    if !is_ident(bytes[idx]) {
        return None;
    }
    let mut start = idx;
    while start > 0 && is_ident(bytes[start - 1]) {
        start -= 1;
    }
    let mut end = idx;
    while end < bytes.len() && is_ident(bytes[end]) {
        end += 1;
    }
    Some(ln[start..end].to_string())
}

fn collect_inlay_hints(src: &str) -> Vec<String> {
    let mut hints = Vec::new();
    for (line_idx, line) in src.lines().enumerate() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("//") {
            continue;
        }
        let Some(col_eq) = line.find(":=") else {
            continue;
        };
        let lhs = line[..col_eq].trim();
        let rhs = line[col_eq + 2..].trim();
        let var_name = lhs.strip_prefix("mut ").unwrap_or(lhs).trim();
        if var_name.is_empty()
            || !var_name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_')
        {
            continue;
        }
        let ty = if rhs.starts_with('"') {
            "Str"
        } else if rhs == "true" || rhs == "false" {
            "bool"
        } else if rhs.starts_with("arena_new(") {
            "~Arena"
        } else if rhs.starts_with("alloc_zero_qubit(") {
            "~Qubit"
        } else if rhs.starts_with("tensor_2d(") || rhs.starts_with("flash_attention(") {
            "Tensor"
        } else if rhs.contains('.')
            && rhs
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_digit() || c == '-')
        {
            "f64"
        } else if rhs
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_digit() || c == '-')
        {
            "i64"
        } else {
            continue;
        };
        let end_char = line[..col_eq].trim_end().len();
        hints.push(format!(
            "{{\"position\":{{\"line\":{line_idx},\"character\":{end_char}}},\"label\":\": {ty}\",\"kind\":1}}"
        ));
    }
    hints
}

struct LspSymbol {
    name: String,
    kind: u8,
    line: usize,
    col: usize,
    detail: String,
}

fn collect_document_symbols(src: &str) -> Vec<LspSymbol> {
    let Ok(module) = parse_source(src) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for item in &module.items {
        match item {
            Item::FnDecl(f) => {
                let effs = if f.effects.is_empty() {
                    String::new()
                } else {
                    format!(
                        " with {}",
                        f.effects
                            .iter()
                            .map(|e| format!("!{e}"))
                            .collect::<Vec<_>>()
                            .join(" + ")
                    )
                };
                let contracts = if f.requires.is_empty() && f.ensures.is_empty() {
                    String::new()
                } else {
                    format!(
                        " ({} requires, {} ensures)",
                        f.requires.len(),
                        f.ensures.len()
                    )
                };
                out.push(LspSymbol {
                    name: f.name.clone(),
                    kind: 12,
                    line: f.span.line,
                    col: f.span.col,
                    detail: format!("fn {}(...){effs}{contracts}", f.name),
                });
            }
            Item::TypeDecl { name, span, .. } => out.push(LspSymbol {
                name: name.clone(),
                kind: 5,
                line: span.line,
                col: span.col,
                detail: format!("type {name}"),
            }),
            Item::EnumDecl { name, span, .. } => out.push(LspSymbol {
                name: name.clone(),
                kind: 10,
                line: span.line,
                col: span.col,
                detail: format!("enum {name}"),
            }),
            Item::TraitDecl { name, span, .. } => out.push(LspSymbol {
                name: name.clone(),
                kind: 11,
                line: span.line,
                col: span.col,
                detail: format!("trait {name}"),
            }),
            Item::UnitDecl { name, span } => out.push(LspSymbol {
                name: name.clone(),
                kind: 14,
                line: span.line,
                col: span.col,
                detail: format!("unit {name}"),
            }),
            Item::SpaceDecl { name, span } => out.push(LspSymbol {
                name: name.clone(),
                kind: 14,
                line: span.line,
                col: span.col,
                detail: format!("space {name}"),
            }),
            Item::ConstDecl { name, ty, span, .. } => out.push(LspSymbol {
                name: name.clone(),
                kind: 14,
                line: span.line,
                col: span.col,
                detail: format!("const {name}: {}", ty.name),
            }),
            Item::ImplDecl {
                trait_name,
                target_ty,
                methods,
                ..
            } => {
                let owner = match trait_name {
                    Some(t) => format!("impl {t} for {}", target_ty.name),
                    None => format!("impl {}", target_ty.name),
                };
                for m in methods {
                    let effs = if m.effects.is_empty() {
                        String::new()
                    } else {
                        format!(
                            " with {}",
                            m.effects
                                .iter()
                                .map(|e| format!("!{e}"))
                                .collect::<Vec<_>>()
                                .join(", ")
                        )
                    };
                    out.push(LspSymbol {
                        name: m.name.clone(),
                        kind: 6,
                        line: m.span.line,
                        col: m.span.col,
                        detail: format!("{owner} :: fn {}(...){effs}", m.name),
                    });
                }
            }
            Item::ImportDecl { .. } => {}
        }
    }
    out
}

fn describe_symbol_in_source(src: &str, name: &str) -> Option<String> {
    let sym = collect_document_symbols(src)
        .into_iter()
        .find(|s| s.name == name)?;
    Some(format!("```apsis\n{}\n```", sym.detail))
}

fn build_signature_help_json(src: &str, line: usize, ch: usize) -> Option<String> {
    let line_str = src.lines().nth(line)?;
    let prefix = &line_str[..ch.min(line_str.len())];
    let bytes = prefix.as_bytes();
    let mut depth = 0i32;
    let mut commas = 0usize;
    let mut open_idx = None;
    for (i, &b) in bytes.iter().enumerate().rev() {
        match b {
            b')' => depth += 1,
            b'(' => {
                if depth == 0 {
                    open_idx = Some(i);
                    break;
                }
                depth -= 1;
            }
            b',' if depth == 0 => commas += 1,
            _ => {}
        }
    }
    let open = open_idx?;
    let before_paren = prefix[..open].trim_end();
    let fn_start = before_paren
        .rfind(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .map(|p| p + 1)
        .unwrap_or(0);
    let callee = &before_paren[fn_start..];
    if callee.is_empty() {
        return None;
    }

    let (sig_label, doc_text, param_labels): (String, String, Vec<String>) =
        if let Some((mod_name, sig, doc)) = apsis_core::docgen::lookup_std_fn_doc(callee) {
            let inner = sig
                .find('(')
                .and_then(|l| sig.rfind(')').map(|r| &sig[l + 1..r]))
                .unwrap_or("");
            let params: Vec<String> = inner
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string)
                .collect();
            let full_doc = if doc.is_empty() {
                format!("({mod_name})")
            } else {
                format!("({mod_name}) {doc}")
            };
            (sig, full_doc, params)
        } else if let Ok(module) = parse_source(src) {
            let f = module.items.iter().find_map(|it| match it {
                Item::FnDecl(fd) if fd.name == callee => Some(fd),
                _ => None,
            })?;
            let params: Vec<String> = f
                .params
                .iter()
                .map(|p| {
                    let m = match p.mode {
                        ParamMode::Inout => "inout ",
                        ParamMode::Take => "take ",
                        ParamMode::Mut => "mut ",
                        ParamMode::Let => "",
                    };
                    format!("{m}{}: {}", p.name, p.ty.name)
                })
                .collect();
            let ret = f
                .ret_ty
                .as_ref()
                .map(|t| format!(" -> {}", t.name))
                .unwrap_or_default();
            (
                format!("fn {}({}){ret}", f.name, params.join(", ")),
                String::new(),
                params,
            )
        } else {
            return None;
        };

    let active_param = commas.min(param_labels.len().saturating_sub(1));
    let params_json = param_labels
        .iter()
        .map(|p| format!("{{\"label\":\"{}\"}}", escape_json(p)))
        .collect::<Vec<_>>()
        .join(",");
    Some(format!(
        "{{\"signatures\":[{{\"label\":\"{}\",\"documentation\":\"{}\",\"parameters\":[{params_json}]}}],\"activeSignature\":0,\"activeParameter\":{active_param}}}",
        escape_json(&sig_label),
        escape_json(&doc_text),
    ))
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
        assert!(
            resp.contains("publishDiagnostics") && resp.contains("E0205"),
            "got: {resp}"
        );
        assert!(docs.contains_key("file:///drone.apsis"));
        handle_lsp_message(
            r#"{"method":"textDocument/didClose","params":{"textDocument":{"uri":"file:///drone.apsis"}}}"#,
            &mut docs,
            &mut Vec::new(),
        )
        .unwrap();
        assert!(docs.is_empty());
    }

    #[test]
    fn lsp_supports_symbols_definition_hover_completion_and_formatting() {
        let mut docs = BTreeMap::new();
        let src = "unit m\nfn compute_thrust(x: i64) -> i64 with !Actuator requires x >= 0 {\nreturn x * 2\n}\nfn main() -> i64 with !Actuator {\nreturn compute_thrust(5)\n}\n";
        let open_msg = format!(
            "{{\"jsonrpc\":\"2.0\",\"method\":\"textDocument/didOpen\",\"params\":{{\"textDocument\":{{\"uri\":\"file:///app.apsis\",\"text\":\"{}\"}}}}}}",
            escape_json(src)
        );
        let mut out = Vec::new();
        handle_lsp_message(&open_msg, &mut docs, &mut out).unwrap();

        // 1. documentSymbol
        out.clear();
        handle_lsp_message(
            r#"{"jsonrpc":"2.0","id":2,"method":"textDocument/documentSymbol","params":{"textDocument":{"uri":"file:///app.apsis"}}}"#,
            &mut docs,
            &mut out,
        )
        .unwrap();
        let sym_resp = String::from_utf8(out.clone()).unwrap();
        assert!(
            sym_resp.contains("compute_thrust") && sym_resp.contains("\"kind\":12"),
            "got: {sym_resp}"
        );

        // 2. definition (cursor on `compute_thrust` call on line 5, char 10)
        out.clear();
        handle_lsp_message(
            r#"{"jsonrpc":"2.0","id":3,"method":"textDocument/definition","params":{"textDocument":{"uri":"file:///app.apsis"},"position":{"line":5,"character":10}}}"#,
            &mut docs,
            &mut out,
        )
        .unwrap();
        let def_resp = String::from_utf8(out.clone()).unwrap();
        assert!(
            def_resp.contains("\"line\":1"),
            "expected def on line 1, got: {def_resp}"
        );

        // 3. symbol-aware hover on `compute_thrust`
        out.clear();
        handle_lsp_message(
            r#"{"jsonrpc":"2.0","id":4,"method":"textDocument/hover","params":{"textDocument":{"uri":"file:///app.apsis"},"position":{"line":5,"character":10}}}"#,
            &mut docs,
            &mut out,
        )
        .unwrap();
        let hover_resp = String::from_utf8(out.clone()).unwrap();
        assert!(
            hover_resp.contains("compute_thrust") && hover_resp.contains("!Actuator"),
            "got: {hover_resp}"
        );

        // 4. completion
        out.clear();
        handle_lsp_message(
            r#"{"jsonrpc":"2.0","id":5,"method":"textDocument/completion","params":{"textDocument":{"uri":"file:///app.apsis"},"position":{"line":5,"character":2}}}"#,
            &mut docs,
            &mut out,
        )
        .unwrap();
        let comp_resp = String::from_utf8(out.clone()).unwrap();
        assert!(
            comp_resp.contains("compute_thrust") && comp_resp.contains("std.crypto"),
            "got: {comp_resp}"
        );

        // 5. formatting
        out.clear();
        handle_lsp_message(
            r#"{"jsonrpc":"2.0","id":6,"method":"textDocument/formatting","params":{"textDocument":{"uri":"file:///app.apsis"}}}"#,
            &mut docs,
            &mut out,
        )
        .unwrap();
        let fmt_resp = String::from_utf8(out).unwrap();
        assert!(
            fmt_resp.contains("    return x * 2"),
            "expected indented formatting, got: {fmt_resp}"
        );
    }

    #[test]
    fn lsp_supports_std_doc_hover_and_inlay_hints() {
        let mut docs = BTreeMap::new();
        let src = "import std.math\nfn main() -> i64 {\n    x := 42\n    y := clamp_f64(3.5, 0.0, 2.0)\n    return x\n}\n";
        docs.insert("file:///std_test.apsis".to_string(), src.to_string());

        // 1. Hover on `clamp_f64` returns `std.math` signature + /// doc comment
        let mut out = Vec::new();
        handle_lsp_message(
            r#"{"jsonrpc":"2.0","id":10,"method":"textDocument/hover","params":{"textDocument":{"uri":"file:///std_test.apsis"},"position":{"line":3,"character":12}}}"#,
            &mut docs,
            &mut out,
        )
        .unwrap();
        let hover = String::from_utf8(out.clone()).unwrap();
        assert!(
            hover.contains("clamp_f64")
                && hover.contains("std.math")
                && hover.contains("inclusive range"),
            "expected std.math doc hover, got: {hover}"
        );

        // 2. Inlay hints infer `: i64` on `x := 42`
        out.clear();
        handle_lsp_message(
            r#"{"jsonrpc":"2.0","id":11,"method":"textDocument/inlayHint","params":{"textDocument":{"uri":"file:///std_test.apsis"}}}"#,
            &mut docs,
            &mut out,
        )
        .unwrap();
        let hints = String::from_utf8(out).unwrap();
        assert!(
            hints.contains("\": i64\""),
            "expected : i64 inlay hint, got: {hints}"
        );

        // 3. signatureHelp on `clamp_f64(3.5, ` highlights active parameter 1 (`lo: f64`)
        let mut sig_out = Vec::new();
        handle_lsp_message(
            r#"{"jsonrpc":"2.0","id":12,"method":"textDocument/signatureHelp","params":{"textDocument":{"uri":"file:///std_test.apsis"},"position":{"line":3,"character":24}}}"#,
            &mut docs,
            &mut sig_out,
        )
        .unwrap();
        let sig_resp = String::from_utf8(sig_out).unwrap();
        assert!(
            sig_resp.contains("clamp_f64") && sig_resp.contains("\"activeParameter\":1"),
            "expected signatureHelp activeParameter 1, got: {sig_resp}"
        );

        // 4. codeAction synthesizes verified `apsis repair` contract quickfix + `proof_hole()` removal
        let broken_src = "fn clamp_pct(x: i64) -> i64 ensures |r| r >= 0 && r <= 100 {\n    proof_hole()\n    return x\n}\n";
        docs.insert("file:///broken.apsis".to_string(), broken_src.to_string());
        let mut ca_out = Vec::new();
        handle_lsp_message(
            r#"{"jsonrpc":"2.0","id":13,"method":"textDocument/codeAction","params":{"textDocument":{"uri":"file:///broken.apsis"},"range":{"start":{"line":1,"character":4},"end":{"line":1,"character":16}}}}"#,
            &mut docs,
            &mut ca_out,
        )
        .unwrap();
        let ca_resp = String::from_utf8(ca_out).unwrap();
        assert!(
            ca_resp.contains("proof_hole()"),
            "expected proof_hole quickfix in codeAction, got: {ca_resp}"
        );

        let repairable = "@synthesize\nfn pct(x: i64) -> i64 ensures |r| r >= 0 && r <= 100 {\n    return x\n}\n";
        docs.insert("file:///repair.apsis".to_string(), repairable.to_string());
        let mut rep_out = Vec::new();
        handle_lsp_message(
            r#"{"jsonrpc":"2.0","id":14,"method":"textDocument/codeAction","params":{"textDocument":{"uri":"file:///repair.apsis"},"range":{"start":{"line":1,"character":0},"end":{"line":1,"character":10}}}}"#,
            &mut docs,
            &mut rep_out,
        )
        .unwrap();
        let rep_resp = String::from_utf8(rep_out).unwrap();
        assert!(
            rep_resp.contains("Apsis Repair"),
            "expected Apsis Repair quickfix in codeAction, got: {rep_resp}"
        );
    }
}
