//! Deterministic `.apsis` source formatter (`apsis fmt`).
//!
//! Normalizes indentation (4 spaces), trailing whitespace, brace spacing, and blank-line runs
//! while preserving comments and exact semantic token structure.

pub fn format_source(src: &str) -> String {
    let mut out = String::with_capacity(src.len() + 64);
    let mut indent: usize = 0;
    let mut prev_blank = false;

    for raw_line in src.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            if !prev_blank && !out.is_empty() {
                out.push('\n');
                prev_blank = true;
            }
            continue;
        }
        prev_blank = false;

        // Dedent before lines starting with closing delimiters
        let starts_closing = trimmed.starts_with('}')
            || trimmed.starts_with(')')
            || trimmed.starts_with(']');
        if starts_closing {
            indent = indent.saturating_sub(1);
        }

        for _ in 0..indent {
            out.push_str("    ");
        }
        out.push_str(trimmed);
        out.push('\n');

        // Count net delimiter delta outside strings and `//` comments
        let delta = net_brace_delta(trimmed);
        if starts_closing {
            // Already accounted for leading close delimiter; apply remaining opens
            let rest = &trimmed[1..];
            let rest_delta = net_brace_delta(rest);
            if rest_delta > 0 {
                indent += rest_delta as usize;
            }
        } else if delta > 0 {
            indent += delta as usize;
        } else if delta < 0 {
            indent = indent.saturating_sub((-delta) as usize);
        }
    }

    while out.ends_with("\n\n") {
        out.pop();
    }
    if !out.ends_with('\n') && !out.is_empty() {
        out.push('\n');
    }
    out
}

fn net_brace_delta(line: &str) -> i32 {
    let bytes = line.as_bytes();
    let mut i = 0;
    let mut in_str = false;
    let mut delta = 0i32;

    while i < bytes.len() {
        if !in_str && i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            break;
        }
        // Skip character literals (`'{'`, `'\''`, `'\n'`) without confusing `'label:` loop labels
        if !in_str && bytes[i] == b'\'' {
            if i + 2 < bytes.len() && bytes[i + 1] != b'\\' && bytes[i + 2] == b'\'' {
                i += 3;
                continue;
            } else if i + 3 < bytes.len() && bytes[i + 1] == b'\\' && bytes[i + 3] == b'\'' {
                i += 4;
                continue;
            }
        }
        if bytes[i] == b'"' {
            in_str = !in_str;
        } else if !in_str {
            match bytes[i] {
                b'{' | b'(' => delta += 1,
                b'}' | b')' => delta -= 1,
                _ => {}
            }
        } else if bytes[i] == b'\\' {
            i += 1;
        }
        i += 1;
    }
    delta
}
