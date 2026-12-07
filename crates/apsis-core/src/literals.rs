//! Sandboxed Compile-Time Custom Literal Validators & Static Binary Packers (`@literal`).
//!
//! Validates domain string prefixes (`dna"..."`, `rna"..."`, `hex"..."`, `sql"..."`, `ip"..."`)
//! at compile time with zero host syscalls, emitting packed `.rodata` bytes or crisp diagnostics.

use crate::diag::{Diagnostic, Span};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackedLiteral {
    pub kind: String,
    pub packed_bytes: Vec<u8>,
    pub logical_len: usize,
}

pub fn validate_and_pack_literal(
    prefix: &str,
    value: &str,
    span: Span,
) -> Result<PackedLiteral, Diagnostic> {
    match prefix {
        "dna" => pack_dna(value, span),
        "rna" => pack_rna(value, span),
        "hex" => pack_hex(value, span),
        "sql" => validate_sql(value, span),
        "ip" => validate_ipv4(value, span),
        other => Err(Diagnostic::error(
            "E0601",
            format!("unknown compile-time `@literal` prefix `{other}\"...\"`"),
            span,
        )),
    }
}

/// Packs 4 DNA nucleotides per byte using canonical 2-bit encoding (`A=00, C=01, G=10, T=11`).
fn pack_dna(seq: &str, span: Span) -> Result<PackedLiteral, Diagnostic> {
    if seq.is_empty() {
        return Err(Diagnostic::error(
            "E0602",
            "`dna\"...\"` sequence literal cannot be empty",
            span,
        ));
    }
    let mut packed = vec![0u8; seq.len().div_ceil(4)];
    for (idx, ch) in seq.chars().enumerate() {
        let bits: u8 = match ch {
            'A' | 'a' => 0b00,
            'C' | 'c' => 0b01,
            'G' | 'g' => 0b10,
            'T' | 't' => 0b11,
            bad => {
                return Err(Diagnostic::error(
                    "E0602",
                    format!(
                        "invalid nucleotide `{bad}` at index {idx} in `dna\"...\"` literal (expected A, C, G, or T)"
                    ),
                    span,
                ))
            }
        };
        let byte_idx = idx / 4;
        let shift = 6 - ((idx % 4) * 2);
        packed[byte_idx] |= bits << shift;
    }
    Ok(PackedLiteral {
        kind: "DnaSeq2Bit".to_string(),
        packed_bytes: packed,
        logical_len: seq.len(),
    })
}

/// Packs 4 RNA nucleotides per byte (`A=00, C=01, G=10, U=11`).
fn pack_rna(seq: &str, span: Span) -> Result<PackedLiteral, Diagnostic> {
    if seq.is_empty() {
        return Err(Diagnostic::error(
            "E0602",
            "`rna\"...\"` sequence literal cannot be empty",
            span,
        ));
    }
    let mut packed = vec![0u8; seq.len().div_ceil(4)];
    for (idx, ch) in seq.chars().enumerate() {
        let bits: u8 = match ch {
            'A' | 'a' => 0b00,
            'C' | 'c' => 0b01,
            'G' | 'g' => 0b10,
            'U' | 'u' => 0b11,
            bad => {
                return Err(Diagnostic::error(
                    "E0602",
                    format!(
                        "invalid nucleotide `{bad}` at index {idx} in `rna\"...\"` literal (expected A, C, G, or U)"
                    ),
                    span,
                ))
            }
        };
        let byte_idx = idx / 4;
        let shift = 6 - ((idx % 4) * 2);
        packed[byte_idx] |= bits << shift;
    }
    Ok(PackedLiteral {
        kind: "RnaSeq2Bit".to_string(),
        packed_bytes: packed,
        logical_len: seq.len(),
    })
}

fn pack_hex(hex: &str, span: Span) -> Result<PackedLiteral, Diagnostic> {
    let clean: String = hex.chars().filter(|c| !c.is_ascii_whitespace() && *c != '_').collect();
    if !clean.len().is_multiple_of(2) {
        return Err(Diagnostic::error(
            "E0603",
            "`hex\"...\"` literal must have an even number of hex digits",
            span,
        ));
    }
    let mut bytes = Vec::with_capacity(clean.len() / 2);
    let raw = clean.as_bytes();
    for i in (0..raw.len()).step_by(2) {
        let s = std::str::from_utf8(&raw[i..i + 2]).unwrap_or("");
        let b = u8::from_str_radix(s, 16).map_err(|_| {
            Diagnostic::error(
                "E0603",
                format!("invalid hex byte `{s}` in `hex\"...\"` literal"),
                span,
            )
        })?;
        bytes.push(b);
    }
    let len = bytes.len();
    Ok(PackedLiteral {
        kind: "StaticBytes".to_string(),
        packed_bytes: bytes,
        logical_len: len,
    })
}

fn validate_sql(query: &str, span: Span) -> Result<PackedLiteral, Diagnostic> {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return Err(Diagnostic::error(
            "E0604",
            "`sql\"...\"` query literal cannot be empty",
            span,
        ));
    }
    let upper = trimmed.to_ascii_uppercase();
    let valid_start = ["SELECT ", "INSERT ", "UPDATE ", "DELETE ", "CREATE ", "WITH "]
        .iter()
        .any(|kw| upper.starts_with(kw));
    if !valid_start {
        return Err(Diagnostic::error(
            "E0604",
            "`sql\"...\"` literal must begin with a valid SQL statement keyword (SELECT, INSERT, UPDATE, DELETE, CREATE, WITH)",
            span,
        ));
    }
    // Check balanced parentheses and single quotes at compile time
    let mut depth = 0i32;
    let mut in_quote = false;
    for ch in trimmed.chars() {
        if ch == '\'' {
            in_quote = !in_quote;
        } else if !in_quote {
            if ch == '(' {
                depth += 1;
            } else if ch == ')' {
                depth -= 1;
                if depth < 0 {
                    return Err(Diagnostic::error(
                        "E0604",
                        "unbalanced `)` in `sql\"...\"` query literal",
                        span,
                    ));
                }
            }
        }
    }
    if in_quote || depth != 0 {
        return Err(Diagnostic::error(
            "E0604",
            "unclosed quote or parenthesis in `sql\"...\"` query literal",
            span,
        ));
    }
    Ok(PackedLiteral {
        kind: "VerifiedSqlPlan".to_string(),
        packed_bytes: trimmed.as_bytes().to_vec(),
        logical_len: trimmed.len(),
    })
}

fn validate_ipv4(ip: &str, span: Span) -> Result<PackedLiteral, Diagnostic> {
    let (addr_part, cidr) = match ip.split_once('/') {
        Some((a, c)) => {
            let prefix_len: u8 = c.parse().map_err(|_| {
                Diagnostic::error("E0605", format!("invalid CIDR prefix `/{c}`"), span)
            })?;
            if prefix_len > 32 {
                return Err(Diagnostic::error(
                    "E0605",
                    format!("IPv4 CIDR prefix `/{prefix_len}` exceeds 32"),
                    span,
                ));
            }
            (a, Some(prefix_len))
        }
        None => (ip, None),
    };
    let octets: Vec<&str> = addr_part.split('.').collect();
    if octets.len() != 4 {
        return Err(Diagnostic::error(
            "E0605",
            format!("invalid IPv4 literal `{ip}` (expected 4 octets)"),
            span,
        ));
    }
    let mut packed = Vec::with_capacity(5);
    for o in octets {
        let b: u8 = o.parse().map_err(|_| {
            Diagnostic::error(
                "E0605",
                format!("invalid IPv4 octet `{o}` in `ip\"{ip}\"`"),
                span,
            )
        })?;
        packed.push(b);
    }
    if let Some(c) = cidr {
        packed.push(c);
    }
    Ok(PackedLiteral {
        kind: "Ipv4Net".to_string(),
        packed_bytes: packed,
        logical_len: 4,
    })
}
