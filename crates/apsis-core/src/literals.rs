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
        "ip" => validate_ip(value, span),
        "uuid" => pack_uuid(value, span),
        "json" => validate_json(value, span),
        "semver" => validate_semver(value, span),
        "regex" => validate_regex(value, span),
        "smiles" => validate_smiles(value, span),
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
    let clean: String = hex
        .chars()
        .filter(|c| !c.is_ascii_whitespace() && *c != '_')
        .collect();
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
    let valid_start = [
        "SELECT ", "INSERT ", "UPDATE ", "DELETE ", "CREATE ", "WITH ",
    ]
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

fn validate_ip(ip: &str, span: Span) -> Result<PackedLiteral, Diagnostic> {
    if ip.contains(':') {
        let (addr_part, cidr) = match ip.split_once('/') {
            Some((a, c)) => {
                let prefix_len: u8 = c.parse().map_err(|_| {
                    Diagnostic::error("E0605", format!("invalid IPv6 CIDR prefix `/{c}`"), span)
                })?;
                if prefix_len > 128 {
                    return Err(Diagnostic::error(
                        "E0605",
                        format!("IPv6 CIDR prefix `/{prefix_len}` exceeds 128"),
                        span,
                    ));
                }
                (a, Some(prefix_len))
            }
            None => (ip, None),
        };
        let v6: std::net::Ipv6Addr = addr_part.parse().map_err(|_| {
            Diagnostic::error("E0605", format!("invalid IPv6 literal `ip\"{ip}\"`"), span)
        })?;
        let mut packed = v6.octets().to_vec();
        if let Some(c) = cidr {
            packed.push(c);
        }
        return Ok(PackedLiteral {
            kind: "Ipv6Net".to_string(),
            packed_bytes: packed,
            logical_len: 16,
        });
    }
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

fn pack_uuid(s: &str, span: Span) -> Result<PackedLiteral, Diagnostic> {
    let parts: Vec<&str> = s.split('-').collect();
    if parts.len() != 5
        || parts[0].len() != 8
        || parts[1].len() != 4
        || parts[2].len() != 4
        || parts[3].len() != 4
        || parts[4].len() != 12
    {
        return Err(Diagnostic::error(
            "E0606",
            format!("invalid UUID literal `uuid\"{s}\"` (expected 8-4-4-4-12 hex format)"),
            span,
        ));
    }
    let hex: String = parts.concat();
    let mut bytes = Vec::with_capacity(16);
    for i in (0..32).step_by(2) {
        let b = u8::from_str_radix(&hex[i..i + 2], 16).map_err(|_| {
            Diagnostic::error("E0606", format!("invalid hex in `uuid\"{s}\"`"), span)
        })?;
        bytes.push(b);
    }
    Ok(PackedLiteral {
        kind: "Uuid128".to_string(),
        packed_bytes: bytes,
        logical_len: 16,
    })
}

fn validate_semver(s: &str, span: Span) -> Result<PackedLiteral, Diagnostic> {
    let core = s.split(['-', '+']).next().unwrap_or("");
    let nums: Vec<&str> = core.split('.').collect();
    if nums.len() != 3
        || nums
            .iter()
            .any(|n| n.is_empty() || n.parse::<u32>().is_err())
    {
        return Err(Diagnostic::error(
            "E0607",
            format!("invalid SemVer literal `semver\"{s}\"` (expected MAJOR.MINOR.PATCH)"),
            span,
        ));
    }
    Ok(PackedLiteral {
        kind: "SemVer".to_string(),
        packed_bytes: s.as_bytes().to_vec(),
        logical_len: s.len(),
    })
}

fn validate_json(s: &str, span: Span) -> Result<PackedLiteral, Diagnostic> {
    let bytes = s.as_bytes();
    let mut pos = 0usize;
    parse_json_value(bytes, &mut pos, span)?;
    skip_json_ws(bytes, &mut pos);
    if pos != bytes.len() {
        return Err(Diagnostic::error(
            "E0608",
            "trailing characters after JSON value in `json\"...\"` literal",
            span,
        ));
    }
    Ok(PackedLiteral {
        kind: "VerifiedJson".to_string(),
        packed_bytes: bytes.to_vec(),
        logical_len: bytes.len(),
    })
}

fn skip_json_ws(b: &[u8], pos: &mut usize) {
    while *pos < b.len() && matches!(b[*pos], b' ' | b'\t' | b'\r' | b'\n') {
        *pos += 1;
    }
}

fn parse_json_value(b: &[u8], pos: &mut usize, span: Span) -> Result<(), Diagnostic> {
    skip_json_ws(b, pos);
    if *pos >= b.len() {
        return Err(Diagnostic::error(
            "E0608",
            "unexpected end of `json\"...\"` literal",
            span,
        ));
    }
    match b[*pos] {
        b'{' => {
            *pos += 1;
            skip_json_ws(b, pos);
            if *pos < b.len() && b[*pos] == b'}' {
                *pos += 1;
                return Ok(());
            }
            loop {
                skip_json_ws(b, pos);
                parse_json_string(b, pos, span)?;
                skip_json_ws(b, pos);
                if *pos >= b.len() || b[*pos] != b':' {
                    return Err(Diagnostic::error(
                        "E0608",
                        "expected `:` in JSON object",
                        span,
                    ));
                }
                *pos += 1;
                parse_json_value(b, pos, span)?;
                skip_json_ws(b, pos);
                if *pos < b.len() && b[*pos] == b',' {
                    *pos += 1;
                    continue;
                }
                if *pos < b.len() && b[*pos] == b'}' {
                    *pos += 1;
                    return Ok(());
                }
                return Err(Diagnostic::error(
                    "E0608",
                    "expected `,` or `}` in JSON object",
                    span,
                ));
            }
        }
        b'[' => {
            *pos += 1;
            skip_json_ws(b, pos);
            if *pos < b.len() && b[*pos] == b']' {
                *pos += 1;
                return Ok(());
            }
            loop {
                parse_json_value(b, pos, span)?;
                skip_json_ws(b, pos);
                if *pos < b.len() && b[*pos] == b',' {
                    *pos += 1;
                    continue;
                }
                if *pos < b.len() && b[*pos] == b']' {
                    *pos += 1;
                    return Ok(());
                }
                return Err(Diagnostic::error(
                    "E0608",
                    "expected `,` or `]` in JSON array",
                    span,
                ));
            }
        }
        b'"' => parse_json_string(b, pos, span),
        b't' if b[*pos..].starts_with(b"true") => {
            *pos += 4;
            Ok(())
        }
        b'f' if b[*pos..].starts_with(b"false") => {
            *pos += 5;
            Ok(())
        }
        b'n' if b[*pos..].starts_with(b"null") => {
            *pos += 4;
            Ok(())
        }
        b'-' | b'0'..=b'9' => {
            if b[*pos] == b'-' {
                *pos += 1;
            }
            let start = *pos;
            while *pos < b.len() && b[*pos].is_ascii_digit() {
                *pos += 1;
            }
            if *pos == start {
                return Err(Diagnostic::error("E0608", "invalid JSON number", span));
            }
            if *pos < b.len() && b[*pos] == b'.' {
                *pos += 1;
                let frac_start = *pos;
                while *pos < b.len() && b[*pos].is_ascii_digit() {
                    *pos += 1;
                }
                if *pos == frac_start {
                    return Err(Diagnostic::error("E0608", "invalid JSON fraction", span));
                }
            }
            Ok(())
        }
        _ => Err(Diagnostic::error(
            "E0608",
            "invalid token in `json\"...\"` literal",
            span,
        )),
    }
}

fn parse_json_string(b: &[u8], pos: &mut usize, span: Span) -> Result<(), Diagnostic> {
    if *pos >= b.len() || b[*pos] != b'"' {
        return Err(Diagnostic::error("E0608", "expected JSON string", span));
    }
    *pos += 1;
    while *pos < b.len() {
        match b[*pos] {
            b'"' => {
                *pos += 1;
                return Ok(());
            }
            b'\\' => {
                *pos += 2;
            }
            _ => *pos += 1,
        }
    }
    Err(Diagnostic::error(
        "E0608",
        "unterminated JSON string literal",
        span,
    ))
}

/// Validates regular expression syntax at compile time (`regex"..."`).
/// Checks balanced `()` / `[]`, no dangling `\`, no unattached leading quantifiers `*`/`+`/`?`.
fn validate_regex(pat: &str, span: Span) -> Result<PackedLiteral, Diagnostic> {
    if pat.is_empty() {
        return Err(Diagnostic::error(
            "E0610",
            "`regex\"...\"` pattern literal cannot be empty",
            span,
        ));
    }
    let chars: Vec<char> = pat.chars().collect();
    let mut i = 0;
    let mut paren_depth = 0i32;
    let mut in_class = false;
    let mut prev_quantifiable = false;
    while i < chars.len() {
        let ch = chars[i];
        if ch == '\\' {
            if i + 1 >= chars.len() {
                return Err(Diagnostic::error(
                    "E0610",
                    "dangling trailing escape `\\` in `regex\"...\"` literal",
                    span,
                ));
            }
            i += 2;
            prev_quantifiable = true;
            continue;
        }
        if in_class {
            if ch == ']' {
                in_class = false;
                prev_quantifiable = true;
            }
            i += 1;
            continue;
        }
        match ch {
            '[' => {
                in_class = true;
                prev_quantifiable = false;
            }
            ']' => {
                return Err(Diagnostic::error(
                    "E0610",
                    "unmatched `]` in `regex\"...\"` literal",
                    span,
                ));
            }
            '(' => {
                paren_depth += 1;
                prev_quantifiable = false;
            }
            ')' => {
                paren_depth -= 1;
                if paren_depth < 0 {
                    return Err(Diagnostic::error(
                        "E0610",
                        "unmatched `)` in `regex\"...\"` literal",
                        span,
                    ));
                }
                prev_quantifiable = true;
            }
            '*' | '+' | '?' => {
                if !prev_quantifiable {
                    return Err(Diagnostic::error(
                        "E0610",
                        format!(
                            "quantifier `{ch}` has nothing to repeat in `regex\"...\"` literal"
                        ),
                        span,
                    ));
                }
                prev_quantifiable = false;
            }
            '|' => {
                prev_quantifiable = false;
            }
            _ => {
                prev_quantifiable = true;
            }
        }
        i += 1;
    }
    if in_class {
        return Err(Diagnostic::error(
            "E0610",
            "unclosed character class `[` in `regex\"...\"` literal",
            span,
        ));
    }
    if paren_depth != 0 {
        return Err(Diagnostic::error(
            "E0610",
            "unclosed group `(` in `regex\"...\"` literal",
            span,
        ));
    }
    Ok(PackedLiteral {
        kind: "RegexPattern".to_string(),
        packed_bytes: pat.as_bytes().to_vec(),
        logical_len: pat.len(),
    })
}

/// Validates chemical SMILES notation at compile time (`smiles"..."`).
/// Checks valid organic/aromatic atoms, balanced branches `()` and brackets `[]`,
/// and matched ring-closure digits `1`..=`9`.
fn validate_smiles(smiles: &str, span: Span) -> Result<PackedLiteral, Diagnostic> {
    if smiles.is_empty() {
        return Err(Diagnostic::error(
            "E0611",
            "`smiles\"...\"` molecular literal cannot be empty",
            span,
        ));
    }
    let bytes = smiles.as_bytes();
    let mut i = 0;
    let mut paren_depth = 0i32;
    let mut in_bracket = false;
    let mut open_rings = [false; 10];
    let mut atom_count = 0usize;

    while i < bytes.len() {
        let c = bytes[i] as char;
        if in_bracket {
            if c == ']' {
                in_bracket = false;
                atom_count += 1;
            } else if !(c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '@' | 'H')) {
                return Err(Diagnostic::error(
                    "E0611",
                    format!("invalid character `{c}` inside `[...]` atom in `smiles\"...\"`"),
                    span,
                ));
            }
            i += 1;
            continue;
        }
        match c {
            '[' => {
                in_bracket = true;
                i += 1;
            }
            ']' => {
                return Err(Diagnostic::error(
                    "E0611",
                    "unmatched `]` in `smiles\"...\"` literal",
                    span,
                ));
            }
            '(' => {
                paren_depth += 1;
                i += 1;
            }
            ')' => {
                paren_depth -= 1;
                if paren_depth < 0 {
                    return Err(Diagnostic::error(
                        "E0611",
                        "unmatched `)` branch in `smiles\"...\"` literal",
                        span,
                    ));
                }
                i += 1;
            }
            '-' | '=' | '#' | ':' | '/' | '\\' | '.' => {
                i += 1;
            }
            '1'..='9' => {
                let d = (bytes[i] - b'0') as usize;
                open_rings[d] = !open_rings[d];
                i += 1;
            }
            'C' | 'B' => {
                // Handle two-letter halogens `Cl`, `Br`
                if i + 1 < bytes.len()
                    && ((c == 'C' && bytes[i + 1] == b'l') || (c == 'B' && bytes[i + 1] == b'r'))
                {
                    i += 2;
                } else {
                    i += 1;
                }
                atom_count += 1;
            }
            'N' | 'O' | 'P' | 'S' | 'F' | 'I' | 'H' | 'b' | 'c' | 'n' | 'o' | 'p' | 's' => {
                atom_count += 1;
                i += 1;
            }
            bad => {
                return Err(Diagnostic::error(
                    "E0611",
                    format!("invalid atom/symbol `{bad}` in `smiles\"...\"` literal"),
                    span,
                ));
            }
        }
    }
    if in_bracket {
        return Err(Diagnostic::error(
            "E0611",
            "unclosed `[` atom bracket in `smiles\"...\"` literal",
            span,
        ));
    }
    if paren_depth != 0 {
        return Err(Diagnostic::error(
            "E0611",
            "unclosed `(` branch in `smiles\"...\"` literal",
            span,
        ));
    }
    if let Some((ring_id, _)) = open_rings.iter().enumerate().find(|(_, &open)| open) {
        return Err(Diagnostic::error(
            "E0611",
            format!("unclosed ring closure `{ring_id}` in `smiles\"...\"` literal"),
            span,
        ));
    }
    if atom_count == 0 {
        return Err(Diagnostic::error(
            "E0611",
            "`smiles\"...\"` literal contains no atoms",
            span,
        ));
    }
    Ok(PackedLiteral {
        kind: "SmilesMol".to_string(),
        packed_bytes: smiles.as_bytes().to_vec(),
        logical_len: atom_count,
    })
}
