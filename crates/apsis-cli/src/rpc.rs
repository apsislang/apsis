//! Bounded stdio framing shared by LSP and MCP.
use std::io::{self, BufRead, Read};

const MAX_BODY: usize = 16 * 1024 * 1024;
const MAX_HEADERS: usize = 8 * 1024;

fn invalid(reason: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, reason)
}

pub fn read_message(
    reader: &mut impl BufRead,
    allow_lines: bool,
) -> io::Result<Option<(String, bool)>> {
    let mut remaining = MAX_HEADERS;
    let mut length = None;
    let mut line = String::new();
    loop {
        line.clear();
        let first = remaining == MAX_HEADERS;
        let limit = if first && allow_lines {
            MAX_BODY + 2
        } else {
            remaining
        };
        let n = reader
            .by_ref()
            .take(limit as u64 + 1)
            .read_line(&mut line)?;
        if n == 0 {
            return if first {
                Ok(None)
            } else {
                Err(invalid("incomplete RPC headers"))
            };
        }
        if first && allow_lines {
            if line.trim().is_empty() && n <= MAX_HEADERS {
                continue;
            }
            if line.trim_start().starts_with('{') {
                let payload = line.trim_end_matches(['\r', '\n']);
                if n > limit || payload.len() > MAX_BODY {
                    return Err(invalid("RPC message exceeds 16 MiB"));
                }
                line.truncate(payload.len());
                return Ok(Some((line, false)));
            }
        }
        remaining = remaining
            .checked_sub(n)
            .ok_or_else(|| invalid("RPC headers exceed 8 KiB"))?;
        let header = line.trim();
        if header.is_empty() {
            break;
        }
        let (key, value) = header
            .split_once(':')
            .ok_or_else(|| invalid("invalid RPC header"))?;
        if key.trim().eq_ignore_ascii_case("Content-Length") {
            if length.is_some() {
                return Err(invalid("duplicate Content-Length"));
            }
            let size = value
                .trim()
                .parse::<usize>()
                .map_err(|_| invalid("invalid Content-Length"))?;
            if !(1..=MAX_BODY).contains(&size) {
                return Err(invalid("Content-Length must be between 1 byte and 16 MiB"));
            }
            length = Some(size);
        }
    }
    let len = length.ok_or_else(|| invalid("missing Content-Length"))?;
    let mut buf = vec![0; len];
    reader.read_exact(&mut buf)?;
    let body = String::from_utf8(buf).map_err(|_| invalid("invalid RPC UTF-8"))?;
    Ok(Some((body, true)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_both_transports_without_consuming_the_next_message() {
        let mut input = &b"content-length: 2\r\nContent-Type: application/json\r\n\r\n{} {}\n"[..];
        assert_eq!(
            read_message(&mut input, false).unwrap(),
            Some(("{}".into(), true))
        );
        assert_eq!(
            read_message(&mut input, true).unwrap(),
            Some((" {}".into(), false))
        );
        assert_eq!(read_message(&mut input, true).unwrap(), None);
    }

    #[test]
    fn rejects_ambiguous_invalid_and_oversized_messages() {
        for bytes in [
            &b"Content-Length: 2\nContent-Length: 2\n\n{}"[..],
            b"Content-Length: 16777217\n\n",
            b"Content-Length: -1\n\n",
            b"Content-Length: 1\n\n\xff",
            b"Content-Length: 2\n",
            b"Content-Type: text/plain\n\n",
        ] {
            for lines in [false, true] {
                assert_eq!(
                    read_message(&mut &bytes[..], lines).unwrap_err().kind(),
                    io::ErrorKind::InvalidData
                );
            }
        }
        let long = vec![b'{'; MAX_BODY + 1];
        assert!(read_message(&mut &long[..], true).is_err());
        assert!(read_message(&mut &long[..], false).is_err());
    }
}
