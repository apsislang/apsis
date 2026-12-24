//! IBM MVS Program Management, Advanced Facilities, GOFF input conventions.
//! OS linkage uses B_TEXT. XPLINK64 uses C_CODE64 with LE metadata.
//! Keep each TXT payload within one FB 80 record to avoid continuation cards.
use super::Linkage;
use apsis_core::cobol::Encoding;

fn card(kind: u8) -> [u8; 80] {
    let mut c = [0; 80];
    c[0] = 3;
    c[1] = kind << 4;
    c
}

fn symbol(kind: u8, id: u32, parent: u32, name: &str) -> Result<[u8; 80], String> {
    let mut c = card(0);
    c[3] = kind;
    c[4..8].copy_from_slice(&id.to_be_bytes());
    c[8..12].copy_from_slice(&parent.to_be_bytes());
    c[40] = u8::from(kind != 0);
    let bytes = Encoding::Ibm1047.encode(name)?;
    if bytes.is_empty() || bytes.len() > 8 {
        return Err("invalid GOFF symbol".into());
    }
    c[70..72].copy_from_slice(&(bytes.len() as u16).to_be_bytes());
    c[72..72 + bytes.len()].copy_from_slice(&bytes);
    Ok(c)
}

pub(super) fn deck(
    member: &str,
    text: &[u8],
    callable: bool,
    linkage: Linkage,
) -> Result<Vec<u8>, String> {
    if linkage == Linkage::Xplink64 {
        return xplink(member, text);
    }
    let mut bytes = Vec::new();
    bytes.extend(card(15)); // HDR
    let mut sd = symbol(0, 1, 0, member)?;
    sd[63] = if callable { 0x60 } else { 0x40 }; // RENT / REUS
    bytes.extend(sd);
    let mut ed = symbol(1, 2, 1, "B_TEXT")?;
    ed[24..28].copy_from_slice(
        &u32::try_from(text.len())
            .map_err(|_| "GOFF code too large")?
            .to_be_bytes(),
    );
    ed[61] = 3; // RMODE ANY (below 2 GiB)
    ed[63] = if callable { 0x0a } else { 2 }; // read-only when caller supplies storage
    ed[66] = 3; // doubleword alignment
    bytes.extend(ed);
    let mut ld = symbol(2, 3, 2, member)?;
    ld[60] = if linkage == Linkage::Os64 { 4 } else { 2 };
    ld[63] = 2; // executable
    ld[65] = 3; // library scope, standard OS linkage
    bytes.extend(ld);
    txt(&mut bytes, 2, text);
    bytes.extend(card(4)); // END, binder control statement selects ENTRY
    Ok(bytes)
}

fn txt(bytes: &mut Vec<u8>, id: u32, text: &[u8]) {
    for (i, payload) in text.chunks(56).enumerate() {
        let mut c = card(1);
        c[4..8].copy_from_slice(&id.to_be_bytes());
        c[12..16].copy_from_slice(&((i * 56) as u32).to_be_bytes());
        c[22..24].copy_from_slice(&(payload.len() as u16).to_be_bytes());
        c[24..24 + payload.len()].copy_from_slice(payload);
        bytes.extend(c);
    }
}

// XPLINK64 has a 16-byte entry-point marker, a per-function prolog area
// and a compilation unit descriptor. All internal offsets are self-relative.
// Only the two differences involving the LE startup symbol need relocation.
fn leaf(member: &str, body: &[u8]) -> Result<(Vec<u8>, u32), String> {
    let name = Encoding::Ibm1047.encode(member)?;
    let mut code = vec![0, 0xc3, 0, 0xc5, 0, 0xc5, 0, 0xf1];
    let length = 16 + body.len() as u32;
    code.extend(length.to_be_bytes());
    code.extend(8u32.to_be_bytes()); // leaf, zero DSA
    code.extend(body);
    let ppa1_size = (20 + name.len()).next_multiple_of(4) + 4;
    code.extend([2, 0xce, 0, 0]); // version, signature, saved register mask
    code.extend((ppa1_size as u32).to_be_bytes());
    code.extend([0x80, 0x80, 0, 0x81, 0, 2]); // 64-bit external, name, 2 words of parameters
    code.extend(length.to_be_bytes());
    code.extend((name.len() as u16).to_be_bytes());
    code.extend(name);
    code.resize(length as usize + ppa1_size - 4, 0);
    code.extend((-(length as i32)).to_be_bytes());

    let ppa2 = code.len() as u32;
    code.extend([3, 0, 0x22, 4]); // C interface, XPLINK64
    code.extend((-(ppa2 as i32)).to_be_bytes());
    code.extend(0u32.to_be_bytes());
    code.extend(24u32.to_be_bytes()); // service information offset
    code.extend([0, 0, 0, 0, 0x85, 0, 0, 0]);
    // No compile timestamp. Keep code generation deterministic.
    code.extend(Encoding::Ibm1047.encode("00000000000000000400")?);
    code.extend([0, 0]);
    Ok((code, ppa2))
}

fn relocation(target: u32, offset: u32, plus: u32, minus: u32, width: u8) -> [u8; 80] {
    let mut c = card(2);
    c[5] = 40; // two explicit, uncompressed 20-byte RLD items
    for (at, id, sign) in [(6, plus, 0), (26, minus, 2)] {
        c[at + 2] = sign;
        c[at + 4] = width;
        c[at + 8..at + 12].copy_from_slice(&id.to_be_bytes());
        c[at + 12..at + 16].copy_from_slice(&target.to_be_bytes());
        c[at + 16..at + 20].copy_from_slice(&offset.to_be_bytes());
    }
    c
}

fn xplink(member: &str, body: &[u8]) -> Result<Vec<u8>, String> {
    let (code, ppa2) = leaf(member, body)?;
    let mut bytes = Vec::new();
    let mut hdr = card(15);
    hdr[55] = 1;
    bytes.extend(hdr);
    let mut sd = symbol(0, 1, 0, member)?;
    sd[63] = 0x60;
    sd[65] = 1;
    bytes.extend(sd);
    let mut ed = symbol(1, 2, 1, "C_CODE64")?;
    ed[24..28].copy_from_slice(&(code.len() as u32).to_be_bytes());
    ed[41] = 0x80;
    ed[61] = 4;
    ed[63] = 8;
    ed[66] = 3;
    bytes.extend(ed);

    // The ninth EBCDIC byte of C_@@QPPA2 goes on a continuation card.
    let mut table = symbol(1, 3, 1, "C_@@QPPA")?;
    table[1] = 1;
    table[40] = 3;
    table[41] = 0x80;
    table[61] = 4;
    table[62] = 1;
    table[63] = 8;
    table[66] = 3;
    table[71] = 9;
    bytes.extend(table);
    let mut cont = card(0);
    cont[1] = 2;
    cont[3] = 0xf2;
    bytes.extend(cont);
    let mut part = symbol(3, 4, 3, ".&ppa2")?;
    part[27] = 8;
    part[40] = 3;
    part[41] = 0x20;
    part[63] = 1;
    part[65] = 1;
    part[66] = 3;
    bytes.extend(part);

    let mut base = symbol(2, 5, 2, ".BASE")?;
    base[47] = 9; // associated writable static part
    base[60] = 4;
    base[63] = 2;
    base[65] = 1;
    base[66] = 0x20;
    bytes.extend(base);
    let mut start = symbol(4, 6, 1, "CELQSTRT")?;
    start[60] = 4;
    start[65] = 4;
    bytes.extend(start);
    let mut entry = symbol(2, 7, 2, member)?;
    entry[19] = 16;
    entry[60] = 4;
    entry[63] = 2;
    entry[65] = 4;
    entry[66] = 0x20;
    bytes.extend(entry);
    let mut wsa = symbol(1, 8, 1, "C_WSA64")?;
    wsa[40] = 3;
    wsa[41] = 0x81;
    wsa[61] = 4;
    wsa[62] = 1;
    wsa[65] = 0x40;
    wsa[66] = 4;
    bytes.extend(wsa);
    let mut env = symbol(3, 9, 8, ".WSA")?;
    env[27] = 2;
    env[40] = 3;
    env[63] = 1;
    env[65] = 1;
    env[66] = 0x24;
    bytes.extend(env);
    txt(&mut bytes, 2, &code);
    txt(&mut bytes, 4, &u64::from(ppa2).to_be_bytes());
    bytes.extend(relocation(2, ppa2 + 4, 6, 5, 4));
    bytes.extend(relocation(4, 0, 5, 6, 8));
    bytes.extend(card(4));
    Ok(bytes)
}
