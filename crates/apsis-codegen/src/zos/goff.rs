//! IBM MVS Program Management, Advanced Facilities, GOFF input conventions.
//! One position-independent section, one B_TEXT element, one public label.
//! Keep each TXT payload within one FB 80 record to avoid continuation cards.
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

pub(super) fn deck(member: &str, text: &[u8], callable: bool) -> Result<Vec<u8>, String> {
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
    ld[60] = 2; // AMODE 31
    ld[63] = 2; // executable
    ld[65] = 3; // library scope, standard OS linkage
    bytes.extend(ld);
    for (i, payload) in text.chunks(56).enumerate() {
        let mut c = card(1);
        c[4..8].copy_from_slice(&2u32.to_be_bytes());
        c[12..16].copy_from_slice(&((i * 56) as u32).to_be_bytes());
        c[22..24].copy_from_slice(&(payload.len() as u16).to_be_bytes());
        c[24..24 + payload.len()].copy_from_slice(payload);
        bytes.extend(c);
    }
    bytes.extend(card(4)); // END, binder control statement selects ENTRY
    Ok(bytes)
}
