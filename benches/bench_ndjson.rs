#[inline(never)]
fn scan_ndjson_swar(words: i64, seed: i64) -> i64 {
    let lo_ones: u64 = 0x0101_0101_0101_0101;
    let hi_bits: u64 = 0x8080_8080_8080_8080;
    let nl_pat: u64 = 10 * lo_ones;
    let qt_pat: u64 = 34 * lo_ones;
    let cl_pat: u64 = 58 * lo_ones;

    let mut state = seed as u64;
    let mut matches: u64 = 0;
    let mut i = 0i64;
    while i < words {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let w = (state & 0x7F7F_7F7F_7F7F_7F7F) ^ 2459565876494606882;

        let x_nl = w ^ nl_pat;
        let m_nl = x_nl.wrapping_sub(lo_ones) & (!x_nl & hi_bits);

        let x_qt = w ^ qt_pat;
        let m_qt = x_qt.wrapping_sub(lo_ones) & (!x_qt & hi_bits);

        let x_cl = w ^ cl_pat;
        let m_cl = x_cl.wrapping_sub(lo_ones) & (!x_cl & hi_bits);

        let comb = ((m_nl | m_qt | m_cl) >> 7) & lo_ones;
        let cnt = (comb.wrapping_mul(lo_ones) >> 56) & 15;
        matches = matches.wrapping_add(cnt);
        i += 1;
    }
    (matches & 127) as i64
}

fn main() {
    let words = std::hint::black_box(16_000_000i64);
    let seed = std::hint::black_box(1337i64);
    std::process::exit(scan_ndjson_swar(words, seed) as i32);
}
