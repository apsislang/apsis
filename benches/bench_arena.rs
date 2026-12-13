#[inline(never)]
fn frame_step(seed: i64) -> i64 {
    let mut a: Vec<i64> = Vec::with_capacity(16);
    let mut s = seed;
    for _ in 0..16 {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223) & 65535;
        a.push(s);
    }
    let mut total: i64 = 0;
    for j in 0..16 {
        total = total.wrapping_add((a[j] ^ a[15 - j]).wrapping_add(j as i64));
    }
    total
}

fn main() {
    let frames = std::hint::black_box(2_000_000i64);
    let mut acc: i64 = 0;
    for f in 0..frames {
        acc = acc.wrapping_add(frame_step(f + 1));
    }
    std::process::exit((acc & 127) as i32);
}
