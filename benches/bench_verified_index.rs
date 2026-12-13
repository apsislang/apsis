#[inline(never)]
fn verified_walk(table: &[i64], iters: i64, seed: i64) -> i64 {
    let mut idx = (seed & 15) as usize;
    let mut acc: i64 = 0;
    let mut i: i64 = 0;
    while i < iters {
        let val = table[idx];
        acc = acc.wrapping_add(val);
        idx = ((val ^ i) & 15) as usize;
        i += 1;
    }
    acc & 127
}

fn main() {
    let mut t = vec![0i64; 16];
    for k in 0..16i64 {
        t[k as usize] = (k * 7 + 3) & 15;
    }
    let iters = std::hint::black_box(100_000_000i64);
    let seed = std::hint::black_box(5i64);
    std::process::exit(verified_walk(&t, iters, seed) as i32);
}
