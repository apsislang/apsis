#[inline(never)]
fn reduce_vec(a: &[i64], n: usize) -> i64 {
    let mut sum: i64 = 0;
    for j in 0..n {
        sum = sum.wrapping_add(a[j] ^ a[(n - 1) - j]);
    }
    sum
}

#[inline(never)]
fn run_frame(seed: i64) -> i64 {
    let mut a: Vec<i64> = vec![0i64; 32];
    let mut s = seed;
    for i in 0..32 {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        a[i] = s & 65535;
    }
    reduce_vec(&a, 32)
}

fn main() {
    let frames = std::hint::black_box(2_000_000i64);
    let mut acc: i64 = 0;
    for f in 0..frames {
        acc = acc.wrapping_add(run_frame(f + 1));
    }
    std::process::exit((acc & 127) as i32);
}
