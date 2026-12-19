#[inline(never)]
fn run_transducer(iters: i64, seed: i64) -> i64 {
    let total = (0..iters)
        .skip_while(|&x| x < 16)
        .filter(|&x| ((((x.wrapping_mul(2654435761) as u64) >> 16) as i64 ^ seed) & 1) == 0)
        .map(|x| (x.wrapping_mul(2246822519) ^ (x >> 7)) & 65535)
        .fold(0i64, |acc, y| acc.wrapping_add(y));
    total & 127
}

fn main() {
    let iters = std::hint::black_box(200_000_000i64);
    let seed = std::hint::black_box(42i64);
    std::process::exit(run_transducer(iters, seed) as i32);
}
