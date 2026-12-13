#[inline(never)]
fn lcg_work(iters: i64, seed: i64) -> i64 {
    let mut state = seed;
    let mut acc: i64 = 0;
    let mut i: i64 = 0;
    while i < iters {
        state = state.wrapping_mul(1103515245).wrapping_add(12345) & 2147483647;
        if (state & 1) == 0 {
            acc = acc.wrapping_add((state >> 3) & 255);
        } else {
            acc = acc.wrapping_sub((state >> 4) & 127);
        }
        i += 1;
    }
    acc & 127
}

fn main() {
    let iters = std::hint::black_box(200_000_000i64);
    let seed = std::hint::black_box(42i64);
    std::process::exit(lcg_work(iters, seed) as i32);
}
