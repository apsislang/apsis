#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="/tmp/apsis_bench"
mkdir -p "$OUT"

cargo build --manifest-path "$ROOT/Cargo.toml" -p apsis-cli --release >/dev/null
APSIS="$ROOT/target/release/apsis"

measure() {
    local bin="$1"
    python3 -c '
import subprocess, time, sys
bin_path = sys.argv[1]
times = []
rc = None
for _ in range(3):
    t0 = time.perf_counter()
    p = subprocess.run([bin_path])
    dt = (time.perf_counter() - t0) * 1000.0
    times.append(dt)
    rc = p.returncode
times.sort()
print(f"{times[1]:.1f} ms (exit={rc})")
' "$bin"
}

for name in bench_lcg bench_hash_mix bench_arena bench_arena_32 bench_arena_256 bench_verified_index bench_transducer bench_ndjson; do
    echo "=== $name ==="
    "$APSIS" build "$ROOT/benches/${name}.apsis" -o "$OUT/${name}_apsis" >/dev/null
    clang++ -O3 -std=c++20 "$ROOT/benches/${name}.cpp" -o "$OUT/${name}_cpp"
    rustc -C opt-level=3 "$ROOT/benches/${name}.rs" -o "$OUT/${name}_rs"
    printf "  Apsis (zero-LLVM ARM64): %s\n" "$(measure "$OUT/${name}_apsis")"
    printf "  C++   (clang++ -O3):     %s\n" "$(measure "$OUT/${name}_cpp")"
    printf "  Rust  (rustc -O):        %s\n" "$(measure "$OUT/${name}_rs")"
done
