# Tour of Apsis

**Apsis** is a zero-dependency, memory-safe, formally verified systems programming language that compiles directly to **25 native CPU, Solana sBPF, Linux Kernel eBPF, Ethereum EVM, PolkaVM/zkVM, GPU, WebAssembly, Quantum, and Zero-Knowledge targets** — with no LLVM, no C toolchain, and zero external crate dependencies, backed by dual independent `.apc` proof-certificate kernels.

---

## 1. Quick Start

```bash
# Verify types, units, effects, and SMT contracts
apsis check examples/44_named_args_defaults_bitnot.apsis

# Execute natively on your host CPU (Mach-O ARM64 / ELF x86_64 / PE x86_64)
apsis run examples/45_native_println_strings.apsis --native

# Compare the VM with Linux x86_64, Windows x86_64/ARM64 and all three bare-metal targets
apsis run examples/47_selfhost_stage2_and_simd.apsis --target all

# Build a Windows ARM64 executable and a bare-metal x86_64 payload
apsis build examples/47_selfhost_stage2_and_simd.apsis --target windows-arm64 -o simd.exe
apsis build examples/47_selfhost_stage2_and_simd.apsis --target freestanding-x86_64 -o simd.bin

# Run @test functions
apsis test examples
```

---

## 2. Variables, Tuples, Named & Default Arguments

```apsis
fn thrust_impulse(force: i64, duration: i64 = 10, scale: i64 = 1) -> i64 {
    return force * duration * scale
}

fn bounds(a: i64, b: i64) -> (i64, i64) {
    if a <= b { return (a, b) }
    return (b, a)
}

fn main() -> i64 with !IO {
    (lo, hi) := bounds(42, 7)
    imp := thrust_impulse(scale: 2, force: hi) // named + reordered + default duration=10
    println("Impulse:")
    println(imp + lo)
    return 0
}
```

---

## 3. Compile-Time Execution (`const fn` & `comptime`)

Pure `const fn` functions (verified effect-free with `E0314`) are evaluated at compile time by the `ApsisIR` CTFE pass and folded directly into native constants:

```apsis
const fn factorial(n: i64) -> i64 {
    if n <= 1 { return 1 }
    return n * factorial(n - 1)
}

fn main() -> i64 {
    return comptime { factorial(5) } // folded to literal 120
}
```

---

## 4. Exhaustive `match`, Guards, Or-Patterns & Ranges

```apsis
enum FlightPhase { PreLaunch, Ascent, Orbit, Reentry }

fn classify(temp: i64, phase: FlightPhase) -> i64 {
    band := match temp {
        -50..0 => 1,
        0 | 100 => 2,
        1..100 => 3,
        101..=500 => 4,
        _ => 5,
    }
    mode := match phase {
        FlightPhase.PreLaunch | FlightPhase.Orbit => 10,
        FlightPhase.Ascent | FlightPhase.Reentry => 90,
    }
    return band + mode
}
```

---

## 5. Formal Verification: Dual-Kernel `.apc` Proofs, Quantifiers, Universal Retries & Fleet Skew

Apsis ships a sound, certificate-producing deductive verification suite directly on executable `.apsis` source code:
- **Deductive Hoare Prover (`apsis prove`):** Proves `requires` / `ensures` (`E0501`), bounded `forall(lo, hi, |i| P)` & `exists(lo, hi, |i| P)` quantifiers, recursive & loop `decreases` termination (`E0512`), `@idempotent` exact-once transitions (`E0526`), and SPARK-class Absence of Runtime Errors (`E0503`–`E0524`), emitting `.apc` proof certificates checked by **two independent ~350-LOC kernels** (`prove::kernel` in Rust and `selfhost/proof_kernel.apsis` in native ARM64).
- **Universal Concurrent Retry & Fault Model Checker (`apsis model`):** Exhaustively explores multi-actor concurrent retries, RF retransmissions, cell-handover replays, and mid-flight timeouts (`@step`, `@fault`, `@replay`) across spaceflight CCSDS FARM-1, aviation/ATC CPDLC, SIL-4 rail ERTMS/ETCS, IEC 62304 medical pumps, and enterprise EFT payments.
- **Rolling-Deploy Version-Skew Analyzer (`apsis impact`):** Proves Liskov Behavioral Subtyping (`requires_old ⊢ requires_new`, `ensures_new ⊢ ensures_old`) and wire compatibility across independently deployed service fleets.

```apsis
@verified
fn sorted4_max(a: Array[i64, 4]) -> i64
    requires forall(0, 3, |i| a[i] <= a[i + 1])
    ensures |r| forall(0, 4, |k| a[k] <= r) && exists(0, 4, |k| a[k] == r)
{
    return a[3]
}
```

---

## 6. Physical Units, Reference Frames & Algebraic Effects

- **Dimensional units:** `unit m`, `unit s`, `100_m / 10_s` (incompatible dimensions rejected statically with `E0101`).
- **Coordinate frames:** `space World`, `space Body` (mismatched frames rejected statically).
- **Algebraic effects:** `fn log() with !IO { ... }` — pure functions cannot call effectful functions.
- **Constant-time secrets:** `Secret[i64]` cannot branch or leak to `!IO` (`E0406`).

---

## 7. Standard Library Modules (50 Modules)

Importable with `import std.<module>` (with optional Austral capability firewalls `allow !Pure`):
`std.units`, `std.space`, `std.math`, `std.bits`, `std.core`, `std.stats`, `std.interval`, `std.vec`, `std.ascii`, `std.hex`, `std.utf8`, `std.csv`, `std.decimal`, `std.text` (6.5 GB/s 64-bit SWAR scanners), `std.arena` (proved generational handles), `std.simd`, `std.nn`, `std.optim`, `std.quantum`, `std.crypto`, `std.bytes`, `std.calendar`, `std.time`, `std.io`, `std.sync`, `std.os`, `std.net`, `std.db` (zero-GC MVCC & O(1) live queries), `std.arrow`, `std.dsp`, `std.world`, `std.control`, `std.ui`, `std.chem`, `std.fin`, `std.bio`, `std.dist`, `std.orbit`, `std.safety`, `std.bpf`, `std.chain`, `std.tx`, `std.enterprise`, `std.aviation`, `std.launch`, `std.recovery`, `std.ev`, `std.robotics`, `std.rail`, `std.medical`.

[Example 77](../examples/77_booster_ev_robotics.apsis) combines byte decoding and monotonic timestamps with reusable booster maintenance, EV energy budgets and a simulated robot arm. Run its boundary tests and check the contracts with the proof kernel.

```sh
apsis test examples/77_booster_ev_robotics.apsis
apsis prove examples/77_booster_ev_robotics.apsis --strict
```

[Example 78](../examples/78_hex_utf8_stream.apsis) decodes mixed-case hex digits with `hex_byte`. Start `utf8_step` at zero and carry its result across chunks. A positive state means the character needs more bytes. A negative state signals invalid input. Call `utf8_complete` at the end to catch a truncated character.

### Reading a daily sensor log

[Example 80](../examples/80_daily_readings.apsis) reads `21,99,23` and returns the median, `23`. It combines five standard modules.

| Module | What to use |
| --- | --- |
| `std.calendar` | Use `date_valid` for Gregorian dates in years 1–9999. February 29 is valid in 2000 and invalid in 1900. |
| `std.interval` | Test whether a timestamp falls inside a window with `interval_contains`. The start is inclusive and the end exclusive, so adjacent windows never count a reading twice. |
| `std.csv` | Start `csv_step` at zero and carry its state across chunks. A separator returns zero, a record ending returns five and malformed input returns −1. Check `csv_complete` at end of input. |
| `std.decimal` | Use `decimal_pair` for two ASCII digits. For longer unsigned fields, start `decimal_u32_step` at zero, require a nonempty field and reject −1 for invalid digits or overflow. |
| `std.stats` | Use `median3_i64` for the middle reading, `mean3_i32` for a mean rounded toward zero and `spread3_i32` for the difference between maximum and minimum. |

### Selecting individual functions

Imports from the same module combine. You can call `read_le32` without importing its internal helpers. Each import's effect restrictions apply to its helpers too.

```apsis
import std.bytes.{read_le32}
import std.bytes.{read_be24, sign_extend24}
import std.time.{ticks_elapsed32}

fn main() -> i64 {
    stamp := read_le32(254, 255, 255, 255)
    if ticks_elapsed32(3, stamp) > 5 { return 0 }
    return sign_extend24(read_be24(255, 255, 254))
}
```

The clock wraps from 4,294,967,295 to zero. The sample is five ticks old and decodes to −2. [Example 79](../examples/79_selective_imports_and_telemetry.apsis) also checks half-turn ties and UTF-8 continuation counts.

For a small buffer of readings, `vec_sort` performs stable insertion sort in place. On ascending data, `vec_lower_bound` and `vec_upper_bound` give the start and exclusive end of a run of equal values. `vec_binary_search` returns the first match or −1. See [Example 54](../examples/54_fs_vec_and_neon_simd.apsis).

---

## 8. Editor Support

- **LSP server:** `apsis lsp`
- **Formatter:** `apsis fmt`
- **VS Code extension:** see [editors/vscode/](../editors/vscode/package.json)
