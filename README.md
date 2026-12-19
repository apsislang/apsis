# Apsis (`apsislang`)

**Website:** https://apsislang.org | **Extension:** `.apsis` | **License:** Apache-2.0 WITH LLVM-exception

**Apsis** is a statically typed, zero-garbage-collection, sovereign systems and intelligence programming language.

In orbital mechanics, an **apsis** marks the two extreme points of a single orbit:
- **Periapsis** — closest approach to bare silicon (`@profile(freestanding)`, bit-exact `@layout` MMIO registers, deterministic region arenas, static `@envelope(wcet, max_heap, watts)` bounds).
- **Apoapsis** — highest-altitude intelligence (compile-time shape-checked `Tensor` algebra, stateless `value_and_grad` autodiff, chain-canceling 3D `Pose[A -> B]` world models, quantum `~Qubit` circuits, and epistemic `Claim[T]` safety gates).

Apsis binds both extremes under one conserved mathematical type system—and compiles across **CPU, GPU, Quantum, and WebAssembly without any C++, LLVM, Clang, NVCC, or system linker dependency**.

---

## The Apsis Quartet (Core Static Guarantees)

| Pillar | Mechanism | What It Eliminates |
| :--- | :--- | :--- |
| **1. Value Exclusivity** | Mutable Value Semantics (`let`, `inout`, `take`) + Region/DMA `Arena`s + `task.scope` | Garbage collection pauses & Rust `'a` / `Pin` / `Send` lifetime virality |
| **2. Static Physics & Geometry** | Tier-1 `< 1 ms` solver for SI `unit`s, `Pose[From -> To]` frames, `Tensor` shapes & `@layout` bits | Unit-conversion crashes, inverted 3D transform matrices & 4-hour training shape panics |
| **3. Epistemic Provenance** | `Untrusted[T]` taint + `Claim[T]` -> `.verify(...)` gates + algebraic `with !Effect` capabilities | Prompt injection, hallucinated `!Actuator`/`!DB` calls & brittle test mocks (`apsis replay`) |
| **4. Linear Conservation** | Substructural `~Budget[Tokens, Time]` + `~Qubit` + `@envelope(wcet, max_heap, watts)` | Runaway tail latency/token spend, thermal throttling & quantum No-Cloning violations |

---

## Mission-Critical Domains & Golden Examples

| Domain | What Apsis Verifies Statically | Runnable Examples |
| :--- | :--- | :--- |
| **Aerospace & Spaceflight** | `@profile(nasa_class_a)` / `ecss_cat_b` / `do178c_a`, `std.orbit` (vis-viva, Hohmann transfers, B-dot detumbling, CCSDS 133.0-B-2, CRC-16), radiation-hardened TMR voting, zero-heap WCET | [33_satellite_orbit_ccsds.apsis](examples/33_satellite_orbit_ccsds.apsis), [31_safety_medical_rail_space.apsis](examples/31_safety_medical_rail_space.apsis) |
| **Robotics & Autonomous Vehicles** | Chain-canceling 3D `Pose[Camera -> Body -> World]`, counterfactual MPC rollouts, `std.world` contact physics, `std.control` PID/rate limiters, `@profile(iso26262_d)` | [04_drone_mpc.apsis](examples/04_drone_mpc.apsis), [35_os_optim_world.apsis](examples/35_os_optim_world.apsis) |
| **Frontier AI & GPU Compute** | Static `Tensor` shapes, stateless 1st/2nd-order `grad`, `@shard(tp, dp)`, `i4`/`i2` quantization, direct NVIDIA PTX 8.0 / Metal / SPIR-V / WGSL kernels, `Claim[T]` epistemic gates & `~Budget` | [02_epistemic_triage.apsis](examples/02_epistemic_triage.apsis), [03_transformer_train.apsis](examples/03_transformer_train.apsis), [08_gpu_shader_kernel.apsis](examples/08_gpu_shader_kernel.apsis), [28_second_order_autodiff.apsis](examples/28_second_order_autodiff.apsis) |
| **Medical, BCI & Industrial Safety** | `@profile(iec62304_c)` / `en50128_sil4` / `iec61508_sil4`, thermal `@envelope(watts, max_temp)`, Hamming(7,4) ECC, real-time `std.dsp` (EMA, FIR, biquad IIR) | [31_safety_medical_rail_space.apsis](examples/31_safety_medical_rail_space.apsis), [39_dsp_net_and_ir_opt.apsis](examples/39_dsp_net_and_ir_opt.apsis) |
| **Bare-Metal Silicon & Kernels** | `@profile(freestanding)`, bit-exact `@layout` MMIO registers, lock-free SPSC rings, EDF RTOS scheduler, zero-heap `~Arena`, `std.net` | [01_uart_mmio.apsis](examples/01_uart_mmio.apsis), [38_baremetal_arm64_sync_arena_io.apsis](examples/38_baremetal_arm64_sync_arena_io.apsis) |
| **Post-Quantum, ZK & Quantum** | Constant-time `Secret[T]`, NIST FIPS 203 ML-KEM NTT, `@enclave` TEEs, BN254 R1CS ZK circuits, linear `~Qubit` OpenQASM 3.0 & `adjoint_*` | [14_pqc_and_envelopes.apsis](examples/14_pqc_and_envelopes.apsis), [26_zk_r1cs_circuit.apsis](examples/26_zk_r1cs_circuit.apsis), [05_quantum_vqe.apsis](examples/05_quantum_vqe.apsis) |

---

## Quickstart (`apsis` Zero-Dependency Sovereign Toolchain)

Install a prebuilt single binary (macOS ARM64, Linux `x86_64`, Linux `arm64`):

```bash
curl -fsSL https://apsislang.org/install.sh | sh
```

Or build from source in 100% pure Rust (`std` only—**zero external crates, zero LLVM, zero `ld`, zero `clang`, zero `nvcc`**):

```bash
# 1. Verify all 65 golden .apsis examples in parallel + run `@test`, `@bench`, `@fuzz` suites (~3 ms release)
cargo run -p apsis-cli -- check examples --lock
cargo run -p apsis-cli -- test examples
cargo run -p apsis-cli -- bench examples
cargo run -p apsis-cli -- fuzz examples
cargo run -p apsis-cli -- verify-codegen examples/65_clojure_and_polyglot_ten.apsis

# 2. Execute natively on your host CPU (zero-LLVM Mach-O ARM64 / ELF64 / PE32+)
cargo run -p apsis-cli -- run examples/45_native_println_strings.apsis --native

# 3. Execute bit-identically across 5 ISAs (VM, Linux x86_64, Windows PE32+, ARM64, RV64IMFD) with zero QEMU
cargo run -p apsis-cli -- run examples/47_selfhost_stage2_and_simd.apsis --target all

# 3. Build & run the Stage-1 bytecode & ARM64 demo natively on Apple Silicon
cargo run -p apsis-cli -- build examples/11_selfhost_bytecode_compiler.apsis -o /tmp/apsis_stage1
/tmp/apsis_stage1

# 4. Run 3D SE(3) Pose + counterfactual Drone MPC world-model rollouts
cargo run -p apsis-cli -- run examples/04_drone_mpc.apsis

# 5. Run exact 2^n quantum state-vector VQE simulation & emit OpenQASM 3.0 hardware circuit
cargo run -p apsis-cli -- run examples/05_quantum_vqe.apsis
cargo run -p apsis-cli -- build examples/05_quantum_vqe.apsis --target qasm3 -o /tmp/vqe.qasm

# 6. Run 2D Tensor grad_mse training + 2-bit DNA/SQL @literal validation + enum match
cargo run -p apsis-cli -- run examples/09_bio_sql_domains.apsis

# 7. Emit Zero-LLVM GPU Compute Kernels (NVIDIA PTX 8.0, Apple Metal, Vulkan SPIR-V 1.6, WebGPU WGSL)
cargo run -p apsis-cli -- build examples/08_gpu_shader_kernel.apsis --target ptx -o /tmp/spring.ptx
cargo run -p apsis-cli -- build examples/08_gpu_shader_kernel.apsis --target metal -o /tmp/spring.metal
cargo run -p apsis-cli -- build examples/08_gpu_shader_kernel.apsis --target spirv -o /tmp/spring.spv
cargo run -p apsis-cli -- build examples/08_gpu_shader_kernel.apsis --target wgsl -o /tmp/spring.wgsl

# 8. Generate the self-contained apsislang.org WebAssembly browser playground
cargo run -p apsis-cli -- playground -o /tmp/apsis_web

# 9. Run full compiler test suite & strict Clippy lints
cargo clippy --all-targets -- -D warnings && cargo test
```

---

## Zero-LLVM Native Benchmarks (Apple Silicon ARM64)

Reproducible via `bash benches/run_bench.sh` (median of 3 runs, bit-exact exit codes verified against Apple Clang 21 `clang++ -O3` and Rust 1.97 `rustc -C opt-level=3`):

| Workload | Apsis (Zero-LLVM ARM64) | `clang++ -O3` | `rustc -O` | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **`bench_lcg`** (200M-iter LCG + branchy accumulator) | **190.6 ms** | 191.7 ms | 192.8 ms | **#1 Fastest** — demanded-bits mask elimination + 4× `TST`/`UBFX`/`CSEL` unrolling beats both `clang++ -O3` & `rustc -O` |
| **`bench_hash_mix`** (200M-iter 64-bit LCG + branchless `CSEL`) | **192.2 ms** | 192.8 ms | 192.8 ms | **#1 Fastest** — 4× diamond loop unrolling + `TST`/`CSEL` fusion beats both `clang++ -O3` & `rustc -O` |
| **`bench_arena_32`** (2M scoped frames × 32, cross-fn reduce) | **41.5 ms** | 48.7 ms | 45.1 ms | **#1 Fastest** — batched `arena_push` coalescing + zero-heap linear `~Arena` beats both `rustc -O` & `clang++ -O3` |
| **`bench_verified_index`** (100M dynamic indirect lookups) | **25.6 ms** | 149.0 ms | 21.5 ms | **5.8× faster than `clang++ -O3`** (compile-time bounds proof + 4× unrolled 1-inst `ldr`) |
| **`bench_arena`** (2M scoped frames × 16, reverse XOR) | **21.0 ms** | 65.5 ms | 16.8 ms | **3.1× faster than `clang++ -O3`** (zero `malloc`/`free`) |
| **`bench_arena_256`** (500K frames × 256, cross-fn reduce) | **143.1 ms** | 130.8 ms | 132.9 ms | Zero-LLVM ARM64 within single-digit % of LLVM `-O3` |

---

## Implementation Status (honest)

Apsis **Stage-0 (pure-Rust seed compiler)** is **feature-complete** across 65 golden examples, 18 codegen targets, and 150+ automated tests (see [§13 Implementation Status](docs/SPECIFICATION.md#13-stage-0-implementation-status--extensions)); full Stage-1/2 self-hosting (`apsisc` written in Apsis) and hardware RDMA/MIPI drivers are the next major milestones.

### Front end & analysis

| Subsystem | Status | What actually exists |
| :--- | :---: | :--- |
| Lexer, parser, `apsis fmt` | ✅ | Clojure-style zero-allocation fused transducers (`drop_while` / `filter` / `map` / `take_while` -> `fold` / `sum` / `count` / `any` / `all`), pipe placeholder `as->` (`val \|> clamp(0, _, 100)`), immutable struct update spread (`.{ ..base, field: val }`, `E0214`) & `freeze(take draft)` (`transient` -> `persistent!`, `E0301`), array destructuring (`[a, b, ..] := arr`, `E0212`), flat `cond { ... }` expressions (`E0318`), Ada/Odin enum-indexed arrays (`[FlightPhase]i64` & `[.Variant: val, ...]`, `E0319`), Erlang-style MSB-first bitstring packing, destructuring & `match` patterns (`<<4:4, ihl:4, len:16>>`, `E0430`), D/Nim Uniform Function Call Syntax (UFCS `x.free_fn(...)` including `inout`), Julia-style broadcast dot-operators (`.+`, `.-`, `.*`, `./`, `E0213`) over fixed arrays & SROA SIMD structs, Dafny/Lean-4 `ghost calc { ... }` equational & inequality proof chains (`E0519`), verified `@simd` & `@unroll(N)` loop contracts (`E0520`), structs (`@soa` SIMD-lane validation `E0423`, inferred composite struct literals `.{ field: val }` `E0209`, struct destructuring `{ x, y } := pt`, `@endian(big \| little)` on `@layout` structs `E0429` + `bswap16`/`32`/`64`, field type/mutability checks), enum shorthand `.Variant` (`E0210`), Swift-style `guard cond else { ... }` (`E0315`) with SMT refinement, Zig-style `errdefer` (`E0316`), wrapping (`+%`/`-%`/`*%`) & saturating (`+\|`/`-\|`/`*\|`) arithmetic, labeled loops (`'outer: while`/`for` + `break`/`continue 'outer`, `E0317`), SMT-proven `unreachable()` (`E0517`), zero-cost SROA tuples (`(a, b)`, `(T1, T2)` return types, `t.0`/`t.1`, `(a, b) := expr` destructuring), default parameter values & named/reordered call arguments (`E0312`/`E0313`), `const fn` (`E0314` purity) & `comptime { ... }` compile-time evaluation, polymorphic `println`/`print`, native `!FS` POSIX file I/O (`fs_write_str`/`fs_read_len`/`fs_read_byte`/`fs_exists`/`fs_read_arena_u8`/`fs_write_arena_u32` via direct `SVC #0x80` on macOS ARM64 and `syscall` on Linux `x86_64`), & native `str_len`/`str_byte_at`/`str_eq`/`str_starts_with`/`str_contains`/`str_parse_i64` (including dynamic byte indexing across all 5 ISA targets), unary bitwise NOT (`~x`), character (`'A'`, `'\n'`) & hex/octal/binary (`0x`/`0o`/`0b`) literals, monomorphized generics (`type Pair[T]`, `fn f[T]`), enums (unit & payload), nominal `distinct` types (`E0207`), `Result[T, E]` / `Option[T]` with postfix `?` and V-style inline `or { ... }` blocks (`E0208`), compile-time `@embed_file("...")` asset embedding (`E0023`, zero runtime `!FS`), `@strict_unused` dead-local lint (`E0515`), module-level `@static_assert(cond)` (`E0516`), `trait`/`impl`/`where` conformance (`E0601`) & static method dispatch (including `inout self`), `if/else`, `while` (with `invariant` and `decreases`), statically bounded `for i in lo..hi` / `lo..=hi` and `for x in arr` array iteration (with `len(arr)`), `break`/`continue` (`E0311`, running `defer`s), compound arithmetic/bitwise/shift assignments (`+=`, `-=`, `*=`, `/=`, `&=`, `|=`, `^=`, `<<=`, `>>=`), mutable indexed arrays (`arr[i] = val`), exhaustive `match` statements and first-class `match` expressions with `if` arm guards, Or-patterns (`a | b`), and Range patterns (`lo..hi` / `lo..=hi`) (`E0310` on enums, `Result`, `Option`), closures, Zig-style linear-aware `defer` (runs on `return`, `?`, `break`, `continue`), and full Elixir/Gleam `|>` pipe operator (`x |> f()? |> g(y)?`). Formatter is indentation-based; `apsis check`, `apsis test`, `apsis bench`, and `apsis fuzz` run across all CPU cores via `std::thread::scope`. |
| MVS `let`/`inout`/`take`, Hylo projections & `~` linearity | ✅ | Rejects overlapping `inout` (including prefix `p` vs `p.x`, identical fields, and dynamic index aliasing `a[i]` vs `a[j]` while allowing disjoint `p.x`/`p.y` and `a[0]`/`a[1]`), Hylo-style zero-copy `inout s.field` & `inout arr[i]` mutable value projections across VM/ARM64/x86_64/RV64/Wasm32, use-after-`take`, `~T` copy/leak, and branch-inconsistent consumption. |
| SI units, `Pose[A -> B]` frames | ✅ | Abelian unit exponents and frame chain checks on scalars, `Pose`, `Point3`/`Vec3`. |
| Tensor shapes & `@shard` | ✅ (core) | Static shape & dtype checks across `matmul` (2D×2D, 2D×1D), `transpose`, `dot`, `elem_add`/`sub`/`mul`/`div`, `+`/`-`/`*` (including scalar scaling), `relu`/`softmax`/`gelu`/`silu`/`layer_norm`, `reduce_sum`/`mean`, assignment/return verification, and `@shard(tp: N, dp: M)` power-of-two SPMD mesh & divisibility checks (`E0424`). |
| `Claim[T]` / `Untrusted[T]` / `Secret[T]`, AURA, Austral & Koka effects | ✅ | Blocks unverified values from `!Actuator`/`!DB`/`!Net`/`!MMIO` and trusted assignments; propagates `Untrusted[T]` and `Secret[T]`; enforces constant-time `Secret[T]` isolation (rejects secret branches, memory indexing, variable-time `/` `%`, and non-secret leaks without `.declassify()`); discharges `!Effect` rows in `handle ... with`; Koka-style effect polymorphism (`fn f[T, !E](...) with !E`); academic AURA `@authorize(Role)` principal gates + linear `~Grant` tokens (`E0425`); and Austral zero-ambient-authority `import ... allow !Eff` / `allow !Pure` + `@no_ambient_effects` capability firewalls (`E0426`). |
| `@envelope(...)`, `@rate(hz)`, `@profile(...)`, `@enclave`, `@isr` & `@perceive` | ✅ (static) | Enforces `wcet` (acyclic call graph, `decreases`, no `dyn`, plus static cycle-count WCET estimator `E0416`), `max_heap: 0_B`, monotonic call-graph bounds for `watts`, `joules`, `max_temp`, `max_stack` (including `~Arena` frames), `max_tokens`, `@rate(hz)` loop periods (`E0414`), `determinism: strict` (`E0415`), certification profiles `@profile(freestanding)` (`E0420`), `@profile(do178c_a)` (avionics), `@profile(ecss_cat_b)` (ESA satellites), `@profile(nasa_class_a)` (NASA missions), `@profile(iso26262_d)` (automotive), `@profile(iec62304_c)` (medical), `@profile(en50128_sil4)` (rail), and `@profile(iec61508_sil4)` (industrial/factories/labs) (`E0421`), `@enclave` TEE isolation (`E0422` + `E0403`), `@isr(irq: N)` hardware interrupt service routines (`E0427`), and `@perceive` zero-copy epistemic sensor streams (`E0428`, requiring `!Sensor` + `Claim[...]` return). |
| Contract checking (`requires`/`ensures`), `invariant`, `ghost` proofs, `@lemma`, `apsis repair` & refinement subtypes (`in lo..=hi`) | ✅ | Automated `omega` (weighted difference logic `u - v >= c`), `grind` (path-sensitive branch case-splitting across `if/else` & `guard`), and `cc` (congruence closure `a == b => f(a) == f(b)`) prover + modular `@lemma` proof import inside zero-cost `ghost` witnesses + interactive `proof_hole()` context/goal inspection (`E0518`) + sound nonlinear/BV interval abstract interpretation (branch & match-guard refinement, guard clauses, Hoare `while ... invariant` propagation, compositional inter-procedural `ensures` bound propagation, `x * x >= 0`, `x & mask`, `x % m`, `clamp`/`clamp_i64`/`clamp_f64`, unbounded domains) + SMT-LIB2 (`QF_NRA`) exporter (`apsis smt`) & optional `APSIS_Z3=1` Z3 subprocess bridge + inter-procedural call-site `requires` precondition checking (`E0507`) + static array bounds verification (`E0508`) + AdaCore SPARK-inspired AoRTE divide-by-zero (`E0509`), integer/shift overflow (`E0511`), loop `decreases` termination (`E0512`), zero-cost static `assert(...)` (`E0513`), contradictory `requires` & DO-178C strict dead-branch detection (`E0514`), true pre-state `old(x)` in `ensures`, and `@depends(...)` explicit & implicit information-flow non-interference contracts (`E0510`) + JADE-inspired linear scoped `~Tx` transactions (`std.tx`) + static refinement subtype verification (`E0503`) + static `type` `invariant { ... }` (`E0504`) & `while ... invariant` (`E0506`) + first-class `ghost` proofs (`E0505`, 100% zero-op IR erasure) + `apsis verify-codegen` / `apsis build --prove-codegen` O3 byte-determinism & multi-ISA machine-code semantic equivalence prover + `apsis repair [--apply]` & `@synthesize` + bounded counterexample sampler (`E0501`). |
| `@literal` (`dna`, `rna`, `sql`, `ip`/`ipv6`, `hex`, `uuid`, `json`, `semver`, `regex`, `smiles`), `apsis bindgen`, `apsis lift`, `apsis.lock` | ✅ | Packs 2-bit DNA/RNA, 16-byte UUID, IPv4/IPv6 CIDR, hex bytes, and validates RFC 8259 JSON, SemVer 2.0, SQL, `regex"..."` (`E0610`), and chemical `smiles"..."` (`E0611`) syntax at compile time; C importer handles `#define`, `typedef struct`, prototypes; `apsis lift <file.c \| binary> [--verify]` lifts pure C11 functions or Mach-O ARM64 / ELF64 (ARM64 & `x86_64`) executables to `.apsis` without Clang/LLVM and proves equivalence against `ApsisIR` VM & in-repo emulators. |
| `std.*` imports, `apsis test`, `apsis watch`, `apsis diff`, `apsis snap`, `apsis repl`, `apsis doc`, `apsis audit`, `apsis lsp` | ✅ | Embedded `std.units`, `std.space`, `std.math`, `std.bits`, `std.crypto` (constant-time `ct_select`/`ct_eq_mask`/`rotl64`/`rotr64`, NIST FIPS 203 ML-KEM $q=3329$ Barrett & NTT butterfly, linear `~SecretBuf` zeroize), `std.orbit` (vis-viva, Hohmann transfer, B-dot detumbling, eclipse power, CCSDS 133.0-B-2 & CRC-16-CCITT), `std.safety` (TMR voter, Hamming(7,4) ECC, Modbus CRC-16, watchdog), `std.control` (PID, rate limiter, deadband, hysteresis), `std.os` (page alignment, lock-free SPSC ring-buffer index math, EDF RTOS deadline comparator, priority ceiling), `std.optim` (stateless `sgd_step`, `momentum_v`, `adamw_m`/`v`/`step`, `clip_grad`, `warmup_lr`), `std.world` (spring-damper, contact impulse, Coulomb friction, Verlet integration, AABB overlap), `std.db` (64-bit hash mixer, B-tree fanout, MVCC visibility, WAL header packing, Bloom probes), `std.arrow` (64-byte SIMD padding, validity bitmaps, slice lengths), `std.ui` (zero-GC layout, hit-testing, RGBA8888, GPU SDF), `std.fin`, `std.bio`, `std.chem` (CHNO molecular weight, Lipinski Ro5, ideal gas law, pH/pOH), `std.core` (freestanding `min`/`max`/`abs`/`sign`/`div_ceil`/`is_pow2`/`next_pow2`), `std.dist` (Raft + CRDTs), `std.nn` (activations, losses, sub-byte `i4`/`i2` pack/unpack & affine dequant), `std.arena` (8-byte alignment, capacity & utilization math), `std.vec` (zero-GC growable linear `~Arena` buffer ops: `vec_sum`/`max`/`min`/`dot`/`find`/`reverse`/`fill`), `std.sync` (seqlock consistency, exponential backoff, barriers), `std.io` (ZigZag/varint wire framing, RFC 1071 16-bit checksum fold), `std.dsp` (real-time EMA, 3-tap FIR, biquad IIR, zero-crossing, RMS), `std.net` (IPv4 CIDR subnetting, TCP flags, `hton16`/`hton32`), `std.quantum`; module-level `const` evaluation & folding; SHA-256 & FIPS 202 SHA3-256/SHAKE-256, Proof-Carrying Binaries (`apsis build --cert` / `apsis verify-cert`), C11/Swift/JNI FFI headers (`--emit-header`), `apsis audit [--json]`, Merkle-tree AST proof snapshots (`apsis snap` / `apsis diff`), interactive `apsis repl`, proof-aware Markdown `apsis doc`; `apsis-lsp` provides diagnostics, symbol-aware hover, go-to-definition, document symbols (including `impl` methods), completions, and formatting. |

### Execution & runtime

| Subsystem | Status | Notes |
| :--- | :---: | :--- |
| `ApsisIR` + optimizer + effect specialization + `@layout` + `grad_*`/`grad2_*`/`adjoint_*` | ✅ | First- and second-order reverse-mode autodiff (`grad_*`, `grad2_*` = $\partial^2 f/\partial x^2$, `value_and_grad_*` returning `(val, deriv)` tuples) across CPU, Wasm & GPU; automatic reversible & quantum `adjoint_*` inverse synthesis; VM-backed Compile-Time Function Evaluation (CTFE) for `const fn` / `comptime`; active algebraic `@rewrite` strength reduction (`x * 2^k -> x << k`, `x * 2 -> x + x`, `x + 0 -> x`, `x - x -> 0`, bitwise & boolean/self-comparison folding), exact-dominance Loop-Invariant Code Motion (LICM), intra-block store-to-load forwarding, global immutable constant-slot propagation, unused-slot Dead-Store Elimination (DSE), Common Subexpression Elimination (CSE), pure leaf + multi-block RPO function inlining, constant-trip-count & 4× dynamic loop unrolling, CFG constant-branch folding (`BranchIf` -> `Jump` + dead-branch pruning), CFG jump-threading, Poletto-Sarkar linear-scan register allocation with register-promoted `mut` local slots (`x19..=x28` + leaf `x12..=x15`/`x1..=x7` on ARM64, `rbx`/`r12..=r15` on `x86_64`, `s1..=s11` on RV64), ARM64 `MADD`/`FMADD`/`UBFX`/branchless `CSEL` if-conversion + 128-bit NEON `FADD.2D`/`FSUB.2D`/`FMUL.2D` pairing + 128-bit `LDP`/`STP` pairing + bottom-tested loop rotation, x86_64 branchless `CMOVcc` diamond if-conversion, RV64D hardware `FMADD.D` fusion, module-level Dead-Function Elimination (`prune_unreachable_functions`), `handle ... with { ... }` specialization; `@layout(bits: N)` bitfields; SROA flat scalar `struct`s (`std.simd` `Vec4`) & tuples; zero-heap tagged `Result`/`Option` (`?`) & payload `enum`s; zero-cost `distinct` types; zero-op erased `ghost`/`assert` proofs; linear `~PrivacyBudget`; and unit `enum match`. |
| Interpreter VM, `.apsislog` replay, `~Arena`, `~Task`/`~Chan` & handlers | ✅ | Tamper-evident SHA-256 hash-chained `.apsislog` deterministic replay of `!Clock`/`!Sensor`/`!Infer`, dynamic `handle ... with { ... }`, linear `~Arena` bump/reset regions, and colorless OS-thread structured concurrency (`task_spawn`/`task_join`/`task_cancel`/`task_race`/`task_par_sum`/`task_yield`, bounded/unbounded `~Chan`, `chan_try_send`, `chan_select2`). |
| Tensors, FlashAttention, MXFP4, SE(3) poses, drone rollout | ✅ | `matmul`, `transpose`, `flash_attention`, `tensor_rms_norm`/`softmax`/`gelu`/`silu`, OCP `mxfp4_quant_dequant`, `grad_mse`, SE(3) poses, and counterfactual rollouts in VM. |
| Quantum state-vector simulator, OpenQASM 3 | ✅ (core) | Exact $2^n$ state-vector simulator with ancilla disentanglement trapping; OpenQASM 3.0 emitter supports `h`/`x`/`y`/`z`/`s`/`t`/`rx`/`ry`/`rz`/`cx`/`cz` gates, computed constant angles, and true recursive subcircuit inlining. |
| `@crystallize` | ✅ (core) | Fits linear or quadratic ridge-regularized student kernels with finite-sample split-conformal quantile (`q_hat`) intervals, rejects poorly-fitting traces, and falls back on OOD inputs. |

### Code generation — verification level per target

| Target | Verified by | Notes |
| :--- | :--- | :--- |
| `macos-arm64` | **Native execution** in tests | Int + IEEE-754 `f64` (NaN-safe compares), calls, branches, loops, stack arrays, zero-heap `~Arena`/`~Place`/`~Budget`, deterministic `~Task`/`~Chan`, `@layout` bitfields, `verify_or`/`.sanitize`, `handle ... with`, `stdout` via `_write`. Self-signed Mach-O. |
| `ios-arm64` | **Mach-O header & `PLATFORM_IOS` verified in tests** (not executed on device) | Shares ARM64 codegen with `macos-arm64`; emits Apple iOS 17+ `LC_BUILD_VERSION` (`PLATFORM_IOS = 2`) Mach-O + `--emit-header` for Swift/UIKit bridging. |
| `android-arm64` | **ELF64 `EM_AARCH64` header verified in tests** (shares `linux-arm64` kernel ABI) | Zero-libc Android AArch64 ELF64 (`SYS_write`/`SYS_exit`) + `--emit-header` for Android NDK/JNI bridging. |
| `linux-arm64` | **Executed in Linux VM (Colima)** in differential tests | Shares ARM64 codegen with `macos-arm64`; Linux ELF64 `SYS_write`/`SYS_exit` verified identically against VM and `macos-arm64`. |
| `linux-x86_64` | **Executed in an in-repo `x86_64` + SSE2 emulator** (+ QEMU/Colima differential tests) | Int + SSE2 IEEE-754 `f64` (NaN-safe `ucomisd`), `f64_to_i64`, stack arrays, zero-heap `~Arena`/`~Place`/`~Budget`, deterministic `~Task`/`~Chan`, `@layout` bitfields, `verify_or`/`.sanitize`, `handle ... with`, Linux `SYS_write`/`SYS_exit`. |
| `windows-x86_64` | **Executed in an in-repo `x86_64` + SSE2 PE32+ emulator** | Shares x86_64 codegen with `linux-x86_64`; emits and executes zero-linker Windows PE32+ (`MZ`/`PE\0\0`, `0x8664`, `0x020B`) `.exe` (int, SSE2 FP64 autodiff, NaN compares, guarded `match`, `while invariant`, CCSDS/CRC-16). |
| `freestanding-riscv64` | **Executed in an in-repo RV64IMFD emulator** | Full RV64IMFD: recursion, loops, IEEE-754 `f64` (NaN-safe compares, autodiff, `f64_to_i64`/`i64_to_f64`), zero-heap `~Arena`/`~Place`/`~Budget`, deterministic `~Task`/`~Chan`, `@layout` bitfields, `verify_or`/`.sanitize`, `handle ... with`. |
| `wasm32` | **Executed in V8 (Node)** in tests (skipped if `node` absent) | Loops, branches, recursion, `f64`, autodiff output, linear-memory `~Arena`/`~Place`/`~Budget`, deterministic `~Task`/`~Chan`, `@layout` bitfields, `verify_or`, `handle ... with`. |
| `wasip1` | **Executed in V8 (Node) with `wasi_snapshot_preview1` shim** in tests | Standalone WASI Preview 1 (`wasm32-wasip1`) binary exporting `memory` + `_start`, importing `wasi_snapshot_preview1::{fd_write, proc_exit}` for real `print_str`/`print_i64` stdout and exit codes (runs in `wasmtime`/`wasmer`). |
| `metal` | **Compiled with Apple `metal` compiler** (`xcrun -sdk macosx metal`, `clang++` fallback) | Straight-line & multi-block control-flow kernels (`if/else`, `while`, bitwise/`@layout`, calls, `verify_or`) lowered to structured `while`/`switch`; `f64` lowered to `float`. |
| `ptx` | **Assembled with NVIDIA `ptxas -arch=sm_90`** (when available) | Straight-line & multi-block control-flow kernels (`$BB_` branches, loops, bitwise/`@layout`, `call.uni`, `verify_or`). |
| `spirv` | **Validated with Khronos `spirv-val --target-env vulkan1.3`** (when available) | `@shader` kernels emit runnable Vulkan 1.3 `GLCompute` entry points (`LocalSize 64 1 1`, `GlobalInvocationId`, `StorageBuffer` bindings in descriptor set 0) with structured `OpLoopMerge`/`OpSwitch` CFG & bitwise/`@layout` ops; non-kernel modules emit `Linkage` libraries. |
| `wgsl` | **Structural unit tests** | `@shader` kernels emit WebGPU WGSL 1.0 `@compute @workgroup_size(64)` entry points with `@group(0) @binding(N)` storage buffers, structured `loop { switch (_bb) { ... } }` CFG, bitwise/`@layout`, `verify_or` `select`, and helper calls; `f64`/`i64` lowered to `f32`/`i32`. |
| `linux-riscv64` | **Executed via ELF64 loader + Linux `ecall` (`SYS_write`/`SYS_exit`) in RV64IMFD emulator** | Verifies `ELF64` (`EM_RISCV`), `PT_LOAD` mapping at `0x10000`, `_start` -> `main`, `f64` autodiff, `~Task`/`~Chan`, `print_str`/`print_i64` stdout via `SYS_write`, and `SYS_exit`. |
| `freestanding-arm64` | **Executed in an in-repo AArch64 emulator** | Full ARMv8-A + FP64 bare-metal reset stub (`bl main` + `wfi`): recursion, loops, IEEE-754 `f64` (NaN-safe `fcmp`, autodiff, `f64_to_i64`/`i64_to_f64`), zero-heap `~Arena`/`~Budget`, erased `ghost` proofs, tagged-scalar payload `enum`s, and `match` expressions. |
| `qasm3` | Text output + structural unit tests | Supports `h`/`x`/`y`/`z`/`s`/`t`/`rx`/`ry`/`rz`/`cx`/`cz`, recursive subcircuits, and synthesized `adjoint_*` inverses. |
| `qir` | QIR 1.0 Base Profile unit tests | Direct QIR 1.0 Base Profile `.ll` emitter (`__quantum__qis__*`, `entry_point`, `required_num_qubits`/`results`, `!llvm.module.flags`) with recursive subcircuit inlining & zero LLVM dependency. |
| `r1cs` | **Witness-verified & tamper-tested in unit tests** | Compiles pure Apsis functions directly to Groth16/Plonk-ready BN254 $F_r$ R1CS arithmetic circuits (`--target r1cs`) with built-in witness generator & verifier. |

### Not implemented yet

- **Self-hosting.** `examples/10` and `examples/11` are ordinary Apsis programs that compute ARM64 instruction words; they are *not* a compiler written in Apsis. Stage 1/2 in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) remain plans.
- Multi-threaded OS-thread spawning (`pthread`/`clone`) in standalone zero-libc native binaries (`~Task`/`~Chan` currently run on real OS threads in the VM and lower deterministically to zero-libc structured calls + `~Arena` FIFO channels on native/Wasm), plus broader `std.*` coverage.

---

## Repository Layout

- **[docs/TOUR.md](docs/TOUR.md)** — Quick Tour of Apsis (syntax, `comptime`, SMT, units, effects, CLI)
- **[docs/SPECIFICATION.md](docs/SPECIFICATION.md)** — Complete Apsis Language Specification
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — Sovereign Compiler Architecture, `ApsisIR`, & 3-Stage Zero-LLVM Self-Hosting Plan
- **[docs/GRAMMAR.ebnf](docs/GRAMMAR.ebnf)** — Formal LL(k) Surface Grammar
- **[docs/PITCH.md](docs/PITCH.md)** — Overview & Launch Narrative
- **[editors/vscode/](editors/vscode/)** — VS Code Extension (TextMate grammar + LSP configuration)
- **[selfhost/](selfhost/)** — Stage-1 self-hosted Apsis lexer & ARM64 ELF64 compiler written in pure `.apsis` (`lexer.apsis` + `compiler.apsis`)
- **[examples/](examples/)** — Canonical & runnable `.apsis` programs (`01` through `61`)
- **[crates/apsis-core/](crates/apsis-core/)** — Lexer, parser, formatter, `@literal`, C11 `bindgen`, `apsis.lock`, Tier-1 & `apsis-smt`
- **[crates/apsis-ir/](crates/apsis-ir/)** — 16-byte SoA `ApsisIR`, optimizer (CTFE, LICM, strength reduction, CSE, DSE), autodiff, `@crystallize`, quantum sim & replay VM
- **[crates/apsis-codegen/](crates/apsis-codegen/)** — Zero-LLVM `aarch64` (linear-scan regalloc + int/FP64/stdout), `x86_64`, Mach-O, ELF64, PE32+, Wasm32, PTX, Metal, SPIR-V, WGSL, R1CS, OpenQASM 3, QIR 1.0 & Mach-O/ELF64 binary lifter
- **[crates/apsis-wasm/](crates/apsis-wasm/)** — Zero-dependency WebAssembly bridge (`cdylib`) for in-browser checking, SMT verification & VM execution
- **[crates/apsis-cli/](crates/apsis-cli/)** — `apsis` CLI driver (`check`, `test`, `run --native`, `run --target all`, `build`, `lsp`, `fmt`, `repl`, `playground`)
