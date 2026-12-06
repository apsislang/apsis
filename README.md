# Apsis (`apsislang`)

**Website:** https://apsislang.org | **Extension:** `.apsis` | **License:** Apache-2.0 WITH LLVM-exception

**Apsis** is a statically typed, zero-garbage-collection, sovereign systems and intelligence programming language.

In orbital mechanics, an **apsis** marks the two extreme points of a single orbit:
- **Periapsis** — closest approach to bare silicon (`@profile(freestanding)`, bit-exact `@layout` MMIO registers, deterministic region arenas, static `@envelope(wcet, max_heap, watts)` bounds).
- **Apoapsis** — highest-altitude intelligence (compile-time shape-checked `Tensor` algebra, stateless `value_and_grad` autodiff, chain-canceling 3D `Pose[A -> B]` world models, and epistemic `Claim[T]` safety gates).

Apsis binds both extremes under one conserved mathematical type system—and compiles **without any C++, LLVM, Clang, or system linker dependency**.

---

## The Apsis Quartet (Core Static Guarantees)

| Pillar | Mechanism | What It Eliminates |
| :--- | :--- | :--- |
| **1. Value Exclusivity** | Mutable Value Semantics (`let`, `inout`, `take`) + Region/DMA `Arena`s + `task.scope` | Garbage collection pauses & Rust `'a` / `Pin` / `Send` lifetime virality |
| **2. Static Physics & Geometry** | Tier-1 `< 1 ms` solver for SI `unit`s, `Pose[From -> To]` frames, `Tensor` shapes & `@layout` bits | Unit-conversion crashes, inverted 3D transform matrices & 4-hour training shape panics |
| **3. Epistemic Provenance** | `Untrusted[T]` taint + `Claim[T]` -> `.verify(...)` gates + algebraic `with !Effect` capabilities | Prompt injection, hallucinated `!Actuator`/`!DB` calls & brittle test mocks (`apsis replay`) |
| **4. Linear Conservation** | Substructural `~Budget[Tokens, Time]` + `~Qubit` + `@envelope(wcet, max_heap, watts)` | Runaway tail latency/token spend, thermal throttling & quantum No-Cloning violations |

---

## Quickstart (`apsis` Zero-Dependency Sovereign Compiler)

Built in 100% pure Rust (`std` only—**zero external crates, zero LLVM, zero `ld`**):

```bash
# 1. Verify all 7 golden .apsis examples (~1.5 ms)
cargo run -p apsis-cli -- check examples

# 2. Run the end-to-end autodiff + epistemic gate + flight-recorder demo
cargo run -p apsis-cli -- run examples/06_autodiff_flight_demo.apsis --record /tmp/flight.apsislog

# 3. Replay recorded !Clock / !Sensor / !Infer effects bit-for-bit
cargo run -p apsis-cli -- replay /tmp/flight.apsislog examples/06_autodiff_flight_demo.apsis

# 4. Inspect 16-byte packed SoA ApsisIR + synthesized reverse-mode @grad_thrust_loss
cargo run -p apsis-cli -- ir examples/06_autodiff_flight_demo.apsis

# 5. Build & run a Zero-LLVM native macOS ARM64 executable (or --target linux-arm64 / wasm32)
cargo run -p apsis-cli -- build examples/07_native_arm64_fib.apsis -o /tmp/apsis_fib
/tmp/apsis_fib ; echo "Exit code: $?"   # -> 55

# 6. Run full compiler test suite
cargo test
```

---

## Implementation Status Matrix

| Subsystem | Status | Notes |
| :--- | :---: | :--- |
| Lexer, LL(k) Parser & Surface Grammar (`GRAMMAR.ebnf`) | ✅ Working | Structs, enums, traits/impls, `if/else`, `while`, `match`, closures, pipelines |
| MVS Exclusivity (`let`/`inout`/`take`) & `~` Linear Checker | ✅ Working | Catches overlapping `inout`, use-after-`take`, `~Qubit` cloning & leaks |
| Tier-1 Solver: SI `unit`s, `Pose[A -> B]` & `Tensor` Shapes | ✅ Working | `< 1 ms` Abelian unit solver, 3D frame chain-cancellation & `matmul` unification |
| Epistemic Gate (`Claim[T]` -> `.verify_or`) & `!Effect` Rows | ✅ Working | Blocks unverified `Claim`/`Untrusted` values from `!Actuator`/`!DB`/`!Net`/`!MMIO` |
| `@envelope(wcet, max_heap)` & Counterexample Contract Prover | ✅ Working | Rejects recursion/unbounded loops under `wcet` & prints `ensures` counterexamples |
| Packed 16-Byte `ApsisIR`, Autodiff & `Timeline` Replay VM | ✅ Working | `size_of::<IrOp>() == 16`, reverse-mode `grad_*`, `.apsislog` deterministic replay |
| Zero-LLVM Native Codegen (`macos-arm64`, `linux-arm64`, `wasm32`) | ✅ Working | Direct ARM64 encoder, Mach-O + SHA-256 ad-hoc signer, static ELF64 & `.wasm` |
| GPU Kernel Emitters (`PTX`, `SPIR-V`, `MSL`) & `std.nn` | 🚧 Stage 1 | Direct tiled tensor & `@shader` codegen without NVCC/LLVM |
| Self-Hosted `.apsis` Compiler (`apsis1` -> `apsis2`) & `apsis-smt` | 🗺️ Stage 2 | Fixed-point single ~15 MB static binary & full CDCL(T) SMT prover |

---

## Repository Layout

- **[docs/SPECIFICATION.md](docs/SPECIFICATION.md)** — Complete Apsis Language Specification
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — Sovereign Compiler Architecture, `ApsisIR`, & 3-Stage Zero-LLVM Self-Hosting Plan
- **[docs/GRAMMAR.ebnf](docs/GRAMMAR.ebnf)** — Formal LL(k) Surface Grammar
- **[docs/PITCH.md](docs/PITCH.md)** — Overview & Launch Narrative
- **[examples/](examples/)** — Canonical & runnable `.apsis` programs (`01` through `07`)
- **[crates/apsis-core/](crates/apsis-core/)** — Lexer, parser, Tier-1 algebraic/epistemic checker & counterexample contract prover
- **[crates/apsis-ir/](crates/apsis-ir/)** — Dense 16-byte SoA `ApsisIR`, reverse-mode autodiff & deterministic replay VM
- **[crates/apsis-codegen/](crates/apsis-codegen/)** — Zero-LLVM `aarch64`, Mach-O (+ SHA-256 signer), ELF64 & Wasm32 emitters
- **[crates/apsis-cli/](crates/apsis-cli/)** — `apsis` command-line compiler driver
