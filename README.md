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

## Quickstart (`apsis` Zero-Dependency Sovereign Toolchain)

Built in 100% pure Rust (`std` only—**zero external crates, zero LLVM, zero `ld`, zero `clang`, zero `nvcc`**):

```bash
# 1. Verify all 11 golden .apsis examples + run `@test` suite (~2 ms)
cargo run -p apsis-cli -- check examples --lock
cargo run -p apsis-cli -- test examples

# 2. Build & run the Stage-1 self-hosted bytecode & ARM64 compiler natively on Apple Silicon
cargo run -p apsis-cli -- build examples/11_selfhost_bytecode_compiler.apsis -o /tmp/apsis_stage1
/tmp/apsis_stage1

# 3. Run 3D SE(3) Pose + counterfactual Drone MPC world-model rollouts
cargo run -p apsis-cli -- run examples/04_drone_mpc.apsis

# 3. Run exact 2^n quantum state-vector VQE simulation & emit OpenQASM 3.0 hardware circuit
cargo run -p apsis-cli -- run examples/05_quantum_vqe.apsis
cargo run -p apsis-cli -- build examples/05_quantum_vqe.apsis --target qasm3 -o /tmp/vqe.qasm

# 4. Run 2D Tensor grad_mse training + 2-bit DNA/SQL @literal validation + enum match
cargo run -p apsis-cli -- run examples/09_bio_sql_domains.apsis

# 5. Emit Zero-LLVM GPU Compute Kernels (NVIDIA PTX 8.0, Apple Metal, Vulkan SPIR-V 1.6)
cargo run -p apsis-cli -- build examples/08_gpu_shader_kernel.apsis --target ptx -o /tmp/spring.ptx
cargo run -p apsis-cli -- build examples/08_gpu_shader_kernel.apsis --target metal -o /tmp/spring.metal
cargo run -p apsis-cli -- build examples/08_gpu_shader_kernel.apsis --target spirv -o /tmp/spring.spv

# 6. Generate the self-contained apsislang.org WebAssembly browser playground
cargo run -p apsis-cli -- playground -o /tmp/apsis_web

# 7. Run full compiler test suite & strict Clippy lints
cargo test
```

---

## Implementation Status Matrix

| Subsystem | Status | Notes |
| :--- | :---: | :--- |
| Lexer, LL(k) Parser, `apsis fmt` & `GRAMMAR.ebnf` | ✅ Working | Structs, enums, traits/impls, `if/else`, `while`, `match`, closures, pipelines |
| MVS Exclusivity (`let`/`inout`/`take`) & `~` Linear Checker | ✅ Working | Catches overlapping `inout`, use-after-`take`, `~Qubit` cloning & leaks |
| Tier-1 Solver: SI `unit`s, `Pose[A -> B]` & `Tensor` Shapes | ✅ Working | `< 1 ms` Abelian unit solver, 3D frame chain-cancellation & `matmul` unification |
| Compile-Time `@literal` Packers, `apsis bindgen` & `apsis.lock` | ✅ Working | 2-bit `dna`/`rna`, `sql`, `ip`, `hex`, Zero-Clang C11 header importer & lockfile |
| Epistemic Gate (`Claim[T]`), `!Effect` Rows & `@crystallize` | ✅ Working | Blocks unverified `Claim` from `!Actuator`/`!DB` + conformal OOD fast-path distillation |
| `@envelope(wcet, max_heap)` & Symbolic/Counterexample SMT | ✅ Working | Difference-logic transitivity, `@rewrite` soundness & concrete `ensures` counterexamples |
| Packed 16-Byte `ApsisIR`, Optimizer, Autodiff & Replay VM | ✅ Working | Constant folding + `@rewrite` + DCE, `grad_*` / `grad_mse`, `.apsislog` replay |
| Quantum Simulator (`std.quantum`) & OpenQASM 3.0 (`qasm3`) | ✅ Working | Exact $2^n$ complex state-vector sim, ancilla disentanglement trap & OpenQASM 3.0 |
| Embedded `std.*`, Multi-File `import` & `apsis test`/`init` | ✅ Working | `std.units`, `std.space`, `std.nn`, workspace `.apsis` loader & `@test` runner |
| Zero-LLVM CPU, Bare-Metal & Wasm (`macos-arm64`, `linux-arm64`, `linux-x86_64`, `linux-riscv64`, `freestanding-*`, `wasm32`) | ✅ Working | Multi-page Mach-O + GOT `stdout`, ARM64/x86_64/RV64IM ELF64, raw firmware `.bin`, `.wasm` |
| Zero-LLVM GPU Emitters (`PTX` 8.0, `Metal`, `SPIR-V` 1.6) | ✅ Working | Direct `@shader` & `@grad_*` emission without NVCC, LLVM, or `glslang` |
| Editor Tooling (`apsis lsp`) & Wasm Playground (`apsis playground`) | ✅ Working | Stdio JSON-RPC 2.0 LSP server + zero-CDN interactive `.wasm` browser bundle |
| Full Stage-2 Fixed-Point Self-Hosting (`apsis2 == apsis3`) | 🚧 Stage 2 | Seeded in `examples/10_selfhost_compiler_seed.apsis` |

---

## Repository Layout

- **[docs/SPECIFICATION.md](docs/SPECIFICATION.md)** — Complete Apsis Language Specification
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — Sovereign Compiler Architecture, `ApsisIR`, & 3-Stage Zero-LLVM Self-Hosting Plan
- **[docs/GRAMMAR.ebnf](docs/GRAMMAR.ebnf)** — Formal LL(k) Surface Grammar
- **[docs/PITCH.md](docs/PITCH.md)** — Overview & Launch Narrative
- **[examples/](examples/)** — Canonical & runnable `.apsis` programs (`01` through `10`)
- **[crates/apsis-core/](crates/apsis-core/)** — Lexer, parser, formatter, `@literal`, C11 `bindgen`, `apsis.lock`, Tier-1 & `apsis-smt`
- **[crates/apsis-ir/](crates/apsis-ir/)** — 16-byte SoA `ApsisIR`, optimizer, autodiff, `@crystallize`, quantum sim & replay VM
- **[crates/apsis-codegen/](crates/apsis-codegen/)** — Zero-LLVM `aarch64` (int+FP64+stdout), `x86_64`, Mach-O, ELF64, Wasm32, PTX, Metal, SPIR-V & OpenQASM 3
- **[crates/apsis-cli/](crates/apsis-cli/)** — `apsis` CLI driver, JSON-RPC 2.0 LSP server & Wasm playground bundler
