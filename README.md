# Apsis (`apsislang`)

**Website:** https://apsislang.org | **Extension:** `.apsis` | **License:** Apache-2.0 WITH LLVM-exception

**Apsis** is a statically typed, zero-garbage-collection, sovereign systems and intelligence programming language.

In orbital mechanics, an **apsis** marks the two extreme points of a single orbit:
- **Periapsis** — closest approach to bare silicon (`@profile(freestanding)`, bit-exact `@layout` MMIO registers, deterministic region arenas, static `@envelope(wcet, max_heap, watts)` bounds).
- **Apoapsis** — highest-altitude intelligence (compile-time shape-checked `Tensor` algebra, stateless `value_and_grad` autodiff, chain-canceling 3D `Pose[A -> B]` world models, and epistemic `Claim[T]` safety gates).

Apsis binds both extremes under one conserved mathematical type system—and compiles across **CPU, GPU, and WebAssembly without any C++, LLVM, Clang, NVCC, or system linker dependency**.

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

Built in 100% pure Rust (`std` only—**zero external crates, zero LLVM, zero `ld`, zero `nvcc`**):

```bash
# 1. Verify all 9 golden .apsis examples + populate content-addressed apsis.lock (~1.5 ms)
cargo run -p apsis-cli -- check examples --lock

# 2. Run 2D Tensor grad_mse training + 2-bit DNA/SQL @literal validation + enum match
cargo run -p apsis-cli -- run examples/09_bio_sql_domains.apsis

# 3. Record & deterministically replay !Clock / !Sensor / !Infer flight logs bit-for-bit
cargo run -p apsis-cli -- run examples/06_autodiff_flight_demo.apsis --record /tmp/flight.apsislog
cargo run -p apsis-cli -- replay /tmp/flight.apsislog examples/06_autodiff_flight_demo.apsis

# 4. Build Zero-LLVM native CPU executables (macos-arm64, linux-arm64, linux-x86_64, wasm32)
cargo run -p apsis-cli -- build examples/08_gpu_shader_kernel.apsis -o /tmp/apsis_spring
/tmp/apsis_spring ; echo "Exit code: $?"   # -> 8 (native ARM64 IEEE-754 f64 autodiff!)

# 5. Emit Zero-LLVM GPU Compute Kernels (NVIDIA PTX 8.0, Apple Metal, Vulkan SPIR-V 1.6)
cargo run -p apsis-cli -- build examples/08_gpu_shader_kernel.apsis --target ptx -o /tmp/spring.ptx
cargo run -p apsis-cli -- build examples/08_gpu_shader_kernel.apsis --target metal -o /tmp/spring.metal
cargo run -p apsis-cli -- build examples/08_gpu_shader_kernel.apsis --target spirv -o /tmp/spring.spv

# 6. Generate the self-contained apsislang.org WebAssembly browser playground
cargo run -p apsis-cli -- playground -o /tmp/apsis_web

# 7. Format code, start stdio JSON-RPC 2.0 LSP server, or run full test suite
cargo run -p apsis-cli -- fmt examples --check
cargo test
```

---

## Implementation Status Matrix

| Subsystem | Status | Notes |
| :--- | :---: | :--- |
| Lexer, LL(k) Parser, `apsis fmt` & `GRAMMAR.ebnf` | ✅ Working | Structs, enums, traits/impls, `if/else`, `while`, `match`, closures, pipelines |
| MVS Exclusivity (`let`/`inout`/`take`) & `~` Linear Checker | ✅ Working | Catches overlapping `inout`, use-after-`take`, `~Qubit` cloning & leaks |
| Tier-1 Solver: SI `unit`s, `Pose[A -> B]` & `Tensor` Shapes | ✅ Working | `< 1 ms` Abelian unit solver, 3D frame chain-cancellation & `matmul` unification |
| Compile-Time `@literal` Packers & `apsis.lock` Cache | ✅ Working | 2-bit packed `dna"..."` / `rna"..."`, `sql"..."`, `ip"..."`, `hex"..."` + FNV-128 lockfile |
| Epistemic Gate (`Claim[T]`), `!Effect` Rows & `@crystallize` | ✅ Working | Blocks unverified `Claim` from `!Actuator`/`!DB` + conformal OOD fast-path distillation |
| `@envelope(wcet, max_heap)` & Counterexample Prover | ✅ Working | Rejects recursion/unbounded loops under `wcet` & prints `ensures` counterexamples |
| Packed 16-Byte `ApsisIR`, Autodiff, 2D Tensors & Replay VM | ✅ Working | `size_of::<IrOp>() == 16`, `grad_*` + `grad_mse` + `apply_adamw`, `.apsislog` replay |
| Zero-LLVM CPU & Wasm Backends (`macos-arm64`, `linux-arm64`, `linux-x86_64`, `wasm32`) | ✅ Working | Native ARM64 int + IEEE-754 `f64`, Mach-O + SHA-256 signer, x86_64/ARM64 ELF64, `.wasm` |
| Zero-LLVM GPU Emitters (`PTX` 8.0, `Metal`, `SPIR-V` 1.6) | ✅ Working | Direct `@shader` & `@grad_*` emission without NVCC, LLVM, or `glslang` |
| Editor Tooling (`apsis lsp`) & Wasm Playground (`apsis playground`) | ✅ Working | Stdio JSON-RPC 2.0 LSP server + zero-CDN interactive `.wasm` browser bundle |
| Self-Hosted `.apsis` Compiler (`apsis1` -> `apsis2`) & Full `apsis-smt` | 🗺️ Stage 2 | Fixed-point single ~15 MB static binary & full CDCL(T) SMT prover |

---

## Repository Layout

- **[docs/SPECIFICATION.md](docs/SPECIFICATION.md)** — Complete Apsis Language Specification
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — Sovereign Compiler Architecture, `ApsisIR`, & 3-Stage Zero-LLVM Self-Hosting Plan
- **[docs/GRAMMAR.ebnf](docs/GRAMMAR.ebnf)** — Formal LL(k) Surface Grammar
- **[docs/PITCH.md](docs/PITCH.md)** — Overview & Launch Narrative
- **[examples/](examples/)** — Canonical & runnable `.apsis` programs (`01` through `09`)
- **[crates/apsis-core/](crates/apsis-core/)** — Lexer, parser, formatter, `@literal` packers, `apsis.lock`, Tier-1 checker & contract prover
- **[crates/apsis-ir/](crates/apsis-ir/)** — Dense 16-byte SoA `ApsisIR`, reverse-mode autodiff, `@crystallize` & replay VM
- **[crates/apsis-codegen/](crates/apsis-codegen/)** — Zero-LLVM `aarch64` (int+FP64), `x86_64`, Mach-O, ELF64, Wasm32, PTX, Metal & SPIR-V emitters
- **[crates/apsis-cli/](crates/apsis-cli/)** — `apsis` CLI driver, JSON-RPC 2.0 LSP server & Wasm playground bundler
