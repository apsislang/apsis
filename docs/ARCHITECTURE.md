# Apsis Compiler Architecture & Sovereign Self-Hosting Plan

**Website:** https://apsislang.org  
**Toolchain Binaries:** `apsis` (Unified Single-Binary Toolchain), `apsisd` (Distillation Daemon), `apsis-lsp` (IDE Server)

This document specifies the compiler architecture, **ApsisIR** multi-level intermediate representation, two-tier verification engine, zero-GC runtime, and the **3-Stage Sovereign Bootstrap Plan** that takes Apsis from a fast zero-dependency Rust seed (`Stage 0`) to a **100% self-hosted, zero-LLVM, zero-C++ single static binary (`Stage 2`)**.

---

## 1. Why Zero-LLVM Sovereignty Matters

Relying permanently on LLVM + MLIR + Clang + Z3 locks a language into **~5 million lines of external C++**, 400+ MB compiler binaries, slow release compile times, fragile C++ ABI churn, and scalar pointer-aliasing assumptions built for 1990s C/C++.

Apsis takes a **pragmatic-then-sovereign** approach (modeled on Go's self-hosting transition and Zig's native backend architecture, extended to GPUs and formal verification):

1. **MVS Eliminates 80% of LLVM's Complexity:** Because `let` and `inout` guarantee non-overlapping exclusivity by construction, every Apsis slice, struct, and tensor view is provably `noalias` from birth—eliminating the massive pointer-disambiguation machinery required by C/C++ compilers.
2. **Flat Index-Based `ApsisIR` Replaces C++ MLIR:** Instead of heap-allocated C++ MLIR objects, `ApsisIR` stores multi-level operations (high-level `tensor`, `space`, `world`, `quantum`, and low-level `ssa` / `mach`) in cache-resident Struct-of-Arrays (`@soa`) `u32` tables inside deterministic `Arena`s—achieving multi-dialect fusion at **10x–20x higher throughput** than C++ MLIR.
3. **Direct CPU, GPU & Linker Emission:** Machine instruction formats (`aarch64`, `x86_64`, `riscv64`, `wasm32`), GPU compute targets (`SPIR-V`, NVIDIA `PTX`, Apple `MSL`, WebGPU `WGSL`), and executables (`Mach-O`, `ELF`, `PE/COFF`, raw firmware images) are emitted directly by Apsis without invoking `llvm`, `nvcc`, `clang`, or system `ld`.

---

## 2. Target Sovereign Compiler Pipeline (`apsisc`)

```text
+-------------------------------------------------------------------------------+
|                         APSIS SOURCE FILES (*.apsis)                          |
+---------------------------------------+---------------------------------------+
                                        |
                                        v
+-------------------------------------------------------------------------------+
| 1. INCREMENTAL FRONTEND (Red-Green Query Graph + Built-In C11 Header Parser)  |
|    - Lossless CST Lexer & LL(k) Recursive-Descent Parser (< 1M LOC/sec)       |
|    - Deterministic Bytecode VM for `@literal` (`dna"..."`, `sql"..."`, etc.)  |
|    - Native `@import_c` C11 Preprocessor/Parser (zero `libclang` dependency)  |
+---------------------------------------+---------------------------------------+
                                        |
                                        v
+-------------------------------------------------------------------------------+
| 2. TYPE, CAPABILITY & TWO-TIER VERIFICATION ENGINE                            |
|    - MVS Exclusivity (`let`, `inout`, `take`), `Place` & Structured Tasks     |
|    - Substructural Linearity (`~Budget`, `~Qubit`) & Evidence-Passing Effects |
|    - Epistemic Provenance Tracker (`Untrusted[T]` -> `Claim[T]` -> `.verify`)|
|    - Tier-1 Native Algebraic Solver (< 1ms): SI Units, `Pose[A->B]`, Shapes   |
|    - Tier-2 Native `apsis-smt` Solver: CDCL(T), E-Graphs, BitVectors, Cache   |
+---------------------------------------+---------------------------------------+
                                        |
                                        v
+-------------------------------------------------------------------------------+
| 3. MULTI-LEVEL `ApsisIR` ENGINE (Flat `@soa` Arena Tables + Verified E-Graphs)|
|    - High-Level Ops: Functional `value_and_grad`, `adjoint`, `@shard` SPMD    |
|    - Mid-Level Ops: Tiled Tensor/SIMD Loops, `@rewrite` Domain Kernel Fusion  |
|    - Envelope Pass: Static `@envelope(wcet, max_heap, watts)` Proof Generator |
+-------------------+---------------------------------------+-------------------+
                    |                                       |
          [apsis dev / apsis test]                [apsis build --release]
                    |                                       |
                    v                                       v
+-------------------------------------+   +-------------------------------------+
| 4A. SINGLE-PASS FAST CODEGEN        |   | 4B. OPTIMIZING SOVEREIGN BACKENDS   |
|    - Linear-Scan Register Allocator |   |    - SSA Graph-Coloring RegAlloc    |
|    - Representation Polymorphization|   |    - CPU: `aarch64`/`x86_64`/`rv64` |
|    - In-Place Mach-O / ELF Patching |   |    - GPU: Direct `PTX`/`SPIR-V`/`MSL`|
|    - < 25ms Incremental Edit-to-Run |   |    - QPU: OpenQASM 3 / QIR Emitter  |
+-------------------+-----------------+   +-----------------+-------------------+
                    \                                       /
                     v                                     v
+-------------------------------------------------------------------------------+
| 5. BUILT-IN ZERO-DEPENDENCY LINKER & `libapsis_rt`                            |
|    - Direct Mach-O, ELF, PE/COFF, Wasm & Freestanding Firmware Image Writer   |
|    - Zero-Copy Unified DMA Arenas, < 40us Token Masking, `Timeline` Replay    |
+-------------------------------------------------------------------------------+
```

---

## 3. Core Compiler Subsystems

### 3.1 Incremental Query Frontend & Zero-Clang C Interop
* **Signature-Firewall Caching:** Function signatures, effect rows, and `@envelope` contracts are hashed independently from function bodies. Editing a function body re-checks and binary-patches only that single symbol.
* **Built-In C11 Header Engine (`@import_c`):** Like Zig's `aro` philosophy, Apsis includes a compact (~20k LOC) C preprocessor and declaration parser directly inside `apsisc`, parsing system headers (`<sys/mman.h>`, hardware SDK headers, POSIX, Win32) on any host OS without shipping a 150 MB Clang binary.

### 3.2 Two-Tier Verification Engine & Sovereign `apsis-smt`
1. **Tier-1 Deterministic Algebraic Solver (`< 1 ms`):**
   * **SI Units (`unit`):** Represents unit dimensions as canonical integer exponent vectors ($\mathbb{Z}^7$ base SI + user `unit` dimensions) over a free Abelian group. Multiplication adds vectors; division subtracts; equality is `O(1)` vector comparison.
   * **Spatial Frames (`Pose[From -> To]`):** Models coordinate frames as objects in a groupoid. `Pose[B -> C] * Pose[A -> B]` reduces to `Pose[A -> C]`; `Pose[A -> B].inverse()` yields `Pose[B -> A]`.
   * **Affine Tensor Shapes & Intervals:** Discharges symbolic dimension equalities (`[B, Seq, H * D]`) and constant range bounds via built-in Presburger/interval normalization.
2. **Sound Deductive Prover (`apsis prove`), Dual `.apc` Proof Kernels, `apsis model` & `apsis impact`:**
   * **Exact-Integer VCGen & CDCL(LIA) + 1-Step Farkas Synthesis (`crates/apsis-core/src/prove/`):** Symbolically generates exact machine-width overflow, division, shift, array-bound, bounded `forall`/`exists`, recursive `decreases`, `@idempotent`, and `requires`/`ensures` obligations. Every proved obligation emits a linear/cutting-plane/McCormick `.apc` certificate checked by **two independent ~350-LOC kernels** (`prove::kernel` in Rust and `selfhost/proof_kernel.apsis` + `apsisc prove -o cert.apc` in pure self-hosted Apsis), cached per function by content-addressed semantic hash (`ca:<sha256>` in `.apsis-proof/`).
   * **Concurrent Retry & Fault Explorer (`apsis model` & `selfhost/protocol_model.apsis`):** TLA+-class bounded BFS directly on executable `.apsis` `@protocol_state` / `@step` / `@fault` / `@replay` code across spaceflight CCSDS FARM-1, ATC CPDLC, SIL-4 rail ETCS, medical bolus lockouts, and enterprise EFT fencing.
   * **Rolling-Deploy Version-Skew Verifier (`apsis impact`):** Proves Liskov Behavioral Subtyping (`requires_old ⊢ requires_new`, `ensures_new ⊢ ensures_old`) and wire compatibility across multi-service upgrades.

### 3.3 Multi-Level `ApsisIR` (Zero-C++ Successor to MLIR)
`ApsisIR` captures the one great idea of MLIR (preserving high-level domain semantics like tensors, coordinate spaces, and quantum gates before lowering to loops and registers) while discarding C++ MLIR's heavy object model:
* **Dense `@soa` Representation:** Every IR instruction is a fixed 16-byte packed record (`opcode: u16`, `type_id: u16`, `flags: u16`, `arity: u16`, `lhs: u32`, `rhs_or_extra: u32`) indexed by `OpId(u32)`. A 100,000-instruction module occupies **1.6 MB**—fitting entirely inside L2 CPU cache.
* **Unified `grad` & `adjoint` Transform:** Reverse-mode autodiff (`value_and_grad`) and quantum uncomputation (`adjoint` / `with_ancilla`) share the exact same structured DAG-transposition pass on pure `ApsisIR` regions before tiled loop lowering.
* **Direct Accelerator Codegen without LLVM/NVCC:**
  * **NVIDIA GPUs:** Emits `PTX` ISA (`mma.sync`, `cp.async.bulk` TMA, warp shuffles) directly from tiled `ApsisIR` tensor loops and loads via the stable CUDA Driver API (`libcuda.so`).
  * **Vulkan / AMD / Intel / Mobile GPUs:** Emits binary `SPIR-V` words directly (~4k LOC emitter).
  * **Apple Silicon:** Emits `Metal` compute/graphics kernels directly into `MTLDevice` pipelines.
  * **Web & Edge:** Emits `Wasm` SIMD bytecode + `WGSL` directly.

### 3.4 Native Instruction Selection & Built-In Linker
* **Declarative `@layout` Encoders:** CPU machine encoders (`aarch64` fixed 32-bit words, `x86_64` REX/VEX/EVEX variable bytes, `riscv64` RV64GC/RVV) are generated from verified `@layout` bitfield tables.
* **Dual Register Allocator:**
  * **Dev Mode (`apsis dev`):** Single-pass backward linear-scan register allocator + Mach-O/ELF in-place code-cave binary patching (`< 25 ms` incremental rebuilds).
  * **Release Mode (`apsis build --release`):** SSA-based global value numbering, e-graph equality saturation (`@rewrite`), SIMD loop vectorization, `@envelope(wcet)` cycle bounding, and coalescing graph-coloring register allocation.
* **Zero-Dependency Native Linker:** Directly writes executable Mach-O (`macOS`), ELF (`Linux` / bare-metal), PE/COFF (`Windows`), and UF2/raw binary images, supporting cross-compilation to any target out of the box from a single ~15 MB `apsis` binary.

---

## 4. Zero-GC Runtime (`libapsis_rt`) & `apsisd` Daemon

1. **Zero-Cost Freestanding Core:** Pure `@profile(freestanding)` kernels link `0 KB` of OS runtime; embedded systems link `< 32 KB` modular slices selected strictly by active `with !Effect` rows.
2. **AOT Constrained Decoding (`< 40 µs`/token):** Compiles `enum`/`type` schemas and range refinements into static pushdown/DFA tables in `.rodata` to mask invalid LLM logits during `infer[T]`.
3. **Unified Zero-Copy DMA Arenas:** Maps `Unified` arenas onto hardware-coherent shared pages (`MTLBuffer`, Linux `dma-buf`, Grace Hopper coherent memory) so `@perceive` sensor frames, `Tensor` inference, and `@shader` rendering share zero-copy pointers.
4. **`Timeline` Deterministic Flight Recorder:** Captures compact binary traces of `!Sensor`, `!Infer`, `!Clock`, and `!Net` effects so `apsis replay` reproduces field bugs bit-for-bit.
5. **Conformal-Guarded `apsisd` Crystallization:** Distills verified `@crystallize` traces into native SIMD/MLP fast-paths swapped via lock-free RCU, guarded by `< 1 µs` conformal OOD detection and mandatory `.verify(...)` epistemic checks.

**Stage-3 implementation (`crates/apsis-rt`, pure `std`):**

| Module | Role |
| :--- | :--- |
| `dma` | Page-aligned DMA arenas and wait-free SPSC frame rings; consumers lease frames as borrowed slices (zero-copy) |
| `csi2` | MIPI CSI-2 packet layer: SEC-DED header ECC, CRC-16 footers, RAW8/10/12/14 packing, streaming depacketizer into ring slots |
| `lidar` | Velodyne VLP-16 datagram decoder with azimuth interpolation and per-rotation ring slots received in place |
| `v4l2` | Linux V4L2 `MMAP` streaming capture over kernel DMA buffers (`std`-linked libc ioctls) |
| `perceive` | `@perceive(source: ...)` binding, source specs (`sim:`, `csi2:`, `v4l2:`, `udp:`) and `Claim[Frame]` integrity confidence |
| `rdma::wire` | RoCEv2 / InfiniBand BTH, RETH, AETH, ImmDt, ICRC, LRH and VCRC |
| `rdma::qp` | Software RC HCA: queue-pair state machine, PSNs, segmentation, rkey checks, ACK/NAK/RNR and go-back-N |
| `rdma::fabric` | In-process loopback fabric with loss injection; RoCEv2 over UDP sockets |
| `rdma::collective` / `rdma::shard` | `tp × dp` meshes, ring and halving-doubling schedules, α-β costing, bucket overlap, RDMA executor, `@shard` planning |
| `rcu` / `drift` / `apsisd` | Epoch-based RCU, split/online conformal calibration, power-martingale drift alarm, daemon, line protocol and Prometheus export |

`apsis perceive`, `apsis shard`, and `apsis daemon` (also shipped as the standalone `apsisd` binary) expose these from the unified CLI.

---

## 5. Three-Stage Sovereign Bootstrap Roadmap (30 Months)

### Stage 0: Pure-Rust Seed Compiler (`apsis0`, Months 1–8 — Zero C++/LLVM)
* **Goal:** Prove the language ergonomics, type system, and live verification loop rapidly without C++/LLVM build bloat.
* **M1–M3 (Walking Skeleton — Bootstrapped in Repo):** Zero-dependency Rust lexer, LL(k) parser, AST, and Tier-1 Algebraic & Epistemic Checker (`unit` Abelian solver, `Pose[A -> B]` frame checker, MVS `inout`/`take` & `~` linearity checker, `Claim[T]` epistemic gate checker, `apsis check` CLI + Wasm playground build).
* **M4–M8 (Runnable Seed):** `ApsisIR` interpreter + pure-Rust native codegen (`aarch64`/`x86_64`) with Mach-O/ELF writer, `Arena` memory, `@layout` MMIO, structured `infer` grammar masking, and optional SMT-LIB2 Z3 subprocess pipe for Tier-2 contracts.
* **Stage 0 Exit Milestone:** Boot a `@profile(freestanding)` Apsis kernel on `aarch64` QEMU and run end-to-end verified `Claim[T]` + `Pose` robotics control loops with zero LLVM/C++ installed.

### Stage 1: Self-Hosted Compiler Frontend & `ApsisIR` (`apsis1`, Months 9–18)
* **Goal:** Rewrite the compiler in `.apsis` itself (`apsis0` compiles `apsis1`) and bring up GPU tensor autodiff.
* **M9–M13:** Port lexer, parser, red-green incremental query engine, MVS/linearity checker, Tier-1 solver, built-in `@import_c` C11 header parser, and `apsis-lsp` into pure `.apsis`.
* **M14–M18:** Implement `@soa` `ApsisIR`, functional `value_and_grad` / `adjoint` DAG transposition, direct `SPIR-V` / `PTX` / `MSL` GPU kernel emitters, `simulate_batch` world-model vectorization, `Timeline` flight replay, and `apsisd` `@crystallize` RCU daemon.
* **Stage 1 Exit Milestone:** Train a Transformer in pure `.apsis` on GPU via direct `PTX`/`MSL` emission and deploy it quantized (`mxfp4`/`i4`) inside a verified `@envelope(wcet: 4_ms, watts: 10.0_W)` robotics loop.

### Stage 2: Full Toolchain Sovereignty (`apsis2`, Months 19–30 — Fixed-Point Self-Hosting)
* **Goal:** Eliminate the Stage-0 Rust seed and external Z3 completely (`apsis2` compiles `apsis2` -> bit-identical `apsis3`).
* **M19–M24:** Self-hosted optimizing CPU backends (`aarch64`, `x86_64`, `riscv64`, `wasm32`) using `@layout` encoders, e-graph `@rewrite` saturation, SIMD vectorization, coalescing SSA register allocation, and the built-in Mach-O/ELF/PE/Wasm linker.
* **M25–M30:** Native `apsis-smt` CDCL(T) + BitVector prover (making external Z3 optional), OpenQASM 3 / QIR quantum backend (`std.quantum`), `apsis lift` binary equivalence lifter, `@enclave` TEE lowering, and DO-178C / ISO 26262 proof-certificate emission.
* **Stage 2/3 Status (Achieved in Repository):** The 11-module pure-Apsis `selfhost/` compiler (`selfhost/compiler.apsis` + `lexer`, `parser`, `unifier`, `smt`, `ir`, `codegen_arm64`, `codegen_x86_rv64`, `codegen_wasm_chain`, `codegen_accel`, `runtime`, plus `proof_kernel.apsis` and 5-domain `protocol_model.apsis`) compiles itself to a byte-identical **`SHA-256(apsisc_stage2) == SHA-256(apsisc_stage3)`** native Apple Silicon ARM64 Mach-O fixed point in CI across all 23 targets with zero external crates and zero LLVM/C++.
