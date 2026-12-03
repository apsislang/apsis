# Apsis Compiler Architecture & Engineering Implementation Plan (v1.1)

**Website:** https://apsislang.org  
**Toolchain Binaries:** `apsis` (CLI), `apsisc` (Compiler), `apsisd` (Distillation & Telemetry Daemon), `apsis-lsp` (IDE Server)

This document specifies the compiler architecture, multi-tier verification engine, MLIR dialect stack, zero-GC runtime subsystems, and 28-month execution roadmap for **Apsis** (*apsislang*).

---

## 1. End-to-End Compiler & Runtime Architecture

Apsis decouples **sub-50ms interactive iteration** from **whole-program MLIR fusion and safety certification** using a demand-driven Rust frontend (`apsisc-front`) feeding two specialized code generation pipelines:

```text
+-------------------------------------------------------------------------------+
|                         APSIS SOURCE FILES (*.apsis)                          |
+---------------------------------------+---------------------------------------+
                                        |
                                        v
+-------------------------------------------------------------------------------+
| 1. INCREMENTAL FRONTEND (`apsisc-front` — Rust + Salsa Query Graph)           |
|    - Lossless Rowans/CST Lexer & LL(k) Parser (incremental re-parse < 2ms)    |
|    - `@literal` Deterministic Wasm Sandbox VM (`dna"..."`, `sql"..."`, etc.)  |
|    - `@import_c` Clang AST Header Bridge & `apsis lift` C/Asm -> HIR Lifter   |
+---------------------------------------+---------------------------------------+
                                        |
                                        v
+-------------------------------------------------------------------------------+
| 2. TYPE, CAPABILITY & TWO-TIER VERIFICATION ENGINE                            |
|    - MVS Exclusivity (`let`, `inout`, `take`) & `Place` Residency Checker     |
|    - Substructural Linearity (`~Budget`, `~Qubit`) & Evidence-Passing Effects |
|    - Epistemic Provenance Tracker (`Untrusted[T]` -> `Claim[T]` -> `.verify`)|
|    - Tier-1 Built-In Solver (< 1ms): SI Units, `Pose[A->B]`, Affine Shapes    |
|    - Tier-2 Parallel Z3 Solver: Contracts, Equivalence, Counterexamples       |
|    - `apsis.lock` Content-Addressed Proof Cache + AOT Grammar DFA/PDA Builder |
+---------------------------------------+---------------------------------------+
                    |                                         |
          [apsis dev / apsis test]                [apsis build --release]
                    |                                         |
                    v                                         v
+-------------------------------------+   +-------------------------------------+
| 3A. CRANELIFT LIVE-PATCH BACKEND    |   | 3B. MLIR DIALECT STACK + LLVM       |
|    - Representation Polymorphization|   |    - `apsis.core` & `apsis.mem`     |
|    - Mach-O / ELF In-Place Patching |   |    - `apsis.tensor` (`StableHLO`)   |
|    - < 50ms Incremental Edit-to-Run |   |    - `apsis.space` (SPIR-V/Metal)   |
|    - Deterministic Effect Replay    |   |    - `apsis.world` & `apsis.quantum`|
+-------------------------------------+   |    - `apsis.envelope` (WCET/Watts)  |
                                          +-------------------+-----------------+
                                                              |
                                                              v
+-------------------------------------------------------------------------------+
| 4. ZERO-GC MODULAR RUNTIME (`libapsis_rt`) & `apsisd` DAEMON                  |
|    - Page-Aligned Unified Arena & Zero-Copy CPU/GPU/NPU DMA Rings             |
|    - < 40us AOT Constrained Token Masking Engine (`infer`)                    |
|    - `Timeline` Lock-Free Flight Recorder (`apsis replay`)                    |
|    - Conformal-Guarded RCU `@crystallize` Hot-Swapper (`apsisd`)              |
+-------------------------------------------------------------------------------+
```

---

## 2. Incremental Frontend & Two-Tier Verification (`apsisc-front`)

Implemented in **Rust** atop a fine-grained demand-driven query engine (`salsa`-style red-green dependency tracking), `apsisc-front` hashes function signatures separately from function bodies. Editing implementation code inside a function body never invalidates downstream callers unless its signature, effect row, or `@envelope` changes.

### 2.1 Mutable Value Semantics, Linearity & Evidence-Passing Effects
* **Exclusivity & Projection Graph:** Lowers `let` (default), `inout`, and `take` parameters into Static Single Assignment HIR (`ApsisHIR`). Proves non-overlapping access paths for simultaneous `inout` projections without requiring lifetime annotations (`'a`). Disjoint array slices (`inout buf[0..mid]`, `inout buf[mid..len]`) are discharged automatically by Tier-1 affine arithmetic.
* **Substructural Linearity Pass (`~`):** Tracks linear resources (`~Budget`, `~Qubit`) across all CFG edges, pattern matches, loops, and early `?` returns. Duplicate uses or unconsumed drops produce actionable diagnostics pinpointing the exact branch.
* **Zero-Allocation Algebraic Effects:** Functions declaring `with !Effect` compile via **evidence-passing translation** combined with MLIR handler specialization. For tail-resumptive handlers (covering hardware I/O, `!Clock`, `!Sensor`, `!Actuator`, and deterministic `FlightReplay` harnesses), effect operations inline directly into plain register/function calls with **zero closure or coroutine heap allocations**.

### 2.2 Two-Tier Solver Architecture & `apsis.lock` Proof Cache
Invoking a general-purpose SMT solver on every expression makes traditional verified languages sluggish and unpredictable. Apsis solves 95%+ of static obligations in Tier 1 before touching Z3:

1. **Tier-1 Deterministic Algebraic Solver (`< 1 ms`, Zero SMT):**
   * **SI Dimensional Units (`unit`):** Normalizes unit products and rational exponents as canonical vectors over a free Abelian group ($\mathbb{Z}^k$).
   * **Coordinate Frame Category (`Pose[From -> To]`):** Verifies rigid-body composition chains via directed-graph morphism matching (`(B -> C) * (A -> B) == (A -> C)`).
   * **Affine Tensor Shapes & Intervals:** Solves symbolic dimension equalities (`[B, N, H * D]` <-> `[B, N, H, D]`) and constant range propagation via built-in Presburger/Simplex normalization.
2. **Tier-2 Parallel Z3 Engine + Counterexample Witnessing:**
   * Nonlinear `requires`/`ensures`/`invariant` clauses, `@rewrite` soundness proofs, and `apsis lift` bit-vector equivalence checks lower to SMT-LIB2 queries solved across a deterministic Z3 thread pool (with fixed solver resource rlimits so builds never hang).
   * When a proof fails, `apsisc` extracts the Z3 model and renders a concrete **counterexample trace** (e.g., `counterexample: alt = 10.001_m, vel = -52.5_m/s => ensures violated: rate = -50.0002_m/s`).
   * **Content-Addressed `apsis.lock`:** Verified proof obligations are keyed by `BLAKE3(normalized_HIR, contracts, solver_version, rlimit)`. Warm builds verify cached proofs in `< 0.5 ms`.

### 2.3 Sandboxed `@literal` VM & Verified `@rewrite` Engine
* **Deterministic Wasm `@literal` VM:** Library-defined custom literals (`dna"..."`, `sql"..."`, `regex"..."`) compile once into pure WebAssembly modules with zero host syscalls, fuel-metered instruction limits, and bounded linear memory. They run safely inside `apsis-lsp` on every keystroke and serialize validated static bytes directly into `.rodata`.
* **Z3-Checked `@rewrite` Fusion:** Domain libraries express high-level optimization rules as typed pattern pairs `(lhs => rhs)`. Before enabling a `@rewrite` rule, `apsisc` proves semantic equivalence (modulo floating-point contract flags) in Tier-2 Z3 so buggy third-party libraries cannot silently miscompile user programs.

---

## 3. Dual-Backend Code Generation

### 3.1 Interactive Dev Backend: Cranelift + In-Place Binary Patching
To sustain a **sub-50ms edit-to-test loop** even on million-line workspaces:
* **Representation Polymorphization:** Generic functions sharing identical machine ABI layouts (uniform pointers, erased phantom `unit` / `space` / `distinct` parameters) share a single Cranelift machine-code body during `apsis dev`.
* **Direct Cranelift Emission:** Emits native `aarch64` and `x86_64` code in parallel without LLVM pass latency.
* **Linker-Free Binary Patching:** Development Mach-O (`macOS`) and ELF (`Linux`) executables route internal calls through a mutable jump table and reserve page-aligned code caves. Editing a function overwrites only the changed function slice via `mmap` and updates its jump slot—eliminating full relinking.

### 3.2 Release & Hardware Backend: Custom MLIR Dialect Stack + LLVM
Production builds (`apsis build --release`) lower `ApsisHIR` into six composable **MLIR dialects**:

1. **`apsis.core` & `apsis.mem`:** Models MVS non-aliasing metadata (`noalias` LLVM lowering, enabling aggressive vectorization unavailable to C/C++), region `Arena` lifetimes, `Place` residency checks, `@layout` volatile bitfields, and `@enclave` TEE call gates.
2. **`apsis.tensor` -> `StableHLO` / `linalg` / `gpu`:** Lowers shape-proven `Tensor` graphs and sub-byte scalars (`fp8_e4m3`, `mxfp4`, `i4`, `i2`). Implements **IR-level Enzyme/MLIR reverse- and forward-mode automatic differentiation** for `grad` and `value_and_grad`, fusing forward activations, loss reductions, and backward weight updates into SRAM-resident GPU/NPU kernels. Lowers `@shard` mesh annotations into overlapped NCCL/RCCL/RDMA collectives.
3. **`apsis.space` -> `SPIR-V` / `Metal` / `WGSL`:** Erases verified `space` and `unit` phantom types and compiles `@shader` functions directly into Vulkan SPIR-V, Apple Metal, or WebGPU compute/render pipelines with shared host-device memory layouts.
4. **`apsis.world`:** Vectorizes `simulate_batch` counterfactual rollouts across SIMD lanes or GPU/NPU warps over copy-on-write state arenas, compiling type `invariant` predicates into branchless SIMD lane masks.
5. **`apsis.quantum` -> `QIR` / `Quake`:** Synthesizes exact inverse DAGs for `adjoint(...)` and `with_ancilla` scopes, lowers hybrid `value_and_grad` across `@quantum` boundaries via adjoint state-vector or hardware parameter-shift schedules, and emits QIR for physical QPUs or fused GPU tensor-network kernels for local simulation.
6. **`apsis.envelope`:** Statically analyzes call-graph control flow and target instruction timing models to prove `@envelope(wcet: ..., max_heap: 0_B, watts: ...)` contracts, emitting machine-readable certification artifacts and hardware power/DVFS hints.

---

## 4. Zero-GC Runtime (`libapsis_rt`) & `apsisd` Daemon

Compiled binaries link only the runtime slices required by their effect rows (`0 KB` runtime in pure freestanding kernels; `< 32 KB` core runtime in embedded systems):

* **AOT Constrained Decoding Engine:** At compile time, `apsisc` compiles target `enum`/`type` schemas and refinement intervals (`u8 in 1..=5`) into compact byte-level pushdown automata (`llguidance` / `XGrammar` tables embedded in `.rodata`). At runtime, `infer[T]` masks invalid tokenizer logits in **`< 40 µs` per token**, guaranteeing 100% syntactically and range-valid structured outputs without retry loops.
* **Unified Zero-Copy DMA & Arena Manager:** Backs `Unified` arenas with page-aligned shared physical memory (`IOSurface`/`MTLBuffer` on Apple Silicon, CUDA Managed/Grace Hopper coherent pages, Linux `dma-buf` on Jetson/embedded), allowing `@perceive` camera frames to flow through `Tensor` inference and `@shader` visualization with **zero `memcpy` calls**.
* **`Timeline` Deterministic Flight Recorder:** Captures compact binary frames of external effect inputs (`!Sensor`, `!Infer`, `!Clock`, `!Net`) into a lock-free ring buffer. `apsis replay <dump.apsislog>` swaps live effect handlers for deterministic replay, reproducing field failures in milliseconds inside standard debuggers.
* **Conformal-Guarded `apsisd` Distillation Daemon:** For opt-in `@crystallize` functions, `libapsis_rt` streams verified `(input, output, provenance)` tuples over shared memory to `apsisd`. When sample diversity and calibration gates pass:
  1. `apsisd` trains a deterministic student model (SIMD decision forest or `i8` micro-MLP) plus a **Conformal Density / Mahalanobis OOD detector**.
  2. `apsisd` runs the candidate kernel in **shadow mode** against live `infer` traffic to verify agreement.
  3. Once validated, `libapsis_rt` atomically swaps the function pointer via **lock-free RCU**. At runtime, if the `< 1 µs` OOD check flags distribution shift—or if the mandatory `.verify(...)` epistemic gate rejects the student output—execution seamlessly falls back to full `infer`.

---

## 5. Target Portability & Certification Matrix

| Target Domain | Target Triple / Backend | Footprint & Static Guarantees |
| :--- | :--- | :--- |
| **Kernels, Firmware & MCUs** | `aarch64-none`, `riscv64-none`, `thumbv8m` | `@profile(freestanding)`, `0_B` heap, bit-exact `@layout` MMIO |
| **Avionics, Automotive & Medical** | `@profile(do178c_a)` / `@profile(iso26262_d)` | Static `@envelope(wcet)` proofs, Z3 certificates, `@enclave` isolation |
| **Embodied Robotics & Edge AI** | Linux PREEMPT_RT / Jetson / Apple Silicon | Zero-copy `@perceive` DMA, `< 4ms` `simulate_batch`, `@envelope(watts)` |
| **Frontier AI Training Clusters** | `x86_64` / `aarch64` + CUDA / ROCm / TPU | `@shard` SPMD collectives, fused `bf16`/`fp8`/`mxfp4` `value_and_grad` |
| **Hybrid Quantum-Classical** | QIR Hardware + CUDA/Metal Tensor Sim | Linear `~Qubit` No-Cloning, automatic `with_ancilla` `adjoint` |
| **Spatial Desktop & Web** | `wasm32-wasi` + WebGPU / Metal / Vulkan | Zero-GC 120+ Hz `@shader` UI & client-side structured inference |

---

## 6. Phased Engineering Roadmap (28 Months)

### Phase 1: Incremental Frontend, Tier-1 Solver & Cranelift Dev Loop (Months 1–4)
* **Deliverables:** Rust lossless CST/HIR frontend (`apsisc-front`), MVS (`let`/`inout`/`take`) exclusivity checker, linear `~` checker, Tier-1 algebraic solver (`unit`, `Pose[A -> B]`, affine shapes), evidence-passing effects, Cranelift backend with Mach-O/ELF in-place binary patching, and `apsis-lsp`.
* **Exit Milestone:** `< 50 ms` incremental edit-to-test rebuilds on a 50,000-line `.apsis` workspace with full unit and frame checking.

### Phase 2: Systems Core, LLVM/MLIR Lowering & Tier-2 Z3 Verification (Months 5–8)
* **Deliverables:** `apsis.core` & `apsis.mem` MLIR dialects -> LLVM backend, `Arena` & `Place` memory residency, `@layout` MMIO registers, `@import_c` Clang header interop, Tier-2 parallel Z3 VCGen with counterexample rendering, `apsis.lock` proof cache, and `@envelope(wcet, max_heap)` analyzer.
* **Exit Milestone:** Boot a memory-safe, zero-allocation `@profile(freestanding)` Apsis microkernel with verified UART/timer drivers on `aarch64` and `riscv64` hardware/QEMU.

### Phase 3: Epistemic Safety, Constrained `infer` & Flight Replay (Months 9–12)
* **Deliverables:** `Untrusted[T]` taint analysis, `Claim[T]` epistemic gating, `~Budget` linear accounting, AOT grammar automata (`< 40 µs`/token logit masking), `Timeline` flight recorder + `apsis replay`, and `apsisd` shadow-tested + conformal-guarded `@crystallize` RCU hot-swapping.
* **Exit Milestone:** Production alert-triage service enforcing compile-time prompt-injection immunity, deterministic replay, and 100x latency reduction after guarded crystallization.

### Phase 4: MLIR Tensor Pipeline, Functional Autodiff & `@shard` (Months 13–17)
* **Deliverables:** `apsis.tensor` -> `StableHLO`/`linalg` GPU/NPU lowering, `bf16`/`fp8`/`mxfp4`/`i4`/`i2` scalars, functional `grad`/`value_and_grad` SRAM kernel fusion, `@shard` SPMD collective insertion, and `std.nn` / `std.optim`.
* **Exit Milestone:** Train a multi-billion-parameter Transformer across a multi-GPU cluster and deploy it quantized (`mxfp4`/`i4`) to an edge NPU from the exact same `.apsis` model definition.

### Phase 5: Spatial Shaders, World Models & Domain Hooks (Months 18–21)
* **Deliverables:** `apsis.space` -> SPIR-V/Metal/WGSL `@shader` compiler, `@perceive` zero-copy DMA rings, `apsis.world` vectorized `simulate_batch` + `invariant` enforcement, deterministic Wasm `@literal` VM, Z3-verified `@rewrite` pass manager, `std.world`, `std.ui`, `std.db`, and `std.bio`.
* **Exit Milestone:** Autonomous quadrotor controller executing 16 parallel counterfactual world-model rollouts inside a verified `@envelope(wcet: 4_ms, watts: 10.0_W)` budget.

### Phase 6: Reversible Adjoints & Hybrid Quantum (`apsis.quantum`) (Months 22–25)
* **Deliverables:** General `adjoint` compiler transform, `with_ancilla` automatic uncomputation, `apsis.quantum` -> QIR/Quake lowering, GPU tensor-network simulator, hybrid classical-quantum `value_and_grad`, and `std.quantum`.
* **Exit Milestone:** Hybrid VQE chemistry simulation differentiating end-to-end across classical graph neural networks and QIR quantum ansatz circuits.

### Phase 7: Verified Binary Lifting, TEE Enclaves & Safety Certification (Months 26–28)
* **Deliverables:** `apsis lift` (legacy C and `x86_64`/`aarch64`/`riscv64` assembly lifter with Z3 bit-vector equivalence proofs), `apsis repair` counterexample-guided patch synthesis, `@enclave` TrustZone/PMP/TDX codegen, and DO-178C Level A / ISO 26262 ASIL-D certification artifact generator.
* **Exit Milestone:** Lift a legacy C/Assembly flight-control filter into readable, memory-safe `.apsis` code with a machine-checkable Z3 proof of bit-exact equivalence.
