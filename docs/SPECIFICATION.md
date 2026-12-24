# Apsis Language Specification

**Website:** https://apsislang.org  
**Source Extension:** `.apsis` | **Toolchain:** `apsis` (`apsisc`, `apsisd`, `apsis-lsp`)

**Apsis** (*apsislang*) is a statically typed, zero-garbage-collection, self-hosting systems and intelligence programming language. Named after the **apsis** in orbital mechanics—the two extreme points of a single orbit (**periapsis**, closest approach to bare silicon and deterministic timing; **apoapsis**, highest-altitude abstraction across neural networks, physical world models, and distributed clusters)—Apsis binds bare-metal systems engineering and frontier probabilistic computing under a single conserved mathematical type system, with **zero runtime or toolchain dependence on C++ or LLVM**.

---

## 1. Architectural Philosophy: Periapsis to Apoapsis, Small Core

Modern engineering stacks suffer from an **Eight-Language Tax**: firmware and kernels are written in C or Rust, ML models are trained in Python, hot kernels are rewritten in C++ and CUDA, robotics pipelines are glued together with ROS and YAML, shaders live in GLSL/MSL, schemas live in Protobuf/SQL, and quantum circuits are scripted in Qiskit. Every boundary introduces serialization overhead, silent unit/frame bugs, memory unsafety, and semantic drift.

Conversely, baking every scientific and systems domain directly into a monolithic language grammar creates an unmaintainable, slow compiler. Apsis solves both problems through **The Apsis Quartet** (four orthogonal core laws) paired with **Zero-Cost Domain Hooks**:

1. **Value Exclusivity without Lifetimes:** Mutable Value Semantics (`let`, `inout`, `take`) + deterministic region/DMA arenas (`Arena`) deliver Rust-grade memory and concurrency safety with zero garbage collection and zero `'a` lifetime annotations.
2. **Unified Static Geometry & Physics:** SI dimensional units (`unit`), chain-canceling 3D coordinate frames (`space` / `Pose[A -> B]`), symbolic tensor shapes (`Tensor[T, Shape]`), range refinements (`in lo..=hi`), and bit-exact hardware layouts (`@layout`) are checked at compile time with zero runtime storage overhead.
3. **Epistemic Provenance & Algebraic Capabilities:** Untrusted inputs (`Untrusted[T]`) and probabilistic outputs (`Claim[T]` from LLMs, noisy sensors, world-model rollouts, or QPU shots) are distinct from deterministic values (`T`). Functions declare side-effect capabilities (`with !IO, !Actuator, !Infer`), and no `Claim[T]` can reach a side-effecting capability without passing a deterministic `.verify(...)` gate.
4. **Linear Resource & Physical Envelopes:** Substructural linear types (`~Budget`, `~Qubit`, `~Cap`) enforce conservation laws—bounding tokens, tail latency, heap bytes, wattage (`@envelope`), and quantum No-Cloning at compile time.

Everything else—machine learning (`std.nn`), robotics world models (`std.world`), bioinformatics (`std.bio`), relational analytics (`std.db`), spatial shaders (`std.ui`), cryptography (`std.crypto`), and quantum circuits (`std.quantum`)—lives in modular libraries powered by compile-time literals (`@literal`), sub-byte memory traits (`BitPack`), and verified algebraic IR fusion rules (`@rewrite`).

---

## 2. Lexical Structure & Ergonomic Syntax

Apsis prioritizes visual clarity, minimal punctuation, and LL(k)-friendly unambiguous grammar (formally specified in [GRAMMAR.ebnf](GRAMMAR.ebnf)) for both human engineers and compiler-integrated verification tools.

### 2.1 Bindings, Algebraic Data Types & Pattern Matching
* `name := expr` declares an immutable binding with local type inference.
* `name: Type = expr` declares an immutable binding with an explicit type annotation.
* `mut` permits mutation within the declaring lexical scope.
* `type` defines product types (records) and aliases; `enum` defines tagged sum types with exhaustive `match`. Apsis has **no `null`**, **no `undefined`**, and **no implicit numeric widening**.
* Generic and parameterized types uniformly use square brackets (`Result[T, E]`, `Array[T, N]`, `Tensor[bf16, [B, N, D]]`).
* Closures uniformly use pipe syntax: `|x| expr` or `|x, y| { ... }`.

```rust
node_id := "apsis-flight-01"
mut tick_count: u64 = 0

type TelemetryPacket = {
    seq_id: u32,
    altitude: f32[m],
    valid: bool,
}

enum FaultAction {
    Continue,
    ThrottleDown { target_pct: u8 in 0..=100 },
    Abort { code: u16, reason: Str },
}
```

### 2.2 Explicit Error Propagation & Functional Pipelines
Apsis has **no exceptions** and **no hidden stack unwinding**. Fallible operations return `Result[T, E]` or `Option[T]` and propagate via postfix `?`. Data transformations compose left-to-right with `|>`.

```rust
fn load_calibration(path: Str) -> Result[CalibMatrix, IOError] with !IO {
    return fs.read_bytes(path)?
        |> cbor.decode[CalibMatrix]()?
        |> validate_orthogonality()
}
```

---

## 3. Memory Model, Concurrency, Hardware Control & Envelopes

Apsis operates with **zero garbage collection** and **zero hidden heap allocations**, scaling down to `@profile(freestanding)` microcontrollers, OS kernels, avionics, and high-frequency trading engines.

### 3.1 Mutable Value Semantics (MVS)
Inspired by Val/Hylo and Swift exclusivity laws, Apsis eliminates Rust's borrow-checker lifetime virality (`'a`, `RefCell`, `Pin`) via three parameter conventions:
* **`x: T` (Default `let` borrow):** Logical immutable value. Primitives and small structs (`<= 16` bytes) pass in registers; larger values pass by zero-copy non-aliasing read-only pointer automatically.
* **`inout x: T` (Exclusive mutation):** Grants unique mutable access across the call. Both the signature and call site (`update(inout state)`) mark `inout` explicitly. The compiler statically forbids overlapping `inout` projections (`swap(inout arr[i], inout arr[i])` is rejected unless `i != j` is proven).
* **`take x: T` (Ownership transfer):** Consumes `x` and invalidates the caller's binding at compile time, enabling zero-copy buffer handoff across threads, arenas, or hardware devices.

### 3.2 Lexical Region Arenas, Memory Places & Bit-Exact `@layout`
* **Deterministic Arenas (`Arena`):** Dynamic collections (`Vec`, `Map`, `Str`) allocate into an explicit or scope-bound `Arena`, freeing entire object graphs in `O(1)` pointer bump reset at scope exit with zero fragmentation.
* **Explicit Memory Residency (`Place`):** Buffers and tensors carry static memory-space provenance (`Host`, `Unified`, `Device[gpu]`, `MMIO`, `Enclave`). On unified-memory silicon (Apple Silicon, Grace Hopper, Jetson DMA), CPU and GPU/NPU share zero-copy `Unified` arenas; across discrete PCIe buses, cross-device movement requires an explicit `transfer(take buf, to: gpu0)`.
* **Bit-Exact `@layout` Clauses:** Enforces exact bit widths, offsets, alignment, and endianness for MMIO hardware registers, CPU instruction words, and zero-copy wire protocols.

```rust
@layout(bits: 32, endian: Little, align: 4)
type UartControlReg = {
    enable:   u1  @ 0..1,
    baud_div: u16 @ 1..17,
    parity:   u2  @ 17..19,
    reserved: u13 @ 19..32 = 0,
}

fn write_uart(base_addr: PhysAddr, reg: UartControlReg) with !Unsafe, !MMIO {
    mmio.write_volatile[UartControlReg](base_addr, reg)
}
```

### 3.3 Physical Execution Envelopes (`@envelope`), `@enclave` & Safety Profiles
* **`@envelope(...)`:** Unifies real-time, memory, and thermodynamic hardware constraints into one statically checked contract:
  * `wcet: 100_us` — Proves static Worst-Case Execution Time bounds (forbidding unbounded loops, recursion, and dynamic dispatch).
  * `max_heap: 0_B` — Guarantees zero dynamic allocation along the entire call graph.
  * `watts: 8.0_W` — Guides the backend scheduler to cap SIMD/tensor issue width, emit DVFS hints, or select quantized kernels within thermal budgets.
* **`@enclave`:** Compiles security-critical or safety-interlock functions into hardware Trusted Execution Environments (ARM TrustZone/CCA, RISC-V PMP/Keystone, Intel TDX, Apple Secure Enclave).
* **Certification Profiles (`@profile(do178c_a)`, `@profile(iso26262_d)`, `@profile(freestanding)`):** Enforces subset rules and emits machine-checkable proof certificates alongside compiled binaries.

### 3.4 Structured Concurrency, Zero-Copy Channels & Hardware Interrupts
Because Apsis has no shared mutable references (`&mut` aliasing soup), multi-threading requires **no `Send`/`Sync` trait proliferation and no `'static` lifetime bounds**:
* **Structured Task Scopes (`task.scope`):** Child tasks launched inside `task.scope(|inout s| ...)` may read outer `let` bindings directly by zero-copy const pointer and mutate disjoint slices via `inout` (`inout buf[0..mid]`, `inout buf[mid..len]`). All child tasks are guaranteed to join before scope exit.
* **Ownership-Transfer Channels (`Chan[T]`):** Sending across tasks uses `tx.send(take packet)`—transferring arena/buffer ownership in `O(1)` pointer handoff with zero deep copies and zero data races.
* **Hardware Interrupt Service Routines (`@isr`):** Functions marked `@isr(irq: N)` implicitly enforce `@envelope(max_heap: 0_B)` and may only communicate with main contexts via lock-free `Atomic[T]` or single-producer `RingBuf[T, N]`.

---

## 4. Two-Tier Static Verification, Traits & Contracts

Most formal verification languages fail in practice because invoking an external SMT solver on every expression destroys compile times. Apsis uses a **Two-Tier Verification Engine**:
* **Tier 1 (Sub-millisecond Native Algebraic Solver):** Handles SI unit Abelian-group algebra, 3D reference-frame chain cancellation, linear range propagation, and affine tensor-shape unification directly in the compiler with deterministic `< 1 ms` latency.
* **Tier 2 (Cached SMT Engine — `apsis-smt` / Z3):** Dispatches nonlinear `requires`, `ensures`, `invariant`, and bit-vector equivalence obligations to parallel SMT workers, caching proof hashes in `apsis.lock` so unchanged functions verify in `< 0.5 ms` and emitting concrete **counterexample inputs** on failure.

### 4.1 Refinement Subtypes, `distinct` Types & `ghost` Proofs
* **Refinement Subtypes:** Constrain scalars or records (`u16 in 1..=4096`, `f32[m] in 0.0_m..=120_000.0_m`). Verified statically when bounds are provable, checked once at deserialization boundaries, and compiled into logit masks during structured AI `infer`.
* **Nominal `distinct` Types:** Prevents mixing structurally identical primitives (`distinct type PhysAddr = usize` vs. `distinct type VirtAddr = usize`).
* **Design-by-Contract & `ghost` State:** Functions specify `requires` preconditions, `ensures` postconditions, loop `decreases` variants, and `ghost` proof logic erased completely from machine code.

```rust
unit m
unit s

type Altitude = f32[m] in 0.0_m..=120_000.0_m
type VerticalVel = f32[m/s] in -1_000.0_m/s..=10_000.0_m/s

fn safe_descent_rate(alt: Altitude, vel: VerticalVel) -> VerticalVel
    requires alt > 10.0_m
    ensures |rate| rate <= 0.0_m/s && rate >= -50.0_m/s
{
    target := -(alt * 0.15 / 1.0_s)
    return clamp(target, -50.0_m/s, 0.0_m/s)
}
```

### 4.2 Static Traits & Bounded Polymorphism (`trait` / `impl` / `where`)
* **Zero-Cost Static Dispatch (Default):** Generic constraints (`fn norm[T: Numeric](v: Vec3[World, T])`) monomorphize in release builds and representation-polymorphize in dev builds.
* **Explicit Existentials (`dyn Trait`):** Type-erased vtable dispatch is opt-in via `dyn Trait` and is statically rejected inside `@envelope(wcet: ...)` call graphs where indirect jump targets would prevent exact WCET bounds.

```rust
trait BitPack {
    const BITS_PER_ELEM: usize
    fn pack_lane(src: Array[Self, 32]) -> u64
    fn unpack_lane(bits: u64) -> Array[Self, 32]
}
```

---

## 5. Algebraic Effects, Epistemic Safety & Progressive Crystallization

Apsis treats probabilistic AI models and noisy physical sensors as first-class citizens while making prompt injection, hallucinated side effects, and runaway token/latency spend **compile-time type errors**.

### 5.1 Algebraic Capabilities (`with !Effect`) & Zero-Mock Deterministic Replay
* **Pure by Default:** Any function without a `with !Effect` clause is mathematically pure and deterministic—safe for compile-time evaluation, lock-free parallelization, memoization, and contract verification.
* **Explicit Capability Rows:** Side effects are tracked in signatures (`!IO`, `!Net`, `!DB`, `!Infer`, `!Sensor`, `!Actuator`, `!Clock`, `!Entropy`, `!GPU`, `!QPU`, `!MMIO`, `!Unsafe`).
* **Deterministic Effect Handlers (`handle ... with`):** Because every non-deterministic boundary is an algebraic effect, engineers can execute unmodified production code inside `handle mission_step() with FlightReplay(trace)` to reproduce field incidents bit-for-bit in milliseconds without mock frameworks.

### 5.2 Taint Tracking (`Untrusted[T]`) & Epistemic Gating (`Claim[T]`)
* **Taint Isolation:** External payloads enter as `Untrusted[Str]` or `Untrusted[Bytes]`. Interpolating `Untrusted[Str]` into a system prompt, SQL query, or command is a compile-time error.
* **Epistemic Provenance (`Claim[T]`):** Probabilistic operations (`infer`, `perceive`, `simulate_batch`, quantum shot sampling) return `Claim[T]`, wrapping a candidate `T` with log-probability, calibration confidence, and provenance metadata.
* **The Epistemic Gate Law:** `Claim[T]` **cannot** cross into `!Actuator`, `!DB`, `!Net`, or `@enclave` functions until unwrapped via `.verify(|candidate| predicate)` or `.verify_or(|candidate| predicate, fallback)`.

### 5.3 Linear Resource Budgets (`~Budget`) & Guarded `@crystallize`
* **Linear Types (`~`):** A type prefixed with `~` must be consumed exactly once or explicitly attenuated—never implicitly copied or silently dropped. `~Budget[Tokens, Time, Joules]` bounds AI inference spend and tail latency statically across loops and branches.
* **Guarded Self-Distillation (`@crystallize`):** Functions marked `@crystallize` log verified `(input, output)` pairs to `apsisd`, which compiles a deterministic native fast-path hot-swapped via lock-free RCU—protected by a **`< 1 µs` conformal out-of-distribution (OOD) detector** and mandatory execution of the `.verify(...)` epistemic gate.

```rust
enum TriageRoute {
    AutoResolve { ticket_kind: u8 in 1..=12, confidence: f32 in 0.0..=1.0 },
    HumanQueue  { priority: u8 in 1..=5 },
}

@crystallize(min_traces: 10_000, ood_fallback: Conformal(alpha: 0.01))
fn classify_alert(
    raw: Untrusted[Str],
    inout budget: ~Budget[Tokens: 800, Time: 40_ms],
) -> Result[TriageRoute, SecurityError] with !Infer {
    clean := raw.sanitize_prompt_input()?

    proposal: Claim[TriageRoute] = infer[TriageRoute](inout budget) {
        system: "Classify telemetry alert into deterministic triage route.",
        user: clean,
    }

    route := proposal.verify_or(
        |r| match r {
            TriageRoute.AutoResolve { confidence, .. } => confidence >= 0.96,
            TriageRoute.HumanQueue  { priority }       => priority >= 1,
        },
        fallback: TriageRoute.HumanQueue { priority: 2 },
    )

    return Ok(route)
}
```

---

## 6. Native Tensors, Sub-Byte Quantization & Functional Autodiff

Apsis replaces fragmented Python + PyTorch + ONNX + TensorRT pipelines with native tensor algebra and SRAM-resident kernel fusion in one source file:

* **Symbolic Shape-Checked Tensors:** `Tensor[DType, [B, Seq, Heads, Dim]]` verifies dimension compatibility, broadcasting, `einsum` contractions, and reshape invariants at compile time via Tier-1 affine unification.
* **First-Class Sub-Byte & Microscaling Scalars:** `f64`, `f32`, `bf16`, `f16`, `fp8_e4m3`, `fp8_e5m2`, `mxfp4`, `i4`, and `i2` are native scalar types.
* **Stateless Functional Autodiff (`grad` & `value_and_grad`):** Because Apsis uses MVS rather than hidden mutable `.grad` fields, differentiation is a pure higher-order compiler transform (`value_and_grad(loss_fn)(weights, batch)`). There is **never a forgotten `.zero_grad()` bug**, and ApsisIR fuses forward ops, activations, and reverse-mode adjoints into single GPU/NPU kernels.
* **SPMD Collective Scaling (`@shard`):** Annotates tensor axes across device meshes (`@shard(mesh: [tp: 8, dp: 64])`), automatically scheduling overlapped RDMA/all-reduce collectives.

---

## 7. Spatial Reference Frames, Multimodal Perception & World Models

* **Chain-Canceling Reference Frames (`space` & `Pose[From -> To]`):** Coordinate frames (`space World`, `space Body`, `space Camera`) parameterize points, vectors, twists, and rigid-body transforms. Multiplying `T_body_world: Pose[Body -> World, m]` by `T_cam_body: Pose[Camera -> Body, m]` statically reduces to `Pose[Camera -> World, m]`; reversed multiplication is an immediate compile-time frame error.
* **Unified Compute & Graphics Shaders (`@shader`):** Compiles directly to SPIR-V, Metal, PTX, or WebGPU WGSL with shared host-device struct layouts.
* **Zero-Copy Sensor Streams (`@perceive`):** Binds MIPI/CSI camera frames and LiDAR rings directly into DMA-backed `Unified` arenas as time-stamped `Claim[Frame]` values.
* **Counterfactual Rollouts (`simulate_batch`) & Physical `invariant`:** Evaluates parallel candidate control trajectories against analytical physics or learned world models (`std.world`), rejecting any rollout state that violates a type's physical `invariant` block before actuation.
* **Causal Flight Recorder (`Timeline[T]`):** Lock-free ring buffer recording effect inputs and epistemic witnesses for deterministic `apsis replay` post-mortems.

---

## 8. Reversible & Quantum Computing via Orthogonal Core Primitives

Apsis models hybrid classical-quantum programs *directly* from its core linear types (`~`), reversible transform (`adjoint`), and epistemic `Claim[T]` types:

* **Compile-Time No-Cloning (`~Qubit`):** Duplicating an unmeasured qubit (`q2 := q1`) or dropping it without measurement/uncomputation is rejected by the standard linearity pass.
* **First-Class `adjoint` & `with_ancilla`:** Pure unitary functions are invertible via `adjoint(f)`. Scratch qubits in `with_ancilla(|inout anc| ...)` automatically synthesize and run `adjoint` uncomputation on scope exit.
* **Hybrid Classical-Quantum Differentiation:** `value_and_grad` differentiates across classical `Tensor` layers and parameterized `@quantum` circuits via OpenQASM 3 / QIR hardware lowering or GPU tensor-network simulation.

---

## 9. Zero-Cost Domain Extensibility ("Infinite Domains")

1. **Sandboxed Compile-Time Literals (`@literal`):** Domain libraries register typed literals (`dna"ACGT..."`, `sql"SELECT ..."`, `regex"..."`, `smiles"..."`) executed in a deterministic bytecode sandbox at compile time, emitting packed static bytes into `.rodata`.
2. **Sub-Byte Representations (`BitPack` & `@soa`):** Custom bit-packed encodings + Struct-of-Arrays layout transforms auto-vectorize cleanly across SIMD and GPU lanes.
3. **Verified Algebraic IR Rewrite Rules (`@rewrite`):** Domain libraries declare pattern-fusion rules proven sound by the SMT engine, fusing multi-step domain pipelines into single compute kernels.

---

## 10. C, COBOL and Assembly Interop, Lifting & Auditable Synthesis

* **Zero-Clang Native C Header Ingestion (`@import_c`):** Built-in C11 preprocessor and declaration parser maps C headers directly into Apsis signatures with zero dependency on `libclang`.
* **Legacy lifting** supports C11 source, selected machine-code binaries and a numeric COBOL subset. The commands in the [tour](TOUR.md#translating-a-cobol-calculation) describe sample-based verification and unsupported constructs.
* **Experimental z/OS emission.** The Rust compiler accepts `--target zos-s390x` (alias `s390x-ibm-zos`) for an integer subset. It emits GOFF for AMODE 31 or 64 OS linkage and single-pointer LP64 XPLINK leaf routines. The default is AMODE 31. Use `--amode 64` for a 64-bit address list or `--amode 64 --xplink --entry fn` for direct C linkage. See the [ABI, binder instructions and host validation limits](TOUR.md#native-zos-objects). The quote and posting examples use installed CICS, VSAM and Db2 services through AMODE 31 COBOL. The compiler does not supply these runtimes.
* **COBOL declarations and translation.** `apsis bindgen` accepts flat `.cpy` records. Source offsets describe DISPLAY or COMP-3 storage. Apsis fields contain decoded strings and scaled integers. `apsis lift` accepts `.cob` and `.cbl` programs with scalar arithmetic, comparisons and one selected output. Input values must fit their declared pictures. The [batch subset](TOUR.md#batch-files-and-ebcdic) adds COPY, statically linked CALL, PERFORM and fixed sequential I/O, including EBCDIC zoned and packed decimals. `apsis transcode` converts text between UTF-8 and IBM 037, 500, 1047, 1140 or 1148. The [job runner](TOUR.md#mainframe-jobs) resolves identifier-based calls at runtime and interprets a JCL subset. Indexed records, CICS file commands and a restricted numeric SQL subset share a local catalog. Live Db2 CLP and Zowe submission require explicit CLI options. The local VM does not implement native z/OS linkage or a complete transaction server.
* **RISC-V board firmware.** `apsis build --board qemu-virt` selects the freestanding RV64 backend and adds machine-mode startup, a bounded stack, serial output and shutdown for QEMU virt. The [boot example](TOUR.md#booting-a-risc-v-image-without-a-guest-os) uses a parameterless integer entry point. The [TinyStories firmware](TOUR.md#running-a-pretrained-transformer) uses `--rom` for weights and tokenizer data and `uart_write_byte` for generated text.
* **Auditable Synthesis & Counterexample Repair (`@synthesize` / `apsis repair`):** Materializes readable `.apsis` implementations verified against `requires`/`ensures` contracts—never silently mutating source code behind the developer's back during compilation.

---

## 11. Modular Standard Library Ecosystem (`std.*`)

| Module | Domain | Key Capabilities |
| :--- | :--- | :--- |
| **`std.core` / `std.os` / `std.bpf`** | Systems, Kernels & eBPF | Freestanding primitives, `Arena`/`Pool` allocators, `@layout` MMIO & XDP packet headers, `@isr`, RTOS scheduler, 512 B verified kernel eBPF helpers |
| **`std.arena` / `std.text` / `std.sync`** | Generational Memory, SWAR & Concurrency | Zero-GC generational slot handles (`gen_pack`/`gen_is_alive`/`gen_retire_epoch`/`gen_pool_*` — zero ABA without borrow lifetimes), 64-bit SWAR 8-byte parallel NDJSON/ASCII scanners (`swar_match_ascii_mask`, `ndjson_scan_arena_words`), structured `task.scope`, lock-free `RingBuf` |
| **`std.units` / `std.space`** | Physics & Geometry | SI units, rigid-body `Pose[A -> B]`, twists/wrenches, quaternions, camera intrinsics |
| **`std.aviation` / `std.launch` / `std.rail` / `std.medical`** | Certified Life- & Mission-Critical Sectors | Boeing/Airbus FBW envelope & FAA ERAM/NATS/Eurocontrol RVSM/TCAS separation (`do178c_a` / `do278a_al1`), Ariane/ULA stage staging & ISS/Canadarm2 GN&C (`ecss_cat_b` / `nasa_class_a`), Victoria Line/TGV SIL-4 ATP braking curves & route interlocking (`en50128_sil4`), pacemaker/infusion/radiation dose ceilings (`iec62304_c`) |
| **`std.bank` / `std.qrbill` / `std.ledger`** | Payments & Accounting | Available funds in minor units, independent review, selected Swiss QR-bill fields, reference check digits and journal reconciliation |
| **`std.fx` / `std.risk`** | Pricing & Limits | Fixed-point quotes, fractional remainders, exposure limits and collateral haircuts |
| **`std.security` / `std.audit`** | Authorization & Audit | Deny-by-default access checks on trusted inputs, tenant and policy matching, event ordering, retention and field disclosure |
| **`std.can` / `std.modbus` / `std.plc`** | Industrial Simulation | CAN FD length codes, Modbus holding register spans, scan edges and timers |
| **`std.energy` / `std.telemetry`** | Metering | Rollover, interval charges, missing samples, timestamp tolerances and batch sizes |
| **`std.inference`** | Model Serving | Token budgets, key/value cache sizing and batch padding |
| **`std.testing`** | Testing | Assertion helpers and comparison predicates. Run `apsis test std` for all embedded suites. |
| **`std.enterprise` / `std.tx` / `std.fin`** | Enterprise Business & Banking EFT | Fencing-token idempotency leases (`payment_try_claim_or_fence` — blocks concurrent in-flight duplicate payment retries), double-entry conservation, ISO 20022 EFT settlement (`@profile(enterprise_eft)`), linear `~Tx` |
| **`std.nn` / `std.optim`** | Machine Learning | Shape-checked `Linear`, `FlashAttention`, `RMSNorm`, `MoE`, functional `AdamW`, `@shard`, `mxfp4`/`i4` |
| **`std.world` / `std.orbit` / `std.control` / `std.safety`** | Robotics, Spaceflight & Fault Tolerance | Differentiable contact physics, vis-viva/Hohmann/CCSDS 133.0-B-2, PID control, radiation-hardened TMR voting & Hamming ECC |
| **`std.ui`** | Spatial & 2D/3D UI | Zero-GC scene graph, GPU SDF text, `@shader` 120+ Hz rendering |
| **`std.db` / `std.arrow`** | Embedded MVCC DB & Columnar Analytics | Schema-checked `sql"..."`, zero-GC embedded MVCC snapshots & incremental $O(1)$ reactive live-query views (`db_live_delta_maintain`), zero-copy Arrow columnar tensors |
| **`std.bio` / `std.chem`** | Life Sciences | 2-bit packed `dna"..."`, SIMD alignment, FM-index, molecular graph tensors |
| **`std.crypto` / `std.chain` / `std.dist`** | Security, Blockchain & Consensus | Constant-time `@enclave` PQC, linear `~Lamports` conservation, Solana sBPF / EVM / zkVM AMM & signer gates, BN254 ZKP gadgets, Raft |
| **`std.quantum` / `std.dsp`** | Quantum & Signal Processing | Linear `~Qubit` gates, automatic `with_ancilla` `adjoint`, OpenQASM 3 / QIR, deterministic Q-format FIR/biquad IIR |

---

## 12. Self-Hosting & Zero-LLVM Toolchain Sovereignty

Apsis is explicitly designed so that its entire compiler (`apsisc`), multi-level optimizer (`ApsisIR`), CPU/GPU instruction emitters, Mach-O/ELF/PE linker, and SMT solver (`apsis-smt`) are **written in Apsis itself with zero external C++ or LLVM dependencies**:

* `@layout` bitfields declaratively encode `x86_64`, `aarch64`, `riscv64`, `wasm32`, `SPIR-V`, and `PTX` binary instruction formats without external assemblers.
* `@soa` + region `Arena`s store Sea-of-Nodes / flat SSA tables in contiguous `u32` arrays (`< 16 bytes` per IR op), compiling 10x–20x faster than pointer-chasing C++ LLVM/MLIR passes.
* `@rewrite` rules verified by `apsis-smt` express instruction selection, auto-vectorization, and tensor kernel fusion safely inside pure `.apsis` code.

---

## 13. Stage-0 Implementation Status & Extensions

Stage-0 through Stage-3 of this specification are **feature-complete** in the pure-Rust seed toolchain (`apsis-core`, `apsis-ir`, `apsis-codegen`, `apsis-wasm`, `apsis-rt`, `apsis-cli`) and pure-Apsis self-hosted toolchain (`selfhost/*.apsis`) across **88 golden examples**, **64 embedded `std.*` modules**, **10 safety & enterprise certification profiles**, **26 Rust compiler targets (25 self-hosted)**, and **355 Rust tests and 605 Apsis tests** (see [THREAT_MODEL.md](THREAT_MODEL.md) for the formal verification scope and Dual-Kernel Trusted Computing Base):

| Spec Section | Status | Notes |
| :--- | :---: | :--- |
| §2 Syntax, Primitives (`u1..=u64`, `i1..=i64`, `isize`, `u128`/`i128`, `char`, `never`/`!`, `Fixed`, `Complex`, `Quaternion`), Zero-Heap Compounds (`Slice`, `BoundedVec`, `Fin`, `Simd`, `Grid`, `~T[State]`), ADTs, `@multimethod`, `match`, `?`, `\|>`, `or { ... }`, `.{ ... }`, `.Variant`, `guard`, `defer`/`errdefer`/`okdefer`, `BitSet[Enum]`, `@property`, `typeof`/`static if`/`static for`/`fields_of`, `$`, Transducers, Bitstrings, UFCS & Broadcast | ✅ Implemented | Includes zero-vtable compile-time multiple dispatch `@multimethod` (`E0215`), Zig arbitrary bit-width integers (`u1..=u64`, `i1..=i64`, `isize`, `i128`/`u128`, `E0325`), Unicode scalar `char` (`'A'`, `'\u{03BB}'`, `'a'..='z'`) & `never`/`!` bottom type (`E0326`), deterministic fixed-point `Fixed[Bits, Frac]` (`E0327`), native `Complex[T]` (`4.0i` literals) & Hamilton `Quaternion[T]` (`E0328`), zero-copy `Slice[T]` range slices (`arr[lo..hi]`, `arr[lo..=hi]`, `E0329`), stack-inline `BoundedVec[T, Cap]` (`E0330`, `E0522`), dependent finite index `Fin[N]` (`E0331`), explicit `Simd[T, Lanes]` vector registers with `.xyzw`/`.rgba` swizzles & `simd_select` (`E0332`), 2D `Grid[T, Rows, Cols]` (`grid[r, c]`, per-axis `$`, `E0333`), linear typestate machines `~Resource[State]` (`consume_linear`, `E0431`), chained comparisons (`0 <= x < n`) & `in lo..=hi` / `!in`, struct reflection `static for f in fields_of(T)` (`pkt.(f)`, `f.name`, `f.index`, `field_count(T)`, `E0322`), Delphi 64-bit `BitSet[Enum]` (`E0320`), ordinal intrinsics `low`/`high`/`ord`/`succ`/`pred` (`E0321`, `E0521`), D `okdefer` (`E0316`), `typeof`/`static if`/`static for` (`E0322`), `arr[$ - 1]` (`E0323`), `@property` (`E0324`), Clojure transducers, `as->` `_` pipes, struct spread `.{ ..base, f: v }` (`E0214`) & `freeze(take draft)` (`E0301`), `[a, b, ..] := arr` (`E0212`), flat `cond` (`E0318`), `[Enum]T` (`E0319`) & `[N]T` arrays, Erlang bitstrings `<<ver:4, len:12>>` (`E0430`), UFCS, broadcast `.+`/`.-`/`.*`/`./` (`E0213`), `@simd`/`@unroll(N)` (`E0520`), `.{ ... }` (`E0209`), `.Variant` (`E0210`), `guard ... else` (`E0315`), `errdefer` (`E0316`), labeled loops (`E0317`), `+%`/`+\|`, `@endian(big)` (`E0429`), `unreachable()` (`E0517`), `@bench`/`@fuzz`, `@embed_file` (`E0023`), `@strict_unused` (`E0515`), and `@static_assert` (`E0516`). |
| §3 MVS (`let`/`inout`/`take`), `~Arena`, Generational Handles, `@layout`, `@envelope`, `@enclave`, `@isr`, 10 Profiles | ✅ Implemented | Includes Hylo `inout s.field`/`inout arr[i]` projections (`E0304`), zero-GC generational slot handles (`std.arena::gen_pack`/`gen_pool_*`), cycle-accurate `@envelope(wcet)` estimator (`E0416`), spill-compacted exact backend call-graph prologue `@envelope(max_stack)` verification across `ARM64` / `x86_64` / `RISC-V64` / `solana-sbpf` / `ebpf` (`E0414`), `@isr(irq: N)` (`E0427`), and 10 certification profiles (`freestanding`, `do178c_a`, `do278a_al1`, `ecss_cat_b`, `nasa_class_a`, `iso26262_d`, `iec62304_c`, `en50128_sil4`, `iec61508_sil4`, `enterprise_eft`, `E0420`–`E0422`, `E0433`). |
| §4 Sound Deductive Prover (`apsis prove`), Dual `.apc` Kernels, Concurrent Retry Model Checker (`apsis model`), Cross-Service Skew Verifier (`apsis impact`), `forall`/`exists`, `@total`, `calc`, `@lemma` | ✅ Implemented | Sound certificate-emitting deductive prover (`apsis prove --strict --cert <file.apc>`) over exact `i128` linear integer arithmetic (Fourier–Motzkin + Chvátal–Gomory cuts + branch-and-bound + McCormick nonlinear envelopes + $O(n)$ 1-step Farkas synthesis + whole-function `ca:<sha256>` proof cache), verified by two independent zero-solver kernels (`apsis_core::prove::kernel` & pure-Apsis `selfhost/proof_kernel.apsis`); decidable bounded `forall(lo, hi, \|i\| P)` & `exists(lo, hi, \|i\| P)` quantifiers; recursive function `decreases` termination (`E0512`) with circular-lemma rejection; `@idempotent` retry safety (`E0526`); exhaustive multi-actor concurrent retry & fault-injection BFS model checker (`apsis model`, `E0524`, & `selfhost/protocol_model.apsis`); cross-service PR blast-radius & rolling-deploy Liskov skew verifier (`apsis impact`, `E0525`); plus Tier-1 `@total`, `omega`/`grind`/`cc`, `ghost calc` (`E0519`), `proof_hole()` (`E0518`), `?hole` (`E0523`), SPARK AoRTE (`E0508`–`E0522`), `@depends` (`E0510`), and `apsis verify-codegen` 11-target equivalence proofs. |
| §5 Effects (`with !Eff`), `handle ... with`, `Untrusted`/`Claim`/`Secret`, `@crystallize` | ✅ Implemented | Extended with Koka effect polymorphism (`with !E`), AURA `@authorize(Role)` + `~Grant` (`E0425`), and Austral `import ... allow !Pure` / `@no_ambient_effects` (`E0426`). The Stage-3 `apsisd` daemon hot-swaps split-conformal `@crystallize` kernels through epoch-based RCU and demotes them when an online-conformal drift martingale crosses `1/δ` (`apsis-rt::apsisd`). |
| §6 Tensors, Sub-Byte Quantization, `grad_*`/`grad2_*`/`value_and_grad_*`, `@shard` | ✅ Implemented | `flash_attention`, `tensor_rms_norm`/`softmax`/`gelu`/`silu`, OCP `mxfp4_quant_dequant`, 1st/2nd-order autodiff & `(val, deriv)` tuples; Stage-3 `apsis shard` plans `tp`/`dp` all-reduce phases (ring vs recursive halving-doubling under an α-β model, bucketed overlap) and executes them as RoCEv2 RDMA WRITE-with-immediate traffic over reliable-connected queue pairs (`apsis-rt::rdma`). |
| §7 `Pose[A -> B]`, `@shader` (PTX/Metal/SPIR-V/WGSL), `@perceive`, `Timeline` replay | ✅ Implemented | Static `@perceive` (`E0428`, `!Sensor` + `Claim[...]` + zero-heap) verified; Stage-3 `apsis perceive` binds sources to zero-copy DMA rings: MIPI CSI-2 depacketizer (ECC SEC-DED + CRC-16), Linux V4L2 `MMAP`, and Velodyne VLP-16. Each frame becomes an integrity-weighted `Claim[Frame]` (`apsis-rt::perceive`). |
| §8 `~Qubit`, `adjoint_*`, `with_ancilla`, OpenQASM 3.0, QIR 1.0 & $2^n$ state-vector simulator | ✅ Implemented | Automatic `with_ancilla(|inout anc| { ... })` adjoint uncomputation + direct `--target qasm3` and `--target qir` (QIR 1.0 Base Profile) emitters; GPU tensor-network backend remains roadmap. |
| §9 `@literal` (10 domains), `@soa`, `@rewrite` | ✅ Implemented | Compile-time `dna`/`rna`/`sql`/`ip`/`ipv6`/`hex`/`uuid`/`json`/`semver`/`regex`/`smiles`. |
| §10 `@import_c`, `apsis lift`, `apsis repair` | ✅ Implemented | C11 and flat COBOL declaration import, numeric COBOL and C11 lifting, and Mach-O ARM64 / ELF64 (ARM64 & `x86_64`) binary disassembler lifting with `--verify` equivalence proofs. |
| §11 `std.*` Modular Standard Library & Git Packages | ✅ Implemented | 64 embedded `std.*` modules (`std.core`, `std.testing`, `std.bank`, `std.qrbill`, `std.ledger`, `std.fx`, `std.risk`, `std.security`, `std.audit`, `std.can`, `std.modbus`, `std.plc`, `std.energy`, `std.telemetry`, `std.inference`, `std.stats`, `std.interval`, `std.bytes`, `std.calendar`, `std.time`, `std.aviation`, `std.launch`, `std.recovery`, `std.ev`, `std.robotics`, `std.rail`, `std.medical`, `std.enterprise`, `std.ascii`, `std.hex`, `std.utf8`, `std.csv`, `std.decimal`, `std.text`, `std.arena`, `std.db`, `std.bpf`, `std.chain`, `std.orbit`, `std.crypto`, `std.tx`, etc.), zero-server `SHA3-256` Merkle-pinned Git packages (`apsis add` / `apsis fetch`, `E0024`), and 5 verifiable VM targets (`solana-sbpf`, `ebpf`, `evm`, `zkvm-rv64`, `wasm-contract`, `E0433`). |
| §12 Self-Hosting (`apsisc`, `proof_kernel` & 5-Domain `protocol_model` in Pure Apsis) | ✅ Implemented | Complete pure-Apsis compiler, formal verifier, Stage-3 runtime, `.apc` proof-certificate kernel & 5-domain concurrent retry model checker (`selfhost/lexer.apsis`, `parser.apsis`, `unifier.apsis`, `smt.apsis`, `ir.apsis`, `codegen_arm64.apsis`, `codegen_x86_rv64.apsis`, `codegen_wasm_chain.apsis`, `codegen_accel.apsis`, `runtime.apsis`, `compiler.apsis`, `proof_kernel.apsis`, `protocol_model.apsis`; ~19,500 lines) implementing the full surface grammar, Tier-1 SI unit/frame/shape/linear/effect/`@perceive`/`@shard` unifier, zero-vtable `@multimethod` dispatch, `@profile(enterprise_eft)` float-free verification, bounded `forall`/`exists` quantifiers, recursive & loop `decreases` termination, `omega`+`cc`+`grind`+`ghost calc` SMT prover, `apsisc prove -o cert.apc` + pure-Apsis `.apc` Farkas/cut proof kernel, 5-domain pure-Apsis concurrent retry BFS (`protocol_model.apsis` across Space CCSDS FARM-1, ATC CPDLC, SIL-4 Rail ETCS, Medical Bolus, and Enterprise EFT), pure-Apsis `SHA-256`/`Keccak-256`/`SHA3-256`, the 25 self-hosted target emitters, and pure-Apsis `perceive`/`shard`/`daemon` Stage-3 subsystems—proved in CI with `SHA-256(apsisc_stage2) == SHA-256(apsisc_stage3)`. |
