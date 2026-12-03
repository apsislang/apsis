# Apsis Language Specification (v1.1)

**Website:** https://apsislang.org  
**Source Extension:** `.apsis` | **Toolchain:** `apsis` (`apsisc`, `apsisd`, `apsis-lsp`)

**Apsis** (*apsislang*) is a statically typed, zero-garbage-collection systems and intelligence programming language. Named after the **apsis** in orbital mechanics—the two extreme points of a single orbit (**periapsis**, closest approach to bare silicon and deterministic timing; **apoapsis**, highest-altitude abstraction across neural networks, physical world models, and distributed clusters)—Apsis binds bare-metal systems engineering and frontier probabilistic computing under a single conserved mathematical type system.

---

## 1. Architectural Philosophy: Periapsis to Apoapsis, Small Core

Modern engineering stacks suffer from an **Eight-Language Tax**: firmware and kernels are written in C or Rust, ML models are trained in Python, hot kernels are rewritten in C++ and CUDA, robotics pipelines are glued together with ROS and YAML, shaders live in GLSL/MSL, schemas live in Protobuf/SQL, and quantum circuits are scripted in Qiskit. Every boundary introduces serialization overhead, silent unit/frame bugs, memory unsafety, and semantic drift.

Conversely, baking every scientific and systems domain directly into a monolithic language grammar creates an unmaintainable, slow compiler. Apsis solves both problems through **The Apsis Quartet** (four orthogonal core laws) paired with **Zero-Cost Domain Hooks**:

1. **Value Exclusivity without Lifetimes:** Mutable Value Semantics (`let`, `inout`, `take`) + deterministic region/DMA arenas (`Arena`) deliver Rust-grade memory and concurrency safety with zero garbage collection and zero `'a` lifetime annotations.
2. **Unified Static Geometry & Physics:** SI dimensional units (`unit`), chain-canceling 3D coordinate frames (`space` / `Pose[A -> B]`), symbolic tensor shapes (`Tensor[T, Shape]`), range refinements (`in lo..=hi`), and bit-exact hardware layouts (`@layout`) are checked at compile time with zero runtime storage overhead.
3. **Epistemic Provenance & Algebraic Capabilities:** Untrusted inputs (`Untrusted[T]`) and probabilistic outputs (`Claim[T]` from LLMs, noisy sensors, world-model rollouts, or QPU shots) are distinct from deterministic values (`T`). Functions declare side-effect capabilities (`with !IO, !Actuator, !Infer`), and no `Claim[T]` can reach a side-effecting capability without passing a deterministic `.verify(...)` gate.
4. **Linear Resource & Physical Envelopes:** Substructural linear types (`~Budget`, `~Qubit`, `~Cap`) enforce conservation laws—bounding tokens, tail latency, heap bytes, wattage (`@envelope`), and quantum No-Cloning at compile time.

Everything else—machine learning (`std.nn`), robotics world models (`std.world`), bioinformatics (`std.bio`), relational analytics (`std.db`), spatial shaders (`std.ui`), cryptography (`std.crypto`), and quantum circuits (`std.quantum`)—lives in modular libraries powered by compile-time literals (`@literal`), sub-byte memory traits (`BitPack`), and MLIR algebraic fusion rules (`@rewrite`).

---

## 2. Lexical Structure & Ergonomic Syntax

Apsis prioritizes visual clarity, minimal punctuation, and LL(k)-friendly unambiguous grammar for both human engineers and compiler-integrated verification tools.

### 2.1 Bindings, Algebraic Data Types & Pattern Matching
* `name := expr` declares an immutable binding with local type inference.
* `name: Type = expr` declares an immutable binding with an explicit type annotation.
* `mut` permits mutation within the declaring lexical scope.
* `type` defines product types (records) and aliases; `enum` defines tagged sum types with exhaustive `match`. Apsis has **no `null`**, **no `undefined`**, and **no implicit numeric widening**.
* Generic and parameterized types uniformly use square brackets (`Result[T, E]`, `Array[T, N]`, `Tensor[bf16, [B, N, D]]`).
* Closures uniformly use pipe syntax: `|x| expr` or `|x, y| { ... }`.

```rust
// Immutable inferred binding and explicit typed mutable binding
node_id := "apsis-flight-01"
mut tick_count: u64 = 0

// Product type (struct) with dimensional scalar
type TelemetryPacket = {
    seq_id: u32,
    altitude: f32[m],
    valid: bool,
}

// Algebraic Data Type (sum type) with range-refined payload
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

## 3. Memory Model, Hardware Control & Execution Envelopes

Apsis operates with **zero garbage collection** and **zero hidden heap allocations**, scaling down to `@profile(freestanding)` microcontrollers, OS kernels, avionics, and high-frequency trading engines.

### 3.1 Mutable Value Semantics (MVS)
Inspired by Val/Hylo and Swift exclusivity laws, Apsis eliminates Rust's borrow-checker lifetime virality (`'a`, `RefCell`, `Pin`) via three parameter conventions:
* **`x: T` (Default `let` borrow):** Logical immutable value. Primitives and small structs (`<= 16` bytes) pass in registers; larger values pass by zero-copy non-aliasing read-only pointer automatically.
* **`inout x: T` (Exclusive mutation):** Grants unique mutable access across the call. Both the signature and call site (`update(inout state)`) mark `inout` explicitly. The compiler statically forbids overlapping `inout` projections (`swap(inout arr[i], inout arr[i])` is caught unless `i != j` is proven).
* **`take x: T` (Ownership transfer):** Consumes `x` and invalidates the caller's binding at compile time, enabling zero-copy buffer handoff across threads, arenas, or hardware devices.

### 3.2 Lexical Region Arenas, Memory Places & Bit-Exact `@layout`
* **Deterministic Arenas (`Arena`):** Dynamic collections (`Vec`, `Map`, `Str`) allocate into an explicit or scope-bound `Arena`, freeing entire object graphs in `O(1)` pointer bump reset at scope exit with zero fragmentation.
* **Explicit Memory Residency (`Place`):** Buffers and tensors carry static memory-space provenance (`Host`, `Unified`, `Device[gpu]`, `MMIO`, `Enclave`). On unified-memory silicon (Apple Silicon, Grace Hopper, Jetson DMA), CPU and GPU/NPU share zero-copy `Unified` arenas; across discrete PCIe buses, cross-device movement requires an explicit `transfer(take buf, to: gpu0)`—preventing accidental synchronous stalls in hot loops.
* **Bit-Exact `@layout` Clauses:** Enforces exact bit widths, offsets, alignment, and endianness for MMIO hardware registers and zero-copy wire protocols.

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
  * `wcet: 100_us` — Proves static Worst-Case Execution Time bounds (forbidding unbounded loops, indirect recursion, and dynamic dispatch).
  * `max_heap: 0_B` — Guarantees zero dynamic allocation along the entire call graph.
  * `watts: 8.0_W` — Guides the MLIR `apsis.envelope` backend to cap SIMD/tensor issue width, emit DVFS hints, or select quantized kernels to stay within thermal/power budgets.
* **`@enclave`:** Compiles security-critical or safety-interlock functions into hardware Trusted Execution Environments (ARM TrustZone/CCA, RISC-V PMP/Keystone, Intel TDX, Apple Secure Enclave), isolating deterministic safety gates from untrusted host or AI memory.
* **Certification Profiles (`@profile(do178c_a)`, `@profile(iso26262_d)`, `@profile(freestanding)`):** Enforces subset rules and emits machine-checkable proof certificates alongside compiled binaries.

---

## 4. Two-Tier Static Verification, Refinements & Contracts

Most formal verification languages fail in practice because invoking an SMT solver on every line destroys compile times. Apsis uses a **Two-Tier Verification Engine**:
* **Tier 1 (Sub-millisecond Built-In Solver):** Handles SI unit Abelian-group algebra, 3D reference-frame chain cancellation, linear range propagation, and affine tensor-shape unification directly in the typechecker with deterministic `< 1 ms` latency.
* **Tier 2 (Cached Parallel Z3 SMT):** Dispatches nonlinear `requires`, `ensures`, `invariant`, and bit-vector equivalence obligations to embedded Z3 workers, caching proof hashes in `apsis.lock` so unchanged functions verify in `< 0.5 ms`. When a proof fails, `apsisc` prints a concrete **counterexample input** showing exact variable values that violate the contract.

### 4.1 Refinement Subtypes, `distinct` Types & `ghost` Proofs
* **Refinement Subtypes:** Constrain scalars or records (`u16 in 1..=4096`, `f32[m] in 0.0_m..=120_000.0_m`). Verified statically when bounds are provable, checked once at deserialization boundaries, and compiled into logit masks during structured AI `infer`.
* **Nominal `distinct` Types:** Prevents mixing structurally identical primitives (`distinct type PhysAddr = usize` vs. `distinct type VirtAddr = usize`).
* **Design-by-Contract & `ghost` State:** Functions specify `requires` preconditions, `ensures` postconditions, loop `decreases` variants, and `ghost` proof code erased completely from machine code. Pure functions (those with no `with !Effect` clause) can be called directly inside contracts.

```rust
unit m
unit s

type Altitude = f32[m] in 0.0_m..=120_000.0_m
type VerticalVel = f32[m/s] in -1_000.0_m/s..=10_000.0_m/s

fn safe_descent_rate(alt: Altitude, vel: VerticalVel) -> VerticalVel
    requires alt > 10.0_m
    ensures |rate| rate <= 0.0_m/s && rate >= -50.0_m/s
{
    target := -(alt * 0.15_s^-1)
    return clamp(target, -50.0_m/s, 0.0_m/s)
}
```

---

## 5. Algebraic Effects, Epistemic Safety & Progressive Crystallization

Apsis treats probabilistic AI models and noisy physical sensors as first-class citizens while making prompt injection, hallucinated side effects, and runaway token/latency spend **compile-time type errors**.

### 5.1 Algebraic Capabilities (`with !Effect`) & Zero-Mock Deterministic Replay
* **Pure by Default:** Any function without a `with !Effect` clause is mathematically pure and deterministic—safe for compile-time evaluation, lock-free parallelization, memoization, and contract verification.
* **Explicit Capability Rows:** Side effects are tracked in signatures (`!IO`, `!Net`, `!DB`, `!Infer`, `!Sensor`, `!Actuator`, `!Clock`, `!Entropy`, `!GPU`, `!QPU`, `!Unsafe`).
* **Deterministic Effect Handlers (`handle ... with`):** Because every non-deterministic boundary (`!Clock`, `!Sensor`, `!Infer`, `!Net`) is an algebraic effect, engineers can execute unmodified production code inside `handle mission_step() with FlightReplay(trace)` to reproduce field incidents bit-for-bit in milliseconds without brittle mock frameworks.

### 5.2 Taint Tracking (`Untrusted[T]`) & Epistemic Gating (`Claim[T]`)
* **Taint Isolation:** External network payloads, user text, and file bytes enter as `Untrusted[Str]` or `Untrusted[Bytes]`. Interpolating `Untrusted[Str]` into a system prompt, SQL query, or shell command is a compile-time error.
* **Epistemic Provenance (`Claim[T]`):** Probabilistic operations (`infer`, `perceive`, `simulate_batch`, quantum shot sampling) return `Claim[T]`, wrapping a candidate `T` with log-probability, calibration confidence, and provenance metadata.
* **The Epistemic Gate Law:** `Claim[T]` has no field access to mutate the world and **cannot** cross into `!Actuator`, `!DB`, `!Net`, or `@enclave` functions until unwrapped via `.verify(|candidate| predicate)` (returning `Result[T, VerifyError]`) or `.verify_or(|candidate| predicate, fallback)`.

### 5.3 Linear Resource Budgets (`~Budget`) & Guarded `@crystallize`
* **Linear Types (`~`):** A type prefixed with `~` satisfies substructural linearity: it must be consumed exactly once or explicitly attenuated—never implicitly copied or silently dropped. `~Budget[Tokens, Time, Joules]` bounds AI inference spend and tail latency statically across loops and branches.
* **Guarded Self-Distillation (`@crystallize`):** Functions marked `@crystallize` initially execute structured `infer` calls while logging verified `(input, output)` pairs to the `apsisd` daemon. Once trace coverage and calibration thresholds are met, `apsisd` compiles a compact deterministic fast-path (quantized MLP or SIMD decision DAG), hot-swapping it via lock-free RCU. Crucially, every crystallized fast-path embeds a **< 1 µs conformal out-of-distribution (OOD) guard** *and* still runs the deterministic `.verify(...)` gate—automatically falling back to full reasoning whenever input distribution shifts.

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

    // AOT grammar masking guarantees token stream decodes strictly into TriageRoute
    proposal: Claim[TriageRoute] = infer[TriageRoute](inout budget) {
        system: "Classify telemetry alert into deterministic triage route.",
        user: clean,
    }

    // Epistemic Gate: must satisfy deterministic contract even after @crystallize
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

Apsis replaces fragmented Python + PyTorch + ONNX + TensorRT pipelines with native tensor algebra and MLIR kernel fusion in one source file:

* **Symbolic Shape-Checked Tensors:** `Tensor[DType, [B, Seq, Heads, Dim]]` verifies dimension compatibility, broadcasting, `einsum` contractions, and reshape invariants at compile time via Tier-1 affine unification (escalating to Z3 for dynamic split/pad arithmetic). Shape mismatches fail in milliseconds during `apsis check`, never 4 hours into a cluster training run.
* **First-Class Sub-Byte & Microscaling Scalars:** `f64`, `f32`, `bf16`, `f16`, `fp8_e4m3`, `fp8_e5m2`, `mxfp4`, `i4`, and `i2` are native scalar types with hardware-accelerated packing/unpacking.
* **Stateless Functional Autodiff (`grad` & `value_and_grad`):** Because Apsis uses MVS rather than hidden mutable `.grad` pointers on tensors, differentiation is a pure higher-order compiler transform (`value_and_grad(loss_fn)(weights, batch)`). There is **never a forgotten `.zero_grad()` bug**, and the MLIR backend fuses forward ops, activations, and reverse-mode adjoints into single SRAM-resident GPU/NPU kernels.
* **SPMD Collective Scaling (`@shard` / `@swarm`):** Annotates tensor axes across device meshes (`@shard(mesh: [tp: 8, dp: 64])`), automatically inserting overlapping NCCL/RDMA all-reduce and reduce-scatter collectives in MLIR.

```rust
fn rms_norm[B: usize, D: usize](
    x: Tensor[bf16, [B, D]],
    weight: Tensor[bf16, [D]],
) -> Tensor[bf16, [B, D]] {
    scale := rsqrt(mean(square(x), axis: 1, keep_dims: true) + 1.0e-6_bf16)
    return x * scale * weight
}

fn train_step[B: usize, V: usize](
    inout model: Transformer[bf16, V],
    tokens: Tensor[u32, [B, 2048]],
    lr: f32,
) -> f32 with !GPU {
    (loss, d_model) := value_and_grad(|m| cross_entropy_loss(m.forward(tokens), tokens))(model)
    adamw_update(inout model, d_model, lr)
    return loss
}
```

---

## 7. Spatial Reference Frames, Multimodal Perception & World Models

Apsis is engineered from first principles for embodied robotics, autonomous vehicles, drones, and spatial computing:

* **Chain-Canceling Reference Frames (`space` & `Pose[From -> To]`):** Coordinate frames (`space World`, `space Body`, `space Lidar`) parameterize points, vectors, twists, and rigid-body transforms. Multiplying `T_body_world: Pose[Body -> World, m]` by `p_body: Point3[Body, m]` yields `Point3[World, m]`. Multiplying transforms in reversed order is an immediate compile-time frame error.
* **Unified Compute & Graphics Shaders (`@shader`):** Functions marked `@shader` share exact struct layouts, SI units, and `space` types with host code, compiling directly to SPIR-V, Metal, or WebGPU WGSL with zero descriptor-binding glue.
* **Zero-Copy Sensor Streams (`@perceive`):** Binds MIPI/CSI camera frames, LiDAR point clouds, and IMU rings directly into DMA-backed `Unified` arenas as time-stamped `Claim[Frame]` values.
* **Counterfactual Rollouts (`simulate_batch`) & Physical `invariant`:** Evaluates parallel candidate control trajectories against analytical physics or learned latent world models (`std.world`) within a hard latency budget. Any rollout state violating a type's `invariant` block (ground collision, actuator torque saturation, thermal/voltage floor) is automatically rejected before an actuator command can be issued.
* **Causal Flight Recorder (`Timeline[T]`):** Lock-free zero-allocation ring buffer capturing state transitions, effect inputs, and epistemic gate witnesses for deterministic `apsis replay` post-mortems.

```rust
unit m; unit s; unit V; unit W
space World; space Body

type DroneState = {
    pose:    Pose[Body -> World, m],
    vel:     Vec3[World, m/s],
    battery: f32[V],
}
invariant {
    self.pose.origin().z >= 0.5_m,
    self.vel.norm() <= 30.0_m/s,
    self.battery >= 14.0_V,
}

@envelope(wcet: 4_ms, max_heap: 0_B, watts: 10.0_W)
fn select_control(
    state: DroneState,
    goal: Point3[World, m],
    candidates: Array[RotorCmd, 16],
    inout budget: ~Budget[Time: 3_ms],
) -> RotorCmd with !GPU {
    rollouts: Array[Claim[Trajectory[DroneState]], 16] = simulate_batch(
        initial: state,
        actions: candidates,
        horizon: 400_ms,
        dt: 10_ms,
        using: inout budget,
    )

    return rollouts
        |> filter_verified(|traj| traj.satisfies_invariants())
        |> argmin_by(|traj| traj.terminal_distance_to(goal))
        |> unwrap_or(RotorCmd.emergency_hover())
}
```

---

## 8. Reversible & Quantum Computing via Orthogonal Core Primitives

Rather than bolting bespoke quantum grammar onto the parser, Apsis models hybrid classical-quantum programs *directly* from its existing linear types (`~`), reversible adjoint transform (`adjoint`), and epistemic `Claim[T]` types:

* **Compile-Time No-Cloning (`~Qubit`):** Because `~Qubit` is linear, duplicating an unmeasured qubit (`q2 := q1`) or letting it go out of scope without measurement or uncomputation is rejected by the standard linearity checker.
* **First-Class `adjoint` & `with_ancilla`:** Pure unitary blocks are invertible via `adjoint(f)`. Scratch qubits allocated in `with_ancilla(|inout anc| ...)` automatically synthesize and execute `adjoint` uncomputation at scope exit, disentangling ancillas cleanly back to `|0>`.
* **Hybrid Classical-Quantum Differentiation:** `value_and_grad` differentiates seamlessly across classical `Tensor` layers and parameterized `@quantum` circuits via MLIR parameter-shift / adjoint state-vector lowering, targeting QIR hardware (IonQ, Quantinuum, IBM) or fused GPU tensor-network simulators.

```rust
import std.quantum.{Qubit, Ry, cnot, with_ancilla, sample_z}

@quantum
fn entangle_layer(theta: f32[rad], inout q: ~Qubit) {
    with_ancilla(|inout anc| {
        Ry(theta, inout q)
        cnot(control: q, target: inout anc)
    }) // `anc` is automatically uncomputed via adjoint() and released
}

fn measure_observable(
    theta: f32[rad],
    inout shots: ~Budget[Shots: 1024],
) -> Claim[f32] with !QPU {
    return sample_z(inout shots, || {
        mut q: ~Qubit = Qubit.zero()
        entangle_layer(theta, inout q)
        return take q
    })
}
```

---

## 9. Zero-Cost Domain Extensibility ("Infinite Domains")

Domain libraries achieve first-class syntax, custom bit-level memory density, and compiler-fused kernels without modifying `apsisc`:

### 9.1 Sandboxed Compile-Time Literals (`@literal`)
Libraries register typed string and numeric literals (`dna"ACGT..."`, `sql"SELECT ..."`, `regex"..."`, `smiles"..."`, `ip"10.0.0.1/24"`) compiled to deterministic Wasm/HIR bytecode inside the compiler sandbox. Syntax errors, SQL schema mismatches, or invalid bases surface instantaneously as squiggly IDE diagnostics at compile time, emitting packed static data into `.rodata` with zero runtime parsing.

### 9.2 Sub-Byte Representations (`BitPack` & `@soa`)
Types implementing `BitPack` define custom sub-byte encodings (such as 2-bit nucleotides in `std.bio` or delta-packed order books in `std.fin`). Combined with `@soa` (compile-time Struct-of-Arrays transformation), domain collections auto-vectorize cleanly across AVX-512, ARM SVE2, and GPU warps.

### 9.3 Verified Algebraic MLIR Rewrite Rules (`@rewrite`)
Library authors attach declarative pattern-to-pattern `@rewrite` rules verified for semantic equivalence by Z3. During release builds, MLIR applies these rules to fuse high-level domain pipelines (relational joins + tensor projections, or k-mer filtering + SIMD Smith-Waterman) into single zero-allocation compute kernels.

---

## 10. Verified C/C++/Assembly Interop, Lifting & Auditable Synthesis

Apsis is designed for incremental adoption inside real-world C, C++, Rust, and Python codebases—never requiring a risky "rewrite the world" migration:

* **Zero-Overhead C/C++ ABI & Header Ingestion (`@import_c`):** Directly parses C headers and C++ value structs via embedded Clang AST bindings, mapping buffer/length pairs and non-null annotations into safe Apsis slice/refinement signatures at module boundaries.
* **Verified Binary & Legacy Lifting (`apsis lift`):** Lifts legacy C routines or raw `x86_64` / `aarch64` / `riscv64` assembly blocks into SSA MLIR and readable `.apsis` source code, using Z3 bit-vector equivalence checking to prove the safe Apsis replacement matches original register/memory semantics across all inputs.
* **Auditable Synthesis & Counterexample Repair (`@synthesize` / `apsis repair`):** Unlike black-box AI codegen, Apsis never silently mutates broken code behind the developer's back during `apsis build`. Instead:
  * `@synthesize` materializes human-readable `.apsis` implementations pinned in source control and verified against `requires`/`ensures` contracts by Z3 + property fuzzing.
  * When a contract fails, `apsis repair` uses Z3 counterexample traces to propose minimal source diffs that are surfaced only if they pass full formal verification.

---

## 11. Modular Standard Library Ecosystem (`std.*`)

All domain modules are written in pure Apsis on top of the same core memory, unit, tensor, and capability primitives:

| Module | Domain | Key Capabilities |
| :--- | :--- | :--- |
| **`std.core` / `std.os`** | Systems & Kernels | Freestanding primitives, `Arena`/`Pool` allocators, lock-free atomics, `@layout` MMIO, deterministic RTOS scheduler |
| **`std.units` / `std.space`** | Physics & Geometry | SI units, rigid-body `Pose[A -> B]`, twists/wrenches, quaternions, camera intrinsics |
| **`std.nn` / `std.optim`** | Machine Learning | Shape-checked `Linear`, `FlashAttention`, `RMSNorm`, `MoE`, functional `AdamW`, `@shard` collectives, `mxfp4`/`i4` quantization |
| **`std.world`** | Embodied Robotics | Differentiable rigid/contact physics, latent world-model `simulate_batch`, trajectory optimization, `Timeline` flight recorder |
| **`std.ui`** | Spatial & 2D/3D UI | Zero-GC retained/immediate scene graph, GPU SDF text, `@shader` 120+ Hz rendering |
| **`std.db` / `std.arrow`** | Data & Graph Systems | Compile-time schema-checked `sql"..."`, zero-copy Arrow columnar tensors, GPU graph analytics |
| **`std.bio` / `std.chem`** | Life Sciences | 2-bit packed `dna"..."`/`rna"..."`, SIMD alignment, FM-index, molecular graph tensors |
| **`std.crypto` / `std.dist`** | Security & Consensus | Constant-time `@enclave` post-quantum primitives, Z3-verified ZKP gadgets, deterministic Raft/Paxos |
| **`std.fin`** | Quantitative Finance | Exact decimal/currency `unit` algebra, functional `grad` Greeks/PDEs, kernel-bypass wire codecs |
| **`std.quantum`** | Quantum Computing | Linear `~Qubit` gates, automatic `with_ancilla` uncomputation, QIR hardware lowering, GPU tensor-network sim |
