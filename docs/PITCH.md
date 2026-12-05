The modern systems + AI stack is held together with duct tape.

We train models in Python, pray tensor shapes don't crash 4 hours into a run, rewrite hot kernels in C++ and CUDA, wrap sensors in ROS, write shaders in GLSL/MSL, fight Rust lifetimes in firmware, and pass untrusted LLM strings straight into production tools.

The "two-language problem" has mutated into an eight-language tax—sitting on top of 5 million lines of slow C++/LLVM compiler bloat.

We're building **Apsis** (https://apsislang.org): a zero-GC, sovereign systems and intelligence language with **zero LLVM/C++ lock-in** and a two-tier theorem prover.

In orbital mechanics, an *apsis* marks the two extremes of a single orbit: **periapsis** (closest approach to bare silicon) and **apoapsis** (highest-altitude intelligence)—governed by one set of conservation laws.

Sub-25ms incremental builds. Zero garbage collection. Zero Rust-style lifetime annotations (`'a`). Designed to self-host into a single ~15 MB zero-dependency static binary.

What makes **Apsis** (`*.apsis`) fundamentally different:

1. **Memory & Concurrency Safety Without Lifetime Soup (`let` / `inout` / `take`):**
Mutable Value Semantics + zero-copy unified DMA arenas give you Rust-grade aliasing guarantees, `noalias` SIMD vectorization, and race-free structured concurrency (`task.scope`) without writing a single `'a`, `Pin`, `Send`, or `RefCell`. Scale down to 0-heap `@profile(freestanding)` microkernels and bit-exact `@layout` MMIO registers.

2. **One File from Cluster Training to a 10W Drone NPU (`Tensor` + `value_and_grad`):**
Delete the Python -> ONNX -> TensorRT rewrite pipeline. Apsis proves symbolic tensor shapes at compile time, eliminates `.zero_grad()` state bugs with pure functional `value_and_grad`, shards across GPU clusters via `@shard`, emits direct `PTX` / `SPIR-V` / `MSL` GPU kernels, and compiles the exact same model to `mxfp4`/`i4` under a static `@envelope(wcet: 4_ms, watts: 10.0_W)` hardware budget.

3. **Physics, Coordinate Frames & World Models in the Type System (`unit` + `Pose` + `simulate_batch`):**
SI units (`m`, `s`, `V`, `W`) and chain-canceling 3D transforms (`Pose[Body -> World] * Pose[Camera -> Body]`) resolve in `< 1ms` at compile time—making Mars Climate Orbiter unit bugs and inverted transform matrices impossible. Run parallel counterfactual `simulate_batch` rollouts against physics or learned world models; any trajectory violating a physical `invariant` is trapped before an actuator moves.

4. **Compile-Time Hallucination & Prompt-Injection Gates (`Untrusted[T]` -> `Claim[T]`):**
Probabilistic outputs (LLMs, noisy sensors, world-model rollouts) return `Claim[T]`, not raw `T`. The compiler physically forbids passing a `Claim[T]` into `!DB`, `!Net`, or `!Actuator` capabilities until it passes a deterministic `.verify()` contract—backed by `< 40µs`/token AOT grammar masking, linear `~Budget[Tokens, Time]` caps, and conformal-guarded `@crystallize` distillation into native code.

5. **Zero-Mock Deterministic Flight Replay (`with !Effect` + `Timeline`):**
Every non-deterministic boundary (`!Sensor`, `!Infer`, `!Clock`, `!Net`) is a zero-allocation algebraic effect. Swap in `FlightReplay(trace)` to replay any field crash or AI edge case bit-for-bit in milliseconds.

6. **Sovereign Compiler, Infinite Domains (`@literal` + `@rewrite` + `~Qubit`):**
No 400 MB LLVM dependency: flat `@soa` `ApsisIR`, `@layout` machine encoders, and verified `@rewrite` passes compile everything from 2-bit packed `dna"..."` genomics and schema-checked `sql"..."` Arrow analytics to quantum circuits where linear `~Qubit` types enforce the No-Cloning Theorem and `with_ancilla` auto-uncomputes via `adjoint`.

From bare-metal MMIO registers to frontier world models—one language, one sovereign compiler, zero glue code.

Follow the build at **https://apsislang.org**
