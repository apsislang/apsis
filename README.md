<div align="center">
  <a href="https://apsislang.org">
    <img src="docs/assets/apsis-hero.svg" alt="Apsis — Systems Programming with Contracts and Automated Proofs" width="100%" />
  </a>

  <br />

  <p>
    <a href="https://github.com/apsislang/apsis/releases/tag/v0.4.0"><img src="https://img.shields.io/badge/release-v0.4.0-38bdf8?style=flat-square&logoColor=white" alt="Release v0.4.0" /></a>
    <a href="https://github.com/apsislang/apsis/actions"><img src="https://img.shields.io/github/actions/workflow/status/apsislang/apsis/ci.yml?branch=main&style=flat-square&label=CI%20%26%20Prover" alt="CI & Prover" /></a>
    <a href="https://apsislang.org/playground/"><img src="https://img.shields.io/badge/playground-Godbolt%20%2B%20SMT%20Live-a78bfa?style=flat-square" alt="Live WebAssembly Playground" /></a>
    <a href="docs/SPECIFICATION.md"><img src="https://img.shields.io/badge/dependencies-0%20crates%20%C2%B7%200%20LLVM-f59e0b?style=flat-square" alt="Zero External Dependencies & Zero LLVM" /></a>
    <a href="#26-direct-compilation-targets"><img src="https://img.shields.io/badge/targets-26%20(CPU%20%C2%B7%20BPF%20%C2%B7%20Solana%20%C2%B7%20EVM%20%C2%B7%20GPU%20%C2%B7%20QPU%20%C2%B7%20ZK)-34d399?style=flat-square" alt="26 Targets" /></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0%20WITH%20LLVM--exception-64748b?style=flat-square" alt="License" /></a>
  </p>

  <p>
    <a href="https://apsislang.org"><strong>Website</strong></a> ·
    <a href="https://x.com/apsislang"><strong>X (@apsislang)</strong></a> ·
    <a href="https://apsislang.org/tour/"><strong>Interactive Tour</strong></a> ·
    <a href="https://apsislang.org/docs/"><strong>Stdlib &amp; Error Reference</strong></a> ·
    <a href="https://apsislang.org/specs/"><strong>Formal Specs &amp; EBNF</strong></a> ·
    <a href="https://apsislang.org/playground/"><strong>6-Tab Web Playground</strong></a> ·
    <a href="docs/SPECIFICATION.md"><strong>Language Specification</strong></a> ·
    <a href="docs/THREAT_MODEL.md"><strong>Threat Model &amp; TCB</strong></a>
  </p>
</div>

---

## Systems programming with contracts and automated proofs.

**Apsis** (`.apsis`) is an experimental systems language with Ada/SPARK-style safety checks. Write what a function requires and what it guarantees. The compiler checks those contracts alongside physical units, 3D coordinate frames, linear resources, and memory budgets. **Zero GC. Zero LLVM.**

```apsis
@total
@envelope(max_heap: 0_B, max_stack: 192_B)
fn boost(throttle: i64) -> i64
requires { throttle >= 0 && throttle <= 90 }
ensures { result.now <= 100 }
{
    return throttle + 10
}

fn main() -> i64 {
    return boost(90)
}
```

Design by contract gives each side a job:
- **Caller preconditions (`requires`):** every caller must prove `throttle` lies in `0..=90` (`E0507`).
- **Return guarantees (`ensures`):** `boost` must prove its return value is at most `100` (`E0501`) within `0 B` of heap and `192 B` of machine stack (`E0414`).
- **Automated proofs (`@total`):** for a `@total` function, Apsis's built-in `omega` / `grind` / `cc` prover requires constructive proofs of preconditions, postconditions, array/slice bounds (`E0508`), loop `invariant`s (`E0506`), and `decreases` termination (`E0512`). [**Try changing `+ 10` to `+ 11` in the browser playground →**](https://apsislang.org/playground/#contracts)

---

## Periapsis to Apoapsis in One Conserved Type System

In orbital mechanics, an **apsis** marks the two extreme points of a single orbit:

- **Periapsis (Bare Silicon)** — `@profile(freestanding)`, bit-exact `@layout` MMIO hardware registers, zero-heap `~Arena` regions, interrupt service routines (`@isr`), and static `@envelope(wcet, max_heap, max_stack, watts)` cycle/stack/power bounds.
- **Apoapsis (Verified Compute)** — compile-time SI `unit` algebra, chain-canceling 3D `Pose[A -> B]` coordinate frames, shape-checked `Tensor` algebra with stateless 1st- and 2nd-order `value_and_grad` autodiff, linear `~Qubit` quantum circuits, and `Claim[T]` epistemic safety gates.

Apsis checks both under **one type system and contract prover**—and compiles directly to **26 native CPU, Solana sBPF, Linux Kernel eBPF, Ethereum EVM, PolkaVM/zkVM, GPU, Quantum, WebAssembly, and Zero-Knowledge targets** with **zero external Rust crates, zero C++, zero LLVM, zero Clang, zero NVCC, and zero system linker dependency**.

```apsis
import std.units
import std.space

// 1. PERIAPSIS — Bit-exact 32-bit thruster valve MMIO register (0 heap bytes)
@layout(bits: 32, endian: Little, align: 4)
type ThrusterReg = {
    armed:    u1  @ 0..1,
    throttle: u15 @ 1..16,
    crc16:    u16 @ 16..32 = 0,
}

// 2. APOAPSIS — SI units + SE(3) frames + Epistemic AI gate + SMT-verified contract
@envelope(wcet: 50_us, max_heap: 0_B)
fn guide_lander(
    t_body_world: Pose[Body -> World, m],
    t_cam_body:   Pose[Camera -> Body, m],
    target_cam:   Point3[Camera, m],
    ai_thrust:    Claim[i64],
    inout budget: ~Budget[Tokens: 256, Time: 5_ms],
) -> ThrusterReg with !Actuator
    ensures |reg| reg.throttle <= 1000
{
    // Compile-time groupoid cancellation: Pose[Body->World] * Pose[Camera->Body] => Pose[Camera->World]
    t_cam_world: Pose[Camera -> World, m] = t_body_world * t_cam_body
    _world_pt: Point3[World, m] = t_cam_world * target_cam

    // Epistemic Gate Law: unverified Claim[i64] cannot touch !Actuator without .verify_or(...)
    safe_pct := ai_thrust.verify_or(|p| p >= 0 && p <= 1000, fallback: 250)
    consume_tokens(inout budget, 32)

    return ThrusterReg { armed: 1, throttle: safe_pct, crc16: 0 }
}
```

---

## The Apsis Quartet

<div align="center">
  <img src="docs/assets/apsis-quartet.svg" alt="The Apsis Quartet — Value Exclusivity, Static Physics & Geometry, Epistemic Provenance, Linear Conservation" width="100%" />
</div>

| Pillar | Static Mechanism | Failure Class Eliminated |
| :--- | :--- | :--- |
| **Value Exclusivity** | Mutable Value Semantics (`let`, `inout`, `take`), Hylo zero-copy projections, linear `~Arena` regions | GC pauses, data races, and viral `'a` / `Pin` / `Send` lifetime annotations |
| **Physics & Geometry** | `< 1 ms` Tier-1 solver for SI `unit` exponents, `Pose[From -> To]` frames, `Tensor` shapes & `@layout` bits | Unit-conversion Mars-orbiter crashes, inverted 3D transforms & late training shape panics |
| **Epistemic Provenance** | `Untrusted[T]` taint, `Claim[T] -> .verify_or(...)` gates, constant-time `Secret[T]`, algebraic `with !Effect` | Prompt injection, hallucinated `!Actuator`/`!DB` side effects, timing leaks & brittle mocks |
| **Linear Conservation** | Substructural `~Budget[Tokens, Time]`, `~Qubit` No-Cloning, `@envelope(wcet, max_heap, watts)` | Runaway tail latency/token spend, thermal throttling & ancilla entanglement leaks |

---

## Zero-LLVM Native Benchmarks (Apple Silicon ARM64)

<div align="center">
  <img src="docs/assets/apsis-benchmarks.svg" alt="Apsis Zero-LLVM Native ARM64 Benchmarks vs Apple Clang -O3 and Rust rustc -O" width="100%" />
</div>

Reproducible locally via [`bash benches/run_bench.sh`](benches/run_bench.sh) (median of 3 runs on Apple Silicon ARM64, bit-exact exit codes verified across Apsis Zero-LLVM Mach-O ARM64, Apple Clang `clang++ -O3`, and Rust `rustc -C opt-level=3`):

| Workload | Apsis (`0-LLVM`) | `rustc -O` | `clang++ -O3` | Result & Key Zero-LLVM Optimization |
| :--- | :---: | :---: | :---: | :--- |
| **[`bench_verified_index`](benches/bench_verified_index.apsis)** (100M indirect lookups) | **22.6 ms** | 25.9 ms | 150.4 ms | **#1 · 6.65× vs Clang** — SMT bounds proof + 4× unrolled 1-instruction `LDR` |
| **[`bench_ndjson`](benches/bench_ndjson.apsis)** (128 MB SWAR NDJSON delimiter scan) | **19.7 ms** | 22.8 ms | 25.4 ms | **#1 · 1.29× vs Clang (6.5 GB/s)** — Known-Zero-Bits + 64-bit ARMv8-A `DecodeBitMasks` + 4-wide affine ring |
| **[`bench_arena_32`](benches/bench_arena_32.apsis)** (2M frames × 32, cross-fn) | **22.0 ms** | 42.6 ms | 49.8 ms | **#1 · 2.26× vs Clang** — 4-wide affine ring parallelization + 128-bit `STP`/`LDP` |
| **[`bench_arena_256`](benches/bench_arena_256.apsis)** (500K frames × 256, cross-fn) | **95.5 ms** | 132.6 ms | 131.8 ms | **#1 · 1.38× vs Clang** — liveness-shared register promotion (0 spills) + strided `LDP` |
| **[`bench_transducer`](benches/bench_transducer.apsis)** (200M fused `filter·map·fold`) | **62.8 ms** | 67.1 ms | 81.3 ms | **#1 · 1.29× vs Clang** — zero-alloc transducer fusion + shifted `EOR`/`TST` + additive `CSEL` |
| **[`bench_arena`](benches/bench_arena.apsis)** (2M frames × 16, reverse XOR) | **22.1 ms** | 15.7 ms | 66.2 ms | **3.00× vs Clang** — stack-pointer `~Arena` bump/reset with zero `malloc`/`free` |
| **[`bench_lcg`](benches/bench_lcg.apsis)** (200M LCG + branchy sum) | **192.4 ms** | 194.6 ms | 193.2 ms | **#1 Fastest** — demanded-bits modular mask elimination + `MADD`/`UBFX`/`CSEL` |
| **[`bench_hash_mix`](benches/bench_hash_mix.apsis)** (200M 64-bit LCG + `CSEL`) | **194.3 ms** | 194.2 ms | 193.3 ms | **LLVM Parity (0.5%)** — 4× diamond loop unrolling + `TST`/`CSEL` if-conversion (0 mid-loop branches) |

---

## How Apsis Compares to Ada/SPARK, Dafny, Blood, Dovy, Rattle & Verus/Rust

Apsis is engineered so Ada/SPARK is no longer the sole technology capable of deploying sound formal methods directly on industrial-scale systems and enterprise source code—while outperforming peer verified and systems languages in **soundness/TCB**, **prover determinism & speed**, **native runtime throughput**, and **distributed microservice assurance**:

| Capability | **Apsis (`v0.4.0`)** | **Ada / SPARK** | **Dafny** | **Anomalyco Blood** | **Dovy (`dovy.cc`)** | **Rattle / Verus** | **Rust / Zig** |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Sound Static AoRTE & Contracts** | **Yes** (`requires`/`ensures`, `forall`/`exists`, `calc`, `@lemma`, recursive `decreases`, `@depends` flow) | Yes (GNATprove + CVC5/Z3/Alt-Ergo) | Yes (Boogie + Z3) | Partial (effect/type checks; no certificate prover) | No (runtime/type checks) | Yes (AnTT / Z3 on Rust subset) | No (runtime panics or UB in `unsafe`) |
| **Prover Determinism & Proof TCB** | **Deterministic step-count solver** + **Dual `.apc` kernels** (~350-LOC Rust + pure-Apsis native ARM64); **0 Z3 flakiness** | External C++ SMT solvers in TCB; wall-clock timeout sensitivity | Z3 quantifier trigger brittleness & timeouts | Content-addressed cache, no formal proof kernel | None | Small AnTT kernel (Rattle) / Z3 TCB (Verus) | N/A |
| **Incremental Proof Speed** | **~6 ms/module warm** (`ca:<sha256>` semantic closure cache + $O(n)$ Farkas certificates) | Seconds to minutes on large packages | Seconds to minutes per module | Fast content-addressed builds | Fast VM bytecode compile | Seconds per module | Fast check (`cargo` / `zig`), 0 proofs |
| **Memory Safety Without GC or `'a`** | **Yes** — MVS (`let`/`inout`/`take`) + linear `~Arena` + **proved generational handles** (`std.arena`, 0 ABA) | Ownership pointers, verbose aliasing rules | **Garbage-collected** target runtimes (C#/Java/Go/JS) | Generational pointers (runtime gen checks, LLVM) | **VM / managed runtime** (~12 MB binary) | Borrow checker `'a` lifetimes | Borrow checker `'a` + `unsafe` (Rust) / manual (Zig) |
| **Multiple Dispatch & WCET Safety** | **`@multimethod`** compile-time monomorphic dispatch (**0 vtables**, DO-178C WCET-safe, per-overload proved) | Tagged types (single dispatch) | Single dispatch | Runtime multiple dispatch | Functional pipelines | Single trait dispatch | Single trait dispatch / `comptime` |
| **Data, DB & Text Throughput** | **6.5 GB/s SWAR NDJSON** (`std.ascii`, `std.hex`, `std.utf8`, `std.text`, 19.7 ms / 128 MB), **0-GC MVCC live-query `std.db`**, **~33 KB binary** | Manual buffers, external DB | Sequence boxing overhead | `bjq`/`bgrep` CLI focus, LLVM backend | Built-in reactive DB, ~12 MB runtime | No built-in DB / SWAR stdlib | External crates (`simd-json`, `sqlite`), multi-MB |
| **Concurrent Retries & Fleet Skew** | **Built-in `apsis model`** (5-domain in-flight retry fencing BFS: Space/ATC/Rail/Medical/EFT) & **`apsis impact`** (rolling-deploy `v1<->v2` Liskov skew) | Ravenscar static concurrency only; no cross-service skew | Single-program proofs | Algebraic effects only | Single-node transactions | Single-program proofs | External TLA+ / staging environments |
| **Physical Units, 3D Frames, AI & Targets** | **SI `unit`s, `Pose[A->B]`, `Tensor` `value_and_grad`, `Claim[T]` gates, 26 zero-LLVM targets** | Scalar ranges only; GCC/LLVM | No physical units, GPU, or bare-metal MMIO | CPU/LLVM only | CPU VM only | CPU only; no SI units/GPU/QPU | External crates + LLVM |

---

## Quickstart & Project Templates

### 1. One-Line Install (macOS ARM64, Linux `x86_64`, Linux `arm64`) & VS Code Extension

```bash
curl -q -fsSL --proto "=https" https://apsislang.org/install.sh | sh
# Or use the Homebrew formula or pin the GitHub Action to a reviewed commit.

# Install the VS Code / Cursor / Windsurf / VSCodium / Antigravity extension (offline hover docs, completions and `apsis lsp`):
curl -fsSL https://apsislang.org/assets/apsis-lang-0.4.0.vsix -o /tmp/apsis-lang-0.4.0.vsix
code --install-extension /tmp/apsis-lang-0.4.0.vsix   # or `cursor` / `agy` / `windsurf` / `codium`
```

The installer and GitHub Action require a matching release checksum. For a pinned install, set `APSIS_VERSION` and `APSIS_SHA256` when running a reviewed copy of `install.sh`. The Action accepts `version` and `sha256`. Use the lowercase SHA-256 of the archive for your platform from a trusted source independent of the download.

### 2. Scaffold a Domain Project & Pin Git Packages (`apsis new` / `apsis add`)

```bash
# Choose from: default | baremetal | robotics | ai | quantum | solana | ebpf
apsis new vault-amm --template solana
cd vault-amm
# Optional zero-server Git dependency (pins commit SHA + SHA3-256 Merkle digest in apsis.toml)
# apsis add github.com/org/apsis-math
apsis check . --lock
apsis test                     # Package unit and integration tests
apsis test std                 # All 64 embedded module suites
apsis test std.math --json     # One module
apsis run src/main.apsis --target solana-sbpf
```

### 3. Build, Prove, and Cross-Compile Across Silicon & Verifiable VMs

```bash
# Record verified inputs, then recheck them against the read-only lockfile.
apsis check examples --lock && apsis check examples --frozen && apsis test examples

# Sound deductive proof + dual-kernel (.apc) certificate verification (Rust kernel + pure-Apsis native ARM64 kernel)
apsis prove examples/76_universal_retry_space_atc_rail_medical.apsis --strict --cert /tmp/ex76.apc
apsis prove --check-cert /tmp/ex76.apc && apsis run selfhost/proof_kernel.apsis --native -- /tmp/ex76.apc

# Explore concurrent in-flight retries across Space/ATC/Rail/Medical/EFT (`apsis model`) & rolling-deploy skew (`apsis impact`)
apsis model examples/76_universal_retry_space_atc_rail_medical.apsis --actors 3 --faults 2
apsis model examples/73_enterprise_payment_retry_and_eft.apsis --actors 2 --faults 1
apsis impact examples/73_enterprise_payment_retry_and_eft.apsis examples/73_enterprise_payment_retry_and_eft.apsis

# Execute bit-identically across 11 targets (VM, Linux x86_64, Windows x86_64/ARM64, bare-metal x86_64/ARM64/RV64, Solana sBPF, Linux eBPF, EVM, zkVM-RV64)
apsis run examples/70_solana_ebpf_evm_and_chain.apsis --target all

# Prove O3 SHA-256 determinism + multi-input (@test + 16-vector @fuzz) cross-target semantic equivalence
apsis verify-codegen examples/70_solana_ebpf_evm_and_chain.apsis

# Emit native Mach-O/ELF64/PE32+, Solana .so, Kernel eBPF .o, EVM + ABI, Wasm, GPU, Quantum, or ZK R1CS
apsis build examples/70_solana_ebpf_evm_and_chain.apsis --target solana-sbpf -o /tmp/vault.so
apsis build examples/70_solana_ebpf_evm_and_chain.apsis --target ebpf        -o /tmp/xdp_fw.o
apsis build examples/70_solana_ebpf_evm_and_chain.apsis --target evm --emit-header -o /tmp/vault.evm.bin
apsis build examples/70_solana_ebpf_evm_and_chain.apsis --target windows-arm64 -o /tmp/vault.exe
apsis build examples/70_solana_ebpf_evm_and_chain.apsis --target freestanding-x86_64 -o /tmp/vault.bin
apsis build examples/66_orbital_safety_sim.apsis --target macos-arm64 -o /tmp/orbital_sim
apsis build examples/66_orbital_safety_sim.apsis --target wasm32      -o /tmp/orbital_sim.wasm
apsis build examples/08_gpu_shader_kernel.apsis  --target ptx         -o /tmp/spring.ptx
apsis build examples/08_gpu_shader_kernel.apsis  --target wgsl        -o /tmp/spring.wgsl
apsis build examples/05_quantum_vqe.apsis        --target qasm3       -o /tmp/vqe.qasm
apsis build examples/26_zk_r1cs_circuit.apsis    --target r1cs        -o /tmp/circuit.r1cs
```

### 4. AI Coding Agent & Built-In MCP Server (`apsis mcp` / `apsis context`)

Apsis ships a zero-dependency **Model Context Protocol (MCP)** stdio server, structured `--json` / `-e` / `--stdin` CLI flags, sketch-first typed expression holes (`?goal` / `todo("goal")` → `[E0523]`), multi-pass self-healing (`apsis repair --apply`), and polyglot syntax tolerance (`let`, `pub`, `struct`, `#[total]`, `::`, `&self`/`&mut self`, `/* ... */`, implicit tail returns):

```bash
# Start stdio MCP server or emit .mcp.json for Claude Code / Antigravity / Cursor / Codex
apsis context --mcp-config > .mcp.json
apsis context --search lamports --json

# Instant zero-tempfile verification & 11-target execution + self-healing repair
apsis run -e 'pub fn main() -> i64 { let x = 21; x * 2 }' --target all --json
apsis repair path/to/file.apsis --apply --json
```

MCP repairs return a preview by default. To allow verified edits, start `apsis mcp --allow-repair` in a trusted project root and pass `path` and `apply: true` without inline source. Only existing regular `.apsis` files under that root are eligible. Read access, including `@embed_file`, still uses the server process’s permissions. See the [trust model](docs/THREAT_MODEL.md) before processing external projects.

### 5. Stage-3 Silicon DMA & Cluster Runtime (`apsis perceive` / `apsis shard` / `apsis daemon`)

The `apsis-rt` crate (`libapsis_rt`, pure `std`, 0 crates) backs `@perceive`, `@shard(tp, dp)`, and `@crystallize` at run time:

```bash
# Bind every @perceive function to a zero-copy DMA ring and verify each Claim[Frame]
# (sim:csi2 by default; --hardware maps csi_camN -> V4L2 /dev/videoN, lidarN -> VLP-16 UDP 2368+N)
apsis perceive examples/60_with_ancilla_perceive_and_stage1_elf.apsis --frames 8
apsis perceive "sim:csi2?width=1920&height=1080&dt=raw10&errors" --frames 9 --json
apsis perceive "v4l2:/dev/video0?fourcc=YUYV" --frames 30        # Linux MMAP DMA buffers
apsis perceive udp:0.0.0.0:2368 --frames 10                        # Velodyne VLP-16

# Plan @shard(tp, dp) collectives (α-β cost model, ring vs halving-doubling, bucket overlap)
# and execute them as real RDMA WRITE-with-immediate traffic over RC queue pairs
apsis shard examples/36_match_expr_soa_shard_db.apsis --link ib-ndr --simulate --loss 0.01

# Always-on apsisd: RCU hot-swapped @crystallize kernels, split-conformal q̂, drift martingale
apsis daemon serve --load examples/02_epistemic_triage.apsis --metrics 127.0.0.1:9464 &
apsis daemon ctl STATS
apsis daemon demo        # crystallize -> covariate shift -> alarm -> demote -> re-distill
```

<details>
<summary><strong>Build the Sovereign Compiler From Source (100% Pure Rust <code>std</code> — 0 External Crates)</strong></summary>

```bash
git clone https://github.com/apsislang/apsis.git
cd apsis
cargo clippy --all-targets -- -D warnings
cargo test
cargo build --release -p apsis-cli
./target/release/apsis --version
```

</details>

---

## Compiler & Prover Architecture

<div align="center">
  <img src="docs/assets/apsis-pipeline.svg" alt="Apsis Zero-LLVM Compiler and Multi-ISA Equivalence Prover Pipeline" width="100%" />
</div>

### Stage-2 & Stage-3 Self-Hosted Fixed Point (`selfhost/`)

Unlike toy self-hosting demos that shell out to C, `ld`, `codesign`, or LLVM, the 11-module pure-Apsis self-hosted toolchain in [`selfhost/`](selfhost/compiler.apsis) (~18,200 lines, 384 functions, zero external dependencies) implements the full `apsisc` compiler, formal verifier, 25 backends, and Stage-3 runtime in 100% pure `.apsis`:

- **Frontend & Multi-File Driver:** [`selfhost/lexer.apsis`](selfhost/lexer.apsis) (10 `@literal` domain validators), [`selfhost/parser.apsis`](selfhost/parser.apsis) (full LL(k) + Pratt surface grammar & 60-bit 15-dimension SI unit group), and [`selfhost/compiler.apsis`](selfhost/compiler.apsis) (topological `.apsis` `import` resolver & standalone `apsisc check|smt|build|perceive|shard|daemon` CLI).
- **Tier-1 Unifier & `omega`/`cc`/`grind` Prover:** [`selfhost/unifier.apsis`](selfhost/unifier.apsis) (SI units `E0204`, `Pose[A -> B]` frames `E0205`, `Tensor` `matmul` shapes `E0211`, MVS `inout` `E0304`, linear `~T` `E0302`, effects `E0401`/`E0433`, `@shard` `E0424`, `@isr` `E0427`, `@perceive` `E0428`, `Claim`/`Secret`) and [`selfhost/smt.apsis`](selfhost/smt.apsis) (weighted-DBM `omega` + congruence closure `cc` + `grind` + `@lemma` + `ghost calc` `E0519` + `@total` `decreases` `E0512` + SPARK AoRTE `E0501`–`E0509`).
- **16-Byte `ApsisIR`, Crypto, All 25 Backends & Stage-3 Runtime:** [`selfhost/ir.apsis`](selfhost/ir.apsis) (IR lowerer + pure-Apsis `SHA-256` & `Keccak-256`/`SHA3-256`), [`selfhost/codegen_arm64.apsis`](selfhost/codegen_arm64.apsis), [`selfhost/codegen_x86_rv64.apsis`](selfhost/codegen_x86_rv64.apsis), [`selfhost/codegen_wasm_chain.apsis`](selfhost/codegen_wasm_chain.apsis), [`selfhost/codegen_accel.apsis`](selfhost/codegen_accel.apsis), and [`selfhost/runtime.apsis`](selfhost/runtime.apsis) (CSI-2 SEC-DED ECC/CRC-16 & VLP-16 zero-copy DMA rings, RoCEv2/InfiniBand RC queue-pair RDMA all-reduce with loss recovery, and epoch-RCU `@crystallize` split/online-conformal drift engine).

In CI (`proves_stage2_stage3_selfhost_fixed_point_all_25_targets_and_prover`), Stage-0 builds `apsisc_stage1`, `apsisc_stage1` compiles all 11 `selfhost/*.apsis` modules into pure-Apsis `apsisc_stage2`, `apsisc_stage2` compiles itself into `apsisc_stage3` with **byte-identical `SHA-256(apsisc_stage2) == SHA-256(apsisc_stage3)`**, and `apsisc_stage2` emits and verifies artifacts across **all 25 self-hosted compilation targets**, formal proof suites, and `perceive`/`shard`/`daemon` Stage-3 workloads.

---

## Mission-Critical Sectors, Enterprise Assurance & Golden Examples (`01`–`88`)

| Sector & Industry Deployments | Static Guarantees, Certification Profiles & Embedded `std.*` Modules | Canonical Runnable Examples |
| :--- | :--- | :--- |
| **Commercial & Military Aviation + Air Traffic Control (ATC)** *(Boeing 777 AIMS/787, Airbus A320/A350 FBW, F-22/Eurofighter; FAA ERAM, UK NATS, Eurocontrol)* | `@profile(do178c_a \| do278a_al1)`, `std.aviation` (FBW pitch/bank envelope clamp, RVSM 1,000 ft / 5 NM separation, TCAS RA sense agreement, CPDLC mid-flight uplink fencing), dual-kernel `.apc` AoRTE & WCET | [`74_aviation_atc_space_rail_medical_auto.apsis`](examples/74_aviation_atc_space_rail_medical_auto.apsis), [`76_universal_retry_space_atc_rail_medical.apsis`](examples/76_universal_retry_space_atc_rail_medical.apsis), [`69_rattle_totality_stack_and_at.apsis`](examples/69_rattle_totality_stack_and_at.apsis) |
| **Space, Launch Vehicles & Orbital GN&C** *(ESA Ariane/Rosetta/Cassini, ISS GN&C, Canadarm2, ULA Atlas/Delta)* | `@profile(ecss_cat_b \| nasa_class_a)`, `std.launch` & `std.orbit` (CCSDS COP-1 FARM-1 telecommand retry fencing, stage separation inhibit, Canadarm2 joint-rate & keep-out box, vis-viva, Hohmann, TMR voting) | [`33_satellite_orbit_ccsds.apsis`](examples/33_satellite_orbit_ccsds.apsis), [`66_orbital_safety_sim.apsis`](examples/66_orbital_safety_sim.apsis), [`76_universal_retry_space_atc_rail_medical.apsis`](examples/76_universal_retry_space_atc_rail_medical.apsis) |
| **Reusable boosters, EVs and robotics** | Independent simulations of depot turnaround, regenerative braking and joint limits with stale commands | [77 · Booster, EV and robotics](examples/77_booster_ev_robotics.apsis) |
| **High-Speed Rail, Automated Metro, Medical & Autonomous Driving** *(Victoria Line/Taipei ATO, Siemens/Alstom TGV signaling; pacemakers/infusion/radiation; Volvo/Zenseact)* | `@profile(en50128_sil4 \| iec62304_c \| iso26262_d)`, `std.rail` (SIL-4 ATP braking curve, switch interlocking & ETCS MA emergency-stop fencing), `std.medical` (cumulative dose ceiling, bolus retry lockout & pacemaker refractory window), `Pose[Camera -> Body -> World]` | [`72_sound_prove_certified_infusion.apsis`](examples/72_sound_prove_certified_infusion.apsis), [`76_universal_retry_space_atc_rail_medical.apsis`](examples/76_universal_retry_space_atc_rail_medical.apsis), [`74_aviation_atc_space_rail_medical_auto.apsis`](examples/74_aviation_atc_space_rail_medical_auto.apsis) |
| **Enterprise Business, Banking EFT & Distributed Microservices** *(Swiss PostFinance EFT, multi-service payment gateways)* | `@profile(enterprise_eft)` (float-free exact minor units `E0433`), `std.enterprise` (fencing-token idempotency leases), `@idempotent` (`E0526`), `apsis model` concurrent in-flight retry explorer, `apsis impact` rolling-deploy skew verifier, live-query `std.db`, SWAR `std.text` | [`73_enterprise_payment_retry_and_eft.apsis`](examples/73_enterprise_payment_retry_and_eft.apsis), [`75_beyond_spark_dafny_blood_dovy.apsis`](examples/75_beyond_spark_dafny_blood_dovy.apsis) |
| **Frontier AI, GPU Compute & Bare-Metal Silicon** | Static `Tensor` shapes, 1st/2nd-order `value_and_grad`, FlashAttention, MXFP4, `@shard(tp, dp)`, `@crystallize`, `@profile(freestanding)`, `@layout` MMIO, `@isr`, generational `std.arena` | [`01_uart_mmio.apsis`](examples/01_uart_mmio.apsis), [`02_epistemic_triage.apsis`](examples/02_epistemic_triage.apsis), [`08_gpu_shader_kernel.apsis`](examples/08_gpu_shader_kernel.apsis), [`61_stage0_complete_flash_attn_smt_wcet.apsis`](examples/61_stage0_complete_flash_attn_smt_wcet.apsis) |
| **Post-Quantum, Solana/EVM, ZK & Quantum** | Linear `~Lamports` conservation (`std.chain`), Solana 4 KB sBPF / Linux 512 B eBPF (`std.bpf`) / EVM Keccak-256 ABI, constant-time `Secret[T]`, ML-KEM NTT, `@enclave`, BN254 R1CS, linear `~Qubit` QASM3/QIR | [`70_solana_ebpf_evm_and_chain.apsis`](examples/70_solana_ebpf_evm_and_chain.apsis), [`14_pqc_and_envelopes.apsis`](examples/14_pqc_and_envelopes.apsis), [`26_zk_r1cs_circuit.apsis`](examples/26_zk_r1cs_circuit.apsis), [`05_quantum_vqe.apsis`](examples/05_quantum_vqe.apsis) |

---

## 26 Direct Compilation Targets

Every executable container, instruction encoder, sBPF/eBPF/EVM bytecode compiler, shader backend, and circuit emitter lives directly inside [`crates/apsis-codegen`](crates/apsis-codegen) and emits its artifact without an external assembler or linker. The experimental z/OS object requires a separate IBM binder step before execution.

| Category | Targets | Automated Verification Level | Key Capabilities |
| :--- | :--- | :--- | :--- |
| **IBM Z (experimental)** | `zos-s390x` | GOFF structure tests and [QEMU and Hercules smoke checks](examples/zos/smoke.py). Host validation pending | AMODE 31/64 integer code, COBOL, HLASM and XPLINK64 C interfaces, [headers and binder JCL](docs/TOUR.md#native-zos-objects) |
| **Native Apple / Mobile** | `macos-arm64`, `ios-arm64`, `android-arm64` | **Native Apple Silicon execution** + Mach-O `PLATFORM_IOS` / ELF64 `EM_AARCH64` tests | Ad-hoc signed Mach-O & zero-libc ELF64, linear-scan regalloc, `MADD`/`FMADD`/`UBFX`/`TST`/`CSEL`, 128-bit NEON 2D & `LDP`/`STP`, `!FS` syscalls, `--emit-header` (C11/Swift/JNI) |
| **Native Linux / Windows** | `linux-arm64`, `linux-x86_64`, `windows-x86_64`, `windows-arm64`, `linux-riscv64` | **In-repo `x86_64`+SSE2, ARM64 & RV64IMFD emulators** + Linux VM differential tests | Zero-linker ELF64 & Windows PE32+ (`.exe`), SSE2 NaN-safe `ucomisd`, `CMOVcc` diamonds, RV64D `FMADD.D`, `~Arena`, `@layout`, `verify_or` |
| **Bare-Metal & Kernel eBPF** | `freestanding-arm64`, `freestanding-x86_64`, `freestanding-riscv64`, `ebpf` | **In-repo cycle-stepped ARMv8-A, x86_64, RV64IMFD & eBPF verifiers/emulators** | Zero-OS reset vector (`bl main`), `@isr`, MMIO `@layout`, and Linux Kernel `ET_REL` `.o` (`EM_BPF = 247`, static 512 B stack ceiling & XDP `std.bpf`) |
| **Solana, EVM, zkVM & Chain** | `solana-sbpf`, `evm`, `zkvm-rv64`, `wasm-contract` | **In-repo CU-metered sBPF VM, gas-metered 256-bit EVM, RV64IM & V8** | Solana `ET_DYN` `.so` (`EM_SBPF = 0x0107`, 4 KB frame limit, `sol_log_64_`), EVM Cancun bytecode + Keccak-256 ABI JSON, PolkaVM/SP1 `RV64IM`, Soroban/CosmWasm `contractmetav0`, float-free `[E0433]` |
| **Web & Cloud Sandboxes** | `wasm32`, `wasip1` | **Executed in V8 (`node`)** with WASI Preview 1 shim + 60 FPS browser canvas sim | Standalone `.wasm` modules, linear-memory `~Arena`, `fd_write`/`proc_exit`, powers `apsislang.org` & `#live-sim` |
| **GPU Compute Shaders** | `ptx`, `metal`, `spirv`, `wgsl` | **Apple `xcrun metal`**, `ptxas -arch=sm_90`, `spirv-val --target-env vulkan1.3`, structural WGSL tests | Structured CFG (`OpLoopMerge` / `loop-switch`), reverse-mode `grad_*`/`grad2_*` kernels, `@shader(workgroup: 64)` storage buffers |
| **Quantum & Zero-Knowledge** | `qasm3`, `qir`, `r1cs` | **2^n state-vector equivalence**, QIR 1.0 Base Profile & BN254 R1CS witness tamper tests | OpenQASM 3.0 & QIR 1.0 with recursive subcircuits & `adjoint_*` inverses; Groth16/Plonk-ready BN254 $F_r$ R1CS constraints |

For `windows-arm64` and `freestanding-x86_64`, use a parameterless `fn main() -> i64` without printing, filesystem calls, or command-line arguments. Run either image in the built-in emulator with `apsis run <file> --target <name>`.

- `windows-arm64` emits a PE32+ console executable. Its entry stub calls `main` and returns the result to Windows. The emulator checks the full 64-bit result before Windows converts it to a process exit code.
- `freestanding-x86_64` emits a flat payload for a loader running in 64-bit mode at privilege level 0 with a 16-byte-aligned stack. Enable SSE2 for floating-point code. Jump to byte zero. After `main` returns, the CPU loops on `hlt` with the result in `rax`.

---

## COBOL migration, z/OS and OS-free RISC-V

[Build a z/OS object in your browser](https://apsislang.org/tour/#zos) or compile [example 88](examples/88_zos_reconcile.apsis) with `apsis build examples/88_zos_reconcile.apsis --target zos-s390x --member APSBATCH --zos-hlq USER.APSIS`. See the [linkage guide](docs/TOUR.md#native-zos-objects) for the batch and callable interfaces, [LP64 C driver](examples/zos/apsdrv64.c) and [CICS posting example](examples/zos/apspost.cbl) with VSAM and Db2 rollback. This experimental Rust backend has not been validated on z/OS. The [host lab](examples/zos/HOST.md) includes a [single batch job](https://apsislang.org/assets/zos/APSTEST.jcl) for the first binder check and a [downloadable kit](https://apsislang.org/assets/zos/apsis-zos-lab.zip) for LE and read-only CICS checks.

[Run a settlement in your browser](https://apsislang.org/tour/#zlab) or use the standalone [Apsis ZLab](https://github.com/apsislang/apsis-zlab) CLI to bind and run these objects locally. It models the calling conventions and transactions, runs sample JCL and can compare instruction results with Hercules. The [integration test](examples/zos/zlab_test.py) rebuilds the objects from Apsis source.

Import a [payment copybook](examples/cobol/payment.cpy) as a logical record and translate a [numeric COBOL subprogram](examples/cobol/settle.cbl) to Apsis. `--verify` compares sampled results against an independent decimal evaluator. A scale of two represents CHF in rappen. Decode packed data before calling the generated function.

```sh
apsis bindgen examples/cobol/payment.cpy -o payment.apsis
apsis lift examples/cobol/settle.cbl --result CLOSING-CHF --verify -o settle.apsis
apsis test examples/86_cobol_settlement.apsis
```

[Example 87](https://apsislang.org/playground/#monthly) uses `COPY`, `PERFORM` and a static external `CALL`. The [batch guide](docs/TOUR.md#batch-files-and-ebcdic) covers fixed sequential files, packed and zoned amounts, EBCDIC source decks and text conversion. Use the [mainframe job runner](docs/TOUR.md#mainframe-jobs) for dynamic calls, keyed records, CICS file operations, numeric Db2 SQL and JCL steps. [Try a payment and a rollback in the browser](https://apsislang.org/tour/#mainframe). The local catalog models a subset of IBM services.

```sh
apsis lift examples/cobol/monthly.cbl --link examples/cobol/settle.cbl:closing-chf --result closing-chf --verify -o monthly.apsis
apsis run monthly.apsis
apsis job examples/cobol/accounts.jcl \
  --program INIT=examples/cobol/init.cbl \
  --program PAYMENT=examples/cobol/pay.cbl \
  --program CHECKBAL=examples/cobol/audit.cbl \
  --load examples/cobol/settle.cbl:closing-chf
```

[Choose a prompt and download a trained language model](https://apsislang.org/tour/#tinystories) or [build the TinyStories firmware](firmware/tinystories/README.md). Apsis computes each token on the RV64 guest and prints the story over serial.

```sh
qemu-system-riscv64 -machine virt -m 128M -nographic -bios tinystories-rv64.bin
```

Boot a small integer inference program on the QEMU RISC-V virt board. Its startup code initializes the stack, calls `main`, prints `102102` over serial and shuts down without a guest OS.

```sh
apsis build examples/85_boot_inference.apsis --board qemu-virt --require-proof -o apsis-virt.bin
qemu-system-riscv64 -machine virt -m 128M -nographic -bios apsis-virt.bin
```

See the [COBOL subset and migration checks](docs/TOUR.md#translating-a-cobol-calculation), [run the settlement tests](https://apsislang.org/playground/#cobol) or [download firmware from the playground](https://apsislang.org/playground/#boot).

## Complete Subsystem Reference

All subsystems in [`docs/SPECIFICATION.md`](docs/SPECIFICATION.md) (§1–§13) are implemented and verified in CI (`✅`, zero `🟡` partial subsystems remain). Expand any layer below for exact technical scope:

<details>
<summary><strong>1. Surface Language, Ergonomics &amp; Domain Literals (<code>apsis-core</code>)</strong></summary>

- **Primitives, Value Compounds & Control Flow:** Zig-style arbitrary bit-width integers (`u1..=u64`, `i1..=i64`, `isize`, `i128`, `u128`, `E0325`), Unicode scalar `char` (`'A'`, `'\u{03BB}'`, `'a'..='z'`) & uninhabited bottom type `never` / `!` (`E0326`), deterministic fixed-point `Fixed[Bits, Frac]` (`E0327`), native `Complex[T]` (`3.0 + 4.0i`) & 3D Hamilton `Quaternion[T]` (`E0328`), zero-copy range slices `Slice[T]` (`arr[lo..hi]`, `arr[lo..=hi]`, `arr[..hi]`, `arr[lo..]`, `E0329`), stack-inline `BoundedVec[T, Cap]` (`E0330`, `E0522`), dependent finite index `Fin[N]` (`E0331`), explicit `Simd[T, Lanes]` vector registers with `.xyzw`/`.rgba` swizzles & `simd_select` (`E0332`), 2D `Grid[T, Rows, Cols]` (`grid[r, c]`, per-axis `$`, `E0333`), linear typestate machines `~Resource[State]` (`consume_linear`, `E0431`), chained comparisons (`0 <= x < n`) & range/negated membership (`x in lo..=hi`, `x !in set`), monomorphized generics (`type Pair[T]`, `fn f[T]`), `trait`/`impl`/`where` static dispatch (`E0601`), zero-cost `@property` getters & `inout` setters (`E0324`), algebraic `enum`s with `.Variant` (`E0210`), 1-word `BitSet[Enum]` (`E0320`), ordinal intrinsics `low`/`high`/`ord`/`succ`/`pred` (`E0321`, `E0521`), nominal `distinct` types (`E0207`), SROA tuples & `@soa` structs (`E0423`), inferred `.{ field: val }` (`E0209`) & spread `.{ ..base, field: val }` (`E0214`), `freeze(take draft)`, struct & array destructuring, `[Phase]i64` & `[N]T` arrays, `$` length indexing (`E0323`), exhaustive `match`, flat `cond`, `guard ... else`, labeled `'outer:` loops, linear-aware `defer`/`errdefer`/`okdefer` (`E0316`), and `Result`/`Option` with `?` & `or { ... }` (`E0208`).
- **Pipelines, Bitstrings & Broadcast Math:** Clojure-style zero-allocation fused transducers (`drop_while` / `filter` / `map` / `take_while` -> `fold` / `sum` / `count` / `any` / `all`), Elixir `|>` pipes with `as->` `_` placeholder, D/Nim UFCS (`x.fn(...)`), Julia broadcast dot-operators (`.+`, `.-`, `.*`, `./`), wrapping (`+%`/`-%`/`*%`) & saturating (`+|`/`-|`/`*|`) arithmetic, and Erlang MSB-first bitstring packing & pattern matching (`<<4:4, ihl:4, len:16>>`, `@endian(big | little)`).
- **Comptime, Design by Introspection & 10 `@literal` Validators:** VM-backed `const fn` (`E0314`) & `comptime { ... }`, D-inspired `typeof(expr)` type queries, dead-branch-pruning `static if`, compile-time unrolled `static for` over ranges, unit enums, and struct reflection `fields_of(T)` (`pkt.(f)`, `f.name`, `f.index`, `field_count(T)`, `E0322`), `@embed_file("...")`, `@static_assert(...)`, and compile-time validated `dna"..."` / `rna"..."` (2-bit packed), `sql"..."`, `ip"..."` / `ipv6"..."`, `hex"..."`, `uuid"..."`, `json"..."`, `semver"..."`, `regex"..."`, and `smiles"..."` literals.

</details>

<details>
<summary><strong>2. Sound Deductive Prover, Concurrent Retry Model Checker &amp; Cross-Service Skew Verifier (<code>apsis-core::prove</code>)</strong></summary>

- **Sound Deductive Verifier & Dual Proof Kernels (`apsis prove`):** Exact arbitrary-precision / 128-bit linear integer arithmetic with Fourier–Motzkin + Chvátal–Gomory integer tightening, branch-and-bound, McCormick product envelopes, $O(n)$ 1-step Farkas certificate synthesis, whole-function `ca:<sha256>` proof caching, decidable bounded `forall(lo, hi, |i| P)` & `exists(lo, hi, |i| P)` quantifiers, recursive `decreases` termination (`E0512`), `@multimethod` compile-time multiple dispatch verification, Dafny-style `ghost calc { ... }` chains (`E0519`) & `@lemma` modular proofs, EUF congruence closure (`cc`), and `@idempotent` (`E0526`) two-step retry proofs. Every `unsat` obligation emits a machine-checkable `.apc` proof certificate re-verified by **two independent zero-solver kernels**: a ~350-LOC Rust kernel (`prove::kernel`) and a 100% pure-Apsis self-hosted native kernel ([`selfhost/proof_kernel.apsis`](selfhost/proof_kernel.apsis)), plus `apsis build --require-proof` proof-gated codegen.
- **Concurrent In-Flight Retry & Interleaving Explorer (`apsis model` & [`selfhost/protocol_model.apsis`](selfhost/protocol_model.apsis)):** Exhaustively BFS-explores multi-actor concurrent schedules and `@fault` events (such as Service B retrying a payment or a lease expiring *while Attempt #1 is suspended mid-flight at an external gateway*), checking `type invariant`, `@protocol_invariant`, and `@quiescent_invariant` at every interleaved step and emitting minimal-length multi-actor counterexample traces.
- **Cross-Service PR Blast-Radius & Rolling-Deploy Skew Verifier (`apsis impact`):** Analyzes multi-service fleets (`@service`, `@publishes`, `@consumes`, shared wire `@layout` structs/enums), deductively proving Liskov `requires` contravariance and `ensures` covariance across mixed `v1 <-> v2` rolling deploys (or exhibiting breaking payload counterexamples), computing consumer-first rollout waves, and flagging mandatory staging canary gates.
- **Automated Theorem Proving (`apsis check`):** `@total` totality enforcement (pure, acyclic call graph `E0432`, mandatory `decreases` `E0512`, positive caller `requires` `E0507`, positive index-bounds `E0508`, constructive `ensures` `E0501`), braced & curried contracts (`requires { index < length xs.now }`, `ensures { specs.IsAt xs.now index result.now }`, `.now`/`.old`), verified zero-bounds-check `.at(...)`, built-in `omega`, `grind`, `cc`, interactive `proof_hole()` goal inspection (`E0518`), typed expression holes `?goal` (`E0523`), SMT-LIB2 (`QF_NRA`) export (`apsis smt`), and `apsis repair [--apply]` contract synthesis.
- **SPARK-Grade AoRTE & Information Flow:** Inter-procedural `requires`/`ensures` with pre-state `old(x)` / `x.old`, `type invariant` verified at construction and across `inout` mutations (`E0504`), Hoare `while ... invariant ... decreases`, static array/slice/BoundedVec/2D `Grid` bounds & dependent `Fin[N]` indices (`E0508`, `E0331`), static `BoundedVec[T, Cap]` push/pop capacity proofs (`E0522`), divide-by-zero & `MIN / -1` (`E0509`, `E0511`), arbitrary-width integer overflow (`E0511`, `E0325`), ordinal `succ`/`pred` subrange overflow (`E0521`), termination (`E0512`), dead-branch detection (`E0514`), proven `unreachable()` (`E0517`), verified `@simd`/`@unroll(N)` loop contracts (`E0520`), and control-flow/early-exit-sound `@depends(...)` non-interference (`E0510`).
- **10 Safety, Aviation, ATC, Space, Rail, Medical, Auto & Enterprise EFT Profiles:** `@envelope(wcet, max_heap, max_stack, watts, joules, max_temp, max_tokens, determinism: strict)` with exact backend machine-stack prologue verification (`E0414`), Unison/Blood-surpassing content-addressed semantic closure hashes (`ca:<sha256>`), `@rate(hz)`, `@isr(irq)`, `@perceive`, `@enclave`, AURA `@authorize(Role)` + `~Grant`, Austral `import ... allow !Eff` capability firewalls, `apsis audit --tcb`, and 10 certification profiles (`freestanding`, `do178c_a` aviation, `do278a_al1` air traffic control, `ecss_cat_b` ESA launchers/probes, `nasa_class_a` ISS/Canadarm2/GN&C, `iso26262_d` autonomous driving, `iec62304_c` medical devices, `en50128_sil4` high-speed rail/ATO, `iec61508_sil4` industrial, and float-free `enterprise_eft` banking/electronic funds transfer `E0433`).

</details>

<details>
<summary><strong>3. 16-Byte SoA <code>ApsisIR</code> Optimizer, Autodiff &amp; Runtime (<code>apsis-ir</code>)</strong></summary>

- **O3 Optimizing Pipeline:** CTFE, RPO pure & `inout` function inlining, exact-dominance & natural-loop LICM, CSE, store-to-load forwarding, dead-store overwrite elimination, demanded-bits modular mask elimination, 4-wide affine ring $\text{Aff}(\mathbb{Z}/2^{64}\mathbb{Z})$ recurrence parallelization, balanced accumulator tree reduction, constant-trip & 4× dynamic diamond loop unrolling, liveness-shared register allocation, and `apsis verify-codegen` multi-ISA equivalence proving.
- **Differentiable, Quantum & Epistemic Compute:** 1st- and 2nd-order reverse-mode autodiff (`grad_*`, `grad2_*`, `value_and_grad_*`), reversible/quantum `adjoint_*` synthesis, `@crystallize` ridge-regularized student synthesis with split-conformal `q_hat` OOD fallback, FlashAttention & MXFP4 primitives, exact $2^n$ state-vector quantum simulator with `with_ancilla` disentanglement checks, and SHA-256 hash-chained `.apsislog` deterministic replay.

</details>

<details>
<summary><strong>4. 64 Embedded Standard Library Modules (483 Functions), Git Package Manager &amp; Sovereign CLI Tooling (<code>apsis-cli</code>)</strong></summary>

- **64 Zero-Dependency `std.*` Modules:** `std.core`, `std.testing`, `std.bank`, `std.qrbill`, `std.ledger`, `std.fx`, `std.risk`, `std.security`, `std.audit`, `std.can`, `std.modbus`, `std.plc`, `std.energy`, `std.telemetry`, `std.inference`, `std.stats`, `std.interval`, `std.math`, `std.bits`, `std.simd`, `std.ascii`, `std.hex`, `std.utf8`, `std.csv`, `std.decimal`, `std.text`, `std.units`, `std.space`, `std.orbit`, `std.safety`, `std.control`, `std.aviation`, `std.launch`, `std.recovery`, `std.ev`, `std.robotics`, `std.rail`, `std.medical`, `std.enterprise`, `std.dsp`, `std.bpf`, `std.os`, `std.arena`, `std.vec`, `std.sync`, `std.bytes`, `std.calendar`, `std.time`, `std.io`, `std.net`, `std.tx`, `std.nn`, `std.optim`, `std.world`, `std.quantum`, `std.crypto`, `std.chain`, `std.dist`, `std.db`, `std.arrow`, `std.ui`, `std.fin`, `std.bio`, `std.chem`.
- [Example 77](examples/77_booster_ev_robotics.apsis) decodes maintenance records with `std.bytes`, models SpaceX-inspired booster turnaround with `std.recovery`, and checks Tesla-inspired braking energy accounting with `std.ev`. It also uses `std.time` and `std.robotics` to hold a simulated robot arm still on stale commands. These independent simulations use illustrative limits and have no vendor or hardware integration.
- [Example 78](examples/78_hex_utf8_stream.apsis) combines `std.ascii`, `std.hex` and `std.utf8` to validate a hex stream split in the middle of a four-byte Unicode character.
- [Example 79](examples/79_selective_imports_and_telemetry.apsis) imports individual functions for signed 24-bit samples, wrapping timestamps, and robot headings. [Example 54](examples/54_fs_vec_and_neon_simd.apsis) sorts an arena in place and finds the full range of duplicate readings.
- [Example 80](examples/80_daily_readings.apsis) reads three CSV fields, checks the date and recording window, and finds the median even when one reading spikes. [Run it in the playground](https://apsislang.org/playground/#readings).
- [Example 81](examples/81_encoder_packet.apsis) decodes a packet, checks sequence continuity and votes on three encoder readings across a counter wrap. [Run it in the playground](https://apsislang.org/playground/#encoder) or [browse the 90 new functions by module](docs/TOUR.md#new-functions-by-module).
- [Example 82](examples/82_unit_tests.apsis) uses [`std.testing`](https://apsislang.org/docs/#std.testing) for equality, range, string and floating-point checks. [Run the tests in your browser](https://apsislang.org/playground/#testing).
- [Example 83](examples/83_swiss_payment.apsis) reviews a simulated CHF payment in rappen. [Try changing the approver](https://apsislang.org/playground/#banking) or [run the bank tests](https://apsislang.org/playground/#std.bank).
- [Example 84](examples/84_meter_batch.apsis) checks a Modbus read, a meter rollover and a CAN FD frame. [Run the gateway simulation](https://apsislang.org/playground/#meter).
- Each of the 483 functions has a named unit test with multiple inputs. Run `apsis test std` for all 64 suites or `apsis test std.security --filter grant_active` for a single test. The [API reference](https://apsislang.org/docs/) links to the same test sources in the playground.
- **CLI, Zero-Server Git Packages, CI Action & Editor Suite:** `apsis prove [--cert | --replay | --check-cert | --compliance | --sarif | --strict]`, `model [--actors | --faults]`, `impact <base> <head> [--fleet | --mermaid]`, `new [--template]`, `add <github.com/org/pkg[@rev]>` & `fetch` (`SHA3-256` Merkle-pinned Git packages `E0024`), `check [--lock | --frozen]`, `test`, `bench`, `fuzz`, `run [--native | --target all]`, `build [--require-proof | --cert | --prove-codegen | --emit-header]`, `verify-cert`, `verify-codegen`, `repair [--apply]`, `smt`, `ir`, `lift`, `bindgen`, `fmt`, `doc`, `audit [--tcb] [--json]`, `snap`, `diff`, `mcp`, `context`, `repl`, `watch`, `playground`, and `lsp`, plus [`action.yml`](action.yml), [`Formula/apsis.rb`](Formula/apsis.rb), [`skills/apsis-lang`](skills/apsis-lang/SKILL.md), [`skills/apsis-proofs`](skills/apsis-proofs/SKILL.md), and [`editors/vscode`](editors/vscode/).

</details>

<details>
<summary><strong>5. Stage-3 Silicon DMA, RDMA Collectives &amp; <code>apsisd</code> (<code>apsis-rt</code>)</strong></summary>

- **Zero-Copy Sensor Drivers (`@perceive`):** Page-aligned DMA arenas with wait-free SPSC frame rings (leases are borrowed slices of the arena; overruns drop the newest frame instead of tearing one in use), a streaming MIPI CSI-2 depacketizer (6-bit SEC-DED header ECC that corrects every single-bit and flags every double-bit error, CRC-16 payload footers checked against the spec's worked vectors, RAW8/10/12/14, YUV422 and RGB888 line packing, FS/FE/LS framing, truncated-frame recovery), a Velodyne VLP-16 rotation assembler that `recv`s datagrams straight into ring slots, and Linux V4L2 `MMAP` streaming (`VIDIOC_REQBUFS`/`QBUF`/`DQBUF` against kernel DMA buffers via `std`-linked libc ioctls). Every frame becomes a `Claim[Frame]` whose confidence is its wire integrity (intact lines ÷ expected lines).
- **RDMA Collectives (`@shard(tp, dp)`):** Bit-exact RoCEv2 (UDP 4791) and native InfiniBand (LRH + VCRC) transport packets with BTH/RETH/AETH/ImmDt and masked ICRC, a software RC HCA (`RESET→INIT→RTR→RTS`, 24-bit PSNs, MTU segmentation, rkey/bounds checks, cumulative ACKs, PSN-sequence and RNR NAKs, go-back-N retransmission), loopback and real UDP fabrics, `tp × dp` mesh grouping, ring and recursive halving-doubling all-reduce schedules priced by an intra/inter-node α-β model, DDP-style gradient-bucket overlap, and an executor that runs every transfer as an RDMA WRITE-with-immediate and leaves every rank with bit-identical buffers.
- **`apsisd` (`@crystallize`):** Epoch-based RCU cells (wait-free readers, grace-period reclamation), split-conformal distillation (fit on half the traces, calibrate `q̂` on the held-out half, refuse kernels wider than 15% of output scale), input-support OOD fallback, shadow verification of sampled fast-path hits against the ApsisIR slow path, a power-martingale mixture over online conformal p-values that alarms at `1/δ` (Ville's inequality), automatic demotion and re-distillation, a Unix-socket/TCP line protocol (`CALL`, `TRACE`, `QUERY`, `VERIFY`, `STATS`, ...), and Prometheus `/metrics` with a fast-path latency histogram.

</details>

---

## Repository Layout

```text
apsis/
├── crates/
│   ├── apsis-core/     # Lexer, LL(k) parser, formatter, @literal, Tier-1 physics/frames, SMT prover
│   ├── apsis-ir/       # 16-byte SoA ApsisIR, O3 optimizer, autodiff, @crystallize, quantum sim & VM
│   ├── apsis-codegen/  # Zero-LLVM ARM64/x86_64/RV64/Wasm/GPU/QPU/R1CS emitters, emulators & lifter
│   ├── apsis-wasm/     # Zero-dependency WebAssembly compiler + 6-tab codegen/prover inspector bridge
│   ├── apsis-rt/       # libapsis_rt: CSI-2/VLP-16/V4L2 DMA rings, RoCEv2/IB RDMA collectives & `apsisd`
│   └── apsis-cli/      # Unified `apsis` CLI binary, project templates & Language Server (`apsis lsp`)
├── selfhost/           # Pure-Apsis `apsisc` compiler, prover, 25 backends, Stage-3 runtime, `proof_kernel.apsis` & `protocol_model.apsis` (`Stage-2 == Stage-3`)
├── examples/           # 88 verified golden `.apsis` programs across every target domain (`01`..`88`)
├── skills/             # Official AI Agent Skills (`apsis-lang`, `apsis-proofs`)
├── Formula/            # Official Homebrew formula (`Formula/apsis.rb`) + root GitHub Action (`action.yml`)
├── benches/            # Reproducible native ARM64 benchmark suite vs `clang++ -O3` & `rustc -O`
├── editors/vscode/     # VS Code / Open VSX extension v0.4.0 (hover docs, signatures, completions, LSP + VSIX)
└── docs/               # Formal Specification, Threat Model, Architecture, EBNF Grammar, Tour & SVGs
```

## License

Licensed under **Apache-2.0 WITH LLVM-exception** ([`LICENSE`](LICENSE)).
