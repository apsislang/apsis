# Apsis Security & Verification Threat Model

This document defines **what the Apsis toolchain mechanically proves**, **what constitutes the Trusted Computing Base (TCB)**, and **how explicit trust boundaries are audited** via `apsis prove --strict --cert`, `apsis model`, `apsis impact`, `apsis audit --tcb`, `apsis check --frozen`, and `apsis verify-codegen`.

---

## 1. Mechanically Enforced Guarantees

When `apsis check --frozen` and `apsis verify-codegen` succeed with zero diagnostics, the following properties are checked statically and across target machine-code binaries:

1. **Memory & Ownership Safety without GC or `'a` Lifetimes (`E0301`–`E0307`):**
   - Mutable Value Semantics (`let`, `inout`, `take`) reject overlapping `inout` projections (`E0304`) and use-after-`take` (`E0301`).
   - Linear types (`~Arena`, `~Budget`, `~Qubit`, `~Tx`, `~Grant`, and user-defined `linear type ~T[State]` typestate machines `E0431`) cannot be implicitly duplicated or dropped (`E0302`).
2. **Mathematical Totality (`@total`, `E0432`, `E0501`, `E0507`, `E0508`, `E0512`):**
   - Functions marked `@total` must be pure (`!Pure`), live in an acyclic call graph (`E0432`), attach a proven `decreases` measure to every `while` loop (`E0512`), constructively prove every `ensures` clause via `omega` / `grind` / `cc` / interval analysis (`E0501`), prove every array/slice/`BoundedVec` index in bounds (`E0508`), and require every caller to positively prove all `requires` clauses (`E0507`).
3. **SPARK-Class Absence of Runtime Errors (AoRTE, `E0508`–`E0522`):**
   - Static bounds proofs on `[N]T`, `Slice[T]`, `BoundedVec[T, Cap]` (`E0522`), `Grid[T, Rows, Cols]`, and `Fin[N]` (`E0331`); integer divide-by-zero (`E0509`); signed/sub-word overflow (`E0511`, `E0325`); ordinal `succ`/`pred` subrange bounds (`E0521`); and `type ... invariant` preservation across construction and `inout` mutations (`E0504`).
4. **Epistemic, Capability & Constant-Time Isolation (`E0401`–`E0406`, `E0425`–`E0428`, `E0510`):**
   - Probabilistic `Claim[T]` outputs cannot enter `!Actuator`, `!DB`, `!Net`, or `!MMIO` without `.verify_or(...)` (`E0402`/`E0403`).
   - `Untrusted[T]` inputs cannot reach trusted sinks without `.sanitize()` / `.sanitize_with(pure_fn)` (`E0403`/`E0404`).
   - `Secret[T]` values forbid secret-dependent control flow, memory indexing, variable-time `/` or `%`, and `!IO` leaks without `.declassify()` (`E0406`), complemented by `@depends(...)` non-interference (`E0510`).
5. **Physical & Backend Machine-Stack Envelopes (`E0410`–`E0416`):**
   - `@envelope(wcet: ...)` verifies static cycle budgets (`E0416`); `@envelope(max_heap: 0_B)` enforces zero dynamic allocation (`E0413`).
   - `@envelope(max_stack: N_B)` is verified all the way down to **emitted `ARM64`, `x86_64`, `RISC-V64`, `Solana sBPF` (4,096 B/frame limit), and `Linux Kernel eBPF` (512 B total limit) prologue `frame_bytes` summed across the worst-case transitive call graph** (`apsis_codegen::compute_target_stack_usage`, `E0414`), while deterministic on-chain/kernel targets (`solana-sbpf`, `ebpf`, `evm`, `zkvm-rv64`, `wasm-contract`) statically forbid floating-point non-determinism (`E0433`).
6. **Sound Dual-Kernel Deductive Verification (`apsis prove`), Universal Concurrent Retries (`apsis model`) & Fleet Skew (`apsis impact`):**
   - `apsis prove` symbolically executes exact machine-width Hoare triples, bounded `forall`/`exists` quantifiers, recursive `decreases` variants (`E0512`), `@idempotent` state transitions (`E0526`), and `@depends` information-flow contracts (`E0510`). No obligation counts as *proved* until its Farkas/Chvátal-Gomory/McCormick `.apc` certificate passes an **independent ~350-LOC proof kernel** (`prove::kernel` in Rust and `selfhost/proof_kernel.apsis` on native ARM64).
   - `apsis model` exhaustively explores multi-actor concurrent in-flight retries, RF retransmissions, handover replays, and mid-flight faults (`@step`, `@fault`, `@replay`) across spaceflight CCSDS COP-1 FARM-1, aviation/ATC CPDLC, SIL-4 rail ERTMS/ETCS, IEC 62304 medical pumps, and enterprise EFT payments.
   - `apsis impact` deductively verifies Liskov Behavioral Subtyping (`requires` contravariance & `ensures` covariance) and wire compatibility across rolling microservice deployments.
7. **Multi-ISA & Multi-Input Translation Validation (`apsis verify-codegen`) & Supply-Chain Integrity (`E0024`):**
   - Verifies byte-for-byte O3 build determinism (`emit_1 == emit_2`) and executes `main`, all pure `@test` entrypoints, and 16 deterministic boundary/SplitMix64 `@fuzz` input vectors across `ApsisVM`, `LinuxX86_64` ELF64, `WindowsX86_64` and `WindowsArm64` PE32+, `FreestandingX86_64`, `FreestandingArm64`, `FreestandingRiscv64`, `SolanaSbpf`, `LinuxEbpf`, `Evm`, and `ZkvmRiscv64`, sealing all binaries under a `SHA3-256` digest.
   - External Git dependencies added via `apsis add` are pinned by both Git commit `rev` and a `SHA3-256` Merkle digest across all package `.apsis` sources (`E0024`).

---

## 2. Trusted Computing Base (TCB)

Like any verified systems toolchain, Apsis relies on an explicit, auditable Trusted Computing Base:

| Layer | Status | Trust Boundary & Mitigation |
| :--- | :--- | :--- |
| **Stage-0 Rust Seed (`crates/*`) & Stage-2/3 Pure-Apsis `apsisc` (`selfhost/*`)** | Trusted Seed + Self-Hosted Fixed Point (`0` external crates) | Zero third-party crates.io dependencies (`Cargo.lock` contains only workspace crates); the 11-module pure-Apsis `selfhost/` compiler, Tier-1 unifier, `omega`/`cc`/`grind` prover, 25 target emitters, and `runtime.apsis` Stage-3 engine compile themselves to a byte-identical `SHA-256(apsisc_stage2) == SHA-256(apsisc_stage3)` Mach-O ARM64 fixed point in CI. |
| **Surface AST -> `ApsisIR` Lowering** | Trusted Frontend | Mitigated by end-to-end `@test` / `@fuzz` execution parity across `ApsisVM` and 4 independent native CPU ISAs in `apsis verify-codegen`. |
| **Deductive Proof Kernel (`prove::kernel` & `selfhost/proof_kernel.apsis`)** | **~350-LOC Dual-Kernel TCB** | The CDCL(LIA)/branch-and-bound/McCormick solver (`prove::solver`) is **outside the TCB**: every `UNSAT` proof emits an `.apc` integer certificate verified independently by both the ~350-LOC Rust `prove::kernel` and the pure-Apsis native ARM64 `selfhost/proof_kernel.apsis`. Optional `apsis smt` also exports standard SMT-LIB2 for Z3/CVC5 cross-checking. |
| **Foreign C Declarations (`@import_c`)** | Unverified Axiom Boundary | External C functions imported via `@import_c` are trusted to satisfy their declared Apsis signatures and effects. Enumerated by `apsis audit --tcb`. |
| **Stage-3 Runtime (`crates/apsis-rt`)** | Tested, Not Proven | The CSI-2 depacketizer, VLP-16 assembler, DMA rings, RC queue pairs, collective executor, RCU cells, and `apsisd` are ordinary Rust covered by unit and integration tests (spec CRC/ECC vectors, 20%-loss go-back-N recovery, bit-identical all-reduce, concurrent RCU stress, drift false-alarm and detection tests). They are not checked by the Apsis prover. Sensor confidence measures *wire integrity* (CRC/ECC/truncation), not scene correctness. `@perceive` results still have to pass `.verify(...)`. |
| **Hardware & OS Environment** | Assumed Faithful | Proofs assume CPU instructions implement architectural `ARMv8-A`, `x86-64`, or `RV64IMFD` semantics, no hostile kernel/`/proc/self/mem` debugger mutates process memory, and physical stack pointers start with at least `@envelope(max_stack)` free bytes. |

---

## 3. Auditing Trust Boundaries & Defending Proof Caches

- **Inspect Explicit Trust Boundaries (`apsis audit --tcb [--json]`):**
  Enumerates every `@total` function alongside every explicit TCB escape hatch or authority transition in a workspace: `@import_c` FFI declarations, `!Unsafe` / `!MMIO` functions, `.declassify()` sites, `.sanitize()` sites, `Claim` `.verify_or(...)` gates, and open `proof_hole()` sites.
- **Check recorded inputs with `apsis check --frozen`**
  The Rust CLI runs the source checker on each selected file for both `--lock` and `--frozen`. The loader hashes the compiler version, source, resolved imports and embedded contents as it reads them. The CLI compares those hashes and the current type, function and contract counts with `apsis.lock`. The JSON field `cache_hits` counts matching records. Every match still incurs checking time.

  Use `--lock` to update records after a successful check. Use `--frozen` to require existing matching records without writing. Both options require file or directory inputs. Refresh older records with `--lock` after reviewing changes, particularly for modules using `use` or `@embed_file`. Directory scans skip nested directory symlinks. Records outside the selected files are not checked for drift.
- **Verify binary consistency with `apsis verify-cert`**
  The lockfile and binary certificate use unkeyed SHA3-256 checksums. They cannot identify who produced them. Verify provenance separately and review changes to tracked records. For deductive proofs, use `apsis prove --strict` and check the generated proof certificates.
- **Local agent and editor access**
  Both stdio servers accept up to 16 MiB per JSON message and 8 KiB of framing headers. Invalid framing ends the session. MCP file repairs require `--allow-repair` and a path within the server’s working directory. The CLI and servers can read files with the user’s privileges, including through imports and `@embed_file`. Use a separate, restricted account or sandbox for untrusted inputs. Keep credentials and unrelated files out of that environment.
- **Release integrity**
  The installer and composite Action require a matching SHA-256 record from the release. The archive and checksum list share a publisher. For independent verification, pin the installer or Action revision and supply a trusted archive digest through `APSIS_SHA256` or the Action’s `sha256` input.

---

## 4. Stage-3 Runtime Boundaries (`apsis perceive` / `apsis shard` / `apsisd`)

- **Daemon access.** The control protocol has no application-level authentication. Anyone with access can change daemon state or shut it down. Use a Unix socket in a private directory on multi-user systems. The default is `$XDG_RUNTIME_DIR/apsisd.sock` when that directory is specified with an absolute path, otherwise `apsisd.sock` in the system temporary directory. The daemon sets mode `0600` and refuses to replace existing paths. After a crash, confirm the previous process has exited before clearing a stale socket. CLI `--tcp` accepts loopback addresses only. Restrict the separate `--metrics` listener to trusted networks. Control connections have 30-second read and write timeouts and require a newline within 8 KiB.
- **What runs on real hardware today:** Linux V4L2 `MMAP` capture (any CSI-2 sensor exposed by a SoC receiver driver as `/dev/videoN`), Velodyne VLP-16 UDP datagrams, and RoCEv2-framed RDMA traffic between processes or hosts over UDP sockets (`UdpPort`). The CSI-2 packet layer is exercised through a byte-exact simulated transmitter (`sim:csi2`) or recorded byte streams (`csi2:<file>`), because macOS and most SoCs do not expose raw D-PHY packets to user space.
- **What is software-emulated:** The RC transport engine is a software HCA. It produces bit-exact BTH/RETH/AETH/ImmDt headers and ICRC, but it does not program a ConnectX/EFA NIC through `libibverbs`. Software endpoints compute the RoCEv2 ICRC over a canonical IPv4/UDP header (ID 0, DF) because user-space sockets cannot see the header the kernel writes. `rocev2_ethernet_frame` emits a full frame whose ICRC stays valid after DSCP/TTL/checksum rewrites, ready for raw-socket or NIC TX-ring injection.
- **Cost-model scope:** `apsis shard` estimates use a two-level (intra-/inter-node) α-β model. They ignore congestion, adaptive routing, and SHARP/in-network reduction, so treat them as a schedule-ranking heuristic, not a performance guarantee.
- **`apsisd` statistics:** Conformal coverage (`1 - α`) holds marginally under exchangeability. The drift alarm uses online conformal p-values, so its false-alarm probability is bounded by `δ` (Ville's inequality) for as long as the input stream stays exchangeable. Deterministic covariate shift *inside* the calibrated support is caught by the martingale; inputs *outside* the support always take the verified slow path.

