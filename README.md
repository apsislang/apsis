# Apsis (`apsislang`)

**Website:** https://apsislang.org | **Extension:** `.apsis` | **License:** Apache-2.0 WITH LLVM-exception

**Apsis** is a statically typed, zero-garbage-collection, sovereign systems and intelligence programming language.

In orbital mechanics, an **apsis** marks the two extreme points of a single orbit:
- **Periapsis** — closest approach to bare silicon (`@profile(freestanding)`, bit-exact `@layout` MMIO registers, deterministic region arenas, static `@envelope(wcet, max_heap, watts)` bounds).
- **Apoapsis** — highest-altitude intelligence (compile-time shape-checked `Tensor` algebra, stateless `value_and_grad` autodiff, chain-canceling 3D `Pose[A -> B]` world models, and epistemic `Claim[T]` safety gates).

Apsis binds both extremes under one conserved mathematical type system—and is architected to **self-host into a single ~15 MB static binary with zero C++ or LLVM dependency**.

---

## The Apsis Quartet (Core Static Guarantees)

| Pillar | Mechanism | What It Eliminates |
| :--- | :--- | :--- |
| **1. Value Exclusivity** | Mutable Value Semantics (`let`, `inout`, `take`) + Region/DMA `Arena`s + `task.scope` | Garbage collection pauses & Rust `'a` / `Pin` / `Send` lifetime virality |
| **2. Static Physics & Geometry** | Tier-1 `< 1 ms` solver for SI `unit`s, `Pose[From -> To]` frames, `Tensor` shapes & `@layout` bits | Unit-conversion crashes, inverted 3D transform matrices & 4-hour training shape panics |
| **3. Epistemic Provenance** | `Untrusted[T]` taint + `Claim[T]` -> `.verify(...)` gates + algebraic `with !Effect` capabilities | Prompt injection, hallucinated `!Actuator`/`!DB` calls & brittle test mocks (`apsis replay`) |
| **4. Linear Conservation** | Substructural `~Budget[Tokens, Time]` + `~Qubit` + `@envelope(wcet, max_heap, watts)` | Runaway tail latency/token spend, thermal throttling & quantum No-Cloning violations |

---

## Taste of Apsis

```rust
unit m; unit s; unit V; unit W; unit ms; unit B
space World; space Body; space Camera

fn obstacle_in_world(
    t_body_world: Pose[Body -> World, m],
    t_cam_body:   Pose[Camera -> Body, m],
    pt_cam:       Point3[Camera, m],
) -> Point3[World, m] {
    // Chain-cancels in < 1 ms at compile time; reversed order is a frame error
    t_cam_world: Pose[Camera -> World, m] = t_body_world * t_cam_body
    return t_cam_world * pt_cam
}

@envelope(wcet: 4_ms, max_heap: 0_B, watts: 10.0_W)
fn select_safe_rotor_cmd(
    state: DroneState,
    candidates: Array[RotorCmd, 16],
    inout budget: ~Budget[Time: 3_ms],
) -> RotorCmd with !GPU, !Actuator {
    best_claim: Claim[RotorCmd] = simulate_best(state, candidates, inout budget)
    // Compiler forbids passing Claim[RotorCmd] to !Actuator without .verify_or()
    safe_cmd := best_claim.verify_or(|cmd| is_rotor_within_limits(cmd), emergency_hover())
    actuate_rotors(safe_cmd)
    return safe_cmd
}
```

---

## Quickstart: Stage-0 Sovereign Seed Compiler (`apsis`)

This repository includes the **zero-external-dependency** Stage-0 compiler frontend and Tier-1 algebraic/epistemic verifier (`crates/apsis-core` + `crates/apsis-cli`):

```bash
# Verify all golden .apsis examples (~1 ms)
cargo run -p apsis-cli -- check examples

# Run the compiler verification test suite (SI units, Pose frames, MVS, ~Qubit, Claim[T] gates)
cargo test
```

---

## Repository Layout

- **[docs/SPECIFICATION.md](docs/SPECIFICATION.md)** — Complete Apsis Language Specification
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — Sovereign Compiler Architecture, `ApsisIR`, & 3-Stage Zero-LLVM Self-Hosting Plan
- **[docs/GRAMMAR.ebnf](docs/GRAMMAR.ebnf)** — Formal LL(k) Surface Grammar
- **[docs/PITCH.md](docs/PITCH.md)** — Overview & Launch Narrative
- **[examples/](examples/)** — Canonical `.apsis` programs (`01_uart_mmio.apsis` through `05_quantum_vqe.apsis`)
- **[crates/](crates/)** — Zero-dependency Stage-0 compiler & Tier-1 verifier (`apsis-core`, `apsis-cli`)
