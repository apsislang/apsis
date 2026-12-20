---
name: apsis-proofs
description: Formally verify Apsis (.apsis) functions down to machine code using @total, requires/ensures contracts, is_at / .at() zero-check indexing, omega/grind/cc/calc proofs, proof_hole() inspection, @envelope(wcet, max_stack), and apsis verify-codegen.
---

# Apsis Formal Verification & Proof Skill (`apsis-proofs`)

Use this workflow to write mathematically proved, panic-free `.apsis` code verified by `apsis-core::smt` (`omega` weighted difference logic + `grind` branch splitting + `cc` congruence closure + sound interval abstract interpretation) and `apsis verify-codegen`.

## 1. `@total` Functions & Braced `requires` / `ensures` Contracts

Annotate pure, terminating, panic-free functions with `@total`. Both braced Rattle-style contracts and closure `ensures` are supported:

```apsis
type TelemetryVec = {
    data: [4]i64,
    used: usize in 0..=4,
}

impl TelemetryVec {
    @total
    fn at(self, index: usize) -> i64
        requires { index < self.now.used }
        ensures  { is_at(self.now.data, index, result.now) }
    {
        return self.data.at(index)
    }
}
```

### Rules Enforced by `@total`
1. **Purity (`E0432`):** Cannot declare side effects other than `!Pure`.
2. **Termination (`E0432`, `E0512`):** Call graph must be acyclic, and every `while` loop must carry a proven `decreases <expr>` measure.
3. **Caller Precondition Proof (`E0507`):** Every caller of a `@total` function or method must statically prove all `requires` clauses.
4. **Constructive Postcondition & Bounds Proofs (`E0501`, `E0508`):** Every `arr[i]` / `arr.at(i)` must be statically proven in bounds, and every `ensures` clause must be constructively proved (not merely sampled).

## 2. Temporal State (`.now`, `.old`, `old(x)`), Lemmas & `ghost calc`

- In `requires` / `ensures` / `invariant`:
  - `x.now` (or `x`) refers to the current/post-state value (`self.now`, `result.now`).
  - `x.old` (or `old(x)`) refers to the entry pre-state of an `inout` parameter.
  - `is_at(seq, idx, val)` (or `specs.IsAt(seq, idx, val)`) asserts `0 <= idx < len(seq) && val == seq[idx]`.
- **Interactive Goal & Typed Hole Inspection (`E0518` & `E0523`):**
  - Drop `proof_hole()` at statement level (`E0518`) to print all live interval bounds, path facts, and the active `ensures` obligation at that program point.
  - Drop `?goal` or `todo("goal")` inside any expression (`E0523`) to inspect the expected type/SI unit/frame, type-matching locals in scope (`*name: Type`), effects, and `ensures` goal via `apsis check file.apsis --json`.
  - Run `apsis repair file.apsis --apply --json` to auto-heal missing `import std.*`, `inout`/`take` call-site modifiers, and bounded `ensures` return clamps.
- **Equational / Inequality Chains (`E0519`) & `@lemma`:**
  ```apsis
  @lemma
  ghost fn mono_step(a: i64, b: i64)
      requires { a >= b + 2 }
      ensures  { a > b }
  {}

  fn step_proof(x: i64, y: i64) -> i64
      requires { x >= y + 2 }
      ensures  { result > y }
  {
      ghost {
          mono_step(x, y)
          calc {
              x
              >= { y + 2 }
              >  { y }
          }
      }
      return x
  }
  ```

## 3. Hardware Stack, WCET & Translation Validation Commands

- **Hardware Resource Envelopes:** `@envelope(wcet: 50_us, max_heap: 0_B, max_stack: 256_B)` verifies cycle budgets (`E0416`), zero heap (`E0413`), and exact compiled `ARM64` / `x86_64` / `RISC-V64` prologue `frame_bytes` across the transitive call graph (`E0414`).
- **Verification & TCB Audit Commands:**
  ```bash
  apsis check file.apsis --lock          # Verify & update SHA3-256 sealed apsis.lock
  apsis check --frozen                   # CI check rejecting forged/stale apsis.lock
  apsis verify-codegen file.apsis        # Multi-ISA + @test/@fuzz multi-input equivalence seal
  apsis audit file.apsis --tcb           # Enumerate @total fns & all TCB boundary sites
  apsis smt file.apsis                   # Export SMT-LIB2 obligations for Z3/CVC5
  ```
