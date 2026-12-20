---
name: apsis-lang
description: Write, format, test, and cross-compile programs in the Apsis systems and intelligence programming language (.apsis). Use whenever authoring or editing .apsis code, using Mutable Value Semantics (let/inout/take), linear resources (~Arena, ~Qubit, ~T[State]), SI units, 3D Pose frames, or zero-heap compound types.
---

# Apsis Language Authoring Skill (`apsis-lang`)

Apsis (`.apsis`) is a zero-GC, zero-LLVM systems, smart-contract, and intelligence language combining Mutable Value Semantics (no `'a` lifetimes), substructural linear types (`~T`, including `std.chain` `~Lamports`), compile-time SI units & 3D coordinate frames, algebraic capability effects (`with !IO`), and 23 direct compilation targets (including `solana-sbpf`, `ebpf`, `evm`, `zkvm-rv64`, and `wasm-contract`).

## 1. Core Syntax & Ownership (`let`, `inout`, `take`)

- **Bindings:** `x := 42` (immutable inferred), `x: u16 = 42` (explicit), `mut acc := 0` (mutable).
- **Parameter Modes:**
  - `x: T` — read-only borrow by value (default).
  - `inout x: T` — exclusive in-place mutation (`bump(inout counter)` at call site; overlapping `inout` projections fail `E0304`).
  - `take x: ~T` — linear ownership transfer (`close(take handle)` at call site; use-after-`take` fails `E0301`, dropping a linear `~T` fails `E0302`).
- **User Linear Typestates (`~Resource[State]`):**
  ```apsis
  type Closed = { tag: i64 }
  type Armed  = { tag: i64 }
  linear type Valve[State] = { bar: i64 }

  fn arm(take v: ~Valve[Closed]) -> ~Valve[Armed] {
      next := Valve[Armed] { bar: v.bar }
      consume_linear(take v)
      return next
  }
  ```

## 2. Built-In Scalar & Zero-Heap Compound Types

- **Scalars:** `i1..=i64`, `isize`, `i128`, `u1..=u64`, `usize`, `u128` (`E0325`), `f16`/`bf16`/`f32`/`f64`, `Fixed[32, 16]` (`E0327`), `Complex[T]` (`3.0 + 4.0i`), `Quaternion[T]` (`.rotate_vec3(...)`, `E0328`), `char` (`'A'`, `'\u{03BB}'`, `'a'..='z'`), `bool`, `str`, and bottom type `never` / `!` (`E0326`).
- **Zero-Heap Compounds:**
  - Fixed arrays `[N]T` (`[10, 20, 30, 40]`), enum-indexed arrays `[Phase]i64`, and `$` length shorthand (`arr[$ - 1]`).
  - Zero-copy views `Slice[T]` (`arr[1..$ - 1]`, `arr[lo..=hi]`, read-only `E0329`).
  - Stack-inline `BoundedVec[T, Cap]` (`mut v := BoundedVec[i64, 8]()`, `v.push(x)`, `v.pop()`, `E0522`).
  - Dependent finite index `Fin[N]` (`idx := Fin[4](2)`, `Fin[4].of_mod(x)`, proven in `0..N`, `E0331`).
  - Explicit SIMD `Simd[i64 | f64, 2 | 4 | 8]` (`.splat(v)`, `.xyzw`/`.rgba` swizzles, `.reduce_add()`, `simd_select`).
  - 2D `Grid[T, Rows, Cols]` (`mut g := Grid[i64, 3, 4](0)`, `g[r, c] = 7`, `g[$ - 1, $ - 1]`).
  - 1-word enum bitsets `BitSet[Flag]` (`[.Armed, .GpsFix]`, `in`, `!in`, `|`, `&`, `-`, `^`, `<=`).
- **Compile-Time Introspection:** `typeof(expr)`, `static if COND { ... }`, `static for f in fields_of(Struct) { pkt.(f) ... }`, `field_count(Struct)`.

## 3. Effects, Epistemic Safety & CLI Loop

- Side effects must be declared on the signature: `fn log(msg: str) with !IO { println(msg) }`.
- Probabilistic `Claim[T]` values require `.verify_or(|v| ..., fallback)` before reaching `!Actuator`, `!DB`, `!Net`, or `!MMIO`.
- Fast verification loop (~3 ms):
  ```bash
  apsis fmt path/to/file.apsis
  apsis check path/to/file.apsis
  apsis test path/to/file.apsis
  apsis run path/to/file.apsis --target all
  ```
