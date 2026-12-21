# AGENTS.md — AI Coding Agent Guide for Apsis (`apsis` v0.4.0)

**Apsis** (`.apsis`) is a zero-GC, zero-LLVM, formally verified systems, smart-contract, and intelligence language implemented in 100% pure Rust (`std`-only, **0 external crates** in `Cargo.toml` / `Cargo.lock`).

---

## 1. Fastest Agent Loop (Zero-Tempfile CLI & Built-In MCP Server)

```bash
# Attach Apsis directly as an MCP server (Claude Code, Antigravity, Cursor, Windsurf, Codex, Zed)
apsis mcp
apsis context --mcp-config   # Prints ready-to-paste .mcp.json

# Token-dense syntax, contract, 23-target & 31-stdlib cheat-sheet + fuzzy stdlib search
apsis context
apsis context --search lamports --json

# 1-ms inline evaluation & formal verification without creating temp files (-e or --stdin)
apsis check -e 'pub fn add(a: i64, b: i64) -> i64 { a + b }' --json
apsis run   -e 'fn main() -> i64 { let x = 21; x * 2 }' --target all --json

# Machine-readable JSON verification, testing & multi-pass self-healing repair
apsis check  path/to/file.apsis --json
apsis test   path/to/file.apsis --json
apsis repair path/to/file.apsis --apply --json   # Auto-inserts missing `import std.*`, `inout`, `take` & `clamp_*`

# Stage-3 runtime: @perceive DMA rings, @shard RDMA collectives, apsisd @crystallize daemon
apsis perceive path/to/file.apsis --frames 8 --json
apsis shard path/to/file.apsis --simulate --json
apsis daemon demo
```

---

## 2. Writing `.apsis` on Turn 1 (Canonical & Polyglot-Tolerant Syntax)

- **Generics use `[T]` (not `<T>`):** `Option[i64]`, `Result[i64, i64]`, `Slice[i64]`, `BoundedVec[i64, 8]`, `Fin[4]`, `Fixed[32, 16]`, `Simd[i64, 4]`, `Grid[i64, 2, 3]`, `BitSet[Flag]`.
- **Polyglot Agent Tolerance:** Canonical Apsis uses `x := 42`, `mut acc: i64 = 0`, `type Pt = { x: i64, y: i64 }`, `@total`, `import std.chain`, `Phase.Orbit`, and `return expr`. However, the parser **also natively accepts** Rust/TS/Go muscle-memory forms so agents never waste turns on surface trivia:
  - `let x = 42`, `let mut x: i64 = 0`, `let (a, b) = pair`, `let [h, ..] = arr`, `let { x, y } = pt`
  - `pub fn`, `pub struct Foo { ... }`, `pub enum`, `#[total]`, `#[test]`, `use std::chain::{...}`, `Phase::Orbit`
  - `&self` (`let`) and `&mut self` (`inout`) in `impl` methods
  - Nested `/* ... */` block comments, `#!/usr/bin/env apsis`, and implicit tail-expression returns (`{ a + b }`, `if/else`, `match`)
- **Mutable Value Semantics (No `'a` Lifetimes):**
  - Default parameters are read-only values.
  - Use `inout p: T` for exclusive in-place mutation (`bump(inout counter)` at call site; `E0304`/`E0305`).
  - Use `take r: ~T` to transfer linear resources (`~Lamports`, `~Tx`, `~Arena`, `~Qubit`, `~Budget`, `~Grant`, `linear type`; `E0301`/`E0302`/`E0303`).
- **Interactive Sketch-First Holes:**
  - **Typed Expression Hole (`[E0523]`):** Write `?goal`, `???`, or `todo("goal")` in *any* expression position (`let v: f64[m / s] = ?speed`, `return ?out`) and run `apsis check --json` to inspect the exact expected type/SI unit/frame, `*`-starred type-matching locals in scope, active effects, and `ensures` postcondition!
  - **Proof-State Hole (`[E0518]`):** Write `proof_hole()` at statement level to inspect live SMT intervals, path facts, and postcondition goals.

---

## 3. Repository Guardrails (When Modifying the Compiler)

- **Zero External Dependencies:** Never add crates to `Cargo.toml`; keep the workspace 100% pure Rust `std`.
- **Verification Before Commit:**
  ```bash
  cargo fmt --all -- --check
  cargo clippy --all-targets -- -D warnings
  cargo test
  cargo run -p apsis-cli -- check examples selfhost/compiler.apsis
  cargo run -p apsis-cli -- test examples
  ```
- **Pure-Apsis Stage-2 & Stage-3 Self-Hosted Toolchain (`selfhost/*.apsis`):** Keep all 11 `selfhost/` modules (`lexer`, `parser`, `unifier`, `smt`, `ir`, `codegen_arm64`, `codegen_x86_rv64`, `codegen_wasm_chain`, `codegen_accel`, `runtime`, `compiler`) 100% pure `.apsis` (`<= 8` register parameters per function, zero shelling out to `clang`/`ld`/`codesign`/Rust) and preserve the `SHA-256(apsisc_stage2) == SHA-256(apsisc_stage3)` fixed point.
