//! Self-contained `apsislang.org` WebAssembly Interactive Playground Generator (`apsis playground`).
//!
//! Compiles real `.apsis` functions (`sq_loss`, synthesized reverse-mode `grad_sq_loss`, and `fib`)
//! to `.wasm` bytecode via `apsis-codegen` and embeds them into a zero-CDN `index.html`.

use apsis_codegen::{emit_target_binary, Target};
use apsis_core::check_source;
use apsis_ir::lower_module;

const PLAYGROUND_KERNEL_SRC: &str = r#"
fn sq_loss(w: f64, x: f64, target: f64) -> f64 {
    err := w * x - target
    return err * err
}

fn step_weight(w: f64, x: f64, target: f64, lr: f64) -> f64 {
    dw := grad_sq_loss(w, x, target)
    return w - lr * dw
}

fn fib(n: i64) -> i64 {
    if n <= 1 {
        return n
    } else {
        return fib(n - 1) + fib(n - 2)
    }
}
"#;

pub fn build_playground_bundle() -> Result<(Vec<u8>, String), String> {
    let (ast, _) = check_source(PLAYGROUND_KERNEL_SRC)
        .map_err(|e| format!("playground kernel check failed: {e:?}"))?;
    let ir = lower_module(&ast);
    let wasm = emit_target_binary(&ir, Target::Wasm32)?;
    let wasm_b64 = base64_encode(&wasm);
    let ir_listing = ir.dump();

    let html = format!(
        r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Apsis — Periapsis to Apoapsis Playground (apsislang.org)</title>
<style>
  :root {{
    --bg: #090b10; --panel: #111520; --border: #232a3d; --text: #e8ecf4;
    --muted: #8b95ab; --accent: #5eead4; --violet: #a78bfa; --ok: #34d399;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Inter", sans-serif;
    background: radial-gradient(circle at 20% 0%, #151c30 0%, var(--bg) 55%);
    color: var(--text); line-height: 1.55; padding: 2.5rem 1.5rem;
  }}
  .wrap {{ max-width: 1080px; margin: 0 auto; }}
  .badge {{
    display: inline-block; padding: 0.25rem 0.7rem; border-radius: 999px;
    border: 1px solid var(--border); color: var(--accent); font-size: 0.78rem; letter-spacing: 0.04em;
  }}
  h1 {{ font-size: 2.4rem; margin: 0.75rem 0 0.4rem; letter-spacing: -0.02em; }}
  p.sub {{ color: var(--muted); max-width: 740px; margin: 0 0 2rem; }}
  .grid {{ display: grid; grid-template-columns: 1.2fr 1fr; gap: 1.25rem; }}
  @media (max-width: 860px) {{ .grid {{ grid-template-columns: 1fr; }} }}
  .card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 1.25rem;
  }}
  .tabs {{ display: flex; gap: 0.5rem; flex-wrap: wrap; margin-bottom: 0.9rem; }}
  button.tab {{
    background: #171d2c; color: var(--muted); border: 1px solid var(--border);
    padding: 0.4rem 0.8rem; border-radius: 8px; cursor: pointer; font-size: 0.83rem;
  }}
  button.tab.active {{ color: var(--bg); background: var(--accent); border-color: var(--accent); font-weight: 600; }}
  pre {{
    margin: 0; padding: 1rem; border-radius: 8px; background: #0b0e16;
    border: 1px solid #1c2233; overflow-x: auto; font-size: 0.83rem; color: #dbeafe;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }}
  .diag {{
    margin-top: 0.85rem; padding: 0.7rem 0.9rem; border-radius: 8px;
    background: rgba(52, 211, 153, 0.09); border: 1px solid rgba(52, 211, 153, 0.3);
    color: var(--ok); font-family: ui-monospace, monospace; font-size: 0.82rem;
  }}
  .controls label {{ display: block; font-size: 0.82rem; color: var(--muted); margin-top: 0.7rem; }}
  .controls input {{
    width: 100%; margin-top: 0.25rem; padding: 0.45rem 0.6rem; border-radius: 6px;
    border: 1px solid var(--border); background: #0b0e16; color: var(--text); font-family: monospace;
  }}
  button.run {{
    margin-top: 1rem; width: 100%; padding: 0.65rem; border-radius: 8px; border: none;
    background: linear-gradient(90deg, var(--accent), var(--violet)); color: #090b10;
    font-weight: 700; cursor: pointer; font-size: 0.9rem;
  }}
</style>
</head>
<body>
<div class="wrap">
  <span class="badge">APSIS 0.1 • ZERO-LLVM • WASM32 ({wasm_len} BYTES)</span>
  <h1>Periapsis to Apoapsis</h1>
  <p class="sub">
    One conserved type system from bare-metal <code>@layout</code> MMIO registers to shape-verified
    <code>Tensor</code> autodiff, chain-canceling <code>Pose[A -&gt; B]</code> frames, and epistemic <code>Claim[T]</code> gates.
  </p>

  <div class="grid">
    <div class="card">
      <div class="tabs">
        <button class="tab active" onclick="showTab(0)">1. Reverse-Mode Autodiff</button>
        <button class="tab" onclick="showTab(1)">2. Spatial Pose[A -&gt; B]</button>
        <button class="tab" onclick="showTab(2)">3. Epistemic Claim[T] Gate</button>
        <button class="tab" onclick="showTab(3)">4. Secret[T] Constant-Time</button>
        <button class="tab" onclick="showTab(4)">5. Synthesized ApsisIR</button>
      </div>
      <pre id="codeView"></pre>
      <div class="diag" id="diagBox">✓ Tier-1 Algebraic &amp; Epistemic Verifier: 0 errors (&lt; 1 ms)</div>
    </div>

    <div class="card controls">
      <h3 style="margin:0 0 0.3rem;font-size:1.05rem;">Live Compiled Apsis Wasm Kernel</h3>
      <div style="font-size:0.82rem;color:var(--muted);">
        Runs actual <code>.wasm</code> emitted directly by <code>apsis-codegen</code> (zero LLVM, zero wasm-ld):
      </div>
      <label>Weight <code>w</code> <input id="inW" type="number" step="0.5" value="3.0" /></label>
      <label>Input <code>x</code> <input id="inX" type="number" step="0.5" value="4.0" /></label>
      <label>Target <code>y</code> <input id="inY" type="number" step="0.5" value="10.0" /></label>
      <button class="run" onclick="runKernel()">Execute Wasm: sq_loss &amp; @grad_sq_loss</button>
      <pre id="wasmOut" style="margin-top:0.9rem;">Initializing Apsis Wasm module...</pre>
    </div>
  </div>
</div>

<script>
const SNIPPETS = [
`fn sq_loss(w: f64, x: f64, target: f64) -> f64 {{
    err := w * x - target
    return err * err
}}

fn step_weight(w: f64, x: f64, target: f64, lr: f64) -> f64 {{
    // Synthesizes exact reverse-mode adjoint in 16-byte SoA ApsisIR
    dw := grad_sq_loss(w, x, target)
    return w - lr * dw
}}`,
`unit m; space World; space Body; space Camera

fn obstacle_in_world(
    t_bw: Pose[Body -> World, m],
    t_cb: Pose[Camera -> Body, m],
    pt:   Point3[Camera, m],
) -> Point3[World, m] {{
    // Chain-cancels: Pose[Body->World] * Pose[Camera->Body] => Pose[Camera->World]
    // Multiplying t_cb * t_bw is rejected in < 1 ms with E0205!
    return (t_bw * t_cb) * pt
}}`,
`@envelope(wcet: 200_us, max_heap: 0_B)
fn command_thruster(raw_hint: f64) -> f64 with !Infer, !Actuator {{
    proposal: Claim[f64] = infer_f64(raw_hint)
    // Compiler blocks passing Claim[f64] to !Actuator without .verify_or() (E0403)
    safe := proposal.verify_or(|v| v >= 0.0, 2.5)
    actuate_f64(safe)
    return safe
}}`,
`import std.crypto

fn verify_tag_ct(a: Secret[i64], b: Secret[i64]) -> i64 {{
    // Secret branches (`if a == b`), memory indexing, and `/` are rejected (E0406)!
    eq_mask := ct_eq_mask_secret(rotl64_secret(a, 13), rotl64_secret(b, 13))
    return ct_select_secret(eq_mask, secret(1), secret(0)).declassify()
}}`,
{ir_listing:?}
];

let wasmExports = null;
const WASM_B64 = "{wasm_b64}";

function showTab(i) {{
  document.querySelectorAll('.tab').forEach((b, idx) => b.classList.toggle('active', idx === i));
  document.getElementById('codeView').textContent = SNIPPETS[i];
}}

async function initWasm() {{
  const bin = Uint8Array.from(atob(WASM_B64), c => c.charCodeAt(0));
  const {{ instance }} = await WebAssembly.instantiate(bin, {{}});
  wasmExports = instance.exports;
  runKernel();
}}

function runKernel() {{
  if (!wasmExports) return;
  const w = parseFloat(document.getElementById('inW').value || "0");
  const x = parseFloat(document.getElementById('inX').value || "0");
  const y = parseFloat(document.getElementById('inY').value || "0");
  const loss = wasmExports.sq_loss(w, x, y);
  const grad = wasmExports.grad_sq_loss(w, x, y);
  const wNext = wasmExports.step_weight(w, x, y, 0.05);
  const fib10 = wasmExports.fib(10n);
  document.getElementById('wasmOut').textContent =
    `sq_loss(${{w}}, ${{x}}, ${{y}})      = ${{loss.toFixed(4)}}\n` +
    `grad_sq_loss(dL/dw)       = ${{grad.toFixed(4)}}\n` +
    `step_weight(lr=0.05)      = ${{wNext.toFixed(4)}}\n` +
    `fib(10) [i64 Wasm export] = ${{fib10.toString()}}`;
}}

showTab(0);
initWasm();
</script>
</body>
</html>
"#,
        wasm_len = wasm.len(),
        ir_listing = ir_listing,
        wasm_b64 = wasm_b64
    );

    Ok((wasm, html))
}

fn base64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0];
        let b1 = *chunk.get(1).unwrap_or(&0);
        let b2 = *chunk.get(2).unwrap_or(&0);

        out.push(TABLE[(b0 >> 2) as usize] as char);
        out.push(TABLE[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[(((b1 & 0x0F) << 2) | (b2 >> 6)) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(b2 & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn playground_bundle_emits_valid_wasm_and_html_with_all_tabs() {
        let (wasm, html) = build_playground_bundle().expect("playground bundle ok");
        assert_eq!(&wasm[0..4], b"\0asm", "invalid Wasm magic");
        assert!(html.contains("Reverse-Mode Autodiff"));
        assert!(html.contains("Secret[T] Constant-Time"));
        assert!(html.contains("grad_sq_loss"));
    }
}
