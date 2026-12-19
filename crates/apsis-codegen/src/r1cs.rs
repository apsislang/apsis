//! Zero-Dependency ZK-SNARK R1CS (Rank-1 Constraint System) Arithmetic Circuit Backend (`--target r1cs`).
//!
//! Compiles pure ApsisIR integer arithmetic functions directly into Groth16/Plonk-compatible
//! R1CS constraint matrices `(A · w) * (B · w) = (C · w)` over the BN254 scalar field,
//! plus a built-in witness evaluator & verifier for sound circuit testing.

use apsis_ir::{IrFunction, IrModule, OpCode, ValueId};
use std::collections::BTreeMap;

pub const BN254_FR_PRIME: &str =
    "21888242871839275222246405745257275088548364400416034343698204186575808495617";

/// Sparse linear combination of witness wires: `sum(coeff * w[wire_id])`.
/// Wire `0` is always the constant `1`; wire `1` is the public return output.
#[derive(Debug, Clone, Default)]
pub struct LinearComb {
    pub terms: BTreeMap<usize, i128>,
}

impl LinearComb {
    pub fn constant(c: i128) -> Self {
        let mut terms = BTreeMap::new();
        if c != 0 {
            terms.insert(0, c);
        }
        Self { terms }
    }

    pub fn wire(id: usize) -> Self {
        let mut terms = BTreeMap::new();
        terms.insert(id, 1);
        Self { terms }
    }

    pub fn as_const(&self) -> Option<i128> {
        if self.terms.is_empty() {
            Some(0)
        } else if self.terms.len() == 1 {
            self.terms.get(&0).copied()
        } else {
            None
        }
    }

    pub fn add(&self, other: &Self) -> Self {
        let mut terms = self.terms.clone();
        for (&w, &c) in &other.terms {
            let entry = terms.entry(w).or_insert(0);
            *entry += c;
            if *entry == 0 {
                terms.remove(&w);
            }
        }
        Self { terms }
    }

    pub fn sub(&self, other: &Self) -> Self {
        let mut terms = self.terms.clone();
        for (&w, &c) in &other.terms {
            let entry = terms.entry(w).or_insert(0);
            *entry -= c;
            if *entry == 0 {
                terms.remove(&w);
            }
        }
        Self { terms }
    }

    pub fn scale(&self, k: i128) -> Self {
        if k == 0 {
            return Self::default();
        }
        let mut terms = BTreeMap::new();
        for (&w, &c) in &self.terms {
            let prod = c * k;
            if prod != 0 {
                terms.insert(w, prod);
            }
        }
        Self { terms }
    }

    pub fn eval(&self, witness: &[i128]) -> i128 {
        self.terms
            .iter()
            .map(|(&w, &c)| c * witness.get(w).copied().unwrap_or(0))
            .sum()
    }
}

#[derive(Debug, Clone)]
pub struct R1csConstraint {
    pub a: LinearComb,
    pub b: LinearComb,
    pub c: LinearComb,
    pub label: String,
}

#[derive(Debug, Clone)]
pub struct R1csCircuit {
    pub fn_name: String,
    pub num_wires: usize,
    pub num_inputs: usize,
    pub wire_names: Vec<String>,
    pub constraints: Vec<R1csConstraint>,
}

impl R1csCircuit {
    /// Evaluates the R1CS constraints against a concrete witness vector `w` (with `w[0] == 1`).
    pub fn verify_witness(&self, witness: &[i128]) -> Result<(), String> {
        if witness.len() != self.num_wires {
            return Err(format!(
                "witness length mismatch: expected {} wires, got {}",
                self.num_wires,
                witness.len()
            ));
        }
        if witness.first().copied() != Some(1) {
            return Err("witness wire 0 must be constant 1".to_string());
        }
        for (idx, con) in self.constraints.iter().enumerate() {
            let va = con.a.eval(witness);
            let vb = con.b.eval(witness);
            let vc = con.c.eval(witness);
            if va * vb != vc {
                return Err(format!(
                    "R1CS constraint #{idx} ({}) unsatisfied: ({va}) * ({vb}) != ({vc})",
                    con.label
                ));
            }
        }
        Ok(())
    }

    /// Synthesizes a valid witness vector for `inputs` by executing the constraint DAG in order.
    pub fn compute_witness(&self, inputs: &[i128]) -> Result<Vec<i128>, String> {
        if inputs.len() != self.num_inputs {
            return Err(format!(
                "expected {} inputs for `{}`, got {}",
                self.num_inputs,
                self.fn_name,
                inputs.len()
            ));
        }
        let mut w = vec![0i128; self.num_wires];
        w[0] = 1;
        for (i, &val) in inputs.iter().enumerate() {
            w[2 + i] = val;
        }
        for con in &self.constraints {
            // Each constraint produced by our emitter has a single newly defined wire in `c` with coeff 1.
            if con.c.terms.len() == 1 {
                if let Some((&dst_wire, &1)) = con.c.terms.iter().next() {
                    let va = con.a.eval(&w);
                    let vb = con.b.eval(&w);
                    w[dst_wire] = va * vb;
                }
            }
        }
        self.verify_witness(&w)?;
        Ok(w)
    }

    pub fn to_json(&self) -> String {
        fn fmt_lc(lc: &LinearComb) -> String {
            let parts: Vec<String> = lc
                .terms
                .iter()
                .map(|(w, c)| format!("[{w}, {c}]"))
                .collect();
            format!("[{}]", parts.join(", "))
        }
        let mut out = String::new();
        out.push_str("{\n");
        out.push_str("  \"format\": \"apsis-r1cs-v1\",\n");
        out.push_str(&format!("  \"field_prime\": \"{BN254_FR_PRIME}\",\n"));
        out.push_str(&format!("  \"function\": \"{}\",\n", self.fn_name));
        out.push_str(&format!("  \"num_wires\": {},\n", self.num_wires));
        out.push_str(&format!("  \"num_inputs\": {},\n", self.num_inputs));
        out.push_str(&format!(
            "  \"num_constraints\": {},\n",
            self.constraints.len()
        ));
        let wnames: Vec<String> = self.wire_names.iter().map(|n| format!("\"{n}\"")).collect();
        out.push_str(&format!("  \"wires\": [{}],\n", wnames.join(", ")));
        out.push_str("  \"constraints\": [\n");
        for (i, c) in self.constraints.iter().enumerate() {
            let comma = if i + 1 < self.constraints.len() {
                ","
            } else {
                ""
            };
            out.push_str(&format!(
                "    {{\"label\": \"{}\", \"a\": {}, \"b\": {}, \"c\": {}}}{comma}\n",
                c.label,
                fmt_lc(&c.a),
                fmt_lc(&c.b),
                fmt_lc(&c.c)
            ));
        }
        out.push_str("  ]\n}\n");
        out
    }
}

pub fn compile_fn_to_r1cs(f: &IrFunction) -> Result<R1csCircuit, String> {
    if f.blocks.len() != 1 {
        return Err(format!(
            "R1CS circuit `{}` must be straight-line arithmetic (found {} basic blocks)",
            f.name,
            f.blocks.len()
        ));
    }

    let mut wire_names = vec!["one".to_string(), "out".to_string()];
    for (pname, _, _) in &f.params {
        wire_names.push(format!("in_{pname}"));
    }
    let mut constraints = Vec::new();
    let mut vals: BTreeMap<ValueId, LinearComb> = BTreeMap::new();
    let mut slots: BTreeMap<u32, LinearComb> = BTreeMap::new();

    for &vid in &f.blocks[0].insts {
        let op = f.ops[vid as usize];
        match op.opcode {
            OpCode::Nop => {}
            OpCode::Param => {
                vals.insert(vid, LinearComb::wire(2 + op.a as usize));
            }
            OpCode::ConstInt => {
                vals.insert(
                    vid,
                    LinearComb::constant(i128::from(f.int_pool[op.a as usize])),
                );
            }
            OpCode::ConstBool => {
                vals.insert(vid, LinearComb::constant(i128::from(op.a != 0)));
            }
            OpCode::Move => {
                if op.flags == 0 {
                    let v = vals.get(&op.b).cloned().unwrap_or_default();
                    slots.insert(op.a, v.clone());
                    vals.insert(vid, v);
                } else {
                    let v = slots.get(&op.a).cloned().unwrap_or_default();
                    vals.insert(vid, v);
                }
            }
            OpCode::Neg => {
                let a = vals.get(&op.a).cloned().unwrap_or_default();
                vals.insert(vid, a.scale(-1));
            }
            OpCode::Add => {
                let a = vals.get(&op.a).cloned().unwrap_or_default();
                let b = vals.get(&op.b).cloned().unwrap_or_default();
                vals.insert(vid, a.add(&b));
            }
            OpCode::Sub => {
                let a = vals.get(&op.a).cloned().unwrap_or_default();
                let b = vals.get(&op.b).cloned().unwrap_or_default();
                vals.insert(vid, a.sub(&b));
            }
            OpCode::Mul => {
                let a = vals.get(&op.a).cloned().unwrap_or_default();
                let b = vals.get(&op.b).cloned().unwrap_or_default();
                if let Some(ca) = a.as_const() {
                    vals.insert(vid, b.scale(ca));
                } else if let Some(cb) = b.as_const() {
                    vals.insert(vid, a.scale(cb));
                } else {
                    let w_id = wire_names.len();
                    wire_names.push(format!("v{vid}"));
                    constraints.push(R1csConstraint {
                        a,
                        b,
                        c: LinearComb::wire(w_id),
                        label: format!("mul_v{vid}"),
                    });
                    vals.insert(vid, LinearComb::wire(w_id));
                }
            }
            OpCode::Ret => {
                let rv = vals.get(&op.a).cloned().unwrap_or_default();
                constraints.push(R1csConstraint {
                    a: rv,
                    b: LinearComb::constant(1),
                    c: LinearComb::wire(1),
                    label: "public_out".to_string(),
                });
            }
            OpCode::RetVoid => {}
            other => {
                return Err(format!(
                    "R1CS backend does not support `{other:?}` in `{}` (pure arithmetic only)",
                    f.name
                ));
            }
        }
    }

    Ok(R1csCircuit {
        fn_name: f.name.clone(),
        num_wires: wire_names.len(),
        num_inputs: f.params.len(),
        wire_names,
        constraints,
    })
}

pub fn emit_zk_r1cs(module: &IrModule) -> Result<String, String> {
    let target_fn = module
        .functions
        .iter()
        .find(|f| f.name != "main" && !f.is_test)
        .or_else(|| module.functions.first())
        .ok_or_else(|| "no function available to compile to R1CS".to_string())?;
    let circuit = compile_fn_to_r1cs(target_fn)?;
    Ok(circuit.to_json())
}
