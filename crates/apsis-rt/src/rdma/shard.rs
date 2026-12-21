//! From `@shard(tp: T, dp: D)` source annotations to executable collective plans.

// Index arithmetic over ranks, steps and elements reads clearer than zipped iterators here.
#![allow(clippy::needless_range_loop)]

use super::collective::{
    choose_algo, overlap_buckets, schedule, step_count, Algo, Bucket, Cluster, LinkProfile, Mesh,
    OverlapReport,
};
use super::qp::RdmaConfig;
use apsis_core::ast::{Expr, Item, Module, TypeArg, TypeExpr};
use std::time::Duration;

/// A tensor parameter (or return value) of a sharded function.
#[derive(Debug, Clone, PartialEq)]
pub struct ShardTensor {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub bits: usize,
}

impl ShardTensor {
    pub fn elems(&self) -> usize {
        self.shape.iter().product::<usize>().max(1)
    }

    pub fn bytes_per_elem(&self) -> f64 {
        self.bits as f64 / 8.0
    }
}

/// A function annotated with `@shard`.
#[derive(Debug, Clone, PartialEq)]
pub struct ShardSpec {
    pub fn_name: String,
    pub mesh: Mesh,
    pub params: Vec<ShardTensor>,
    pub ret: Option<ShardTensor>,
}

fn dtype_bits(name: &str) -> usize {
    match name {
        "f64" | "i64" | "u64" => 64,
        "f32" | "i32" | "u32" | "tf32" => 32,
        "bf16" | "f16" | "i16" | "u16" => 16,
        "fp8" | "f8" | "e4m3" | "e5m2" | "i8" | "u8" => 8,
        "mxfp4" | "fp4" | "i4" | "u4" => 4,
        _ => 32,
    }
}

fn tensor_of(name: &str, ty: &TypeExpr) -> Option<ShardTensor> {
    if ty.name != "Tensor" {
        return None;
    }
    let mut dtype = "f32".to_string();
    let mut shape = Vec::new();
    for a in &ty.args {
        match a {
            TypeArg::Type(t) => dtype = t.name.clone(),
            TypeArg::Shape(dims) => {
                shape = dims
                    .iter()
                    .map(|d| d.parse::<usize>().unwrap_or(1))
                    .collect();
            }
            _ => {}
        }
    }
    Some(ShardTensor {
        name: name.to_string(),
        bits: dtype_bits(&dtype),
        dtype,
        shape,
    })
}

/// Collects every `@shard` function with its mesh and tensor signature.
pub fn shard_specs(module: &Module) -> Vec<ShardSpec> {
    let mut out = Vec::new();
    for item in &module.items {
        let Item::FnDecl(f) = item else { continue };
        let Some(attr) = f.attrs.iter().find(|a| a.name == "shard") else {
            continue;
        };
        let (mut tp, mut dp) = (1usize, 1usize);
        for (k, v) in &attr.args {
            let mut set = |key: &str, val: i64| match key {
                "tp" => tp = val.max(1) as usize,
                "dp" => dp = val.max(1) as usize,
                _ => {}
            };
            match (k.as_deref(), v) {
                (Some(key), Expr::IntLit { value, .. }) => set(key, *value),
                // `@shard(mesh: [tp: 8, dp: 64])` style is parsed as named args by the frontend;
                // positional integers fill tp then dp.
                (None, Expr::IntLit { value, .. }) => {
                    if tp == 1 {
                        tp = (*value).max(1) as usize
                    } else {
                        dp = (*value).max(1) as usize
                    }
                }
                _ => {}
            }
        }
        out.push(ShardSpec {
            fn_name: f.name.clone(),
            mesh: Mesh { tp, dp },
            params: f
                .params
                .iter()
                .filter_map(|p| tensor_of(&p.name, &p.ty))
                .collect(),
            ret: f.ret_ty.as_ref().and_then(|t| tensor_of("return", t)),
        });
    }
    out
}

/// One collective phase of a plan.
#[derive(Debug, Clone, PartialEq)]
pub struct PlanPhase {
    pub name: String,
    pub groups: Vec<Vec<usize>>,
    pub algo: Algo,
    pub elems: usize,
    pub bytes_per_elem: f64,
    pub steps: usize,
    /// Bytes each rank puts on the wire in this phase.
    pub wire_bytes_per_rank: f64,
    pub est_us: f64,
}

/// Collective plan for one `@shard` function.
#[derive(Debug, Clone, PartialEq)]
pub struct ShardPlan {
    pub spec: ShardSpec,
    pub link: LinkProfile,
    pub phases: Vec<PlanPhase>,
    pub overlap: Option<OverlapReport>,
}

impl ShardPlan {
    pub fn total_us(&self) -> f64 {
        self.phases.iter().map(|p| p.est_us).sum()
    }
}

fn phase(
    name: &str,
    groups: Vec<Vec<usize>>,
    elems: usize,
    bpe: f64,
    link: &LinkProfile,
) -> Option<PlanPhase> {
    let g = groups.first()?;
    if g.len() < 2 || elems == 0 {
        return None;
    }
    let (algo, est_us) = choose_algo(g, elems, bpe, link);
    let sched = schedule(algo, g, elems);
    let me = g[0];
    let wire = sched
        .iter()
        .filter(|t| t.src == me)
        .map(|t| t.len as f64 * bpe)
        .sum();
    Some(PlanPhase {
        name: name.to_string(),
        steps: step_count(&sched),
        groups,
        algo,
        elems,
        bytes_per_elem: bpe,
        wire_bytes_per_rank: wire,
        est_us,
    })
}

/// Plans the collectives a `@shard(tp, dp)` function needs:
///
/// 1. **TP all-reduce** of the row-parallel output across each tensor-parallel group.
/// 2. **DP all-reduce** of each rank's gradient shard (`elems / tp` per parameter) across each
///    data-parallel group, bucketed per parameter and overlapped with backward compute.
///
/// `backward_tflops` estimates when each parameter's gradient is ready (`2 * elems` FLOPs per
/// parameter shard, last parameter first) for the overlap report.
pub fn plan_shard(spec: &ShardSpec, link: &LinkProfile, backward_tflops: f64) -> ShardPlan {
    let mesh = spec.mesh;
    let mut phases = Vec::new();
    let out = spec.ret.as_ref().or(spec.params.first());
    if let Some(t) = out {
        if let Some(p) = phase(
            "tp all-reduce (row-parallel output)",
            mesh.tp_groups(),
            t.elems(),
            t.bytes_per_elem(),
            link,
        ) {
            phases.push(p);
        }
    }
    let shard_elems: usize = spec
        .params
        .iter()
        .map(|p| p.elems().div_ceil(mesh.tp))
        .sum();
    let bpe = spec
        .params
        .first()
        .map(ShardTensor::bytes_per_elem)
        .unwrap_or(4.0);
    if let Some(p) = phase(
        "dp all-reduce (gradient shards)",
        mesh.dp_groups(),
        shard_elems,
        bpe,
        link,
    ) {
        phases.push(p);
    }
    let overlap = if mesh.dp > 1 && !spec.params.is_empty() {
        let flops_per_us = backward_tflops.max(1e-6) * 1e6;
        let mut t = 0.0;
        let buckets: Vec<Bucket> = spec
            .params
            .iter()
            .enumerate()
            .rev()
            .map(|(i, p)| {
                let e = p.elems().div_ceil(mesh.tp);
                t += 2.0 * e as f64 / flops_per_us;
                Bucket {
                    name_index: i,
                    elems: e,
                    ready_at_us: t,
                }
            })
            .collect();
        let g = &mesh.dp_groups()[0];
        Some(overlap_buckets(&buckets, g, bpe, link, t))
    } else {
        None
    };
    ShardPlan {
        spec: spec.clone(),
        link: *link,
        phases,
        overlap,
    }
}

/// Result of executing a plan on an in-process RDMA cluster.
#[derive(Debug, Clone)]
pub struct SimulationReport {
    pub ranks: usize,
    pub phases: Vec<(String, Duration, u64, u64)>,
    pub max_abs_error: f64,
    pub bit_identical: bool,
}

/// Executes every phase of `plan` with real RDMA traffic over a loopback fabric (ranks are
/// threads) and checks the results against an exact reference sum.
pub fn simulate_plan(
    plan: &ShardPlan,
    loss: f64,
    max_elems: usize,
) -> Result<SimulationReport, String> {
    let n = plan.spec.mesh.ranks();
    if n > 256 {
        return Err(format!("simulation is capped at 256 ranks (plan has {n})"));
    }
    let cfg = RdmaConfig::default();
    let mut cluster = Cluster::loopback(n, cfg, loss, 0xA951_5D00);
    let mut phases = Vec::new();
    let mut max_err = 0.0f64;
    let mut identical = true;
    for ph in &plan.phases {
        let elems = ph.elems.min(max_elems).max(1);
        let inputs: Vec<Vec<f32>> = (0..n)
            .map(|r| {
                (0..elems)
                    .map(|k| (((r * 131 + k * 17) % 1024) as f32 - 512.0) / 64.0)
                    .collect()
            })
            .collect();
        let run = cluster.all_reduce(
            &ph.groups,
            ph.algo,
            inputs.clone(),
            Duration::from_secs(120),
        )?;
        for g in &ph.groups {
            for k in 0..elems {
                let want: f64 = g.iter().map(|&r| inputs[r][k] as f64).sum();
                for &r in g {
                    max_err = max_err.max((run.buffers[r][k] as f64 - want).abs());
                    identical &= run.buffers[r][k].to_bits() == run.buffers[g[0]][k].to_bits();
                }
            }
        }
        phases.push((ph.name.clone(), run.elapsed, run.packets, run.retransmits));
    }
    Ok(SimulationReport {
        ranks: n,
        phases,
        max_abs_error: max_err,
        bit_identical: identical,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plans_and_executes_example_36_mesh() {
        let src = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../examples/36_match_expr_soa_shard_db.apsis"
        ))
        .unwrap();
        let module = apsis_core::parse_source(&src).unwrap();
        let specs = shard_specs(&module);
        assert_eq!(specs.len(), 1);
        let s = &specs[0];
        assert_eq!(s.fn_name, "sharded_proj");
        assert_eq!(s.mesh, Mesh { tp: 4, dp: 8 });
        assert_eq!(s.params[0].shape, vec![8, 16]);
        assert_eq!(s.params[0].bits, 16);

        let plan = plan_shard(s, &LinkProfile::IB_NDR, 100.0);
        assert_eq!(plan.phases.len(), 2);
        assert_eq!(plan.phases[0].groups.len(), 8);
        assert_eq!(plan.phases[1].groups.len(), 4);
        assert_eq!(plan.phases[1].elems, 128 / 4);
        assert!(plan.total_us() > 0.0);
        assert!(plan.overlap.is_some());

        let sim = simulate_plan(&plan, 0.0, 4096).unwrap();
        assert_eq!(sim.ranks, 32);
        assert!(sim.bit_identical);
        assert!(sim.max_abs_error < 1e-3, "{}", sim.max_abs_error);
    }
}
