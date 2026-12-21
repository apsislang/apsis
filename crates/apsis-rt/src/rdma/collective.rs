//! Collective scheduling and execution for `@shard(tp, dp)` device meshes.
//!
//! * [`Mesh`] maps ranks onto a `tp × dp` grid (`rank = dp_index * tp + tp_index`), so
//!   tensor-parallel groups are contiguous (intra-node) and data-parallel groups are strided.
//! * [`ring_allreduce`] and [`rhd_allreduce`] produce explicit per-step transfer schedules
//!   (reduce-scatter + all-gather). [`estimate_us`] prices a schedule under an α-β model with
//!   separate intra-node and inter-node links, and [`choose_algo`] picks the cheaper one.
//! * [`overlap_buckets`] schedules bucketed gradient all-reduces against backward compute on a
//!   single communication stream and reports the exposed communication time.
//! * [`Cluster`] executes a schedule for real: every rank is an [`RdmaNode`] and every transfer
//!   is an RDMA WRITE-with-immediate into the peer's staging region, followed by a local
//!   reduction. All ranks finish with bit-identical buffers.

// Index arithmetic over ranks, steps and elements reads clearer than zipped iterators here.
#![allow(clippy::needless_range_loop)]

use super::fabric::{FabricPort, LoopbackFabric};
use super::qp::{Access, CqOpcode, MrKey, RdmaConfig, RdmaNode, WcStatus};
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// A `tp × dp` device mesh.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mesh {
    pub tp: usize,
    pub dp: usize,
}

impl Mesh {
    pub fn ranks(&self) -> usize {
        self.tp * self.dp
    }

    /// `(dp_index, tp_index)` of a rank.
    pub fn coords(&self, rank: usize) -> (usize, usize) {
        (rank / self.tp, rank % self.tp)
    }

    /// All tensor-parallel groups (contiguous ranks).
    pub fn tp_groups(&self) -> Vec<Vec<usize>> {
        (0..self.dp)
            .map(|d| (0..self.tp).map(|t| d * self.tp + t).collect())
            .collect()
    }

    /// All data-parallel groups (ranks strided by `tp`).
    pub fn dp_groups(&self) -> Vec<Vec<usize>> {
        (0..self.tp)
            .map(|t| (0..self.dp).map(|d| d * self.tp + t).collect())
            .collect()
    }
}

/// One point-to-point transfer of `len` elements starting at element `offset`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Transfer {
    pub step: usize,
    pub src: usize,
    pub dst: usize,
    pub offset: usize,
    pub len: usize,
    /// `true`: receiver adds into its buffer (reduce-scatter); `false`: receiver overwrites
    /// (all-gather).
    pub reduce: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Algo {
    Ring,
    HalvingDoubling,
}

impl Algo {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Ring => "ring",
            Self::HalvingDoubling => "recursive halving-doubling",
        }
    }
}

/// Ring all-reduce over `group` for a buffer of `elems` elements: `n-1` reduce-scatter steps
/// followed by `n-1` all-gather steps.
pub fn ring_allreduce(group: &[usize], elems: usize) -> Vec<Transfer> {
    let n = group.len();
    let mut out = Vec::new();
    if n < 2 {
        return out;
    }
    let bound = |k: usize| k * elems / n;
    let chunk = |k: usize| (bound(k), bound(k + 1) - bound(k));
    for s in 0..n - 1 {
        for i in 0..n {
            let (offset, len) = chunk((i + n - s) % n);
            out.push(Transfer {
                step: s,
                src: group[i],
                dst: group[(i + 1) % n],
                offset,
                len,
                reduce: true,
            });
        }
    }
    for s in 0..n - 1 {
        for i in 0..n {
            let (offset, len) = chunk((i + 1 + n - s) % n);
            out.push(Transfer {
                step: n - 1 + s,
                src: group[i],
                dst: group[(i + 1) % n],
                offset,
                len,
                reduce: false,
            });
        }
    }
    out.retain(|t| t.len > 0);
    out
}

/// Recursive halving (reduce-scatter) then recursive doubling (all-gather). `group.len()` must
/// be a power of two, which `@shard` already guarantees (`E0424`).
pub fn rhd_allreduce(group: &[usize], elems: usize) -> Vec<Transfer> {
    let n = group.len();
    let mut out = Vec::new();
    if n < 2 || !n.is_power_of_two() {
        return out;
    }
    let steps = n.trailing_zeros() as usize;
    // ranges[i][k] = (lo, hi) rank i keeps after reduce-scatter step k
    let mut history = vec![Vec::with_capacity(steps + 1); n];
    for (i, h) in history.iter_mut().enumerate() {
        let (mut lo, mut hi) = (0usize, elems);
        h.push((lo, hi));
        for k in 0..steps {
            let mask = n >> (k + 1);
            let mid = (lo + hi) / 2;
            let (send, keep) = if i & mask == 0 {
                ((mid, hi), (lo, mid))
            } else {
                ((lo, mid), (mid, hi))
            };
            out.push(Transfer {
                step: k,
                src: group[i],
                dst: group[i ^ mask],
                offset: send.0,
                len: send.1 - send.0,
                reduce: true,
            });
            (lo, hi) = keep;
            h.push(keep);
        }
    }
    for (j, k) in (0..steps).rev().enumerate() {
        let mask = n >> (k + 1);
        for (i, h) in history.iter().enumerate() {
            let (lo, hi) = h[k + 1];
            out.push(Transfer {
                step: steps + j,
                src: group[i],
                dst: group[i ^ mask],
                offset: lo,
                len: hi - lo,
                reduce: false,
            });
        }
    }
    out.retain(|t| t.len > 0);
    out
}

/// Builds the schedule for `algo`.
pub fn schedule(algo: Algo, group: &[usize], elems: usize) -> Vec<Transfer> {
    match algo {
        Algo::Ring => ring_allreduce(group, elems),
        Algo::HalvingDoubling => rhd_allreduce(group, elems),
    }
}

/// Number of steps in a schedule.
pub fn step_count(sched: &[Transfer]) -> usize {
    sched.iter().map(|t| t.step + 1).max().unwrap_or(0)
}

/// Link cost model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinkProfile {
    pub name: &'static str,
    /// Per-message latency in microseconds.
    pub alpha_us: f64,
    pub intra_node_gbps: f64,
    pub inter_node_gbps: f64,
    pub ranks_per_node: usize,
}

impl LinkProfile {
    pub const IB_HDR: Self = Self {
        name: "InfiniBand HDR 200 Gb/s",
        alpha_us: 1.3,
        intra_node_gbps: 2400.0,
        inter_node_gbps: 200.0,
        ranks_per_node: 8,
    };
    pub const IB_NDR: Self = Self {
        name: "InfiniBand NDR 400 Gb/s",
        alpha_us: 1.0,
        intra_node_gbps: 3600.0,
        inter_node_gbps: 400.0,
        ranks_per_node: 8,
    };
    pub const ROCE_100G: Self = Self {
        name: "RoCEv2 100 GbE",
        alpha_us: 2.5,
        intra_node_gbps: 2400.0,
        inter_node_gbps: 100.0,
        ranks_per_node: 8,
    };
    pub const ROCE_400G: Self = Self {
        name: "RoCEv2 400 GbE",
        alpha_us: 1.8,
        intra_node_gbps: 3600.0,
        inter_node_gbps: 400.0,
        ranks_per_node: 8,
    };

    pub fn by_name(name: &str) -> Option<Self> {
        match name {
            "ib-hdr" | "hdr" => Some(Self::IB_HDR),
            "ib-ndr" | "ndr" | "ib" => Some(Self::IB_NDR),
            "roce-100g" | "roce100" => Some(Self::ROCE_100G),
            "roce-400g" | "roce400" | "roce" => Some(Self::ROCE_400G),
            _ => None,
        }
    }

    fn gbps(&self, a: usize, b: usize) -> f64 {
        let rpn = self.ranks_per_node.max(1);
        if a / rpn == b / rpn {
            self.intra_node_gbps
        } else {
            self.inter_node_gbps
        }
    }
}

/// α-β completion time of a schedule in microseconds: each step costs the slowest transfer in
/// it (`α + bytes / bandwidth`), steps are sequential.
pub fn estimate_us(sched: &[Transfer], elem_bytes: f64, link: &LinkProfile) -> f64 {
    let steps = step_count(sched);
    let mut per_step = vec![0.0f64; steps];
    for t in sched {
        let bytes = t.len as f64 * elem_bytes;
        let us = link.alpha_us + bytes * 8.0 / (link.gbps(t.src, t.dst) * 1e3);
        per_step[t.step] = per_step[t.step].max(us);
    }
    per_step.iter().sum()
}

/// Picks the cheaper algorithm for one group under `link`.
pub fn choose_algo(
    group: &[usize],
    elems: usize,
    elem_bytes: f64,
    link: &LinkProfile,
) -> (Algo, f64) {
    let ring = estimate_us(&ring_allreduce(group, elems), elem_bytes, link);
    if group.len().is_power_of_two() {
        let rhd = estimate_us(&rhd_allreduce(group, elems), elem_bytes, link);
        if rhd < ring {
            return (Algo::HalvingDoubling, rhd);
        }
    }
    (Algo::Ring, ring)
}

/// A gradient bucket that becomes ready `ready_at_us` into the backward pass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bucket {
    pub name_index: usize,
    pub elems: usize,
    pub ready_at_us: f64,
}

/// Scheduled all-reduce of one bucket.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BucketSlot {
    pub name_index: usize,
    pub algo: Algo,
    pub start_us: f64,
    pub end_us: f64,
}

/// Result of overlapping bucketed all-reduces with backward compute.
#[derive(Debug, Clone, PartialEq)]
pub struct OverlapReport {
    pub slots: Vec<BucketSlot>,
    pub compute_end_us: f64,
    pub comm_end_us: f64,
    /// Communication time not hidden behind compute.
    pub exposed_us: f64,
    /// Communication time if every bucket ran after compute finished.
    pub serial_comm_us: f64,
}

/// Launches each bucket's all-reduce as soon as it is ready and the communication stream is
/// free (in readiness order), the way DDP/FSDP overlap gradient reduction with backward.
pub fn overlap_buckets(
    buckets: &[Bucket],
    group: &[usize],
    elem_bytes: f64,
    link: &LinkProfile,
    compute_end_us: f64,
) -> OverlapReport {
    let mut order: Vec<&Bucket> = buckets.iter().collect();
    order.sort_by(|a, b| a.ready_at_us.total_cmp(&b.ready_at_us));
    let mut stream_free = 0.0f64;
    let mut serial = 0.0f64;
    let mut slots = Vec::with_capacity(order.len());
    for b in order {
        let (algo, cost) = choose_algo(group, b.elems, elem_bytes, link);
        let start = stream_free.max(b.ready_at_us);
        let end = start + cost;
        stream_free = end;
        serial += cost;
        slots.push(BucketSlot {
            name_index: b.name_index,
            algo,
            start_us: start,
            end_us: end,
        });
    }
    OverlapReport {
        slots,
        compute_end_us,
        comm_end_us: stream_free,
        exposed_us: (stream_free - compute_end_us).max(0.0),
        serial_comm_us: serial,
    }
}

/// Outcome of executing a collective on a [`Cluster`].
#[derive(Debug, Clone)]
pub struct CollectiveRun {
    pub buffers: Vec<Vec<f32>>,
    pub elapsed: Duration,
    pub packets: u64,
    pub retransmits: u64,
    pub wire_bytes: u64,
}

/// A set of RDMA nodes with a full mesh of connected queue pairs.
pub struct Cluster {
    nodes: Vec<Option<RdmaNode>>,
    /// `qpn[i][j]`: queue pair on node `i` that reaches node `j`.
    qpn: Vec<Vec<u32>>,
}

impl Cluster {
    /// Builds an in-process cluster of `n` ranks on a loopback fabric.
    pub fn loopback(n: usize, cfg: RdmaConfig, loss: f64, seed: u64) -> Self {
        let ports = LoopbackFabric::build(n, loss, seed)
            .into_iter()
            .map(|p| Box::new(p) as Box<dyn FabricPort>)
            .collect();
        Self::from_ports(ports, cfg)
    }

    /// Builds a cluster over arbitrary fabric ports (one per rank, `ports[i].node_id() == i`).
    pub fn from_ports(ports: Vec<Box<dyn FabricPort>>, cfg: RdmaConfig) -> Self {
        let n = ports.len();
        let mut nodes: Vec<RdmaNode> = ports.into_iter().map(|p| RdmaNode::new(p, cfg)).collect();
        let mut qpn = vec![vec![0u32; n]; n];
        for (i, node) in nodes.iter_mut().enumerate() {
            for (j, q) in qpn[i].iter_mut().enumerate() {
                if i != j {
                    *q = node.create_qp(j);
                }
            }
        }
        for (i, node) in nodes.iter_mut().enumerate() {
            for j in 0..n {
                if i != j {
                    // Deterministic, distinct starting PSNs per direction.
                    let psn = |a: usize, b: usize| ((a * 7919 + b * 104_729) & 0xFF_FFFF) as u32;
                    node.connect(qpn[i][j], qpn[j][i], psn(i, j), psn(j, i))
                        .expect("fresh queue pair connects");
                }
            }
        }
        Self {
            nodes: nodes.into_iter().map(Some).collect(),
            qpn,
        }
    }

    pub fn ranks(&self) -> usize {
        self.nodes.len()
    }

    /// Runs one all-reduce per group concurrently (groups must be disjoint). `inputs[r]` is rank
    /// `r`'s buffer; ranks outside every group keep their input unchanged.
    pub fn all_reduce(
        &mut self,
        groups: &[Vec<usize>],
        algo: Algo,
        inputs: Vec<Vec<f32>>,
        timeout: Duration,
    ) -> Result<CollectiveRun, String> {
        let n = self.nodes.len();
        if inputs.len() != n {
            return Err(format!("expected {n} input buffers, got {}", inputs.len()));
        }
        let elems = inputs.first().map(Vec::len).unwrap_or(0);
        if inputs.iter().any(|b| b.len() != elems) {
            return Err("all ranks must contribute equally sized buffers".to_string());
        }
        let mut seen = BTreeSet::new();
        let mut per_rank: Vec<Vec<Transfer>> = vec![Vec::new(); n];
        let mut steps_of = vec![0usize; n];
        for g in groups {
            for &r in g {
                if r >= n || !seen.insert(r) {
                    return Err(format!("rank {r} is out of range or in two groups"));
                }
            }
            let sched = schedule(algo, g, elems);
            if sched.is_empty() && g.len() > 1 && elems > 0 {
                return Err(format!("{} needs a power-of-two group", algo.name()));
            }
            let steps = step_count(&sched);
            for t in &sched {
                per_rank[t.src].push(*t);
                if t.src != t.dst {
                    per_rank[t.dst].push(*t);
                }
            }
            for &r in g {
                steps_of[r] = steps;
            }
        }

        // Staging layout: one region per step, sized to that step's largest transfer.
        let max_steps = steps_of.iter().copied().max().unwrap_or(0);
        let mut step_len = vec![0usize; max_steps];
        for list in &per_rank {
            for t in list {
                step_len[t.step] = step_len[t.step].max(t.len);
            }
        }
        let mut step_off = vec![0usize; max_steps + 1];
        for s in 0..max_steps {
            step_off[s + 1] = step_off[s] + step_len[s];
        }
        let stage_elems = step_off[max_steps].max(1);

        // Register memory on every node before the ranks start (out-of-band key exchange).
        let mut data_keys = Vec::with_capacity(n);
        let mut stage_keys = Vec::with_capacity(n);
        for (r, slot) in self.nodes.iter_mut().enumerate() {
            let node = slot.as_mut().ok_or("cluster node missing")?;
            let d = node.reg_mr(elems * 4, Access::LOCAL);
            let s = node.reg_mr(stage_elems * 4, Access::REMOTE_WRITE);
            for (k, x) in inputs[r].iter().enumerate() {
                node.mr_mut(d.id)[k * 4..k * 4 + 4].copy_from_slice(&x.to_le_bytes());
            }
            data_keys.push(d);
            stage_keys.push(s);
        }

        let done = Arc::new(AtomicUsize::new(0));
        let failed = Arc::new(AtomicUsize::new(0));
        let start = Instant::now();
        let stage_keys = Arc::new(stage_keys);
        let step_off = Arc::new(step_off);
        let mut handles = Vec::with_capacity(n);
        for (r, list) in per_rank.into_iter().enumerate() {
            let mut node = self.nodes[r].take().ok_or("cluster node missing")?;
            let qpn = self.qpn[r].clone();
            let data = data_keys[r];
            let stages = Arc::clone(&stage_keys);
            let offs = Arc::clone(&step_off);
            let done = Arc::clone(&done);
            let failed = Arc::clone(&failed);
            let steps = steps_of[r];
            handles.push(std::thread::spawn(move || {
                let res = run_rank(
                    &mut node, r, &qpn, data, &stages, &offs, &list, steps, start, timeout,
                );
                if res.is_err() {
                    failed.fetch_add(1, Ordering::SeqCst);
                }
                done.fetch_add(1, Ordering::SeqCst);
                // Keep acknowledging peers until every rank has finished.
                while done.load(Ordering::SeqCst) < n && start.elapsed() < timeout {
                    let _ = node.progress(Duration::from_micros(200));
                }
                (node, res)
            }));
        }
        let mut errors = Vec::new();
        let mut buffers = vec![Vec::new(); n];
        let (mut packets, mut retransmits, mut wire_bytes) = (0, 0, 0);
        for (r, h) in handles.into_iter().enumerate() {
            let (node, res) = h.join().map_err(|_| format!("rank {r} panicked"))?;
            if let Err(e) = res {
                errors.push(format!("rank {r}: {e}"));
            }
            let st = node.stats();
            packets += st.tx_packets;
            retransmits += st.retransmits;
            wire_bytes += st.tx_bytes;
            let bytes = node.mr(data_keys[r].id);
            buffers[r] = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            self.nodes[r] = Some(node);
        }
        if !errors.is_empty() {
            return Err(errors.join("; "));
        }
        Ok(CollectiveRun {
            buffers,
            elapsed: start.elapsed(),
            packets,
            retransmits,
            wire_bytes,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn run_rank(
    node: &mut RdmaNode,
    me: usize,
    qpn: &[u32],
    data: MrKey,
    stages: &[MrKey],
    step_off: &[usize],
    list: &[Transfer],
    steps: usize,
    start: Instant,
    timeout: Duration,
) -> Result<(), String> {
    let my_stage = stages[me];
    // One receive WQE per incoming write-with-immediate.
    for t in list.iter().filter(|t| t.dst == me) {
        node.post_recv(
            qpn[t.src],
            my_stage,
            0,
            0,
            (t.step as u64) << 32 | t.src as u64,
        )
        .map_err(|e| e.to_string())?;
    }
    let mut arrived: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut sends_done = 0usize;
    let mut tmp = Vec::new();
    for s in 0..steps {
        for t in list.iter().filter(|t| t.step == s && t.src == me) {
            let remote = stages[t.dst];
            node.post_write(
                qpn[t.dst],
                data,
                t.offset * 4,
                t.len * 4,
                remote.va + step_off[s] as u64 * 4,
                remote.rkey,
                Some(s as u32),
                s as u64,
            )
            .map_err(|e| e.to_string())?;
        }
        for t in list.iter().filter(|t| t.step == s && t.dst == me) {
            while !arrived.contains(&(t.src, s)) {
                if start.elapsed() > timeout {
                    return Err(format!(
                        "timed out waiting for step {s} from rank {}",
                        t.src
                    ));
                }
                node.progress(Duration::from_micros(200))
                    .map_err(|e| e.to_string())?;
                while let Some(c) = node.poll_cq() {
                    if c.status != WcStatus::Success {
                        return Err(format!("work completion failed: {:?}", c.status));
                    }
                    match c.opcode {
                        CqOpcode::RecvRdmaWithImm => {
                            arrived.insert((c.src_node, c.imm.unwrap_or(u32::MAX) as usize));
                        }
                        _ => sends_done += 1,
                    }
                }
            }
            // Reduce (or copy) the staged chunk into the local buffer.
            let base = step_off[s] * 4;
            tmp.clear();
            tmp.extend_from_slice(&node.mr(my_stage.id)[base..base + t.len * 4]);
            let buf = node.mr_mut(data.id);
            for (k, c) in tmp.as_chunks::<4>().0.iter().enumerate() {
                let incoming = f32::from_le_bytes(*c);
                let o = (t.offset + k) * 4;
                let v = if t.reduce {
                    f32::from_le_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]]) + incoming
                } else {
                    incoming
                };
                buf[o..o + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
    }
    // Drain: every write this rank issued must be acknowledged before it may leave.
    let expected_sends = list.iter().filter(|t| t.src == me).count();
    while sends_done < expected_sends || node.outstanding() > 0 {
        if start.elapsed() > timeout {
            return Err("timed out draining acknowledgements".to_string());
        }
        node.progress(Duration::from_micros(200))
            .map_err(|e| e.to_string())?;
        while let Some(c) = node.poll_cq() {
            if c.status != WcStatus::Success {
                return Err(format!("work completion failed: {:?}", c.status));
            }
            if c.opcode != CqOpcode::RecvRdmaWithImm {
                sends_done += 1;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Simulates a schedule with plain arrays (no network) to validate its algebra.
    fn simulate(sched: &[Transfer], inputs: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let mut bufs = inputs.to_vec();
        for s in 0..step_count(sched) {
            let snapshot = bufs.clone();
            for t in sched.iter().filter(|t| t.step == s) {
                for k in t.offset..t.offset + t.len {
                    let v = snapshot[t.src][k];
                    bufs[t.dst][k] = if t.reduce { bufs[t.dst][k] + v } else { v };
                }
            }
        }
        bufs
    }

    fn check_algebra(algo: Algo, n: usize, elems: usize) {
        let group: Vec<usize> = (0..n).collect();
        let inputs: Vec<Vec<f64>> = (0..n)
            .map(|r| (0..elems).map(|k| (r * 1000 + k) as f64).collect())
            .collect();
        let want: Vec<f64> = (0..elems)
            .map(|k| (0..n).map(|r| inputs[r][k]).sum())
            .collect();
        let out = simulate(&schedule(algo, &group, elems), &inputs);
        for (r, b) in out.iter().enumerate() {
            assert_eq!(b, &want, "{algo:?} n={n} elems={elems} rank {r}");
        }
    }

    #[test]
    fn schedules_compute_exact_sums() {
        for n in [2, 3, 4, 5, 8] {
            for elems in [1, 7, 64, 100] {
                check_algebra(Algo::Ring, n, elems);
            }
        }
        for n in [2, 4, 8, 16] {
            for elems in [1, 5, 64, 1000] {
                check_algebra(Algo::HalvingDoubling, n, elems);
            }
        }
    }

    #[test]
    fn mesh_groups_partition_ranks() {
        let m = Mesh { tp: 4, dp: 8 };
        assert_eq!(m.tp_groups()[1], vec![4, 5, 6, 7]);
        assert_eq!(m.dp_groups()[2], vec![2, 6, 10, 14, 18, 22, 26, 30]);
        assert_eq!(m.coords(13), (3, 1));
    }

    #[test]
    fn cost_model_prefers_rhd_for_latency_bound_and_reports_overlap() {
        let g: Vec<usize> = (0..64).step_by(8).collect();
        let (small, _) = choose_algo(&g, 256, 2.0, &LinkProfile::IB_NDR);
        assert_eq!(small, Algo::HalvingDoubling);
        let ring = estimate_us(&ring_allreduce(&g, 1 << 26), 2.0, &LinkProfile::ROCE_100G);
        // Bandwidth term of ring all-reduce: 2 (n-1)/n * bytes / bw.
        let ideal = 2.0 * 7.0 / 8.0 * (1u64 << 27) as f64 * 8.0 / 100e3;
        assert!((ring - ideal).abs() / ideal < 0.01, "{ring} vs {ideal}");

        let buckets: Vec<Bucket> = (0..4)
            .map(|i| Bucket {
                name_index: i,
                elems: 1 << 20,
                ready_at_us: 100.0 * (i + 1) as f64,
            })
            .collect();
        let rep = overlap_buckets(&buckets, &g, 2.0, &LinkProfile::IB_NDR, 400.0);
        assert!(rep.exposed_us < rep.serial_comm_us);
        assert!(rep.slots.windows(2).all(|w| w[1].start_us >= w[0].end_us));
    }

    #[test]
    fn rdma_all_reduce_over_a_2d_mesh_is_bit_identical_across_ranks() {
        let mesh = Mesh { tp: 4, dp: 2 };
        let n = mesh.ranks();
        let elems = 1000;
        let inputs: Vec<Vec<f32>> = (0..n)
            .map(|r| {
                (0..elems)
                    .map(|k| ((r * 31 + k * 7) % 97) as f32 * 0.25)
                    .collect()
            })
            .collect();
        let cfg = RdmaConfig {
            mtu: 512,
            ..Default::default()
        };
        let mut cluster = Cluster::loopback(n, cfg, 0.02, 7);
        // Phase 1: tensor-parallel groups (ring). Phase 2: data-parallel groups (RHD).
        let run1 = cluster
            .all_reduce(
                &mesh.tp_groups(),
                Algo::Ring,
                inputs.clone(),
                Duration::from_secs(30),
            )
            .unwrap();
        for g in mesh.tp_groups() {
            for k in 0..elems {
                let want: f32 = g.iter().map(|&r| inputs[r][k]).sum();
                for &r in &g {
                    assert!((run1.buffers[r][k] - want).abs() < 1e-3);
                    assert_eq!(
                        run1.buffers[r][k].to_bits(),
                        run1.buffers[g[0]][k].to_bits()
                    );
                }
            }
        }
        let run2 = cluster
            .all_reduce(
                &mesh.dp_groups(),
                Algo::HalvingDoubling,
                run1.buffers.clone(),
                Duration::from_secs(30),
            )
            .unwrap();
        let total: Vec<f32> = (0..elems)
            .map(|k| (0..n).map(|r| inputs[r][k]).sum())
            .collect();
        for r in 0..n {
            for k in 0..elems {
                assert!(
                    (run2.buffers[r][k] - total[k]).abs() < 1e-2,
                    "rank {r} elem {k}"
                );
                assert_eq!(run2.buffers[r][k].to_bits(), run2.buffers[0][k].to_bits());
            }
        }
        assert!(
            run1.retransmits + run2.retransmits > 0,
            "2% loss should force recovery"
        );
    }

    #[test]
    fn rdma_all_reduce_over_real_udp_sockets() {
        use super::super::fabric::UdpPort;
        let n = 4;
        let wildcard: Vec<std::net::SocketAddr> = vec!["127.0.0.1:0".parse().unwrap(); n];
        let mut ports = Vec::new();
        for r in 0..n {
            match UdpPort::bind(r, wildcard.clone()) {
                Ok(p) => ports.push(p),
                Err(e) => {
                    eprintln!("skipping UDP fabric test: cannot bind loopback socket ({e})");
                    return;
                }
            }
        }
        let addrs: Vec<_> = ports.iter().map(UdpPort::local_addr).collect();
        for p in &mut ports {
            p.set_peers(addrs.clone());
        }
        if let Err(e) = ports[0].send(1, b"probe") {
            eprintln!("skipping UDP fabric test: loopback sends are not permitted here ({e})");
            return;
        }
        let _ = ports[1].recv(Duration::from_millis(100));
        let ports = ports
            .into_iter()
            .map(|p| Box::new(p) as Box<dyn FabricPort>)
            .collect();
        let mut cluster = Cluster::from_ports(ports, RdmaConfig::default());
        let elems = 4096;
        let inputs: Vec<Vec<f32>> = (0..n).map(|r| vec![r as f32 + 1.0; elems]).collect();
        let run = cluster
            .all_reduce(
                &[(0..n).collect()],
                Algo::HalvingDoubling,
                inputs,
                Duration::from_secs(30),
            )
            .unwrap();
        assert!(run.buffers.iter().all(|b| b.iter().all(|&x| x == 10.0)));
    }
}
