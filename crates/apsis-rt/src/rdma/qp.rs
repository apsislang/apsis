//! Reliable-connected queue pairs: the verbs-level engine of a software RDMA NIC.
//!
//! [`RdmaNode`] owns registered memory regions, queue pairs and a completion queue, and talks to
//! peers through a [`FabricPort`]. It implements the RC transport the way an HCA does:
//!
//! * `RESET → INIT → RTR → RTS` queue-pair states with 24-bit PSN sequencing.
//! * RDMA WRITE (with and without immediate data) and SEND, segmented at the path MTU into
//!   FIRST / MIDDLE / LAST / ONLY packets with RETH on the first packet.
//! * Remote key and bounds checks against registered regions (`NAK remote access error`).
//! * Cumulative ACKs, duplicate detection, `NAK PSN sequence error` on gaps, receiver-not-ready
//!   NAKs when no receive WQE is posted, and go-back-N retransmission on timeout.
//!
//! The responder writes incoming payload straight into the registered region at the RETH
//! virtual address. The requester never touches remote memory.

use super::fabric::FabricPort;
use super::wire::{
    decode_rocev2, encode_rocev2, opcode, psn_diff, syndrome, Aeth, Bth, Headers, Reth,
};
use std::collections::VecDeque;
use std::io;
use std::time::{Duration, Instant};

const FIRST_QPN: u32 = 0x11;

/// Transport tunables.
#[derive(Debug, Clone, Copy)]
pub struct RdmaConfig {
    /// Path MTU in bytes (256, 512, 1024, 2048 or 4096).
    pub mtu: usize,
    pub retransmit_timeout: Duration,
    pub max_retries: u32,
    /// Request an ACK at least every this many packets.
    pub ack_every: u32,
}

impl Default for RdmaConfig {
    fn default() -> Self {
        Self {
            mtu: 1024,
            retransmit_timeout: Duration::from_millis(4),
            max_retries: 200,
            ack_every: 16,
        }
    }
}

/// Remote access rights of a memory region.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Access {
    pub remote_write: bool,
    pub remote_read: bool,
}

impl Access {
    pub const LOCAL: Self = Self {
        remote_write: false,
        remote_read: false,
    };
    pub const REMOTE_WRITE: Self = Self {
        remote_write: true,
        remote_read: false,
    };
}

/// Handle to a registered memory region.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MrKey {
    pub id: usize,
    pub va: u64,
    pub rkey: u32,
    pub len: usize,
}

struct Mr {
    va: u64,
    rkey: u32,
    access: Access,
    buf: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QpState {
    Reset,
    Init,
    Rtr,
    Rts,
    Error,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CqOpcode {
    Send,
    RdmaWrite,
    Recv,
    RecvRdmaWithImm,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WcStatus {
    Success,
    LocalLengthError,
    RemoteAccessError,
    RemoteInvalidRequest,
    RetryExceeded,
    Flushed,
}

/// Work completion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Completion {
    pub wr_id: u64,
    pub qpn: u32,
    pub opcode: CqOpcode,
    pub status: WcStatus,
    pub byte_len: u32,
    pub imm: Option<u32>,
    pub src_node: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RdmaError {
    NoSuchQp(u32),
    NoSuchMr(usize),
    BadState(QpState),
    OutOfBounds,
    Wire(String),
    Io(String),
}

impl std::fmt::Display for RdmaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoSuchQp(q) => write!(f, "no queue pair {q:#x}"),
            Self::NoSuchMr(m) => write!(f, "no memory region {m}"),
            Self::BadState(s) => write!(f, "queue pair is in state {s:?}"),
            Self::OutOfBounds => write!(f, "local SGE outside its memory region"),
            Self::Wire(e) => write!(f, "wire: {e}"),
            Self::Io(e) => write!(f, "fabric: {e}"),
        }
    }
}

impl std::error::Error for RdmaError {}

/// Per-node transport counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NodeStats {
    pub tx_packets: u64,
    pub rx_packets: u64,
    pub tx_bytes: u64,
    pub rx_bytes: u64,
    pub retransmits: u64,
    pub acks_sent: u64,
    pub naks_sent: u64,
    pub naks_received: u64,
    pub rnr_naks_sent: u64,
    pub duplicates: u64,
    pub icrc_errors: u64,
    pub fabric_drops: u64,
}

struct Outstanding {
    psn: u32,
    frame: Vec<u8>,
    wr_id: u64,
    last: bool,
    kind: CqOpcode,
    bytes: u32,
}

#[derive(Clone, Copy)]
struct RecvWr {
    wr_id: u64,
    mr: usize,
    offset: usize,
    len: usize,
}

struct InboundWrite {
    va: u64,
    rkey: u32,
    remaining: u64,
    total: u32,
}

struct InboundSend {
    wr: RecvWr,
    written: usize,
}

struct Qp {
    qpn: u32,
    state: QpState,
    remote_node: usize,
    remote_qpn: u32,
    sq_psn: u32,
    unacked: VecDeque<Outstanding>,
    last_tx: Instant,
    retries: u32,
    epsn: u32,
    msn: u32,
    rq: VecDeque<RecvWr>,
    in_write: Option<InboundWrite>,
    in_send: Option<InboundSend>,
    nak_outstanding: bool,
    since_ack: u32,
}

/// A software RDMA NIC.
pub struct RdmaNode {
    id: usize,
    port: Box<dyn FabricPort>,
    cfg: RdmaConfig,
    mrs: Vec<Mr>,
    qps: Vec<Qp>,
    cq: VecDeque<Completion>,
    stats: NodeStats,
    scratch: Vec<u8>,
}

impl RdmaNode {
    pub fn new(port: Box<dyn FabricPort>, cfg: RdmaConfig) -> Self {
        Self {
            id: port.node_id(),
            port,
            cfg,
            mrs: Vec::new(),
            qps: Vec::new(),
            cq: VecDeque::new(),
            stats: NodeStats::default(),
            scratch: Vec::with_capacity(cfg.mtu + 64),
        }
    }

    pub fn id(&self) -> usize {
        self.id
    }

    pub fn stats(&self) -> NodeStats {
        let mut s = self.stats;
        s.fabric_drops = self.port.dropped();
        s
    }

    /// Registers a zeroed memory region.
    pub fn reg_mr(&mut self, len: usize, access: Access) -> MrKey {
        let id = self.mrs.len();
        let va = (id as u64 + 1) << 36 | (self.id as u64 & 0xFFF) << 24;
        let rkey = ((self.id as u32) << 16 ^ (id as u32).wrapping_mul(0x9E37) ^ 0x5A00_0000) | 1;
        self.mrs.push(Mr {
            va,
            rkey,
            access,
            buf: vec![0u8; len],
        });
        MrKey { id, va, rkey, len }
    }

    pub fn mr(&self, id: usize) -> &[u8] {
        &self.mrs[id].buf
    }

    pub fn mr_mut(&mut self, id: usize) -> &mut [u8] {
        &mut self.mrs[id].buf
    }

    /// Creates a queue pair in `INIT` destined for `remote_node`.
    pub fn create_qp(&mut self, remote_node: usize) -> u32 {
        let qpn = FIRST_QPN + self.qps.len() as u32;
        self.qps.push(Qp {
            qpn,
            state: QpState::Init,
            remote_node,
            remote_qpn: 0,
            sq_psn: 0,
            unacked: VecDeque::new(),
            last_tx: Instant::now(),
            retries: 0,
            epsn: 0,
            msn: 0,
            rq: VecDeque::new(),
            in_write: None,
            in_send: None,
            nak_outstanding: false,
            since_ack: 0,
        });
        qpn
    }

    /// Moves a queue pair through `RTR` to `RTS`.
    pub fn connect(
        &mut self,
        qpn: u32,
        remote_qpn: u32,
        sq_psn: u32,
        rq_psn: u32,
    ) -> Result<(), RdmaError> {
        let qp = self.qp_mut(qpn)?;
        if qp.state != QpState::Init {
            return Err(RdmaError::BadState(qp.state));
        }
        qp.remote_qpn = remote_qpn;
        qp.epsn = rq_psn & 0xFF_FFFF;
        qp.state = QpState::Rtr;
        qp.sq_psn = sq_psn & 0xFF_FFFF;
        qp.state = QpState::Rts;
        Ok(())
    }

    pub fn qp_state(&self, qpn: u32) -> Option<QpState> {
        self.qps
            .get((qpn.wrapping_sub(FIRST_QPN)) as usize)
            .map(|q| q.state)
    }

    fn qp_mut(&mut self, qpn: u32) -> Result<&mut Qp, RdmaError> {
        self.qps
            .get_mut(qpn.wrapping_sub(FIRST_QPN) as usize)
            .ok_or(RdmaError::NoSuchQp(qpn))
    }

    /// Packets awaiting acknowledgement across all queue pairs.
    pub fn outstanding(&self) -> usize {
        self.qps.iter().map(|q| q.unacked.len()).sum()
    }

    pub fn poll_cq(&mut self) -> Option<Completion> {
        self.cq.pop_front()
    }

    /// Posts a receive WQE (consumed by SEND or RDMA WRITE with immediate).
    pub fn post_recv(
        &mut self,
        qpn: u32,
        mr: MrKey,
        offset: usize,
        len: usize,
        wr_id: u64,
    ) -> Result<(), RdmaError> {
        if offset + len
            > self
                .mrs
                .get(mr.id)
                .ok_or(RdmaError::NoSuchMr(mr.id))?
                .buf
                .len()
        {
            return Err(RdmaError::OutOfBounds);
        }
        self.qp_mut(qpn)?.rq.push_back(RecvWr {
            wr_id,
            mr: mr.id,
            offset,
            len,
        });
        Ok(())
    }

    /// Posts an RDMA WRITE of `local[offset..offset+len]` to `remote_va` under `rkey`.
    #[allow(clippy::too_many_arguments)]
    pub fn post_write(
        &mut self,
        qpn: u32,
        local: MrKey,
        offset: usize,
        len: usize,
        remote_va: u64,
        rkey: u32,
        imm: Option<u32>,
        wr_id: u64,
    ) -> Result<(), RdmaError> {
        self.post(qpn, local, offset, len, Some((remote_va, rkey)), imm, wr_id)
    }

    /// Posts a SEND of `local[offset..offset+len]`.
    pub fn post_send(
        &mut self,
        qpn: u32,
        local: MrKey,
        offset: usize,
        len: usize,
        imm: Option<u32>,
        wr_id: u64,
    ) -> Result<(), RdmaError> {
        self.post(qpn, local, offset, len, None, imm, wr_id)
    }

    #[allow(clippy::too_many_arguments)]
    fn post(
        &mut self,
        qpn: u32,
        local: MrKey,
        offset: usize,
        len: usize,
        remote: Option<(u64, u32)>,
        imm: Option<u32>,
        wr_id: u64,
    ) -> Result<(), RdmaError> {
        let mtu = self.cfg.mtu;
        let ack_every = self.cfg.ack_every.max(1);
        let mr_len = self
            .mrs
            .get(local.id)
            .ok_or(RdmaError::NoSuchMr(local.id))?
            .buf
            .len();
        if offset + len > mr_len {
            return Err(RdmaError::OutOfBounds);
        }
        let qi = qpn.wrapping_sub(FIRST_QPN) as usize;
        let state = self.qps.get(qi).ok_or(RdmaError::NoSuchQp(qpn))?.state;
        if state != QpState::Rts {
            return Err(RdmaError::BadState(state));
        }
        let (remote_node, remote_qpn) = (self.qps[qi].remote_node, self.qps[qi].remote_qpn);
        let ctx = self.port.icrc_ctx(self.id, remote_node);
        let n = len.div_ceil(mtu).max(1);
        let kind = if remote.is_some() {
            CqOpcode::RdmaWrite
        } else {
            CqOpcode::Send
        };
        for i in 0..n {
            let op = match (remote.is_some(), n == 1, i == 0, i == n - 1, imm.is_some()) {
                (true, true, _, _, false) => opcode::WRITE_ONLY,
                (true, true, _, _, true) => opcode::WRITE_ONLY_IMM,
                (true, false, true, _, _) => opcode::WRITE_FIRST,
                (true, false, _, true, false) => opcode::WRITE_LAST,
                (true, false, _, true, true) => opcode::WRITE_LAST_IMM,
                (true, false, _, _, _) => opcode::WRITE_MIDDLE,
                (false, true, _, _, false) => opcode::SEND_ONLY,
                (false, true, _, _, true) => opcode::SEND_ONLY_IMM,
                (false, false, true, _, _) => opcode::SEND_FIRST,
                (false, false, _, true, false) => opcode::SEND_LAST,
                (false, false, _, true, true) => opcode::SEND_LAST_IMM,
                (false, false, _, _, _) => opcode::SEND_MIDDLE,
            };
            let qp = &mut self.qps[qi];
            let psn = qp.sq_psn;
            qp.sq_psn = (qp.sq_psn + 1) & 0xFF_FFFF;
            qp.since_ack += 1;
            let last = i == n - 1;
            let mut bth = Bth::new(op, remote_qpn, psn);
            bth.ack_req = last || qp.since_ack >= ack_every;
            bth.solicited = last && imm.is_some();
            if bth.ack_req {
                qp.since_ack = 0;
            }
            let h = Headers {
                bth,
                reth: if opcode::has_reth(op) {
                    remote.map(|(va, rkey)| Reth {
                        va,
                        rkey,
                        dma_len: len as u32,
                    })
                } else {
                    None
                },
                aeth: None,
                imm: if opcode::has_imm(op) { imm } else { None },
            };
            let lo = offset + i * mtu;
            let hi = (lo + mtu).min(offset + len);
            let mut frame = Vec::with_capacity(hi - lo + 48);
            encode_rocev2(&ctx, &h, &self.mrs[local.id].buf[lo..hi], &mut frame)
                .map_err(|e| RdmaError::Wire(e.to_string()))?;
            self.stats.tx_packets += 1;
            self.stats.tx_bytes += frame.len() as u64;
            self.port
                .send(remote_node, &frame)
                .map_err(|e| RdmaError::Io(e.to_string()))?;
            let qp = &mut self.qps[qi];
            if qp.unacked.is_empty() {
                qp.last_tx = Instant::now();
            }
            qp.unacked.push_back(Outstanding {
                psn,
                frame,
                wr_id,
                last,
                kind,
                bytes: len as u32,
            });
        }
        Ok(())
    }

    /// Drives the transport: receives frames (waiting up to `timeout` for the first), executes
    /// requests, processes ACK/NAKs, and fires retransmission timers. Returns frames handled.
    pub fn progress(&mut self, timeout: Duration) -> io::Result<usize> {
        let mut handled = 0;
        let mut wait = timeout;
        while let Some((src, frame)) = self.port.recv(wait)? {
            wait = Duration::ZERO;
            self.handle_frame(src, &frame);
            handled += 1;
            if handled >= 256 {
                break;
            }
        }
        self.check_timers();
        Ok(handled)
    }

    fn check_timers(&mut self) {
        let rto = self.cfg.retransmit_timeout;
        let max = self.cfg.max_retries;
        for qi in 0..self.qps.len() {
            let qp = &self.qps[qi];
            if qp.unacked.is_empty() || qp.last_tx.elapsed() < rto {
                continue;
            }
            if qp.retries >= max {
                self.flush_qp(qi, WcStatus::RetryExceeded);
                continue;
            }
            self.retransmit_from(qi, None);
            self.qps[qi].retries += 1;
        }
    }

    fn retransmit_from(&mut self, qi: usize, from_psn: Option<u32>) {
        let node = self.qps[qi].remote_node;
        let mut sent = 0u64;
        let mut bytes = 0u64;
        for o in &self.qps[qi].unacked {
            if from_psn.is_some_and(|p| psn_diff(o.psn, p) < 0) {
                continue;
            }
            let _ = self.port.send(node, &o.frame);
            sent += 1;
            bytes += o.frame.len() as u64;
        }
        self.qps[qi].last_tx = Instant::now();
        self.stats.retransmits += sent;
        self.stats.tx_packets += sent;
        self.stats.tx_bytes += bytes;
    }

    fn flush_qp(&mut self, qi: usize, first_status: WcStatus) {
        let qp = &mut self.qps[qi];
        qp.state = QpState::Error;
        let mut status = first_status;
        let qpn = qp.qpn;
        let src = qp.remote_node;
        while let Some(o) = qp.unacked.pop_front() {
            if o.last {
                self.cq.push_back(Completion {
                    wr_id: o.wr_id,
                    qpn,
                    opcode: o.kind,
                    status,
                    byte_len: o.bytes,
                    imm: None,
                    src_node: src,
                });
                status = WcStatus::Flushed;
            }
        }
    }

    fn handle_frame(&mut self, src: usize, frame: &[u8]) {
        self.stats.rx_packets += 1;
        self.stats.rx_bytes += frame.len() as u64;
        let ctx = self.port.icrc_ctx(src, self.id);
        let (h, payload) = match decode_rocev2(&ctx, frame) {
            Ok(v) => v,
            Err(_) => {
                self.stats.icrc_errors += 1;
                return;
            }
        };
        let qi = h.bth.dest_qp.wrapping_sub(FIRST_QPN) as usize;
        if qi >= self.qps.len() || self.qps[qi].remote_node != src {
            return; // not for us (a real HCA would drop silently too)
        }
        if h.bth.opcode == opcode::ACK {
            if let Some(a) = h.aeth {
                self.on_ack(qi, h.bth.psn, a);
            }
        } else {
            self.on_request(qi, src, &h, payload);
        }
    }

    fn retire_through(&mut self, qi: usize, psn: u32, inclusive: bool) {
        let qp = &mut self.qps[qi];
        let qpn = qp.qpn;
        let src = qp.remote_node;
        while let Some(front) = qp.unacked.front() {
            let d = psn_diff(front.psn, psn);
            if d > 0 || (!inclusive && d == 0) {
                break;
            }
            let o = qp.unacked.pop_front().expect("front exists");
            if o.last {
                self.cq.push_back(Completion {
                    wr_id: o.wr_id,
                    qpn,
                    opcode: o.kind,
                    status: WcStatus::Success,
                    byte_len: o.bytes,
                    imm: None,
                    src_node: src,
                });
            }
            qp.retries = 0;
            qp.last_tx = Instant::now();
        }
    }

    fn on_ack(&mut self, qi: usize, psn: u32, a: Aeth) {
        match syndrome::kind(a.syndrome) {
            0 => self.retire_through(qi, psn, true),
            1 => {
                // RNR NAK: everything before `psn` is acknowledged; retry after the timeout.
                self.stats.naks_received += 1;
                self.retire_through(qi, psn, false);
                self.qps[qi].last_tx = Instant::now();
            }
            3 => {
                self.stats.naks_received += 1;
                self.retire_through(qi, psn, false);
                match a.syndrome {
                    syndrome::NAK_PSN_SEQ_ERROR => self.retransmit_from(qi, Some(psn)),
                    syndrome::NAK_REMOTE_ACCESS => self.flush_qp(qi, WcStatus::RemoteAccessError),
                    _ => self.flush_qp(qi, WcStatus::RemoteInvalidRequest),
                }
            }
            _ => {}
        }
    }

    fn send_ack(&mut self, qi: usize, psn: u32, syn: u8) {
        let qp = &self.qps[qi];
        let h = Headers {
            bth: Bth::new(opcode::ACK, qp.remote_qpn, psn),
            reth: None,
            aeth: Some(Aeth {
                syndrome: syn,
                msn: qp.msn,
            }),
            imm: None,
        };
        let node = qp.remote_node;
        let ctx = self.port.icrc_ctx(self.id, node);
        let mut buf = std::mem::take(&mut self.scratch);
        if encode_rocev2(&ctx, &h, &[], &mut buf).is_ok() {
            let _ = self.port.send(node, &buf);
            self.stats.tx_packets += 1;
            self.stats.tx_bytes += buf.len() as u64;
        }
        self.scratch = buf;
        if syn == syndrome::ACK {
            self.stats.acks_sent += 1;
        } else if syndrome::kind(syn) == 1 {
            self.stats.rnr_naks_sent += 1;
        } else {
            self.stats.naks_sent += 1;
        }
    }

    fn find_mr_by_rkey(&self, rkey: u32) -> Option<usize> {
        self.mrs.iter().position(|m| m.rkey == rkey)
    }

    fn on_request(&mut self, qi: usize, src: usize, h: &Headers, payload: &[u8]) {
        let psn = h.bth.psn;
        let epsn = self.qps[qi].epsn;
        let d = psn_diff(psn, epsn);
        if d < 0 {
            // Duplicate (our ACK was lost): re-acknowledge the latest executed PSN.
            self.stats.duplicates += 1;
            self.send_ack(qi, (epsn + 0xFF_FFFF) & 0xFF_FFFF, syndrome::ACK);
            return;
        }
        if d > 0 {
            if !self.qps[qi].nak_outstanding {
                self.qps[qi].nak_outstanding = true;
                self.send_ack(qi, epsn, syndrome::NAK_PSN_SEQ_ERROR);
            }
            return;
        }
        if self.qps[qi].state == QpState::Error {
            return;
        }
        let op = h.bth.opcode;
        let result = match op {
            opcode::WRITE_FIRST
            | opcode::WRITE_MIDDLE
            | opcode::WRITE_LAST
            | opcode::WRITE_LAST_IMM
            | opcode::WRITE_ONLY
            | opcode::WRITE_ONLY_IMM => self.exec_write(qi, src, h, payload),
            opcode::SEND_FIRST
            | opcode::SEND_MIDDLE
            | opcode::SEND_LAST
            | opcode::SEND_LAST_IMM
            | opcode::SEND_ONLY
            | opcode::SEND_ONLY_IMM => self.exec_send(qi, src, h, payload),
            _ => Err(syndrome::NAK_INVALID_REQUEST),
        };
        match result {
            Ok(()) => {
                let qp = &mut self.qps[qi];
                qp.epsn = (qp.epsn + 1) & 0xFF_FFFF;
                qp.nak_outstanding = false;
                if h.bth.ack_req {
                    self.send_ack(qi, psn, syndrome::ACK);
                }
            }
            Err(syn) => self.send_ack(qi, psn, syn),
        }
    }

    fn exec_write(&mut self, qi: usize, src: usize, h: &Headers, payload: &[u8]) -> Result<(), u8> {
        let op = h.bth.opcode;
        let first = matches!(
            op,
            opcode::WRITE_FIRST | opcode::WRITE_ONLY | opcode::WRITE_ONLY_IMM
        );
        let last = !matches!(op, opcode::WRITE_FIRST | opcode::WRITE_MIDDLE);
        let consumes_wqe = opcode::has_imm(op);
        // Receiver-not-ready check happens before any side effect of the final packet.
        if consumes_wqe && self.qps[qi].rq.is_empty() {
            return Err(syndrome::RNR_NAK);
        }
        if first {
            let r = h.reth.ok_or(syndrome::NAK_INVALID_REQUEST)?;
            let mi = self
                .find_mr_by_rkey(r.rkey)
                .ok_or(syndrome::NAK_REMOTE_ACCESS)?;
            let mr = &self.mrs[mi];
            let end =
                r.va.checked_add(r.dma_len as u64)
                    .ok_or(syndrome::NAK_REMOTE_ACCESS)?;
            if !mr.access.remote_write || r.va < mr.va || end > mr.va + mr.buf.len() as u64 {
                return Err(syndrome::NAK_REMOTE_ACCESS);
            }
            self.qps[qi].in_write = Some(InboundWrite {
                va: r.va,
                rkey: r.rkey,
                remaining: r.dma_len as u64,
                total: r.dma_len,
            });
        }
        let (va, rkey, remaining, total) = match &self.qps[qi].in_write {
            Some(w) => (w.va, w.rkey, w.remaining, w.total),
            None => return Err(syndrome::NAK_INVALID_REQUEST),
        };
        if payload.len() as u64 > remaining || (last && payload.len() as u64 != remaining) {
            return Err(syndrome::NAK_INVALID_REQUEST);
        }
        let mi = self
            .find_mr_by_rkey(rkey)
            .ok_or(syndrome::NAK_REMOTE_ACCESS)?;
        let mr = &mut self.mrs[mi];
        let off = (va - mr.va) as usize;
        mr.buf[off..off + payload.len()].copy_from_slice(payload);
        let qp = &mut self.qps[qi];
        if last {
            qp.in_write = None;
            qp.msn = (qp.msn + 1) & 0xFF_FFFF;
            if consumes_wqe {
                let wr = qp.rq.pop_front().expect("checked non-empty");
                let qpn = qp.qpn;
                self.cq.push_back(Completion {
                    wr_id: wr.wr_id,
                    qpn,
                    opcode: CqOpcode::RecvRdmaWithImm,
                    status: WcStatus::Success,
                    byte_len: total,
                    imm: h.imm,
                    src_node: src,
                });
            }
        } else if let Some(w) = qp.in_write.as_mut() {
            w.va += payload.len() as u64;
            w.remaining -= payload.len() as u64;
        }
        Ok(())
    }

    fn exec_send(&mut self, qi: usize, src: usize, h: &Headers, payload: &[u8]) -> Result<(), u8> {
        let op = h.bth.opcode;
        let first = matches!(
            op,
            opcode::SEND_FIRST | opcode::SEND_ONLY | opcode::SEND_ONLY_IMM
        );
        let last = !matches!(op, opcode::SEND_FIRST | opcode::SEND_MIDDLE);
        if first {
            let wr = *self.qps[qi].rq.front().ok_or(syndrome::RNR_NAK)?;
            self.qps[qi].rq.pop_front();
            self.qps[qi].in_send = Some(InboundSend { wr, written: 0 });
        }
        let (wr, written) = match &self.qps[qi].in_send {
            Some(s) => (s.wr, s.written),
            None => return Err(syndrome::NAK_INVALID_REQUEST),
        };
        let status = if written + payload.len() > wr.len {
            WcStatus::LocalLengthError
        } else {
            let mr = &mut self.mrs[wr.mr];
            let off = wr.offset + written;
            mr.buf[off..off + payload.len()].copy_from_slice(payload);
            WcStatus::Success
        };
        let qp = &mut self.qps[qi];
        if let Some(s) = qp.in_send.as_mut() {
            s.written += payload.len();
        }
        if last || status != WcStatus::Success {
            let total = qp.in_send.take().map(|s| s.written).unwrap_or(0);
            qp.msn = (qp.msn + 1) & 0xFF_FFFF;
            let qpn = qp.qpn;
            self.cq.push_back(Completion {
                wr_id: wr.wr_id,
                qpn,
                opcode: CqOpcode::Recv,
                status,
                byte_len: total as u32,
                imm: h.imm,
                src_node: src,
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::fabric::LoopbackFabric;
    use super::*;

    fn pair(loss: f64) -> (RdmaNode, RdmaNode, u32, u32) {
        let mut ports = LoopbackFabric::build(2, loss, 42).into_iter();
        let cfg = RdmaConfig {
            mtu: 256,
            retransmit_timeout: Duration::from_millis(2),
            ..Default::default()
        };
        let mut a = RdmaNode::new(Box::new(ports.next().unwrap()), cfg);
        let mut b = RdmaNode::new(Box::new(ports.next().unwrap()), cfg);
        let qa = a.create_qp(1);
        let qb = b.create_qp(0);
        a.connect(qa, qb, 0xFF_FFF0, 0x100).unwrap();
        b.connect(qb, qa, 0x100, 0xFF_FFF0).unwrap();
        (a, b, qa, qb)
    }

    fn pump(
        a: &mut RdmaNode,
        b: &mut RdmaNode,
        mut done: impl FnMut(&mut RdmaNode, &mut RdmaNode) -> bool,
    ) {
        let t0 = Instant::now();
        while !done(a, b) {
            a.progress(Duration::from_micros(200)).unwrap();
            b.progress(Duration::from_micros(200)).unwrap();
            assert!(t0.elapsed() < Duration::from_secs(20), "transport stalled");
        }
    }

    #[test]
    fn segmented_rdma_write_with_imm_lands_in_remote_region() {
        let (mut a, mut b, qa, qb) = pair(0.0);
        let src = a.reg_mr(5000, Access::LOCAL);
        let dst = b.reg_mr(8192, Access::REMOTE_WRITE);
        for (i, x) in a.mr_mut(src.id).iter_mut().enumerate() {
            *x = (i * 7 % 251) as u8;
        }
        b.post_recv(qb, dst, 0, 0, 99).unwrap();
        a.post_write(qa, src, 0, 5000, dst.va + 1000, dst.rkey, Some(0xBEEF), 7)
            .unwrap();
        // Count the original segments before progress() can fire the retry timer.
        // A slow runner may take longer than the 2 ms timeout to process ACKs.
        assert_eq!(a.stats().tx_packets, 20); // ceil(5000 / 256), PSNs wrap past 2^24
        let mut sender_done = None;
        let mut recv_done = None;
        pump(&mut a, &mut b, |a, b| {
            if let Some(c) = a.poll_cq() {
                sender_done = Some(c);
            }
            if let Some(c) = b.poll_cq() {
                recv_done = Some(c);
            }
            sender_done.is_some() && recv_done.is_some()
        });
        let s = sender_done.unwrap();
        assert_eq!(
            (s.wr_id, s.status, s.opcode),
            (7, WcStatus::Success, CqOpcode::RdmaWrite)
        );
        let r = recv_done.unwrap();
        assert_eq!(r.opcode, CqOpcode::RecvRdmaWithImm);
        assert_eq!((r.wr_id, r.imm, r.byte_len), (99, Some(0xBEEF), 5000));
        assert_eq!(&b.mr(dst.id)[1000..6000], a.mr(src.id));
        assert_eq!(a.stats().tx_packets, 20 + a.stats().retransmits);
    }

    #[test]
    fn go_back_n_recovers_from_heavy_packet_loss() {
        let (mut a, mut b, qa, qb) = pair(0.2);
        let src = a.reg_mr(64 * 1024, Access::LOCAL);
        let dst = b.reg_mr(64 * 1024, Access::REMOTE_WRITE);
        for (i, x) in a.mr_mut(src.id).iter_mut().enumerate() {
            *x = (i as u32).wrapping_mul(2_654_435_761).to_le_bytes()[1];
        }
        for k in 0..8u64 {
            b.post_recv(qb, dst, 0, 0, k).unwrap();
            let off = k as usize * 8192;
            a.post_write(
                qa,
                src,
                off,
                8192,
                dst.va + off as u64,
                dst.rkey,
                Some(k as u32),
                k,
            )
            .unwrap();
        }
        let mut sent = 0;
        let mut recvd = Vec::new();
        pump(&mut a, &mut b, |a, b| {
            while let Some(c) = a.poll_cq() {
                assert_eq!(c.status, WcStatus::Success);
                sent += 1;
            }
            while let Some(c) = b.poll_cq() {
                recvd.push(c.imm.unwrap());
            }
            sent == 8 && recvd.len() == 8
        });
        assert_eq!(recvd, (0..8).collect::<Vec<_>>(), "RC delivers in order");
        assert_eq!(b.mr(dst.id), a.mr(src.id));
        let st = a.stats();
        assert!(st.fabric_drops > 0 && st.retransmits > 0, "{st:?}");
        assert!(b.stats().naks_sent + b.stats().duplicates > 0);
    }

    #[test]
    fn bad_rkey_and_out_of_bounds_writes_are_nakked() {
        let (mut a, mut b, qa, _qb) = pair(0.0);
        let src = a.reg_mr(64, Access::LOCAL);
        let dst = b.reg_mr(64, Access::REMOTE_WRITE);
        a.post_write(qa, src, 0, 64, dst.va + 32, dst.rkey, None, 1)
            .unwrap();
        let mut c = None;
        pump(&mut a, &mut b, |a, _| {
            c = a.poll_cq();
            c.is_some()
        });
        assert_eq!(c.unwrap().status, WcStatus::RemoteAccessError);
        assert_eq!(a.qp_state(qa), Some(QpState::Error));
        assert!(b.mr(dst.id).iter().all(|&x| x == 0), "no bytes may land");
    }

    #[test]
    fn send_waits_for_receive_wqe_via_rnr_nak() {
        let (mut a, mut b, qa, qb) = pair(0.0);
        let src = a.reg_mr(300, Access::LOCAL);
        a.mr_mut(src.id).copy_from_slice(&[9u8; 300]);
        let buf = b.reg_mr(512, Access::LOCAL);
        a.post_send(qa, src, 0, 300, Some(5), 11).unwrap();
        for _ in 0..5 {
            a.progress(Duration::from_millis(1)).unwrap();
            b.progress(Duration::from_millis(1)).unwrap();
        }
        assert!(b.stats().rnr_naks_sent > 0);
        b.post_recv(qb, buf, 0, 512, 22).unwrap();
        let mut got = None;
        pump(&mut a, &mut b, |_, b| {
            got = b.poll_cq();
            got.is_some()
        });
        let c = got.unwrap();
        assert_eq!(
            (c.opcode, c.byte_len, c.imm, c.wr_id),
            (CqOpcode::Recv, 300, Some(5), 22)
        );
        assert_eq!(&b.mr(buf.id)[..300], &[9u8; 300]);
    }
}
