//! Fabrics that carry RoCEv2 transport bytes between [`RdmaNode`](super::qp::RdmaNode)s.
//!
//! * [`LoopbackFabric`]: in-process channels between threads, with deterministic packet loss
//!   injection to exercise go-back-N recovery.
//! * [`UdpPort`]: RoCEv2 over real UDP sockets (one socket per rank), usable across hosts.

use super::wire::{IcrcCtx, ROCEV2_UDP_PORT};
use std::io;
use std::net::{IpAddr, SocketAddr, UdpSocket};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender, TryRecvError};
use std::time::Duration;

/// One endpoint of a fabric.
pub trait FabricPort: Send {
    fn node_id(&self) -> usize;
    fn nodes(&self) -> usize;
    /// Transmits RoCEv2 transport bytes to `dst`. Delivery is best-effort.
    fn send(&mut self, dst: usize, frame: &[u8]) -> io::Result<()>;
    /// Receives the next frame, waiting up to `timeout` (zero = poll).
    fn recv(&mut self, timeout: Duration) -> io::Result<Option<(usize, Vec<u8>)>>;
    /// Addressing used to compute the ICRC for traffic from `src` to `dst`.
    fn icrc_ctx(&self, src: usize, dst: usize) -> IcrcCtx;
    /// Frames this port deliberately dropped (loss injection).
    fn dropped(&self) -> u64 {
        0
    }
}

type Frame = (usize, Vec<u8>);

/// Builder for in-process fabrics.
pub struct LoopbackFabric;

impl LoopbackFabric {
    /// Creates `n` connected ports. `loss` is the probability in `[0, 1)` that any transmitted
    /// frame is silently dropped; `seed` makes the loss pattern reproducible.
    pub fn build(n: usize, loss: f64, seed: u64) -> Vec<LoopbackPort> {
        let (txs, rxs): (Vec<Sender<Frame>>, Vec<Receiver<Frame>>) =
            (0..n).map(|_| mpsc::channel()).unzip();
        let threshold = (loss.clamp(0.0, 0.999) * u32::MAX as f64) as u32;
        rxs.into_iter()
            .enumerate()
            .map(|(id, rx)| LoopbackPort {
                id,
                txs: txs.clone(),
                rx,
                loss_threshold: threshold,
                rng: seed ^ (id as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15),
                dropped: 0,
            })
            .collect()
    }
}

/// In-process fabric endpoint.
pub struct LoopbackPort {
    id: usize,
    txs: Vec<Sender<Frame>>,
    rx: Receiver<Frame>,
    loss_threshold: u32,
    rng: u64,
    dropped: u64,
}

impl LoopbackPort {
    fn next_rand(&mut self) -> u32 {
        // xorshift64*
        self.rng ^= self.rng >> 12;
        self.rng ^= self.rng << 25;
        self.rng ^= self.rng >> 27;
        (self.rng.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
    }
}

fn loopback_ip(node: usize) -> [u8; 4] {
    [10, (node >> 16) as u8, (node >> 8) as u8, node as u8 + 1]
}

impl FabricPort for LoopbackPort {
    fn node_id(&self) -> usize {
        self.id
    }

    fn nodes(&self) -> usize {
        self.txs.len()
    }

    fn send(&mut self, dst: usize, frame: &[u8]) -> io::Result<()> {
        if self.loss_threshold > 0 && self.next_rand() < self.loss_threshold {
            self.dropped += 1;
            return Ok(());
        }
        let tx = self
            .txs
            .get(dst)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "no such fabric node"))?;
        // A peer that has already exited is equivalent to a dropped frame.
        let _ = tx.send((self.id, frame.to_vec()));
        Ok(())
    }

    fn recv(&mut self, timeout: Duration) -> io::Result<Option<Frame>> {
        if timeout.is_zero() {
            return match self.rx.try_recv() {
                Ok(f) => Ok(Some(f)),
                Err(TryRecvError::Empty) | Err(TryRecvError::Disconnected) => Ok(None),
            };
        }
        match self.rx.recv_timeout(timeout) {
            Ok(f) => Ok(Some(f)),
            Err(RecvTimeoutError::Timeout) | Err(RecvTimeoutError::Disconnected) => Ok(None),
        }
    }

    fn icrc_ctx(&self, src: usize, dst: usize) -> IcrcCtx {
        IcrcCtx {
            src_ip: loopback_ip(src),
            dst_ip: loopback_ip(dst),
            src_port: 49_152 + (src % 16_384) as u16,
            dst_port: ROCEV2_UDP_PORT,
        }
    }

    fn dropped(&self) -> u64 {
        self.dropped
    }
}

/// RoCEv2 over UDP: rank `id` binds `peers[id]` and reaches rank `j` at `peers[j]`.
pub struct UdpPort {
    id: usize,
    peers: Vec<SocketAddr>,
    socket: UdpSocket,
    buf: Vec<u8>,
    nonblocking: bool,
}

impl UdpPort {
    pub fn bind(id: usize, peers: Vec<SocketAddr>) -> io::Result<Self> {
        let addr = *peers
            .get(id)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "rank outside peer list"))?;
        let socket = UdpSocket::bind(addr)?;
        let mut peers = peers;
        // Resolve an ephemeral port (`:0`) to the real one so peers can be told about it.
        peers[id] = socket.local_addr()?;
        Ok(Self {
            id,
            peers,
            socket,
            buf: vec![0u8; 9216],
            nonblocking: false,
        })
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.peers[self.id]
    }

    /// Replaces the peer table (after ephemeral ports were exchanged out of band).
    pub fn set_peers(&mut self, peers: Vec<SocketAddr>) {
        self.peers = peers;
    }

    fn ip_bytes(addr: &SocketAddr) -> [u8; 4] {
        match addr.ip() {
            IpAddr::V4(v4) => v4.octets(),
            IpAddr::V6(v6) => {
                let o = v6.octets();
                [o[12], o[13], o[14], o[15]]
            }
        }
    }
}

impl FabricPort for UdpPort {
    fn node_id(&self) -> usize {
        self.id
    }

    fn nodes(&self) -> usize {
        self.peers.len()
    }

    fn send(&mut self, dst: usize, frame: &[u8]) -> io::Result<()> {
        let addr = self
            .peers
            .get(dst)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "no such peer"))?;
        match self.socket.send_to(frame, addr) {
            Ok(_) => Ok(()),
            // Treat transient socket back-pressure as loss; the RC transport retransmits.
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::WouldBlock | io::ErrorKind::ConnectionRefused
                ) =>
            {
                Ok(())
            }
            Err(e) => Err(e),
        }
    }

    fn recv(&mut self, timeout: Duration) -> io::Result<Option<Frame>> {
        if timeout.is_zero() {
            if !self.nonblocking {
                self.socket.set_nonblocking(true)?;
                self.nonblocking = true;
            }
        } else {
            if self.nonblocking {
                self.socket.set_nonblocking(false)?;
                self.nonblocking = false;
            }
            self.socket.set_read_timeout(Some(timeout))?;
        }
        loop {
            match self.socket.recv_from(&mut self.buf) {
                Ok((n, from)) => {
                    if let Some(src) = self.peers.iter().position(|p| *p == from) {
                        return Ok(Some((src, self.buf[..n].to_vec())));
                    }
                    // Unknown sender: ignore and keep reading.
                }
                Err(e)
                    if matches!(
                        e.kind(),
                        io::ErrorKind::WouldBlock
                            | io::ErrorKind::TimedOut
                            | io::ErrorKind::ConnectionRefused
                    ) =>
                {
                    return Ok(None)
                }
                Err(e) => return Err(e),
            }
        }
    }

    fn icrc_ctx(&self, src: usize, dst: usize) -> IcrcCtx {
        let s = self.peers[src];
        let d = self.peers[dst];
        IcrcCtx {
            src_ip: Self::ip_bytes(&s),
            dst_ip: Self::ip_bytes(&d),
            src_port: s.port(),
            dst_port: d.port(),
        }
    }
}
