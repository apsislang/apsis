//! Velodyne VLP-16 LiDAR packet decoding and a zero-copy rotation ring.
//!
//! The sensor streams 1206-byte UDP datagrams (default port 2368): 12 firing blocks of
//! `[0xFF 0xEE][azimuth u16][32 x (distance u16 @ 2 mm, reflectivity u8)]`, then a 4-byte
//! microsecond timestamp, a return-mode byte and a product-id byte. [`LidarAssembler`] receives
//! datagrams directly into a [`DmaRing`](crate::dma::DmaRing) slot (one slot per 360° rotation),
//! and [`LidarScan`] decodes points from the leased slot without copying or allocating.

use crate::dma::{FrameMeta, RingProducer};
use std::io;
use std::net::{SocketAddr, UdpSocket};
use std::time::{Duration, Instant};

pub const VLP16_PACKET_LEN: usize = 1206;
pub const VLP16_DEFAULT_PORT: u16 = 2368;
const BLOCKS: usize = 12;
const BLOCK_LEN: usize = 100;
const BLOCK_FLAG: [u8; 2] = [0xFF, 0xEE];
/// Vertical angle of each laser, by channel index within a firing sequence.
pub const VLP16_ELEVATION_DEG: [f32; 16] = [
    -15.0, 1.0, -13.0, 3.0, -11.0, 5.0, -9.0, 7.0, -7.0, 9.0, -5.0, 11.0, -3.0, 13.0, -1.0, 15.0,
];
const FIRING_US: f32 = 2.304;
const SEQUENCE_US: f32 = 55.296;
pub const RETURN_STRONGEST: u8 = 0x37;
pub const RETURN_LAST: u8 = 0x38;
pub const RETURN_DUAL: u8 = 0x39;
pub const PRODUCT_VLP16: u8 = 0x22;
/// Packet format tag stored in [`FrameMeta::format`].
pub const FORMAT_VLP16: u32 = u32::from_le_bytes(*b"VL16");

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LidarError {
    BadLength(usize),
    BadBlockFlag(usize),
}

impl std::fmt::Display for LidarError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BadLength(n) => {
                write!(f, "VLP-16 packet must be {VLP16_PACKET_LEN} bytes, got {n}")
            }
            Self::BadBlockFlag(b) => write!(f, "VLP-16 block {b} is missing the 0xFFEE flag"),
        }
    }
}

impl std::error::Error for LidarError {}

/// One decoded return.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LidarPoint {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub range_m: f32,
    pub intensity: u8,
    pub ring: u8,
    pub azimuth_cdeg: u16,
}

/// Borrowed, validated VLP-16 datagram.
#[derive(Debug, Clone, Copy)]
pub struct Vlp16Packet<'a>(&'a [u8]);

impl<'a> Vlp16Packet<'a> {
    pub fn parse(bytes: &'a [u8]) -> Result<Self, LidarError> {
        if bytes.len() != VLP16_PACKET_LEN {
            return Err(LidarError::BadLength(bytes.len()));
        }
        for b in 0..BLOCKS {
            if bytes[b * BLOCK_LEN..b * BLOCK_LEN + 2] != BLOCK_FLAG {
                return Err(LidarError::BadBlockFlag(b));
            }
        }
        Ok(Self(bytes))
    }

    pub fn block_azimuth(&self, block: usize) -> u16 {
        let o = block * BLOCK_LEN + 2;
        u16::from_le_bytes([self.0[o], self.0[o + 1]]) % 36000
    }

    pub fn timestamp_us(&self) -> u32 {
        let o = BLOCKS * BLOCK_LEN;
        u32::from_le_bytes(self.0[o..o + 4].try_into().unwrap_or([0; 4]))
    }

    pub fn return_mode(&self) -> u8 {
        self.0[VLP16_PACKET_LEN - 2]
    }

    pub fn product_id(&self) -> u8 {
        self.0[VLP16_PACKET_LEN - 1]
    }

    fn block_gap(&self, block: usize) -> u32 {
        let (a, b) = if block + 1 < BLOCKS {
            (self.block_azimuth(block), self.block_azimuth(block + 1))
        } else {
            (self.block_azimuth(block - 1), self.block_azimuth(block))
        };
        (b as u32 + 36000 - a as u32) % 36000
    }

    /// Iterates every non-empty return with per-firing azimuth interpolation.
    pub fn points(self) -> impl Iterator<Item = LidarPoint> + 'a {
        (0..BLOCKS * 32).filter_map(move |i| {
            let block = i / 32;
            let j = i % 32;
            let o = block * BLOCK_LEN + 4 + j * 3;
            let raw = u16::from_le_bytes([self.0[o], self.0[o + 1]]);
            if raw == 0 {
                return None;
            }
            let seq = (j / 16) as f32;
            let ch = j % 16;
            let offset = (seq * SEQUENCE_US + ch as f32 * FIRING_US) / (2.0 * SEQUENCE_US);
            let az = (self.block_azimuth(block) as f32 + self.block_gap(block) as f32 * offset)
                .rem_euclid(36000.0);
            let range = raw as f32 * 0.002;
            let omega = VLP16_ELEVATION_DEG[ch].to_radians();
            let alpha = (az / 100.0).to_radians();
            let xy = range * omega.cos();
            Some(LidarPoint {
                x: xy * alpha.sin(),
                y: xy * alpha.cos(),
                z: range * omega.sin(),
                range_m: range,
                intensity: self.0[o + 2],
                ring: ch as u8,
                azimuth_cdeg: az as u16,
            })
        })
    }
}

/// Zero-copy view over a leased rotation (a run of concatenated datagrams).
pub struct LidarScan<'a> {
    data: &'a [u8],
}

impl<'a> LidarScan<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data }
    }

    pub fn packets(&self) -> impl Iterator<Item = Vlp16Packet<'a>> + 'a {
        self.data
            .as_chunks::<VLP16_PACKET_LEN>()
            .0
            .iter()
            .filter_map(|c| Vlp16Packet::parse(c).ok())
    }

    pub fn points(&self) -> impl Iterator<Item = LidarPoint> + 'a {
        self.packets().flat_map(Vlp16Packet::points)
    }
}

/// Builds synthetic VLP-16 datagrams (for replay, simulation and tests).
pub struct Vlp16Builder;

impl Vlp16Builder {
    /// One datagram starting at `az_cdeg`, advancing `step_cdeg` per block, with ranges from
    /// `range_m(ring, azimuth_cdeg)` (return `0.0` for no echo).
    pub fn packet(
        timestamp_us: u32,
        az_cdeg: u16,
        step_cdeg: u16,
        mut range_m: impl FnMut(u8, u16) -> f32,
    ) -> [u8; VLP16_PACKET_LEN] {
        let mut p = [0u8; VLP16_PACKET_LEN];
        for b in 0..BLOCKS {
            let az = ((az_cdeg as u32 + b as u32 * step_cdeg as u32) % 36000) as u16;
            let o = b * BLOCK_LEN;
            p[o..o + 2].copy_from_slice(&BLOCK_FLAG);
            p[o + 2..o + 4].copy_from_slice(&az.to_le_bytes());
            for j in 0..32 {
                let r = range_m((j % 16) as u8, az).max(0.0);
                let raw = (r / 0.002).round().min(u16::MAX as f32) as u16;
                let q = o + 4 + j * 3;
                p[q..q + 2].copy_from_slice(&raw.to_le_bytes());
                p[q + 2] = 100;
            }
        }
        p[1200..1204].copy_from_slice(&timestamp_us.to_le_bytes());
        p[1204] = RETURN_STRONGEST;
        p[1205] = PRODUCT_VLP16;
        p
    }
}

/// Counters for the rotation assembler.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LidarStats {
    pub packets: u64,
    pub rotations: u64,
    pub malformed: u64,
    pub overruns: u64,
}

/// Groups datagrams into one ring slot per rotation, receiving each datagram in place.
pub struct LidarAssembler {
    ring: RingProducer,
    max_packets: usize,
    in_slot: usize,
    last_az: Option<u16>,
    rotation: u64,
    started_ns: u64,
    epoch: Instant,
    scratch: Box<[u8; VLP16_PACKET_LEN]>,
    stats: LidarStats,
    /// Packets expected per rotation (for the integrity ratio); 0 = unknown.
    pub expected_per_rotation: u32,
}

impl LidarAssembler {
    pub fn new(ring: RingProducer) -> Self {
        let max_packets = (ring.slot_size() / VLP16_PACKET_LEN).max(1);
        Self {
            ring,
            max_packets,
            in_slot: 0,
            last_az: None,
            rotation: 0,
            started_ns: 0,
            epoch: Instant::now(),
            scratch: Box::new([0u8; VLP16_PACKET_LEN]),
            stats: LidarStats::default(),
            expected_per_rotation: 0,
        }
    }

    pub fn stats(&self) -> LidarStats {
        self.stats
    }

    /// Receives one datagram directly into the open ring slot via `recv` and returns whether a
    /// rotation was published. If the ring is full the datagram lands in scratch and is dropped.
    pub fn ingest_with(
        &mut self,
        recv: impl FnOnce(&mut [u8]) -> io::Result<usize>,
    ) -> io::Result<bool> {
        if self.ring.current().is_none() {
            if self.ring.begin().is_none() {
                let _ = recv(&mut self.scratch[..])?;
                self.stats.overruns += 1;
                self.ring.record_overrun();
                return Ok(false);
            }
            self.started_ns = self.epoch.elapsed().as_nanos() as u64;
        }
        let off = self.in_slot * VLP16_PACKET_LEN;
        let slot = self.ring.current().expect("slot opened above");
        let n = recv(&mut slot[off..off + VLP16_PACKET_LEN])?;
        let parsed = Vlp16Packet::parse(&slot[off..off + n]).map(|p| p.block_azimuth(0));
        let az = match parsed {
            Ok(az) => az,
            Err(_) => {
                self.stats.malformed += 1;
                return Ok(false);
            }
        };
        self.stats.packets += 1;
        let wrapped = self.last_az.is_some_and(|last| az < last);
        self.last_az = Some(az);
        if wrapped && self.in_slot > 0 {
            // This datagram starts the next rotation: publish the slot without it, then move it.
            self.scratch
                .copy_from_slice(&slot[off..off + VLP16_PACKET_LEN]);
            let published = self.publish();
            if self.ring.begin().is_some() {
                self.started_ns = self.epoch.elapsed().as_nanos() as u64;
                let next = self.ring.current().expect("slot opened above");
                next[..VLP16_PACKET_LEN].copy_from_slice(&self.scratch[..]);
                self.in_slot = 1;
            } else {
                self.stats.overruns += 1;
                self.ring.record_overrun();
            }
            return Ok(published);
        }
        self.in_slot += 1;
        if self.in_slot >= self.max_packets {
            return Ok(self.publish());
        }
        Ok(false)
    }

    /// Copies a datagram from a replay buffer into the ring.
    pub fn ingest(&mut self, packet: &[u8]) -> bool {
        self.ingest_with(|buf| {
            let n = packet.len().min(buf.len());
            buf[..n].copy_from_slice(&packet[..n]);
            Ok(packet.len())
        })
        .unwrap_or(false)
    }

    /// Publishes the rotation assembled so far.
    pub fn publish(&mut self) -> bool {
        if self.in_slot == 0 {
            return false;
        }
        let expected = if self.expected_per_rotation > 0 {
            self.expected_per_rotation
        } else {
            self.in_slot as u32
        };
        let meta = FrameMeta {
            seq: self.rotation,
            timestamp_ns: self.started_ns,
            len: (self.in_slot * VLP16_PACKET_LEN) as u32,
            width: self.in_slot as u32,
            height: 16,
            format: FORMAT_VLP16,
            units_ok: self.in_slot as u32,
            units_expected: expected,
            corrected: 0,
            errors: expected.saturating_sub(self.in_slot as u32),
        };
        self.rotation += 1;
        self.in_slot = 0;
        self.stats.rotations += 1;
        self.ring.commit(meta)
    }
}

/// UDP front-end: binds the sensor port and receives datagrams straight into the ring.
pub struct LidarUdpSource {
    socket: UdpSocket,
    assembler: LidarAssembler,
}

impl LidarUdpSource {
    pub fn bind(addr: SocketAddr, ring: RingProducer) -> io::Result<Self> {
        let socket = UdpSocket::bind(addr)?;
        socket.set_read_timeout(Some(Duration::from_millis(100)))?;
        Ok(Self {
            socket,
            assembler: LidarAssembler::new(ring),
        })
    }

    pub fn local_addr(&self) -> io::Result<SocketAddr> {
        self.socket.local_addr()
    }

    /// Receives one datagram; returns `Ok(true)` when a rotation was published and `Ok(false)` on
    /// timeout or mid-rotation.
    pub fn poll(&mut self) -> io::Result<bool> {
        let sock = &self.socket;
        match self.assembler.ingest_with(|buf| sock.recv(buf)) {
            Ok(p) => Ok(p),
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                ) =>
            {
                Ok(false)
            }
            Err(e) => Err(e),
        }
    }

    pub fn assembler_mut(&mut self) -> &mut LidarAssembler {
        &mut self.assembler
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dma::DmaRing;

    #[test]
    fn decodes_geometry_from_a_synthetic_wall() {
        // Ring 1 (+1°) at 10 m, everything else empty, sensor facing +y at azimuth 0.
        let pkt = Vlp16Builder::packet(1234, 0, 20, |ring, _| if ring == 1 { 10.0 } else { 0.0 });
        let p = Vlp16Packet::parse(&pkt).unwrap();
        assert_eq!(p.timestamp_us(), 1234);
        assert_eq!(p.product_id(), PRODUCT_VLP16);
        let pts: Vec<_> = p.points().collect();
        assert_eq!(pts.len(), 24); // 12 blocks x 2 firing sequences
        let first = pts[0];
        assert_eq!(first.ring, 1);
        assert!((first.range_m - 10.0).abs() < 0.002);
        assert!((first.z - 10.0 * 1f32.to_radians().sin()).abs() < 1e-3);
        assert!(first.y > 9.9 && first.x.abs() < 0.05);
        // Second firing sequence of block 0 is interpolated half-way to block 1 (+10 cdeg).
        assert!((pts[1].azimuth_cdeg as i32 - 10).abs() <= 1, "{:?}", pts[1]);
    }

    #[test]
    fn rejects_malformed_datagrams() {
        let mut pkt = Vlp16Builder::packet(0, 0, 20, |_, _| 1.0);
        assert!(Vlp16Packet::parse(&pkt[..1200]).is_err());
        pkt[300] = 0;
        assert_eq!(
            Vlp16Packet::parse(&pkt).unwrap_err(),
            LidarError::BadBlockFlag(3)
        );
    }

    #[test]
    fn assembles_one_slot_per_rotation_on_azimuth_wrap() {
        let (tx, mut rx) = DmaRing::with_capacity(4, 100 * VLP16_PACKET_LEN).unwrap();
        let mut asm = LidarAssembler::new(tx);
        // 75 datagrams x 12 blocks x 40 cdeg = 36000 cdeg = one rotation.
        let mut published = 0;
        for k in 0..160u32 {
            let az = ((k * 12 * 40) % 36000) as u16;
            let pkt = Vlp16Builder::packet(k, az, 40, |_, _| 5.0);
            published += asm.ingest(&pkt) as u32;
        }
        assert_eq!(published, 2);
        let lease = rx.try_lease().unwrap();
        assert_eq!(lease.meta().width, 75);
        let scan = LidarScan::new(lease.data());
        assert_eq!(scan.packets().count(), 75);
        assert_eq!(scan.points().count(), 75 * 12 * 32);
        assert!(scan.points().all(|p| (p.range_m - 5.0).abs() < 0.002));
    }
}
