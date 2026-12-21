//! MIPI CSI-2 packet layer: ECC-protected headers, CRC-16 payload footers, RAW unpacking, and
//! a streaming depacketizer that lands each frame directly into a [`DmaRing`] slot.
//!
//! Wire format (CSI-2 v1.x / v2.x with D-PHY, no VCX extension):
//!
//! ```text
//! short packet:  [DataID][WC lo][WC hi][ECC]                         4 bytes
//! long packet:   [DataID][WC lo][WC hi][ECC] payload[WC] [CRC lo][CRC hi]
//! DataID = VC[7:6] | DT[5:0]
//! ```
//!
//! The ECC is the CSI-2 6-bit SEC-DED Hamming code over the 24 header bits, so single-bit header
//! errors are corrected in flight and double-bit errors are detected. Payload integrity uses
//! [`crc16_csi2`](crate::crc::crc16_csi2).

use crate::crc::crc16_csi2;
use crate::dma::{FrameMeta, RingProducer, RingStats};
use std::time::Instant;

/// MIPI CSI-2 data type codes.
pub mod dt {
    pub const FRAME_START: u8 = 0x00;
    pub const FRAME_END: u8 = 0x01;
    pub const LINE_START: u8 = 0x02;
    pub const LINE_END: u8 = 0x03;
    pub const EMBEDDED_8BIT: u8 = 0x12;
    pub const YUV422_8BIT: u8 = 0x1E;
    pub const RGB565: u8 = 0x22;
    pub const RGB888: u8 = 0x24;
    pub const RAW8: u8 = 0x2A;
    pub const RAW10: u8 = 0x2B;
    pub const RAW12: u8 = 0x2C;
    pub const RAW14: u8 = 0x2D;
}

/// Parity-bit participation of each of the 24 header data bits (CSI-2 ECC table).
const ECC_COLUMNS: [u8; 24] = [
    0x07, 0x0B, 0x0D, 0x0E, 0x13, 0x15, 0x16, 0x19, 0x1A, 0x1C, 0x23, 0x25, 0x26, 0x29, 0x2A, 0x2C,
    0x31, 0x32, 0x34, 0x38, 0x1F, 0x2F, 0x37, 0x3B,
];

/// Computes the 6-bit CSI-2 ECC for the 24-bit header `DataID | WC << 8`.
pub fn ecc_encode(header24: u32) -> u8 {
    let mut ecc = 0u8;
    for (bit, col) in ECC_COLUMNS.iter().enumerate() {
        if header24 >> bit & 1 != 0 {
            ecc ^= col;
        }
    }
    ecc
}

/// Outcome of checking a received header against its ECC byte.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EccStatus {
    Clean,
    /// A single data bit was flipped and has been corrected.
    CorrectedData(u8),
    /// A single parity bit was flipped; the data was already correct.
    CorrectedParity,
    /// Two or more bit errors: the header cannot be trusted.
    Uncorrectable,
}

/// Checks and, where possible, corrects a 24-bit header. Returns the corrected header.
pub fn ecc_check(header24: u32, ecc: u8) -> (u32, EccStatus) {
    let syndrome = (ecc ^ ecc_encode(header24)) & 0x3F;
    if syndrome == 0 {
        return (header24, EccStatus::Clean);
    }
    if syndrome.count_ones() == 1 {
        return (header24, EccStatus::CorrectedParity);
    }
    match ECC_COLUMNS.iter().position(|&c| c == syndrome) {
        Some(bit) => (header24 ^ (1 << bit), EccStatus::CorrectedData(bit as u8)),
        None => (header24, EccStatus::Uncorrectable),
    }
}

/// Decoded packet header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PacketHeader {
    pub virtual_channel: u8,
    pub data_type: u8,
    /// Word count for long packets, or the 16-bit data field of short packets.
    pub word_count: u16,
}

impl PacketHeader {
    pub fn is_short(&self) -> bool {
        self.data_type <= 0x0F
    }

    pub fn header24(&self) -> u32 {
        let id = (self.virtual_channel as u32 & 0x3) << 6 | (self.data_type as u32 & 0x3F);
        id | (self.word_count as u32) << 8
    }

    pub fn to_bytes(&self) -> [u8; 4] {
        let h = self.header24();
        [h as u8, (h >> 8) as u8, (h >> 16) as u8, ecc_encode(h)]
    }

    fn from_header24(h: u32) -> Self {
        Self {
            virtual_channel: (h >> 6 & 0x3) as u8,
            data_type: (h & 0x3F) as u8,
            word_count: (h >> 8 & 0xFFFF) as u16,
        }
    }
}

/// Appends a short packet (frame/line sync) to `out`.
pub fn encode_short(vc: u8, data_type: u8, data: u16, out: &mut Vec<u8>) {
    let h = PacketHeader {
        virtual_channel: vc,
        data_type,
        word_count: data,
    };
    out.extend_from_slice(&h.to_bytes());
}

/// Appends a long packet carrying `payload` (at most 65535 bytes) to `out`.
pub fn encode_long(vc: u8, data_type: u8, payload: &[u8], out: &mut Vec<u8>) {
    assert!(
        payload.len() <= u16::MAX as usize,
        "CSI-2 long packet too large"
    );
    let h = PacketHeader {
        virtual_channel: vc,
        data_type,
        word_count: payload.len() as u16,
    };
    out.extend_from_slice(&h.to_bytes());
    out.extend_from_slice(payload);
    out.extend_from_slice(&crc16_csi2(payload).to_le_bytes());
}

/// Bytes per line for `width` pixels of `data_type`, or `None` if the width does not pack evenly.
pub fn line_bytes(data_type: u8, width: u32) -> Option<usize> {
    let w = width as usize;
    match data_type {
        dt::RAW8 | dt::EMBEDDED_8BIT => Some(w),
        dt::RAW10 if w.is_multiple_of(4) => Some(w * 5 / 4),
        dt::RAW12 if w.is_multiple_of(2) => Some(w * 3 / 2),
        dt::RAW14 if w.is_multiple_of(4) => Some(w * 7 / 4),
        dt::YUV422_8BIT | dt::RGB565 => Some(w * 2),
        dt::RGB888 => Some(w * 3),
        _ => None,
    }
}

/// Unpacks RAW10 (4 pixels in 5 bytes: four MSB bytes, then one byte of 2-bit LSBs).
/// Returns the number of pixels written.
pub fn unpack_raw10(src: &[u8], dst: &mut [u16]) -> usize {
    let groups = (src.len() / 5).min(dst.len() / 4);
    for g in 0..groups {
        let s = &src[g * 5..g * 5 + 5];
        let lsb = s[4];
        for p in 0..4 {
            dst[g * 4 + p] = (s[p] as u16) << 2 | ((lsb >> (2 * p)) & 0x3) as u16;
        }
    }
    groups * 4
}

/// Packs 10-bit pixels into RAW10.
pub fn pack_raw10(src: &[u16], dst: &mut Vec<u8>) {
    for chunk in src.as_chunks::<4>().0 {
        let mut lsb = 0u8;
        for (p, &px) in chunk.iter().enumerate() {
            dst.push((px >> 2 & 0xFF) as u8);
            lsb |= ((px & 0x3) as u8) << (2 * p);
        }
        dst.push(lsb);
    }
}

/// Unpacks RAW12 (2 pixels in 3 bytes: two MSB bytes, then one byte of 4-bit LSBs).
pub fn unpack_raw12(src: &[u8], dst: &mut [u16]) -> usize {
    let groups = (src.len() / 3).min(dst.len() / 2);
    for g in 0..groups {
        let s = &src[g * 3..g * 3 + 3];
        dst[g * 2] = (s[0] as u16) << 4 | (s[2] & 0x0F) as u16;
        dst[g * 2 + 1] = (s[1] as u16) << 4 | (s[2] >> 4) as u16;
    }
    groups * 2
}

/// Stream configuration the receiver filters on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Csi2Config {
    pub virtual_channel: u8,
    pub data_type: u8,
    pub width: u32,
    pub height: u32,
}

impl Csi2Config {
    pub fn line_bytes(&self) -> usize {
        line_bytes(self.data_type, self.width).unwrap_or(self.width as usize)
    }

    pub fn frame_bytes(&self) -> usize {
        self.line_bytes() * self.height as usize
    }
}

/// Receiver counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Csi2Stats {
    pub packets: u64,
    pub frames: u64,
    pub ecc_corrected: u64,
    pub ecc_uncorrectable: u64,
    pub crc_errors: u64,
    pub truncated_frames: u64,
    pub overruns: u64,
    pub foreign_packets: u64,
    pub resync_bytes: u64,
}

struct InFlight {
    number: u16,
    timestamp_ns: u64,
    line: u32,
    good: u32,
    errors: u32,
    corrected: u32,
    dropping: bool,
}

/// Streaming CSI-2 depacketizer feeding a DMA ring.
///
/// Feed it bytes as they leave the D-PHY/receiver FIFO with [`push`](Self::push). On Frame Start
/// it opens a ring slot, each matching long packet is written straight to its line offset in that
/// slot, and Frame End publishes the frame with integrity metadata.
pub struct Csi2Receiver {
    cfg: Csi2Config,
    ring: RingProducer,
    staging: Vec<u8>,
    frame: Option<InFlight>,
    stats: Csi2Stats,
    epoch: Instant,
}

impl Csi2Receiver {
    pub fn new(cfg: Csi2Config, ring: RingProducer) -> Self {
        Self {
            cfg,
            ring,
            staging: Vec::with_capacity(64 * 1024),
            frame: None,
            stats: Csi2Stats::default(),
            epoch: Instant::now(),
        }
    }

    pub fn config(&self) -> &Csi2Config {
        &self.cfg
    }

    pub fn stats(&self) -> Csi2Stats {
        self.stats
    }

    /// Occupancy of the DMA ring this receiver feeds.
    pub fn ring_stats(&self) -> RingStats {
        self.ring.stats()
    }

    /// Consumes received bytes and returns the number of frames published.
    pub fn push(&mut self, bytes: &[u8]) -> usize {
        self.staging.extend_from_slice(bytes);
        let mut pos = 0usize;
        let mut published = 0usize;
        while self.staging.len() - pos >= 4 {
            let raw = &self.staging[pos..pos + 4];
            let h24 = raw[0] as u32 | (raw[1] as u32) << 8 | (raw[2] as u32) << 16;
            let (fixed, status) = ecc_check(h24, raw[3]);
            match status {
                EccStatus::Clean => {}
                EccStatus::CorrectedData(_) | EccStatus::CorrectedParity => {
                    self.stats.ecc_corrected += 1;
                    if let Some(f) = self.frame.as_mut() {
                        f.corrected += 1;
                    }
                }
                EccStatus::Uncorrectable => {
                    // Lost packet framing: slide one byte and hunt for the next valid header.
                    self.stats.ecc_uncorrectable += 1;
                    self.stats.resync_bytes += 1;
                    pos += 1;
                    continue;
                }
            }
            let header = PacketHeader::from_header24(fixed);
            if header.is_short() {
                pos += 4;
                self.stats.packets += 1;
                if header.virtual_channel == self.cfg.virtual_channel {
                    published += self.on_short(header) as usize;
                }
                continue;
            }
            let total = 4 + header.word_count as usize + 2;
            if self.staging.len() - pos < total {
                break; // wait for the rest of this long packet
            }
            self.stats.packets += 1;
            let payload_start = pos + 4;
            let payload_end = payload_start + header.word_count as usize;
            let crc_rx =
                u16::from_le_bytes([self.staging[payload_end], self.staging[payload_end + 1]]);
            let crc_ok = crc16_csi2(&self.staging[payload_start..payload_end]) == crc_rx;
            if header.virtual_channel == self.cfg.virtual_channel
                && header.data_type == self.cfg.data_type
            {
                if !crc_ok {
                    self.stats.crc_errors += 1;
                }
                Self::land_line(
                    &self.cfg,
                    &mut self.ring,
                    &mut self.frame,
                    &self.staging[payload_start..payload_end],
                    crc_ok,
                );
            } else {
                self.stats.foreign_packets += 1;
            }
            pos += total;
        }
        self.staging.drain(..pos);
        self.stats.frames += published as u64;
        published
    }

    fn now_ns(&self) -> u64 {
        self.epoch.elapsed().as_nanos() as u64
    }

    fn on_short(&mut self, header: PacketHeader) -> bool {
        match header.data_type {
            dt::FRAME_START => {
                let mut published = false;
                if self.frame.is_some() {
                    // Missing Frame End: publish what arrived, flagged as truncated.
                    self.stats.truncated_frames += 1;
                    published = self.finish_frame();
                }
                let ts = self.now_ns();
                let dropping = self.ring.begin().is_none();
                if dropping {
                    self.stats.overruns += 1;
                    self.ring.record_overrun();
                }
                self.frame = Some(InFlight {
                    number: header.word_count,
                    timestamp_ns: ts,
                    line: 0,
                    good: 0,
                    errors: 0,
                    corrected: 0,
                    dropping,
                });
                published
            }
            dt::FRAME_END => {
                if self
                    .frame
                    .as_ref()
                    .is_some_and(|f| f.line < self.cfg.height)
                {
                    self.stats.truncated_frames += 1;
                }
                self.finish_frame()
            }
            dt::LINE_START => {
                // Line numbers are optional in CSI-2; when present, honour them (1-based).
                if let Some(f) = self.frame.as_mut() {
                    if header.word_count > 0 {
                        f.line = header.word_count as u32 - 1;
                    }
                }
                false
            }
            _ => false,
        }
    }

    fn land_line(
        cfg: &Csi2Config,
        ring: &mut RingProducer,
        frame: &mut Option<InFlight>,
        payload: &[u8],
        crc_ok: bool,
    ) {
        let Some(f) = frame.as_mut() else {
            return; // line outside a frame
        };
        let lb = cfg.line_bytes();
        if f.line >= cfg.height {
            f.errors += 1;
            return;
        }
        let ok = crc_ok && payload.len() == lb;
        if !f.dropping {
            if let Some(slot) = ring.current() {
                let off = f.line as usize * lb;
                let n = payload.len().min(lb).min(slot.len().saturating_sub(off));
                slot[off..off + n].copy_from_slice(&payload[..n]);
            }
        }
        if ok {
            f.good += 1;
        } else {
            f.errors += 1;
        }
        f.line += 1;
    }

    fn finish_frame(&mut self) -> bool {
        let Some(f) = self.frame.take() else {
            return false;
        };
        if f.dropping {
            return false;
        }
        let meta = FrameMeta {
            seq: f.number as u64,
            timestamp_ns: f.timestamp_ns,
            len: self.cfg.frame_bytes() as u32,
            width: self.cfg.width,
            height: self.cfg.height,
            format: self.cfg.data_type as u32,
            units_ok: f.good,
            units_expected: self.cfg.height,
            corrected: f.corrected,
            errors: f.errors + self.cfg.height.saturating_sub(f.line),
        };
        self.ring.commit(meta)
    }
}

/// Synthetic CSI-2 transmitter: emits a moving RAW10/RAW8 test pattern exactly as a sensor would
/// put it on the wire, so the full receive path can be exercised without hardware.
pub struct Csi2Generator {
    cfg: Csi2Config,
    frame_number: u16,
}

impl Csi2Generator {
    pub fn new(cfg: Csi2Config) -> Self {
        Self {
            cfg,
            frame_number: 0,
        }
    }

    /// Pixel value of the test pattern at `(x, y)` in frame `n` (10-bit range).
    pub fn pattern(n: u16, x: u32, y: u32) -> u16 {
        ((x.wrapping_mul(3) + y.wrapping_mul(5) + n as u32 * 7) & 0x3FF) as u16
    }

    /// Appends one complete frame (FS, `height` long packets, FE) to `out`.
    pub fn emit_frame(&mut self, out: &mut Vec<u8>) {
        self.frame_number = self.frame_number.wrapping_add(1).max(1);
        let n = self.frame_number;
        let vc = self.cfg.virtual_channel;
        encode_short(vc, dt::FRAME_START, n, out);
        let mut line = Vec::with_capacity(self.cfg.line_bytes());
        let mut px = vec![0u16; self.cfg.width as usize];
        for y in 0..self.cfg.height {
            line.clear();
            for (x, p) in px.iter_mut().enumerate() {
                *p = Self::pattern(n, x as u32, y);
            }
            match self.cfg.data_type {
                dt::RAW10 => pack_raw10(&px, &mut line),
                _ => line.extend(px.iter().map(|&p| (p >> 2) as u8)),
            }
            encode_long(vc, self.cfg.data_type, &line, out);
        }
        encode_short(vc, dt::FRAME_END, n, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dma::DmaRing;

    #[test]
    fn ecc_corrects_every_single_bit_error_and_flags_doubles() {
        let h = PacketHeader {
            virtual_channel: 1,
            data_type: dt::RAW10,
            word_count: 800,
        };
        let h24 = h.header24();
        let ecc = ecc_encode(h24);
        assert_eq!(ecc_check(h24, ecc), (h24, EccStatus::Clean));
        for bit in 0..24 {
            let (fixed, st) = ecc_check(h24 ^ (1 << bit), ecc);
            assert_eq!(fixed, h24);
            assert_eq!(st, EccStatus::CorrectedData(bit as u8));
        }
        for pbit in 0..6 {
            assert_eq!(
                ecc_check(h24, ecc ^ (1 << pbit)).1,
                EccStatus::CorrectedParity
            );
        }
        for a in 0..24 {
            for b in (a + 1)..24 {
                let (_, st) = ecc_check(h24 ^ (1 << a) ^ (1 << b), ecc);
                assert_eq!(st, EccStatus::Uncorrectable, "bits {a},{b}");
            }
        }
    }

    #[test]
    fn raw10_and_raw12_round_trip() {
        let px: Vec<u16> = (0..16).map(|i| (i * 67 + 3) & 0x3FF).collect();
        let mut packed = Vec::new();
        pack_raw10(&px, &mut packed);
        assert_eq!(packed.len(), 20);
        let mut out = vec![0u16; 16];
        assert_eq!(unpack_raw10(&packed, &mut out), 16);
        assert_eq!(out, px);

        let raw12 = [0xAB, 0xCD, 0x21];
        let mut two = [0u16; 2];
        unpack_raw12(&raw12, &mut two);
        assert_eq!(two, [0xAB1, 0xCD2]);
    }

    fn cfg() -> Csi2Config {
        Csi2Config {
            virtual_channel: 0,
            data_type: dt::RAW10,
            width: 64,
            height: 16,
        }
    }

    #[test]
    fn depacketizes_frames_into_dma_ring_in_arbitrary_chunks() {
        let (tx, mut rx) = DmaRing::with_capacity(4, cfg().frame_bytes()).unwrap();
        let mut recv = Csi2Receiver::new(cfg(), tx);
        let mut gen = Csi2Generator::new(cfg());
        let mut wire = Vec::new();
        gen.emit_frame(&mut wire);
        gen.emit_frame(&mut wire);
        // Interleave a foreign virtual channel packet.
        encode_long(2, dt::RAW8, &[1, 2, 3, 4], &mut wire);
        let mut published = 0;
        for chunk in wire.chunks(37) {
            published += recv.push(chunk);
        }
        assert_eq!(published, 2);
        assert_eq!(recv.stats().foreign_packets, 1);
        for n in 1..=2u16 {
            let lease = rx.try_lease().unwrap();
            let m = *lease.meta();
            assert_eq!(m.seq, n as u64);
            assert_eq!(m.integrity(), 1.0);
            let mut px = vec![0u16; 64];
            let lb = cfg().line_bytes();
            unpack_raw10(&lease.data()[5 * lb..6 * lb], &mut px);
            assert_eq!(px[10], Csi2Generator::pattern(n, 10, 5));
        }
    }

    #[test]
    fn header_bit_flips_are_corrected_and_payload_errors_lower_confidence() {
        let (tx, mut rx) = DmaRing::with_capacity(2, cfg().frame_bytes()).unwrap();
        let mut recv = Csi2Receiver::new(cfg(), tx);
        let mut wire = Vec::new();
        Csi2Generator::new(cfg()).emit_frame(&mut wire);
        let lb = cfg().line_bytes();
        let pkt = 4 + lb + 2;
        // Flip one word-count bit in the header of line 0 (ECC must repair it) ...
        wire[4 + 1] ^= 0x04;
        // ... and corrupt a payload byte of line 3 (CRC must catch it).
        wire[4 + 3 * pkt + 4 + 10] ^= 0xFF;
        assert_eq!(recv.push(&wire), 1);
        let st = recv.stats();
        assert_eq!(st.ecc_corrected, 1);
        assert_eq!(st.crc_errors, 1);
        let lease = rx.try_lease().unwrap();
        assert_eq!(lease.meta().units_ok, 15);
        assert!((lease.meta().integrity() - 15.0 / 16.0).abs() < 1e-12);
    }

    #[test]
    fn missing_frame_end_is_published_as_truncated() {
        let (tx, mut rx) = DmaRing::with_capacity(4, cfg().frame_bytes()).unwrap();
        let mut recv = Csi2Receiver::new(cfg(), tx);
        let mut gen = Csi2Generator::new(cfg());
        let mut first = Vec::new();
        gen.emit_frame(&mut first);
        first.truncate(first.len() - 4 - 2 * (4 + cfg().line_bytes() + 2)); // drop FE + 2 lines
        let mut second = Vec::new();
        gen.emit_frame(&mut second);
        recv.push(&first);
        assert_eq!(recv.push(&second), 2);
        assert_eq!(recv.stats().truncated_frames, 1);
        let lease = rx.try_lease().unwrap();
        assert_eq!(lease.meta().units_ok, 14);
    }
}
