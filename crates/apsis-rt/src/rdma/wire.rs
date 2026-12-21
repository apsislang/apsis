//! RoCEv2 / InfiniBand transport-layer packets.
//!
//! Implements the IBA reliable-connected (RC) base transport header (BTH) and the RDMA extended
//! transport header (RETH), ACK extended transport header (AETH) and immediate data (ImmDt), all
//! big-endian as on the wire, plus the 32-bit invariant CRC (ICRC):
//!
//! * **RoCEv2** ([`encode_rocev2`] / [`decode_rocev2`]): the transport bytes are the UDP payload
//!   (destination port 4791). The ICRC covers 8 bytes of `0xFF` in place of the LRH, then the
//!   IPv4 header with ToS, TTL and header checksum masked to ones, the UDP header with its
//!   checksum masked, the BTH with its reserved byte (`FECN`/`BECN`) masked, and the payload.
//!   [`rocev2_ethernet_frame`] wraps the transport bytes in Ethernet II + IPv4 + UDP for raw
//!   sockets or NIC TX rings. User-space sockets cannot see the IP header the kernel writes, so
//!   software endpoints compute the ICRC over a canonical header (ID 0, DF set) that is
//!   bit-identical to the masked real header [`rocev2_ethernet_frame`] emits.
//! * **InfiniBand** ([`encode_ib`] / [`decode_ib`]): local route header (LRH) + transport bytes +
//!   ICRC (LRH VL masked) + 16-bit variant CRC (VCRC).

use crate::crc::{crc16_ib_vcrc, crc32_update};

pub const ROCEV2_UDP_PORT: u16 = 4791;
pub const DEFAULT_PKEY: u16 = 0xFFFF;

/// RC transport opcodes (IBA Vol. 1, Table 38; transport prefix `000`).
pub mod opcode {
    pub const SEND_FIRST: u8 = 0x00;
    pub const SEND_MIDDLE: u8 = 0x01;
    pub const SEND_LAST: u8 = 0x02;
    pub const SEND_LAST_IMM: u8 = 0x03;
    pub const SEND_ONLY: u8 = 0x04;
    pub const SEND_ONLY_IMM: u8 = 0x05;
    pub const WRITE_FIRST: u8 = 0x06;
    pub const WRITE_MIDDLE: u8 = 0x07;
    pub const WRITE_LAST: u8 = 0x08;
    pub const WRITE_LAST_IMM: u8 = 0x09;
    pub const WRITE_ONLY: u8 = 0x0A;
    pub const WRITE_ONLY_IMM: u8 = 0x0B;
    pub const READ_REQUEST: u8 = 0x0C;
    pub const ACK: u8 = 0x11;

    pub fn has_reth(op: u8) -> bool {
        matches!(op, WRITE_FIRST | WRITE_ONLY | WRITE_ONLY_IMM | READ_REQUEST)
    }
    pub fn has_imm(op: u8) -> bool {
        matches!(
            op,
            SEND_LAST_IMM | SEND_ONLY_IMM | WRITE_LAST_IMM | WRITE_ONLY_IMM
        )
    }
    pub fn has_aeth(op: u8) -> bool {
        matches!(op, ACK | 0x0D | 0x0F | 0x10)
    }
    pub fn name(op: u8) -> &'static str {
        match op {
            SEND_FIRST => "SEND_FIRST",
            SEND_MIDDLE => "SEND_MIDDLE",
            SEND_LAST => "SEND_LAST",
            SEND_LAST_IMM => "SEND_LAST_WITH_IMMEDIATE",
            SEND_ONLY => "SEND_ONLY",
            SEND_ONLY_IMM => "SEND_ONLY_WITH_IMMEDIATE",
            WRITE_FIRST => "RDMA_WRITE_FIRST",
            WRITE_MIDDLE => "RDMA_WRITE_MIDDLE",
            WRITE_LAST => "RDMA_WRITE_LAST",
            WRITE_LAST_IMM => "RDMA_WRITE_LAST_WITH_IMMEDIATE",
            WRITE_ONLY => "RDMA_WRITE_ONLY",
            WRITE_ONLY_IMM => "RDMA_WRITE_ONLY_WITH_IMMEDIATE",
            READ_REQUEST => "RDMA_READ_REQUEST",
            ACK => "ACKNOWLEDGE",
            _ => "UNSUPPORTED",
        }
    }
}

/// AETH syndromes.
pub mod syndrome {
    /// ACK with the credit field set to "invalid" (no end-to-end flow control).
    pub const ACK: u8 = 0x1F;
    /// Receiver-not-ready NAK (`001` + 5-bit timer).
    pub const RNR_NAK: u8 = 0x20 | 0x0E;
    pub const NAK_PSN_SEQ_ERROR: u8 = 0x60;
    pub const NAK_INVALID_REQUEST: u8 = 0x61;
    pub const NAK_REMOTE_ACCESS: u8 = 0x62;
    pub const NAK_REMOTE_OP: u8 = 0x63;

    pub fn kind(s: u8) -> u8 {
        s >> 5
    }
}

/// Base transport header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bth {
    pub opcode: u8,
    pub solicited: bool,
    pub mig_req: bool,
    pub pad: u8,
    pub tver: u8,
    pub pkey: u16,
    pub fecn: bool,
    pub becn: bool,
    pub dest_qp: u32,
    pub ack_req: bool,
    pub psn: u32,
}

impl Bth {
    pub fn new(opcode: u8, dest_qp: u32, psn: u32) -> Self {
        Self {
            opcode,
            solicited: false,
            mig_req: true,
            pad: 0,
            tver: 0,
            pkey: DEFAULT_PKEY,
            fecn: false,
            becn: false,
            dest_qp: dest_qp & 0xFF_FFFF,
            ack_req: false,
            psn: psn & 0xFF_FFFF,
        }
    }

    fn write(&self, out: &mut Vec<u8>) {
        out.push(self.opcode);
        out.push(
            (self.solicited as u8) << 7
                | (self.mig_req as u8) << 6
                | (self.pad & 0x3) << 4
                | (self.tver & 0xF),
        );
        out.extend_from_slice(&self.pkey.to_be_bytes());
        out.push((self.fecn as u8) << 7 | (self.becn as u8) << 6);
        out.extend_from_slice(&(self.dest_qp & 0xFF_FFFF).to_be_bytes()[1..]);
        out.push((self.ack_req as u8) << 7);
        out.extend_from_slice(&(self.psn & 0xFF_FFFF).to_be_bytes()[1..]);
    }

    fn read(b: &[u8]) -> Self {
        Self {
            opcode: b[0],
            solicited: b[1] & 0x80 != 0,
            mig_req: b[1] & 0x40 != 0,
            pad: b[1] >> 4 & 0x3,
            tver: b[1] & 0xF,
            pkey: u16::from_be_bytes([b[2], b[3]]),
            fecn: b[4] & 0x80 != 0,
            becn: b[4] & 0x40 != 0,
            dest_qp: u32::from_be_bytes([0, b[5], b[6], b[7]]),
            ack_req: b[8] & 0x80 != 0,
            psn: u32::from_be_bytes([0, b[9], b[10], b[11]]),
        }
    }
}

/// RDMA extended transport header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Reth {
    pub va: u64,
    pub rkey: u32,
    pub dma_len: u32,
}

/// ACK extended transport header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Aeth {
    pub syndrome: u8,
    pub msn: u32,
}

/// All transport headers of one packet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Headers {
    pub bth: Bth,
    pub reth: Option<Reth>,
    pub aeth: Option<Aeth>,
    pub imm: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WireError {
    Truncated,
    BadIcrc { expected: u32, got: u32 },
    BadVcrc,
    BadLrh,
    MissingHeader(&'static str),
}

impl std::fmt::Display for WireError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Truncated => write!(f, "packet truncated"),
            Self::BadIcrc { expected, got } => {
                write!(
                    f,
                    "ICRC mismatch: computed {expected:#010x}, packet carries {got:#010x}"
                )
            }
            Self::BadVcrc => write!(f, "InfiniBand VCRC mismatch"),
            Self::BadLrh => write!(f, "malformed InfiniBand LRH"),
            Self::MissingHeader(h) => write!(f, "opcode requires a {h} header"),
        }
    }
}

impl std::error::Error for WireError {}

/// Addressing needed to compute a RoCEv2 ICRC.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IcrcCtx {
    pub src_ip: [u8; 4],
    pub dst_ip: [u8; 4],
    pub src_port: u16,
    pub dst_port: u16,
}

/// Writes BTH..pad (everything before the ICRC). Returns the BTH offset.
fn write_transport(h: &Headers, payload: &[u8], out: &mut Vec<u8>) -> Result<(), WireError> {
    let mut bth = h.bth;
    bth.pad = ((4 - payload.len() % 4) % 4) as u8;
    bth.write(out);
    if opcode::has_reth(bth.opcode) {
        let r = h.reth.ok_or(WireError::MissingHeader("RETH"))?;
        out.extend_from_slice(&r.va.to_be_bytes());
        out.extend_from_slice(&r.rkey.to_be_bytes());
        out.extend_from_slice(&r.dma_len.to_be_bytes());
    }
    if opcode::has_aeth(bth.opcode) {
        let a = h.aeth.ok_or(WireError::MissingHeader("AETH"))?;
        out.push(a.syndrome);
        out.extend_from_slice(&(a.msn & 0xFF_FFFF).to_be_bytes()[1..]);
    }
    if opcode::has_imm(bth.opcode) {
        out.extend_from_slice(
            &h.imm
                .ok_or(WireError::MissingHeader("ImmDt"))?
                .to_be_bytes(),
        );
    }
    out.extend_from_slice(payload);
    out.extend(std::iter::repeat_n(0u8, bth.pad as usize));
    Ok(())
}

/// Parses BTH..pad, returning the headers and the payload slice.
fn read_transport(t: &[u8]) -> Result<(Headers, &[u8]), WireError> {
    if t.len() < 12 {
        return Err(WireError::Truncated);
    }
    let bth = Bth::read(t);
    let mut o = 12;
    let need = |n: usize, o: &mut usize| -> Result<std::ops::Range<usize>, WireError> {
        if t.len() < *o + n {
            return Err(WireError::Truncated);
        }
        let r = *o..*o + n;
        *o += n;
        Ok(r)
    };
    let reth = if opcode::has_reth(bth.opcode) {
        let r = &t[need(16, &mut o)?];
        Some(Reth {
            va: u64::from_be_bytes(r[0..8].try_into().unwrap_or([0; 8])),
            rkey: u32::from_be_bytes([r[8], r[9], r[10], r[11]]),
            dma_len: u32::from_be_bytes([r[12], r[13], r[14], r[15]]),
        })
    } else {
        None
    };
    let aeth = if opcode::has_aeth(bth.opcode) {
        let r = &t[need(4, &mut o)?];
        Some(Aeth {
            syndrome: r[0],
            msn: u32::from_be_bytes([0, r[1], r[2], r[3]]),
        })
    } else {
        None
    };
    let imm = if opcode::has_imm(bth.opcode) {
        let r = &t[need(4, &mut o)?];
        Some(u32::from_be_bytes([r[0], r[1], r[2], r[3]]))
    } else {
        None
    };
    let pad = bth.pad as usize;
    if t.len() < o + pad {
        return Err(WireError::Truncated);
    }
    Ok((
        Headers {
            bth,
            reth,
            aeth,
            imm,
        },
        &t[o..t.len() - pad],
    ))
}

/// Canonical IPv4 + UDP header for a transport payload of `transport_len` bytes (incl. ICRC).
fn ipv4_udp_header(ctx: &IcrcCtx, transport_len: usize, tos: u8, ttl: u8) -> [u8; 28] {
    let udp_len = (8 + transport_len) as u16;
    let ip_len = 20 + udp_len;
    let mut h = [0u8; 28];
    h[0] = 0x45;
    h[1] = tos;
    h[2..4].copy_from_slice(&ip_len.to_be_bytes());
    // ID 0, flags DF.
    h[6] = 0x40;
    h[8] = ttl;
    h[9] = 17; // UDP
    h[12..16].copy_from_slice(&ctx.src_ip);
    h[16..20].copy_from_slice(&ctx.dst_ip);
    let mut sum = 0u32;
    for w in h[..20].chunks_exact(2) {
        sum += u16::from_be_bytes([w[0], w[1]]) as u32;
    }
    while sum >> 16 != 0 {
        sum = (sum & 0xFFFF) + (sum >> 16);
    }
    h[10..12].copy_from_slice(&(!(sum as u16)).to_be_bytes());
    h[20..22].copy_from_slice(&ctx.src_port.to_be_bytes());
    h[22..24].copy_from_slice(&ctx.dst_port.to_be_bytes());
    h[24..26].copy_from_slice(&udp_len.to_be_bytes());
    // UDP checksum 0 (optional for IPv4; RoCEv2 relies on the ICRC).
    h
}

/// RoCEv2 ICRC over an IPv4/UDP header (masked here) and transport bytes without ICRC.
fn rocev2_icrc(ip_udp: &[u8; 28], transport_wo_icrc: &[u8]) -> u32 {
    let mut masked = *ip_udp;
    masked[1] = 0xFF; // ToS (DSCP + ECN)
    masked[8] = 0xFF; // TTL
    masked[10] = 0xFF; // IPv4 header checksum
    masked[11] = 0xFF;
    masked[26] = 0xFF; // UDP checksum
    masked[27] = 0xFF;
    let mut crc = crc32_update(!0, &[0xFF; 8]); // LRH stand-in
    crc = crc32_update(crc, &masked);
    crc = crc32_update(crc, &transport_wo_icrc[..4]);
    crc = crc32_update(crc, &[0xFF]); // BTH resv8a / FECN / BECN
    crc = crc32_update(crc, &transport_wo_icrc[5..]);
    !crc
}

/// Encodes RoCEv2 transport bytes (the UDP payload) into `out`.
pub fn encode_rocev2(
    ctx: &IcrcCtx,
    h: &Headers,
    payload: &[u8],
    out: &mut Vec<u8>,
) -> Result<(), WireError> {
    out.clear();
    write_transport(h, payload, out)?;
    let hdr = ipv4_udp_header(ctx, out.len() + 4, 0, 64);
    let icrc = rocev2_icrc(&hdr, out);
    out.extend_from_slice(&icrc.to_le_bytes());
    Ok(())
}

/// Verifies the ICRC of RoCEv2 transport bytes and parses them.
pub fn decode_rocev2<'a>(ctx: &IcrcCtx, t: &'a [u8]) -> Result<(Headers, &'a [u8]), WireError> {
    if t.len() < 16 {
        return Err(WireError::Truncated);
    }
    let (body, icrc_bytes) = t.split_at(t.len() - 4);
    let got = u32::from_le_bytes([icrc_bytes[0], icrc_bytes[1], icrc_bytes[2], icrc_bytes[3]]);
    let hdr = ipv4_udp_header(ctx, t.len(), 0, 64);
    let expected = rocev2_icrc(&hdr, body);
    if expected != got {
        return Err(WireError::BadIcrc { expected, got });
    }
    read_transport(body)
}

/// Wraps RoCEv2 transport bytes in Ethernet II + IPv4 (DSCP 26, ECT(0), TTL 64) + UDP, ready for
/// a raw socket or a NIC transmit ring. The ICRC already in `transport` stays valid because every
/// field that differs from the canonical header is masked.
pub fn rocev2_ethernet_frame(
    dst_mac: [u8; 6],
    src_mac: [u8; 6],
    ctx: &IcrcCtx,
    transport: &[u8],
) -> Vec<u8> {
    let mut f = Vec::with_capacity(14 + 28 + transport.len());
    f.extend_from_slice(&dst_mac);
    f.extend_from_slice(&src_mac);
    f.extend_from_slice(&0x0800u16.to_be_bytes());
    let tos = 26 << 2 | 0b10;
    f.extend_from_slice(&ipv4_udp_header(ctx, transport.len(), tos, 64));
    f.extend_from_slice(transport);
    f
}

/// Recomputes the ICRC of a full RoCEv2 Ethernet frame from its real headers.
pub fn rocev2_frame_icrc_ok(frame: &[u8]) -> bool {
    if frame.len() < 14 + 28 + 16 {
        return false;
    }
    let mut hdr = [0u8; 28];
    hdr.copy_from_slice(&frame[14..42]);
    let transport = &frame[42..];
    let (body, icrc) = transport.split_at(transport.len() - 4);
    rocev2_icrc(&hdr, body) == u32::from_le_bytes([icrc[0], icrc[1], icrc[2], icrc[3]])
}

/// InfiniBand local route header fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Lrh {
    pub vl: u8,
    pub sl: u8,
    pub dlid: u16,
    pub slid: u16,
}

/// Encodes a native InfiniBand link packet: LRH + transport + ICRC + VCRC.
pub fn encode_ib(lrh: &Lrh, h: &Headers, payload: &[u8]) -> Result<Vec<u8>, WireError> {
    let mut t = Vec::with_capacity(payload.len() + 32);
    write_transport(h, payload, &mut t)?;
    let words = (8 + t.len() + 4) / 4;
    let mut p = Vec::with_capacity(8 + t.len() + 6);
    p.push((lrh.vl & 0xF) << 4); // LVer 0
    p.push((lrh.sl & 0xF) << 4 | 0b10); // LNH = IBA local (BTH follows)
    p.extend_from_slice(&lrh.dlid.to_be_bytes());
    p.extend_from_slice(&((words as u16) & 0x7FF).to_be_bytes());
    p.extend_from_slice(&lrh.slid.to_be_bytes());
    p.extend_from_slice(&t);
    let icrc = ib_icrc(&p);
    p.extend_from_slice(&icrc.to_le_bytes());
    let vcrc = crc16_ib_vcrc(&p);
    p.extend_from_slice(&vcrc.to_le_bytes());
    Ok(p)
}

fn ib_icrc(lrh_and_transport: &[u8]) -> u32 {
    let mut lrh = [0u8; 8];
    lrh.copy_from_slice(&lrh_and_transport[..8]);
    lrh[0] |= 0xF0; // VL masked
    let t = &lrh_and_transport[8..];
    let mut crc = crc32_update(!0, &lrh);
    crc = crc32_update(crc, &t[..4]);
    crc = crc32_update(crc, &[0xFF]);
    crc = crc32_update(crc, &t[5..]);
    !crc
}

/// Verifies VCRC and ICRC of a native InfiniBand packet and parses it.
pub fn decode_ib(p: &[u8]) -> Result<(Lrh, Headers, &[u8]), WireError> {
    if p.len() < 8 + 12 + 6 {
        return Err(WireError::Truncated);
    }
    let (body, vcrc) = p.split_at(p.len() - 2);
    if crc16_ib_vcrc(body) != u16::from_le_bytes([vcrc[0], vcrc[1]]) {
        return Err(WireError::BadVcrc);
    }
    let (lt, icrc) = body.split_at(body.len() - 4);
    let got = u32::from_le_bytes([icrc[0], icrc[1], icrc[2], icrc[3]]);
    let expected = ib_icrc(lt);
    if got != expected {
        return Err(WireError::BadIcrc { expected, got });
    }
    if lt[1] & 0x3 != 0b10
        || (u16::from_be_bytes([lt[4], lt[5]]) & 0x7FF) as usize * 4 != body.len()
    {
        return Err(WireError::BadLrh);
    }
    let lrh = Lrh {
        vl: lt[0] >> 4,
        sl: lt[1] >> 4,
        dlid: u16::from_be_bytes([lt[2], lt[3]]),
        slid: u16::from_be_bytes([lt[6], lt[7]]),
    };
    let (h, payload) = read_transport(&lt[8..])?;
    Ok((lrh, h, payload))
}

/// Signed distance between two 24-bit PSNs (`a - b`), in `[-2^23, 2^23)`.
pub fn psn_diff(a: u32, b: u32) -> i32 {
    ((a.wrapping_sub(b) << 8) as i32) >> 8
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx() -> IcrcCtx {
        IcrcCtx {
            src_ip: [192, 168, 1, 10],
            dst_ip: [192, 168, 1, 20],
            src_port: 49_200,
            dst_port: ROCEV2_UDP_PORT,
        }
    }

    fn write_only_imm() -> Headers {
        let mut bth = Bth::new(opcode::WRITE_ONLY_IMM, 0x12_3456, 0xFF_FFFE);
        bth.ack_req = true;
        Headers {
            bth,
            reth: Some(Reth {
                va: 0x0000_7F00_DEAD_B000,
                rkey: 0xCAFE_0001,
                dma_len: 7,
            }),
            aeth: None,
            imm: Some(0xA5A5_0003),
        }
    }

    #[test]
    fn rocev2_round_trip_with_padding_and_icrc() {
        let h = write_only_imm();
        let mut t = Vec::new();
        encode_rocev2(&ctx(), &h, b"payload", &mut t).unwrap();
        // BTH 12 + RETH 16 + ImmDt 4 + 7 payload + 1 pad + 4 ICRC
        assert_eq!(t.len(), 44);
        assert_eq!(t[0], opcode::WRITE_ONLY_IMM);
        assert_eq!(&t[5..8], &[0x12, 0x34, 0x56]);
        let (got, payload) = decode_rocev2(&ctx(), &t).unwrap();
        assert_eq!(payload, b"payload");
        assert_eq!(got.reth, h.reth);
        assert_eq!(got.imm, h.imm);
        assert_eq!(got.bth.pad, 1);
        assert!(got.bth.ack_req);
        assert_eq!(got.bth.psn, 0xFF_FFFE);

        // ECN marking by a switch (BTH FECN) must not break the ICRC; a payload flip must.
        let mut ecn = t.clone();
        ecn[4] |= 0x80;
        assert!(decode_rocev2(&ctx(), &ecn).is_ok());
        let mut bad = t.clone();
        bad[33] ^= 1;
        assert!(matches!(
            decode_rocev2(&ctx(), &bad),
            Err(WireError::BadIcrc { .. })
        ));
        // A different source address changes the pseudo-header and therefore the ICRC.
        let mut other = ctx();
        other.src_ip[3] = 11;
        assert!(decode_rocev2(&other, &t).is_err());
    }

    #[test]
    fn ethernet_frame_icrc_survives_dscp_ttl_and_checksum_rewrites() {
        let mut t = Vec::new();
        encode_rocev2(&ctx(), &write_only_imm(), b"abc", &mut t).unwrap();
        let mut frame = rocev2_ethernet_frame([2; 6], [4; 6], &ctx(), &t);
        assert_eq!(&frame[12..14], &[0x08, 0x00]);
        assert_eq!(u16::from_be_bytes([frame[36], frame[37]]), ROCEV2_UDP_PORT);
        assert!(rocev2_frame_icrc_ok(&frame));
        // A router decrements TTL and rewrites the checksum; a switch remarks DSCP.
        frame[14 + 8] = 63;
        frame[14 + 10] ^= 0x13;
        frame[14 + 1] = 0x00;
        assert!(rocev2_frame_icrc_ok(&frame));
        frame[14 + 12] ^= 1; // source IP is covered
        assert!(!rocev2_frame_icrc_ok(&frame));
    }

    #[test]
    fn infiniband_lrh_icrc_vcrc_round_trip() {
        let lrh = Lrh {
            vl: 0,
            sl: 3,
            dlid: 0x0042,
            slid: 0x0017,
        };
        let ack = Headers {
            bth: Bth::new(opcode::ACK, 0x11, 77),
            reth: None,
            aeth: Some(Aeth {
                syndrome: syndrome::ACK,
                msn: 5,
            }),
            imm: None,
        };
        let p = encode_ib(&lrh, &ack, &[]).unwrap();
        assert_eq!(p.len(), 8 + 12 + 4 + 4 + 2);
        let (l2, h2, pl) = decode_ib(&p).unwrap();
        assert_eq!(l2, lrh);
        assert_eq!(h2.aeth, ack.aeth);
        assert!(pl.is_empty());
        // VL is masked out of the ICRC but covered by the VCRC.
        let mut vl = p.clone();
        vl[0] = 0x70;
        assert_eq!(decode_ib(&vl).unwrap_err(), WireError::BadVcrc);
    }

    #[test]
    fn psn_arithmetic_wraps_at_24_bits() {
        assert_eq!(psn_diff(0, 0xFF_FFFF), 1);
        assert_eq!(psn_diff(0xFF_FFFF, 0), -1);
        assert_eq!(psn_diff(10, 3), 7);
    }
}
