//! `@perceive` source binding: resolves a function's `source:` to a concrete driver, captures
//! frames into a DMA ring, and wraps each leased frame as an epistemic `Claim[Frame]`.
//!
//! Source specs:
//!
//! | Spec | Driver |
//! |------|--------|
//! | `sim:csi2[?width=W&height=H&dt=raw10&vc=0&errors=1]` | Synthetic CSI-2 sensor → [`Csi2Receiver`] → ring |
//! | `csi2:<file>[?width=..&height=..&dt=..]` | Replays a captured CSI-2 byte stream |
//! | `v4l2:/dev/videoN[?width=..&height=..&fourcc=YUYV]` | Linux V4L2 `MMAP` (kernel DMA buffers) |
//! | `udp:<ip>:<port>` | Velodyne VLP-16 datagrams → [`LidarAssembler`] → ring |
//! | `sim:lidar` | Synthetic VLP-16 rotation stream |
//!
//! Bare `@perceive(source: "...")` names (`csi_cam0`, `lidar0`, ...) resolve through
//! [`resolve_alias`].

use crate::csi2::{dt, Csi2Config, Csi2Generator, Csi2Receiver};
use crate::dma::{DmaRing, FrameMeta};
use crate::lidar::{LidarAssembler, LidarScan, LidarUdpSource, Vlp16Builder, VLP16_PACKET_LEN};
use crate::v4l2::{fourcc, V4l2Camera};
use apsis_core::ast::{Expr, Item, Module};
use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::{Duration, Instant};

/// A `@perceive` function found in a module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PerceiveBinding {
    pub fn_name: String,
    pub source: String,
    pub dma: Option<String>,
    pub effects: Vec<String>,
}

/// Collects every `@perceive` function and its `source:` / `dma:` arguments.
pub fn perceive_bindings(module: &Module) -> Vec<PerceiveBinding> {
    let mut out = Vec::new();
    for item in &module.items {
        let Item::FnDecl(f) = item else { continue };
        let Some(attr) = f.attrs.iter().find(|a| a.name == "perceive") else {
            continue;
        };
        let mut source = None;
        let mut dma = None;
        for (k, v) in &attr.args {
            if let Expr::StringLit { value, .. } = v {
                match k.as_deref() {
                    Some("source") | None => source = Some(value.clone()),
                    Some("dma") => dma = Some(value.clone()),
                    _ => {}
                }
            }
        }
        out.push(PerceiveBinding {
            fn_name: f.name.clone(),
            source: source.unwrap_or_else(|| "sim:csi2".to_string()),
            dma,
            effects: f.effects.clone(),
        });
    }
    out
}

/// Maps a logical sensor name to a source spec. With `hardware == false` (the default for
/// `apsis perceive`) logical names resolve to deterministic simulators.
pub fn resolve_alias(name: &str, hardware: bool) -> String {
    if name.contains(':') {
        return name.to_string();
    }
    let lower = name.to_ascii_lowercase();
    let index: u32 = lower
        .trim_start_matches(|c: char| !c.is_ascii_digit())
        .parse()
        .unwrap_or(0);
    let is_lidar = lower.contains("lidar") || lower.contains("vlp");
    match (is_lidar, hardware) {
        (true, true) => format!("udp:0.0.0.0:{}", 2368 + index),
        (true, false) => "sim:lidar".to_string(),
        (false, true) => format!("v4l2:/dev/video{index}"),
        (false, false) => "sim:csi2".to_string(),
    }
}

/// Parsed sensor source.
#[derive(Debug, Clone, PartialEq)]
pub enum SensorSource {
    SimCsi2 {
        cfg: Csi2Config,
        inject_errors: bool,
    },
    ReplayCsi2 {
        path: PathBuf,
        cfg: Csi2Config,
    },
    V4l2 {
        path: PathBuf,
        width: u32,
        height: u32,
        fourcc: u32,
    },
    LidarUdp {
        addr: SocketAddr,
    },
    SimLidar,
}

fn parse_query(q: &str) -> BTreeMap<String, String> {
    q.split('&')
        .filter(|kv| !kv.is_empty())
        .map(|kv| match kv.split_once('=') {
            Some((k, v)) => (k.to_string(), v.to_string()),
            None => (kv.to_string(), "1".to_string()),
        })
        .collect()
}

fn csi2_cfg(q: &BTreeMap<String, String>) -> Result<Csi2Config, String> {
    let num = |k: &str, d: u32| -> Result<u32, String> {
        q.get(k)
            .map(|v| {
                v.parse::<u32>()
                    .map_err(|_| format!("`{k}={v}` is not a number"))
            })
            .unwrap_or(Ok(d))
    };
    let data_type = match q.get("dt").map(String::as_str).unwrap_or("raw10") {
        "raw8" => dt::RAW8,
        "raw10" => dt::RAW10,
        "raw12" => dt::RAW12,
        "yuv422" => dt::YUV422_8BIT,
        "rgb888" => dt::RGB888,
        other => return Err(format!("unsupported CSI-2 data type `{other}`")),
    };
    let cfg = Csi2Config {
        virtual_channel: num("vc", 0)? as u8 & 0x3,
        data_type,
        width: num("width", 640)?,
        height: num("height", 480)?,
    };
    if crate::csi2::line_bytes(cfg.data_type, cfg.width).is_none() {
        return Err(format!(
            "width {} does not pack evenly for this data type",
            cfg.width
        ));
    }
    Ok(cfg)
}

impl SensorSource {
    pub fn parse(spec: &str) -> Result<Self, String> {
        let (head, query) = spec.split_once('?').unwrap_or((spec, ""));
        let q = parse_query(query);
        let (scheme, rest) = head.split_once(':').ok_or_else(|| {
            format!("sensor source `{spec}` needs a scheme (sim:, csi2:, v4l2:, udp:)")
        })?;
        match scheme {
            "sim" if rest == "csi2" || rest == "camera" => Ok(Self::SimCsi2 {
                cfg: csi2_cfg(&q)?,
                inject_errors: q.contains_key("errors"),
            }),
            "sim" if rest == "lidar" => Ok(Self::SimLidar),
            "csi2" => Ok(Self::ReplayCsi2 {
                path: PathBuf::from(rest),
                cfg: csi2_cfg(&q)?,
            }),
            "v4l2" => {
                let code = q.get("fourcc").map(String::as_str).unwrap_or("YUYV");
                let bytes: [u8; 4] = code
                    .as_bytes()
                    .try_into()
                    .map_err(|_| format!("fourcc `{code}` must be 4 characters"))?;
                Ok(Self::V4l2 {
                    path: PathBuf::from(rest),
                    width: q.get("width").and_then(|v| v.parse().ok()).unwrap_or(640),
                    height: q.get("height").and_then(|v| v.parse().ok()).unwrap_or(480),
                    fourcc: fourcc(&bytes),
                })
            }
            "udp" => Ok(Self::LidarUdp {
                addr: rest
                    .parse()
                    .map_err(|e| format!("bad LiDAR UDP address `{rest}`: {e}"))?,
            }),
            _ => Err(format!("unknown sensor source `{spec}`")),
        }
    }

    pub fn describe(&self) -> String {
        match self {
            Self::SimCsi2 { cfg, .. } => format!(
                "simulated MIPI CSI-2 sensor VC{} DT 0x{:02X} {}x{}",
                cfg.virtual_channel, cfg.data_type, cfg.width, cfg.height
            ),
            Self::ReplayCsi2 { path, cfg } => format!(
                "CSI-2 replay {} ({}x{} DT 0x{:02X})",
                path.display(),
                cfg.width,
                cfg.height,
                cfg.data_type
            ),
            Self::V4l2 {
                path,
                width,
                height,
                ..
            } => {
                format!("V4L2 MMAP capture {} {width}x{height}", path.display())
            }
            Self::LidarUdp { addr } => format!("Velodyne VLP-16 UDP {addr}"),
            Self::SimLidar => "simulated Velodyne VLP-16 (600 rpm)".to_string(),
        }
    }
}

/// One perceived frame, as the `Claim[Frame]` a `@perceive` function hands to `.verify(...)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameClaim {
    pub meta: FrameMeta,
    /// Integrity-derived confidence in `[0, 1]`.
    pub confidence: f64,
    /// Address of the frame inside the DMA arena (identical to the producer's write address).
    pub arena_addr: usize,
    /// Content check result (pattern match for simulators, point count for LiDAR).
    pub content_ok: bool,
}

impl FrameClaim {
    /// Mirrors `Claim[T].verify(min_confidence)`.
    pub fn verify(&self, min_confidence: f64) -> bool {
        self.confidence >= min_confidence && self.content_ok
    }
}

/// Result of a capture session.
#[derive(Debug, Clone, Default)]
pub struct CaptureReport {
    pub source: String,
    pub claims: Vec<FrameClaim>,
    pub bytes: u64,
    pub elapsed: Duration,
    pub ecc_corrected: u64,
    pub crc_errors: u64,
    pub overruns: u64,
    pub notes: Vec<String>,
}

impl CaptureReport {
    pub fn verified(&self, min_confidence: f64) -> usize {
        self.claims
            .iter()
            .filter(|c| c.verify(min_confidence))
            .count()
    }
}

fn check_sim_pattern(cfg: &Csi2Config, data: &[u8], n: u16) -> bool {
    let lb = cfg.line_bytes();
    let y = cfg.height / 2;
    let line = match data.get(y as usize * lb..(y as usize + 1) * lb) {
        Some(l) => l,
        None => return false,
    };
    let mut px = vec![0u16; cfg.width as usize];
    if cfg.data_type == dt::RAW10 {
        crate::csi2::unpack_raw10(line, &mut px);
        px.iter()
            .enumerate()
            .step_by(7)
            .all(|(x, &p)| p == Csi2Generator::pattern(n, x as u32, y))
    } else {
        line.iter()
            .enumerate()
            .step_by(7)
            .all(|(x, &p)| p == (Csi2Generator::pattern(n, x as u32, y) >> 2) as u8)
    }
}

/// Captures `frames` frames from `source` (bounded by `timeout`).
pub fn capture(
    source: &SensorSource,
    frames: usize,
    timeout: Duration,
) -> Result<CaptureReport, String> {
    let start = Instant::now();
    let mut report = CaptureReport {
        source: source.describe(),
        ..Default::default()
    };
    match source {
        SensorSource::SimCsi2 { cfg, inject_errors } => {
            let (tx, mut rx) =
                DmaRing::with_capacity(4, cfg.frame_bytes()).map_err(|e| e.to_string())?;
            let cfg = *cfg;
            let inject = *inject_errors;
            let producer = std::thread::spawn(move || {
                let mut recv = Csi2Receiver::new(cfg, tx);
                let mut gen = Csi2Generator::new(cfg);
                let mut wire = Vec::with_capacity(cfg.frame_bytes() + 4096);
                let mut sent = 0usize;
                let mut published = 0usize;
                while published < frames && start.elapsed() < timeout {
                    // Back-pressure: a real sensor would overrun; the simulator waits for a slot.
                    loop {
                        let rs = recv.ring_stats();
                        if rs.published - rs.released < rs.slots as u64
                            || start.elapsed() >= timeout
                        {
                            break;
                        }
                        std::thread::sleep(Duration::from_micros(100));
                    }
                    wire.clear();
                    gen.emit_frame(&mut wire);
                    sent += 1;
                    if inject && sent.is_multiple_of(3) {
                        // One header bit flip (ECC repairs it) and one payload hit (CRC flags it).
                        wire[5] ^= 0x10;
                        let pkt = 4 + cfg.line_bytes() + 2;
                        let i = 4 + pkt * (cfg.height as usize / 4) + 8;
                        wire[i] ^= 0x5A;
                    }
                    for chunk in wire.chunks(16 * 1024) {
                        published += recv.push(chunk);
                    }
                }
                recv.stats()
            });
            while report.claims.len() < frames && start.elapsed() < timeout {
                let Some(lease) = rx.lease_timeout(Duration::from_millis(50)) else {
                    if producer.is_finished() && rx.pending() == 0 {
                        break;
                    }
                    continue;
                };
                let meta = *lease.meta();
                let content_ok = check_sim_pattern(&cfg, lease.data(), meta.seq as u16);
                report.bytes += meta.len as u64;
                report.claims.push(FrameClaim {
                    meta,
                    confidence: meta.integrity(),
                    arena_addr: lease.addr(),
                    content_ok,
                });
            }
            let st = producer
                .join()
                .map_err(|_| "CSI-2 producer panicked".to_string())?;
            report.ecc_corrected = st.ecc_corrected;
            report.crc_errors = st.crc_errors;
            report.overruns = st.overruns;
        }
        SensorSource::ReplayCsi2 { path, cfg } => {
            let wire = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
            let (tx, mut rx) = DmaRing::with_capacity(frames.clamp(1, 64), cfg.frame_bytes())
                .map_err(|e| e.to_string())?;
            let mut recv = Csi2Receiver::new(*cfg, tx);
            for chunk in wire.chunks(64 * 1024) {
                recv.push(chunk);
                while let Some(lease) = rx.try_lease() {
                    if report.claims.len() < frames {
                        let meta = *lease.meta();
                        report.bytes += meta.len as u64;
                        report.claims.push(FrameClaim {
                            meta,
                            confidence: meta.integrity(),
                            arena_addr: lease.addr(),
                            content_ok: true,
                        });
                    }
                }
            }
            let st = recv.stats();
            report.ecc_corrected = st.ecc_corrected;
            report.crc_errors = st.crc_errors;
            report.overruns = st.overruns;
        }
        SensorSource::V4l2 {
            path,
            width,
            height,
            fourcc,
        } => {
            let mut cam = V4l2Camera::open(path, *width, *height, *fourcc, 4)
                .map_err(|e| format!("{}: {e}", path.display()))?;
            report.notes.push(format!(
                "driver `{}`, {} MMAP buffers",
                cam.driver(),
                cam.buffer_count()
            ));
            while report.claims.len() < frames && start.elapsed() < timeout {
                let frame = cam
                    .dequeue(Duration::from_millis(500))
                    .map_err(|e| format!("VIDIOC_DQBUF: {e}"))?;
                if let Some(f) = frame {
                    let meta = *f.meta();
                    report.bytes += meta.len as u64;
                    report.claims.push(FrameClaim {
                        meta,
                        confidence: meta.integrity(),
                        arena_addr: f.addr(),
                        content_ok: meta.len > 0,
                    });
                }
            }
        }
        SensorSource::LidarUdp { addr } => {
            let (tx, mut rx) =
                DmaRing::with_capacity(4, 128 * VLP16_PACKET_LEN).map_err(|e| e.to_string())?;
            let mut src =
                LidarUdpSource::bind(*addr, tx).map_err(|e| format!("bind {addr}: {e}"))?;
            src.assembler_mut().expected_per_rotation = 75;
            while report.claims.len() < frames && start.elapsed() < timeout {
                src.poll().map_err(|e| e.to_string())?;
                while let Some(lease) = rx.try_lease() {
                    report.claims.push(lidar_claim(&lease));
                    report.bytes += lease.meta().len as u64;
                }
            }
            report.overruns = src.assembler_mut().stats().overruns;
        }
        SensorSource::SimLidar => {
            let (tx, mut rx) =
                DmaRing::with_capacity(4, 128 * VLP16_PACKET_LEN).map_err(|e| e.to_string())?;
            let producer = std::thread::spawn(move || {
                let mut asm = LidarAssembler::new(tx);
                asm.expected_per_rotation = 75;
                let mut k = 0u32;
                let mut published = 0usize;
                // 75 datagrams x 12 blocks x 40 cdeg = 360 deg; a room with walls 4-9 m away.
                while published < frames && start.elapsed() < timeout {
                    let az = ((k * 480) % 36000) as u16;
                    let pkt = Vlp16Builder::packet(k * 1327, az, 40, |ring, a| {
                        4.0 + 5.0 * ((a as f32 / 36000.0) * std::f32::consts::TAU).sin().abs()
                            + ring as f32 * 0.01
                    });
                    if asm.ingest(&pkt) {
                        published += 1;
                    }
                    k += 1;
                    if k.is_multiple_of(75) {
                        std::thread::sleep(Duration::from_micros(500));
                    }
                }
                asm.stats()
            });
            while report.claims.len() < frames && start.elapsed() < timeout {
                let got = match rx.lease_timeout(Duration::from_millis(50)) {
                    Some(lease) => {
                        report.claims.push(lidar_claim(&lease));
                        report.bytes += lease.meta().len as u64;
                        true
                    }
                    None => false,
                };
                if !got && producer.is_finished() && rx.pending() == 0 {
                    break;
                }
            }
            drop(rx);
            let st = producer
                .join()
                .map_err(|_| "LiDAR producer panicked".to_string())?;
            report.overruns = st.overruns;
        }
    }
    report.elapsed = start.elapsed();
    if report.claims.len() < frames {
        report.notes.push(format!(
            "timed out after {} of {frames} frames",
            report.claims.len()
        ));
    }
    Ok(report)
}

fn lidar_claim(lease: &crate::dma::FrameLease<'_>) -> FrameClaim {
    let meta = *lease.meta();
    let scan = LidarScan::new(lease.data());
    let points = scan.points().count();
    FrameClaim {
        meta,
        confidence: meta.integrity(),
        arena_addr: lease.addr(),
        content_ok: points > 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_bindings_from_example_60() {
        let src = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../examples/60_with_ancilla_perceive_and_stage1_elf.apsis"
        ))
        .unwrap();
        let module = apsis_core::parse_source(&src).unwrap();
        let b = perceive_bindings(&module);
        assert_eq!(b.len(), 1);
        assert_eq!(b[0].fn_name, "sample_lidar_range");
        assert_eq!(b[0].source, "csi_cam0");
        assert_eq!(b[0].dma.as_deref(), Some("unified"));
        assert_eq!(resolve_alias("csi_cam0", false), "sim:csi2");
        assert_eq!(resolve_alias("csi_cam2", true), "v4l2:/dev/video2");
        assert_eq!(resolve_alias("lidar1", true), "udp:0.0.0.0:2369");
    }

    #[test]
    fn simulated_camera_frames_arrive_as_verified_claims() {
        let src = SensorSource::parse("sim:csi2?width=320&height=240&dt=raw10&errors").unwrap();
        let rep = capture(&src, 6, Duration::from_secs(20)).unwrap();
        assert_eq!(rep.claims.len(), 6, "{:?}", rep.notes);
        // Every third frame carries one corrupted line: confidence drops below 1.0 but the
        // header bit flip was repaired by ECC, so the frame still verifies at 0.99.
        assert_eq!(rep.ecc_corrected, 2);
        assert_eq!(rep.crc_errors, 2);
        assert!(rep.claims.iter().all(|c| c.content_ok));
        assert_eq!(rep.verified(0.99), 6);
        assert_eq!(rep.verified(1.0), 4);
        assert!(rep.claims.iter().all(|c| c.arena_addr % 4096 == 0));
    }

    #[test]
    fn simulated_lidar_rotations_arrive_as_claims() {
        let rep = capture(&SensorSource::SimLidar, 3, Duration::from_secs(20)).unwrap();
        assert_eq!(rep.claims.len(), 3, "{:?}", rep.notes);
        assert!(rep.claims.iter().all(|c| c.verify(0.95)));
    }

    #[test]
    fn parses_source_specs() {
        assert!(matches!(
            SensorSource::parse("v4l2:/dev/video0?fourcc=GREY&width=1280").unwrap(),
            SensorSource::V4l2 { width: 1280, .. }
        ));
        assert!(SensorSource::parse("udp:0.0.0.0:2368").is_ok());
        assert!(SensorSource::parse("sim:csi2?width=642&dt=raw10").is_err());
        assert!(SensorSource::parse("nonsense").is_err());
    }
}
