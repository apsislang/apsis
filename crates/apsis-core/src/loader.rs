//! Embedded `std.*` Modular Standard Library & Multi-File Workspace `import` Resolver.
//!
//! Resolves `import std.units.{...}`, `import std.space.{...}`, `import std.quantum.{...}`,
//! `import std.nn.{...}`, `import std.bio.{...}`, and relative workspace `.apsis` modules
//! with deterministic cycle detection and zero external package-registry dependencies.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use crate::ast::{Item, Module};
use crate::diag::{Diagnostic, Span};
use crate::parse_source;

/// Canonical registry of all 28 embedded `std.*` modules: `(path, category, description)`.
pub const STD_MODULES: &[(&str, &str, &str)] = &[
    ("std.core", "Core & Numerics", "Freestanding integer utilities: min, max, abs, sign, clamp, div_ceil, power-of-2 math."),
    ("std.math", "Core & Numerics", "Pure scalar math primitives: abs, clamp, lerp, square, cube, polynomial helpers."),
    ("std.bits", "Core & Numerics", "Bit manipulation, masks, rotations, byte-swap, and hardware bitfield helpers."),
    ("std.simd", "Core & Numerics", "Zero-heap 4-lane scalarized Vec4<f64> vector algebra (splat, scale, FMA, sum, norm)."),
    ("std.units", "Physics & Geometry", "SI dimensional units (m, s, kg, N, J, W, Hz, K, rad, ...) and unit conversion helpers."),
    ("std.space", "Physics & Geometry", "3D coordinate spaces (World, Body, Camera, Lidar, Imu), dot/cross products, angle conversions."),
    ("std.orbit", "Aerospace & Safety", "Orbital mechanics (vis-viva, Hohmann transfer, B-dot detumbling, eclipse power) & CCSDS/CRC-16."),
    ("std.safety", "Aerospace & Safety", "Radiation-hardened TMR voting, Hamming(7,4) ECC, Modbus CRC-16, and watchdog timers."),
    ("std.control", "Aerospace & Safety", "Real-time control loops: PID controller, slew-rate limiter, deadband, and hysteresis."),
    ("std.os", "Systems & Bare Metal", "OS kernel primitives: 4K page alignment, lock-free SPSC ring-buffer math, EDF RTOS scheduler."),
    ("std.arena", "Systems & Bare Metal", "Deterministic region sizing, 8-byte alignment, capacity checks, and utilization metrics."),
    ("std.vec", "Systems & Bare Metal", "Zero-GC growable linear ~Arena buffer helpers: sum, max, min, dot, find, reverse, fill."),
    ("std.sync", "Systems & Bare Metal", "Freestanding synchronization: seqlock consistency, exponential backoff, and barrier checks."),
    ("std.io", "Systems & Bare Metal", "Wire-format framing: ZigZag encoding, LEB128 varint lengths, and RFC 1071 16-bit checksums."),
    ("std.net", "Systems & Bare Metal", "Networking primitives: IPv4 CIDR subnetting, TCP flag masks, and hton16/hton32 byte-order."),
    ("std.dsp", "Systems & Bare Metal", "Real-time digital signal processing: EMA, 3-tap FIR, biquad IIR, RMS, and zero-crossing."),
    ("std.tx", "Data & Distributed", "JADE-inspired deterministic transaction helpers paired with linear ~Tx handles."),
    ("std.db", "Data & Distributed", "Storage engine primitives: 64-bit hash mixer, B-tree fanout, MVCC visibility, WAL & Bloom probes."),
    ("std.arrow", "Data & Distributed", "Columnar memory layout: 64-byte SIMD alignment, validity bitmaps, and slice lengths."),
    ("std.dist", "Data & Distributed", "Distributed consensus & replication: Raft quorum/term checks and CRDT merge primitives."),
    ("std.nn", "AI & Scientific", "Neural network activations, loss primitives, and sub-byte i4/i2 quantization & dequantization."),
    ("std.optim", "AI & Scientific", "Stateless ML optimizers: SGD, Momentum, AdamW, gradient clipping, and warmup schedules."),
    ("std.world", "AI & Scientific", "Physics world-model primitives: spring-damper, contact impulse, Coulomb friction, Verlet, AABB."),
    ("std.quantum", "AI & Scientific", "Quantum circuit helpers, Bloch/phase utilities, and state-vector observables."),
    ("std.crypto", "Security & Domains", "Constant-time primitives (ct_select, ct_eq_mask), NIST FIPS 203 ML-KEM NTT, and ~SecretBuf."),
    ("std.fin", "Security & Domains", "Fixed-point financial math: basis points, compound interest, and fee/risk calculations."),
    ("std.bio", "Security & Domains", "Bioinformatics & genomic helpers paired with 2-bit @literal DNA/RNA sequences."),
    ("std.chem", "Security & Domains", "Cheminformatics: CHNO molecular weight, Lipinski Rule of 5, ideal gas law, and pH/pOH."),
    ("std.ui", "Security & Domains", "Zero-GC native GUI layout, bounding-box hit-testing, RGBA8888 packing, and GPU SDF helpers."),
];

/// Returns built-in Apsis source text for embedded `std.*` modules.
pub fn builtin_std_module(path: &[String]) -> Option<&'static str> {
    let key = path.join(".");
    match key.as_str() {
        "std.units" => Some(
            r#"
            unit m
            unit s
            unit ms
            unit us
            unit kg
            unit A
            unit K
            unit V
            unit W
            unit J
            unit N
            unit Hz
            unit B
            unit rad

            const C_LIGHT: f64 = 299792458.0
            const G_EARTH: f64 = 9.80665
            const KELVIN_OFFSET: f64 = 273.15

            fn ms_to_s(ms_val: f64) -> f64 {
                return ms_val * 0.001
            }
            fn us_to_s(us_val: f64) -> f64 {
                return us_val * 0.000001
            }
            fn km_to_m(km_val: f64) -> f64 {
                return km_val * 1000.0
            }
            fn celsius_to_kelvin(c: f64) -> f64 {
                return c + KELVIN_OFFSET
            }
            fn kelvin_to_celsius(k: f64) -> f64 {
                return k - KELVIN_OFFSET
            }
            "#,
        ),
        "std.tx" => Some(
            r#"
            // JADE-inspired deterministic transactional primitives (paired with linear `~Tx` handles)
            fn tx_version_bump(ver: i64) -> i64 {
                return ver + 1
            }
            fn tx_isolation_ok(read_ver: i64, current_ver: i64) -> i64 {
                if read_ver == current_ver {
                    return 1
                }
                return 0
            }
            fn tx_stage_delta(base: i64, delta: i64, ok: i64) -> i64 {
                if ok != 0 {
                    return base + delta
                }
                return base
            }
            "#,
        ),
        "std.simd" => Some(
            r#"
            type Vec4 = { x: f64, y: f64, z: f64, w: f64 }

            fn vec4(x: f64, y: f64, z: f64, w: f64) -> Vec4 {
                return Vec4 { x: x, y: y, z: z, w: w }
            }
            fn vec4_splat(s: f64) -> Vec4 {
                return Vec4 { x: s, y: s, z: s, w: s }
            }
            fn vec4_scale(a: Vec4, s: f64) -> Vec4 {
                return Vec4 { x: a.x * s, y: a.y * s, z: a.z * s, w: a.w * s }
            }
            fn vec4_fma_scalar(a: Vec4, s: f64, bias: f64) -> Vec4 {
                return Vec4 {
                    x: a.x * s + bias,
                    y: a.y * s + bias,
                    z: a.z * s + bias,
                    w: a.w * s + bias,
                }
            }
            fn vec4_sum(a: Vec4) -> f64 {
                return a.x + a.y + a.z + a.w
            }
            fn vec4_norm_sq(a: Vec4) -> f64 {
                return a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w
            }
            "#,
        ),
        "std.space" => Some(
            r#"
            space World
            space Body
            space Camera
            space Lidar
            space Imu

            fn dot3(ax: f64, ay: f64, az: f64, bx: f64, by: f64, bz: f64) -> f64 {
                return ax * bx + ay * by + az * bz
            }
            fn norm_sq3(x: f64, y: f64, z: f64) -> f64 {
                return x * x + y * y + z * z
            }
            fn cross_x(ay: f64, az: f64, by: f64, bz: f64) -> f64 {
                return ay * bz - az * by
            }
            fn cross_y(ax: f64, az: f64, bx: f64, bz: f64) -> f64 {
                return az * bx - ax * bz
            }
            fn cross_z(ax: f64, ay: f64, bx: f64, by: f64) -> f64 {
                return ax * by - ay * bx
            }
            fn deg_to_rad(deg: f64) -> f64 {
                return deg * 0.017453292519943295
            }
            fn rad_to_deg(rad: f64) -> f64 {
                return rad * 57.29577951308232
            }
            fn lerp_f64(a: f64, b: f64, t: f64) -> f64 {
                return a + (b - a) * t
            }
            "#,
        ),
        "std.quantum" => Some(
            r#"
            unit rad

            fn born_prob(re: f64, im: f64) -> f64 {
                return re * re + im * im
            }
            fn pauli_z_expect(p0: f64, p1: f64) -> f64 {
                return p0 - p1
            }
            fn fidelity_1q(a_re: f64, a_im: f64, b_re: f64, b_im: f64) -> f64 {
                ov_re := a_re * b_re + a_im * b_im
                ov_im := a_re * b_im - a_im * b_re
                return ov_re * ov_re + ov_im * ov_im
            }
            fn qft_phase_angle(k: i64) -> f64 {
                mut denom: f64 = 1.0
                mut i: i64 = 0
                while i < k {
                    denom = denom * 2.0
                    i += 1
                }
                return 6.283185307179586 / denom
            }
            "#,
        ),
        "std.nn" => Some(
            r#"
            fn relu_f64(x: f64) -> f64 {
                if x > 0.0 {
                    return x
                } else {
                    return 0.0
                }
            }
            fn leaky_relu_f64(x: f64, alpha: f64) -> f64 {
                if x > 0.0 {
                    return x
                } else {
                    return alpha * x
                }
            }
            fn mse_scalar_f64(pred: f64, target: f64) -> f64 {
                d := pred - target
                return d * d
            }
            fn huber_loss_f64(pred: f64, target: f64, delta: f64) -> f64 {
                mut d := pred - target
                if d < 0.0 { d = 0.0 - d }
                if d <= delta {
                    return 0.5 * d * d
                } else {
                    return delta * (d - 0.5 * delta)
                }
            }
            fn fast_sigmoid_f64(x: f64) -> f64 {
                mut ax := x
                if ax < 0.0 { ax = 0.0 - ax }
                return 0.5 * (x / (1.0 + ax) + 1.0)
            }
            fn quant_i4_pack2(lo: i64, hi: i64) -> i64 {
                return (lo & 15) | ((hi & 15) << 4)
            }
            fn quant_i4_unpack_lo(byte: i64) -> i64 {
                raw := byte & 15
                if raw >= 8 {
                    return raw - 16
                }
                return raw
            }
            fn quant_i4_unpack_hi(byte: i64) -> i64 {
                raw := (byte >> 4) & 15
                if raw >= 8 {
                    return raw - 16
                }
                return raw
            }
            fn quant_i2_pack4(a: i64, b: i64, c: i64, d: i64) -> i64 {
                return (a & 3) | ((b & 3) << 2) | ((c & 3) << 4) | ((d & 3) << 6)
            }
            fn quant_i2_unpack(byte: i64, lane: i64) -> i64 {
                raw := (byte >> ((lane & 3) * 2)) & 3
                if raw >= 2 {
                    return raw - 4
                }
                return raw
            }
            fn dequant_affine_f64(q: i64, scale: f64, zero_point: i64) -> f64 {
                return i64_to_f64(q - zero_point) * scale
            }
            "#,
        ),
        "std.math" => Some(
            r#"
            fn abs_f64(x: f64) -> f64 {
                if x < 0.0 { return 0.0 - x } else { return x }
            }
            fn abs_i64(x: i64) -> i64 {
                if x < 0 { return 0 - x } else { return x }
            }
            fn min_f64(a: f64, b: f64) -> f64 {
                if a < b { return a } else { return b }
            }
            fn max_f64(a: f64, b: f64) -> f64 {
                if a > b { return a } else { return b }
            }
            fn min_i64(a: i64, b: i64) -> i64 {
                if a < b { return a } else { return b }
            }
            fn max_i64(a: i64, b: i64) -> i64 {
                if a > b { return a } else { return b }
            }
            fn clamp_f64(x: f64, lo: f64, hi: f64) -> f64 {
                if x < lo { return lo }
                if x > hi { return hi }
                return x
            }
            fn clamp_i64(x: i64, lo: i64, hi: i64) -> i64 {
                if x < lo { return lo }
                if x > hi { return hi }
                return x
            }
            fn lerp_f64(a: f64, b: f64, t: f64) -> f64 {
                return a + (b - a) * t
            }
            fn sqrt_f64(x: f64) -> f64 {
                if x <= 0.0 { return 0.0 }
                mut g := x
                mut i := 0
                while i < 12 {
                    g = 0.5 * (g + x / g)
                    i = i + 1
                }
                return g
            }
            fn pow_i64(base: i64, exp: i64) -> i64 {
                mut acc := 1
                mut b := base
                mut e := exp
                while e > 0 {
                    if (e & 1) == 1 {
                        acc = acc * b
                    }
                    b = b * b
                    e = e >> 1
                }
                return acc
            }
            fn gcd_i64(a: i64, b: i64) -> i64 {
                mut x := abs_i64(a)
                mut y := abs_i64(b)
                while y != 0 {
                    t := x % y
                    x = y
                    y = t
                }
                return x
            }
            "#,
        ),
        "std.bits" => Some(
            r#"
            fn is_even(n: i64) -> bool {
                return (n & 1) == 0
            }
            fn is_odd(n: i64) -> bool {
                return (n & 1) != 0
            }
            fn get_bit(x: i64, bit: i64) -> i64 {
                return (x >> bit) & 1
            }
            fn set_bit(x: i64, bit: i64) -> i64 {
                return x | (1 << bit)
            }
            fn clear_bit(x: i64, bit: i64) -> i64 {
                return x & (x ^ (1 << bit))
            }
            fn toggle_bit(x: i64, bit: i64) -> i64 {
                return x ^ (1 << bit)
            }
            fn popcount_u64(x: i64) -> i64 {
                mut v := x
                mut count := 0
                while v != 0 {
                    count = count + (v & 1)
                    v = v >> 1
                }
                return count
            }
            fn align_up(n: i64, align: i64) -> i64 {
                rem := n % align
                if rem == 0 {
                    return n
                } else {
                    return n + (align - rem)
                }
            }
            "#,
        ),
        "std.crypto" => Some(
            r#"
            fn ct_select_i64(mask: i64, a: i64, b: i64) -> i64 {
                return b ^ ((a ^ b) & mask)
            }
            fn ct_is_zero_mask(x: i64) -> i64 {
                nz := (x | (0 - x)) >> 63
                return 0 - (1 - nz)
            }
            fn ct_eq_mask_i64(a: i64, b: i64) -> i64 {
                return ct_is_zero_mask(a ^ b)
            }
            fn ct_ne_mask_i64(a: i64, b: i64) -> i64 {
                return ct_eq_mask_i64(a, b) ^ (0 - 1)
            }
            fn rotl64(x: i64, r: i64) -> i64 {
                return (x << r) | (x >> (64 - r))
            }
            fn rotr64(x: i64, r: i64) -> i64 {
                return (x >> r) | (x << (64 - r))
            }
            fn ct_select_secret(mask: Secret[i64], a: Secret[i64], b: Secret[i64]) -> Secret[i64] {
                return b ^ ((a ^ b) & mask)
            }
            fn ct_eq_mask_secret(a: Secret[i64], b: Secret[i64]) -> Secret[i64] {
                diff := a ^ b
                nz := (diff | (0 - diff)) >> 63
                return 0 - (1 - nz)
            }
            fn rotl64_secret(x: Secret[i64], r: i64) -> Secret[i64] {
                return (x << r) | (x >> (64 - r))
            }
            fn rotr64_secret(x: Secret[i64], r: i64) -> Secret[i64] {
                return (x >> r) | (x << (64 - r))
            }
            // NIST FIPS 203 (ML-KEM) constant-time modular arithmetic over q = 3329
            // Zero branches, zero `/` or `%`, verified by Apsis `Secret[T]` isolation.
            fn mlkem_barrett_reduce(a: Secret[i64]) -> Secret[i64] {
                t := (a * secret(20158)) >> 26
                r := a - t * secret(3329)
                d := r - secret(3329)
                sel := secret(0) - (d >> 63)
                return ct_select_secret(sel, r, d)
            }
            fn mlkem_add_q(a: Secret[i64], b: Secret[i64]) -> Secret[i64] {
                s := a + b
                d := s - secret(3329)
                sel := secret(0) - (d >> 63)
                return ct_select_secret(sel, s, d)
            }
            fn mlkem_sub_q(a: Secret[i64], b: Secret[i64]) -> Secret[i64] {
                return mlkem_add_q(a + secret(3329) - b, secret(0))
            }
            fn mlkem_mul_q(a: Secret[i64], b: Secret[i64]) -> Secret[i64] {
                return mlkem_barrett_reduce(a * b)
            }
            fn mlkem_ntt_butterfly_lo(a: Secret[i64], b: Secret[i64], zeta: i64) -> Secret[i64] {
                t := mlkem_mul_q(b, secret(zeta))
                return mlkem_add_q(a, t)
            }
            fn mlkem_ntt_butterfly_hi(a: Secret[i64], b: Secret[i64], zeta: i64) -> Secret[i64] {
                t := mlkem_mul_q(b, secret(zeta))
                return mlkem_sub_q(a, t)
            }
            "#,
        ),
        "std.fin" => Some(
            r#"
            const BPS_SCALE: i64 = 10000
            const CENTS_PER_UNIT: i64 = 100
            fn apply_bps(amount: i64, bps: i64) -> i64 {
                return (amount * bps) / BPS_SCALE
            }
            fn net_after_fee_bps(gross: i64, fee_bps: i64) -> i64 {
                return gross - apply_bps(gross, fee_bps)
            }
            fn compound_bps(principal: i64, rate_bps: i64, periods: i64) -> i64 {
                mut acc: i64 = principal
                mut i: i64 = 0
                while i < periods {
                    acc = acc + apply_bps(acc, rate_bps)
                    i = i + 1
                }
                return acc
            }
            fn call_payoff_f64(spot: f64, strike: f64) -> f64 {
                diff := spot - strike
                if diff > 0.0 {
                    return diff
                }
                return 0.0
            }
            fn put_payoff_f64(spot: f64, strike: f64) -> f64 {
                diff := strike - spot
                if diff > 0.0 {
                    return diff
                }
                return 0.0
            }
            fn simple_yield_f64(start_val: f64, end_val: f64) -> f64 {
                return (end_val - start_val) / start_val
            }
            "#,
        ),
        "std.bio" => Some(
            r#"
            const DNA_A: i64 = 0
            const DNA_C: i64 = 1
            const DNA_G: i64 = 2
            const DNA_T: i64 = 3
            fn dna_complement_base(b: i64) -> i64 {
                return (b & 3) ^ 3
            }
            fn dna_reverse_complement_kmer(packed: i64, len: i64) -> i64 {
                mut src: i64 = packed
                mut out: i64 = 0
                mut i: i64 = 0
                while i < len {
                    base := src & 3
                    comp := base ^ 3
                    out = (out << 2) | comp
                    src = src >> 2
                    i = i + 1
                }
                return out
            }
            fn dna_gc_count_kmer(packed: i64, len: i64) -> i64 {
                mut src: i64 = packed
                mut gc: i64 = 0
                mut i: i64 = 0
                while i < len {
                    base := src & 3
                    if (base == DNA_C) || (base == DNA_G) {
                        gc = gc + 1
                    }
                    src = src >> 2
                    i = i + 1
                }
                return gc
            }
            fn dna_hamming_kmer(a: i64, b: i64, len: i64) -> i64 {
                mut x: i64 = a ^ b
                mut dist: i64 = 0
                mut i: i64 = 0
                while i < len {
                    if (x & 3) != 0 {
                        dist = dist + 1
                    }
                    x = x >> 2
                    i = i + 1
                }
                return dist
            }
            "#,
        ),
        "std.orbit" => Some(
            r#"
            // Satellites, Spacecraft, CCSDS 133.0-B-2 Framing & Orbital Mechanics (`apsis`)
            const EARTH_MU_KM3_S2: f64 = 398600.4418
            const EARTH_RADIUS_KM: f64 = 6378.137
            const CCSDS_TYPE_TM: i64 = 0
            const CCSDS_TYPE_TC: i64 = 1
            fn hohmann_semi_major(r_periapsis: f64, r_apoapsis: f64) -> f64 {
                return (r_periapsis + r_apoapsis) * 0.5
            }
            fn orbit_eccentricity(r_periapsis: f64, r_apoapsis: f64) -> f64 {
                return (r_apoapsis - r_periapsis) / (r_apoapsis + r_periapsis)
            }
            fn vis_viva_speed_sq(mu: f64, r: f64, a: f64) -> f64 {
                return mu * ((2.0 / r) - (1.0 / a))
            }
            fn orbital_period_sq(a: f64, mu: f64) -> f64 {
                // 4 * pi^2 = 39.47841760435743
                return (39.47841760435743 * a * a * a) / mu
            }
            fn detumble_bdot_torque(b_prev: f64, b_now: f64, dt: f64, k_gain: f64) -> f64 {
                // Standard B-dot magnetic detumbling law: m = -k * (dB/dt)
                b_dot := (b_now - b_prev) / dt
                return (0.0 - k_gain) * b_dot
            }
            fn solar_power_budget_ok(gen_mw: i64, load_mw: i64, batt_pct: i64, min_batt_pct: i64) -> bool {
                if gen_mw >= load_mw {
                    return true
                }
                return batt_pct >= min_batt_pct
            }
            fn crc16_ccitt_step(crc: i64, byte_val: i64) -> i64 {
                // CCSDS Space Packet CRC-16-CCITT FALSE (poly 0x1021 = 4129, init 0xFFFF = 65535)
                mut c: i64 = (crc ^ ((byte_val & 255) << 8)) & 65535
                for _i in 0..8 {
                    if (c & 32768) != 0 {
                        c = ((c << 1) ^ 4129) & 65535
                    } else {
                        c = (c << 1) & 65535
                    }
                }
                return c
            }
            fn ccsds_pack_id_word(pkt_type: i64, sec_hdr: i64, apid: i64) -> i64 {
                // CCSDS 133.0-B-2 Packet ID (16 bits): [ver:3=0 | type:1 | shf:1 | apid:11]
                return ((pkt_type & 1) << 12) | ((sec_hdr & 1) << 11) | (apid & 2047)
            }
            fn ccsds_pack_seq_word(seq_flags: i64, seq_count: i64) -> i64 {
                // CCSDS 133.0-B-2 Sequence Control (16 bits): [flags:2 | count:14]
                return ((seq_flags & 3) << 14) | (seq_count & 16383)
            }
            "#,
        ),
        "std.safety" => Some(
            r#"
            // Space / Avionics / Medical / Rail / Industrial Fault-Tolerance Primitives
            const TMR_FAULT: i64 = -1
            fn tmr_vote_i64(a: i64, b: i64, c: i64) -> i64 {
                // Bitwise Triple Modular Redundancy (TMR) majority voter:
                // tolerates any single-event upset (SEU) bit flip in space/avionics!
                return (a & b) | (b & c) | (a & c)
            }
            fn tmr_disagreement_mask(a: i64, b: i64, c: i64) -> i64 {
                return (a ^ b) | (b ^ c)
            }
            fn watchdog_ok(now_ms: i64, last_kick_ms: i64, timeout_ms: i64) -> bool {
                return (now_ms - last_kick_ms) <= timeout_ms
            }
            fn crc16_modbus_step(crc: i64, byte_val: i64) -> i64 {
                mut c: i64 = (crc ^ (byte_val & 255)) & 65535
                for _i in 0..8 {
                    if (c & 1) != 0 {
                        c = ((c >> 1) ^ 40961) & 65535
                    } else {
                        c = (c >> 1) & 65535
                    }
                }
                return c
            }
            fn ecc_hamming74_encode(d4: i64) -> i64 {
                // Hamming(7,4) single-bit error-correcting codeword for 4-bit payload
                d0 := d4 & 1
                d1 := (d4 >> 1) & 1
                d2 := (d4 >> 2) & 1
                d3 := (d4 >> 3) & 1
                p1 := d0 ^ d1 ^ d3
                p2 := d0 ^ d2 ^ d3
                p4 := d1 ^ d2 ^ d3
                return p1 | (p2 << 1) | (d0 << 2) | (p4 << 3) | (d1 << 4) | (d2 << 5) | (d3 << 6)
            }
            fn ecc_hamming74_decode(code: i64) -> i64 {
                // Corrects any single-bit radiation/bus flip and extracts 4-bit payload
                b1 := code & 1
                b2 := (code >> 1) & 1
                b3 := (code >> 2) & 1
                b4 := (code >> 3) & 1
                b5 := (code >> 4) & 1
                b6 := (code >> 5) & 1
                b7 := (code >> 6) & 1
                s1 := b1 ^ b3 ^ b5 ^ b7
                s2 := b2 ^ b3 ^ b6 ^ b7
                s4 := b4 ^ b5 ^ b6 ^ b7
                syn := s1 | (s2 << 1) | (s4 << 2)
                mut fixed: i64 = code
                if syn != 0 {
                    fixed = fixed ^ (1 << (syn - 1))
                }
                d0 := (fixed >> 2) & 1
                d1 := (fixed >> 4) & 1
                d2 := (fixed >> 5) & 1
                d3 := (fixed >> 6) & 1
                return d0 | (d1 << 1) | (d2 << 2) | (d3 << 3)
            }
            "#,
        ),
        "std.control" => Some(
            r#"
            // Deterministic Real-Time Control (Cars, Robots, Factories, Trains, Space)
            fn pid_step_f64(
                err: f64,
                prev_err: f64,
                integral: f64,
                kp: f64,
                ki: f64,
                kd: f64,
                dt: f64,
            ) -> f64 {
                deriv := (err - prev_err) / dt
                return kp * err + ki * integral + kd * deriv
            }
            fn rate_limit_i64(prev: i64, target: i64, max_step: i64) -> i64 {
                delta := target - prev
                if delta > max_step {
                    return prev + max_step
                }
                if delta < (0 - max_step) {
                    return prev - max_step
                }
                return target
            }
            fn deadband_i64(val: i64, threshold: i64) -> i64 {
                if val > (0 - threshold) && val < threshold {
                    return 0
                }
                return val
            }
            fn hysteresis_bool(val: i64, low: i64, high: i64, prev_on: bool) -> bool {
                if prev_on {
                    return val >= low
                }
                return val >= high
            }
            "#,
        ),
        "std.ui" => Some(
            r#"
            // Zero-GC Native OS & Spatial GUI Primitives (Desktop, Mobile, Embedded, GPU Shaders)
            fn ui_hit_rect(px: i64, py: i64, rx: i64, ry: i64, rw: i64, rh: i64) -> bool {
                return px >= rx && px < (rx + rw) && py >= ry && py < (ry + rh)
            }
            fn ui_hstack_x(origin_x: i64, idx: i64, item_w: i64, gap: i64) -> i64 {
                return origin_x + idx * (item_w + gap)
            }
            fn ui_vstack_y(origin_y: i64, idx: i64, item_h: i64, gap: i64) -> i64 {
                return origin_y + idx * (item_h + gap)
            }
            fn rgba_pack(r: i64, g: i64, b: i64, a: i64) -> i64 {
                return ((r & 255) << 24) | ((g & 255) << 16) | ((b & 255) << 8) | (a & 255)
            }
            fn rgba_r(c: i64) -> i64 { return (c >> 24) & 255 }
            fn rgba_g(c: i64) -> i64 { return (c >> 16) & 255 }
            fn rgba_b(c: i64) -> i64 { return (c >> 8) & 255 }
            fn rgba_a(c: i64) -> i64 { return c & 255 }
            fn rgba_blend_channel(fg: i64, bg: i64, alpha: i64) -> i64 {
                return ((fg * alpha) + (bg * (255 - alpha))) / 255
            }
            fn sdf_circle_sq_f64(px: f64, py: f64, cx: f64, cy: f64, r: f64) -> f64 {
                dx := px - cx
                dy := py - cy
                return (dx * dx + dy * dy) - (r * r)
            }
            "#,
        ),
        "std.dist" => Some(
            r#"
            const RAFT_FOLLOWER: i64 = 0
            const RAFT_CANDIDATE: i64 = 1
            const RAFT_LEADER: i64 = 2
            fn raft_quorum(cluster_size: i64) -> i64 {
                return (cluster_size / 2) + 1
            }
            fn raft_has_quorum(votes: i64, cluster_size: i64) -> bool {
                return votes >= raft_quorum(cluster_size)
            }
            fn raft_log_up_to_date(cand_term: i64, cand_idx: i64, my_term: i64, my_idx: i64) -> bool {
                if cand_term != my_term {
                    return cand_term > my_term
                }
                return cand_idx >= my_idx
            }
            fn crdt_gcounter_merge(a: i64, b: i64) -> i64 {
                if a >= b {
                    return a
                }
                return b
            }
            fn crdt_pncounter_value(pos: i64, neg: i64) -> i64 {
                return pos - neg
            }
            fn crdt_lww_merge_val(ts_a: i64, val_a: i64, ts_b: i64, val_b: i64) -> i64 {
                if ts_b > ts_a {
                    return val_b
                }
                if ts_a > ts_b {
                    return val_a
                }
                if val_b >= val_a {
                    return val_b
                }
                return val_a
            }
            "#,
        ),
        "std.os" => Some(
            r#"
            const PAGE_SIZE_4K: i64 = 4096
            fn align_up(addr: i64, align: i64) -> i64 {
                if align <= 1 {
                    return addr
                }
                rem := addr % align
                if rem == 0 {
                    return addr
                }
                return addr + (align - rem)
            }
            fn align_down(addr: i64, align: i64) -> i64 {
                if align <= 1 {
                    return addr
                }
                return addr - (addr % align)
            }
            fn ring_next(idx: i64, cap: i64) -> i64 {
                if cap <= 0 {
                    return 0
                }
                n := idx + 1
                if n >= cap {
                    return 0
                }
                return n
            }
            fn ring_len(head: i64, tail: i64, cap: i64) -> i64 {
                if cap <= 0 {
                    return 0
                }
                if head >= tail {
                    return head - tail
                }
                return cap - tail + head
            }
            fn ring_is_empty(head: i64, tail: i64) -> i64 {
                if head == tail {
                    return 1
                }
                return 0
            }
            fn ring_is_full(head: i64, tail: i64, cap: i64) -> i64 {
                if ring_next(head, cap) == tail {
                    return 1
                }
                return 0
            }
            fn edf_earlier(deadline_a: i64, deadline_b: i64) -> i64 {
                if deadline_a <= deadline_b {
                    return 0
                }
                return 1
            }
            fn priority_ceiling(task_prio: i64, ceil_prio: i64) -> i64 {
                if ceil_prio > task_prio {
                    return ceil_prio
                }
                return task_prio
            }
            "#,
        ),
        "std.optim" => Some(
            r#"
            fn clip_grad(g: f64, max_norm: f64) -> f64 {
                if g > max_norm {
                    return max_norm
                }
                if g < -max_norm {
                    return -max_norm
                }
                return g
            }
            fn sgd_step(w: f64, g: f64, lr: f64) -> f64 {
                return w - lr * g
            }
            fn momentum_v(v: f64, g: f64, beta: f64) -> f64 {
                return beta * v + g
            }
            fn adamw_m(m: f64, g: f64, beta1: f64) -> f64 {
                return beta1 * m + (1.0 - beta1) * g
            }
            fn adamw_v(v: f64, g: f64, beta2: f64) -> f64 {
                return beta2 * v + (1.0 - beta2) * g * g
            }
            fn adamw_step(w: f64, m: f64, v: f64, lr: f64, wd: f64, eps: f64) -> f64 {
                // Newton-Raphson sqrt(v) for zero-libm freestanding compatibility
                mut s := v
                if s <= 0.0 {
                    s = 0.0
                } else {
                    mut guess := s
                    if guess < 1.0 {
                        guess = 1.0
                    }
                    for _ in 0..8 {
                        guess = 0.5 * (guess + s / guess)
                    }
                    s = guess
                }
                decayed := w * (1.0 - lr * wd)
                return decayed - lr * (m / (s + eps))
            }
            fn warmup_lr(step: f64, warmup_steps: f64, base_lr: f64) -> f64 {
                if warmup_steps <= 0.0 {
                    return base_lr
                }
                if step >= warmup_steps {
                    return base_lr
                }
                if step <= 0.0 {
                    return 0.0
                }
                return base_lr * (step / warmup_steps)
            }
            "#,
        ),
        "std.world" => Some(
            r#"
            fn spring_damper(pos: f64, vel: f64, target: f64, kp: f64, kd: f64) -> f64 {
                return kp * (target - pos) - kd * vel
            }
            fn contact_impulse(penetration: f64, rel_vel: f64, stiffness: f64, damping: f64) -> f64 {
                if penetration <= 0.0 {
                    return 0.0
                }
                f := stiffness * penetration - damping * rel_vel
                if f < 0.0 {
                    return 0.0
                }
                return f
            }
            fn coulomb_friction(vel: f64, normal_force: f64, mu: f64) -> f64 {
                if normal_force <= 0.0 {
                    return 0.0
                }
                mag := mu * normal_force
                if vel > 0.0 {
                    return -mag
                }
                if vel < 0.0 {
                    return mag
                }
                return 0.0
            }
            fn verlet_pos(pos: f64, vel: f64, acc: f64, dt: f64) -> f64 {
                return pos + vel * dt + 0.5 * acc * dt * dt
            }
            fn verlet_vel(vel: f64, acc_old: f64, acc_new: f64, dt: f64) -> f64 {
                return vel + 0.5 * (acc_old + acc_new) * dt
            }
            fn aabb_overlap_1d(min_a: f64, max_a: f64, min_b: f64, max_b: f64) -> i64 {
                if max_a >= min_b && max_b >= min_a {
                    return 1
                }
                return 0
            }
            "#,
        ),
        "std.db" => Some(
            r#"
            const DB_PAGE_BYTES: i64 = 8192
            fn db_hash_i64(key: i64) -> i64 {
                // SplitMix64-inspired zero-heap 64-bit integer mixer for hash tables & indexes
                mut x := key ^ 2166136261
                x = (x ^ (x >> 16)) * 73244475
                x = (x ^ (x >> 16)) * 73244475
                return (x ^ (x >> 16)) & 9223372036854775807
            }
            fn db_hash_combine(h1: i64, h2: i64) -> i64 {
                return (h1 * 31 + h2) & 9223372036854775807
            }
            fn btree_max_keys(page_bytes: i64, header_bytes: i64, entry_bytes: i64) -> i64 {
                if entry_bytes <= 0 || page_bytes <= header_bytes {
                    return 0
                }
                return (page_bytes - header_bytes) / entry_bytes
            }
            fn mvcc_is_visible(tx_id: i64, xmin: i64, xmax: i64) -> i64 {
                if xmin > tx_id {
                    return 0
                }
                if xmax != 0 && xmax <= tx_id {
                    return 0
                }
                return 1
            }
            fn wal_header_pack(lsn: i64, payload_len: i64, kind: i64) -> i64 {
                return ((lsn & 4294967295) << 24) | ((payload_len & 65535) << 8) | (kind & 255)
            }
            fn wal_header_lsn(hdr: i64) -> i64 {
                return (hdr >> 24) & 4294967295
            }
            fn wal_header_len(hdr: i64) -> i64 {
                return (hdr >> 8) & 65535
            }
            fn bloom_bit_index(key: i64, seed: i64, num_bits: i64) -> i64 {
                if num_bits <= 0 {
                    return 0
                }
                h := db_hash_i64(key ^ seed)
                return h % num_bits
            }
            "#,
        ),
        "std.arrow" => Some(
            r#"
            const ARROW_ALIGNMENT: i64 = 64
            fn arrow_padded_len_64(bytes: i64) -> i64 {
                if bytes <= 0 {
                    return 0
                }
                rem := bytes % 64
                if rem == 0 {
                    return bytes
                }
                return bytes + (64 - rem)
            }
            fn arrow_bitmap_bytes(num_rows: i64) -> i64 {
                if num_rows <= 0 {
                    return 0
                }
                return (num_rows + 7) / 8
            }
            fn arrow_is_valid(bitmap_word: i64, idx: i64) -> i64 {
                bit := idx & 63
                return (bitmap_word >> bit) & 1
            }
            fn arrow_set_valid(bitmap_word: i64, idx: i64) -> i64 {
                bit := idx & 63
                return bitmap_word | (1 << bit)
            }
            fn arrow_slice_len(offset_start: i64, offset_end: i64) -> i64 {
                if offset_end <= offset_start {
                    return 0
                }
                return offset_end - offset_start
            }
            "#,
        ),
        "std.core" => Some(
            r#"
            fn min_i64(a: i64, b: i64) -> i64 {
                if a <= b {
                    return a
                }
                return b
            }
            fn max_i64(a: i64, b: i64) -> i64 {
                if a >= b {
                    return a
                }
                return b
            }
            fn abs_i64(x: i64) -> i64 {
                if x < 0 {
                    return 0 - x
                }
                return x
            }
            fn sign_i64(x: i64) -> i64 {
                if x > 0 {
                    return 1
                }
                if x < 0 {
                    return -1
                }
                return 0
            }
            fn div_ceil_i64(a: i64, b: i64) -> i64 {
                if b <= 0 {
                    return 0
                }
                return (a + b - 1) / b
            }
            fn is_pow2_i64(x: i64) -> i64 {
                if x > 0 && (x & (x - 1)) == 0 {
                    return 1
                }
                return 0
            }
            fn next_pow2_i64(x: i64) -> i64 {
                if x <= 1 {
                    return 1
                }
                mut p := 1
                for _ in 0..62 {
                    if p >= x {
                        return p
                    }
                    p = p << 1
                }
                return p
            }
            "#,
        ),
        "std.chem" => Some(
            r#"
            const GAS_CONST_R: f64 = 8.314462618
            fn mol_weight_chno(c: i64, h: i64, n: i64, o: i64) -> f64 {
                return i64_to_f64(c) * 12.011
                    + i64_to_f64(h) * 1.008
                    + i64_to_f64(n) * 14.007
                    + i64_to_f64(o) * 15.999
            }
            fn lipinski_ro5_pass(mw: f64, logp: f64, hbd: i64, hba: i64) -> i64 {
                if mw <= 500.0 && logp <= 5.0 && hbd <= 5 && hba <= 10 {
                    return 1
                }
                return 0
            }
            fn ideal_gas_pressure(moles: f64, temp_k: f64, vol_m3: f64) -> f64 {
                if vol_m3 <= 0.0 {
                    return 0.0
                }
                return (moles * GAS_CONST_R * temp_k) / vol_m3
            }
            fn ph_from_poh(poh: f64) -> f64 {
                return 14.0 - poh
            }
            "#,
        ),
        "std.sync" => Some(
            r#"
            fn seq_lock_is_writing(seq: i64) -> i64 {
                return seq & 1
            }
            fn seq_lock_consistent(seq_start: i64, seq_end: i64) -> i64 {
                if (seq_start & 1) == 0 && seq_start == seq_end {
                    return 1
                }
                return 0
            }
            fn backoff_steps(attempt: i64, max_steps: i64) -> i64 {
                if attempt <= 0 {
                    return 1
                }
                mut s := 1 << (attempt & 15)
                if s > max_steps {
                    s = max_steps
                }
                return s
            }
            fn barrier_ready(arrived: i64, parties: i64) -> i64 {
                if parties > 0 && arrived >= parties {
                    return 1
                }
                return 0
            }
            "#,
        ),
        "std.arena" => Some(
            r#"
            fn arena_align8(n: i64) -> i64 {
                return (n + 7) & (-8)
            }
            fn arena_can_fit(used: i64, req: i64, cap: i64) -> i64 {
                if req < 0 {
                    return 0
                }
                if arena_align8(used) + req <= cap {
                    return 1
                }
                return 0
            }
            fn arena_remaining_bytes(used: i64, cap: i64) -> i64 {
                rem := cap - used
                if rem < 0 {
                    return 0
                }
                return rem
            }
            fn arena_utilization_pct(used: i64, cap: i64) -> i64 {
                if cap <= 0 {
                    return 0
                }
                return (used * 100) / cap
            }
            "#,
        ),
        "std.io" => Some(
            r#"
            fn zigzag_encode(n: i64) -> i64 {
                if n >= 0 {
                    return n << 1
                }
                return ((0 - n) << 1) - 1
            }
            fn zigzag_decode(u: i64) -> i64 {
                half := u >> 1
                if (u & 1) == 0 {
                    return half
                }
                return 0 - (half + 1)
            }
            fn varint_encoded_len(u: i64) -> i64 {
                mut v := u
                mut bytes := 1
                for _ in 0..9 {
                    if v < 128 {
                        return bytes
                    }
                    v = v >> 7
                    bytes += 1
                }
                return bytes
            }
            fn net_checksum_fold16(sum: i64) -> i64 {
                mut s := sum
                for _ in 0..4 {
                    s = (s & 65535) + (s >> 16)
                }
                return (s ^ 65535) & 65535
            }
            "#,
        ),
        "std.dsp" => Some(
            r#"
            fn ema_filter(prev: f64, sample: f64, alpha: f64) -> f64 {
                return alpha * sample + (1.0 - alpha) * prev
            }
            fn fir3_step(x0: f64, x1: f64, x2: f64, c0: f64, c1: f64, c2: f64) -> f64 {
                return x0 * c0 + x1 * c1 + x2 * c2
            }
            fn biquad_step(
                x0: f64, x1: f64, x2: f64,
                y1: f64, y2: f64,
                b0: f64, b1: f64, b2: f64,
                a1: f64, a2: f64,
            ) -> f64 {
                return b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
            }
            fn zero_crossing(prev: f64, curr: f64) -> i64 {
                if (prev < 0.0 && curr >= 0.0) || (prev >= 0.0 && curr < 0.0) {
                    return 1
                }
                return 0
            }
            fn rms2_sq(a: f64, b: f64) -> f64 {
                return 0.5 * (a * a + b * b)
            }
            "#,
        ),
        "std.net" => Some(
            r#"
            const TCP_FIN: i64 = 1
            const TCP_SYN: i64 = 2
            const TCP_RST: i64 = 4
            const TCP_PSH: i64 = 8
            const TCP_ACK: i64 = 16
            fn ipv4_pack(a: i64, b: i64, c: i64, d: i64) -> i64 {
                return ((a & 255) << 24) | ((b & 255) << 16) | ((c & 255) << 8) | (d & 255)
            }
            fn ipv4_octet(ip: i64, idx: i64) -> i64 {
                shift := (3 - (idx & 3)) * 8
                return (ip >> shift) & 255
            }
            fn ipv4_in_subnet(ip: i64, net: i64, prefix_len: i64) -> i64 {
                if prefix_len <= 0 {
                    return 1
                }
                if prefix_len >= 32 {
                    if ip == net { return 1 }
                    return 0
                }
                shift := 32 - prefix_len
                if (ip >> shift) == (net >> shift) {
                    return 1
                }
                return 0
            }
            fn tcp_flags_has(flags: i64, mask: i64) -> i64 {
                if (flags & mask) == mask {
                    return 1
                }
                return 0
            }
            fn hton16(v: i64) -> i64 {
                return ((v & 255) << 8) | ((v >> 8) & 255)
            }
            fn hton32(v: i64) -> i64 {
                b0 := (v & 255) << 24
                b1 := ((v >> 8) & 255) << 16
                b2 := ((v >> 16) & 255) << 8
                b3 := (v >> 24) & 255
                return b0 | b1 | b2 | b3
            }
            fn port_is_ephemeral(port: i64) -> i64 {
                if port >= 49152 && port <= 65535 {
                    return 1
                }
                return 0
            }
            "#,
        ),
        "std.vec" => Some(
            r#"
            // Zero-GC growable linear `~Arena` buffer operations
            fn vec_fill(inout buf: ~Arena, count: i64, val: i64) {
                for _i in 0..count {
                    arena_push(inout buf, val)
                }
            }
            fn vec_sum(inout buf: ~Arena) -> i64 {
                n := arena_len(buf)
                mut acc := 0
                for i in 0..n {
                    acc += arena_get(buf, i)
                }
                return acc
            }
            fn vec_max(inout buf: ~Arena) -> i64 {
                n := arena_len(buf)
                if n <= 0 { return 0 }
                mut best := arena_get(buf, 0)
                for i in 1..n {
                    v := arena_get(buf, i)
                    if v > best {
                        best = v
                    }
                }
                return best
            }
            fn vec_min(inout buf: ~Arena) -> i64 {
                n := arena_len(buf)
                if n <= 0 { return 0 }
                mut best := arena_get(buf, 0)
                for i in 1..n {
                    v := arena_get(buf, i)
                    if v < best {
                        best = v
                    }
                }
                return best
            }
            fn vec_find(inout buf: ~Arena, target: i64) -> i64 {
                n := arena_len(buf)
                for i in 0..n {
                    if arena_get(buf, i) == target {
                        return i
                    }
                }
                return -1
            }
            fn vec_reverse(inout buf: ~Arena) {
                n := arena_len(buf)
                mut lo := 0
                mut hi := n - 1
                while lo < hi {
                    a := arena_get(buf, lo)
                    b := arena_get(buf, hi)
                    arena_set(inout buf, lo, b)
                    arena_set(inout buf, hi, a)
                    lo += 1
                    hi -= 1
                }
            }
            fn vec_dot(inout a: ~Arena, inout b: ~Arena) -> i64 {
                na := arena_len(a)
                nb := arena_len(b)
                n := if na < nb { na } else { nb }
                mut acc := 0
                for i in 0..n {
                    acc += arena_get(a, i) * arena_get(b, i)
                }
                return acc
            }
            "#,
        ),
        _ => None,
    }
}

/// Parses `entry_file` and recursively splices imported `std.*` and sibling `.apsis` declarations.
pub fn load_and_resolve_file(entry_file: &Path) -> Result<(String, Module), Vec<Diagnostic>> {
    let root_src = fs::read_to_string(entry_file).map_err(|e| {
        vec![Diagnostic::error(
            "E0020",
            format!("cannot read `{}`: {e}", entry_file.display()),
            Span::default(),
        )]
    })?;
    let base_dir = entry_file.parent().unwrap_or_else(|| Path::new("."));
    let mut visited = BTreeSet::new();
    if let Ok(canon) = entry_file.canonicalize() {
        visited.insert(canon);
    }
    let module = resolve_source_with_imports(&root_src, Some(base_dir), &mut visited)?;
    Ok((root_src, module))
}

pub fn resolve_source_with_imports(
    source: &str,
    base_dir: Option<&Path>,
    visited: &mut BTreeSet<PathBuf>,
) -> Result<Module, Vec<Diagnostic>> {
    let mut root = parse_source(source).map_err(|e| vec![e])?;
    let mut merged_items: Vec<Item> = Vec::new();
    let mut seen_std = BTreeSet::new();

    for item in &root.items {
        if let Item::ImportDecl {
            path,
            members,
            allowed_effects,
            span,
        } = item
        {
            if path.first().map(String::as_str) == Some("std") {
                let std_key = path.join(".");
                if seen_std.insert(std_key) {
                    if let Some(std_src) = builtin_std_module(path) {
                        if !std_src.trim().is_empty() {
                            let std_mod = parse_source(std_src).map_err(|e| vec![e])?;
                            let filtered = filter_imported_items(std_mod.items, members);
                            enforce_import_capability_firewall(
                                path,
                                &filtered,
                                allowed_effects.as_deref(),
                                *span,
                            )?;
                            merged_items.extend(filtered);
                        }
                    } else {
                        return Err(vec![Diagnostic::error(
                            "E0021",
                            format!("unknown standard library module `{}`", path.join(".")),
                            *span,
                        )]);
                    }
                }
            } else if let Some(dir) = base_dir {
                let mut rel = dir.to_path_buf();
                for seg in path {
                    rel.push(seg);
                }
                rel.set_extension("apsis");

                if !rel.exists() {
                    return Err(vec![Diagnostic::error(
                        "E0022",
                        format!(
                            "cannot resolve imported module `{}` (looked for `{}`)",
                            path.join("."),
                            rel.display()
                        ),
                        *span,
                    )]);
                }

                let canon = rel.canonicalize().unwrap_or_else(|_| rel.clone());
                if visited.insert(canon) {
                    let sub_src = fs::read_to_string(&rel).map_err(|e| {
                        vec![Diagnostic::error(
                            "E0020",
                            format!("failed reading `{}`: {e}", rel.display()),
                            *span,
                        )]
                    })?;
                    let sub_dir = rel.parent().unwrap_or(dir);
                    let sub_mod = resolve_source_with_imports(&sub_src, Some(sub_dir), visited)?;
                    let filtered = filter_imported_items(sub_mod.items, members);
                    enforce_import_capability_firewall(
                        path,
                        &filtered,
                        allowed_effects.as_deref(),
                        *span,
                    )?;
                    merged_items.extend(filtered);
                }
            }
        }
    }

    merged_items.append(&mut root.items);
    root.items = deduplicate_decls(merged_items);
    expand_embed_files(&mut root.items, base_dir)?;
    Ok(root)
}

fn expand_embed_files(items: &mut [Item], base_dir: Option<&Path>) -> Result<(), Vec<Diagnostic>> {
    fn visit_expr(
        expr: &mut crate::ast::Expr,
        base_dir: Option<&Path>,
        diags: &mut Vec<Diagnostic>,
    ) {
        use crate::ast::Expr;
        match expr {
            Expr::EmbedFile { path, span } => {
                let resolved = if Path::new(path.as_str()).is_absolute() {
                    PathBuf::from(path.as_str())
                } else if let Some(dir) = base_dir {
                    dir.join(path.as_str())
                } else {
                    PathBuf::from(path.as_str())
                };
                match fs::read_to_string(&resolved) {
                    Ok(contents) => {
                        let s = *span;
                        *expr = Expr::StringLit {
                            prefix: None,
                            value: contents,
                            span: s,
                        };
                    }
                    Err(e) => {
                        diags.push(Diagnostic::error(
                            "E0023",
                            format!(
                                "`@embed_file(\"{path}\")` failed reading `{}`: {e}",
                                resolved.display()
                            ),
                            *span,
                        ));
                    }
                }
            }
            Expr::ArrayLit { elements, .. } | Expr::Tuple { elements, .. } => {
                for e in elements {
                    visit_expr(e, base_dir, diags);
                }
            }
            Expr::StructInit { fields, .. } => {
                for (_, e) in fields {
                    visit_expr(e, base_dir, diags);
                }
            }
            Expr::Call { callee, args, .. } => {
                visit_expr(callee, base_dir, diags);
                for a in args {
                    visit_expr(&mut a.expr, base_dir, diags);
                }
            }
            Expr::MethodCall { receiver, args, .. } => {
                visit_expr(receiver, base_dir, diags);
                for a in args {
                    visit_expr(&mut a.expr, base_dir, diags);
                }
            }
            Expr::FieldAccess { receiver, .. } => visit_expr(receiver, base_dir, diags),
            Expr::Index {
                receiver, index, ..
            } => {
                visit_expr(receiver, base_dir, diags);
                visit_expr(index, base_dir, diags);
            }
            Expr::Try { inner, .. }
            | Expr::UnaryNeg { inner, .. }
            | Expr::UnaryNot { inner, .. } => visit_expr(inner, base_dir, diags),
            Expr::Binary { lhs, rhs, .. } => {
                visit_expr(lhs, base_dir, diags);
                visit_expr(rhs, base_dir, diags);
            }
            Expr::Closure { body, .. } => visit_expr(body, base_dir, diags),
            Expr::IfExpr {
                cond,
                then_expr,
                else_expr,
                ..
            } => {
                visit_expr(cond, base_dir, diags);
                visit_expr(then_expr, base_dir, diags);
                visit_expr(else_expr, base_dir, diags);
            }
            Expr::MatchExpr {
                scrutinee, arms, ..
            } => {
                visit_expr(scrutinee, base_dir, diags);
                for arm in arms {
                    if let Some(g) = &mut arm.guard {
                        visit_expr(g, base_dir, diags);
                    }
                    visit_stmts(&mut arm.body, base_dir, diags);
                }
            }
            Expr::OrElse { expr: inner, fallback, .. } => {
                visit_expr(inner, base_dir, diags);
                visit_stmts(fallback, base_dir, diags);
            }
            Expr::Handle {
                expr: inner,
                arms,
                handler,
                ..
            } => {
                visit_expr(inner, base_dir, diags);
                for a in arms {
                    visit_expr(&mut a.body, base_dir, diags);
                }
                if let Some(h) = handler {
                    visit_expr(h, base_dir, diags);
                }
            }
            _ => {}
        }
    }

    fn visit_stmts(
        stmts: &mut [crate::ast::Stmt],
        base_dir: Option<&Path>,
        diags: &mut Vec<Diagnostic>,
    ) {
        use crate::ast::Stmt;
        for s in stmts {
            match s {
                Stmt::Let { init, .. }
                | Stmt::Assign { value: init, .. }
                | Stmt::IndexAssign { value: init, .. }
                | Stmt::Expr { expr: init, .. }
                | Stmt::Defer { expr: init, .. } => visit_expr(init, base_dir, diags),
                Stmt::Return { expr: Some(e), .. } => visit_expr(e, base_dir, diags),
                Stmt::If {
                    cond,
                    then_body,
                    else_body,
                    ..
                } => {
                    visit_expr(cond, base_dir, diags);
                    visit_stmts(then_body, base_dir, diags);
                    visit_stmts(else_body, base_dir, diags);
                }
                Stmt::While { cond, body, .. } => {
                    visit_expr(cond, base_dir, diags);
                    visit_stmts(body, base_dir, diags);
                }
                Stmt::ForRange {
                    start, end, body, ..
                } => {
                    visit_expr(start, base_dir, diags);
                    visit_expr(end, base_dir, diags);
                    visit_stmts(body, base_dir, diags);
                }
                Stmt::ForIn { iter, body, .. } => {
                    visit_expr(iter, base_dir, diags);
                    visit_stmts(body, base_dir, diags);
                }
                Stmt::Match {
                    scrutinee, arms, ..
                } => {
                    visit_expr(scrutinee, base_dir, diags);
                    for arm in arms {
                        if let Some(g) = &mut arm.guard {
                            visit_expr(g, base_dir, diags);
                        }
                        visit_stmts(&mut arm.body, base_dir, diags);
                    }
                }
                Stmt::GhostBlock { body, .. } => visit_stmts(body, base_dir, diags),
                _ => {}
            }
        }
    }

    let mut diags = Vec::new();
    for item in items {
        match item {
            Item::ConstDecl { value, .. } => visit_expr(value, base_dir, &mut diags),
            Item::FnDecl(f) => visit_stmts(&mut f.body, base_dir, &mut diags),
            Item::ImplDecl { methods, .. } => {
                for m in methods {
                    visit_stmts(&mut m.body, base_dir, &mut diags);
                }
            }
            _ => {}
        }
    }
    if diags.is_empty() {
        Ok(())
    } else {
        Err(diags)
    }
}

fn enforce_import_capability_firewall(
    path: &[String],
    items: &[Item],
    allowed_effects: Option<&[String]>,
    span: Span,
) -> Result<(), Vec<Diagnostic>> {
    let Some(allowed) = allowed_effects else {
        return Ok(());
    };
    let mut diags = Vec::new();
    for it in items {
        if let Item::FnDecl(f) = it {
            for eff in &f.effects {
                let is_eff_var = f
                    .generics
                    .iter()
                    .any(|(g, _)| g.strip_prefix('!') == Some(eff.as_str()));
                if !is_eff_var && !allowed.iter().any(|a| a == eff) {
                    let allow_desc = if allowed.is_empty() {
                        "!Pure".to_string()
                    } else {
                        allowed
                            .iter()
                            .map(|e| format!("!{e}"))
                            .collect::<Vec<_>>()
                            .join(", ")
                    };
                    diags.push(Diagnostic::error(
                        "E0426",
                        format!(
                            "Austral capability firewall violation: imported function `{}` from `{}` declares `!{eff}`, which is denied by `allow {allow_desc}`",
                            f.name,
                            path.join(".")
                        ),
                        span,
                    ));
                }
            }
        }
    }
    if diags.is_empty() {
        Ok(())
    } else {
        Err(diags)
    }
}

fn filter_imported_items(items: Vec<Item>, members: &[String]) -> Vec<Item> {
    if members.is_empty() {
        return items;
    }
    items
        .into_iter()
        .filter(|it| match it {
            Item::UnitDecl { name, .. }
            | Item::SpaceDecl { name, .. }
            | Item::TypeDecl { name, .. }
            | Item::EnumDecl { name, .. }
            | Item::TraitDecl { name, .. }
            | Item::ConstDecl { name, .. } => members.iter().any(|m| m == name),
            Item::FnDecl(f) => members.iter().any(|m| m == &f.name),
            _ => true,
        })
        .collect()
}

fn deduplicate_decls(items: Vec<Item>) -> Vec<Item> {
    let mut seen_units = BTreeSet::new();
    let mut seen_spaces = BTreeSet::new();
    let mut out = Vec::with_capacity(items.len());
    for it in items {
        match &it {
            Item::UnitDecl { name, .. } => {
                if seen_units.insert(name.clone()) {
                    out.push(it);
                }
            }
            Item::SpaceDecl { name, .. } => {
                if seen_spaces.insert(name.clone()) {
                    out.push(it);
                }
            }
            _ => out.push(it),
        }
    }
    out
}
