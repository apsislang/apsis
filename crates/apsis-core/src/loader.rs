//! Embedded `std.*` Modular Standard Library & Multi-File Workspace `import` Resolver.
//!
//! Resolves `import std.units.{...}`, `import std.space.{...}`, `import std.quantum.{...}`,
//! `import std.nn.{...}`, `import std.bio.{...}`, and relative workspace `.apsis` modules
//! with deterministic cycle detection and zero external package-registry dependencies.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use crate::ast::{Expr, Item, Module, Stmt};
use crate::diag::{Diagnostic, Span};
use crate::parse_source;

/// Canonical registry of all embedded `std.*` modules: `(path, category, description)`.
pub const STD_MODULES: &[(&str, &str, &str)] = &[
    ("std.core", "Core & Numerics", "Integer min, max, sign, absolute difference, saturation, ceiling division and powers of two."),
    ("std.math", "Core & Numerics", "Scalar math, interpolation, signed floor division, Euclidean remainder and greatest common divisor."),
    ("std.bits", "Core & Numerics", "Bit tests, population counts, masks, 32-bit rotations, field extraction and alignment."),
    ("std.stats", "Core & Numerics", "Three- and four-sample medians, mean and peak-to-peak spread for integer readings."),
    ("std.interval", "Core & Numerics", "Half-open interval membership, coverage, overlap, intersection length and gap in ticks."),
    ("std.simd", "Core & Numerics", "Four-lane Vec4 arithmetic, scaling, fused multiply-add, dot product, sum and squared norm."),
    ("std.units", "Physics & Geometry", "SI dimensional units (m, s, kg, N, J, W, Hz, K, rad, ...) and unit conversion helpers."),
    ("std.space", "Physics & Geometry", "3D coordinate spaces (World, Body, Camera, Lidar, Imu), dot/cross products, angle conversions."),
    ("std.orbit", "Aerospace & Safety", "Orbital mechanics (vis-viva, Hohmann transfer, B-dot detumbling, eclipse power) & CCSDS/CRC-16."),
    ("std.safety", "Aerospace & Safety", "Radiation-hardened TMR voting, Hamming(7,4) ECC, Modbus CRC-16, and watchdog timers."),
    ("std.control", "Aerospace & Safety", "PID control, integral clamping, slew-rate limiting, deadband and hysteresis."),
    ("std.aviation", "Aerospace & Safety", "DO-178C DAL-A avionics (Boeing AIMS / Airbus FBW / ARINC 653) and DO-278A AL-1 Air Traffic Control (FAA ERAM / Eurocontrol / TCAS)."),
    ("std.launch", "Aerospace & Safety", "ESA/NASA/ULA rocket & spacecraft GN&C (ECSS Cat-B / NASA Class-A, Ariane-5-proof conversions, Canadarm2) & ISO 26262 ASIL-D RSS."),
    ("std.recovery", "Aerospace & Safety", "SpaceX-inspired reusable booster simulation with inspection cycles and depot turnaround."),
    ("std.ev", "Aerospace & Safety", "Tesla-inspired EV simulation with battery headroom and regenerative braking energy budgets."),
    ("std.robotics", "Aerospace & Safety", "Joint travel, slew limits, differential-drive mixing, headings and wrapping encoder counts."),
    ("std.rail", "Aerospace & Safety", "CENELEC EN 50128 SIL-4 railway interlocking (TGV/SNCF/Siemens/Alstom) and ERTMS/ETCS & London Underground ATO braking curves."),
    ("std.medical", "Aerospace & Safety", "IEC 62304 Class C life-critical medical devices: Therac-25-proof radiation beam interlocks, pacemaker timing, and bolus-capped infusion."),
    ("std.os", "Systems & Bare Metal", "OS kernel primitives: 4K page alignment, lock-free SPSC ring-buffer math, EDF RTOS scheduler."),
    ("std.arena", "Systems & Bare Metal", "Deterministic region sizing, 8-byte alignment, capacity checks, and Blood/Vale-surpassing generational slot handles."),
    ("std.vec", "Systems & Bare Metal", "Linear ~Arena buffers with equality, counting, reductions, sorting, search and insertion bounds."),
    ("std.sync", "Systems & Bare Metal", "Freestanding synchronization: seqlock consistency, exponential backoff, and barrier checks."),
    ("std.bytes", "Systems & Bare Metal", "Big- and little-endian 16/24/32-bit wire decoding, sign extension and byte extraction."),
    ("std.calendar", "Systems & Bare Metal", "Gregorian date validation, leap years, month lengths and days remaining in a month."),
    ("std.time", "Systems & Bare Metal", "Monotonic ticks, saturating deadlines, sample freshness and wrapping 32-bit clocks."),
    ("std.io", "Systems & Bare Metal", "ZigZag encoding, base-128 varint lengths and bytes, and RFC 1071 checksums."),
    ("std.net", "Systems & Bare Metal", "IPv4 addresses, subnets, header and payload sizes, TCP flags, ephemeral ports and byte order."),
    ("std.dsp", "Systems & Bare Metal", "Real-time digital signal processing: EMA, 3-tap FIR, biquad IIR, RMS, and zero-crossing."),
    ("std.bpf", "Systems & Bare Metal", "Linux kernel eBPF & XDP packet filtering: XDP action verdicts, @layout flow headers, token-bucket rate limiters, and RFC 1071 checksum folding."),
    ("std.tx", "Data & Distributed", "JADE-inspired deterministic transaction helpers paired with linear ~Tx handles."),
    ("std.db", "Data & Distributed", "Embedded zero-GC MVCC tables, live reactive query views, 64-bit hash mixer, B-tree fanout, WAL & Bloom probes."),
    ("std.ascii", "Data & Distributed", "ASCII byte classification, identifier parsing, decimal digits and case conversion."),
    ("std.hex", "Data & Distributed", "Hexadecimal encoding and decoding of digits and byte pairs, including leading zeros."),
    ("std.utf8", "Data & Distributed", "Streaming UTF-8 validation, continuation counts, lead bytes and Unicode scalar widths."),
    ("std.csv", "Data & Distributed", "Streaming CSV record and field boundaries, doubled quotes and LF or CRLF endings."),
    ("std.decimal", "Data & Distributed", "Checked unsigned decimal parsing, two-digit ASCII fields and integer formatting."),
    ("std.text", "Data & Distributed", "SWAR byte scanning, NDJSON processing, JSON whitespace and escaped string sizing."),
    ("std.arrow", "Data & Distributed", "Columnar memory layout: 64-byte SIMD alignment, validity bitmaps, and slice lengths."),
    ("std.dist", "Data & Distributed", "Distributed consensus & replication: Raft quorum/term checks and CRDT merge primitives."),
    ("std.nn", "AI & Scientific", "Neural network activations, loss primitives, and sub-byte i4/i2 quantization & dequantization."),
    ("std.optim", "AI & Scientific", "SGD, momentum, AdamW, gradient clipping, weight averaging and learning rate schedules."),
    ("std.world", "AI & Scientific", "Physics world-model primitives: spring-damper, contact impulse, Coulomb friction, Verlet, AABB."),
    ("std.quantum", "AI & Scientific", "Quantum circuit helpers, Bloch/phase utilities, and state-vector observables."),
    ("std.crypto", "Security & Domains", "Constant-time primitives (ct_select, ct_eq_mask), NIST FIPS 203 ML-KEM NTT, and ~SecretBuf."),
    ("std.fin", "Security & Domains", "Fixed-point financial math: basis points, compound interest, and fee/risk calculations."),
    ("std.bio", "Security & Domains", "Bioinformatics & genomic helpers paired with 2-bit @literal DNA/RNA sequences."),
    ("std.chem", "Security & Domains", "Cheminformatics: CHNO molecular weight, Lipinski Rule of 5, ideal gas law, and pH/pOH."),
    ("std.ui", "Security & Domains", "Zero-GC native GUI layout, bounding-box hit-testing, RGBA8888 packing, and GPU SDF helpers."),
    ("std.chain", "Security & Domains", "Solana sBPF, EVM & zkVM smart-contract primitives: linear ~Lamports conservation, rent-exemption math, basis-point fees, constant-product AMM quotes, and signer/owner gates."),
    ("std.enterprise", "Enterprise & Banking", "Enterprise business & PostFinance-grade EFT: banker's half-even rounding, double-entry conservation, linear ~IdempotencyLease + fencing tokens, IBAN mod-97, tenant RBAC, and circuit breakers."),
    ("std.testing", "Testing", "Unit test assertions for integers, booleans, strings, closed ranges and floating-point tolerances."),
    ("std.bank", "Finance & Payments", "Account availability, debit checks, daily payment limits and independent approvals in minor units."),
    ("std.qrbill", "Finance & Payments", "Swiss QR-bill field checks and recursive Modulo 10 reference digits for CH and LI payments."),
    ("std.ledger", "Finance & Payments", "Single-currency journal balances, closing amounts and statement reconciliation."),
    ("std.fx", "Finance & Payments", "Fixed-point exchange quotes, spread and explicit fractional remainders."),
    ("std.risk", "Finance & Payments", "User-supplied exposure limits, concentration bounds, collateral haircuts and margin shortfall."),
    ("std.security", "Security & Governance", "Deny-by-default authorization predicates for trusted identity, tenant, time and policy inputs."),
    ("std.audit", "Security & Governance", "Event sequence continuity, clock ordering, retention holds and log field disclosure policy."),
    ("std.can", "Industrial & Energy", "Classical CAN and CAN FD identifier and payload layout checks."),
    ("std.modbus", "Industrial & Energy", "Modbus holding-register address spans, request quantities and response sizes."),
    ("std.plc", "Industrial & Energy", "Discrete scan-cycle simulation with edge detection, reset priority and elapsed timers."),
    ("std.energy", "Industrial & Energy", "Meter rollover, net grid exchange, interval energy and integer tariff accounting."),
    ("std.telemetry", "Systems & Bare Metal", "Wrapping sample counters, bounded batches and two-sided sensor timestamp checks."),
    ("std.inference", "AI & Scientific", "Inference planning for context windows, dense key/value caches and padded token batches."),
];

/// Returns built-in Apsis source text for embedded `std.*` modules.
pub fn builtin_std_module(path: &[String]) -> Option<&'static str> {
    let key = path.join(".");
    match key.as_str() {
        "std.bank" => Some(include_str!("stdlib/bank.apsis")),
        "std.qrbill" => Some(include_str!("stdlib/qrbill.apsis")),
        "std.ledger" => Some(include_str!("stdlib/ledger.apsis")),
        "std.fx" => Some(include_str!("stdlib/fx.apsis")),
        "std.risk" => Some(include_str!("stdlib/risk.apsis")),
        "std.security" => Some(include_str!("stdlib/security.apsis")),
        "std.audit" => Some(include_str!("stdlib/audit.apsis")),
        "std.can" => Some(include_str!("stdlib/can.apsis")),
        "std.modbus" => Some(include_str!("stdlib/modbus.apsis")),
        "std.plc" => Some(include_str!("stdlib/plc.apsis")),
        "std.energy" => Some(include_str!("stdlib/energy.apsis")),
        "std.telemetry" => Some(include_str!("stdlib/telemetry.apsis")),
        "std.inference" => Some(include_str!("stdlib/inference.apsis")),
        "std.testing" => Some(
            r#"
            /// Compare signed integers exactly, including both i64 endpoints.
            @verified
            fn equal_i64(actual: i64, expected: i64) -> bool
                ensures |ok| ok == (actual == expected)
            {
                return actual == expected
            }

            /// Check a closed interval. Reversed bounds contain no values.
            @verified
            fn in_range_i64(value: i64, low: i64, high: i64) -> bool
                ensures |ok| ok == (value >= low && value <= high)
            {
                return value >= low && value <= high
            }

            /// Compare using an inclusive absolute tolerance. Negative tolerances fail.
            fn approx_eq_f64(actual: f64, expected: f64, tolerance: f64) -> bool {
                if tolerance < 0.0 { return false }
                if actual == expected { return true }
                difference := actual - expected
                return difference >= -tolerance && difference <= tolerance
            }

            /// Fail the current test unless the condition is true.
            fn assert_true(condition: bool) { assert(condition) }

            /// Fail the current test if the condition is true.
            fn assert_false(condition: bool) { assert(!condition) }

            /// Require identical signed integers during test execution.
            fn assert_eq_i64(actual: i64, expected: i64) {
                assert(equal_i64(actual, expected))
            }

            /// Require distinct signed integers during test execution.
            fn assert_ne_i64(actual: i64, unexpected: i64) {
                assert(!equal_i64(actual, unexpected))
            }

            /// Require a signed integer inside the inclusive bounds.
            fn assert_in_range_i64(value: i64, low: i64, high: i64) {
                assert(in_range_i64(value, low, high))
            }

            /// Require an exact string match, including case.
            fn assert_eq_str(actual: str, expected: str) {
                assert(str_eq(actual, expected))
            }

            /// Require two floating-point values within the specified absolute tolerance.
            fn assert_near_f64(actual: f64, expected: f64, tolerance: f64) {
                assert(approx_eq_f64(actual, expected, tolerance))
            }
            "#,
        ),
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

            /// Converts milliseconds to seconds (`ms_val * 0.001`).
            fn ms_to_s(ms_val: f64) -> f64 {
                return ms_val * 0.001
            }
            /// Converts microseconds to seconds (`us_val * 1e-6`).
            fn us_to_s(us_val: f64) -> f64 {
                return us_val * 0.000001
            }
            /// Converts kilometers to meters (`km_val * 1000.0`).
            fn km_to_m(km_val: f64) -> f64 {
                return km_val * 1000.0
            }
            /// Converts temperature from degrees Celsius to Kelvin (`c + 273.15`).
            fn celsius_to_kelvin(c: f64) -> f64 {
                return c + KELVIN_OFFSET
            }
            /// Converts temperature from Kelvin to degrees Celsius (`k - 273.15`).
            fn kelvin_to_celsius(k: f64) -> f64 {
                return k - KELVIN_OFFSET
            }

            /// Convert seconds to milliseconds.
            fn s_to_ms(seconds: f64) -> f64 { return seconds * 1000.0 }

            /// Convert meters to kilometers.
            fn m_to_km(meters: f64) -> f64 { return meters / 1000.0 }

            /// Convert kilometers per hour to meters per second.
            fn kmh_to_mps(kmh: f64) -> f64 { return kmh / 3.6 }

            /// Convert meters per second to kilometers per hour.
            fn mps_to_kmh(mps: f64) -> f64 { return mps * 3.6 }

            /// Convert watt-hours to joules.
            fn wh_to_j(wh: f64) -> f64 { return wh * 3600.0 }

            /// Convert joules to watt-hours.
            fn j_to_wh(joules: f64) -> f64 { return joules / 3600.0 }
            "#,
        ),
        "std.tx" => Some(
            r#"
            // JADE-inspired deterministic transactional primitives (paired with linear `~Tx` handles)
            /// Increments a transaction version counter by 1 on commit.
            fn tx_version_bump(ver: i64) -> i64 {
                return ver + 1
            }
            /// Returns 1 if the snapshot `read_ver` still matches `current_ver` (no write conflict), else 0.
            fn tx_isolation_ok(read_ver: i64, current_ver: i64) -> i64 {
                if read_ver == current_ver {
                    return 1
                }
                return 0
            }
            /// Applies `delta` to `base` when `ok` is non-zero; otherwise returns `base` unchanged (rollback).
            fn tx_stage_delta(base: i64, delta: i64, ok: i64) -> i64 {
                if ok != 0 {
                    return base + delta
                }
                return base
            }

            /// A savepoint can be restored only within its original transaction and retained log prefix.
            @verified
            fn tx_savepoint_valid(tx_id: i64, saved_id: i64, mark: i64, log_len: i64) -> bool
                ensures |ok| ok == (tx_id == saved_id && mark >= 0 && mark <= log_len)
            {
                return tx_id == saved_id && mark >= 0 && mark <= log_len
            }
            "#,
        ),
        "std.stats" => Some(include_str!("stdlib/stats.apsis")),
        "std.interval" => Some(include_str!("stdlib/interval.apsis")),
        "std.simd" => Some(
            r#"
            type Vec4 = { x: f64, y: f64, z: f64, w: f64 }

            /// Constructs a 4-lane `Vec4` from `(x, y, z, w)` components.
            fn vec4(x: f64, y: f64, z: f64, w: f64) -> Vec4 {
                return Vec4 { x: x, y: y, z: z, w: w }
            }
            /// Broadcasts a single scalar `s` across all four lanes of a `Vec4`.
            fn vec4_splat(s: f64) -> Vec4 {
                return Vec4 { x: s, y: s, z: s, w: s }
            }
            /// Multiplies every lane of `a` by scalar `s`.
            fn vec4_scale(a: Vec4, s: f64) -> Vec4 {
                return Vec4 { x: a.x * s, y: a.y * s, z: a.z * s, w: a.w * s }
            }
            /// Computes fused multiply-add `a * s + bias` across all four lanes.
            fn vec4_fma_scalar(a: Vec4, s: f64, bias: f64) -> Vec4 {
                return Vec4 {
                    x: a.x * s + bias,
                    y: a.y * s + bias,
                    z: a.z * s + bias,
                    w: a.w * s + bias,
                }
            }
            /// Returns the horizontal sum `a.x + a.y + a.z + a.w` of all four lanes.
            fn vec4_sum(a: Vec4) -> f64 {
                return a.x + a.y + a.z + a.w
            }
            /// Returns the squared Euclidean norm `x^2 + y^2 + z^2 + w^2` of `a`.
            fn vec4_norm_sq(a: Vec4) -> f64 {
                return a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w
            }

            /// Add corresponding lanes of two four-element vectors.
            fn vec4_add(a: Vec4, b: Vec4) -> Vec4 {
                return Vec4 { x: a.x + b.x, y: a.y + b.y, z: a.z + b.z, w: a.w + b.w }
            }

            /// Subtract corresponding lanes.
            fn vec4_sub(a: Vec4, b: Vec4) -> Vec4 {
                return Vec4 { x: a.x - b.x, y: a.y - b.y, z: a.z - b.z, w: a.w - b.w }
            }

            /// Multiply corresponding lanes without reducing the result.
            fn vec4_mul(a: Vec4, b: Vec4) -> Vec4 {
                return Vec4 { x: a.x * b.x, y: a.y * b.y, z: a.z * b.z, w: a.w * b.w }
            }

            /// Four-lane dot product.
            fn vec4_dot(a: Vec4, b: Vec4) -> f64 {
                return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w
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

            /// Computes the 3D dot product `ax*bx + ay*by + az*bz`.
            fn dot3(ax: f64, ay: f64, az: f64, bx: f64, by: f64, bz: f64) -> f64 {
                return ax * bx + ay * by + az * bz
            }
            /// Returns the squared Euclidean length `x^2 + y^2 + z^2` of a 3D vector.
            fn norm_sq3(x: f64, y: f64, z: f64) -> f64 {
                return x * x + y * y + z * z
            }
            /// Returns the X component of the 3D cross product `a × b` (`ay*bz - az*by`).
            fn cross_x(ay: f64, az: f64, by: f64, bz: f64) -> f64 {
                return ay * bz - az * by
            }
            /// Returns the Y component of the 3D cross product `a × b` (`az*bx - ax*bz`).
            fn cross_y(ax: f64, az: f64, bx: f64, bz: f64) -> f64 {
                return az * bx - ax * bz
            }
            /// Returns the Z component of the 3D cross product `a × b` (`ax*by - ay*bx`).
            fn cross_z(ax: f64, ay: f64, bx: f64, by: f64) -> f64 {
                return ax * by - ay * bx
            }
            /// Converts an angle from degrees to radians (`deg * pi / 180`).
            fn deg_to_rad(deg: f64) -> f64 {
                return deg * 0.017453292519943295
            }
            /// Converts an angle from radians to degrees (`rad * 180 / pi`).
            fn rad_to_deg(rad: f64) -> f64 {
                return rad * 57.29577951308232
            }
            /// Linearly interpolates between `a` and `b` by factor `t` (`a + (b - a) * t`).
            fn lerp_f64(a: f64, b: f64, t: f64) -> f64 {
                return a + (b - a) * t
            }

            /// Squared Euclidean distance between two points in the same frame.
            fn distance_sq3(ax: f64, ay: f64, az: f64, bx: f64, by: f64, bz: f64) -> f64 {
                return norm_sq3(ax - bx, ay - by, az - bz)
            }

            /// Test a point against a closed sphere in the same frame. Negative radii are invalid.
            fn point_in_sphere(x: f64, y: f64, z: f64, cx: f64, cy: f64, cz: f64, radius: f64) -> bool {
                if radius < 0.0 { return false }
                return distance_sq3(x, y, z, cx, cy, cz) <= radius * radius
            }
            "#,
        ),
        "std.quantum" => Some(
            r#"
            unit rad

            /// Computes Born measurement probability `|re + i*im|^2 = re^2 + im^2` from a complex amplitude.
            fn born_prob(re: f64, im: f64) -> f64 {
                return re * re + im * im
            }
            /// Computes the Pauli-Z expectation value `⟨Z⟩ = p0 - p1` from |0⟩ and |1⟩ probabilities.
            fn pauli_z_expect(p0: f64, p1: f64) -> f64 {
                return p0 - p1
            }
            /// Computes single-qubit state fidelity `|⟨a|b⟩|^2` from two complex amplitudes.
            fn fidelity_1q(a_re: f64, a_im: f64, b_re: f64, b_im: f64) -> f64 {
                ov_re := a_re * b_re + a_im * b_im
                ov_im := a_re * b_im - a_im * b_re
                return ov_re * ov_re + ov_im * ov_im
            }
            /// Returns the Quantum Fourier Transform controlled-phase rotation angle `2*pi / 2^k`.
            fn qft_phase_angle(k: i64) -> f64 {
                mut denom: f64 = 1.0
                mut i: i64 = 0
                while i < k {
                    denom = denom * 2.0
                    i += 1
                }
                return 6.283185307179586 / denom
            }

            /// Total probability of a single qubit given the real and imaginary parts of its amplitudes.
            fn qubit_norm_sq(ar: f64, ai: f64, br: f64, bi: f64) -> f64 {
                return born_prob(ar, ai) + born_prob(br, bi)
            }

            /// Pauli-X expectation for normalized amplitudes a and b.
            fn pauli_x_expect(ar: f64, ai: f64, br: f64, bi: f64) -> f64 {
                return 2.0 * (ar * br + ai * bi)
            }

            /// Pauli-Y expectation for normalized amplitudes a and b.
            fn pauli_y_expect(ar: f64, ai: f64, br: f64, bi: f64) -> f64 {
                return 2.0 * (ar * bi - ai * br)
            }
            "#,
        ),
        "std.nn" => Some(
            r#"
            /// Applies Rectified Linear Unit activation: returns `x` if `x > 0.0`, else `0.0`.
            fn relu_f64(x: f64) -> f64 {
                if x > 0.0 {
                    return x
                } else {
                    return 0.0
                }
            }
            /// Applies Leaky ReLU activation: returns `x` if `x > 0.0`, else `alpha * x`.
            fn leaky_relu_f64(x: f64, alpha: f64) -> f64 {
                if x > 0.0 {
                    return x
                } else {
                    return alpha * x
                }
            }
            /// Computes scalar squared error `(pred - target)^2`.
            fn mse_scalar_f64(pred: f64, target: f64) -> f64 {
                d := pred - target
                return d * d
            }
            /// Computes smooth Huber loss: quadratic `0.5 * d^2` for `|d| <= delta` and linear beyond.
            fn huber_loss_f64(pred: f64, target: f64, delta: f64) -> f64 {
                mut d := pred - target
                if d < 0.0 { d = 0.0 - d }
                if d <= delta {
                    return 0.5 * d * d
                } else {
                    return delta * (d - 0.5 * delta)
                }
            }
            /// Computes a fast branchless rational sigmoid approximation `0.5 * (x / (1 + |x|) + 1)` in `(0, 1)`.
            fn fast_sigmoid_f64(x: f64) -> f64 {
                mut ax := x
                if ax < 0.0 { ax = 0.0 - ax }
                return 0.5 * (x / (1.0 + ax) + 1.0)
            }
            /// Packs two 4-bit signed quantized weights (`lo`, `hi`) into a single 8-bit byte.
            fn quant_i4_pack2(lo: i64, hi: i64) -> i64 {
                return (lo & 15) | ((hi & 15) << 4)
            }
            /// Unpacks and sign-extends the low 4-bit signed weight (`-8..=7`) from a packed byte.
            fn quant_i4_unpack_lo(byte: i64) -> i64 {
                raw := byte & 15
                if raw >= 8 {
                    return raw - 16
                }
                return raw
            }
            /// Unpacks and sign-extends the high 4-bit signed weight (`-8..=7`) from a packed byte.
            fn quant_i4_unpack_hi(byte: i64) -> i64 {
                raw := (byte >> 4) & 15
                if raw >= 8 {
                    return raw - 16
                }
                return raw
            }
            /// Packs four 2-bit quantized weights (`a`, `b`, `c`, `d`) into a single 8-bit byte.
            fn quant_i2_pack4(a: i64, b: i64, c: i64, d: i64) -> i64 {
                return (a & 3) | ((b & 3) << 2) | ((c & 3) << 4) | ((d & 3) << 6)
            }
            /// Unpacks and sign-extends the 2-bit signed weight (`-2..=1`) at lane `0..=3`.
            fn quant_i2_unpack(byte: i64, lane: i64) -> i64 {
                raw := (byte >> ((lane & 3) * 2)) & 3
                if raw >= 2 {
                    return raw - 4
                }
                return raw
            }
            /// Dequantizes an integer weight `q` back to `f64` via `(q - zero_point) * scale`.
            fn dequant_affine_f64(q: i64, scale: f64, zero_point: i64) -> f64 {
                return i64_to_f64(q - zero_point) * scale
            }

            /// Bounded rectified linear activation in [0, 6].
            fn relu6_f64(x: f64) -> f64 {
                if x <= 0.0 { return 0.0 }
                if x >= 6.0 { return 6.0 }
                return x
            }

            /// Piecewise linear sigmoid with breakpoints at -3 and 3.
            fn hard_sigmoid_f64(x: f64) -> f64 {
                return relu6_f64(x + 3.0) / 6.0
            }

            /// Hard swish activation using the same breakpoints as hard_sigmoid_f64.
            fn hard_swish_f64(x: f64) -> f64 {
                return x * hard_sigmoid_f64(x)
            }
            "#,
        ),
        "std.math" => Some(
            r#"
            /// Returns the absolute value `|x|` of a 64-bit floating-point number.
            fn abs_f64(x: f64) -> f64 {
                if x < 0.0 { return 0.0 - x } else { return x }
            }
            /// Returns the absolute value `|x|` of a signed 64-bit integer.
            fn abs_i64(x: i64) -> i64 {
                if x < 0 { return 0 - x } else { return x }
            }
            /// Returns the smaller of two `f64` values.
            fn min_f64(a: f64, b: f64) -> f64 {
                if a < b { return a } else { return b }
            }
            /// Returns the larger of two `f64` values.
            fn max_f64(a: f64, b: f64) -> f64 {
                if a > b { return a } else { return b }
            }
            /// Returns the smaller of two `i64` values.
            fn min_i64(a: i64, b: i64) -> i64 {
                if a < b { return a } else { return b }
            }
            /// Returns the larger of two `i64` values.
            fn max_i64(a: i64, b: i64) -> i64 {
                if a > b { return a } else { return b }
            }
            /// Restricts `x` to the inclusive range `[lo, hi]`.
            fn clamp_f64(x: f64, lo: f64, hi: f64) -> f64 {
                if x < lo { return lo }
                if x > hi { return hi }
                return x
            }
            /// Restricts integer `x` to the inclusive range `[lo, hi]`.
            fn clamp_i64(x: i64, lo: i64, hi: i64) -> i64 {
                if x < lo { return lo }
                if x > hi { return hi }
                return x
            }
            /// Linearly interpolates between `a` and `b` by factor `t` (`a + (b - a) * t`).
            fn lerp_f64(a: f64, b: f64, t: f64) -> f64 {
                return a + (b - a) * t
            }
            /// Computes the square root of `x` using 12 Newton-Raphson iterations (returns `0.0` for `x <= 0.0`).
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
            /// Computes integer exponentiation `base^exp` via binary exponentiation (for `exp >= 0`).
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
            /// Computes the greatest common divisor of `|a|` and `|b|` via Euclid's algorithm.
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

            /// Floor division by a positive divisor, including for negative coordinates.
            fn floor_div_i64(n: i64, divisor: i64 in 1..=9223372036854775807) -> i64 {
                q := n / divisor
                if n % divisor < 0 { return q - 1 }
                return q
            }

            /// Nonnegative remainder for a positive modulus. Useful for wrapping indices.
            fn rem_euclid_i64(n: i64, modulus: i64 in 1..=9223372036854775807) -> i64 {
                r := n % modulus
                if r < 0 { return r + modulus }
                return r
            }
            "#,
        ),
        "std.bits" => Some(
            r#"
            /// Returns `true` if `n` is divisible by 2 (`(n & 1) == 0`).
            fn is_even(n: i64) -> bool {
                return (n & 1) == 0
            }
            /// Returns `true` if `n` is odd (`(n & 1) != 0`).
            fn is_odd(n: i64) -> bool {
                return (n & 1) != 0
            }
            /// Extracts bit `bit` (`0` or `1`) from integer `x`.
            fn get_bit(x: i64, bit: i64) -> i64 {
                return (x >> bit) & 1
            }
            /// Returns `x` with bit `bit` set to `1`.
            fn set_bit(x: i64, bit: i64) -> i64 {
                return x | (1 << bit)
            }
            /// Returns `x` with bit `bit` cleared to `0`.
            fn clear_bit(x: i64, bit: i64) -> i64 {
                return x & (x ^ (1 << bit))
            }
            /// Returns `x` with bit `bit` flipped (`0 <-> 1`).
            fn toggle_bit(x: i64, bit: i64) -> i64 {
                return x ^ (1 << bit)
            }
            /// Counts the number of set (`1`) bits (Hamming weight) in `x`.
            fn popcount_u64(x: i64) -> i64 {
                mut v := x
                mut count := 0
                while v != 0 {
                    count = count + (v & 1)
                    v = v >> 1
                }
                return count
            }
            /// Round up to a multiple of align. A nonpositive alignment leaves n unchanged.
            fn align_up(n: i64, align: i64) -> i64 {
                if align <= 1 { return n }
                rem := n % align
                if rem < 0 { return n - rem }
                if rem == 0 {
                    return n
                } else {
                    return n + (align - rem)
                }
            }

            /// Mask covering the specified number of low bits, including zero and all 32.
            fn low_mask_u32(width: i64 in 0..=32) -> i64 {
                return (1 << width) - 1
            }

            /// Extract a field from the low 32 bits. Bit zero is least significant.
            fn extract_u32(word: i64, offset: i64 in 0..=31, width: i64 in 0..=32) -> i64
                requires offset + width <= 32
            {
                return (word >> offset) & low_mask_u32(width)
            }

            /// Rotate the low 32 bits to the left. Counts wrap modulo 32.
            fn rotl32(word: i64, count: i64) -> i64 {
                n := count & 31
                x := word & 4294967295
                return ((x << n) | (x >> (32 - n))) & 4294967295
            }

            /// Rotate the low 32 bits to the right. Counts wrap modulo 32.
            fn rotr32(word: i64, count: i64) -> i64 {
                return rotl32(word, 32 - (count & 31))
            }
            "#,
        ),
        "std.crypto" => Some(
            r#"
            /// Constant-time branchless select: returns `a` when `mask == -1`, or `b` when `mask == 0`.
            fn ct_select_i64(mask: i64, a: i64, b: i64) -> i64 {
                return b ^ ((a ^ b) & mask)
            }
            /// Constant-time zero test: returns `-1` (all ones) if `x == 0`, else `0`.
            fn ct_is_zero_mask(x: i64) -> i64 {
                nz := (x | (0 - x)) >> 63
                return 0 - (1 - nz)
            }
            /// Constant-time equality mask: returns `-1` if `a == b`, else `0`.
            fn ct_eq_mask_i64(a: i64, b: i64) -> i64 {
                return ct_is_zero_mask(a ^ b)
            }
            /// Constant-time inequality mask: returns `-1` if `a != b`, else `0`.
            fn ct_ne_mask_i64(a: i64, b: i64) -> i64 {
                return ct_eq_mask_i64(a, b) ^ (0 - 1)
            }
            /// Rotates 64-bit integer `x` left by `r` bits.
            fn rotl64(x: i64, r: i64) -> i64 {
                return (x << r) | (x >> (64 - r))
            }
            /// Rotates 64-bit integer `x` right by `r` bits.
            fn rotr64(x: i64, r: i64) -> i64 {
                return (x >> r) | (x << (64 - r))
            }
            /// Constant-time branchless select on `Secret[i64]` values without leaking timing side channels.
            fn ct_select_secret(mask: Secret[i64], a: Secret[i64], b: Secret[i64]) -> Secret[i64] {
                return b ^ ((a ^ b) & mask)
            }
            /// Constant-time equality test on `Secret[i64]` values: returns `Secret(-1)` if equal, else `Secret(0)`.
            fn ct_eq_mask_secret(a: Secret[i64], b: Secret[i64]) -> Secret[i64] {
                diff := a ^ b
                nz := (diff | (0 - diff)) >> 63
                return 0 - (1 - nz)
            }
            /// Rotates a `Secret[i64]` value left by `r` bits in constant time.
            fn rotl64_secret(x: Secret[i64], r: i64) -> Secret[i64] {
                return (x << r) | (x >> (64 - r))
            }
            /// Rotates a `Secret[i64]` value right by `r` bits in constant time.
            fn rotr64_secret(x: Secret[i64], r: i64) -> Secret[i64] {
                return (x >> r) | (x << (64 - r))
            }
            /// Constant-time Barrett reduction modulo `q = 3329` (NIST FIPS 203 ML-KEM) with zero branches or divisions.
            fn mlkem_barrett_reduce(a: Secret[i64]) -> Secret[i64] {
                t := (a * secret(20158)) >> 26
                r := a - t * secret(3329)
                d := r - secret(3329)
                sel := secret(0) - (d >> 63)
                return ct_select_secret(sel, r, d)
            }
            /// Constant-time modular addition `(a + b) mod 3329` for ML-KEM polynomial coefficients.
            fn mlkem_add_q(a: Secret[i64], b: Secret[i64]) -> Secret[i64] {
                s := a + b
                d := s - secret(3329)
                sel := secret(0) - (d >> 63)
                return ct_select_secret(sel, s, d)
            }
            /// Constant-time modular subtraction `(a - b) mod 3329` for ML-KEM polynomial coefficients.
            fn mlkem_sub_q(a: Secret[i64], b: Secret[i64]) -> Secret[i64] {
                return mlkem_add_q(a + secret(3329) - b, secret(0))
            }
            /// Constant-time modular multiplication `(a * b) mod 3329` via Barrett reduction.
            fn mlkem_mul_q(a: Secret[i64], b: Secret[i64]) -> Secret[i64] {
                return mlkem_barrett_reduce(a * b)
            }
            /// Computes the lower branch `(a + b * zeta) mod 3329` of a Cooley-Tukey ML-KEM NTT butterfly.
            fn mlkem_ntt_butterfly_lo(a: Secret[i64], b: Secret[i64], zeta: i64) -> Secret[i64] {
                t := mlkem_mul_q(b, secret(zeta))
                return mlkem_add_q(a, t)
            }
            /// Computes the upper branch `(a - b * zeta) mod 3329` of a Cooley-Tukey ML-KEM NTT butterfly.
            fn mlkem_ntt_butterfly_hi(a: Secret[i64], b: Secret[i64], zeta: i64) -> Secret[i64] {
                t := mlkem_mul_q(b, secret(zeta))
                return mlkem_sub_q(a, t)
            }

            /// PKCS#7 padding byte count for a public message length. Aligned inputs need a full block.
            @verified
            fn pkcs7_padding_len(bytes: i64 in 0..=9223372036854775807, block_size: i64 in 1..=255) -> i64
                ensures |n| n >= 1 && n <= block_size
            {
                return block_size - bytes % block_size
            }
            "#,
        ),
        "std.fin" => Some(
            r#"
            const BPS_SCALE: i64 = 10000
            const CENTS_PER_UNIT: i64 = 100
            /// Computes `amount * bps / 10000` (basis-point scaling in fixed-point integer units).
            fn apply_bps(amount: i64, bps: i64) -> i64 {
                return (amount * bps) / BPS_SCALE
            }
            /// Deducts a basis-point fee from `gross` (`gross - apply_bps(gross, fee_bps)`).
            fn net_after_fee_bps(gross: i64, fee_bps: i64) -> i64 {
                return gross - apply_bps(gross, fee_bps)
            }
            /// Compounds `principal` at `rate_bps` basis points per period for `periods` steps.
            fn compound_bps(principal: i64, rate_bps: i64, periods: i64) -> i64 {
                mut acc: i64 = principal
                mut i: i64 = 0
                while i < periods {
                    acc = acc + apply_bps(acc, rate_bps)
                    i = i + 1
                }
                return acc
            }
            /// Computes European call option intrinsic payoff `max(spot - strike, 0.0)`.
            fn call_payoff_f64(spot: f64, strike: f64) -> f64 {
                diff := spot - strike
                if diff > 0.0 {
                    return diff
                }
                return 0.0
            }
            /// Computes European put option intrinsic payoff `max(strike - spot, 0.0)`.
            fn put_payoff_f64(spot: f64, strike: f64) -> f64 {
                diff := strike - spot
                if diff > 0.0 {
                    return diff
                }
                return 0.0
            }
            /// Computes simple percentage return `(end_val - start_val) / start_val`.
            fn simple_yield_f64(start_val: f64, end_val: f64) -> f64 {
                return (end_val - start_val) / start_val
            }

            /// Realized profit or loss in minor currency units, after both entry and exit fees.
            @verified
            fn realized_pnl(
                cost: i64 in 0..=4294967295,
                proceeds: i64 in 0..=4294967295,
                entry_fee: i64 in 0..=4294967295,
                exit_fee: i64 in 0..=4294967295,
            ) -> i64
                ensures |p| p + cost + entry_fee + exit_fee == proceeds
                ensures |p| p <= proceeds && p >= -12884901885
            {
                return proceeds - cost - entry_fee - exit_fee
            }
            "#,
        ),
        "std.bio" => Some(
            r#"
            const DNA_A: i64 = 0
            const DNA_C: i64 = 1
            const DNA_G: i64 = 2
            const DNA_T: i64 = 3
            /// Returns the Watson-Crick complement of a 2-bit DNA base (`A<->T`, `C<->G`).
            fn dna_complement_base(b: i64) -> i64 {
                return (b & 3) ^ 3
            }
            /// Computes the reverse complement of a 2-bit packed DNA k-mer of length `len`.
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
            /// Counts the number of Guanine (`G`) and Cytosine (`C`) bases in a 2-bit packed DNA k-mer.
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
            /// Computes the base-wise Hamming distance between two 2-bit packed DNA k-mers of length `len`.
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

            /// Storage bytes for a two-bit sequence, including a partial final byte.
            @verified
            fn packed_dna_bytes(count: i64 in 0..=4294967295) -> i64
                ensures |n| n * 4 >= count && n * 4 <= count + 3
                ensures |n| n == (count + 3) / 4
            {
                return (count + 3) / 4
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
            /// Computes the semi-major axis `(r_periapsis + r_apoapsis) / 2` of a Hohmann transfer ellipse.
            fn hohmann_semi_major(r_periapsis: f64, r_apoapsis: f64) -> f64 {
                return (r_periapsis + r_apoapsis) * 0.5
            }
            /// Computes orbital eccentricity `(r_apoapsis - r_periapsis) / (r_apoapsis + r_periapsis)`.
            fn orbit_eccentricity(r_periapsis: f64, r_apoapsis: f64) -> f64 {
                return (r_apoapsis - r_periapsis) / (r_apoapsis + r_periapsis)
            }
            /// Computes squared orbital velocity `v^2 = mu * (2/r - 1/a)` via the vis-viva equation.
            fn vis_viva_speed_sq(mu: f64, r: f64, a: f64) -> f64 {
                return mu * ((2.0 / r) - (1.0 / a))
            }
            /// Computes squared Keplerian orbital period `T^2 = 4*pi^2 * a^3 / mu`.
            fn orbital_period_sq(a: f64, mu: f64) -> f64 {
                // 4 * pi^2 = 39.47841760435743
                return (39.47841760435743 * a * a * a) / mu
            }
            /// Computes magnetorquer B-dot detumbling dipole command `m = -k_gain * (b_now - b_prev) / dt`.
            fn detumble_bdot_torque(b_prev: f64, b_now: f64, dt: f64, k_gain: f64) -> f64 {
                // Standard B-dot magnetic detumbling law: m = -k * (dB/dt)
                b_dot := (b_now - b_prev) / dt
                return (0.0 - k_gain) * b_dot
            }
            /// Returns `true` if solar generation covers `load_mw` or battery reserve meets `min_batt_pct`.
            fn solar_power_budget_ok(gen_mw: i64, load_mw: i64, batt_pct: i64, min_batt_pct: i64) -> bool {
                if gen_mw >= load_mw {
                    return true
                }
                return batt_pct >= min_batt_pct
            }
            /// Updates a CCSDS CRC-16-CCITT FALSE checksum (`poly 0x1021`) with one input byte.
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
            /// Packs a 16-bit CCSDS 133.0-B-2 Packet Identification word (`type`, secondary header flag, 11-bit APID).
            fn ccsds_pack_id_word(pkt_type: i64, sec_hdr: i64, apid: i64) -> i64 {
                // CCSDS 133.0-B-2 Packet ID (16 bits): [ver:3=0 | type:1 | shf:1 | apid:11]
                return ((pkt_type & 1) << 12) | ((sec_hdr & 1) << 11) | (apid & 2047)
            }
            /// Packs a 16-bit CCSDS 133.0-B-2 Sequence Control word (2-bit sequence flags and 14-bit counter).
            fn ccsds_pack_seq_word(seq_flags: i64, seq_count: i64) -> i64 {
                // CCSDS 133.0-B-2 Sequence Control (16 bits): [flags:2 | count:14]
                return ((seq_flags & 3) << 14) | (seq_count & 16383)
            }

            /// Extract the 11-bit application identifier from a packed CCSDS packet ID.
            @verified
            fn ccsds_apid(word: i64 in 0..=65535) -> i64
                ensures |id| id >= 0 && id <= 2047
                ensures |id| id == word % 2048
            {
                return word % 2048
            }

            /// Extract the 14-bit packet sequence count, excluding the segmentation flags.
            @verified
            fn ccsds_seq_count(word: i64 in 0..=65535) -> i64
                ensures |n| n >= 0 && n <= 16383
                ensures |n| n == word % 16384
            {
                return word % 16384
            }

            /// Advance the 14-bit packet sequence count, wrapping to zero.
            @verified
            fn ccsds_next_seq(n: i64 in 0..=16383) -> i64
                ensures |next| next >= 0 && next <= 16383
                ensures |next| next == (if n == 16383 { 0 } else { n + 1 })
            {
                if n == 16383 { return 0 }
                return n + 1
            }
            "#,
        ),
        "std.safety" => Some(
            r#"
            // Space / Avionics / Medical / Rail / Industrial Fault-Tolerance Primitives
            const TMR_FAULT: i64 = -1
            /// Bitwise Triple Modular Redundancy (TMR) majority vote `(a & b) | (b & c) | (a & c)` masking any single-bit SEU flip.
            fn tmr_vote_i64(a: i64, b: i64, c: i64) -> i64 {
                // Bitwise Triple Modular Redundancy (TMR) majority voter:
                // tolerates any single-event upset (SEU) bit flip in space/avionics!
                return (a & b) | (b & c) | (a & c)
            }
            /// Returns a bitmask of positions where TMR replicas `a`, `b`, and `c` disagree (`0` means unanimous).
            fn tmr_disagreement_mask(a: i64, b: i64, c: i64) -> i64 {
                return (a ^ b) | (b ^ c)
            }
            /// Returns `true` if non-negative elapsed time since `last_kick_ms` is within `timeout_ms` (overflow-safe for all `i64` inputs).
            fn watchdog_ok(now_ms: i64, last_kick_ms: i64, timeout_ms: i64) -> bool {
                if now_ms < last_kick_ms || last_kick_ms < 0 || timeout_ms < 0 {
                    return false
                }
                return (now_ms - last_kick_ms) <= timeout_ms
            }
            /// Updates a Modbus RTU CRC-16 checksum (reflected poly `0xA001`) with one input byte.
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
            /// Encodes a 4-bit payload into a 7-bit Hamming(7,4) single-error-correcting codeword.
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
            /// Decodes a 7-bit Hamming(7,4) codeword, correcting any single-bit flip and returning the 4-bit payload.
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
                if syn >= 1 && syn <= 7 {
                    fixed = fixed ^ (1 << (syn - 1))
                }
                d0 := (fixed >> 2) & 1
                d1 := (fixed >> 4) & 1
                d2 := (fixed >> 5) & 1
                d3 := (fixed >> 6) & 1
                return d0 | (d1 << 1) | (d2 << 2) | (d3 << 3)
            }
            /// Universal sliding-window anti-replay check for RF/CAN/AFDX/network frames: accepts `seq > highest_seq` (strictly newer) and rejects duplicates or frames older than `highest_seq - window_span`.
            fn replay_window_accept(
                seq: i64 in 0..=1000000000,
                highest_seq: i64 in 0..=1000000000,
                window_span: i64 in 0..=1048576,
            ) -> bool
                ensures |ok| ((!ok) || (seq > 0 && (seq > highest_seq || (highest_seq - seq) < window_span)))
            {
                if seq <= 0 {
                    return false
                }
                if seq > highest_seq {
                    return true
                }
                if seq == highest_seq {
                    return false
                }
                return (highest_seq - seq) < window_span
            }
            /// Universal monotonic fencing epoch gate across buses, actuators, and services: rejects zombie/stale retries whose `cmd_epoch < active_epoch`.
            fn monotonic_epoch_accept(cmd_epoch: i64, active_epoch: i64) -> bool
                ensures |ok| (ok == (cmd_epoch > 0 && cmd_epoch >= active_epoch))
            {
                return cmd_epoch > 0 && cmd_epoch >= active_epoch
            }
            /// Real-time control-loop retry budget guard: permits a retry only when `elapsed_ms + next_delay_ms <= budget_ms` (preventing retry storms past WCET/control deadlines).
            fn retry_deadline_allows(
                elapsed_ms: i64 in 0..=10000000,
                next_delay_ms: i64 in 0..=10000000,
                budget_ms: i64 in 0..=10000000,
            ) -> bool
                ensures |ok| (ok == ((elapsed_ms + next_delay_ms) <= budget_ms))
            {
                return (elapsed_ms + next_delay_ms) <= budget_ms
            }
            /// Universal exact-once command state transition: returns `next_state` iff `cmd_seq > last_applied_seq`, else preserves `cur_state` under duplicate retries.
            fn idempotent_cmd_apply(
                cur_state: i64,
                next_state: i64,
                cmd_seq: i64,
                last_applied_seq: i64,
            ) -> i64
                ensures |st| ((cmd_seq > last_applied_seq && st == next_state) || (cmd_seq <= last_applied_seq && st == cur_state))
            {
                if cmd_seq > last_applied_seq {
                    return next_state
                }
                return cur_state
            }

            /// True when two or more complete readings agree, even if the third differs.
            @verified
            fn tmr_has_majority(a: i64, b: i64, c: i64) -> bool
                ensures |ok| ok == (a == b || a == c || b == c)
            {
                return a == b || a == c || b == c
            }

            /// Return a whole-value majority, or the supplied fallback if all three readings differ.
            @verified
            fn tmr_vote_or(a: i64, b: i64, c: i64, fallback: i64) -> i64
                ensures |v| v == (if a == b || a == c { a } else { if b == c { b } else { fallback } })
            {
                if a == b || a == c { return a }
                if b == c { return b }
                return fallback
            }
            "#,
        ),
        "std.control" => Some(
            r#"
            // Deterministic Real-Time Control (Cars, Robots, Factories, Trains, Space)
            /// Computes one discrete PID controller output `kp*err + ki*integral + kd*(err - prev_err)/dt`.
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
            /// Slew-rate limits `target` so it changes by at most `±max_step` from `prev`.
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
            /// Zeros out small inputs within `(-threshold, +threshold)` to suppress sensor noise.
            fn deadband_i64(val: i64, threshold: i64) -> i64 {
                if val > (0 - threshold) && val < threshold {
                    return 0
                }
                return val
            }
            /// Schmitt-trigger hysteresis comparator: turns on at `>= high` and stays on while `>= low`.
            fn hysteresis_bool(val: i64, low: i64, high: i64, prev_on: bool) -> bool {
                if prev_on {
                    return val >= low
                }
                return val >= high
            }

            /// Accumulate one integral increment with a symmetric anti-windup limit.
            @verified
            fn integral_clamped(
                value: i64 in -2147483648..=2147483647,
                increment: i64 in -2147483648..=2147483647,
                limit: i64 in 0..=2147483647,
            ) -> i64
                ensures |v| v >= -limit && v <= limit
                ensures |v| v == (if value + increment > limit { limit } else { if value + increment < -limit { -limit } else { value + increment } })
            {
                sum := value + increment
                if sum > limit { return limit }
                if sum < -limit { return -limit }
                return sum
            }
            "#,
        ),
        "std.ui" => Some(
            r#"
            // Zero-GC Native OS & Spatial GUI Primitives (Desktop, Mobile, Embedded, GPU Shaders)
            /// Returns `true` if point `(px, py)` lies inside rectangle `(rx, ry, rw, rh)`.
            fn ui_hit_rect(px: i64, py: i64, rx: i64, ry: i64, rw: i64, rh: i64) -> bool {
                return px >= rx && px < (rx + rw) && py >= ry && py < (ry + rh)
            }
            /// Computes the X coordinate of item `idx` in a horizontal stack layout (`origin_x + idx * (item_w + gap)`).
            fn ui_hstack_x(origin_x: i64, idx: i64, item_w: i64, gap: i64) -> i64 {
                return origin_x + idx * (item_w + gap)
            }
            /// Computes the Y coordinate of item `idx` in a vertical stack layout (`origin_y + idx * (item_h + gap)`).
            fn ui_vstack_y(origin_y: i64, idx: i64, item_h: i64, gap: i64) -> i64 {
                return origin_y + idx * (item_h + gap)
            }
            /// Packs 8-bit `(r, g, b, a)` channels into a 32-bit `0xRRGGBBAA` color word.
            fn rgba_pack(r: i64, g: i64, b: i64, a: i64) -> i64 {
                return ((r & 255) << 24) | ((g & 255) << 16) | ((b & 255) << 8) | (a & 255)
            }
            /// Extracts the 8-bit red channel (`0..=255`) from a packed `0xRRGGBBAA` color.
            fn rgba_r(c: i64) -> i64 { return (c >> 24) & 255 }
            /// Extracts the 8-bit green channel (`0..=255`) from a packed `0xRRGGBBAA` color.
            fn rgba_g(c: i64) -> i64 { return (c >> 16) & 255 }
            /// Extracts the 8-bit blue channel (`0..=255`) from a packed `0xRRGGBBAA` color.
            fn rgba_b(c: i64) -> i64 { return (c >> 8) & 255 }
            /// Extracts the 8-bit alpha channel (`0..=255`) from a packed `0xRRGGBBAA` color.
            fn rgba_a(c: i64) -> i64 { return c & 255 }
            /// Alpha-blends a single 8-bit foreground channel over background (`(fg*alpha + bg*(255 - alpha)) / 255`).
            fn rgba_blend_channel(fg: i64, bg: i64, alpha: i64) -> i64 {
                return ((fg * alpha) + (bg * (255 - alpha))) / 255
            }
            /// Evaluates the squared signed distance `(dx^2 + dy^2) - r^2` from `(px, py)` to circle `(cx, cy, r)` (negative inside).
            fn sdf_circle_sq_f64(px: f64, py: f64, cx: f64, cy: f64, r: f64) -> f64 {
                dx := px - cx
                dy := py - cy
                return (dx * dx + dy * dy) - (r * r)
            }

            /// Replace just the alpha channel of a packed 0xRRGGBBAA color.
            fn rgba_with_alpha(color: i64, alpha: i64 in 0..=255) -> i64 {
                return (color & 4294967040) | alpha
            }

            /// Offset to center a child within a parent, rounding down and pinning oversized children to zero.
            @verified
            fn ui_center_offset(parent: i64 in 0..=2147483647, child: i64 in 0..=2147483647) -> i64
                ensures |n| n >= 0 && n <= parent
                ensures |n| n == (if parent <= child { 0 } else { (parent - child) / 2 })
            {
                if parent <= child { return 0 }
                return (parent - child) / 2
            }
            "#,
        ),
        "std.dist" => Some(
            r#"
            const RAFT_FOLLOWER: i64 = 0
            const RAFT_CANDIDATE: i64 = 1
            const RAFT_LEADER: i64 = 2
            /// Returns the strict majority quorum size `(cluster_size / 2) + 1` for a Raft cluster.
            fn raft_quorum(cluster_size: i64) -> i64 {
                return (cluster_size / 2) + 1
            }
            /// Returns `true` if `votes` reaches a Raft majority quorum for `cluster_size`.
            fn raft_has_quorum(votes: i64, cluster_size: i64) -> bool {
                return votes >= raft_quorum(cluster_size)
            }
            /// Returns `true` if a candidate's `(cand_term, cand_idx)` log is at least as up-to-date as `(my_term, my_idx)`.
            fn raft_log_up_to_date(cand_term: i64, cand_idx: i64, my_term: i64, my_idx: i64) -> bool {
                if cand_term != my_term {
                    return cand_term > my_term
                }
                return cand_idx >= my_idx
            }
            /// Merges two grow-only CRDT G-Counter replica counts via `max(a, b)`.
            fn crdt_gcounter_merge(a: i64, b: i64) -> i64 {
                if a >= b {
                    return a
                }
                return b
            }
            /// Computes the net value `pos - neg` of a Positive-Negative CRDT PN-Counter.
            fn crdt_pncounter_value(pos: i64, neg: i64) -> i64 {
                return pos - neg
            }
            /// Merges two Last-Write-Wins (LWW) CRDT registers, picking the higher timestamp (breaking ties by larger value).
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

            /// Additional votes needed for a majority of a fixed cluster.
            @verified
            fn raft_votes_needed(votes: i64 in 0..=2147483647, cluster_size: i64 in 1..=2147483647) -> i64
                ensures |n| n >= 0 && n <= cluster_size
                ensures |n| n == (if votes >= raft_quorum(cluster_size) { 0 } else { raft_quorum(cluster_size) - votes })
            {
                quorum := raft_quorum(cluster_size)
                if votes >= quorum { return 0 }
                return quorum - votes
            }
            "#,
        ),
        "std.os" => Some(
            r#"
            const PAGE_SIZE_4K: i64 = 4096
            /// Rounds address `addr` up to the next multiple of `align` (returns `addr` if `align <= 1`).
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
            /// Rounds address `addr` down to the nearest multiple of `align` (returns `addr` if `align <= 1`).
            fn align_down(addr: i64, align: i64) -> i64 {
                if align <= 1 {
                    return addr
                }
                return addr - (addr % align)
            }
            /// Advances a ring-buffer index by 1 with wrap-around at `cap`.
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
            /// Returns the number of occupied slots in a circular ring buffer given `head`, `tail`, and `cap`.
            fn ring_len(head: i64, tail: i64, cap: i64) -> i64 {
                if cap <= 0 {
                    return 0
                }
                if head >= tail {
                    return head - tail
                }
                return cap - tail + head
            }
            /// Returns `1` if the ring buffer is empty (`head == tail`), else `0`.
            fn ring_is_empty(head: i64, tail: i64) -> i64 {
                if head == tail {
                    return 1
                }
                return 0
            }
            /// Returns `1` if advancing `head` would collide with `tail` (ring buffer full), else `0`.
            fn ring_is_full(head: i64, tail: i64, cap: i64) -> i64 {
                if ring_next(head, cap) == tail {
                    return 1
                }
                return 0
            }
            /// Earliest-Deadline-First (EDF) RTOS comparator: returns `0` if `deadline_a <= deadline_b`, else `1`.
            fn edf_earlier(deadline_a: i64, deadline_b: i64) -> i64 {
                if deadline_a <= deadline_b {
                    return 0
                }
                return 1
            }
            /// Computes effective priority under the Priority Ceiling Protocol (`max(task_prio, ceil_prio)`).
            fn priority_ceiling(task_prio: i64, ceil_prio: i64) -> i64 {
                if ceil_prio > task_prio {
                    return ceil_prio
                }
                return task_prio
            }

            /// Available entries in a ring reserving one empty slot. Invalid indices return zero.
            fn ring_free(head: i64, tail: i64, cap: i64) -> i64 {
                if head < 0 || tail < 0 || head >= cap || tail >= cap { return 0 }
                return cap - 1 - ring_len(head, tail, cap)
            }

            /// Previous circular index, wrapping zero to the final slot. Invalid inputs return zero.
            @verified
            fn ring_prev(idx: i64, cap: i64) -> i64
                ensures |p| p >= 0 && (cap <= 0 || p < cap)
                ensures |p| idx != 0 || cap <= 0 || p == cap - 1
            {
                if idx < 0 || idx >= cap { return 0 }
                if idx == 0 { return cap - 1 }
                return idx - 1
            }
            "#,
        ),
        "std.optim" => Some(
            r#"
            /// Clips gradient `g` symmetrically to `[-max_norm, +max_norm]`.
            fn clip_grad(g: f64, max_norm: f64) -> f64 {
                if g > max_norm {
                    return max_norm
                }
                if g < -max_norm {
                    return -max_norm
                }
                return g
            }
            /// Performs one stateless Stochastic Gradient Descent weight update `w - lr * g`.
            fn sgd_step(w: f64, g: f64, lr: f64) -> f64 {
                return w - lr * g
            }
            /// Updates heavy-ball momentum velocity `beta * v + g`.
            fn momentum_v(v: f64, g: f64, beta: f64) -> f64 {
                return beta * v + g
            }
            /// Updates AdamW first-moment exponential moving average `beta1 * m + (1 - beta1) * g`.
            fn adamw_m(m: f64, g: f64, beta1: f64) -> f64 {
                return beta1 * m + (1.0 - beta1) * g
            }
            /// Updates AdamW second-moment exponential moving average `beta2 * v + (1 - beta2) * g^2`.
            fn adamw_v(v: f64, g: f64, beta2: f64) -> f64 {
                return beta2 * v + (1.0 - beta2) * g * g
            }
            /// Performs one stateless AdamW decoupled weight-decay step `w*(1 - lr*wd) - lr * m / (sqrt(v) + eps)`.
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
            /// Linearly ramps learning rate from `0.0` to `base_lr` over `warmup_steps`.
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

            /// Linearly decay a learning rate to its floor. A nonpositive duration finishes immediately.
            fn linear_decay_lr(step: f64, duration: f64, initial: f64, floor_lr: f64) -> f64 {
                if duration <= 0.0 || step >= duration { return floor_lr }
                if step <= 0.0 { return initial }
                return initial + (floor_lr - initial) * (step / duration)
            }

            /// Update a shadow parameter with an exponential moving average. Use decay in [0, 1].
            fn ema_weight(shadow: f64, parameter: f64, decay: f64) -> f64 {
                return decay * shadow + (1.0 - decay) * parameter
            }
            "#,
        ),
        "std.world" => Some(
            r#"
            /// Computes Hookean spring-damper force `kp * (target - pos) - kd * vel`.
            fn spring_damper(pos: f64, vel: f64, target: f64, kp: f64, kd: f64) -> f64 {
                return kp * (target - pos) - kd * vel
            }
            /// Computes unilateral penalty contact force `max(stiffness * penetration - damping * rel_vel, 0.0)` when penetrating.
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
            /// Computes kinetic Coulomb friction force `±mu * normal_force` opposing sliding velocity `vel`.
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
            /// Advances position via Velocity-Verlet integration `pos + vel*dt + 0.5*acc*dt^2`.
            fn verlet_pos(pos: f64, vel: f64, acc: f64, dt: f64) -> f64 {
                return pos + vel * dt + 0.5 * acc * dt * dt
            }
            /// Advances velocity via Velocity-Verlet trapezoidal rule `vel + 0.5*(acc_old + acc_new)*dt`.
            fn verlet_vel(vel: f64, acc_old: f64, acc_new: f64, dt: f64) -> f64 {
                return vel + 0.5 * (acc_old + acc_new) * dt
            }
            /// Returns `1` if 1D intervals `[min_a, max_a]` and `[min_b, max_b]` overlap, else `0`.
            fn aabb_overlap_1d(min_a: f64, max_a: f64, min_b: f64, max_b: f64) -> i64 {
                if max_a >= min_b && max_b >= min_a {
                    return 1
                }
                return 0
            }

            /// Test two ordered, closed axis-aligned boxes. Edge and corner contact count as overlap.
            fn aabb_overlap_2d(
                ax0: f64,
                ay0: f64,
                ax1: f64,
                ay1: f64,
                bx0: f64,
                by0: f64,
                bx1: f64,
                by1: f64,
            ) -> i64 {
                if aabb_overlap_1d(ax0, ax1, bx0, bx1) == 0 { return 0 }
                return aabb_overlap_1d(ay0, ay1, by0, by1)
            }
            "#,
        ),
        "std.db" => Some(
            r#"
            const DB_PAGE_BYTES: i64 = 8192
            /// Computes a non-negative 63-bit integer hash using a SplitMix-inspired avalanche mixer.
            fn db_hash_i64(key: i64) -> i64 {
                // SplitMix64-inspired zero-heap 64-bit integer mixer for hash tables & indexes
                mut x := key ^ 2166136261
                x = (x ^ (x >> 16)) * 73244475
                x = (x ^ (x >> 16)) * 73244475
                return (x ^ (x >> 16)) & 9223372036854775807
            }
            /// Combines two hash values into a single non-negative composite hash `(h1 * 31 + h2)`.
            fn db_hash_combine(h1: i64, h2: i64) -> i64 {
                return (h1 * 31 + h2) & 9223372036854775807
            }
            /// Computes maximum B-tree keys per page `(page_bytes - header_bytes) / entry_bytes`.
            fn btree_max_keys(page_bytes: i64, header_bytes: i64, entry_bytes: i64) -> i64 {
                if entry_bytes <= 0 || page_bytes <= header_bytes {
                    return 0
                }
                return (page_bytes - header_bytes) / entry_bytes
            }
            /// MVCC snapshot visibility check: returns `1` if a tuple created at `xmin` and deleted at `xmax` is visible to `tx_id`.
            fn mvcc_is_visible(tx_id: i64, xmin: i64, xmax: i64) -> i64 {
                if xmin > tx_id {
                    return 0
                }
                if xmax != 0 && xmax <= tx_id {
                    return 0
                }
                return 1
            }
            /// Packs a 56-bit Write-Ahead Log record header: `[lsn:32 | payload_len:16 | kind:8]`.
            fn wal_header_pack(lsn: i64, payload_len: i64, kind: i64) -> i64 {
                return ((lsn & 4294967295) << 24) | ((payload_len & 65535) << 8) | (kind & 255)
            }
            /// Extracts the 32-bit Log Sequence Number (`lsn`) from a packed WAL header.
            fn wal_header_lsn(hdr: i64) -> i64 {
                return (hdr >> 24) & 4294967295
            }
            /// Extracts the 16-bit payload byte length from a packed WAL header.
            fn wal_header_len(hdr: i64) -> i64 {
                return (hdr >> 8) & 65535
            }
            /// Maps `(key, seed)` to a bit index in `[0, num_bits)` for a Bloom filter probe.
            fn bloom_bit_index(key: i64, seed: i64, num_bits: i64) -> i64 {
                if num_bits <= 0 {
                    return 0
                }
                h := db_hash_i64(key ^ seed)
                return h % num_bits
            }
            /// Inserts a 3-word MVCC row `(key, val, tx_id)` into a zero-GC `~Arena` embedded table and returns the new row count.
            fn db_table_insert(inout tbl: ~Arena, key: i64, val: i64, tx_id: i64) -> i64 {
                arena_push(inout tbl, key)
                arena_push(inout tbl, val)
                arena_push(inout tbl, tx_id)
                return arena_len(tbl) / 3
            }
            /// Returns the number of 3-word MVCC rows currently stored in embedded table `tbl`.
            fn db_table_rows(inout tbl: ~Arena) -> i64 {
                return arena_len(tbl) / 3
            }
            /// Reads the latest MVCC-visible value for `key` at `snapshot_tx` (`xmin <= snapshot_tx`), or `fallback` if absent.
            fn db_table_get_latest(inout tbl: ~Arena, key: i64, snapshot_tx: i64, fallback: i64) -> i64 {
                rows := arena_len(tbl) / 3
                mut r := rows - 1
                while r >= 0 {
                    base := r * 3
                    k := arena_get(tbl, base)
                    v := arena_get(tbl, base + 1)
                    xmin := arena_get(tbl, base + 2)
                    if k == key && xmin <= snapshot_tx {
                        return v
                    }
                    r -= 1
                }
                return fallback
            }
            /// Executes a zero-heap reactive aggregate query (`SUM(val) WHERE xmin <= snapshot_tx AND val >= min_val`) over embedded table `tbl`.
            fn db_live_sum_above(inout tbl: ~Arena, min_val: i64, snapshot_tx: i64) -> i64 {
                rows := arena_len(tbl) / 3
                mut acc := 0
                for r in 0..rows {
                    base := r * 3
                    v := arena_get(tbl, base + 1)
                    xmin := arena_get(tbl, base + 2)
                    if xmin <= snapshot_tx && v >= min_val {
                        acc += v
                    }
                }
                return acc
            }
            /// Incrementally maintains a materialized live-query sum in O(1) when a non-negative row `new_val` is inserted.
            fn db_live_delta_maintain(
                cur_view_sum: i64 in 0..=1000000000,
                new_val: i64 in 0..=1000000,
                min_val: i64 in 0..=1000000,
            ) -> i64
                ensures {
                    result.now >= cur_view_sum
                        && result.now <= cur_view_sum + new_val
                        && ((new_val >= min_val && result.now == cur_view_sum + new_val)
                            || (new_val < min_val && result.now == cur_view_sum))
                }
            {
                if new_val >= min_val {
                    return cur_view_sum + new_val
                }
                return cur_view_sum
            }

            /// Read the low eight bits identifying the record kind in a packed WAL header.
            fn wal_header_kind(hdr: i64) -> i64 {
                return hdr & 255
            }

            /// Size of a serialized WAL record with an eight-byte header and its declared payload.
            fn wal_record_bytes(hdr: i64) -> i64 {
                return 8 + wal_header_len(hdr)
            }
            "#,
        ),
        "std.ascii" => Some(include_str!("stdlib/ascii.apsis")),
        "std.hex" => Some(include_str!("stdlib/hex.apsis")),
        "std.utf8" => Some(include_str!("stdlib/utf8.apsis")),
        "std.csv" => Some(include_str!("stdlib/csv.apsis")),
        "std.decimal" => Some(include_str!("stdlib/decimal.apsis")),
        "std.text" => Some(
            r#"
            // 64-bit SWAR (SIMD Within A Register) parallel 8-byte lane scanner & zero-copy NDJSON primitives
            const SWAR_LO_ONES: i64 = 72340172838076673
            const SWAR_HI_BITS: i64 = -9187201950435737472
            const ASCII_NEWLINE: i64 = 10
            const ASCII_QUOTE: i64 = 34
            const ASCII_COMMA: i64 = 44
            const ASCII_COLON: i64 = 58

            /// Broadcasts a 7-bit ASCII byte `b` across all eight lanes of a 64-bit word (`b * 0x0101010101010101`).
            @total
            fn swar_broadcast_u8(b: i64 in 0..=127) -> i64
                ensures { result.now >= 0 }
            {
                return b * 72340172838076673
            }

            /// Set bit 7 of each zero byte. Clearing the high bits before adding
            /// 0x7f per lane prevents carries between adjacent bytes.
            fn swar_has_zero_lane(word: i64) -> i64 {
                low := 9187201950435737471
                nonzero := ((word & low) +% low) | word | low
                return nonzero ^ (-1)
            }

            /// Set bit 7 of every lane matching the ASCII byte.
            fn swar_match_ascii_mask(word: i64, needle_ascii: i64 in 0..=127) -> i64 {
                return swar_has_zero_lane(word ^ swar_broadcast_u8(needle_ascii))
            }

            /// Count matching bytes in a packed 64-bit word without a loop.
            fn swar_count_matches_word(word: i64, needle_ascii: i64 in 0..=127) -> i64 {
                mask := swar_match_ascii_mask(word, needle_ascii)
                lanes01 := (mask >> 7) & 72340172838076673
                summed := lanes01 *% 72340172838076673
                return (summed >> 56) & 15
            }

            /// Parses 4 little-endian ASCII decimal digits (`"1234"`) into an integer `0..=9999` with zero branches.
            fn swar_parse_4digits_le(d0: i64 in 48..=57, d1: i64 in 48..=57, d2: i64 in 48..=57, d3: i64 in 48..=57) -> i64
                ensures {
                    result.now == (d0 - 48) * 1000 + (d1 - 48) * 100 + (d2 - 48) * 10 + (d3 - 48)
                        && result.now >= 0
                        && result.now <= 9999
                }
            {
                return (d0 - 48) * 1000 + (d1 - 48) * 100 + (d2 - 48) * 10 + (d3 - 48)
            }

            /// Scans a linear `~Arena` of 64-bit packed text/NDJSON words at 8 bytes per iteration, counting occurrences of `needle_ascii`.
            fn ndjson_scan_arena_words(inout words: ~Arena, needle_ascii: i64 in 0..=127) -> i64 {
                n := arena_len(words)
                mut total := 0
                for i in 0..n {
                    total += swar_count_matches_word(arena_get(words, i), needle_ascii)
                }
                return total
            }

            /// True for exactly the four whitespace bytes permitted between JSON tokens.
            @verified
            fn json_is_space(b: i64 in 0..=255) -> bool
                ensures |ok| ok == (b == 32 || b == 9 || b == 10 || b == 13)
            {
                return b == 32 || b == 9 || b == 10 || b == 13
            }

            /// Bytes needed for one byte of valid UTF-8 in a JSON string using minimal escapes.
            /// Excludes surrounding quotes and passes non-ASCII bytes through unchanged.
            @verified
            fn json_escape_width(b: i64 in 0..=255) -> i64
                ensures |n| n == 1 || n == 2 || n == 6
                ensures |n| (n == 1) == (b >= 32 && b != 34 && b != 92)
            {
                if b == 34 || b == 92 { return 2 }
                if b == 8 || b == 9 || b == 10 || b == 12 || b == 13 { return 2 }
                if b < 32 { return 6 }
                return 1
            }
            "#,
        ),
        "std.arrow" => Some(
            r#"
            const ARROW_ALIGNMENT: i64 = 64
            /// Rounds a buffer byte length up to a 64-byte Apache Arrow SIMD alignment boundary.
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
            /// Returns the minimum byte count `ceil(num_rows / 8)` required for an Arrow validity bitmap.
            fn arrow_bitmap_bytes(num_rows: i64) -> i64 {
                if num_rows <= 0 {
                    return 0
                }
                return (num_rows + 7) / 8
            }
            /// Returns `1` if row `idx` is marked non-null in a 64-bit Arrow validity bitmap word, else `0`.
            fn arrow_is_valid(bitmap_word: i64, idx: i64) -> i64 {
                bit := idx & 63
                return (bitmap_word >> bit) & 1
            }
            /// Sets the validity bit for row `idx` in a 64-bit Arrow validity bitmap word.
            fn arrow_set_valid(bitmap_word: i64, idx: i64) -> i64 {
                bit := idx & 63
                return bitmap_word | (1 << bit)
            }
            /// Computes the element count `max(offset_end - offset_start, 0)` of a variable-length Arrow slice.
            fn arrow_slice_len(offset_start: i64, offset_end: i64) -> i64 {
                if offset_end <= offset_start {
                    return 0
                }
                return offset_end - offset_start
            }

            /// Clear a row's validity bit within its 64-bit word, leaving other rows unchanged.
            fn arrow_clear_valid(bitmap_word: i64, idx: i64) -> i64 {
                return bitmap_word & ((1 << (idx & 63)) ^ (-1))
            }

            /// Index of the 64-bit validity word containing a zero-based row.
            @verified
            fn arrow_word_index(row: i64 in 0..=9223372036854775807) -> i64
                ensures |n| n >= 0 && n == row / 64
            {
                return row / 64
            }
            "#,
        ),
        "std.core" => Some(
            r#"
            /// Returns the smaller of two 64-bit signed integers.
            fn min_i64(a: i64, b: i64) -> i64 {
                if a <= b {
                    return a
                }
                return b
            }
            /// Returns the larger of two 64-bit signed integers.
            fn max_i64(a: i64, b: i64) -> i64 {
                if a >= b {
                    return a
                }
                return b
            }
            /// Returns the absolute value `|x|` of a 64-bit signed integer.
            fn abs_i64(x: i64) -> i64 {
                if x < 0 {
                    return 0 - x
                }
                return x
            }
            /// Returns the signum of `x`: `1` if positive, `-1` if negative, or `0` if zero.
            fn sign_i64(x: i64) -> i64 {
                if x > 0 {
                    return 1
                }
                if x < 0 {
                    return -1
                }
                return 0
            }
            /// Computes ceiling integer division `ceil(a / b)` for `b > 0` (returns `0` if `b <= 0`).
            fn div_ceil_i64(a: i64, b: i64) -> i64 {
                if b <= 0 {
                    return 0
                }
                quotient := a / b
                if a % b > 0 { return quotient + 1 }
                return quotient
            }
            /// Returns `1` if `x` is a positive power of two (`x > 0 && (x & (x - 1)) == 0`), else `0`.
            fn is_pow2_i64(x: i64) -> i64 {
                if x > 0 && (x & (x - 1)) == 0 {
                    return 1
                }
                return 0
            }
            /// Round up to a power of two, clamped to the representable range from 1 to 2^62.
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

            /// Absolute difference of two signed 32-bit readings, widened before subtraction.
            @verified
            fn abs_diff_i32(a: i64 in -2147483648..=2147483647, b: i64 in -2147483648..=2147483647) -> i64
                ensures |d| d >= 0 && d <= 4294967295 && (d == a - b || d == b - a)
            {
                if a < b { return b - a }
                return a - b
            }

            /// Narrow a signed integer to the nearest representable signed 32-bit value.
            @verified
            fn saturate_i32(n: i64) -> i64
                ensures |r| r >= -2147483648 && r <= 2147483647
                ensures |r| (r == n) || (n < r && r == -2147483648) || (n > r && r == 2147483647)
            {
                if n < -2147483648 { return -2147483648 }
                if n > 2147483647 { return 2147483647 }
                return n
            }
            "#,
        ),
        "std.chem" => Some(
            r#"
            const GAS_CONST_R: f64 = 8.314462618
            /// Computes standard molecular weight (g/mol) from Carbon, Hydrogen, Nitrogen, and Oxygen atom counts.
            fn mol_weight_chno(c: i64, h: i64, n: i64, o: i64) -> f64 {
                return i64_to_f64(c) * 12.011
                    + i64_to_f64(h) * 1.008
                    + i64_to_f64(n) * 14.007
                    + i64_to_f64(o) * 15.999
            }
            /// Evaluates Lipinski's Rule of Five drug-likeness (`MW <= 500`, `LogP <= 5`, `HBD <= 5`, `HBA <= 10`): returns `1` if passing, else `0`.
            fn lipinski_ro5_pass(mw: f64, logp: f64, hbd: i64, hba: i64) -> i64 {
                if mw <= 500.0 && logp <= 5.0 && hbd <= 5 && hba <= 10 {
                    return 1
                }
                return 0
            }
            /// Computes ideal gas pressure `P = (n * R * T) / V` in Pascals (returns `0.0` if `vol_m3 <= 0`).
            fn ideal_gas_pressure(moles: f64, temp_k: f64, vol_m3: f64) -> f64 {
                if vol_m3 <= 0.0 {
                    return 0.0
                }
                return (moles * GAS_CONST_R * temp_k) / vol_m3
            }
            /// Converts pOH to pH at 25 °C (`14.0 - poh`).
            fn ph_from_poh(poh: f64) -> f64 {
                return 14.0 - poh
            }

            /// Convert an amount in moles and a molar mass in g/mol to grams.
            fn mass_grams(moles: f64, grams_per_mol: f64) -> f64 {
                return moles * grams_per_mol
            }

            /// Convert a mass in grams to moles given a positive molar mass in g/mol.
            fn amount_moles(grams: f64, grams_per_mol: f64) -> f64
                requires grams_per_mol > 0.0
            {
                return grams / grams_per_mol
            }
            "#,
        ),
        "std.sync" => Some(
            r#"
            /// Returns `1` if a seqlock sequence counter is odd (writer active), else `0`.
            fn seq_lock_is_writing(seq: i64) -> i64 {
                return seq & 1
            }
            /// Returns `1` if a seqlock read succeeded without concurrent modification (`seq_start` even and equal to `seq_end`).
            fn seq_lock_consistent(seq_start: i64, seq_end: i64) -> i64 {
                if (seq_start & 1) == 0 && seq_start == seq_end {
                    return 1
                }
                return 0
            }
            /// Computes capped exponential spin-backoff iterations `min(2^attempt, max_steps)`.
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
            /// Returns `1` if all `parties` threads have arrived at a synchronization barrier, else `0`.
            fn barrier_ready(arrived: i64, parties: i64) -> i64 {
                if parties > 0 && arrived >= parties {
                    return 1
                }
                return 0
            }

            /// Arrivals still needed to release a barrier, saturating at zero.
            @verified
            fn barrier_remaining(arrived: i64 in 0..=2147483647, parties: i64 in 1..=2147483647) -> i64
                ensures |n| n >= 0 && n <= parties
                ensures |n| n == (if arrived >= parties { 0 } else { parties - arrived })
            {
                if arrived >= parties { return 0 }
                return parties - arrived
            }
            "#,
        ),
        "std.arena" => Some(
            r#"
            /// Rounds byte count `n` up to the next 8-byte alignment boundary.
            fn arena_align8(n: i64) -> i64 {
                return (n + 7) & (-8)
            }
            /// Returns `1` if an 8-byte-aligned allocation of `req` bytes fits within arena capacity `cap`, else `0`.
            fn arena_can_fit(used: i64, req: i64, cap: i64) -> i64 {
                if req < 0 {
                    return 0
                }
                if arena_align8(used) + req <= cap {
                    return 1
                }
                return 0
            }
            /// Returns remaining free bytes `max(cap - used, 0)` in an arena.
            fn arena_remaining_bytes(used: i64, cap: i64) -> i64 {
                rem := cap - used
                if rem < 0 {
                    return 0
                }
                return rem
            }
            /// Returns integer arena utilization percentage `(used * 100) / cap` (or `0` if `cap <= 0`).
            fn arena_utilization_pct(used: i64, cap: i64) -> i64 {
                if cap <= 0 {
                    return 0
                }
                return (used * 100) / cap
            }
            /// Packs a zero-GC generational memory handle `(gen << 32) | slot` with positive generation epoch.
            @total
            fn gen_pack(slot: i64 in 0..=1048575, gen: i64 in 1..=1048575) -> i64
                ensures { result.now >= 4294967296 }
            {
                return gen * 4294967296 + slot
            }
            /// Extracts the slot index from a packed generational handle.
            fn gen_slot(h: i64) -> i64 {
                return h & 2147483647
            }
            /// Extracts the generation epoch from a packed generational handle.
            fn gen_epoch(h: i64) -> i64 {
                return (h >> 32) & 2147483647
            }
            /// Validates in O(1) whether `handle_gen` matches the slot's current `live_gen` (`1` = valid, `0` = stale/freed).
            fn gen_is_alive(handle_gen: i64 in 1..=1048575, live_gen: i64 in 1..=1048576) -> i64
                ensures {
                    result.now >= 0
                        && result.now <= 1
                        && ((handle_gen == live_gen && result.now == 1)
                            || (handle_gen != live_gen && result.now == 0))
                }
            {
                if handle_gen == live_gen {
                    return 1
                }
                return 0
            }
            /// Retires a generational slot by monotonically bumping `live_gen + 1`, invalidating all pre-existing handles without GC.
            @total
            fn gen_retire_epoch(live_gen: i64 in 1..=1048575) -> i64
                ensures { result.now == live_gen + 1 && result.now > live_gen }
            {
                return live_gen + 1
            }
            /// Initializes `slots` generational entries `[gen=1, val=0]` inside a zero-GC linear `~Arena`.
            fn gen_pool_init(inout pool: ~Arena, slots: i64) {
                for _i in 0..slots {
                    arena_push(inout pool, 1)
                    arena_push(inout pool, 0)
                }
            }
            /// Reads `h` from generational `pool`, returning `fallback` if the slot was retired (zero ABA use-after-free).
            fn gen_pool_read(inout pool: ~Arena, h: i64, fallback: i64) -> i64 {
                slot := h & 2147483647
                g := (h >> 32) & 2147483647
                base := slot * 2
                if base + 1 >= arena_len(pool) {
                    return fallback
                }
                if arena_get(pool, base) != g {
                    return fallback
                }
                return arena_get(pool, base + 1)
            }
            /// Writes `val` through `h` iff its generation still matches `pool`; returns `1` on success, `0` if stale.
            fn gen_pool_write(inout pool: ~Arena, h: i64, val: i64) -> i64 {
                slot := h & 2147483647
                g := (h >> 32) & 2147483647
                base := slot * 2
                if base + 1 >= arena_len(pool) {
                    return 0
                }
                if arena_get(pool, base) != g {
                    return 0
                }
                arena_set(inout pool, base + 1, val)
                return 1
            }
            /// Frees `h` by bumping its slot generation in `pool`; returns the new generation or `0` on double-free.
            fn gen_pool_free(inout pool: ~Arena, h: i64) -> i64 {
                slot := h & 2147483647
                g := (h >> 32) & 2147483647
                base := slot * 2
                if base + 1 >= arena_len(pool) {
                    return 0
                }
                live := arena_get(pool, base)
                if live != g {
                    return 0
                }
                next_g := live + 1
                arena_set(inout pool, base, next_g)
                arena_set(inout pool, base + 1, 0)
                return next_g
            }

            /// First byte after an 8-byte-aligned allocation, or -1 if it would exceed capacity.
            @verified
            fn arena_alloc_end(
                used: i64 in 0..=4294967295,
                size: i64 in 0..=4294967295,
                cap: i64 in 0..=4294967295,
            ) -> i64
                ensures |end| end == -1 || (end >= used + size && end <= cap)
                ensures |end| (end == -1) == (((used + 7) / 8) * 8 + size > cap)
            {
                after := ((used + 7) / 8) * 8 + size
                if after > cap { return -1 }
                return after
            }
            "#,
        ),
        "std.bytes" => Some(include_str!("stdlib/bytes.apsis")),
        "std.calendar" => Some(include_str!("stdlib/calendar.apsis")),
        "std.time" => Some(include_str!("stdlib/time.apsis")),
        "std.io" => Some(
            r#"
            /// ZigZag-encodes a signed integer into a non-negative integer (`0->0, -1->1, 1->2, -2->3, ...`) for compact varint framing.
            fn zigzag_encode(n: i64) -> i64 {
                if n >= 0 {
                    return n << 1
                }
                return ((0 - n) << 1) - 1
            }
            /// Decodes a ZigZag-encoded unsigned integer back to its original signed `i64` value.
            fn zigzag_decode(u: i64) -> i64 {
                half := u >> 1
                if (u & 1) == 0 {
                    return half
                }
                return 0 - (half + 1)
            }
            /// Returns the number of bytes (`1..=10`) required to encode `u` as a 7-bit LEB128/Protobuf varint.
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
            /// Folds a 32-bit accumulated ones'-complement sum into a 16-bit RFC 1071 Internet checksum.
            fn net_checksum_fold16(sum: i64) -> i64 {
                mut s := sum
                for _ in 0..4 {
                    s = (s & 65535) + (s >> 16)
                }
                return (s ^ 65535) & 65535
            }

            /// First byte of an unsigned base-128 varint. Continue with value / 128 while the high bit is set.
            @verified
            fn varint_first_byte(value: i64 in 0..=9223372036854775807) -> i64
                ensures |b| b >= 0 && b <= 255
                ensures |b| (b >= 128) == (value >= 128)
                ensures |b| b == (if value < 128 { value } else { 128 + value % 128 })
            {
                if value < 128 { return value }
                return 128 + value % 128
            }

            /// Extract the seven data bits of an unsigned varint byte.
            @verified
            fn varint_payload(b: i64 in 0..=255) -> i64
                ensures |n| n >= 0 && n <= 127
                ensures |n| n == (if b < 128 { b } else { b - 128 })
            {
                if b < 128 { return b }
                return b - 128
            }

            /// True when the current varint byte requests another byte.
            @verified
            fn varint_has_more(b: i64 in 0..=255) -> bool
                ensures |ok| ok == (b >= 128)
            {
                return b >= 128
            }
            "#,
        ),
        "std.dsp" => Some(
            r#"
            /// Computes one exponential moving average low-pass filter step `alpha * sample + (1 - alpha) * prev`.
            fn ema_filter(prev: f64, sample: f64, alpha: f64) -> f64 {
                return alpha * sample + (1.0 - alpha) * prev
            }
            /// Computes a 3-tap Finite Impulse Response (FIR) filter output `x0*c0 + x1*c1 + x2*c2`.
            fn fir3_step(x0: f64, x1: f64, x2: f64, c0: f64, c1: f64, c2: f64) -> f64 {
                return x0 * c0 + x1 * c1 + x2 * c2
            }
            /// Computes one Direct Form I second-order biquad IIR filter step `b0*x0 + b1*x1 + b2*x2 - a1*y1 - a2*y2`.
            fn biquad_step(
                x0: f64, x1: f64, x2: f64,
                y1: f64, y2: f64,
                b0: f64, b1: f64, b2: f64,
                a1: f64, a2: f64,
            ) -> f64 {
                return b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
            }
            /// Returns `1` if the signal crossed zero between `prev` and `curr`, else `0`.
            fn zero_crossing(prev: f64, curr: f64) -> i64 {
                if (prev < 0.0 && curr >= 0.0) || (prev >= 0.0 && curr < 0.0) {
                    return 1
                }
                return 0
            }
            /// Computes the mean-square power `0.5 * (a^2 + b^2)` of a two-sample window.
            fn rms2_sq(a: f64, b: f64) -> f64 {
                return 0.5 * (a * a + b * b)
            }

            /// One DC blocker step. Supply the previous input and output and a pole in [0, 1).
            fn dc_block_step(x: f64, prev_x: f64, prev_y: f64, pole: f64) -> f64 {
                return x - prev_x + pole * prev_y
            }

            /// Four-sample boxcar filter with equal weights.
            fn moving_average4(a: f64, b: f64, c: f64, d: f64) -> f64 {
                return a * 0.25 + b * 0.25 + c * 0.25 + d * 0.25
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
            /// Packs four IPv4 octets `a.b.c.d` into a 32-bit big-endian integer.
            fn ipv4_pack(a: i64, b: i64, c: i64, d: i64) -> i64 {
                return ((a & 255) << 24) | ((b & 255) << 16) | ((c & 255) << 8) | (d & 255)
            }
            /// Extracts octet `idx` (`0..=3`, MSB first) from a packed 32-bit IPv4 address.
            fn ipv4_octet(ip: i64, idx: i64) -> i64 {
                shift := (3 - (idx & 3)) * 8
                return (ip >> shift) & 255
            }
            /// Returns `1` if `ip` belongs to CIDR subnet `net/prefix_len`, else `0`.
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
            /// Returns `1` if all TCP flag bits in `mask` are set in `flags`, else `0`.
            fn tcp_flags_has(flags: i64, mask: i64) -> i64 {
                if (flags & mask) == mask {
                    return 1
                }
                return 0
            }
            /// Swaps the two bytes of a 16-bit integer between host and network byte order.
            fn hton16(v: i64) -> i64 {
                return ((v & 255) << 8) | ((v >> 8) & 255)
            }
            /// Reverses the four bytes of a 32-bit integer between host and network byte order.
            fn hton32(v: i64) -> i64 {
                b0 := (v & 255) << 24
                b1 := ((v >> 8) & 255) << 16
                b2 := ((v >> 16) & 255) << 8
                b3 := (v >> 24) & 255
                return b0 | b1 | b2 | b3
            }
            /// Returns `1` if `port` lies in the IANA ephemeral/dynamic range `49152..=65535`, else `0`.
            fn port_is_ephemeral(port: i64) -> i64 {
                if port >= 49152 && port <= 65535 {
                    return 1
                }
                return 0
            }

            /// Header length in bytes from the IPv4 version/IHL byte. Return zero for invalid fields.
            @verified
            fn ipv4_header_bytes(first: i64 in 0..=255) -> i64
                ensures |n| n == 0 || (n >= 20 && n <= 60)
                ensures |n| n == (if first < 69 || first > 79 { 0 } else { (first - 64) * 4 })
            {
                if first < 69 || first > 79 { return 0 }
                return (first - 64) * 4
            }

            /// IPv4 payload bytes, or -1 for an invalid version, IHL or truncated header.
            @verified
            fn ipv4_payload_bytes(first: i64 in 0..=255, total: i64 in 0..=65535) -> i64
                ensures |n| n >= -1 && n <= total
                ensures |n| n == (if ipv4_header_bytes(first) == 0 || total < ipv4_header_bytes(first) { -1 } else { total - ipv4_header_bytes(first) })
            {
                header := ipv4_header_bytes(first)
                if header == 0 || total < header { return -1 }
                return total - header
            }
            "#,
        ),
        "std.vec" => Some(
            r#"
            // Zero-GC growable linear `~Arena` buffer operations
            /// Appends `count` copies of `val` into linear buffer `buf`.
            fn vec_fill(inout buf: ~Arena, count: i64, val: i64) {
                for _i in 0..count {
                    arena_push(inout buf, val)
                }
            }
            /// Returns the sum of all elements currently stored in `buf`.
            fn vec_sum(inout buf: ~Arena) -> i64 {
                n := arena_len(buf)
                mut acc := 0
                for i in 0..n {
                    acc += arena_get(buf, i)
                }
                return acc
            }
            /// Returns the maximum element in `buf` (or `0` if empty).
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
            /// Returns the minimum element in `buf` (or `0` if empty).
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
            /// Returns the first index of `target` in `buf`, or `-1` if not found.
            fn vec_find(inout buf: ~Arena, target: i64) -> i64 {
                n := arena_len(buf)
                for i in 0..n {
                    if arena_get(buf, i) == target {
                        return i
                    }
                }
                return -1
            }
            /// Check for ascending order, allowing duplicates. Empty buffers are sorted.
            fn vec_is_sorted(inout buf: ~Arena) -> bool {
                n := arena_len(buf)
                for i in 1..n {
                    if arena_get(buf, i - 1) > arena_get(buf, i) { return false }
                }
                return true
            }
            /// Stable in-place insertion sort for small buffers. Linear on sorted input, quadratic worst case.
            fn vec_sort(inout buf: ~Arena) {
                n := arena_len(buf)
                for i in 1..n {
                    key := arena_get(buf, i)
                    mut j := i
                    while j > 0 {
                        prior := arena_get(buf, j - 1)
                        if prior <= key { break }
                        arena_set(inout buf, j, prior)
                        j -= 1
                    }
                    arena_set(inout buf, j, key)
                }
            }
            /// First index with value >= target in an ascending buffer, or its length.
            fn vec_lower_bound(inout buf: ~Arena, target: i64) -> i64 {
                mut lo := 0
                mut hi := arena_len(buf)
                while lo < hi {
                    mid := lo + (hi - lo) / 2
                    if arena_get(buf, mid) < target { lo = mid + 1 } else { hi = mid }
                }
                return lo
            }
            /// First index with value > target in an ascending buffer, or its length.
            fn vec_upper_bound(inout buf: ~Arena, target: i64) -> i64 {
                mut lo := 0
                mut hi := arena_len(buf)
                while lo < hi {
                    mid := lo + (hi - lo) / 2
                    if arena_get(buf, mid) <= target { lo = mid + 1 } else { hi = mid }
                }
                return lo
            }
            /// Binary search in ascending order. Return the first matching index or -1.
            fn vec_binary_search(inout buf: ~Arena, target: i64) -> i64 {
                index := vec_lower_bound(inout buf, target)
                if index == arena_len(buf) { return -1 }
                if arena_get(buf, index) == target { return index }
                return -1
            }
            /// Reverses the elements of `buf` in place.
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
            /// Computes the integer dot product `sum(a[i] * b[i])` over `min(len(a), len(b))` elements.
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

            /// Count matching elements without sorting or modifying the arena.
            fn vec_count(inout buf: ~Arena, target: i64) -> i64 {
                n := arena_len(buf)
                mut count: i64 = 0
                for i in 0..n {
                    if arena_get(buf, i) == target { count = count + 1 }
                }
                return count
            }

            /// Search from the end. Return -1 for an empty arena or a missing value.
            fn vec_find_last(inout buf: ~Arena, target: i64) -> i64 {
                n := arena_len(buf)
                for i in 0..n {
                    idx := n - 1 - i
                    if arena_get(buf, idx) == target { return idx }
                }
                return -1
            }

            /// Compare the length and contents of two arenas in order.
            fn vec_equal(inout a: ~Arena, inout b: ~Arena) -> bool {
                n := arena_len(a)
                if n != arena_len(b) { return false }
                for i in 0..n {
                    if arena_get(a, i) != arena_get(b, i) { return false }
                }
                return true
            }
            "#,
        ),
        "std.bpf" => Some(
            r#"
            const XDP_ABORTED: i64 = 0
            const XDP_DROP: i64 = 1
            const XDP_PASS: i64 = 2
            const XDP_TX: i64 = 3
            const XDP_REDIRECT: i64 = 4

            const ETH_P_IPV4: i64 = 2048
            const ETH_P_IPV6: i64 = 34525
            const IPPROTO_ICMP: i64 = 1
            const IPPROTO_TCP: i64 = 6
            const IPPROTO_UDP: i64 = 17

            @layout(bits: 64, endian: Big, align: 8)
            type XdpFlowKey = {
                ethertype: u16 @ 0..16,
                proto:     u8  @ 16..24,
                flags:     u8  @ 24..32,
                src_port:  u16 @ 32..48,
                dst_port:  u16 @ 48..64,
            }

            /// Statically total XDP classifier: drops (`XDP_DROP = 1`) non-IP traffic or `blocked_port`, passes (`XDP_PASS = 2`) clean flows.
            @total
            fn xdp_filter_port(ethertype: i64, dst_port: i64, blocked_port: i64) -> i64
                ensures { result.now >= 1 && result.now <= 2 }
            {
                if ethertype != 2048 && ethertype != 34525 {
                    return 1
                }
                if dst_port == blocked_port {
                    return 1
                }
                return 2
            }

            /// Advances an eBPF token-bucket rate limiter, returning remaining tokens (`>= 0`) or `-1` when the packet must be dropped.
            @total
            fn bpf_token_bucket_step(
                tokens: i64 in 0..=1000000,
                refill: i64 in 0..=100000,
                burst_cap: i64 in 1..=1000000,
                cost: i64 in 1..=10000,
            ) -> i64
                ensures { result.now >= -1 && result.now <= 1000000 }
            {
                sum := tokens + refill
                avail := if sum > burst_cap { burst_cap } else { sum }
                if avail < cost {
                    return -1
                }
                return avail - cost
            }

            /// Folds a 32-bit ones'-complement accumulator into a 16-bit RFC 1071 IPv4/TCP checksum.
            @total
            fn bpf_csum_fold16(sum32: i64 in 0..=4294967295) -> i64
                ensures { result.now >= 0 && result.now <= 65535 }
            {
                s1 := (sum32 & 65535) + ((sum32 >> 16) & 65535)
                s2 := (s1 & 65535) + ((s1 >> 16) & 65535)
                return 65535 - (s2 & 65535)
            }

            /// Computes a power-of-two masked eBPF ring-buffer slot index `seq & ring_mask`.
            @total
            fn bpf_ring_slot(seq: i64, ring_mask: i64 in 0..=65535) -> i64
                ensures { result.now >= 0 && result.now <= 65535 }
            {
                return seq & ring_mask
            }

            /// Check whether a byte span fits the captured packet, allowing an empty span at the end.
            @verified
            fn packet_range_ok(
                length: i64 in 0..=4294967295,
                offset: i64 in 0..=4294967295,
                width: i64 in 0..=4294967295,
            ) -> bool
                ensures |ok| ok == (offset + width <= length)
            {
                return offset + width <= length
            }
            "#,
        ),
        "std.chain" => Some(
            r#"
            const LAMPORTS_PER_SOL: i64 = 1000000000
            const SOLANA_RENT_PER_BYTE_YEAR: i64 = 3480
            const SOLANA_ACCOUNT_OVERHEAD_BYTES: i64 = 128
            const EVM_WEI_PER_GWEI: i64 = 1000000000
            const BPS_DENOM: i64 = 10000

            linear type Lamports = {
                amount: i64,
            }

            /// Mints a linear `~Lamports` bundle holding `amount` lamports (`amount >= 0`).
            fn lamports_mint(amount: i64) -> ~Lamports
                requires { amount >= 0 }
            {
                return Lamports { amount: amount }
            }

            /// Merges two linear `~Lamports` bundles into one conserved bundle (`a.amount + b.amount`).
            fn lamports_merge(take a: ~Lamports, take b: ~Lamports) -> ~Lamports {
                total := a.amount + b.amount
                consume_linear(take a)
                consume_linear(take b)
                return Lamports { amount: total }
            }

            /// Splits up to `send_amt` lamports out of `vault` (`inout ~Lamports`) into a new conserved `~Lamports` bundle.
            fn lamports_split(inout vault: ~Lamports, send_amt: i64) -> ~Lamports
                requires { send_amt >= 0 }
            {
                actual := if send_amt <= vault.amount { send_amt } else { 0 }
                vault.amount = vault.amount - actual
                return Lamports { amount: actual }
            }

            /// Settles and consumes a linear `~Lamports` bundle at contract exit, returning its integer balance.
            fn lamports_settle(take coin: ~Lamports) -> i64 {
                amt := coin.amount
                consume_linear(take coin)
                return amt
            }

            /// Computes the 2-year rent-exempt minimum balance in lamports for a Solana account with `data_bytes` storage.
            @total
            fn solana_rent_exempt_min(data_bytes: i64 in 0..=10485760) -> i64
                ensures { result.now >= 890880 }
            {
                return (data_bytes + 128) * 3480 * 2
            }

            /// Computes an exact integer basis-point fee `(amount * fee_bps) / 10000` with zero floating-point instructions.
            @total
            fn chain_fee_bps(amount: i64 in 0..=1000000000000, fee_bps: i64 in 0..=10000) -> i64
                ensures { result.now >= 0 }
            {
                return (amount * fee_bps) / 10000
            }

            /// Computes a constant-product AMM (`x * y = k`) swap output after deducting `fee_bps` basis points.
            @total
            fn amm_quote_out(
                x_reserve: i64 in 1..=1000000000,
                y_reserve: i64 in 1..=1000000000,
                dx_in: i64 in 0..=100000000,
                fee_bps: i64 in 0..=1000,
            ) -> i64
                ensures { result.now >= 0 }
            {
                dx_net := (dx_in * (10000 - fee_bps)) / 10000
                denom := x_reserve + dx_net
                return (y_reserve * dx_net) / denom
            }

            /// Verifies on-chain account owner ID, signer flag (`1`), and 8-byte discriminator (`1` if valid, `0` otherwise).
            @total
            fn verify_account_gate(
                expected_owner: i64,
                actual_owner: i64,
                is_signer: i64,
                expected_disc: i64,
                actual_disc: i64,
            ) -> i64
                ensures { result.now >= 0 && result.now <= 1 }
            {
                if expected_owner == actual_owner && is_signer == 1 && expected_disc == actual_disc {
                    return 1
                }
                return 0
            }

            /// Spendable balance after retaining a reserve and fee. No assets are moved.
            @verified
            fn lamports_spendable(
                balance: i64 in 0..=9223372036854775807,
                reserve: i64 in 0..=9223372036854775807,
                fee: i64 in 0..=9223372036854775807,
            ) -> i64
                ensures |n| n >= 0 && n <= balance
                ensures |n| n == (if balance <= reserve || balance - reserve <= fee { 0 } else { balance - reserve - fee })
            {
                if balance <= reserve { return 0 }
                available := balance - reserve
                if available <= fee { return 0 }
                return available - fee
            }
            "#,
        ),
        "std.enterprise" => Some(
            r#"
            // Enterprise Business Applications & High-Reliability Electronic Funds Transfer (PostFinance / ISO 20022)
            const CB_CLOSED: i64 = 0
            const CB_OPEN: i64 = 1
            const CB_HALF_OPEN: i64 = 2

            const PAY_IDLE: i64 = 0
            const PAY_IN_FLIGHT: i64 = 1
            const PAY_SETTLED: i64 = 2

            linear type IdempotencyLease = {
                req_id: i64,
                fence_epoch: i64,
            }

            /// Mints a linear `~IdempotencyLease` carrying a monotonic `fence_epoch` so concurrent retries cannot double-settle.
            @profile(enterprise_eft)
            fn lease_mint(req_id: i64, fence_epoch: i64) -> ~IdempotencyLease {
                return IdempotencyLease { req_id: req_id, fence_epoch: fence_epoch }
            }

            /// Consumes a linear `~IdempotencyLease` upon settlement or rollback, returning its `fence_epoch`.
            @profile(enterprise_eft)
            fn lease_release(take lease: ~IdempotencyLease) -> i64
                ensures |e| e == lease.fence_epoch
            {
                epoch := lease.fence_epoch
                consume_linear(take lease)
                return epoch
            }

            /// GAAP / IEEE-754 decimal Banker's Half-to-Even basis-point rounding (`amount * bps / 10000`, breaking exact `5000` ties to even).
            @profile(enterprise_eft)
            fn round_half_even_bps(
                amount_minor: i64 in 0..=100000000000,
                bps: i64 in 0..=10000,
            ) -> i64
                ensures |r| (r >= 0 && r <= 100000000000)
            {
                prod := amount_minor * bps
                q := prod / 10000
                rem := prod % 10000
                if rem > 5000 {
                    return q + 1
                }
                if rem == 5000 && (q % 2) == 1 {
                    return q + 1
                }
                return q
            }

            /// Verifies double-entry ledger conservation: non-negative legs with `debit_minor == credit_minor + fee_minor`.
            @profile(enterprise_eft)
            @total
            fn double_entry_balanced(
                debit_minor: i64 in 0..=1000000000000,
                credit_minor: i64 in 0..=1000000000000,
                fee_minor: i64 in 0..=1000000000000,
            ) -> bool {
                return debit_minor == credit_minor + fee_minor
            }

            /// Kleppmann monotonic fencing-token check: rejects zombie in-flight attempts whose `token_epoch < storage_epoch`.
            @profile(enterprise_eft)
            @total
            fn fencing_token_valid(token_epoch: i64, storage_epoch: i64) -> bool {
                return token_epoch > 0 && token_epoch >= storage_epoch
            }

            /// Advances an ISO 13616 / ISO 20022 IBAN mod-97 check-digit remainder by two decimal digits (`(rem * 100 + two_digits) % 97`).
            @profile(enterprise_eft)
            @total
            fn iban_mod97_step(rem: i64 in 0..=96, two_digits: i64 in 0..=99) -> i64
                ensures |r| (r >= 0 && r <= 96)
            {
                return (rem * 100 + two_digits) % 97
            }

            /// Enforces multi-tenant isolation (`actor_tenant == resource_tenant`) and role-permission match (`req_perm`).
            @profile(enterprise_eft)
            @depends(actor_tenant, resource_tenant, role_level, req_level)
            fn tenant_access_allow(
                actor_tenant: i64,
                resource_tenant: i64,
                role_level: i64,
                req_level: i64,
            ) -> bool {
                return actor_tenant > 0 && actor_tenant == resource_tenant && role_level >= req_level
            }

            /// Deterministic enterprise circuit-breaker transition (`0 = CLOSED`, `1 = OPEN`, `2 = HALF_OPEN`).
            @profile(enterprise_eft)
            @total
            fn circuit_breaker_next(
                state: i64 in 0..=2,
                failures: i64 in 0..=10000,
                trip_threshold: i64 in 1..=10000,
                probe_ok: bool,
            ) -> i64
                ensures |s| (s >= 0 && s <= 2)
            {
                if state == 0 {
                    if failures >= trip_threshold {
                        return 1
                    }
                    return 0
                }
                if state == 2 {
                    if probe_ok {
                        return 0
                    }
                    return 1
                }
                return 1
            }

            /// Split a nonnegative invoice into integer shares. Earlier zero-based indices get the extra units.
            /// Return -1 for a missing share.
            @verified
            fn invoice_share(
                total: i64 in 0..=4294967295,
                parts: i64 in 1..=2147483647,
                index: i64 in 0..=2147483647,
            ) -> i64
                ensures |n| n >= -1 && n <= 4294967295
                ensures |n| (n == -1) == (index >= parts)
            {
                if index >= parts { return -1 }
                base := total / parts
                if index < total % parts { return base + 1 }
                return base
            }
            "#,
        ),
        "std.aviation" => Some(
            r#"
            // Commercial & Military Aviation (DO-178C DAL-A: Boeing AIMS / Airbus FBW / Fighter FCS)
            // and Air Traffic Control (DO-278A AL-1: FAA ERAM / UK NATS / Eurocontrol / TCAS II)

            /// Verifies ARINC 653 time-partition schedulability (`exec_us + jitter_us <= window_us`).
            @profile(do178c_a)
            @total
            fn arinc653_window_ok(
                exec_us: i64 in 0..=1000000,
                jitter_us: i64 in 0..=100000,
                window_us: i64 in 1..=1000000,
            ) -> bool {
                return (exec_us + jitter_us) <= window_us
            }

            /// Airbus/Boeing fly-by-wire Normal-Law pitch-attitude & alpha-floor angle-of-attack envelope clamp (millidegrees).
            @profile(do178c_a)
            fn fbw_pitch_envelope_clamp(
                cmd_mdeg: i64,
                aoa_mdeg: i64 in -30000..=45000,
                alpha_prot_mdeg: i64 in 5000..=25000,
                min_pitch_mdeg: i64 in -15000..=0,
                max_pitch_mdeg: i64 in 0..=30000,
            ) -> i64
                ensures |p| (p >= min_pitch_mdeg && p <= max_pitch_mdeg)
            {
                if aoa_mdeg >= alpha_prot_mdeg {
                    if cmd_mdeg > 0 {
                        return 0
                    }
                }
                if cmd_mdeg < min_pitch_mdeg {
                    return min_pitch_mdeg
                }
                if cmd_mdeg > max_pitch_mdeg {
                    return max_pitch_mdeg
                }
                return cmd_mdeg
            }

            /// Triplex flight-control computer mid-value voter: rejects any single hard-over/runaway sensor or servo channel.
            @profile(do178c_a)
            @total
            fn fbw_triplex_mid_value(
                ch_a: i64 in -100000..=100000,
                ch_b: i64 in -100000..=100000,
                ch_c: i64 in -100000..=100000,
            ) -> i64
                ensures |v| (v >= -100000 && v <= 100000)
            {
                if ch_a <= ch_b {
                    if ch_b <= ch_c {
                        return ch_b
                    }
                    if ch_a <= ch_c {
                        return ch_c
                    }
                    return ch_a
                }
                if ch_a <= ch_c {
                    return ch_a
                }
                if ch_b <= ch_c {
                    return ch_c
                }
                return ch_b
            }

            /// FAA ERAM / NATS / Eurocontrol RVSM airspace separation check: vertical `>= min_vert_ft` OR horizontal `dx^2 + dy^2 >= min_horiz_m^2`.
            @profile(do278a_al1)
            @total
            fn atc_rvsm_separation_ok(
                dx_m: i64 in -1000000..=1000000,
                dy_m: i64 in -1000000..=1000000,
                dz_ft: i64 in -100000..=100000,
                min_horiz_m: i64 in 1..=50000,
                min_vert_ft: i64 in 1..=5000,
            ) -> bool {
                abs_dz := if dz_ft >= 0 { dz_ft } else { 0 - dz_ft }
                if abs_dz >= min_vert_ft {
                    return true
                }
                dist_sq := (dx_m * dx_m) + (dy_m * dy_m)
                req_sq := min_horiz_m * min_horiz_m
                return dist_sq >= req_sq
            }

            /// TCAS II coordinated vertical Resolution Advisory (`+1` = CLIMB, `-1` = DESCEND), breaking exact altitude ties by ICAO 24-bit ID.
            @profile(do278a_al1)
            fn tcas_coordinated_ra(
                own_alt_ft: i64 in 0..=60000,
                intruder_alt_ft: i64 in 0..=60000,
                own_icao_id: i64,
                intruder_icao_id: i64,
            ) -> i64
                ensures |ra| (
                    ((own_alt_ft > intruder_alt_ft || (own_alt_ft == intruder_alt_ft && own_icao_id >= intruder_icao_id)) && ra == 1)
                    || ((own_alt_ft < intruder_alt_ft || (own_alt_ft == intruder_alt_ft && own_icao_id < intruder_icao_id)) && ra == -1)
                )
            {
                if own_alt_ft > intruder_alt_ft {
                    return 1
                }
                if own_alt_ft < intruder_alt_ft {
                    return -1
                }
                if own_icao_id >= intruder_icao_id {
                    return 1
                }
                return -1
            }

            /// DO-278A AL-1 / DO-178C CPDLC & redundant AFDX uplink retry fence: prevents delayed VHF/Satcom retried clearances (`msg_id <= last_applied_id`) or standby packets during a tactical voice/RA override from overwriting active flight level.
            @profile(do278a_al1)
            fn cpdlc_uplink_fenced_accept(
                msg_id: i64 in 0..=1000000,
                last_applied_id: i64 in 0..=1000000,
                tactical_override_active: bool,
            ) -> bool
                ensures |ok| (ok == ((!tactical_override_active) && msg_id > last_applied_id))
            {
                if tactical_override_active {
                    return false
                }
                return msg_id > last_applied_id
            }

            /// Test membership in a half-open partition slot within a simulated frame, in microseconds.
            @verified
            fn arinc653_window_active(
                tick: i64 in 0..=2147483647,
                start: i64 in 0..=2147483647,
                duration: i64 in 0..=2147483647,
            ) -> bool
                ensures |ok| ok == (tick >= start && tick < start + duration)
            {
                return tick >= start && tick < start + duration
            }
            "#,
        ),
        "std.launch" => Some(
            r#"
            // Space Launchers, Probes, Orbital Robotics & ISO 26262 Autonomous Safety
            // (ESA Ariane / Rosetta / Mars Express ECSS Cat-B, ISS / Canadarm2 / ULA NASA Class-A, Volvo/Zenseact RSS)

            /// Ariane-5-Flight-501-proof saturated conversion of 64-bit horizontal bias into signed 16-bit actuator range `[-32768, 32767]`.
            @profile(ecss_cat_b)
            @total
            fn ariane_safe_bias_i16(horiz_bias: i64) -> i64
                ensures |r| (r >= -32768 && r <= 32767)
            {
                if horiz_bias < -32768 {
                    return -32768
                }
                if horiz_bias > 32767 {
                    return 32767
                }
                return horiz_bias
            }

            /// ULA Atlas/Delta & ISS GN&C thrust-vector-control gimbal slew-rate and mechanical stop limiter (millidegrees).
            @profile(nasa_class_a)
            fn gnc_tvc_gimbal_mdeg(
                cmd_mdeg: i64,
                prev_mdeg: i64 in -8000..=8000,
                max_slew_mdeg: i64 in 0..=2000,
                limit_mdeg: i64 in 0..=8000,
            ) -> i64
                ensures |g| (g >= (0 - limit_mdeg) && g <= limit_mdeg)
            {
                lo_slew := prev_mdeg - max_slew_mdeg
                hi_slew := prev_mdeg + max_slew_mdeg
                slewed := if cmd_mdeg < lo_slew {
                    lo_slew
                } else {
                    if cmd_mdeg > hi_slew { hi_slew } else { cmd_mdeg }
                }
                neg_lim := 0 - limit_mdeg
                if slewed < neg_lim {
                    return neg_lim
                }
                if slewed > limit_mdeg {
                    return limit_mdeg
                }
                return slewed
            }

            /// Canadarm2 space-robotics joint mechanical-stop and Jacobian manipulability singularity guard.
            @profile(nasa_class_a)
            @total
            fn canadarm_joint_safe(
                angle_mdeg: i64 in -180000..=180000,
                limit_mdeg: i64 in 0..=175000,
                manip_det_scaled: i64 in 0..=1000000,
                min_singularity_det: i64 in 1..=100000,
            ) -> bool {
                abs_ang := if angle_mdeg >= 0 { angle_mdeg } else { 0 - angle_mdeg }
                return abs_ang <= limit_mdeg && manip_det_scaled >= min_singularity_det
            }

            /// ISO 26262 ASIL-D Responsibility-Sensitive Safety (RSS) minimum longitudinal following distance (centimeters).
            @profile(iso26262_d)
            fn rss_longitudinal_safe_dist_cm(
                ego_cm_s: i64 in 0..=6000,
                lead_cm_s: i64 in 0..=6000,
                rho_ms: i64 in 10..=1000,
                brake_min_cm_s2: i64 in 100..=1000,
                brake_max_cm_s2: i64 in 100..=1200,
            ) -> i64
                ensures |d| (d >= 0 && d <= 250000)
            {
                react_cm := (ego_cm_s * rho_ms) / 1000
                ego_stop_cm := (ego_cm_s * ego_cm_s) / (2 * brake_min_cm_s2)
                lead_stop_cm := (lead_cm_s * lead_cm_s) / (2 * brake_max_cm_s2)
                raw := react_cm + ego_stop_cm - lead_stop_cm
                if raw < 0 {
                    return 0
                }
                return raw
            }

            /// CCSDS 232.1-B-2 COP-1 FARM-1 deep-space telecommand retry & lockout gate: accepts Type-AD frame iff `!lockout && !wait_flag && frame_seq == expected_vr`, preventing duplicate thruster burn or stage-sep pyro fire on DSN uplink retransmission.
            @profile(ecss_cat_b)
            fn ccsds_farm1_accept(
                frame_seq: i64 in 0..=255,
                expected_vr: i64 in 0..=255,
                lockout: bool,
                wait_flag: bool,
            ) -> bool
                ensures |ok| (ok == ((!lockout) && (!wait_flag) && frame_seq == expected_vr))
            {
                if lockout || wait_flag {
                    return false
                }
                return frame_seq == expected_vr
            }

            /// Signed mass budget in kg for a simulated manifest, including the payload adapter.
            @verified
            fn payload_margin_kg(
                capacity: i64 in 0..=2147483647,
                payload: i64 in 0..=2147483647,
                adapter: i64 in 0..=2147483647,
            ) -> i64
                ensures |m| m + payload + adapter == capacity
                ensures |m| m <= capacity && m >= -4294967294
            {
                return capacity - payload - adapter
            }
            "#,
        ),
        "std.recovery" => Some(include_str!("stdlib/recovery.apsis")),
        "std.ev" => Some(include_str!("stdlib/ev.apsis")),
        "std.robotics" => Some(include_str!("stdlib/robotics.apsis")),
        "std.rail" => Some(
            r#"
            // High-Speed Rail & Automated Metro Signaling (CENELEC EN 50128 SIL-4)
            // (London Underground Victoria Line / Taipei Metro ATO, Siemens/Alstom TGV/SNCF ERTMS-ETCS Interlocking)

            /// Vital ERTMS/ETCS & ATO kinematic braking-curve supervisor (`v^2 - v_target^2 <= 2 * a_safe * dist`).
            @profile(en50128_sil4)
            @total
            fn etcs_braking_margin_ok(
                speed_cm_s: i64 in 0..=15000,
                target_cm_s: i64 in 0..=15000,
                decel_cm_s2: i64 in 10..=500,
                dist_cm: i64 in 0..=10000000,
            ) -> bool {
                if speed_cm_s <= target_cm_s {
                    return true
                }
                ke_delta := (speed_cm_s * speed_cm_s) - (target_cm_s * target_cm_s)
                brake_cap := 2 * decel_cm_s2 * dist_cm
                return ke_delta <= brake_cap
            }

            /// Fail-safe ATO acceleration command: unconditionally triggers `-decel_cm_s2` emergency brake on overspeed or curve breach.
            @profile(en50128_sil4)
            fn ato_command_accel(
                speed_cm_s: i64 in 0..=15000,
                limit_cm_s: i64 in 0..=15000,
                decel_cm_s2: i64 in 10..=500,
                dist_cm: i64 in 0..=10000000,
                traction_cm_s2: i64 in 0..=200,
            ) -> i64
                ensures |a| (a == (0 - decel_cm_s2) || a == traction_cm_s2)
            {
                if speed_cm_s >= limit_cm_s {
                    return 0 - decel_cm_s2
                }
                if !etcs_braking_margin_ok(speed_cm_s, 0, decel_cm_s2, dist_cm) {
                    return 0 - decel_cm_s2
                }
                return traction_cm_s2
            }

            /// Vital fail-safe railway interlocking route grant: requires clear track circuit, locked points, flank protection, and no conflict.
            @profile(en50128_sil4)
            @total
            fn rail_interlock_route_grant(
                track_occupied: bool,
                point_locked: bool,
                conflicting_route_active: bool,
                flank_protected: bool,
            ) -> bool {
                return (!track_occupied) && point_locked && (!conflicting_route_active) && flank_protected
            }

            /// EN 50128 SIL-4 ERTMS/ETCS Euroradio Radio Block Centre (RBC) Movement Authority retry & handover fence: latched emergency brake forces `0 cm`, and any stale/retried GSM-R/FRMCS packet (`msg_ts <= last_ts`) preserves `cur_ma_cm` without re-extending authority.
            @profile(en50128_sil4)
            fn etcs_ma_fenced_limit_cm(
                cur_ma_cm: i64 in 0..=10000000,
                retry_ma_cm: i64 in 0..=10000000,
                msg_ts: i64 in 0..=1000000000,
                last_ts: i64 in 0..=1000000000,
                ebrake_latched: bool,
            ) -> i64
                ensures |ma| (
                    ma >= 0
                    && ma <= 10000000
                    && ((!ebrake_latched) || ma == 0)
                    && ((ebrake_latched || msg_ts > last_ts) || ma == cur_ma_cm)
                )
            {
                if ebrake_latched {
                    return 0
                }
                if msg_ts <= last_ts {
                    return cur_ma_cm
                }
                return retry_ma_cm
            }

            /// Signed timetable deviation in seconds. Negative values indicate an early arrival.
            @verified
            fn arrival_delay_s(scheduled: i64 in 0..=4294967295, actual: i64 in 0..=4294967295) -> i64
                ensures |d| scheduled + d == actual
                ensures |d| (d < 0) == (actual < scheduled)
            {
                return actual - scheduled
            }
            "#,
        ),
        "std.medical" => Some(
            r#"
            // Life-Supporting Medical Devices (IEC 62304 Class C)
            // (Therac-25-proof radiation therapy beam interlocks, implantable cardiac pacemakers, and infusion pumps)

            /// Therac-25-proof radiation therapy dose interlock (milligray): forces `0` mGy if vault door is open OR high-energy X-ray beam-spreader target is absent, and caps cumulative fraction dose.
            @profile(iec62304_c)
            fn radiation_beam_interlock_mgy(
                requested_mgy: i64 in 0..=10000,
                delivered_session_mgy: i64 in 0..=100000,
                max_fraction_mgy: i64 in 0..=100000,
                high_energy_xray_mode: bool,
                spreader_target_in_place: bool,
                door_closed: bool,
            ) -> i64
                ensures |d| (
                    d >= 0
                    && d <= max_fraction_mgy
                    && ((door_closed && ((!high_energy_xray_mode) || spreader_target_in_place)) || d == 0)
                )
            {
                if !door_closed {
                    return 0
                }
                if high_energy_xray_mode && (!spreader_target_in_place) {
                    return 0
                }
                if delivered_session_mgy >= max_fraction_mgy {
                    return 0
                }
                rem := max_fraction_mgy - delivered_session_mgy
                if requested_mgy > rem {
                    return rem
                }
                return requested_mgy
            }

            /// Implantable VVI cardiac pacemaker demand-pacing timing gate: inhibits on post-refractory intrinsic beat and paces at escape interval.
            @profile(iec62304_c)
            @total
            fn pacemaker_pace_due(
                elapsed_ms: i64 in 0..=5000,
                intrinsic_beat: bool,
                vref_ms: i64 in 150..=500,
                lower_rate_interval_ms: i64 in 500..=2000,
            ) -> bool {
                if elapsed_ms < vref_ms {
                    return false
                }
                if intrinsic_beat {
                    return false
                }
                return elapsed_ms >= lower_rate_interval_ms
            }

            /// Dual-capped infusion pump bolus limiter (microlitres): enforces both single-bolus maximum and rolling 1-hour dose ceiling.
            @profile(iec62304_c)
            fn infusion_safe_bolus_ul(
                requested_ul: i64 in 0..=50000,
                hourly_delivered_ul: i64 in 0..=500000,
                hourly_cap_ul: i64 in 0..=500000,
                single_bolus_max_ul: i64 in 0..=20000,
            ) -> i64
                ensures |b| (b >= 0 && b <= single_bolus_max_ul)
            {
                if hourly_delivered_ul >= hourly_cap_ul {
                    return 0
                }
                rem_hr := hourly_cap_ul - hourly_delivered_ul
                capped_single := if requested_ul > single_bolus_max_ul {
                    single_bolus_max_ul
                } else {
                    requested_ul
                }
                if capped_single > rem_hr {
                    return rem_hr
                }
                return capped_single
            }

            /// IEC 62304 Class C PCA / wireless infusion bolus retry & refractory lockout gate: duplicate packet retransmission or button bounce (`cmd_seq <= last_seq` or `elapsed_since_bolus_s < lockout_s`) delivers exactly `0 uL`.
            @profile(iec62304_c)
            fn bolus_retry_safe_ul(
                requested_ul: i64 in 0..=50000,
                cmd_seq: i64 in 0..=10000000,
                last_seq: i64 in 0..=10000000,
                elapsed_since_bolus_s: i64 in 0..=86400,
                lockout_s: i64 in 1..=86400,
                single_bolus_max_ul: i64 in 0..=20000,
            ) -> i64
                ensures |b| (
                    b >= 0
                    && b <= single_bolus_max_ul
                    && ((cmd_seq > last_seq && elapsed_since_bolus_s >= lockout_s) || b == 0)
                )
            {
                if cmd_seq <= last_seq || elapsed_since_bolus_s < lockout_s {
                    return 0
                }
                if requested_ul > single_bolus_max_ul {
                    return single_bolus_max_ul
                }
                return requested_ul
            }

            /// Count gaps between monotone sample indices in a recording. Ignore repeats and resets.
            @verified
            fn missing_samples(previous: i64 in 0..=4294967295, current: i64 in 0..=4294967295) -> i64
                ensures |n| n >= 0 && n <= current
                ensures |n| n == (if current <= previous { 0 } else { current - previous - 1 })
            {
                if current <= previous { return 0 }
                return current - previous - 1
            }
            "#,
        ),
        _ => None,
    }
}

/// Pinned zero-server Git dependency entry declared in `apsis.toml`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GitDepSpec {
    pub git_url: String,
    pub rev: Option<String>,
    pub sha3: Option<String>,
    pub cache_dir: PathBuf,
}

/// Parsed `apsis.toml` workspace manifest supporting `[package]`, local `path`, and pinned `git` `[dependencies]`.
#[derive(Debug, Clone)]
pub struct WorkspaceManifest {
    pub name: String,
    pub version: String,
    pub entry: PathBuf,
    pub deps: BTreeMap<String, PathBuf>,
    pub git_deps: BTreeMap<String, GitDepSpec>,
}

/// Computes a deterministic `SHA3-256` Merkle digest across all `.apsis` files in `pkg_dir`
/// (sorted by normalized relative path, excluding `.git/` and `.apsis/`).
pub fn compute_package_merkle_sha3(pkg_dir: &Path) -> Result<String, String> {
    fn walk(root: &Path, cur: &Path, out: &mut Vec<(String, Vec<u8>)>) -> Result<(), String> {
        let entries =
            fs::read_dir(cur).map_err(|e| format!("cannot read `{}`: {e}", cur.display()))?;
        let mut sorted: Vec<_> = entries
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("directory entry error in `{}`: {e}", cur.display()))?;
        sorted.sort_by_key(|e| e.path());
        for ent in sorted {
            let p = ent.path();
            let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if matches!(fname, ".git" | ".apsis" | "target") {
                continue;
            }
            if p.is_dir() {
                walk(root, &p, out)?;
            } else if p.extension().and_then(|s| s.to_str()) == Some("apsis") {
                let rel = p
                    .strip_prefix(root)
                    .unwrap_or(&p)
                    .to_string_lossy()
                    .replace('\\', "/");
                let bytes =
                    fs::read(&p).map_err(|e| format!("cannot read `{}`: {e}", p.display()))?;
                out.push((rel, bytes));
            }
        }
        Ok(())
    }

    let mut files = Vec::new();
    walk(pkg_dir, pkg_dir, &mut files)?;
    files.sort_by(|a, b| a.0.cmp(&b.0));
    let mut payload = String::from("apsis-pkg-merkle-v1\n");
    for (rel, bytes) in files {
        let file_digest = crate::sha3::sha3_256_hex(&bytes);
        payload.push_str(&format!("{rel}\t{file_digest}\n"));
    }
    Ok(crate::sha3::sha3_256_hex(payload.as_bytes()))
}

pub fn default_pkg_cache_root(workspace_root: &Path) -> PathBuf {
    if let Ok(custom) = std::env::var("APSIS_PKG_CACHE") {
        if !custom.trim().is_empty() {
            return PathBuf::from(custom);
        }
    }
    workspace_root.join(".apsis").join("deps")
}

pub fn git_dep_cache_dir(workspace_root: &Path, pkg_name: &str, rev: Option<&str>) -> PathBuf {
    let base = default_pkg_cache_root(workspace_root);
    if let Some(r) = rev {
        let short = &r[..r.len().min(12)];
        let pinned = base.join(format!("{pkg_name}-{short}"));
        if pinned.exists() || !base.join(pkg_name).exists() {
            return pinned;
        }
    }
    base.join(pkg_name)
}

/// Searches `start_dir` and its ancestors for an `apsis.toml` manifest.
pub fn find_workspace_manifest(start_dir: &Path) -> Option<(PathBuf, WorkspaceManifest)> {
    let mut cur = start_dir.to_path_buf();
    loop {
        let candidate = cur.join("apsis.toml");
        if candidate.is_file() {
            if let Ok(text) = fs::read_to_string(&candidate) {
                let manifest = parse_workspace_manifest(&text, &cur);
                return Some((cur, manifest));
            }
        }
        if !cur.pop() {
            return None;
        }
    }
}

fn strip_toml_quotes(s: &str) -> String {
    let t = s.trim();
    if t.len() >= 2
        && ((t.starts_with('"') && t.ends_with('"')) || (t.starts_with('\'') && t.ends_with('\'')))
    {
        t[1..t.len() - 1].to_string()
    } else {
        t.to_string()
    }
}

fn parse_workspace_manifest(text: &str, root: &Path) -> WorkspaceManifest {
    let mut name = "apsis-app".to_string();
    let mut version = "0.1.0".to_string();
    let mut entry = root.join("src/main.apsis");
    let mut deps = BTreeMap::new();
    let mut git_deps = BTreeMap::new();
    let mut section = String::new();

    for raw_line in text.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            section = line[1..line.len() - 1].trim().to_string();
            continue;
        }
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let key = k.trim();
        let val = v.trim();
        match section.as_str() {
            "package" => match key {
                "name" => name = strip_toml_quotes(val),
                "version" => version = strip_toml_quotes(val),
                "entry" => entry = root.join(strip_toml_quotes(val)),
                _ => {}
            },
            "dependencies" => {
                // Supports:
                // - `foo = "../foo"` or `foo = { path = "../foo" }`
                // - `foo = { git = "https://github.com/org/foo.git", rev = "...", sha3 = "..." }`
                if val.starts_with('{') && val.ends_with('}') {
                    let mut rel_path: Option<String> = None;
                    let mut git_url: Option<String> = None;
                    let mut rev: Option<String> = None;
                    let mut sha3: Option<String> = None;
                    for kv in val[1..val.len() - 1].split(',') {
                        if let Some((dk, dv)) = kv.split_once('=') {
                            match dk.trim() {
                                "path" => rel_path = Some(strip_toml_quotes(dv)),
                                "git" => git_url = Some(strip_toml_quotes(dv)),
                                "rev" | "tag" | "branch" => rev = Some(strip_toml_quotes(dv)),
                                "sha3" => sha3 = Some(strip_toml_quotes(dv)),
                                _ => {}
                            }
                        }
                    }
                    if let Some(p) = rel_path {
                        deps.insert(key.to_string(), root.join(p));
                    } else if let Some(gurl) = git_url {
                        let cdir = git_dep_cache_dir(root, key, rev.as_deref());
                        deps.insert(key.to_string(), cdir.clone());
                        git_deps.insert(
                            key.to_string(),
                            GitDepSpec {
                                git_url: gurl,
                                rev,
                                sha3,
                                cache_dir: cdir,
                            },
                        );
                    }
                } else {
                    deps.insert(key.to_string(), root.join(strip_toml_quotes(val)));
                }
            }
            _ => {}
        }
    }

    WorkspaceManifest {
        name,
        version,
        entry,
        deps,
        git_deps,
    }
}

pub fn resolve_dep_module_file(
    dir: &Path,
    path: &[String],
    span: Span,
) -> Result<Option<PathBuf>, Vec<Diagnostic>> {
    let Some((root, manifest)) = find_workspace_manifest(dir) else {
        return Ok(None);
    };
    let Some(pkg) = path.first() else {
        return Ok(None);
    };
    if let Some(gspec) = manifest.git_deps.get(pkg) {
        if !gspec.cache_dir.is_dir() {
            return Err(vec![Diagnostic::error(
                "E0024",
                format!(
                    "unfetched Git dependency `{pkg}` (`{}`): run `apsis fetch` or `apsis add {}` to populate `{}`",
                    gspec.git_url,
                    gspec.git_url,
                    gspec.cache_dir.display()
                ),
                span,
            )]);
        }
        if let Some(expected_sha3) = &gspec.sha3 {
            match compute_package_merkle_sha3(&gspec.cache_dir) {
                Ok(actual_sha3) if &actual_sha3 == expected_sha3 => {}
                Ok(actual_sha3) => {
                    return Err(vec![Diagnostic::error(
                        "E0024",
                        format!(
                            "Git package integrity failure on `{pkg}`: expected SHA3-256 `{expected_sha3}`, found `{actual_sha3}` in `{}`",
                            gspec.cache_dir.display()
                        ),
                        span,
                    )]);
                }
                Err(e) => {
                    return Err(vec![Diagnostic::error(
                        "E0024",
                        format!("failed verifying Git dependency `{pkg}`: {e}"),
                        span,
                    )]);
                }
            }
        }
    }
    // Integration tests in tests/ import the package through its manifest name.
    let local = pkg == &manifest.name && !manifest.deps.contains_key(pkg);
    let Some(dep_root) = manifest.deps.get(pkg).or_else(|| local.then_some(&root)) else {
        return Ok(None);
    };
    if path.len() == 1 {
        let lib = dep_root.join("src/lib.apsis");
        if local && !lib.is_file() && manifest.entry.is_file() {
            return Ok(Some(manifest.entry));
        }
        if lib.is_file() {
            return Ok(Some(lib));
        }
        let main = dep_root.join("src/main.apsis");
        if main.is_file() {
            return Ok(Some(main));
        }
        let direct = dep_root.join(format!("{}.apsis", path[0]));
        if direct.is_file() {
            return Ok(Some(direct));
        }
    } else {
        let mut in_src = dep_root.join("src");
        for seg in &path[1..] {
            in_src.push(seg);
        }
        in_src.set_extension("apsis");
        if in_src.is_file() {
            return Ok(Some(in_src));
        }
        let mut flat = dep_root.to_path_buf();
        for seg in &path[1..] {
            flat.push(seg);
        }
        flat.set_extension("apsis");
        if flat.is_file() {
            return Ok(Some(flat));
        }
    }
    Ok(None)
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
    let module = resolve_file_source(entry_file, &root_src, None)?;
    Ok((root_src, module))
}

pub(crate) fn resolve_file_source(
    path: &Path,
    source: &str,
    digest: Option<&mut String>,
) -> Result<Module, Vec<Diagnostic>> {
    let mut visited = BTreeSet::new();
    if let Ok(canon) = path.canonicalize() {
        visited.insert(canon);
    }
    let dir = path.parent().unwrap_or_else(|| Path::new("."));
    resolve_module(source, Some(dir), &mut visited, digest)
}

pub fn resolve_source_with_imports(
    source: &str,
    base_dir: Option<&Path>,
    visited: &mut BTreeSet<PathBuf>,
) -> Result<Module, Vec<Diagnostic>> {
    resolve_module(source, base_dir, visited, None)
}

// Hash the exact inputs we resolve, including alternate import syntax and embedded files.
// Ordinary checks can omit the digest and avoid all hashing work.
fn resolve_module(
    source: &str,
    base_dir: Option<&Path>,
    visited: &mut BTreeSet<PathBuf>,
    digest: Option<&mut String>,
) -> Result<Module, Vec<Diagnostic>> {
    let mut inputs = digest.as_ref().map(|_| {
        format!(
            "apsis-mod-v2|ver={}|self={}\n",
            crate::lockfile::LOCKFILE_COMPILER_VERSION,
            crate::lockfile::hash_source(source)
        )
    });
    let mut root = parse_source(source).map_err(|e| vec![e])?;
    let mut merged_items: Vec<Item> = Vec::new();
    let mut seen_std = BTreeSet::new();

    for item in &root.items {
        if let Item::ImportDecl { path, span, .. } = item {
            if path.first().map(String::as_str) == Some("std") {
                let std_key = path.join(".");
                if seen_std.insert(std_key) {
                    if let Some(std_src) = builtin_std_module(path) {
                        if !std_src.trim().is_empty() {
                            let std_mod = parse_source(std_src).map_err(|e| vec![e])?;
                            merged_items.extend(select_imports(path, &root.items, std_mod.items)?);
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
                    if let Some(dep_file) = resolve_dep_module_file(dir, path, *span)? {
                        rel = dep_file;
                    }
                }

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
                    let mut sub_hash = String::new();
                    let sub_mod = resolve_module(
                        &sub_src,
                        Some(sub_dir),
                        visited,
                        inputs.as_ref().map(|_| &mut sub_hash),
                    )?;
                    if let Some(buf) = &mut inputs {
                        buf.push_str(&format!("dep:{}={sub_hash}\n", path.join(".")));
                    }
                    merged_items.extend(select_imports(path, &root.items, sub_mod.items)?);
                }
            }
        }
    }

    merged_items.append(&mut root.items);
    root.items = deduplicate_decls(merged_items);
    expand_embed_files(&mut root.items, base_dir, inputs.as_mut())?;
    if let (Some(dest), Some(buf)) = (digest, inputs) {
        *dest = crate::sha3::sha3_256_hex(buf.as_bytes());
    }
    Ok(root)
}

fn expand_embed_files(
    items: &mut [Item],
    base_dir: Option<&Path>,
    inputs: Option<&mut String>,
) -> Result<(), Vec<Diagnostic>> {
    let mut errors = Vec::new();
    let mut inputs = inputs;
    let mut expand = |expr: &mut Expr| {
        if let Expr::EmbedFile { path, span } = expr {
            let resolved = if Path::new(path.as_str()).is_absolute() {
                PathBuf::from(path.as_str())
            } else if let Some(dir) = base_dir {
                dir.join(path.as_str())
            } else {
                PathBuf::from(path.as_str())
            };
            match fs::read_to_string(&resolved) {
                Ok(contents) => {
                    if let Some(buf) = &mut inputs {
                        buf.push_str(&format!(
                            "embed={}\n",
                            crate::lockfile::hash_source(&contents)
                        ));
                    }
                    let s = *span;
                    *expr = Expr::StringLit {
                        prefix: None,
                        value: contents,
                        span: s,
                    };
                }
                Err(e) => {
                    errors.push(Diagnostic::error(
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
    };
    for item in items {
        match item {
            Item::ConstDecl { value, .. } => visit_expr(value, &mut expand),
            Item::FnDecl(f) => visit_stmts(&mut f.body, &mut expand),
            Item::ImplDecl { methods, .. } => {
                for m in methods {
                    visit_stmts(&mut m.body, &mut expand);
                }
            }
            _ => {}
        }
    }
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

// Share the expression traversal between embedded-file expansion and selective imports.
fn visit_expr(expr: &mut Expr, visit: &mut impl FnMut(&mut Expr)) {
    match expr {
        Expr::ArrayLit { elements, .. } | Expr::Tuple { elements, .. } => {
            for e in elements {
                visit_expr(e, visit);
            }
        }
        Expr::StructInit { fields, base, .. } => {
            if let Some(b) = base {
                visit_expr(b, visit);
            }
            for (_, e) in fields {
                visit_expr(e, visit);
            }
        }
        Expr::EnumArrayLit { entries, .. } => {
            for (_, e, _) in entries {
                visit_expr(e, visit);
            }
        }
        Expr::BitPack { segments, .. } => {
            for (e, _, _) in segments {
                visit_expr(e, visit);
            }
        }
        Expr::Call { callee, args, .. } => {
            visit_expr(callee, visit);
            for a in args {
                visit_expr(&mut a.expr, visit);
            }
        }
        Expr::MethodCall { receiver, args, .. } => {
            visit_expr(receiver, visit);
            for a in args {
                visit_expr(&mut a.expr, visit);
            }
        }
        Expr::Block { stmts, .. } => visit_stmts(stmts, visit),
        Expr::InferredVariant {
            payload: Some(e), ..
        } => visit_expr(e, visit),
        Expr::MultiIndex {
            receiver, indices, ..
        } => {
            visit_expr(receiver, visit);
            for index in indices {
                visit_expr(index, visit);
            }
        }
        Expr::Slice {
            receiver,
            start,
            end,
            ..
        } => {
            visit_expr(receiver, visit);
            visit_expr(start, visit);
            visit_expr(end, visit);
        }
        Expr::DynamicField { receiver, .. } | Expr::FieldAccess { receiver, .. } => {
            visit_expr(receiver, visit)
        }
        Expr::Index {
            receiver, index, ..
        } => {
            visit_expr(receiver, visit);
            visit_expr(index, visit);
        }
        Expr::Try { inner, .. } | Expr::UnaryNeg { inner, .. } | Expr::UnaryNot { inner, .. } => {
            visit_expr(inner, visit)
        }
        Expr::Binary { lhs, rhs, .. } => {
            visit_expr(lhs, visit);
            visit_expr(rhs, visit);
        }
        Expr::Closure { body, .. } => visit_expr(body, visit),
        Expr::IfExpr {
            cond,
            then_expr,
            else_expr,
            ..
        } => {
            visit_expr(cond, visit);
            visit_expr(then_expr, visit);
            visit_expr(else_expr, visit);
        }
        Expr::MatchExpr {
            scrutinee, arms, ..
        } => {
            visit_expr(scrutinee, visit);
            for arm in arms {
                if let Some(g) = &mut arm.guard {
                    visit_expr(g, visit);
                }
                visit_stmts(&mut arm.body, visit);
            }
        }
        Expr::OrElse {
            expr: inner,
            fallback,
            ..
        } => {
            visit_expr(inner, visit);
            visit_stmts(fallback, visit);
        }
        Expr::Handle {
            expr: inner,
            arms,
            handler,
            ..
        } => {
            visit_expr(inner, visit);
            for a in arms {
                visit_expr(&mut a.body, visit);
            }
            if let Some(h) = handler {
                visit_expr(h, visit);
            }
        }
        _ => {}
    }
    visit(expr);
}

fn visit_stmts(stmts: &mut [Stmt], visit: &mut impl FnMut(&mut Expr)) {
    for s in stmts {
        match s {
            Stmt::Let { init, .. }
            | Stmt::TupleLet { init, .. }
            | Stmt::ArrayLet { init, .. }
            | Stmt::BitLet { init, .. }
            | Stmt::Assign { value: init, .. }
            | Stmt::DynamicFieldAssign { value: init, .. }
            | Stmt::Expr { expr: init, .. }
            | Stmt::Defer { expr: init, .. }
            | Stmt::ErrDefer { expr: init, .. }
            | Stmt::OkDefer { expr: init, .. } => visit_expr(init, visit),
            Stmt::IndexAssign { index, value, .. } => {
                visit_expr(index, visit);
                visit_expr(value, visit);
            }
            Stmt::MultiIndexAssign { indices, value, .. } => {
                for index in indices {
                    visit_expr(index, visit);
                }
                visit_expr(value, visit);
            }
            Stmt::Guard {
                cond, else_body, ..
            } => {
                visit_expr(cond, visit);
                visit_stmts(else_body, visit);
            }
            Stmt::Calc {
                start_expr, steps, ..
            } => {
                visit_expr(start_expr, visit);
                for (_, expr, _) in steps {
                    visit_expr(expr, visit);
                }
            }
            Stmt::StaticIf {
                cond,
                then_body,
                else_body,
                ..
            } => {
                visit_expr(cond, visit);
                visit_stmts(then_body, visit);
                visit_stmts(else_body, visit);
            }
            Stmt::StaticFor {
                start, end, body, ..
            } => {
                visit_expr(start, visit);
                visit_expr(end, visit);
                visit_stmts(body, visit);
            }
            Stmt::Return { expr: Some(e), .. } => visit_expr(e, visit),
            Stmt::If {
                cond,
                then_body,
                else_body,
                ..
            } => {
                visit_expr(cond, visit);
                visit_stmts(then_body, visit);
                visit_stmts(else_body, visit);
            }
            Stmt::While {
                cond,
                body,
                invariant,
                decreases,
                ..
            } => {
                if let Some(e) = invariant {
                    visit_expr(e, visit);
                }
                if let Some(e) = decreases {
                    visit_expr(e, visit);
                }
                visit_expr(cond, visit);
                visit_stmts(body, visit);
            }
            Stmt::ForRange {
                start, end, body, ..
            } => {
                visit_expr(start, visit);
                visit_expr(end, visit);
                visit_stmts(body, visit);
            }
            Stmt::ForIn { iter, body, .. } => {
                visit_expr(iter, visit);
                visit_stmts(body, visit);
            }
            Stmt::Match {
                scrutinee, arms, ..
            } => {
                visit_expr(scrutinee, visit);
                for arm in arms {
                    if let Some(g) = &mut arm.guard {
                        visit_expr(g, visit);
                    }
                    visit_stmts(&mut arm.body, visit);
                }
            }
            Stmt::GhostBlock { body, .. } => visit_stmts(body, visit),
            _ => {}
        }
    }
}

fn enforce_import_capability_firewall<'a>(
    path: &[String],
    items: impl Iterator<Item = &'a Item>,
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

fn collect_type_expr_names(te: &crate::ast::TypeExpr, out: &mut BTreeSet<String>) {
    out.insert(te.name.clone());
    for arg in &te.args {
        match arg {
            crate::ast::TypeArg::Type(inner) => collect_type_expr_names(inner, out),
            crate::ast::TypeArg::Unit(umap) => {
                for u in umap.keys() {
                    out.insert(u.clone());
                }
            }
            crate::ast::TypeArg::FrameTransform { from, to } => {
                out.insert(from.clone());
                out.insert(to.clone());
            }
            _ => {}
        }
    }
}

fn import_name(item: &Item) -> Option<&str> {
    match item {
        Item::FnDecl(f) => Some(&f.name),
        Item::ConstDecl { name, .. }
        | Item::UnitDecl { name, .. }
        | Item::SpaceDecl { name, .. }
        | Item::TypeDecl { name, .. }
        | Item::EnumDecl { name, .. }
        | Item::TraitDecl { name, .. } => Some(name),
        _ => None,
    }
}

// Both dependency discovery and private-name rewriting must cover contracts as well as bodies.
fn visit_import_refs(item: &mut Item, visit: &mut impl FnMut(&mut Expr)) {
    match item {
        Item::FnDecl(f) => {
            for expr in f.requires.iter_mut().chain(&mut f.ensures) {
                visit_expr(expr, visit);
            }
            for attr in &mut f.attrs {
                for (_, expr) in &mut attr.args {
                    visit_expr(expr, visit);
                }
            }
            visit_stmts(&mut f.body, visit);
        }
        Item::ConstDecl { value, .. } => visit_expr(value, visit),
        _ => {}
    }
}

// Only rewrite a function in call position, never a same-named parameter or local.
fn visit_import_names(
    item: &mut Item,
    constants: &BTreeSet<String>,
    mut visit: impl FnMut(&mut String),
) {
    visit_import_refs(item, &mut |expr| match expr {
        Expr::Call { callee, .. } => {
            if let Expr::Path { segments, .. } = callee.as_mut() {
                if let [name] = segments.as_mut_slice() {
                    visit(name);
                }
            }
        }
        Expr::Path { segments, .. } => {
            if let [name] = segments.as_mut_slice() {
                if constants.contains(name) {
                    visit(name);
                }
            }
        }
        _ => {}
    });
}

/// Combine repeated selections in source order, checking each declaration's effect
/// boundary against its own transitive dependencies before merging the results.
fn select_imports(
    path: &[String],
    imports: &[Item],
    mut items: Vec<Item>,
) -> Result<Vec<Item>, Vec<Diagnostic>> {
    // A test is discoverable only in its declaring file. Keep the function
    // callable (the self-hosted compiler invokes its runtime checks directly).
    // If a local test shares its name, reuse the private import renaming below.
    let mut shadowed_tests = BTreeSet::new();
    for item in &mut items {
        if let Item::FnDecl(f) = item {
            if f.attrs.iter().any(|a| a.name == "test") {
                f.attrs.retain(|a| a.name != "test");
                if imports
                    .iter()
                    .any(|it| matches!(it, Item::FnDecl(local) if local.name == f.name))
                {
                    shadowed_tests.insert(f.name.clone());
                }
            }
        }
    }
    let declarations: Vec<_> = imports
        .iter()
        .filter_map(|it| match it {
            Item::ImportDecl {
                path: p,
                members,
                allowed_effects,
                span,
            } if p == path => Some((members, allowed_effects.as_deref(), *span)),
            _ => None,
        })
        .collect();
    if shadowed_tests.is_empty() && declarations.iter().all(|(names, _, _)| names.is_empty()) {
        for (_, effects, span) in declarations {
            enforce_import_capability_firewall(path, items.iter(), effects, span)?;
        }
        return Ok(items);
    }

    let constants: BTreeSet<_> = items
        .iter()
        .filter_map(|it| match it {
            Item::ConstDecl { name, .. } => Some(name.clone()),
            _ => None,
        })
        .collect();
    let mut deps = BTreeMap::<String, BTreeSet<String>>::new();
    for it in &mut items {
        let Some(name) = import_name(it) else {
            continue;
        };
        let refs = deps.entry(name.to_owned()).or_default();
        if let Item::FnDecl(f) = it {
            for param in &f.params {
                collect_type_expr_names(&param.ty, refs);
            }
            if let Some(ty) = &f.ret_ty {
                collect_type_expr_names(ty, refs);
            }
        }
        visit_import_names(it, &constants, |name| {
            refs.insert(name.clone());
        });
    }
    let mut public = BTreeSet::new();
    let mut included = BTreeSet::new();
    for (members, effects, span) in declarations {
        let mut pending = if members.is_empty() {
            deps.keys().cloned().collect()
        } else {
            members.clone()
        };
        public.extend(pending.iter().cloned());
        let mut selected = BTreeSet::new();
        while let Some(name) = pending.pop() {
            if selected.insert(name.clone()) {
                if let Some(refs) = deps.get(&name) {
                    pending.extend(refs.iter().cloned());
                }
            }
        }
        let visible = items
            .iter()
            .filter(|it| import_name(it).is_none_or(|n| selected.contains(n)));
        enforce_import_capability_firewall(path, visible, effects, span)?;
        included.extend(selected);
    }
    items.retain(|it| import_name(it).is_none_or(|name| included.contains(name)));

    // Imports share a flat namespace. Keep helper functions and constants out of the
    // caller's namespace, including when the caller defines its own helper.
    let mut private = BTreeMap::new();
    for it in &mut items {
        let name = match it {
            Item::FnDecl(f) => &mut f.name,
            Item::ConstDecl { name, .. } => name,
            _ => continue,
        };
        if !public.contains(name) || shadowed_tests.contains(name) {
            let internal = format!("__apsis_{}_{}", path.join("_"), name);
            private.insert(name.clone(), internal.clone());
            *name = internal;
        }
    }
    if !private.is_empty() {
        for it in &mut items {
            visit_import_names(it, &constants, |name| {
                if let Some(new) = private.get(name) {
                    name.clone_from(new);
                }
            });
        }
    }
    Ok(items)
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
