//! End-to-end checks for the public standard library. Compile each module in isolation
//! so another import cannot accidentally supply a missing dependency.
use apsis_core::check_source;
use apsis_ir::{lower_module, Timeline, Vm};

fn run(module: &str, body: &str) {
    let source = format!("import std.{module}\nfn main() -> bool {{\n{body}\n}}");
    let (ast, _) = check_source(&source).unwrap_or_else(|e| panic!("{source}: {e:?}"));
    let ir = lower_module(&ast);
    let mut vm = Vm::new(&ir, Timeline::new_live());
    let result = vm
        .call_fn("main", vec![])
        .unwrap_or_else(|e| panic!("{source}: {e}"));
    assert!(result.0.as_bool(), "{source}");
}

#[test]
fn core() {
    run(
        "core",
        r#"
        return abs_diff_i32(-2147483648, 2147483647) == 4294967295 &&
            saturate_i32(-2147483649) == -2147483648 &&
            saturate_i32(2147483648) == 2147483647
    "#,
    );
}

#[test]
fn math() {
    run(
        "math",
        r#"
        return floor_div_i64(-7, 3) == -3 &&
            rem_euclid_i64(-7, 3) == 2 &&
            floor_div_i64(-6, 3) == -2 &&
            rem_euclid_i64(6, 3) == 0
    "#,
    );
}

#[test]
fn bits() {
    run(
        "bits",
        r#"
        return low_mask_u32(0) == 0 &&
            low_mask_u32(32) == 4294967295 &&
            extract_u32(240, 4, 4) == 15 &&
            rotl32(2147483649, 1) == 3 &&
            rotr32(3, 33) == 2147483649
    "#,
    );
}

#[test]
fn stats() {
    run(
        "stats",
        r#"
        return median4_i32(90, 2, 4, -90) == 3 &&
            median4_i32(-9, -3, -2, -1) == -2 &&
            median4_i32(7, 7, 7, 7) == 7
    "#,
    );
}

#[test]
fn interval() {
    run(
        "interval",
        r#"
        return gap_ticks(8, 10, 0, 5) == 3 &&
            gap_ticks(2, 4, 4, 7) == 0 &&
            interval_covers(2, 8, 2, 8) &&
            !interval_covers(1, 8, 3, 3)
    "#,
    );
}

#[test]
fn simd() {
    run(
        "simd",
        r#"
        a := vec4(1.0, 2.0, 3.0, 4.0)
        b := vec4_splat(2.0)
        return vec4_sum(vec4_add(a, b)) == 18.0 &&
            vec4_sum(vec4_sub(a, b)) == 2.0 &&
            vec4_sum(vec4_mul(a, b)) == 20.0 &&
            vec4_dot(a, a) == 30.0
    "#,
    );
}

#[test]
fn units() {
    run(
        "units",
        r#"
        return s_to_ms(1.5) == 1500.0 &&
            m_to_km(500.0) == 0.5 &&
            mps_to_kmh(10.0) == 36.0 &&
            kmh_to_mps(72.0) == 20.0 &&
            wh_to_j(2.0) == 7200.0 &&
            j_to_wh(1800.0) == 0.5
    "#,
    );
}

#[test]
fn space() {
    run(
        "space",
        r#"
        return distance_sq3(2.0, 3.0, 1.0, 5.0, 7.0, 1.0) == 25.0 &&
            point_in_sphere(2.0, 3.0, 1.0, 5.0, 7.0, 1.0, 5.0) &&
            !point_in_sphere(0.0,0.0,0.0,0.0,0.0,0.0,-1.0)
    "#,
    );
}

#[test]
fn orbit() {
    run(
        "orbit",
        r#"
        return ccsds_apid(6149) == 5 &&
            ccsds_seq_count(65535) == 16383 &&
            ccsds_next_seq(16383) == 0 &&
            ccsds_next_seq(7) == 8
    "#,
    );
}

#[test]
fn safety() {
    run(
        "safety",
        r#"
        return tmr_has_majority(1, 2, 2) &&
            !tmr_has_majority(1, 2, 4) &&
            tmr_vote_or(1, 2, 4, -1) == -1 &&
            tmr_vote_or(3, 8, 8, -1) == 8
    "#,
    );
}

#[test]
fn control() {
    run(
        "control",
        r#"
        return integral_clamped(10, 4, 11) == 11 &&
            integral_clamped(-10, -4, 11) == -11 &&
            integral_clamped(10, -2, 11) == 8
    "#,
    );
}

#[test]
fn aviation() {
    run(
        "aviation",
        r#"
        return !arinc653_window_active(9, 10, 4) &&
            arinc653_window_active(10, 10, 4) &&
            !arinc653_window_active(14, 10, 4) &&
            !arinc653_window_active(10, 10, 0)
    "#,
    );
}

#[test]
fn launch() {
    run(
        "launch",
        r#"
        return payload_margin_kg(500, 455, 45) == 0 &&
            payload_margin_kg(500, 490, 20) == -10
    "#,
    );
}

#[test]
fn recovery() {
    run(
        "recovery",
        r#"
        return booster_next_slot_min(60, 30, 80) == 90 &&
            booster_next_slot_min(60, 30, 120) == 120
    "#,
    );
}

#[test]
fn ev() {
    run(
        "ev",
        r#"
        return charge_limit_w(100, 200, 300) == 100 &&
            charge_limit_w(200, 100, 300) == 100 &&
            charge_limit_w(200, 200, 0) == 0
    "#,
    );
}

#[test]
fn robotics() {
    run(
        "robotics",
        r#"
        return encoder_delta16(65535, 1) == 2 &&
            encoder_delta16(1, 65535) == -2 &&
            encoder_delta16(0, 32768) == -32768 &&
            encoder_delta16(32768, 0) == -32768
    "#,
    );
}

#[test]
fn rail() {
    run(
        "rail",
        r#"
        return arrival_delay_s(600, 580) == -20 &&
            arrival_delay_s(600, 601) == 1
    "#,
    );
}

#[test]
fn medical() {
    run(
        "medical",
        r#"
        return missing_samples(1, 4) == 2 &&
            missing_samples(2, 3) == 0 &&
            missing_samples(3, 1) == 0
    "#,
    );
}

#[test]
fn os() {
    run(
        "os",
        r#"
        return ring_free(1, 3, 8) == 1 &&
            ring_free(2, 3, 8) == 0 &&
            ring_free(3, 3, 8) == 7 &&
            ring_free(8, 0, 8) == 0 &&
            ring_prev(0, 4) == 3 &&
            ring_prev(3, 4) == 2 &&
            ring_prev(0, 0) == 0
    "#,
    );
}

#[test]
fn arena() {
    run(
        "arena",
        r#"
        return arena_alloc_end(3, 4, 12) == 12 &&
            arena_alloc_end(3, 4, 11) == -1 &&
            arena_alloc_end(8, 0, 8) == 8
    "#,
    );
}

#[test]
fn vec() {
    run(
        "vec",
        r#"
        mut a := arena_new(4)
        defer arena_free(take a)
        mut b := arena_new(4)
        defer arena_free(take b)
        empty := vec_find_last(inout a, 5)
        arena_push(inout a, 5)
        arena_push(inout a, 1)
        arena_push(inout a, 5)
        shorter := vec_equal(inout a, inout b)
        arena_push(inout b, 5)
        arena_push(inout b, 1)
        arena_push(inout b, 5)
        same := vec_equal(inout a, inout b)
        arena_set(inout b, 1, 2)
        return empty == -1 &&
            !shorter &&
            same &&
            !vec_equal(inout a, inout b) &&
            vec_count(inout a, 5) == 2 &&
            vec_find_last(inout a, 5) == 2 &&
            vec_find_last(inout a, 0) == -1
    "#,
    );
}

#[test]
fn sync() {
    run(
        "sync",
        r#"
        return barrier_remaining(0, 4) == 4 &&
            barrier_remaining(4, 4) == 0 &&
            barrier_remaining(5, 4) == 0
    "#,
    );
}

#[test]
fn bytes() {
    run(
        "bytes",
        r#"
        return read_be_i16(128, 0) == -32768 &&
            read_be_i16(127, 255) == 32767 &&
            read_le_i16(255, 255) == -1 &&
            read_le_i16(1, 128) == -32767
    "#,
    );
}

#[test]
fn calendar() {
    run(
        "calendar",
        r#"
        return days_until_month_end(2000, 2, 28) == 1 &&
            days_until_month_end(1900, 2, 28) == 0 &&
            days_until_month_end(1900, 2, 29) == -1 &&
            days_until_month_end(2024, 13, 1) == -1
    "#,
    );
}

#[test]
fn time() {
    run(
        "time",
        r#"
        return us_to_ms_ceil(0) == 0 &&
            us_to_ms_ceil(999) == 1 &&
            us_to_ms_ceil(1000) == 1 &&
            us_to_ms_ceil(1001) == 2 &&
            us_to_ms_ceil(9223372036854775807) == 9223372036854776
    "#,
    );
}

#[test]
fn io() {
    run(
        "io",
        r#"
        return varint_first_byte(127) == 127 &&
            varint_first_byte(128) == 128 &&
            varint_first_byte(300) == 172 &&
            varint_payload(172) == 44 &&
            varint_has_more(172) &&
            !varint_has_more(127)
    "#,
    );
}

#[test]
fn net() {
    run(
        "net",
        r#"
        return ipv4_header_bytes(69) == 20 &&
            ipv4_header_bytes(79) == 60 &&
            ipv4_header_bytes(68) == 0 &&
            ipv4_payload_bytes(96, 60) == -1 &&
            ipv4_payload_bytes(70, 20) == -1 &&
            ipv4_payload_bytes(69, 20) == 0 &&
            ipv4_payload_bytes(70, 44) == 20
    "#,
    );
}

#[test]
fn dsp() {
    run(
        "dsp",
        r#"
        return dc_block_step(5.0, 5.0, 2.0, 0.5) == 1.0 &&
            moving_average4(1.0, 2.0, 3.0, 4.0) == 2.5
    "#,
    );
}

#[test]
fn bpf() {
    run(
        "bpf",
        r#"
        return packet_range_ok(10, 8, 2) &&
            packet_range_ok(10, 10, 0) &&
            !packet_range_ok(10, 11, 0) &&
            !packet_range_ok(4294967295, 4294967295, 1)
    "#,
    );
}

#[test]
fn tx() {
    run(
        "tx",
        r#"
        return tx_savepoint_valid(1, 1, 3, 3) &&
            !tx_savepoint_valid(1, 2, 2, 3) &&
            !tx_savepoint_valid(1, 1, 4, 3) &&
            !tx_savepoint_valid(1, 1, -1, 3)
    "#,
    );
}

#[test]
fn db() {
    run(
        "db",
        r#"
        hdr := wal_header_pack(4294967295, 65535, 257)
        return wal_header_kind(hdr) == 1 &&
            wal_record_bytes(hdr) == 65543 &&
            wal_record_bytes(0) == 8
    "#,
    );
}

#[test]
fn ascii() {
    run(
        "ascii",
        r#"
        return ascii_is_control(127) &&
            !ascii_is_control(32) &&
            ascii_is_hex_digit(70) &&
            ascii_is_hex_digit(97) &&
            !ascii_is_hex_digit(71) &&
            ascii_eq_ignore_case(90, 122) &&
            !ascii_eq_ignore_case(91, 123)
    "#,
    );
}

#[test]
fn hex() {
    run(
        "hex",
        r#"
        return hex_encoded_len(32) == 64 &&
            hex_decoded_len(64) == 32 &&
            hex_decoded_len(3) == -1 &&
            hex_decoded_len(0) == 0
    "#,
    );
}

#[test]
fn utf8() {
    run(
        "utf8",
        r#"
        return utf8_is_scalar(1114111) &&
            !utf8_is_scalar(1114112) &&
            !utf8_is_scalar(55296) &&
            !utf8_is_scalar(57343) &&
            utf8_is_scalar(57344) &&
            utf8_is_boundary(240) &&
            !utf8_is_boundary(191)
    "#,
    );
}

#[test]
fn csv() {
    run(
        "csv",
        r#"
        return csv_encoded_len(5, 0, false) == 5 &&
            csv_encoded_len(5, 2, false) == 9 &&
            csv_encoded_len(0, 0, true) == 2 &&
            csv_encoded_len(1, 2, true) == -1
    "#,
    );
}

#[test]
fn decimal() {
    run(
        "decimal",
        r#"
        return decimal_u32_len(0) == 1 &&
            decimal_u32_len(99) == 2 &&
            decimal_u32_len(100) == 3 &&
            decimal_u32_len(999999999) == 9 &&
            decimal_u32_len(4294967295) == 10
    "#,
    );
}

#[test]
fn text() {
    run(
        "text",
        r#"
        return json_is_space(10) &&
            !json_is_space(12) &&
            json_escape_width(0) == 6 &&
            json_escape_width(10) == 2 &&
            json_escape_width(34) == 2 &&
            json_escape_width(92) == 2 &&
            json_escape_width(47) == 1
    "#,
    );
}

#[test]
fn arrow() {
    run(
        "arrow",
        r#"
        return arrow_clear_valid(7, 65) == 5 &&
            arrow_clear_valid(arrow_set_valid(3, 63), 63) == 3 &&
            arrow_word_index(63) == 0 &&
            arrow_word_index(64) == 1
    "#,
    );
}

#[test]
fn dist() {
    run(
        "dist",
        r#"
        return raft_votes_needed(0, 1) == 1 &&
            raft_votes_needed(2, 4) == 1 &&
            raft_votes_needed(3, 5) == 0 &&
            raft_votes_needed(5, 5) == 0
    "#,
    );
}

#[test]
fn nn() {
    run(
        "nn",
        r#"
        return relu6_f64(-1.0) == 0.0 &&
            relu6_f64(12.0) == 6.0 &&
            hard_sigmoid_f64(0.0) == 0.5 &&
            hard_swish_f64(1.5) == 1.125 &&
            hard_swish_f64(4.0) == 4.0
    "#,
    );
}

#[test]
fn optim() {
    run(
        "optim",
        r#"
        return linear_decay_lr(5.0, 10.0, 1.0, 0.5) == 0.75 &&
            linear_decay_lr(12.0, 10.0, 1.0, 0.5) == 0.5 &&
            linear_decay_lr(0.0, 0.0, 1.0, 0.5) == 0.5 &&
            ema_weight(2.0, 6.0, 0.75) == 3.0
    "#,
    );
}

#[test]
fn world() {
    run(
        "world",
        r#"
        return aabb_overlap_2d(0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0) == 1 &&
            aabb_overlap_2d(0.0, 0.0, 1.0, 1.0, 0.0, 2.0, 1.0, 3.0) == 0
    "#,
    );
}

#[test]
fn quantum() {
    run(
        "quantum",
        r#"
        return qubit_norm_sq(0.5, 0.5, -0.5, 0.5) == 1.0 &&
            pauli_x_expect(0.5, 0.5, 0.5, 0.5) == 1.0 &&
            pauli_y_expect(0.5, 0.5, -0.5, 0.5) == 1.0 &&
            pauli_y_expect(-0.5, 0.5, 0.5, 0.5) == -1.0
    "#,
    );
}

#[test]
fn crypto() {
    run(
        "crypto",
        r#"
        for size in 1..256 {
            for length in 0..33 {
                padding := pkcs7_padding_len(length, size)
                if padding < 1 || padding > size || (length + padding) % size != 0 { return false }
            }
        }
        return pkcs7_padding_len(0, 16) == 16 &&
            pkcs7_padding_len(15, 16) == 1 &&
            pkcs7_padding_len(16, 16) == 16 &&
            pkcs7_padding_len(255, 255) == 255
    "#,
    );
}

#[test]
fn fin() {
    run(
        "fin",
        r#"
        return realized_pnl(100, 110, 2, 3) == 5 &&
            realized_pnl(100, 100, 2, 3) == -5
    "#,
    );
}

#[test]
fn bio() {
    run(
        "bio",
        r#"
        return packed_dna_bytes(0) == 0 &&
            packed_dna_bytes(4) == 1 &&
            packed_dna_bytes(5) == 2 &&
            packed_dna_bytes(4294967295) == 1073741824
    "#,
    );
}

#[test]
fn chem() {
    run(
        "chem",
        r#"
        return mass_grams(0.5, 18.0) == 9.0 &&
            amount_moles(9.0, 18.0) == 0.5
    "#,
    );
}

#[test]
fn ui() {
    run(
        "ui",
        r#"
        return rgba_with_alpha(rgba_pack(1, 2, 3, 4), 0) == rgba_pack(1, 2, 3, 0) &&
            ui_center_offset(10, 3) == 3 &&
            ui_center_offset(4, 10) == 0
    "#,
    );
}

#[test]
fn chain() {
    run(
        "chain",
        r#"
        return lamports_spendable(100, 10, 5) == 85 &&
            lamports_spendable(5, 4, 2) == 0 &&
            lamports_spendable(5, 10, 9223372036854775807) == 0
    "#,
    );
}

#[test]
fn enterprise() {
    run(
        "enterprise",
        r#"
        for parts in 1..12 {
            mut sum: i64 = 0
            for i in 0..parts {
                share := invoice_share(101, parts, i)
                if share < 0 { return false }
                sum = sum + share
            }
            if sum != 101 { return false }
        }
        return invoice_share(100, 3, 0) == 34 &&
            invoice_share(100, 3, 2) == 33 &&
            invoice_share(2, 3, 2) == 0 &&
            invoice_share(2, 3, 3) == -1
    "#,
    );
}
