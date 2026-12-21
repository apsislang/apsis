//! Table-driven CRCs used on the sensor and fabric wires.
//!
//! * [`crc16_csi2`]: MIPI CSI-2 long-packet footer. Polynomial `x^16 + x^12 + x^5 + 1`
//!   (`0x1021`), processed LSB first (reflected `0x8408`), seed `0xFFFF`, no final XOR.
//! * [`crc32_ieee`]: IEEE 802.3 CRC-32 (reflected `0xEDB88320`). RoCEv2 and InfiniBand use
//!   it for the invariant CRC (ICRC).
//! * [`crc16_ib_vcrc`]: InfiniBand variant CRC, polynomial `0x100B` (reflected `0xD008`),
//!   seed `0xFFFF`, final XOR `0xFFFF`.

const fn reflected_table16(poly: u16) -> [u16; 256] {
    let mut table = [0u16; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u16;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 { (c >> 1) ^ poly } else { c >> 1 };
            k += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
}

const fn reflected_table32(poly: u32) -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 { (c >> 1) ^ poly } else { c >> 1 };
            k += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
}

static CSI2_TABLE: [u16; 256] = reflected_table16(0x8408);
static VCRC_TABLE: [u16; 256] = reflected_table16(0xD008);
static CRC32_TABLE: [u32; 256] = reflected_table32(0xEDB8_8320);

/// Continues a CSI-2 CRC-16 over `data` from a raw register state.
#[inline]
pub fn crc16_csi2_update(mut crc: u16, data: &[u8]) -> u16 {
    for &b in data {
        crc = (crc >> 8) ^ CSI2_TABLE[((crc ^ b as u16) & 0xFF) as usize];
    }
    crc
}

/// MIPI CSI-2 packet footer checksum of a long-packet payload.
#[inline]
pub fn crc16_csi2(data: &[u8]) -> u16 {
    crc16_csi2_update(0xFFFF, data)
}

/// InfiniBand variant CRC (VCRC) over an entire link packet, including the ICRC.
pub fn crc16_ib_vcrc(data: &[u8]) -> u16 {
    let mut crc = 0xFFFFu16;
    for &b in data {
        crc = (crc >> 8) ^ VCRC_TABLE[((crc ^ b as u16) & 0xFF) as usize];
    }
    !crc
}

/// Continues a reflected CRC-32 from a raw (un-inverted) register state.
#[inline]
pub fn crc32_update(mut crc: u32, data: &[u8]) -> u32 {
    for &b in data {
        crc = (crc >> 8) ^ CRC32_TABLE[((crc ^ b as u32) & 0xFF) as usize];
    }
    crc
}

/// IEEE 802.3 CRC-32 with the standard `!0` seed and final inversion.
#[inline]
pub fn crc32_ieee(data: &[u8]) -> u32 {
    !crc32_update(!0, data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn standard_check_values() {
        // Catalogue check values for the ASCII string "123456789".
        assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc16_csi2(b"123456789"), 0x6F91); // CRC-16/MCRF4XX
    }

    #[test]
    fn csi2_spec_payload_vectors() {
        // Worked examples from the MIPI CSI-2 specification (packet footer section).
        let p1 = [
            0xFF, 0x00, 0x00, 0x02, 0xB9, 0xDC, 0xF3, 0x72, 0xBB, 0xD4, 0xB8, 0x5A, 0xC8, 0x75,
            0xC2, 0x7C, 0x81, 0xF8, 0x05, 0xDF, 0xFF, 0x00, 0x00, 0x01,
        ];
        let p2 = [
            0xFF, 0x00, 0x00, 0x00, 0x1E, 0xF0, 0x1E, 0xC7, 0x4F, 0x82, 0x78, 0xC5, 0x82, 0xE0,
            0x8C, 0x70, 0xD2, 0x3C, 0x78, 0xE9, 0xFF, 0x00, 0x00, 0x01,
        ];
        assert_eq!(crc16_csi2(&p1), 0x00F0);
        assert_eq!(crc16_csi2(&p2), 0xE569);
    }

    #[test]
    fn rocev2_icrc_seed_after_lrh_mask() {
        // RoCEv2 replaces the absent LRH with 8 bytes of 0xFF. The resulting CRC-32 register
        // value is the well-known constant 0xDEBB20E3 used by Linux `rdma_rxe`.
        assert_eq!(crc32_update(!0, &[0xFF; 8]), 0xDEBB_20E3);
    }

    #[test]
    fn incremental_matches_one_shot() {
        let data: Vec<u8> = (0..=255u8).collect();
        let split = crc32_update(crc32_update(!0, &data[..100]), &data[100..]);
        assert_eq!(!split, crc32_ieee(&data));
        let s16 = crc16_csi2_update(crc16_csi2_update(0xFFFF, &data[..7]), &data[7..]);
        assert_eq!(s16, crc16_csi2(&data));
        assert_ne!(crc16_ib_vcrc(&data), crc16_ib_vcrc(&data[1..]));
    }
}
