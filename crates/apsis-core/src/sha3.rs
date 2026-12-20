//! Pure-Rust, zero-dependency FIPS 202 Keccak-f[1600] (`SHA3-256` and `SHAKE-256` XOF).
//!
//! Provides the cryptographic sponge & extendable-output function (XOF) backbone
//! used by NIST post-quantum standards (ML-KEM / FIPS 203, ML-DSA / FIPS 204, SLH-DSA / FIPS 205).

use crate::sha256::hex_encode;

const RC: [u64; 24] = [
    0x0000_0000_0000_0001,
    0x0000_0000_0000_8082,
    0x8000_0000_0000_808a,
    0x8000_0000_8000_8000,
    0x0000_0000_0000_808b,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8009,
    0x0000_0000_0000_008a,
    0x0000_0000_0000_0088,
    0x0000_0000_8000_8009,
    0x0000_0000_8000_000a,
    0x0000_0000_8000_808b,
    0x8000_0000_0000_008b,
    0x8000_0000_0000_8089,
    0x8000_0000_0000_8003,
    0x8000_0000_0000_8002,
    0x8000_0000_0000_0080,
    0x0000_0000_0000_800a,
    0x8000_0000_8000_000a,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8080,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8008,
];

const RHO: [u32; 25] = [
    0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14,
];

const PI: [usize; 25] = [
    0, 10, 20, 5, 15, 16, 1, 11, 21, 6, 7, 17, 2, 12, 22, 23, 8, 18, 3, 13, 14, 24, 9, 19, 4,
];

fn keccak_f1600(state: &mut [u64; 25]) {
    for &rc in &RC {
        // Theta
        let mut c = [0u64; 5];
        for x in 0..5 {
            c[x] = state[x] ^ state[x + 5] ^ state[x + 10] ^ state[x + 15] ^ state[x + 20];
        }
        let mut d = [0u64; 5];
        for x in 0..5 {
            d[x] = c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1);
        }
        for x in 0..5 {
            for y in 0..5 {
                state[x + 5 * y] ^= d[x];
            }
        }

        // Rho and Pi
        let mut b = [0u64; 25];
        for i in 0..25 {
            b[PI[i]] = state[i].rotate_left(RHO[i]);
        }

        // Chi
        for y in 0..5 {
            let row = 5 * y;
            for x in 0..5 {
                state[row + x] = b[row + x] ^ ((!b[row + (x + 1) % 5]) & b[row + (x + 2) % 5]);
            }
        }

        // Iota
        state[0] ^= rc;
    }
}

fn sponge(rate: usize, domain_sep: u8, input: &[u8], out_len: usize) -> Vec<u8> {
    let mut state = [0u64; 25];
    let mut block = vec![0u8; rate];

    // Absorb full blocks
    let mut offset = 0;
    while offset + rate <= input.len() {
        for (i, chunk) in input[offset..offset + rate]
            .as_chunks::<8>()
            .0
            .iter()
            .enumerate()
        {
            state[i] ^= u64::from_le_bytes(*chunk);
        }
        keccak_f1600(&mut state);
        offset += rate;
    }

    // Pad final block (pad10*1 with domain separation suffix)
    let rem = &input[offset..];
    block[..rem.len()].copy_from_slice(rem);
    block[rem.len()] = domain_sep;
    block[rate - 1] |= 0x80;
    for (i, chunk) in block.as_chunks::<8>().0.iter().enumerate() {
        state[i] ^= u64::from_le_bytes(*chunk);
    }
    keccak_f1600(&mut state);

    // Squeeze
    let mut out = Vec::with_capacity(out_len);
    while out.len() < out_len {
        for lane in state.iter().take(rate / 8) {
            let bytes = lane.to_le_bytes();
            let take = (out_len - out.len()).min(8);
            out.extend_from_slice(&bytes[..take]);
            if out.len() == out_len {
                break;
            }
        }
        if out.len() < out_len {
            keccak_f1600(&mut state);
        }
    }
    out
}

/// Computes FIPS 202 `SHA3-256` (rate = 136 bytes, domain separator `0x06`).
pub fn sha3_256(data: &[u8]) -> [u8; 32] {
    let v = sponge(136, 0x06, data, 32);
    v.try_into().unwrap()
}

pub fn sha3_256_hex(data: &[u8]) -> String {
    hex_encode(&sha3_256(data))
}

/// Computes FIPS 202 `SHAKE-256` extendable-output function (rate = 136 bytes, domain separator `0x1F`).
pub fn shake256(data: &[u8], out_len: usize) -> Vec<u8> {
    sponge(136, 0x1F, data, out_len)
}

pub fn shake256_hex(data: &[u8], out_len: usize) -> String {
    hex_encode(&shake256(data, out_len))
}

/// Computes pre-FIPS Ethereum `Keccak-256` (rate = 136 bytes, domain separator `0x01`).
pub fn keccak_256(data: &[u8]) -> [u8; 32] {
    let v = sponge(136, 0x01, data, 32);
    v.try_into().unwrap()
}

pub fn keccak_256_hex(data: &[u8]) -> String {
    hex_encode(&keccak_256(data))
}

/// Computes the canonical 4-byte Ethereum ABI function selector `keccak256(sig)[0..4]`,
/// e.g. `evm_selector4("transfer(address,uint256)") == [0xa9, 0x05, 0x9c, 0xbb]`.
pub fn evm_selector4(canonical_sig: &str) -> [u8; 4] {
    let h = keccak_256(canonical_sig.as_bytes());
    [h[0], h[1], h[2], h[3]]
}
