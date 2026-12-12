//! Fixtures the hub and ssh integration tests share.

#![allow(dead_code)]

use sha2::{Digest, Sha256};

/// Everything a finished process wrote, stdout then stderr.
pub fn text(o: &std::process::Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    )
}

pub fn sha(data: &[u8]) -> String {
    hex::encode(Sha256::digest(data))
}

/// `n` deterministic pseudo-random bytes.
pub fn prng(seed: u64, n: usize) -> Vec<u8> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut out = Vec::with_capacity(n + 8);
    while out.len() < n {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        out.extend_from_slice(&s.to_le_bytes());
    }
    out.truncate(n);
    out
}

/// A valid safetensors file with one `U8` tensor of `n` pseudo-random bytes.
pub fn safetensors(seed: u64, n: usize) -> Vec<u8> {
    let mut hdr =
        serde_json::json!({ "w": { "dtype": "U8", "shape": [n], "data_offsets": [0, n] } })
            .to_string()
            .into_bytes();
    while !hdr.len().is_multiple_of(8) {
        hdr.push(b' ');
    }
    let mut out = (hdr.len() as u64).to_le_bytes().to_vec();
    out.extend(hdr);
    out.extend(prng(seed, n));
    out
}

/// A valid GGUF: one string key per `(key, value)` and one F32 tensor holding `tensor` (a multiple of 4 bytes).
pub fn gguf(strings: &[(&str, &str)], tensor: &[u8]) -> Vec<u8> {
    fn s(out: &mut Vec<u8>, v: &str) {
        out.extend_from_slice(&(v.len() as u64).to_le_bytes());
        out.extend_from_slice(v.as_bytes());
    }
    let mut out = b"GGUF".to_vec();
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&1u64.to_le_bytes());
    out.extend_from_slice(&((strings.len() + 1) as u64).to_le_bytes());
    for (k, v) in std::iter::once(&("general.architecture", "llama")).chain(strings) {
        s(&mut out, k);
        out.extend_from_slice(&8u32.to_le_bytes());
        s(&mut out, v);
    }
    s(&mut out, "w");
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&((tensor.len() / 4) as u64).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    out.resize(out.len().div_ceil(32) * 32, 0);
    out.extend_from_slice(tensor);
    out
}
