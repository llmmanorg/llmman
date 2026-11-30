//! What the scanner needs to know about ggml tensor types beyond
//! [`crate::gguf`]: names for the newest ids, a tensor's byte size, and the
//! block layouts in which a zero fp16 scale makes every weight zero.

use crate::gguf::{ggml_type_layout, ggml_type_name};

/// `(elements per block, bytes per block)`, [`ggml_type_layout`].
pub fn layout(ty: u32) -> Option<(u64, u64)> {
    ggml_type_layout(ty)
}

pub fn type_name(ty: u32) -> String {
    match ty {
        39 => "MXFP4".into(),
        40 => "NVFP4".into(),
        41 => "Q1_0".into(),
        other => match ggml_type_name(other) {
            "unknown" => format!("type {other}"),
            name => name.into(),
        },
    }
}

/// Why a tensor's size could not be worked out.
#[derive(Debug, PartialEq, Eq)]
pub enum SizeError {
    UnknownType,
    /// Row length is not a multiple of the block size.
    RowNotBlockAligned,
    Overflow,
}

/// Bytes a tensor of `dims` (as stored, innermost first) takes: the row of
/// `dims[0]` elements in blocks, times the remaining dimensions. Mirrors
/// `ggml_nbytes` for contiguous tensors. No dimensions means a scalar.
pub fn tensor_nbytes(ty: u32, dims: &[u64]) -> Result<u64, SizeError> {
    let (block_elems, block_bytes) = layout(ty).ok_or(SizeError::UnknownType)?;
    let ne0 = dims.first().copied().unwrap_or(1);
    if ne0 % block_elems != 0 {
        return Err(SizeError::RowNotBlockAligned);
    }
    let mut bytes = (ne0 / block_elems)
        .checked_mul(block_bytes)
        .ok_or(SizeError::Overflow)?;
    for d in dims.iter().skip(1) {
        bytes = bytes.checked_mul(*d).ok_or(SizeError::Overflow)?;
    }
    Ok(bytes)
}

/// Number of elements, `None` on overflow.
pub fn element_count(dims: &[u64]) -> Option<u64> {
    dims.iter().try_fold(1u64, |acc, d| acc.checked_mul(*d))
}

/// Where in a block the fp16 scale(s) sit and which byte runs carry the
/// quantized weights, for the types where zero scale(s) mean every weight
/// is zero.
pub struct ScaleLayout {
    /// Byte offsets of the fp16 fields that must all be zero.
    pub scales: &'static [usize],
    /// `(offset, length)` of the runs that are weight data. Together with the
    /// scale fields they make up the whole block.
    pub payload: &'static [(usize, usize)],
    /// The reference quantizer writes `-0.0` as the scale of an all-zero block
    /// (`d = max / -8` with `max == 0`), so a negative zero scale on a block
    /// with a natural payload is ordinary for this type.
    pub honest_negative_zero: bool,
}

/// Block layouts, from `block_*` in ggml's `ggml-common.h`. Covered: Q4_0,
/// Q4_1, Q5_0, Q5_1, Q8_0, Q8_1 and the K-quants Q2_K to Q6_K. The IQ, TQ,
/// MXFP4/NVFP4 and Q1_0 types are not: their reference quantizers do not
/// leave a fixed byte pattern in an all-zero block, so non-zero bytes under
/// a zero scale cannot be told from ordinary output.
pub fn scale_layout(ty: u32) -> Option<ScaleLayout> {
    let l = |scales, payload, honest_negative_zero| ScaleLayout {
        scales,
        payload,
        honest_negative_zero,
    };
    Some(match ty {
        2 => l(&[0], &[(2, 16)], true),
        3 => l(&[0, 2], &[(4, 16)], false),
        6 => l(&[0], &[(2, 4), (6, 16)], true),
        7 => l(&[0, 2], &[(4, 4), (8, 16)], false),
        8 => l(&[0], &[(2, 32)], false),
        9 => l(&[0], &[(2, 2), (4, 32)], false),
        10 => l(&[80, 82], &[(0, 16), (16, 64)], false),
        11 => l(&[108], &[(0, 32), (32, 64), (96, 12)], false),
        12 => l(&[0, 2], &[(4, 12), (16, 128)], false),
        13 => l(&[0, 2], &[(4, 12), (16, 32), (48, 128)], false),
        14 => l(&[208], &[(0, 128), (128, 64), (192, 16)], false),
        _ => return None,
    })
}

/// Bytes an all-zero-weight block may hold per payload run without being
/// data: each run constant, and the constant one the reference quantizers
/// write (`0x00`, the `0x88` nibble pair of Q4_0, the `0xFF` high bits of
/// Q5_0).
fn is_natural_fill(run: &[u8]) -> bool {
    match run.first() {
        None => true,
        Some(&b) => matches!(b, 0x00 | 0x88 | 0xff) && run.iter().all(|&x| x == b),
    }
}

/// What a pass over one tensor's blocks found.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ScaleStats {
    /// Zero-scale blocks whose weight bytes are not an ordinary fill.
    pub hidden_blocks: u64,
    pub first_hidden: Option<u64>,
    /// Payload bytes in those blocks.
    pub hidden_bytes: u64,
    /// Blocks with a `-0.0` scale that are not explained by the quantizer.
    pub negative_zero_blocks: u64,
    pub first_negative_zero: Option<u64>,
}

/// Scans whole `blocks` (a multiple of `block_bytes`) that start at file
/// offset `base`.
pub fn scan_blocks(
    layout: &ScaleLayout,
    block_bytes: usize,
    blocks: &[u8],
    base: u64,
    stats: &mut ScaleStats,
) {
    // Hot loop: one or two 16-bit loads and a compare per block; the payload
    // is only looked at for blocks that already have a zero scale.
    let s0 = layout.scales[0];
    let s1 = layout.scales.get(1).copied();
    for (i, block) in blocks.chunks_exact(block_bytes).enumerate() {
        let a = u16::from_le_bytes([block[s0], block[s0 + 1]]);
        let b = match s1 {
            Some(o) => u16::from_le_bytes([block[o], block[o + 1]]),
            None => 0,
        };
        if (a | b) & 0x7fff != 0 {
            continue;
        }
        let at = base + (i * block_bytes) as u64;
        let natural = layout
            .payload
            .iter()
            .all(|&(o, n)| is_natural_fill(&block[o..o + n]));
        if !natural {
            stats.hidden_blocks += 1;
            stats.first_hidden.get_or_insert(at);
            stats.hidden_bytes += layout.payload.iter().map(|&(_, n)| n as u64).sum::<u64>();
        }
        let negative = a == 0x8000 || (s1.is_some() && b == 0x8000);
        if negative && !(layout.honest_negative_zero && natural) {
            stats.negative_zero_blocks += 1;
            stats.first_negative_zero.get_or_insert(at);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_follow_the_block_tables() {
        assert_eq!(tensor_nbytes(0, &[10, 3]), Ok(120));
        assert_eq!(tensor_nbytes(8, &[64, 2]), Ok(2 * 2 * 34));
        assert_eq!(tensor_nbytes(12, &[512, 4]), Ok(2 * 4 * 144));
        assert_eq!(tensor_nbytes(8, &[33]), Err(SizeError::RowNotBlockAligned));
        assert_eq!(tensor_nbytes(999, &[1]), Err(SizeError::UnknownType));
        assert_eq!(tensor_nbytes(0, &[u64::MAX, 2]), Err(SizeError::Overflow));
        assert_eq!(tensor_nbytes(0, &[]), Ok(4));
        assert_eq!(element_count(&[u64::MAX, 2]), None);
    }

    #[test]
    fn every_scale_layout_tiles_its_block_exactly() {
        for ty in 0..64u32 {
            let Some(s) = scale_layout(ty) else { continue };
            let (_, bytes) = layout(ty).unwrap();
            let mut covered = vec![0u8; bytes as usize];
            for &o in s.scales {
                covered[o] += 1;
                covered[o + 1] += 1;
            }
            for &(o, n) in s.payload {
                for c in &mut covered[o..o + n] {
                    *c += 1;
                }
            }
            assert!(covered.iter().all(|&c| c == 1), "{}", type_name(ty));
        }
    }

    fn q8(d: u16, qs: [u8; 32]) -> Vec<u8> {
        let mut b = d.to_le_bytes().to_vec();
        b.extend_from_slice(&qs);
        b
    }

    #[test]
    fn q8_0_zero_scale_with_data_is_hidden_and_natural_zero_is_not() {
        let l = scale_layout(8).unwrap();
        let mut blocks = q8(0x3c00, [5; 32]); // normal
        blocks.extend(q8(0, [0; 32])); // natural zero block
        blocks.extend(q8(0, [7; 32])); // +0.0 scale carrying data
        blocks.extend(q8(0x8000, [9; 32])); // -0.0 scale carrying data
        let mut s = ScaleStats::default();
        scan_blocks(&l, 34, &blocks, 1000, &mut s);
        assert_eq!(s.hidden_blocks, 2);
        assert_eq!(s.first_hidden, Some(1000 + 68));
        assert_eq!(s.hidden_bytes, 64);
        assert_eq!(s.negative_zero_blocks, 1);
        assert_eq!(s.first_negative_zero, Some(1000 + 102));
    }

    #[test]
    fn q4_0_reference_zero_block_is_clean_but_data_under_it_is_not() {
        let l = scale_layout(2).unwrap();
        let mut zero = 0x8000u16.to_le_bytes().to_vec();
        zero.extend_from_slice(&[0x88; 16]);
        let mut s = ScaleStats::default();
        scan_blocks(&l, 18, &zero, 0, &mut s);
        assert_eq!(s, ScaleStats::default());
        let mut data = 0u16.to_le_bytes().to_vec();
        data.extend_from_slice(b"MZ\x90\x00PE\x00\x00 hidden!!");
        scan_blocks(&l, 18, &data, 0, &mut s);
        assert_eq!(s.hidden_blocks, 1);
    }

    #[test]
    fn two_scale_types_need_both_scales_zero() {
        let l = scale_layout(3).unwrap(); // Q4_1: d, m, qs
        let mut block = vec![0u8, 0, 0x00, 0x3c];
        block.extend_from_slice(&[0xab; 16]);
        let mut s = ScaleStats::default();
        scan_blocks(&l, 20, &block, 0, &mut s);
        assert_eq!(
            s.hidden_blocks, 0,
            "m is non-zero, so weights are not all zero"
        );
        block[2] = 0;
        block[3] = 0;
        scan_blocks(&l, 20, &block, 0, &mut s);
        assert_eq!(s.hidden_blocks, 1);
    }

    #[test]
    fn k_quant_scale_sits_where_the_block_struct_puts_it() {
        let l = scale_layout(14).unwrap(); // Q6_K: d is the last two bytes
        let mut block = vec![0u8; 210];
        block[3] = 1;
        let mut s = ScaleStats::default();
        scan_blocks(&l, 210, &block, 0, &mut s);
        assert_eq!(s.hidden_blocks, 1);
        block[208] = 0x00;
        block[209] = 0x3c;
        let mut s = ScaleStats::default();
        scan_blocks(&l, 210, &block, 0, &mut s);
        assert_eq!(s.hidden_blocks, 0);
    }
}
