//! ggml tensor types beyond [`crate::gguf`]: names of the newest ids, a tensor's
//! byte size, and the block layouts where a zero fp16 scale zeroes every weight.

/// `(elements per block, bytes per block)`.
pub(crate) use crate::gguf::ggml_type_layout as layout;
use crate::gguf::ggml_type_name;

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

#[derive(Debug, PartialEq, Eq)]
pub enum SizeError {
    UnknownType,
    /// Row length is not a multiple of the block size.
    RowNotBlockAligned,
    Overflow,
}

/// Bytes of a contiguous tensor of `dims` (innermost first), as `ggml_nbytes`;
/// no dimensions is a scalar.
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

pub fn element_count(dims: &[u64]) -> Option<u64> {
    dims.iter().try_fold(1u64, |acc, d| acc.checked_mul(*d))
}

/// Where the fp16 scale(s) sit in a block and which byte runs carry the weights.
pub struct ScaleLayout {
    /// Byte offsets of the fp16 scales that must all be zero.
    pub scales: &'static [usize],
    /// `(offset, length, fill)` runs of weight data and the byte the reference
    /// quantizer writes there for an all-zero block; with the scales they tile the block.
    pub payload: &'static [(usize, usize, u8)],
    /// The reference quantizer writes `-0.0` as the scale of an all-zero block.
    pub honest_negative_zero: bool,
    /// The first run is int8 quants scaled by `127 / amax`, so tiny honest
    /// weights leave a zero fp16 scale beside quants peaking at exactly 127.
    pub fp16_underflow: bool,
}

/// Layouts and reference zero-block fills from `ggml-quants.c`: Q4_0 to Q8_1 and
/// Q2_K to Q6_K. IQ, TQ, MXFP4, NVFP4 and Q1_0 leave no fixed zero-block pattern.
pub fn scale_layout(ty: u32) -> Option<ScaleLayout> {
    let l = |scales, payload, honest_negative_zero| ScaleLayout {
        scales,
        payload,
        honest_negative_zero,
        fp16_underflow: ty == 8,
    };
    Some(match ty {
        2 => l(&[0], &[(2, 16, 0x88)], true),
        3 => l(&[0, 2], &[(4, 16, 0)], false),
        6 => l(&[0], &[(2, 4, 0xff), (6, 16, 0)], true),
        7 => l(&[0, 2], &[(4, 4, 0), (8, 16, 0)], false),
        8 => l(&[0], &[(2, 32, 0)], false),
        9 => l(&[0], &[(2, 2, 0), (4, 32, 0)], false),
        10 => l(&[80, 82], &[(0, 16, 0), (16, 64, 0)], false),
        11 => l(&[108], &[(0, 32, 0), (32, 64, 0), (96, 12, 0)], false),
        12 => l(&[0, 2], &[(4, 12, 0), (16, 128, 0)], false),
        13 => l(&[0, 2], &[(4, 12, 0), (16, 32, 0), (48, 128, 0)], false),
        14 => l(&[208], &[(0, 128, 0), (128, 64, 0), (192, 16, 0)], false),
        _ => return None,
    })
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ScaleStats {
    /// Zero-scale blocks whose weights are not the type's reference fill.
    pub hidden_blocks: u64,
    pub first_hidden: Option<u64>,
    pub hidden_bytes: u64,
    /// Zero-scale Q8_0 blocks that can be fp16 underflow (quants peak at 127).
    pub underflow_blocks: u64,
    pub first_underflow: Option<u64>,
    /// Blocks with a `-0.0` scale the quantizer does not explain.
    pub negative_zero_blocks: u64,
    pub first_negative_zero: Option<u64>,
}

impl ScaleStats {
    pub fn add(&mut self, o: &ScaleStats) {
        self.hidden_blocks += o.hidden_blocks;
        self.hidden_bytes += o.hidden_bytes;
        self.underflow_blocks += o.underflow_blocks;
        self.negative_zero_blocks += o.negative_zero_blocks;
        self.first_hidden = self.first_hidden.or(o.first_hidden);
        self.first_underflow = self.first_underflow.or(o.first_underflow);
        self.first_negative_zero = self.first_negative_zero.or(o.first_negative_zero);
    }
}

pub fn scan_blocks(
    layout: &ScaleLayout,
    block_bytes: usize,
    blocks: &[u8],
    base: u64,
    stats: &mut ScaleStats,
) {
    // Hot loop: the payload is only read for blocks with a zero scale.
    let fp16 = |block: &[u8], o: usize| u16::from_le_bytes([block[o], block[o + 1]]);
    for (i, block) in blocks.chunks_exact(block_bytes).enumerate() {
        let a = fp16(block, layout.scales[0]);
        let b = layout.scales.get(1).map_or(0, |&o| fp16(block, o));
        if (a | b) & 0x7fff != 0 {
            continue;
        }
        let at = base + (i * block_bytes) as u64;
        let natural = layout
            .payload
            .iter()
            .all(|&(o, n, fill)| block[o..o + n].iter().all(|&x| x == fill));
        if !natural {
            let (o, n, _) = layout.payload[0];
            let peak = block[o..o + n]
                .iter()
                .map(|&q| (q as i8 as i16).abs())
                .max();
            if layout.fp16_underflow && a == 0 && peak == Some(127) {
                stats.underflow_blocks += 1;
                stats.first_underflow.get_or_insert(at);
            } else {
                stats.hidden_blocks += 1;
                stats.first_hidden.get_or_insert(at);
                stats.hidden_bytes += layout
                    .payload
                    .iter()
                    .map(|&(_, n, _)| n as u64)
                    .sum::<u64>();
            }
        }
        if (a == 0x8000 || b == 0x8000) && !(layout.honest_negative_zero && natural) {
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
            for &(o, n, _) in s.payload {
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

    #[test]
    fn q8_0_zero_scale_with_quants_peaking_at_127_is_underflow_not_hidden() {
        let l = scale_layout(8).unwrap();
        let mut qs = [3u8; 32];
        qs[5] = 127;
        qs[6] = (-127i8) as u8;
        let mut bad = qs;
        bad[7] = 0x80;
        let mut blocks = q8(0, qs);
        blocks.extend(q8(0, bad));
        blocks.extend(q8(0x8000, qs));
        let mut s = ScaleStats::default();
        scan_blocks(&l, 34, &blocks, 0, &mut s);
        assert_eq!((s.underflow_blocks, s.first_underflow), (1, Some(0)));
        assert_eq!((s.hidden_blocks, s.first_hidden), (2, Some(34)));
        assert_eq!(s.hidden_bytes, 64);
    }

    #[test]
    fn only_the_types_own_reference_fill_is_a_natural_zero_block() {
        let block = |scale: u16, runs: &[(usize, u8)]| {
            let mut b = scale.to_le_bytes().to_vec();
            for &(n, fill) in runs {
                b.extend(std::iter::repeat_n(fill, n));
            }
            b
        };
        let hidden = |ty: u32, bytes: Vec<u8>| {
            let mut s = ScaleStats::default();
            let l = scale_layout(ty).unwrap();
            scan_blocks(&l, bytes.len(), &bytes, 0, &mut s);
            s.hidden_blocks
        };
        assert_eq!(hidden(2, block(0x8000, &[(16, 0x88)])), 0);
        assert_eq!(hidden(2, block(0x8000, &[(16, 0x00)])), 1);
        assert_eq!(hidden(2, block(0x8000, &[(16, 0xff)])), 1);
        assert_eq!(hidden(6, block(0x8000, &[(4, 0xff), (16, 0x00)])), 0);
        assert_eq!(hidden(6, block(0x8000, &[(4, 0x00), (16, 0x88)])), 1);
        assert_eq!(hidden(6, block(0x8000, &[(4, 0xff), (16, 0x88)])), 1);
        assert_eq!(hidden(8, block(0, &[(32, 0xff)])), 1);
        assert_eq!(hidden(8, block(0, &[(32, 0x88)])), 1);
    }
}
