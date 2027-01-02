//! TinyASR packs (Telegram's `models/<pack>.tzf.gz`) rewritten as GGUF when
//! they are pulled, so the store, `show` and the speech worker read one format.

use std::io::Read;

use anyhow::{bail, ensure, Context, Result};

/// The largest pack is 50 MB unpacked; nothing above this is read or written.
const MAX_BYTES: usize = 256 << 20;
const BLOCK: usize = 32;
const TY_F32: u32 = 0;
const TY_Q4_0: u32 = 2;
const TY_Q8_0: u32 = 8;

/// The gzipped pack `gz` as the bytes of a GGUF.
pub fn to_gguf(gz: &[u8]) -> Result<Vec<u8>> {
    convert(&unpack(gz, MAX_BYTES)?).context("read the TinyASR pack")
}

fn unpack(gz: &[u8], max: usize) -> Result<Vec<u8>> {
    let mut raw = Vec::new();
    flate2::read::GzDecoder::new(gz)
        .take(max as u64 + 1)
        .read_to_end(&mut raw)
        .context("unpack the TinyASR pack")?;
    ensure!(raw.len() <= max, "the TinyASR pack is too large");
    Ok(raw)
}

struct Cursor<'a> {
    buf: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.at.checked_add(n).filter(|&e| e <= self.buf.len());
        let out = &self.buf[self.at..end.context("the file ends early")?];
        self.at += n;
        Ok(out)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }

    fn str(&mut self) -> Result<&'a str> {
        let n = u16::from_le_bytes(self.take(2)?.try_into()?);
        Ok(std::str::from_utf8(self.take(n.into())?)?)
    }

    fn align(&mut self) -> Result<()> {
        self.take(self.at.wrapping_neg() % 4).map(|_| ())
    }
}

/// GGUF's pieces, each appended as the pack is read.
#[derive(Default)]
struct Gguf {
    kv: Vec<u8>,
    n_kv: u64,
    infos: Vec<u8>,
    n_tensors: u64,
    data: Vec<u8>,
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend((s.len() as u64).to_le_bytes());
    out.extend(s.as_bytes());
}

impl Gguf {
    fn kv(&mut self, key: &str, ty: u32) -> &mut Vec<u8> {
        self.n_kv += 1;
        put_str(&mut self.kv, key);
        self.kv.extend(ty.to_le_bytes());
        &mut self.kv
    }

    fn string(&mut self, key: &str, value: &str) {
        put_str(self.kv(key, 8), value);
    }

    fn finish(self) -> Vec<u8> {
        let mut out = b"GGUF\x03\0\0\0".to_vec();
        out.extend(self.n_tensors.to_le_bytes());
        out.extend(self.n_kv.to_le_bytes());
        out.extend(self.kv);
        out.extend(self.infos);
        out.resize(out.len().next_multiple_of(32), 0);
        out.extend(self.data);
        out
    }
}

fn convert(raw: &[u8]) -> Result<Vec<u8>> {
    let mut r = Cursor { buf: raw, at: 0 };
    let magic = r.take(4)?;
    let version = match magic {
        [b'T', b'Z', b'F', v @ b'1'..=b'8'] => v - b'0',
        _ => bail!("not a TinyASR pack, or one newer than this llmman"),
    };
    let mut out = Gguf::default();
    out.string("general.architecture", "tinyasr");
    let mut ints = Vec::new();
    for _ in 0..r.u32()? {
        ints.push((r.str()?, r.take(4)?));
    }
    let mut texts = std::collections::BTreeMap::new();
    if version >= 3 {
        for _ in 0..r.u32()? {
            texts.insert(r.str()?, r.str()?);
        }
    }
    // `arch` is both a number and a text; the text says more.
    ints.retain(|(key, _)| !texts.contains_key(key));
    for (key, value) in ints {
        out.kv(&format!("tinyasr.{key}"), 5).extend(value);
    }
    for (key, value) in texts {
        out.string(&format!("tinyasr.{key}"), value);
    }
    for _ in 0..r.u32()? {
        tensor(&mut r, version, &mut out)?;
    }
    let pieces = (0..r.u32()?).map(|_| r.str()).collect::<Result<Vec<_>>>()?;
    let kv = out.kv("tokenizer.ggml.tokens", 9);
    kv.extend(8u32.to_le_bytes());
    kv.extend((pieces.len() as u64).to_le_bytes());
    pieces.iter().for_each(|p| put_str(kv, p));
    if version >= 8 && r.u32()? > 0 {
        bail!(
            "the pack writes punctuation and capitals with a second model inside the file, \
             which llmman cannot run"
        );
    }
    Ok(out.finish())
}

fn tensor(r: &mut Cursor<'_>, version: u8, out: &mut Gguf) -> Result<()> {
    let name = r.str()?;
    let integer = version >= 2 && r.u8()? == 1;
    let mut dims = Vec::new();
    for _ in 0..r.u8()? {
        dims.push(r.u32()? as usize);
    }
    let n = dims.iter().try_fold(1usize, |a, &d| a.checked_mul(d));
    let n = n
        .filter(|n| (1..=MAX_BYTES / 4).contains(n))
        .with_context(|| format!("{name} has an invalid shape"))?;
    let rows = dims.first().copied().unwrap_or(1);
    // A kernel's row is one piece, as its scales see it.
    if dims.len() != 1 {
        dims = vec![rows, n / rows];
    }

    out.data.resize(out.data.len().next_multiple_of(32), 0);
    let offset = out.data.len();
    ensure!(offset + n * 4 <= MAX_BYTES, "the tensors are too large");
    let ty = if integer {
        ints(r, rows, n / rows, &mut out.data).with_context(|| format!("tensor {name}"))?
    } else {
        r.align()?;
        out.data.extend(r.take(n * 4)?);
        TY_F32
    };

    out.n_tensors += 1;
    put_str(&mut out.infos, name);
    out.infos.extend((dims.len() as u32).to_le_bytes());
    for &d in dims.iter().rev() {
        out.infos.extend((d as u64).to_le_bytes());
    }
    out.infos.extend(ty.to_le_bytes());
    out.infos.extend((offset as u64).to_le_bytes());
    Ok(())
}

/// An integer tensor: `rows` rows of codes, one scale for every `group` of them.
/// Rows of whole blocks keep their codes as Q4_0 or Q8_0, whose blocks hold
/// the same numbers; only a scale stored as f32 is rounded, to f16. Other
/// tensors (small kernels and projections) become F32.
fn ints(r: &mut Cursor<'_>, rows: usize, cols: usize, out: &mut Vec<u8>) -> Result<u32> {
    let (bits, group, half) = (r.u8()?, r.u32()? as usize, r.u8()? == 1);
    ensure!(group > 0 && matches!(bits, 4 | 8), "unknown integer format");
    r.align()?;
    let stride = cols.div_ceil(group).checked_mul(group);
    let stride = stride.context("the group is too large")?;
    let total = rows.checked_mul(stride).context("the group is too large")?;
    let codes: Vec<i8> = if bits == 8 {
        r.take(total)?.iter().map(|&b| b as i8).collect()
    } else {
        let nibbles = r.take(total.div_ceil(2))?.iter();
        nibbles
            .flat_map(|b| [(b & 15) as i8 - 8, (b >> 4) as i8 - 8])
            .collect()
    };
    r.align()?;
    let scales: Vec<f32> = if half {
        let raw = r.take(total / group * 2)?.as_chunks().0;
        raw.iter()
            .map(|b| f16_to_f32(u16::from_le_bytes(*b)))
            .collect()
    } else {
        let raw = r.take(total / group * 4)?.as_chunks().0;
        raw.iter().map(|b| f32::from_le_bytes(*b)).collect()
    };
    ensure!(scales.iter().all(|s| s.abs() < 65504.), "invalid scale");

    let blocks = [cols, group].iter().all(|n| n.is_multiple_of(BLOCK));
    for row in 0..rows {
        let row = row * stride;
        if !blocks {
            let values = (row..row + cols).map(|i| codes[i] as f32 * scales[i / group]);
            out.extend(values.flat_map(f32::to_le_bytes));
            continue;
        }
        for at in (row..row + cols).step_by(BLOCK) {
            out.extend(f32_to_f16(scales[at / group]).to_le_bytes());
            let block = &codes[at..at + BLOCK];
            if bits == 8 {
                out.extend(block.iter().map(|&c| c as u8));
            } else {
                let (low, high) = block.split_at(BLOCK / 2);
                let pairs = low.iter().zip(high);
                out.extend(pairs.map(|(&l, &h)| (l + 8) as u8 | ((h + 8) as u8) << 4));
            }
        }
    }
    Ok(match (blocks, bits) {
        (false, _) => TY_F32,
        (true, 8) => TY_Q8_0,
        (true, _) => TY_Q4_0,
    })
}

fn f16_to_f32(h: u16) -> f32 {
    let (exponent, mantissa) = ((h >> 10 & 31) as i32, (h & 1023) as f32);
    let value = match exponent {
        0 => mantissa * 2f32.powi(-24),
        e => (1024. + mantissa) * 2f32.powi(e - 25),
    };
    value.copysign(if h >> 15 == 1 { -1. } else { 1. })
}

/// The nearest f16 to `v`, which lies inside f16's range.
fn f32_to_f16(v: f32) -> u16 {
    let bits = v.abs().to_bits();
    let half = if v.abs() < 2f32.powi(-14) {
        (v.abs() * 2f32.powi(24)).round_ties_even() as u32
    } else {
        // Rebias the exponent, then round the 13 bits dropped to even.
        (bits - (112 << 23) + 0xfff + (bits >> 13 & 1)) >> 13
    };
    half as u16 | (v.is_sign_negative() as u16) << 15
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{gguf, mediagen::weights};
    use std::io::Write;

    fn text(out: &mut Vec<u8>, s: &str) {
        out.extend((s.len() as u16).to_le_bytes());
        out.extend(s.as_bytes());
    }

    fn align(out: &mut Vec<u8>) {
        out.resize(out.len().next_multiple_of(4), 0);
    }

    /// An integer tensor whose codes count up, and its values.
    fn integers(
        out: &mut Vec<u8>,
        name: &str,
        dims: &[u32],
        bits: u8,
        group: usize,
        half: bool,
    ) -> Vec<f32> {
        text(out, name);
        out.extend([1, dims.len() as u8]);
        out.extend(dims.iter().flat_map(|d| d.to_le_bytes()));
        out.push(bits);
        out.extend((group as u32).to_le_bytes());
        out.push(half.into());
        align(out);
        let (rows, cols) = (dims[0] as usize, dims[1..].iter().product::<u32>() as usize);
        let stride = cols.next_multiple_of(group);
        let codes: Vec<i8> = (0..rows * stride)
            .map(|i| match bits {
                4 => (i * 7 % 16) as i8 - 8,
                _ => (i * 7) as u8 as i8,
            })
            .collect();
        match bits {
            4 => out.extend(
                codes
                    .chunks(2)
                    .map(|c| (c[0] + 8) as u8 | ((c.get(1).unwrap_or(&-8) + 8) as u8) << 4),
            ),
            _ => out.extend(codes.iter().map(|&c| c as u8)),
        }
        align(out);
        // Exact in f16, also where the pack stores an f32.
        let scales: Vec<f32> = (0..rows * stride / group)
            .map(|i| (i % 9 + 1) as f32 / 512.)
            .collect();
        for &s in &scales {
            match half {
                true => out.extend(f32_to_f16(s).to_le_bytes()),
                false => out.extend(s.to_le_bytes()),
            }
        }
        let at =
            |r: usize, c: usize| codes[r * stride + c] as f32 * scales[(r * stride + c) / group];
        (0..rows)
            .flat_map(|r| (0..cols).map(move |c| (r, c)))
            .map(|(r, c)| at(r, c))
            .collect()
    }

    /// A tensor's name, its type in the GGUF and its values.
    type Want = (&'static str, u32, Vec<f32>);

    fn pack(version: u8, pnc: u32) -> (Vec<u8>, Vec<Want>) {
        let mut out = vec![b'T', b'Z', b'F', b'0' + version];
        out.extend(2u32.to_le_bytes());
        for (key, value) in [("context", 2u32), ("arch", 1)] {
            text(&mut out, key);
            out.extend(value.to_le_bytes());
        }
        out.extend(2u32.to_le_bytes());
        for s in ["lang.0", "en", "arch", "zapformer"] {
            text(&mut out, s);
        }
        out.extend(6u32.to_le_bytes());
        let mut want = vec![
            (
                "int4",
                TY_Q4_0,
                integers(&mut out, "int4", &[3, 64], 4, 64, true),
            ),
            (
                "int8",
                TY_Q8_0,
                integers(&mut out, "int8", &[2, 96], 8, 32, false),
            ),
            (
                "kernel",
                TY_Q8_0,
                integers(&mut out, "kernel", &[2, 32, 3, 3], 8, 288, true),
            ),
            (
                "padded",
                TY_F32,
                integers(&mut out, "padded", &[3, 33], 4, 32, true),
            ),
            (
                "small",
                TY_F32,
                integers(&mut out, "small", &[5, 1, 7], 8, 7, false),
            ),
        ];
        text(&mut out, "float");
        out.extend([0, 1]);
        out.extend(5u32.to_le_bytes());
        align(&mut out);
        let floats = vec![0.5f32, -1., 2., 3e-9, 1e9];
        out.extend(floats.iter().flat_map(|f| f.to_le_bytes()));
        want.push(("float", TY_F32, floats));
        out.extend(3u32.to_le_bytes());
        for piece in ["<blk>", "▁a", ""] {
            text(&mut out, piece);
        }
        if version >= 8 {
            out.extend(pnc.to_le_bytes());
            out.resize(out.len() + pnc as usize, 1);
        }
        (out, want)
    }

    fn values(ty: u32, raw: &[u8], n: usize) -> Vec<f32> {
        let scale = |b: &[u8]| f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        match ty {
            TY_F32 => raw.as_chunks().0[..n]
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect(),
            // ggml's `dequantize_row_q4_0` and `dequantize_row_q8_0`.
            TY_Q4_0 => raw[..n / 32 * 18]
                .chunks(18)
                .flat_map(|b| {
                    (0..32).map(|i| ((b[2 + i % 16] >> (i / 16 * 4) & 15) as f32 - 8.) * scale(b))
                })
                .collect(),
            _ => raw[..n / 32 * 34]
                .chunks(34)
                .flat_map(|b| b[2..].iter().map(|&c| c as i8 as f32 * scale(b)))
                .collect(),
        }
    }

    #[test]
    fn a_pack_keeps_every_value() {
        for version in [7, 8] {
            let (raw, want) = pack(version, 0);
            let file = tempfile::NamedTempFile::new().unwrap();
            let gguf = convert(&raw).unwrap();
            std::fs::write(file.path(), &gguf).unwrap();

            let info = gguf::read_info_full(file.path()).unwrap();
            assert_eq!(info.str("general.architecture"), Some("tinyasr"));
            assert_eq!(info.str("tinyasr.arch"), Some("zapformer"));
            assert_eq!(info.str("tinyasr.lang.0"), Some("en"));
            assert!(info.metadata.contains_key("tinyasr.context"));
            assert!(
                matches!(&info.metadata["tokenizer.ggml.tokens"], gguf::Value::Array(a) if a.len() == 3)
            );

            let index = weights::read_index(file.path()).unwrap();
            assert_eq!(index.tensors.len(), want.len());
            for (tensor, (name, ty, want)) in index.tensors.iter().zip(want) {
                assert_eq!((tensor.name.as_str(), tensor.ty), (name, ty));
                let got = values(ty, &gguf[tensor.offset as usize..], want.len());
                assert_eq!(got, want, "{name}");
            }
        }
    }

    #[test]
    fn halves_round_to_even() {
        for bits in (0..0x7c00).chain(0x8000..0xfc00) {
            assert_eq!(f32_to_f16(f16_to_f32(bits)), bits);
        }
        for (v, bits) in [
            (1. + 2f32.powi(-11), 0x3c00),
            (1. + 3. * 2f32.powi(-11), 0x3c02),
        ] {
            assert_eq!(f32_to_f16(v), bits);
        }
    }

    #[test]
    fn a_pack_with_a_second_model_is_refused() {
        let error = convert(&pack(8, 40).0).unwrap_err().to_string();
        assert!(error.contains("punctuation"), "{error}");
        assert!(convert(b"TZF9\0\0\0\0").is_err());
    }

    #[test]
    fn a_broken_pack_is_an_error() {
        let (raw, _) = pack(8, 0);
        for end in 0..raw.len() {
            assert!(convert(&raw[..end]).is_err(), "cut at {end}");
        }
        // Whatever the byte says, no panic.
        for at in 0..raw.len() {
            for byte in [0, 1, 0x7f, 0x80, 0xff] {
                let mut raw = raw.clone();
                raw[at] = byte;
                let _ = convert(&raw);
            }
        }
    }

    #[test]
    fn unpacking_stops_at_the_limit() {
        let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        gz.write_all(&[0; 5000]).unwrap();
        let gz = gz.finish().unwrap();
        assert_eq!(unpack(&gz, 5000).unwrap().len(), 5000);
        assert!(unpack(&gz, 4999).is_err());
        assert!(unpack(&gz[..gz.len() - 9], 5000).is_err());
        assert!(unpack(b"not gzip", 5000).is_err());
    }
}
