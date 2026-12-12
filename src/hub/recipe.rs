//! A recipe: the ordered chunk ids and lengths that make up one blob, in a
//! compact binary form used both in the sidecar and on the hub protocol wire.

use super::chunker::{ChunkId, ChunkRef, Format, Params};

const MAGIC: &[u8; 4] = b"LMR1";
const HEADER: usize = 4 + 12 + 4 + 8 + 8;
const ENTRY: usize = 36;
const TRAILER: usize = 32;

/// The most chunks a recipe may carry: 2^24 chunks of the smallest allowed
/// size is far beyond any blob, and bounds what a hostile body can make the
/// server allocate.
pub const MAX_CHUNKS: u64 = 1 << 24;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Recipe {
    pub size: u64,
    pub params: Params,
    pub format: Format,
    pub chunks: Vec<(ChunkId, u32)>,
}

fn format_code(f: Format) -> u8 {
    match f {
        Format::Plain => 0,
        Format::Safetensors => 1,
        Format::Gguf => 2,
    }
}

fn format_from(code: u8) -> Option<Format> {
    Some(match code {
        0 => Format::Plain,
        1 => Format::Safetensors,
        2 => Format::Gguf,
        _ => return None,
    })
}

impl Recipe {
    pub fn from_chunks(size: u64, params: Params, format: Format, chunks: &[ChunkRef]) -> Recipe {
        Recipe {
            size,
            params,
            format,
            chunks: chunks.iter().map(|c| (c.id, c.len)).collect(),
        }
    }

    /// The chunks with their offsets.
    pub fn refs(&self) -> Vec<ChunkRef> {
        let mut at = 0u64;
        self.chunks
            .iter()
            .map(|(id, len)| {
                let r = ChunkRef {
                    id: *id,
                    offset: at,
                    len: *len,
                };
                at += u64::from(*len);
                r
            })
            .collect()
    }

    /// Whether the lengths add up to the size.
    pub fn is_consistent(&self) -> bool {
        self.chunks.iter().map(|(_, l)| u64::from(*l)).sum::<u64>() == self.size
            && self.chunks.iter().all(|(_, l)| *l > 0)
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(HEADER + self.chunks.len() * ENTRY + TRAILER);
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&self.params.min.to_le_bytes());
        out.extend_from_slice(&self.params.avg.to_le_bytes());
        out.extend_from_slice(&self.params.max.to_le_bytes());
        out.push(format_code(self.format));
        out.extend_from_slice(&[0u8; 3]);
        out.extend_from_slice(&self.size.to_le_bytes());
        out.extend_from_slice(&(self.chunks.len() as u64).to_le_bytes());
        for (id, len) in &self.chunks {
            out.extend_from_slice(&id.0);
            out.extend_from_slice(&len.to_le_bytes());
        }
        let sum = blake3::hash(&out);
        out.extend_from_slice(sum.as_bytes());
        out
    }

    pub fn decode(bytes: &[u8]) -> Result<Recipe, String> {
        if bytes.len() < HEADER + TRAILER || &bytes[..4] != MAGIC {
            return Err("not a recipe".into());
        }
        let (body, trailer) = bytes.split_at(bytes.len() - TRAILER);
        if blake3::hash(body).as_bytes() != trailer {
            return Err("recipe checksum mismatch".into());
        }
        let u32_at = |at: usize| u32::from_le_bytes(body[at..at + 4].try_into().unwrap());
        let u64_at = |at: usize| u64::from_le_bytes(body[at..at + 8].try_into().unwrap());
        let params = Params {
            min: u32_at(4),
            avg: u32_at(8),
            max: u32_at(12),
        };
        let format = format_from(body[16]).ok_or("unknown format code")?;
        let size = u64_at(20);
        let n = u64_at(28);
        if n > MAX_CHUNKS || body.len() != HEADER + n as usize * ENTRY {
            return Err("recipe length does not match its chunk count".into());
        }
        let mut chunks = Vec::with_capacity(n as usize);
        for i in 0..n as usize {
            let at = HEADER + i * ENTRY;
            chunks.push((
                ChunkId(body[at..at + 32].try_into().unwrap()),
                u32_at(at + 32),
            ));
        }
        let recipe = Recipe {
            size,
            params,
            format,
            chunks,
        };
        if !recipe.is_consistent() {
            return Err("recipe chunk lengths do not add up to its size".into());
        }
        Ok(recipe)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Recipe {
        Recipe {
            size: 30,
            params: Params::DEFAULT,
            format: Format::Gguf,
            chunks: vec![(ChunkId::of(b"a"), 10), (ChunkId::of(b"b"), 20)],
        }
    }

    #[test]
    fn round_trips() {
        let r = sample();
        assert_eq!(Recipe::decode(&r.encode()).unwrap(), r);
        let refs = r.refs();
        assert_eq!(refs[1].offset, 10);
    }

    #[test]
    fn corruption_and_lies_are_rejected() {
        let mut bytes = sample().encode();
        bytes[40] ^= 1;
        assert!(Recipe::decode(&bytes).is_err());
        let mut r = sample();
        r.size = 31;
        assert!(Recipe::decode(&r.encode()).is_err());
        assert!(Recipe::decode(b"nope").is_err());
        let mut huge = sample().encode();
        huge.truncate(huge.len() - TRAILER - 1);
        assert!(Recipe::decode(&huge).is_err());
    }
}
