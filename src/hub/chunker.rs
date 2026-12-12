//! Content-defined chunking: FastCDC-style gear hash with two masks around the average size. For
//! safetensors and GGUF the file is first cut into segments at the header end and at every large
//! tensor, and the chunk grid restarts at each segment, so editing a few tensors leaves the chunks
//! of the others identical. A chunk id is the blake3 of its bytes.

use std::fs::File;
use std::io;
use std::sync::{mpsc, Arc, LazyLock, Mutex};

use serde::{Deserialize, Serialize};

/// Names the chunker in the hub protocol; two sides chunk alike only when
/// this and [`Params`] are equal.
pub const CHUNKER_ID: &str = "fastcdc-gear-n2/blake3";

/// Size of one read buffer handed to a hashing worker.
pub const READ_BLOCK: usize = 8 << 20;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Params {
    pub min: u32,
    pub avg: u32,
    pub max: u32,
}

impl Default for Params {
    fn default() -> Self {
        Params::DEFAULT
    }
}

impl Params {
    /// Chosen by the measurements in docs/hub.md ("Chunk size").
    pub const DEFAULT: Params = Params {
        min: 16 << 10,
        avg: 64 << 10,
        max: 256 << 10,
    };

    pub fn validate(&self) -> Result<(), String> {
        if !self.avg.is_power_of_two() || self.avg < 1024 {
            return Err(format!(
                "average chunk size {} is not a power of two >= 1024",
                self.avg
            ));
        }
        if !(self.min >= 64 && self.min < self.avg && self.avg < self.max) {
            return Err(format!(
                "chunk sizes must satisfy 64 <= min < avg < max, got {}/{}/{}",
                self.min, self.avg, self.max
            ));
        }
        if self.max as usize > READ_BLOCK / 2 {
            return Err(format!("maximum chunk size {} is over 4 MiB", self.max));
        }
        Ok(())
    }
}

static GEAR: LazyLock<[u64; 256]> = LazyLock::new(|| {
    // splitmix64 from a fixed seed: the table is part of the chunker's identity.
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut table = [0u64; 256];
    for slot in &mut table {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        *slot = z ^ (z >> 31);
    }
    table
});

/// A chunker with its masks precomputed.
#[derive(Debug, Clone, Copy)]
pub struct Cdc {
    params: Params,
    mask_small: u64,
    mask_large: u64,
}

fn high_mask(bits: u32) -> u64 {
    if bits == 0 {
        0
    } else {
        !0u64 << (64 - bits.min(64))
    }
}

impl Cdc {
    pub fn new(params: Params) -> Self {
        let bits = params.avg.trailing_zeros();
        Cdc {
            params,
            mask_small: high_mask(bits + 2),
            mask_large: high_mask(bits.saturating_sub(2)),
        }
    }

    pub fn params(&self) -> Params {
        self.params
    }

    /// Length of the first chunk of `data`. `data` is the rest of the
    /// segment, so a short slice that is not at the end of the segment must
    /// be at least `max` long (callers guarantee it); the whole slice is
    /// returned when it is not longer than `min`.
    pub fn cut(&self, data: &[u8]) -> usize {
        let min = self.params.min as usize;
        let n = data.len().min(self.params.max as usize);
        if n <= min {
            return n;
        }
        let avg = (self.params.avg as usize).min(n);
        let gear = &*GEAR;
        let mut fp: u64 = 0;
        let mut i = min;
        while i < avg {
            fp = (fp << 1).wrapping_add(gear[data[i] as usize]);
            i += 1;
            if fp & self.mask_small == 0 {
                return i;
            }
        }
        while i < n {
            fp = (fp << 1).wrapping_add(gear[data[i] as usize]);
            i += 1;
            if fp & self.mask_large == 0 {
                return i;
            }
        }
        n
    }

    /// The chunk lengths of one in-memory segment.
    pub fn split(&self, mut data: &[u8]) -> Vec<usize> {
        let mut out = Vec::new();
        while !data.is_empty() {
            let n = self.cut(data);
            out.push(n);
            data = &data[n..];
        }
        out
    }
}

/// A chunk of a file: where it is, how long and its id.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ChunkRef {
    pub id: ChunkId,
    pub offset: u64,
    pub len: u32,
}

/// A blake3 digest.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ChunkId(pub [u8; 32]);

impl ChunkId {
    pub fn of(data: &[u8]) -> ChunkId {
        ChunkId(*blake3::hash(data).as_bytes())
    }

    pub fn to_hex(&self) -> String {
        hex::encode(self.0)
    }

    pub fn from_hex(s: &str) -> Option<ChunkId> {
        let bytes = hex::decode(s).ok()?;
        Some(ChunkId(bytes.try_into().ok()?))
    }
}

impl std::fmt::Debug for ChunkId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ChunkId({})", &self.to_hex()[..12])
    }
}

impl Serialize for ChunkId {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&self.to_hex())
    }
}

impl<'de> Deserialize<'de> for ChunkId {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let s = String::deserialize(d)?;
        ChunkId::from_hex(&s)
            .ok_or_else(|| serde::de::Error::custom("chunk id is not 64 hex digits"))
    }
}

/// A byte range chunked on its own grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Segment {
    pub start: u64,
    pub end: u64,
}

/// What a file's layout lets the chunker align on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    Safetensors,
    Gguf,
    Plain,
}

/// Tensors smaller than this do not get a boundary of their own: they would
/// become chunks far under the minimum size.
fn small_tensor(params: &Params) -> u64 {
    u64::from(params.min)
}

const MAX_SAFETENSORS_HEADER: u64 = 100 << 20;
const MAX_GGUF_HEADER: u64 = 256 << 20;

fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    #[cfg(unix)]
    {
        std::os::unix::fs::FileExt::read_exact_at(file, buf, offset)
    }
    #[cfg(not(unix))]
    {
        use std::io::{Read, Seek, SeekFrom};
        let mut f = file.try_clone()?;
        f.seek(SeekFrom::Start(offset))?;
        f.read_exact(buf)
    }
}

/// Reads up to `buf.len()` bytes at `offset`, retrying short reads.
pub(crate) fn read_full_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    let mut done = 0;
    while done < buf.len() {
        #[cfg(unix)]
        let n = std::os::unix::fs::FileExt::read_at(file, &mut buf[done..], offset + done as u64)?;
        #[cfg(not(unix))]
        let n = {
            use std::io::{Read, Seek, SeekFrom};
            let mut f = file.try_clone()?;
            f.seek(SeekFrom::Start(offset + done as u64))?;
            f.read(&mut buf[done..])?
        };
        if n == 0 {
            break;
        }
        done += n;
    }
    Ok(done)
}

/// The tensor byte ranges of a safetensors file as `(format, [(start, end)])`,
/// the header being `[0, header_end)`. `None` if the file is not valid enough
/// to trust: the caller then chunks it as plain bytes.
fn safetensors_layout(file: &File, size: u64) -> Option<(u64, Vec<(u64, u64)>)> {
    if size < 8 {
        return None;
    }
    let mut len = [0u8; 8];
    read_exact_at(file, &mut len, 0).ok()?;
    let n = u64::from_le_bytes(len);
    if n == 0 || n > MAX_SAFETENSORS_HEADER || 8 + n > size {
        return None;
    }
    let mut header = vec![0u8; n as usize];
    read_exact_at(file, &mut header, 8).ok()?;
    let value: serde_json::Value = serde_json::from_slice(&header).ok()?;
    let object = value.as_object()?;
    let data_start = 8 + n;
    let mut ranges = Vec::new();
    for (name, entry) in object {
        if name == "__metadata__" {
            continue;
        }
        let offsets = entry.get("data_offsets")?.as_array()?;
        let begin = offsets.first()?.as_u64()?;
        let end = offsets.get(1)?.as_u64()?;
        if begin > end || data_start.checked_add(end)? > size {
            return None;
        }
        ranges.push((data_start + begin, data_start + end));
    }
    ranges.sort_unstable();
    Some((data_start, ranges))
}

struct GgufReader<'a> {
    file: &'a File,
    pos: u64,
    limit: u64,
    buf: Vec<u8>,
    buf_start: u64,
}

impl<'a> GgufReader<'a> {
    fn new(file: &'a File, limit: u64) -> Self {
        GgufReader {
            file,
            pos: 0,
            limit,
            buf: Vec::new(),
            buf_start: 0,
        }
    }

    fn take(&mut self, n: usize) -> Option<&[u8]> {
        let end = self.pos.checked_add(n as u64)?;
        if end > self.limit {
            return None;
        }
        let have = self.pos >= self.buf_start && end <= self.buf_start + self.buf.len() as u64;
        if !have {
            let want = (n.max(1 << 16)).min((self.limit - self.pos) as usize);
            self.buf.resize(want, 0);
            read_exact_at(self.file, &mut self.buf, self.pos).ok()?;
            self.buf_start = self.pos;
        }
        let at = (self.pos - self.buf_start) as usize;
        self.pos = end;
        Some(&self.buf[at..at + n])
    }

    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }

    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }

    fn string(&mut self) -> Option<String> {
        let n = self.u64()?;
        if n > 1 << 26 {
            return None;
        }
        Some(String::from_utf8_lossy(self.take(n as usize)?).into_owned())
    }

    fn skip(&mut self, n: u64) -> Option<()> {
        let end = self.pos.checked_add(n)?;
        if end > self.limit {
            return None;
        }
        self.pos = end;
        Some(())
    }

    fn scalar_size(ty: u32) -> Option<u64> {
        Some(match ty {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4..=6 => 4,
            10..=12 => 8,
            _ => return None,
        })
    }

    /// Skips one value of GGUF type `ty`; returns it when it is an integer.
    fn value(&mut self, ty: u32, depth: u32) -> Option<Option<u64>> {
        if depth > 4 {
            return None;
        }
        match ty {
            8 => {
                let n = self.u64()?;
                self.skip(n)?;
                Some(None)
            }
            9 => {
                let elem = self.u32()?;
                let count = self.u64()?;
                if let Some(size) = Self::scalar_size(elem) {
                    self.skip(size.checked_mul(count)?)?;
                } else {
                    if count > 1 << 28 {
                        return None;
                    }
                    for _ in 0..count {
                        self.value(elem, depth + 1)?;
                    }
                }
                Some(None)
            }
            _ => {
                let size = Self::scalar_size(ty)?;
                let raw = self.take(size as usize)?;
                let mut le = [0u8; 8];
                le[..raw.len()].copy_from_slice(raw);
                Some(
                    matches!(ty, 0 | 2 | 4 | 10 | 5 | 1 | 3 | 6 | 11 | 12)
                        .then(|| u64::from_le_bytes(le)),
                )
            }
        }
    }
}

/// The tensor byte ranges of a GGUF file: `(data_start, [(start, end)])`.
fn gguf_layout(file: &File, size: u64) -> Option<(u64, Vec<(u64, u64)>)> {
    let mut r = GgufReader::new(file, size.min(MAX_GGUF_HEADER));
    if r.take(4)? != b"GGUF" {
        return None;
    }
    let version = r.u32()?;
    if !(2..=3).contains(&version) {
        return None;
    }
    let tensors = r.u64()?;
    let kvs = r.u64()?;
    if tensors > 1 << 24 || kvs > 1 << 24 {
        return None;
    }
    let mut alignment = 32u64;
    for _ in 0..kvs {
        let key = r.string()?;
        let ty = r.u32()?;
        let value = r.value(ty, 0)?;
        if key == "general.alignment" {
            alignment = value.filter(|a| a.is_power_of_two() && *a <= 1 << 20)?;
        }
    }
    let mut offsets = Vec::with_capacity(tensors as usize);
    for _ in 0..tensors {
        r.string()?;
        let dims = r.u32()?;
        if dims > 8 {
            return None;
        }
        r.skip(8 * u64::from(dims))?;
        r.u32()?;
        offsets.push(r.u64()?);
    }
    let data_start = r.pos.div_ceil(alignment) * alignment;
    if data_start > size {
        return None;
    }
    offsets.sort_unstable();
    let mut ranges = Vec::with_capacity(offsets.len());
    for (i, off) in offsets.iter().enumerate() {
        let start = data_start.checked_add(*off)?;
        let end = match offsets.get(i + 1) {
            Some(next) => data_start.checked_add(*next)?,
            None => size,
        };
        if start > end || end > size {
            return None;
        }
        ranges.push((start, end));
    }
    Some((data_start, ranges))
}

/// Detects the file's format by content, not by name.
pub fn detect(file: &File, size: u64) -> Format {
    let mut head = [0u8; 4];
    if size >= 4 && read_exact_at(file, &mut head, 0).is_ok() && &head == b"GGUF" {
        return Format::Gguf;
    }
    if safetensors_layout(file, size).is_some() {
        return Format::Safetensors;
    }
    Format::Plain
}

/// The segments of a file: one for plain bytes, header plus tensor runs for
/// safetensors and GGUF. Segments tile `[0, size)` exactly.
pub fn plan(file: &File, size: u64, params: &Params) -> (Format, Vec<Segment>) {
    if size == 0 {
        return (Format::Plain, Vec::new());
    }
    let mut head = [0u8; 4];
    let layout = if size >= 4 && read_exact_at(file, &mut head, 0).is_ok() && &head == b"GGUF" {
        gguf_layout(file, size).map(|l| (Format::Gguf, l))
    } else {
        safetensors_layout(file, size).map(|l| (Format::Safetensors, l))
    };
    let Some((format, (data_start, ranges))) = layout else {
        return (
            Format::Plain,
            vec![Segment {
                start: 0,
                end: size,
            }],
        );
    };
    let small = small_tensor(params);
    let mut cuts = vec![0, data_start.min(size)];
    for (start, end) in ranges {
        if end - start >= small {
            cuts.push(start);
            cuts.push(end);
        }
    }
    cuts.push(size);
    cuts.sort_unstable();
    cuts.dedup();
    let segments = cuts
        .windows(2)
        .map(|w| Segment {
            start: w[0],
            end: w[1],
        })
        .collect();
    (format, segments)
}

struct Job {
    buf: Arc<Vec<u8>>,
    base: u64,
    chunks: Vec<(u32, u32)>,
}

/// Chunks `file` along `segments` and hashes the chunks on `threads` workers.
/// The result is ordered by offset and tiles the segments exactly.
pub fn chunk_file(
    file: &File,
    segments: &[Segment],
    params: Params,
    threads: usize,
) -> io::Result<Vec<ChunkRef>> {
    params
        .validate()
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
    let cdc = Cdc::new(params);
    let threads = threads.max(1);
    let (tx, rx) = mpsc::sync_channel::<Job>(threads + 2);
    let rx = Arc::new(Mutex::new(rx));
    let results: Arc<Mutex<Vec<ChunkRef>>> = Arc::new(Mutex::new(Vec::new()));
    let mut workers = Vec::new();
    for _ in 0..threads {
        let rx = Arc::clone(&rx);
        let results = Arc::clone(&results);
        workers.push(std::thread::spawn(move || loop {
            let job = match rx.lock().unwrap().recv() {
                Ok(job) => job,
                Err(_) => return,
            };
            let mut done = Vec::with_capacity(job.chunks.len());
            for (rel, len) in &job.chunks {
                let bytes = &job.buf[*rel as usize..(*rel + *len) as usize];
                done.push(ChunkRef {
                    id: ChunkId::of(bytes),
                    offset: job.base + u64::from(*rel),
                    len: *len,
                });
            }
            results.lock().unwrap().extend(done);
        }));
    }

    let produced = (|| -> io::Result<()> {
        let max = params.max as usize;
        for seg in segments {
            let mut pos = seg.start;
            let mut carry: Vec<u8> = Vec::new();
            while pos < seg.end || !carry.is_empty() {
                let want = ((seg.end - pos) as usize).min(READ_BLOCK - carry.len());
                let mut buf = std::mem::take(&mut carry);
                let had = buf.len();
                buf.resize(had + want, 0);
                if want > 0 {
                    let got = read_full_at(file, &mut buf[had..], pos)?;
                    if got < want {
                        return Err(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            "file shrank while chunking",
                        ));
                    }
                }
                let base = pos - had as u64;
                pos += want as u64;
                let at_end = pos >= seg.end;
                let mut chunks = Vec::new();
                let mut at = 0usize;
                while at < buf.len() {
                    let rest = &buf[at..];
                    if !at_end && rest.len() < max {
                        break;
                    }
                    let n = cdc.cut(rest);
                    chunks.push((at as u32, n as u32));
                    at += n;
                }
                if at < buf.len() {
                    carry = buf[at..].to_vec();
                }
                let buf = Arc::new(buf);
                if !chunks.is_empty() {
                    let job = Job { buf, base, chunks };
                    if tx.send(job).is_err() {
                        return Err(io::Error::other("chunk worker stopped"));
                    }
                }
                if at_end && carry.is_empty() {
                    break;
                }
            }
        }
        Ok(())
    })();
    drop(tx);
    for w in workers {
        let _ = w.join();
    }
    produced?;
    let mut out = std::mem::take(&mut *results.lock().unwrap());
    out.sort_unstable_by_key(|c| c.offset);
    Ok(out)
}

/// Plans and chunks a whole file.
pub fn chunk_whole_file(
    file: &File,
    size: u64,
    params: Params,
    threads: usize,
) -> io::Result<(Format, Vec<ChunkRef>)> {
    let (format, segments) = plan(file, size, &params);
    Ok((format, chunk_file(file, &segments, params, threads)?))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::io::Write;

    pub(crate) fn prng_bytes(seed: u64, n: usize) -> Vec<u8> {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut out = Vec::with_capacity(n);
        while out.len() < n {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            out.extend_from_slice(&s.to_le_bytes());
        }
        out.truncate(n);
        out
    }

    fn temp_file(bytes: &[u8]) -> (tempfile::TempDir, File) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("f");
        std::fs::File::create(&path)
            .unwrap()
            .write_all(bytes)
            .unwrap();
        (dir, File::open(path).unwrap())
    }

    fn small_params() -> Params {
        Params {
            min: 256,
            avg: 1024,
            max: 4096,
        }
    }

    #[test]
    fn chunking_is_deterministic_and_respects_bounds() {
        let data = prng_bytes(1, 300_000);
        let cdc = Cdc::new(small_params());
        let a = cdc.split(&data);
        let b = cdc.split(&data);
        assert_eq!(a, b);
        assert_eq!(a.iter().sum::<usize>(), data.len());
        for (i, n) in a.iter().enumerate() {
            assert!(*n <= 4096);
            if i + 1 < a.len() {
                assert!(*n >= 256, "chunk {i} is {n}");
            }
        }
        let mean = data.len() / a.len();
        assert!((512..=3072).contains(&mean), "mean chunk {mean}");
    }

    #[test]
    fn boundaries_resynchronise_after_an_insertion() {
        let data = prng_bytes(2, 400_000);
        let mut edited = data[..100_000].to_vec();
        edited.extend_from_slice(b"inserted bytes that shift everything after them");
        edited.extend_from_slice(&data[100_000..]);
        let cdc = Cdc::new(small_params());
        let ids = |d: &[u8]| {
            let mut at = 0;
            let mut out = std::collections::HashSet::new();
            for n in cdc.split(d) {
                out.insert(ChunkId::of(&d[at..at + n]));
                at += n;
            }
            out
        };
        let (a, b) = (ids(&data), ids(&edited));
        let shared = a.intersection(&b).count();
        assert!(
            shared * 100 >= a.len() * 95,
            "only {shared} of {} chunks survived a 48-byte insertion",
            a.len()
        );
    }

    #[test]
    fn a_short_input_is_one_chunk_and_empty_is_none() {
        let cdc = Cdc::new(small_params());
        assert_eq!(cdc.split(&[]), Vec::<usize>::new());
        assert_eq!(cdc.split(&[7u8; 100]), vec![100]);
    }

    #[test]
    fn invalid_params_are_rejected() {
        assert!(Params::DEFAULT.validate().is_ok());
        assert!(Params {
            min: 10,
            avg: 1024,
            max: 4096
        }
        .validate()
        .is_err());
        assert!(Params {
            min: 256,
            avg: 1000,
            max: 4096
        }
        .validate()
        .is_err());
        assert!(Params {
            min: 256,
            avg: 1024,
            max: 1024
        }
        .validate()
        .is_err());
    }

    pub(crate) fn safetensors_bytes(tensors: &[(&str, Vec<u8>)], metadata: &str) -> Vec<u8> {
        let mut header = serde_json::Map::new();
        header.insert(
            "__metadata__".into(),
            serde_json::json!({ "note": metadata }),
        );
        let mut at = 0u64;
        for (name, data) in tensors {
            header.insert(
                (*name).into(),
                serde_json::json!({
                    "dtype": "U8",
                    "shape": [data.len()],
                    "data_offsets": [at, at + data.len() as u64],
                }),
            );
            at += data.len() as u64;
        }
        let json = serde_json::to_vec(&header).unwrap();
        let mut out = (json.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(&json);
        for (_, data) in tensors {
            out.extend_from_slice(data);
        }
        out
    }

    #[test]
    fn tensor_boundaries_are_cut_points_and_survive_header_edits() {
        let t: Vec<(&str, Vec<u8>)> = (0..6)
            .map(|i| ("w", prng_bytes(10 + i, 37_000 + i as usize * 1111)))
            .collect();
        let names = ["a", "b", "c", "d", "e", "f"];
        let tensors: Vec<(&str, Vec<u8>)> = names
            .iter()
            .zip(t.iter())
            .map(|(n, (_, d))| (*n, d.clone()))
            .collect();
        let one = safetensors_bytes(&tensors, "v1");
        let two = safetensors_bytes(
            &tensors,
            "a much longer metadata string than before, shifting the data",
        );
        let params = small_params();
        let (_d1, f1) = temp_file(&one);
        let (_d2, f2) = temp_file(&two);
        let (fmt1, c1) = chunk_whole_file(&f1, one.len() as u64, params, 2).unwrap();
        let (fmt2, c2) = chunk_whole_file(&f2, two.len() as u64, params, 2).unwrap();
        assert_eq!(fmt1, Format::Safetensors);
        assert_eq!(fmt2, Format::Safetensors);
        let ids1: std::collections::HashSet<_> = c1.iter().map(|c| c.id).collect();
        let shared = c2.iter().filter(|c| ids1.contains(&c.id)).count();
        // Every tensor's chunks are untouched by the header edit: only the
        // header chunk(s) differ.
        let header_chunks = c2
            .iter()
            .filter(|c| {
                c.offset < two.len() as u64 - tensors.iter().map(|t| t.1.len() as u64).sum::<u64>()
            })
            .count();
        assert_eq!(
            shared,
            c2.len() - header_chunks,
            "a header edit moved tensor chunks"
        );
        // Tiling and the tensor boundary cuts.
        assert_eq!(
            c1.iter().map(|c| u64::from(c.len)).sum::<u64>(),
            one.len() as u64
        );
        let data_start = one.len() as u64 - tensors.iter().map(|t| t.1.len() as u64).sum::<u64>();
        let mut at = data_start;
        for (_, d) in &tensors {
            assert!(
                c1.iter().any(|c| c.offset == at),
                "no chunk starts at the tensor boundary {at}"
            );
            at += d.len() as u64;
        }
    }

    pub(crate) fn gguf_bytes(
        tensors: &[(&str, Vec<u8>)],
        extra_meta: &str,
        alignment: u64,
    ) -> Vec<u8> {
        fn s(out: &mut Vec<u8>, v: &str) {
            out.extend_from_slice(&(v.len() as u64).to_le_bytes());
            out.extend_from_slice(v.as_bytes());
        }
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&2u64.to_le_bytes());
        s(&mut out, "general.name");
        out.extend_from_slice(&8u32.to_le_bytes());
        s(&mut out, extra_meta);
        s(&mut out, "general.alignment");
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&(alignment as u32).to_le_bytes());
        let mut at = 0u64;
        for (name, data) in tensors {
            s(&mut out, name);
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&(data.len() as u64).to_le_bytes());
            out.extend_from_slice(&24u32.to_le_bytes());
            out.extend_from_slice(&at.to_le_bytes());
            at += (data.len() as u64).div_ceil(alignment) * alignment;
        }
        while !(out.len() as u64).is_multiple_of(alignment) {
            out.push(0);
        }
        for (_, data) in tensors {
            out.extend_from_slice(data);
            while !(out.len() as u64).is_multiple_of(alignment) {
                out.push(0);
            }
        }
        out
    }

    #[test]
    fn gguf_header_edits_do_not_move_tensor_chunks() {
        let tensors: Vec<(&str, Vec<u8>)> = vec![
            ("t0", prng_bytes(20, 41_000)),
            ("t1", prng_bytes(21, 52_000)),
            ("t2", prng_bytes(22, 33_000)),
        ];
        let a = gguf_bytes(&tensors, "model", 32);
        let b = gguf_bytes(
            &tensors,
            "model with a renamed and much longer display name",
            32,
        );
        let params = small_params();
        let (_da, fa) = temp_file(&a);
        let (_db, fb) = temp_file(&b);
        let (fmt, ca) = chunk_whole_file(&fa, a.len() as u64, params, 2).unwrap();
        assert_eq!(fmt, Format::Gguf);
        let (_, cb) = chunk_whole_file(&fb, b.len() as u64, params, 2).unwrap();
        let ids: std::collections::HashSet<_> = ca.iter().map(|c| c.id).collect();
        let shared = cb.iter().filter(|c| ids.contains(&c.id)).count();
        assert!(
            shared >= cb.len() - 2,
            "{} of {} chunks changed after a metadata edit",
            cb.len() - shared,
            cb.len()
        );
    }

    #[test]
    fn plain_chunking_matches_in_memory_splitting() {
        let data = prng_bytes(5, 200_000);
        let (_d, f) = temp_file(&data);
        let (fmt, chunks) = chunk_whole_file(&f, data.len() as u64, small_params(), 3).unwrap();
        assert_eq!(fmt, Format::Plain);
        let cdc = Cdc::new(small_params());
        let lens: Vec<u32> = cdc.split(&data).into_iter().map(|n| n as u32).collect();
        assert_eq!(chunks.iter().map(|c| c.len).collect::<Vec<_>>(), lens);
        for c in &chunks {
            assert_eq!(
                c.id,
                ChunkId::of(&data[c.offset as usize..][..c.len as usize])
            );
        }
    }

    #[test]
    fn malformed_headers_fall_back_to_plain() {
        for bytes in [
            b"GGUF\x03\x00\x00\x00".to_vec(),
            8u64.to_le_bytes().to_vec(),
            vec![0xff; 64],
        ] {
            let (_d, f) = temp_file(&bytes);
            let (fmt, chunks) =
                chunk_whole_file(&f, bytes.len() as u64, small_params(), 1).unwrap();
            assert_eq!(fmt, Format::Plain);
            assert_eq!(
                chunks.iter().map(|c| u64::from(c.len)).sum::<u64>(),
                bytes.len() as u64
            );
        }
    }

    #[test]
    fn chunking_with_invalid_params_is_refused() {
        let (_d, f) = temp_file(&[1]);
        let bad = Params {
            min: 0,
            avg: 0,
            max: 0,
        };
        let e = chunk_whole_file(&f, 1, bad, 1).unwrap_err();
        assert_eq!(e.kind(), io::ErrorKind::InvalidInput);
    }

    #[test]
    fn randomized_round_trip_covers_the_file_exactly() {
        for seed in 0..20u64 {
            let n = (seed as usize * 7919) % 70_000 + 1;
            let data = prng_bytes(seed + 100, n);
            let (_d, f) = temp_file(&data);
            let (_, chunks) = chunk_whole_file(&f, n as u64, small_params(), 2).unwrap();
            let mut rebuilt = Vec::new();
            for c in &chunks {
                assert_eq!(c.offset as usize, rebuilt.len());
                rebuilt.extend_from_slice(&data[c.offset as usize..][..c.len as usize]);
            }
            assert_eq!(rebuilt, data, "seed {seed}");
        }
    }
}
