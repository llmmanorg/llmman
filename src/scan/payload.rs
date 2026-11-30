//! Looking at bytes that should not be there: the region after a model's last
//! tensor, a gap between tensors, header padding, or an appended ZIP.
//!
//! The region is streamed once in fixed-size chunks (hash, entropy, IOCs and
//! file signatures together), a few bounded samples are read for script text,
//! and raw Deflate is tried at a bounded set of start offsets so a payload
//! with no signature at all is still caught.

use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::sync::OnceLock;

use flate2::read::{DeflateDecoder, GzDecoder, ZlibDecoder};
use regex::bytes::Regex;
use sha2::{Digest, Sha256};

use super::indicators::Cat;
use super::ioc::{self, IocHit, IocScanner};
use super::report::{Finding, Severity};
use super::template::{self, Origin};
use super::{read_at, Options, Progress};

/// Bytes read per step of a streaming pass.
pub const CHUNK: usize = 4 << 20;
/// A signature is looked for only where this many bytes follow it, enough
/// for the largest `e_lfanew` a PE header is accepted with.
const LOOKAHEAD: usize = 66 * 1024;
const MAX_LFANEW: u32 = 0x10000;
const ENTROPY_BLOCK: usize = 64 * 1024;
const HIGH_ENTROPY: f64 = 7.5;
const MIN_ENTROPY_BLOCK: usize = 1024;
/// Offsets (in bytes, every 4th) at which raw Deflate is tried.
const INFLATE_WINDOW: usize = 4096;
/// Offsets below this are all tried, not every 4th.
const INFLATE_FINE_WINDOW: usize = 256;
/// Compressed bytes and output bytes looked at while probing one offset.
const PROBE_INPUT: usize = 64 * 1024;
const PROBE_OUTPUT: usize = 16 * 1024;
/// Output that must come out error-free before a start offset counts as a
/// real Deflate stream.
const PROBE_MIN_OUTPUT: usize = 4096;
/// Most a decompressed payload is inflated and searched.
const INFLATE_CAP: u64 = 128 << 20;
const HEAD_KEEP: usize = 64 * 1024;
const MAX_SIGNATURES: usize = 256;
const SAMPLE: usize = 64 * 1024;
const MAX_GZIP: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SigKind {
    Pe,
    Elf,
    MachO,
    Zip,
    Gzip,
    SevenZip,
    Rar,
    Shebang,
}

impl SigKind {
    pub fn is_executable(self) -> bool {
        matches!(self, SigKind::Pe | SigKind::Elf | SigKind::MachO)
    }

    pub fn name(self) -> &'static str {
        match self {
            SigKind::Pe => "PE executable",
            SigKind::Elf => "ELF executable",
            SigKind::MachO => "Mach-O executable",
            SigKind::Zip => "ZIP archive",
            SigKind::Gzip => "gzip stream",
            SigKind::SevenZip => "7z archive",
            SigKind::Rar => "RAR archive",
            SigKind::Shebang => "script with a shebang",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Signature {
    pub kind: SigKind,
    pub offset: u64,
    pub note: String,
}

fn signature_regex() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| {
        Regex::new(
            r"(?s-u)MZ|\x7fELF|\xfe\xed\xfa[\xce\xcf]|[\xce\xcf]\xfa\xed\xfe|\xca\xfe\xba[\xbe\xbf]|PK\x03\x04|\x1f\x8b\x08|7z\xbc\xaf\x27\x1c|Rar!\x1a\x07|#!/|#! /",
        )
        .expect("signature pattern compiles")
    })
}

fn le32(d: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(
        d.get(at..at.checked_add(4)?)?.try_into().ok()?,
    ))
}

fn be32(d: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_be_bytes(
        d.get(at..at.checked_add(4)?)?.try_into().ok()?,
    ))
}

fn le16(d: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_le_bytes(
        d.get(at..at.checked_add(2)?)?.try_into().ok()?,
    ))
}

fn printable(b: &[u8]) -> bool {
    b.iter().all(|&c| (0x20..0x7f).contains(&c) || c >= 0x80)
}

/// Whether `d[p..]` really is the file a signature's first bytes suggest.
fn validate(d: &[u8], p: usize) -> Option<(SigKind, String)> {
    let at = &d[p..];
    if at.starts_with(b"MZ") {
        let lfanew = le32(at, 0x3c)?;
        if !(4..=MAX_LFANEW).contains(&lfanew) {
            return None;
        }
        let pe = at.get(lfanew as usize..lfanew as usize + 6)?;
        if &pe[..4] != b"PE\0\0" {
            return None;
        }
        let machine = u16::from_le_bytes([pe[4], pe[5]]);
        let arch = match machine {
            0x014c => "x86",
            0x8664 => "x86-64",
            0x01c4 => "ARM",
            0xaa64 => "ARM64",
            _ => "other machine",
        };
        return Some((SigKind::Pe, format!("PE header at +{lfanew:#x}, {arch}")));
    }
    if at.starts_with(b"\x7fELF") {
        return (matches!(at.get(4), Some(1 | 2))
            && matches!(at.get(5), Some(1 | 2))
            && at.get(6) == Some(&1))
        .then(|| {
            (
                SigKind::Elf,
                format!("ELF{}", if at[4] == 2 { "64" } else { "32" }),
            )
        });
    }
    if at.starts_with(b"\xca\xfe\xba") {
        let n = be32(at, 4)?;
        return (1..=30).contains(&n).then(|| {
            (
                SigKind::MachO,
                format!("universal binary, {n} architectures"),
            )
        });
    }
    if at.len() >= 4
        && matches!(
            &at[..4],
            b"\xfe\xed\xfa\xce" | b"\xfe\xed\xfa\xcf" | b"\xce\xfa\xed\xfe" | b"\xcf\xfa\xed\xfe"
        )
    {
        let big = at[0] == 0xfe;
        let read = |o| if big { be32(at, o) } else { le32(at, o) };
        let filetype = read(12)?;
        let ncmds = read(16)?;
        return ((1..=12).contains(&filetype) && ncmds <= 4096)
            .then(|| (SigKind::MachO, "thin Mach-O".to_string()));
    }
    if at.starts_with(b"PK\x03\x04") {
        let version = le16(at, 4)?;
        let name_len = le16(at, 26)? as usize;
        if version > 100 || name_len == 0 || name_len > 1024 {
            return None;
        }
        let name = at.get(30..30 + name_len)?;
        return printable(name).then(|| (SigKind::Zip, String::from_utf8_lossy(name).into_owned()));
    }
    if at.starts_with(b"\x1f\x8b\x08") {
        let flags = *at.get(3)?;
        let xfl = *at.get(8)?;
        let os = *at.get(9)?;
        return (flags & 0xe0 == 0 && matches!(xfl, 0 | 2 | 4) && (os <= 13 || os == 255))
            .then(|| (SigKind::Gzip, "gzip header".to_string()));
    }
    if at.starts_with(b"7z\xbc\xaf\x27\x1c") {
        return Some((SigKind::SevenZip, "7z header".to_string()));
    }
    if at.starts_with(b"Rar!\x1a\x07") && matches!(at.get(6), Some(0 | 1)) {
        return Some((SigKind::Rar, "RAR header".to_string()));
    }
    if at.starts_with(b"#!") {
        let line_end = at.iter().take(96).position(|&c| c == b'\n')?;
        let line = &at[2..line_end];
        return (line.len() >= 4 && printable(line)).then(|| {
            (
                SigKind::Shebang,
                String::from_utf8_lossy(line).trim().to_string(),
            )
        });
    }
    None
}

/// The signature at the very start of `d`, if it is one: how an inflated
/// payload or a sidecar file is classified.
pub fn sniff(d: &[u8]) -> Option<(SigKind, String)> {
    if d.len() < 2 {
        return None;
    }
    validate(d, 0)
}

struct Entropy {
    hist: [u32; 256],
    in_block: usize,
    bytes: u64,
    weighted: f64,
    high: u64,
}

fn count_bytes(hist: &mut [u32; 256], data: &[u8]) {
    let mut h = [[0u32; 256]; 4];
    let (quads, rest) = data.as_chunks::<4>();
    for q in quads {
        h[0][q[0] as usize] += 1;
        h[1][q[1] as usize] += 1;
        h[2][q[2] as usize] += 1;
        h[3][q[3] as usize] += 1;
    }
    for &b in rest {
        h[0][b as usize] += 1;
    }
    for i in 0..256 {
        hist[i] += h[0][i] + h[1][i] + h[2][i] + h[3][i];
    }
}

impl Entropy {
    fn new() -> Self {
        Entropy {
            hist: [0; 256],
            in_block: 0,
            bytes: 0,
            weighted: 0.0,
            high: 0,
        }
    }

    fn feed(&mut self, mut data: &[u8]) {
        while !data.is_empty() {
            let take = (ENTROPY_BLOCK - self.in_block).min(data.len());
            count_bytes(&mut self.hist, &data[..take]);
            self.in_block += take;
            data = &data[take..];
            if self.in_block == ENTROPY_BLOCK {
                self.close_block();
            }
        }
    }

    fn close_block(&mut self) {
        let n = self.in_block;
        if n >= MIN_ENTROPY_BLOCK || self.bytes == 0 {
            let nf = n as f64;
            let h: f64 = self
                .hist
                .iter()
                .filter(|&&c| c > 0)
                .map(|&c| {
                    let p = c as f64 / nf;
                    -p * p.log2()
                })
                .sum();
            self.weighted += h * nf;
            self.bytes += n as u64;
            if h > HIGH_ENTROPY && n >= MIN_ENTROPY_BLOCK {
                self.high += n as u64;
            }
        }
        self.hist = [0; 256];
        self.in_block = 0;
    }

    fn finish(mut self) -> (f64, u64) {
        if self.in_block > 0 {
            self.close_block();
        }
        let mean = if self.bytes == 0 {
            0.0
        } else {
            self.weighted / self.bytes as f64
        };
        (mean, self.high)
    }
}

/// What a streaming pass learned about a byte stream.
#[derive(Debug, Default)]
pub struct StreamScan {
    pub bytes: u64,
    pub sha256: String,
    pub entropy_mean: f64,
    pub high_entropy_bytes: u64,
    /// Offset in the stream of the first non-zero byte.
    pub first_nonzero: Option<u64>,
    pub signatures: Vec<Signature>,
    pub signatures_dropped: u64,
    pub iocs: Vec<IocHit>,
    /// The first [`HEAD_KEEP`] bytes.
    pub head: Vec<u8>,
}

/// Streams `reader` once. `base` is added to every reported offset;
/// `progress` is ticked per chunk.
pub fn scan_stream<R: Read>(
    mut reader: R,
    base: u64,
    mut progress: Option<&mut Progress>,
) -> io::Result<StreamScan> {
    let mut out = StreamScan::default();
    let mut sha = Sha256::new();
    let mut entropy = Entropy::new();
    let mut iocs = IocScanner::new(base);
    let sig_re = signature_regex();
    let mut window: Vec<u8> = Vec::with_capacity(CHUNK + LOOKAHEAD);
    // Absolute (stream) offset of window[0], and where the signature search
    // resumes.
    let mut window_start: u64 = 0;
    let mut searched_to: u64 = 0;
    let mut eof = false;
    while !eof {
        let carry = window.len();
        window.resize(carry + CHUNK, 0);
        let mut filled = 0;
        while filled < CHUNK {
            match reader.read(&mut window[carry + filled..]) {
                Ok(0) => {
                    eof = true;
                    break;
                }
                Ok(n) => filled += n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        window.truncate(carry + filled);
        let new = &window[carry..];
        if !new.is_empty() {
            sha.update(new);
            entropy.feed(new);
            iocs.feed(new);
            if out.first_nonzero.is_none() {
                if let Some(i) = new.iter().position(|&b| b != 0) {
                    out.first_nonzero = Some(out.bytes + i as u64);
                }
            }
            if out.head.len() < HEAD_KEEP {
                let room = HEAD_KEEP - out.head.len();
                out.head.extend_from_slice(&new[..room.min(new.len())]);
            }
            out.bytes += new.len() as u64;
            if let Some(p) = progress.as_deref_mut() {
                p.add(new.len() as u64);
            }
        }
        let window_end = window_start + window.len() as u64;
        let limit = if eof {
            window_end
        } else {
            window_end.saturating_sub(LOOKAHEAD as u64)
        };
        for m in sig_re.find_iter(&window) {
            let abs = window_start + m.start() as u64;
            if abs < searched_to {
                continue;
            }
            if abs >= limit {
                break;
            }
            if let Some((kind, note)) = validate(&window, m.start()) {
                if out.signatures.len() < MAX_SIGNATURES {
                    out.signatures.push(Signature {
                        kind,
                        offset: base + abs,
                        note,
                    });
                } else {
                    out.signatures_dropped += 1;
                }
            }
        }
        searched_to = searched_to.max(limit);
        if !eof {
            let keep = window.len().min(LOOKAHEAD);
            let cut = window.len() - keep;
            window.drain(..cut);
            window_start += cut as u64;
        }
    }
    out.sha256 = hex::encode(sha.finalize());
    let (mean, high) = entropy.finish();
    out.entropy_mean = mean;
    out.high_entropy_bytes = high;
    out.iocs = std::mem::take(&mut iocs.hits);
    Ok(out)
}

struct Lenient<R>(R);

impl<R: Read> Read for Lenient<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self.0.read(buf) {
            Err(e) if e.kind() != io::ErrorKind::Interrupted => Ok(0),
            other => other,
        }
    }
}

#[derive(Debug)]
pub struct Inflated {
    /// Start of the compressed stream, as a file offset.
    pub offset: u64,
    pub codec: &'static str,
    pub scan: StreamScan,
    pub executable: Option<(SigKind, String)>,
    pub script: Vec<String>,
    pub capped: bool,
}

fn probe<R: Read>(mut decoder: R) -> Option<Vec<u8>> {
    let mut out = vec![0u8; PROBE_OUTPUT];
    let mut n = 0;
    while n < PROBE_OUTPUT {
        match decoder.read(&mut out[n..]) {
            Ok(0) => break,
            Ok(k) => n += k,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            // Input cut at the probe limit is not corruption.
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof && n >= PROBE_MIN_OUTPUT => break,
            Err(_) => return None,
        }
    }
    out.truncate(n);
    (n >= PROBE_MIN_OUTPUT).then_some(out)
}

fn zlib_header(d: &[u8]) -> bool {
    d.len() >= 2
        && d[0] & 0x0f == 8
        && d[0] >> 4 <= 7
        && (u16::from(d[0]) * 256 + u16::from(d[1])) % 31 == 0
        && d[1] & 0x20 == 0
}

/// Tries raw Deflate (and zlib) at the start of the region and at every 4th
/// byte of its first few KiB, and when a stream decodes cleanly, inflates it
/// (capped) and scans the output.
fn find_inflated(
    file: &mut File,
    region_start: u64,
    region_len: u64,
    first_nonzero: Option<u64>,
) -> io::Result<Option<Inflated>> {
    let head_len = (region_len as usize).min(INFLATE_WINDOW + PROBE_INPUT);
    let head = read_at(file, region_start, head_len)?;
    let max_off = head.len().min(INFLATE_WINDOW + 1);
    // Every offset of the first bytes (a payload follows the writer's own
    // padding, so it need not be 4-byte aligned), every 4th after that, and
    // the first non-zero byte wherever it is.
    let mut offsets: Vec<usize> = (0..max_off.min(INFLATE_FINE_WINDOW)).collect();
    offsets.extend((INFLATE_FINE_WINDOW..max_off).step_by(4));
    if let Some(n) = first_nonzero.and_then(|n| usize::try_from(n).ok()) {
        if n < head.len() && !offsets.contains(&n) {
            offsets.push(n);
        }
    }
    for off in offsets {
        let input = &head[off..head.len().min(off + PROBE_INPUT)];
        let candidates: [(&'static str, bool); 2] =
            [("deflate", true), ("zlib", zlib_header(input))];
        for (codec, plausible) in candidates {
            if !plausible {
                continue;
            }
            let ok = match codec {
                "zlib" => probe(ZlibDecoder::new(input)).is_some(),
                _ => probe(DeflateDecoder::new(input)).is_some(),
            };
            if !ok {
                continue;
            }
            let start = region_start + off as u64;
            let scan = inflate_scan(file, start, region_len - off as u64, codec)?;
            return Ok(Some(describe_inflated(start, codec, scan)));
        }
    }
    Ok(None)
}

/// Inflates the `codec` stream at `start` (at most `avail` compressed bytes
/// and [`INFLATE_CAP`] output bytes) and scans what comes out. A stream that
/// goes bad part-way is scanned up to that point.
fn inflate_scan(file: &mut File, start: u64, avail: u64, codec: &str) -> io::Result<StreamScan> {
    file.seek(SeekFrom::Start(start))?;
    let stream = BufReader::new((&mut *file).take(avail));
    match codec {
        "zlib" => scan_stream(Lenient(ZlibDecoder::new(stream)).take(INFLATE_CAP), 0, None),
        "gzip" => scan_stream(Lenient(GzDecoder::new(stream)).take(INFLATE_CAP), 0, None),
        _ => scan_stream(
            Lenient(DeflateDecoder::new(stream)).take(INFLATE_CAP),
            0,
            None,
        ),
    }
}

fn describe_inflated(offset: u64, codec: &'static str, scan: StreamScan) -> Inflated {
    let executable = scan
        .signatures
        .iter()
        .find(|s| s.kind.is_executable())
        .map(|s| {
            (
                s.kind,
                format!("{} at decompressed offset {}", s.note, s.offset),
            )
        });
    let script = script_indicators(&scan.head);
    let capped = scan.bytes >= INFLATE_CAP;
    Inflated {
        offset,
        codec,
        scan,
        executable,
        script,
        capped,
    }
}

fn looks_like_text(d: &[u8]) -> bool {
    d.len() >= 16
        && !d.contains(&0)
        && d.iter()
            .filter(|&&b| matches!(b, 0x20..=0x7e | b'\n' | b'\r' | b'\t'))
            .count()
            * 100
            >= d.len() * 95
}

/// Script-like indicator names found in a text sample (empty when the sample
/// is not text or has none).
fn script_indicators(sample: &[u8]) -> Vec<String> {
    if !looks_like_text(sample) {
        return Vec::new();
    }
    let text = String::from_utf8_lossy(sample);
    let mut names: Vec<String> = Vec::new();
    if text.starts_with("#!") {
        names.push("shebang".into());
    }
    for h in super::indicators::scan_text(&text) {
        if matches!(
            h.cat,
            Cat::Process | Cat::Download | Cat::Decompress | Cat::FileIo
        ) && !names.iter().any(|n| n == h.name)
        {
            names.push(h.name.to_string());
        }
    }
    names
}

/// Everything learned about one region of unexpected bytes.
pub struct RegionReport {
    pub scan: StreamScan,
    pub inflated: Vec<Inflated>,
    pub samples: Vec<(u64, Vec<String>)>,
    pub text_findings: Vec<Finding>,
}

pub fn analyze_region(
    file: &mut File,
    offset: u64,
    length: u64,
    opts: &Options,
    label: &str,
) -> io::Result<RegionReport> {
    file.seek(SeekFrom::Start(offset))?;
    let mut progress = Progress::new(opts, label, length);
    let scan = scan_stream(
        BufReader::with_capacity(1 << 20, (&mut *file).take(length)),
        offset,
        Some(&mut progress),
    )?;
    let mut inflated: Vec<Inflated> = find_inflated(file, offset, length, scan.first_nonzero)?
        .into_iter()
        .collect();
    // A gzip member is recognised by its header; inflate the first few.
    for sig in scan
        .signatures
        .iter()
        .filter(|g| g.kind == SigKind::Gzip)
        .take(MAX_GZIP)
    {
        if inflated.iter().any(|i| i.offset == sig.offset) {
            continue;
        }
        let s = inflate_scan(file, sig.offset, length - (sig.offset - offset), "gzip")?;
        if s.bytes >= 16 {
            inflated.push(describe_inflated(sig.offset, "gzip", s));
        }
    }
    let mut samples = Vec::new();
    let mut text_findings = Vec::new();
    let mut at = vec![0u64];
    if length > 2 * SAMPLE as u64 {
        at.push(length / 2 - SAMPLE as u64 / 2);
        at.push(length - SAMPLE as u64);
    } else if length > SAMPLE as u64 {
        at.push(length - SAMPLE as u64);
    }
    for rel in at {
        let sample = read_at(file, offset + rel, SAMPLE.min((length - rel) as usize))?;
        let names = script_indicators(&sample);
        if !names.is_empty() {
            samples.push((offset + rel, names));
        }
        if looks_like_text(&sample) {
            let text = String::from_utf8_lossy(&sample);
            for f in template::analyze(&text, Origin::Text, Some(offset + rel), "the extra data") {
                if f.severity >= Severity::High {
                    text_findings.push(f);
                }
            }
        }
    }
    text_findings.sort_by(|a, b| a.id.cmp(&b.id));
    text_findings.dedup_by(|a, b| a.id == b.id);
    Ok(RegionReport {
        scan,
        inflated,
        samples,
        text_findings,
    })
}

/// A ZIP archive found at the end of a file: where it starts and what it holds.
#[derive(Debug, Clone)]
pub struct ZipInfo {
    pub start: u64,
    pub entries: u64,
    pub names: Vec<String>,
    pub code_members: Vec<String>,
    pub zip64: bool,
}

/// Member names that run code when the archive is imported or opened.
const CODE_EXTENSIONS: &[&str] = &[
    "py", "pyc", "pyd", "so", "dll", "exe", "ps1", "sh", "bat", "cmd", "vbs", "js", "jar", "dylib",
    "msi", "scr", "lnk",
];

pub fn is_code_member(name: &str) -> bool {
    let base = name
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(name)
        .to_ascii_lowercase();
    base == "__init__.py"
        || base == "__main__.py"
        || base
            .rsplit_once('.')
            .is_some_and(|(_, ext)| CODE_EXTENSIONS.contains(&ext))
}

const EOCD_LEN: usize = 22;
const MAX_CD_READ: u64 = 16 << 20;
const MAX_ZIP_NAMES: usize = 4096;

/// Parses a ZIP central directory from the end of `file` without
/// extracting anything. `None` unless an end-of-central-directory record
/// near the end of the file has offsets that fit the file.
pub fn zip_at_end(file: &mut File, file_len: u64) -> io::Result<Option<ZipInfo>> {
    if file_len < EOCD_LEN as u64 {
        return Ok(None);
    }
    let tail_len = file_len.min(65535 + EOCD_LEN as u64 + 64);
    let tail_start = file_len - tail_len;
    let tail = read_at(file, tail_start, tail_len as usize)?;
    let mut search_end = tail.len();
    while let Some(pos) = tail[..search_end]
        .windows(4)
        .rposition(|w| w == b"PK\x05\x06")
    {
        search_end = pos + 3;
        let Some(rec) = tail.get(pos..pos + EOCD_LEN) else {
            continue;
        };
        let comment = u16::from_le_bytes([rec[20], rec[21]]) as usize;
        if pos + EOCD_LEN + comment > tail.len() {
            continue;
        }
        let entries = u64::from(u16::from_le_bytes([rec[10], rec[11]]));
        let cd_size = u64::from(u32::from_le_bytes([rec[12], rec[13], rec[14], rec[15]]));
        let cd_off = u64::from(u32::from_le_bytes([rec[16], rec[17], rec[18], rec[19]]));
        let eocd_abs = tail_start + pos as u64;
        let zip64 = entries == 0xffff || cd_size == 0xffff_ffff || cd_off == 0xffff_ffff;
        if zip64 {
            // The locator sits just before the record.
            let has_locator = pos >= 20 && &tail[pos - 20..pos - 16] == b"PK\x06\x07";
            if has_locator {
                return Ok(Some(ZipInfo {
                    start: 0,
                    entries,
                    names: Vec::new(),
                    code_members: Vec::new(),
                    zip64: true,
                }));
            }
            continue;
        }
        let Some(cd_start) = eocd_abs.checked_sub(cd_size) else {
            continue;
        };
        if cd_off > cd_start || (cd_size == 0 && entries != 0) || (entries > 0 && cd_size < 46) {
            continue;
        }
        let read_len = cd_size.min(MAX_CD_READ) as usize;
        let cd = read_at(file, cd_start, read_len)?;
        if entries > 0 && !cd.starts_with(b"PK\x01\x02") {
            continue;
        }
        let (names, code_members) = parse_central_directory(&cd, entries);
        return Ok(Some(ZipInfo {
            start: cd_start - cd_off,
            entries,
            names,
            code_members,
            zip64: false,
        }));
    }
    Ok(None)
}

fn parse_central_directory(cd: &[u8], entries: u64) -> (Vec<String>, Vec<String>) {
    let mut names = Vec::new();
    let mut code = Vec::new();
    let mut at = 0usize;
    for _ in 0..entries.min(MAX_ZIP_NAMES as u64) {
        let Some(h) = cd.get(at..at + 46) else { break };
        if &h[..4] != b"PK\x01\x02" {
            break;
        }
        let name_len = u16::from_le_bytes([h[28], h[29]]) as usize;
        let extra = u16::from_le_bytes([h[30], h[31]]) as usize;
        let comment = u16::from_le_bytes([h[32], h[33]]) as usize;
        let Some(name) = cd.get(at + 46..at + 46 + name_len) else {
            break;
        };
        let name: String = String::from_utf8_lossy(name).chars().take(200).collect();
        if is_code_member(&name) {
            code.push(name.clone());
        }
        names.push(name);
        at += 46 + name_len + extra + comment;
    }
    (names, code)
}

/// The ZIP finding for an archive at the end of a file.
pub fn zip_finding(info: &ZipInfo, file_len: u64) -> Finding {
    let severity = if info.code_members.is_empty() {
        Severity::High
    } else {
        Severity::Critical
    };
    let listing: Vec<&str> = info.names.iter().take(24).map(String::as_str).collect();
    let mut detail = format!(
        "A ZIP archive with {} member(s) is appended to this file (ZIP is read from the end, so the file is also a valid archive). ",
        info.entries
    );
    if info.zip64 {
        detail.push_str("It uses ZIP64, whose members are not listed. ");
    } else if !listing.is_empty() {
        detail.push_str(&format!(
            "Members: {}{}. ",
            listing.join(", "),
            if info.names.len() > listing.len() {
                ", ..."
            } else {
                ""
            }
        ));
    }
    if !info.code_members.is_empty() {
        detail.push_str(&format!(
            "It contains code a Python zipimport or an unzip-and-run step executes: {}.",
            info.code_members
                .iter()
                .take(8)
                .cloned()
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    Finding::new(
        "LLMMAN-ZIP-POLYGLOT",
        severity,
        if info.code_members.is_empty() {
            "File is also a ZIP archive"
        } else {
            "File is also a ZIP archive carrying code"
        },
        detail.trim_end().to_string(),
    )
    .at(info.start, file_len.saturating_sub(info.start))
    .with_evidence(info.names.first().map(String::as_bytes).unwrap_or(b""))
}

fn hex_head(d: &[u8], n: usize) -> String {
    hex::encode(&d[..d.len().min(n)])
}

/// Findings for `length` unexpected bytes at `offset` in `file`: one named
/// `id` (high, critical when the content is a known payload) and one per
/// kind of content recognised. `what` says where the bytes are, for example
/// "after the last tensor". With `skip_zip` the appended-ZIP finding is left
/// to the caller.
pub fn extra_data_findings(
    file: &mut File,
    id: &str,
    what: &str,
    offset: u64,
    length: u64,
    opts: &Options,
    skip_zip: bool,
) -> io::Result<Vec<Finding>> {
    let report = analyze_region(file, offset, length, opts, what)?;
    let s = &report.scan;
    let mut out = Vec::new();
    let mut critical = false;
    let mut classes: Vec<String> = Vec::new();

    let execs: Vec<&Signature> = s
        .signatures
        .iter()
        .filter(|g| g.kind.is_executable())
        .collect();
    if let Some(first) = execs.first() {
        critical = true;
        classes.push(format!("{} at offset {}", first.kind.name(), first.offset));
        let list: Vec<String> = execs
            .iter()
            .take(8)
            .map(|g| format!("{} at offset {} ({})", g.kind.name(), g.offset, g.note))
            .collect();
        out.push(
            Finding::new(
                "LLMMAN-PAYLOAD-EXECUTABLE",
                Severity::Critical,
                "Executable hidden in the model file",
                format!("{what} holds a native executable: {}. A dropper that knows the offset can carve it out and run it.", list.join("; ")),
            )
            .at(first.offset, 2)
            .with_evidence(&read_at(file, first.offset, 32)?),
        );
    }

    for inf in &report.inflated {
        let exec = inf.executable.is_some() || !inf.script.is_empty();
        critical |= exec;
        classes.push(format!(
            "{} stream inflating to {} bytes at offset {}",
            inf.codec, inf.scan.bytes, inf.offset
        ));
        let content = match (&inf.executable, inf.script.is_empty()) {
            (Some((kind, note)), _) => format!("a {} ({note})", kind.name()),
            (None, false) => format!("script text ({})", inf.script.join(", ")),
            (None, true) => "data that is not recognised".to_string(),
        };
        out.push(
            Finding::new(
                "LLMMAN-PAYLOAD-COMPRESSED",
                if exec { Severity::Critical } else { Severity::High },
                if exec { "Compressed executable hidden in the model file" } else { "Compressed data hidden in the model file" },
                format!(
                    "A {} stream starts at offset {} of {what} and inflates to {} bytes{} of {content}. It has no signature of its own, which is how the second Mir2k model hid a PE.",
                    inf.codec,
                    inf.offset,
                    inf.scan.bytes,
                    if inf.capped { " (capped)" } else { "" }
                ),
            )
            .at(inf.offset, length.saturating_sub(inf.offset - offset))
            .with_evidence(&inf.scan.head[..inf.scan.head.len().min(48)]),
        );
        if let Some(f) = ioc::finding_for(
            &inf.scan.iocs,
            &format!("The payload decompressed from offset {}", inf.offset),
            None,
        ) {
            critical = true;
            out.push(f);
        }
    }

    let archives: Vec<&Signature> = s
        .signatures
        .iter()
        .filter(|g| matches!(g.kind, SigKind::Gzip | SigKind::SevenZip | SigKind::Rar))
        .collect();
    if let Some(first) = archives.first() {
        classes.push(format!("{} at offset {}", first.kind.name(), first.offset));
        out.push(
            Finding::new(
                "LLMMAN-PAYLOAD-ARCHIVE",
                Severity::High,
                "Archive hidden in the model file",
                format!(
                    "{what} holds {}: {}.",
                    archives.len(),
                    archives
                        .iter()
                        .take(6)
                        .map(|g| format!("{} at offset {}", g.kind.name(), g.offset))
                        .collect::<Vec<_>>()
                        .join("; ")
                ),
            )
            .at(first.offset, 3)
            .with_evidence(&read_at(file, first.offset, 16)?),
        );
    }

    let zips: Vec<&Signature> = s
        .signatures
        .iter()
        .filter(|g| g.kind == SigKind::Zip)
        .collect();
    if let (Some(first), false) = (zips.first(), skip_zip) {
        let names: Vec<String> = zips.iter().map(|g| g.note.clone()).collect();
        let code: Vec<String> = names
            .iter()
            .filter(|n| is_code_member(n))
            .cloned()
            .collect();
        critical |= !code.is_empty();
        classes.push(format!("ZIP local header at offset {}", first.offset));
        out.push(
            Finding::new(
                "LLMMAN-ZIP-POLYGLOT",
                if code.is_empty() {
                    Severity::High
                } else {
                    Severity::Critical
                },
                "ZIP archive hidden in the model file",
                format!(
                    "{what} holds ZIP local file header(s) for: {}.{}",
                    names
                        .iter()
                        .take(12)
                        .cloned()
                        .collect::<Vec<_>>()
                        .join(", "),
                    if code.is_empty() {
                        String::new()
                    } else {
                        format!(" Code members: {}.", code.join(", "))
                    }
                ),
            )
            .at(first.offset, 4)
            .with_evidence(first.note.as_bytes()),
        );
    }

    if let Some((at, names)) = report.samples.first() {
        classes.push(format!("script text at offset {at}"));
        out.push(
            Finding::new(
                "LLMMAN-PAYLOAD-SCRIPT",
                Severity::High,
                "Script text hidden in the model file",
                format!(
                    "{what} holds script text ({}) near offset {at}.",
                    names.join(", ")
                ),
            )
            .at_offset(*at)
            .with_evidence(&read_at(file, *at, 120)?),
        );
    }
    out.extend(
        report
            .text_findings
            .iter()
            .filter(|f| f.severity >= Severity::High && f.id != "LLMMAN-IOC-OLLIE")
            .cloned(),
    );

    let high_fraction = if s.bytes == 0 {
        0.0
    } else {
        s.high_entropy_bytes as f64 / s.bytes as f64
    };
    if classes.is_empty() && s.bytes >= MIN_ENTROPY_BLOCK as u64 && high_fraction >= 0.5 {
        classes.push(format!(
            "near-uniform high entropy ({:.2} bits/byte)",
            s.entropy_mean
        ));
        out.push(
            Finding::new(
                "LLMMAN-PAYLOAD-HIGH-ENTROPY",
                Severity::High,
                "High-entropy data hidden in the model file",
                format!(
                    "{what} is {:.0}% near-uniform bytes (mean entropy {:.3} bits/byte), the signature of compressed or encrypted data with no recognisable header.",
                    high_fraction * 100.0,
                    s.entropy_mean
                ),
            )
            .at(offset, length)
            .with_evidence(&s.head[..s.head.len().min(32)]),
        );
    }

    if let Some(f) = ioc::finding_for(&s.iocs, what, None) {
        critical = true;
        classes.push("known olliE indicator".into());
        out.push(f);
    }

    let zero_note = match s.first_nonzero {
        Some(0) => String::new(),
        Some(n) => format!(" The first {n} bytes are zero."),
        None => " Every byte is zero.".to_string(),
    };
    let detail = format!(
        "{length} byte(s) {what}, starting at offset {offset}; the format does not account for them. sha256 {}; mean entropy {:.3} bits/byte; first bytes {}.{zero_note}{}",
        s.sha256,
        s.entropy_mean,
        hex_head(&s.head, 16),
        if classes.is_empty() { String::new() } else { format!(" Contents: {}.", classes.join("; ")) }
    );
    let mut main = Finding::new(
        id,
        if critical {
            Severity::Critical
        } else {
            Severity::High
        },
        "Data the format does not account for",
        detail,
    )
    .at(offset, length)
    .with_evidence(&s.head[..s.head.len().min(48)]);
    main.evidence = main
        .evidence
        .map(|e| format!("hex {} | {e}", hex_head(&s.head, 16)));
    out.insert(0, main);
    Ok(out)
}

#[cfg(test)]
pub(crate) mod testutil {
    use std::io::Write;

    /// A harmless MZ + PE stub: valid headers and a marker string, not code.
    pub fn pe_stub(len: usize) -> Vec<u8> {
        let mut v = vec![0u8; len.max(0x200)];
        v[0] = b'M';
        v[1] = b'Z';
        v[0x3c..0x40].copy_from_slice(&0x80u32.to_le_bytes());
        v[0x80..0x84].copy_from_slice(b"PE\0\0");
        v[0x84..0x86].copy_from_slice(&0x8664u16.to_le_bytes());
        let msg = b"This is a harmless synthetic test stub.";
        v[0x100..0x100 + msg.len()].copy_from_slice(msg);
        // Some structure so that it compresses like a real file does.
        for (i, b) in v.iter_mut().enumerate().skip(0x200) {
            *b = ((i * 7) % 251) as u8 & 0x3f;
        }
        v
    }

    /// Deterministic pseudo-random bytes (xorshift).
    pub fn random_bytes(n: usize, mut seed: u64) -> Vec<u8> {
        let mut v = Vec::with_capacity(n);
        while v.len() < n {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            v.extend_from_slice(&seed.to_le_bytes());
        }
        v.truncate(n);
        v
    }

    pub fn deflate(data: &[u8]) -> Vec<u8> {
        let mut e = flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::default());
        e.write_all(data).unwrap();
        e.finish().unwrap()
    }

    /// A one-member ZIP (stored) named `name`.
    pub fn zip_with(name: &str, body: &[u8]) -> Vec<u8> {
        let mut w = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
        let opts = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Stored);
        w.start_file(name, opts).unwrap();
        w.write_all(body).unwrap();
        w.finish().unwrap().into_inner()
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use super::testutil::*;
    use super::*;

    fn region(bytes: &[u8]) -> (tempfile::NamedTempFile, File) {
        let mut tmp = tempfile::NamedTempFile::new().unwrap();
        tmp.write_all(bytes).unwrap();
        tmp.flush().unwrap();
        let f = File::open(tmp.path()).unwrap();
        (tmp, f)
    }

    fn ids(bytes: &[u8]) -> Vec<(String, Severity)> {
        let (_t, mut f) = region(bytes);
        extra_data_findings(
            &mut f,
            "X-TRAILING",
            "after the last tensor",
            0,
            bytes.len() as u64,
            &Options::default(),
            false,
        )
        .unwrap()
        .into_iter()
        .map(|f| (f.id, f.severity))
        .collect()
    }

    fn has(v: &[(String, Severity)], id: &str, sev: Severity) -> bool {
        v.iter().any(|(i, s)| i == id && *s == sev)
    }

    #[test]
    fn plain_pe_is_critical() {
        let v = ids(&pe_stub(4000));
        assert!(has(&v, "X-TRAILING", Severity::Critical), "{v:?}");
        assert!(has(&v, "LLMMAN-PAYLOAD-EXECUTABLE", Severity::Critical));
    }

    #[test]
    fn pe_after_half_a_megabyte_of_filler_is_found() {
        let mut data = vec![0x41u8; 512 * 1024];
        data.extend_from_slice(&pe_stub(5000));
        let (_t, mut f) = region(&data);
        let found = extra_data_findings(
            &mut f,
            "X",
            "after the last tensor",
            0,
            data.len() as u64,
            &Options::default(),
            false,
        )
        .unwrap();
        let exe = found
            .iter()
            .find(|f| f.id == "LLMMAN-PAYLOAD-EXECUTABLE")
            .expect("pe found");
        assert_eq!(exe.offset, Some(512 * 1024));
    }

    #[test]
    fn pe_straddling_a_chunk_boundary_is_found() {
        let mut data = vec![0u8; CHUNK - 100];
        data.extend_from_slice(&pe_stub(5000));
        let (_t, mut f) = region(&data);
        let scan = scan_stream(&mut f, 0, None).unwrap();
        assert!(
            scan.signatures
                .iter()
                .any(|s| s.kind == SigKind::Pe && s.offset == (CHUNK - 100) as u64),
            "{:?}",
            scan.signatures
        );
    }

    #[test]
    fn raw_deflate_pe_with_no_signature_is_critical() {
        let packed = deflate(&pe_stub(40_000));
        let v = ids(&packed);
        assert!(
            has(&v, "LLMMAN-PAYLOAD-COMPRESSED", Severity::Critical),
            "{v:?}"
        );
        assert!(has(&v, "X-TRAILING", Severity::Critical));
    }

    #[test]
    fn deflate_stream_a_few_bytes_into_the_region_is_found() {
        let mut data = vec![0xa5u8, 0x5a, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66];
        data.extend_from_slice(&deflate(&pe_stub(40_000)));
        let v = ids(&data);
        assert!(
            has(&v, "LLMMAN-PAYLOAD-COMPRESSED", Severity::Critical),
            "{v:?}"
        );
    }

    #[test]
    fn deflate_stream_after_unaligned_zero_padding_is_found() {
        for pad in [1usize, 2, 3, 26, 31, 97] {
            let mut data = vec![0u8; pad];
            data.extend_from_slice(&deflate(&pe_stub(30_000)));
            let v = ids(&data);
            assert!(
                has(&v, "LLMMAN-PAYLOAD-COMPRESSED", Severity::Critical),
                "pad {pad}: {v:?}"
            );
        }
    }

    #[test]
    fn gzip_member_inflating_to_a_pe_is_critical() {
        use std::io::Write as _;
        let mut e = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        e.write_all(&pe_stub(30_000)).unwrap();
        let mut data = vec![0x41u8; 300];
        data.extend_from_slice(&e.finish().unwrap());
        let v = ids(&data);
        assert!(
            has(&v, "LLMMAN-PAYLOAD-COMPRESSED", Severity::Critical),
            "{v:?}"
        );
        assert!(v.iter().any(|(i, _)| i == "LLMMAN-PAYLOAD-ARCHIVE"));
    }

    #[test]
    fn random_bytes_are_high_entropy_not_executable() {
        let v = ids(&random_bytes(200_000, 7));
        assert!(
            has(&v, "LLMMAN-PAYLOAD-HIGH-ENTROPY", Severity::High),
            "{v:?}"
        );
        assert!(has(&v, "X-TRAILING", Severity::High));
        assert!(!v.iter().any(|(i, _)| i == "LLMMAN-PAYLOAD-EXECUTABLE"));
    }

    #[test]
    fn plain_zeros_and_text_are_only_trailing_data() {
        assert_eq!(
            ids(&[0u8; 5000]),
            vec![("X-TRAILING".to_string(), Severity::High)]
        );
        let text =
            b"just some notes appended by a careless tool, nothing to see here.\n".repeat(40);
        assert_eq!(ids(&text), vec![("X-TRAILING".to_string(), Severity::High)]);
    }

    #[test]
    fn script_text_and_shebangs_are_flagged() {
        let ps =
            b"$b=[IO.File]::ReadAllBytes($p); Start-Process $x -WindowStyle Hidden\n".repeat(10);
        let v = ids(&ps);
        assert!(has(&v, "LLMMAN-PAYLOAD-SCRIPT", Severity::High), "{v:?}");
        let sh = [b"#!/bin/sh\n".as_slice(), &b"echo hello world\n".repeat(20)].concat();
        let v = ids(&sh);
        assert!(v.iter().any(|(i, _)| i == "LLMMAN-PAYLOAD-SCRIPT"), "{v:?}");
    }

    #[test]
    fn ioc_in_trailing_bytes_is_critical() {
        let mut data = vec![0u8; 100];
        data.extend_from_slice(b"... \\AppData\\Roaming\\ollie\\rat.log ...");
        let v = ids(&data);
        assert!(has(&v, "LLMMAN-IOC-OLLIE", Severity::Critical), "{v:?}");
        assert!(has(&v, "X-TRAILING", Severity::Critical));
    }

    #[test]
    fn ioc_inside_a_deflated_payload_is_found() {
        let mut inner = pe_stub(20_000);
        inner.extend_from_slice(b"technoarteng.com");
        let v = ids(&deflate(&inner));
        assert!(has(&v, "LLMMAN-IOC-OLLIE", Severity::Critical), "{v:?}");
    }

    #[test]
    fn zip_at_end_lists_members_and_flags_code() {
        let mut file = vec![7u8; 1000];
        file.extend_from_slice(&zip_with("audit_probe.py", b"print(1)"));
        let (_t, mut f) = region(&file);
        let info = zip_at_end(&mut f, file.len() as u64).unwrap().expect("zip");
        assert_eq!(info.start, 1000);
        assert_eq!(info.names, ["audit_probe.py"]);
        assert_eq!(
            zip_finding(&info, file.len() as u64).severity,
            Severity::Critical
        );

        let mut file = vec![7u8; 1000];
        file.extend_from_slice(&zip_with("notes.txt", b"hi"));
        let (_t, mut f) = region(&file);
        let info = zip_at_end(&mut f, file.len() as u64).unwrap().expect("zip");
        assert_eq!(
            zip_finding(&info, file.len() as u64).severity,
            Severity::High
        );
    }

    #[test]
    fn zip_with_a_comment_and_a_false_eocd_is_handled() {
        let mut file = vec![0u8; 100];
        file.extend_from_slice(b"PK\x05\x06 not a real record");
        file.extend_from_slice(&zip_with("a.txt", b"x"));
        let (_t, mut f) = region(&file);
        assert!(zip_at_end(&mut f, file.len() as u64).unwrap().is_some());
        let plain = vec![b'x'; 5000];
        let (_t, mut f) = region(&plain);
        assert!(zip_at_end(&mut f, 5000).unwrap().is_none());
        let mut fake = vec![0u8; 100];
        fake.extend_from_slice(b"PK\x05\x06\0\0\0\0\x01\0\x01\0\x40\0\0\0\xff\0\0\0\0\0");
        let (_t, mut f) = region(&fake);
        assert!(
            zip_at_end(&mut f, fake.len() as u64).unwrap().is_none(),
            "offsets that do not fit are not a ZIP"
        );
    }

    #[test]
    fn zip_in_the_middle_of_the_region_is_a_polyglot_finding() {
        let mut data = vec![1u8; 300];
        data.extend_from_slice(&zip_with("pkg/__init__.py", b"x=1"));
        data.truncate(data.len() - 40);
        let v = ids(&data);
        assert!(has(&v, "LLMMAN-ZIP-POLYGLOT", Severity::Critical), "{v:?}");
    }

    #[test]
    fn code_member_names() {
        for n in [
            "a.py",
            "pkg/__init__.py",
            "x/__main__.py",
            "lib.so",
            "evil.DLL",
            "run.ps1",
            "a/b.sh",
            "m.pyc",
            "t.exe",
        ] {
            assert!(is_code_member(n), "{n}");
        }
        for n in ["notes.txt", "weights.bin", "data.json", "pyproject.toml"] {
            assert!(!is_code_member(n), "{n}");
        }
    }

    #[test]
    fn signature_validation_rejects_lookalikes() {
        assert!(
            sniff(b"MZ\x00\x00 and nothing else of a PE header here at all.................")
                .is_none()
        );
        assert!(sniff(b"\x7fELF\x09\x09\x09").is_none());
        assert!(
            sniff(b"\xca\xfe\xba\xbe\x00\x00\x00\x34\x00\x00\x00\x00").is_none(),
            "a Java class is not a fat Mach-O"
        );
        assert!(sniff(b"\xca\xfe\xba\xbe\x00\x00\x00\x02\x00\x00\x00\x00").is_some());
        assert!(sniff(b"#!/bin/sh\necho hi\n").is_some());
        assert!(sniff(b"#!x").is_none());
        let mut macho = vec![
            0xcf, 0xfa, 0xed, 0xfe, 7, 0, 0, 1, 3, 0, 0, 0, 2, 0, 0, 0, 5, 0, 0, 0,
        ];
        macho.resize(64, 0);
        assert!(matches!(sniff(&macho), Some((SigKind::MachO, _))));
    }

    #[test]
    fn garbage_never_panics() {
        for seed in 0..40u64 {
            let data = random_bytes((seed as usize * 977) % 9000, seed + 1);
            let _ = ids(&data);
            let mut with_sigs = data.clone();
            for sig in [
                &b"MZ"[..],
                b"PK\x03\x04",
                b"PK\x05\x06",
                b"\x1f\x8b\x08",
                b"\x7fELF",
                b"#!/",
            ] {
                with_sigs.extend_from_slice(sig);
                with_sigs.extend_from_slice(&data[..data.len().min(30)]);
            }
            let _ = ids(&with_sigs);
        }
    }
}
