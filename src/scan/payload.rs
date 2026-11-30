//! Bytes that should not be there (after the last tensor, in padding, an
//! appended ZIP): streamed once for hash, entropy, IOCs and signatures, sampled
//! for script text, and probed for raw Deflate.

use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::sync::OnceLock;

use flate2::read::{DeflateDecoder, GzDecoder, ZlibDecoder};
use regex::bytes::Regex;
use sha2::{Digest, Sha256};

use super::bounded::read_at;
use super::indicators::Cat;
use super::ioc::{self, IocHit, IocScanner};
use super::report::{head, Finding, Severity};
use super::template::{self, Origin};
use super::{Options, Progress};

pub const CHUNK: usize = 4 << 20;
/// A signature is looked for only where this many bytes follow it (enough
/// for the largest `e_lfanew`).
pub const LOOKAHEAD: usize = 66 * 1024;
const MAX_LFANEW: u32 = 0x10000;
const ENTROPY_BLOCK: usize = 64 * 1024;
const HIGH_ENTROPY: f64 = 7.5;
const MIN_ENTROPY_BLOCK: usize = 1024;
/// Raw Deflate is tried at every offset below the fine window, every 4th below the coarse.
const INFLATE_WINDOW: usize = 4096;
const INFLATE_FINE_WINDOW: usize = 256;
/// Bytes looked at while probing one offset, and the clean output that makes it a stream.
const PROBE_INPUT: usize = 64 * 1024;
const PROBE_OUTPUT: usize = 16 * 1024;
const PROBE_MIN_OUTPUT: usize = 4096;
/// Most one payload is inflated, and the most inflated for one region.
const INFLATE_CAP: u64 = 128 << 20;
const INFLATE_BUDGET: u64 = 256 << 20;
const MAX_STREAMS: usize = 8;
const HEAD_KEEP: usize = 64 * 1024;
const MAX_SIGNATURES: usize = 256;
const SAMPLE: usize = 64 * 1024;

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
    Some(u32::from_le_bytes(d.get(at..at + 4)?.try_into().ok()?))
}

fn be32(d: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_be_bytes(d.get(at..at + 4)?.try_into().ok()?))
}

fn le16(d: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_le_bytes(d.get(at..at + 2)?.try_into().ok()?))
}

fn printable(b: &[u8]) -> bool {
    b.iter().all(|&c| (0x20..0x7f).contains(&c) || c >= 0x80)
}

/// What `d` starts with if it validates as that format, not just its magic.
pub fn sniff(d: &[u8]) -> Option<(SigKind, String)> {
    if d.starts_with(b"MZ") {
        let lfanew = le32(d, 0x3c)?;
        if !(4..=MAX_LFANEW).contains(&lfanew) {
            return None;
        }
        let pe = d.get(lfanew as usize..lfanew as usize + 6)?;
        if &pe[..4] != b"PE\0\0" {
            return None;
        }
        let arch = match u16::from_le_bytes([pe[4], pe[5]]) {
            0x014c => "x86",
            0x8664 => "x86-64",
            0x01c4 => "ARM",
            0xaa64 => "ARM64",
            _ => "other machine",
        };
        return Some((SigKind::Pe, format!("PE header at +{lfanew:#x}, {arch}")));
    }
    if d.starts_with(b"\x7fELF") {
        let ok = matches!(d.get(4), Some(1 | 2))
            && matches!(d.get(5), Some(1 | 2))
            && d.get(6) == Some(&1);
        return ok.then(|| {
            (
                SigKind::Elf,
                format!("ELF{}", if d[4] == 2 { "64" } else { "32" }),
            )
        });
    }
    if d.starts_with(b"\xca\xfe\xba") {
        let n = be32(d, 4)?;
        return (1..=30).contains(&n).then(|| {
            (
                SigKind::MachO,
                format!("universal binary, {n} architectures"),
            )
        });
    }
    if matches!(
        d.get(..4),
        Some(b"\xfe\xed\xfa\xce" | b"\xfe\xed\xfa\xcf" | b"\xce\xfa\xed\xfe" | b"\xcf\xfa\xed\xfe")
    ) {
        let read = |o| if d[0] == 0xfe { be32(d, o) } else { le32(d, o) };
        let (filetype, ncmds) = (read(12)?, read(16)?);
        return ((1..=12).contains(&filetype) && ncmds <= 4096)
            .then(|| (SigKind::MachO, "thin Mach-O".to_string()));
    }
    if d.starts_with(b"PK\x03\x04") {
        let name_len = le16(d, 26)? as usize;
        if le16(d, 4)? > 100 || name_len == 0 || name_len > 1024 {
            return None;
        }
        let name = d.get(30..30 + name_len)?;
        return printable(name).then(|| (SigKind::Zip, String::from_utf8_lossy(name).into_owned()));
    }
    if d.starts_with(b"\x1f\x8b\x08") {
        let (flags, xfl, os) = (*d.get(3)?, *d.get(8)?, *d.get(9)?);
        return (flags & 0xe0 == 0 && matches!(xfl, 0 | 2 | 4) && (os <= 13 || os == 255))
            .then(|| (SigKind::Gzip, "gzip header".to_string()));
    }
    if d.starts_with(b"7z\xbc\xaf\x27\x1c") {
        return Some((SigKind::SevenZip, "7z header".to_string()));
    }
    if d.starts_with(b"Rar!\x1a\x07") && matches!(d.get(6), Some(0 | 1)) {
        return Some((SigKind::Rar, "RAR header".to_string()));
    }
    if d.starts_with(b"#!") {
        let line = &d[2..d.iter().take(96).position(|&c| c == b'\n')?];
        return (line.len() >= 4 && printable(line)).then(|| {
            (
                SigKind::Shebang,
                String::from_utf8_lossy(line).trim().to_string(),
            )
        });
    }
    None
}

/// Shannon entropy in bits per byte; four count lanes keep this hot loop fast.
fn block_entropy(block: &[u8]) -> f64 {
    let mut lanes = [[0u32; 256]; 4];
    let (quads, rest) = block.as_chunks::<4>();
    for q in quads {
        for (lane, &b) in q.iter().enumerate() {
            lanes[lane][b as usize] += 1;
        }
    }
    for &b in rest {
        lanes[0][b as usize] += 1;
    }
    (0..256)
        .map(|i| lanes.iter().map(|l| l[i]).sum::<u32>())
        .filter(|&c| c > 0)
        .map(|c| {
            let p = f64::from(c) / block.len() as f64;
            -p * p.log2()
        })
        .sum()
}

#[derive(Debug, Default)]
pub struct StreamScan {
    pub bytes: u64,
    pub sha256: String,
    pub entropy_mean: f64,
    pub high_entropy_bytes: u64,
    /// Offset in the stream of the first non-zero byte.
    pub first_nonzero: Option<u64>,
    /// The first [`MAX_SIGNATURES`] validated signatures.
    pub signatures: Vec<Signature>,
    /// The first of each kind, kept past the cap so ZIP headers cannot hide an executable.
    pub firsts: Vec<Signature>,
    pub iocs: Vec<IocHit>,
    pub head: Vec<u8>,
}

impl StreamScan {
    /// Signatures `pred` accepts, by offset: the listed ones plus the first of each kind.
    pub fn sigs(&self, pred: impl Fn(SigKind) -> bool) -> Vec<&Signature> {
        let mut v: Vec<&Signature> = self.signatures.iter().filter(|s| pred(s.kind)).collect();
        for f in self.firsts.iter().filter(|s| pred(s.kind)) {
            if !v.iter().any(|s| s.offset == f.offset) {
                v.push(f);
            }
        }
        v.sort_by_key(|s| s.offset);
        v
    }
}

/// Streams `reader` once; `base` is added to every reported offset.
pub fn scan_stream<R: Read>(
    mut reader: R,
    base: u64,
    mut progress: Option<&mut Progress>,
) -> io::Result<StreamScan> {
    let mut out = StreamScan::default();
    let mut sha = Sha256::new();
    let (mut weighted, mut entropy_bytes) = (0f64, 0u64);
    let mut iocs = IocScanner::new(base);
    let sig_re = signature_regex();
    let mut window: Vec<u8> = Vec::with_capacity(CHUNK + LOOKAHEAD);
    // Stream offset of window[0], and where the signature search resumes.
    let (mut window_start, mut searched_to) = (0u64, 0u64);
    let mut eof = false;
    while !eof {
        let carry = window.len();
        let got = (&mut reader).take(CHUNK as u64).read_to_end(&mut window)?;
        eof = got < CHUNK;
        let new = &window[carry..];
        if !new.is_empty() {
            sha.update(new);
            for block in new.chunks(ENTROPY_BLOCK) {
                if block.len() >= MIN_ENTROPY_BLOCK || entropy_bytes == 0 {
                    let h = block_entropy(block);
                    weighted += h * block.len() as f64;
                    entropy_bytes += block.len() as u64;
                    if h > HIGH_ENTROPY && block.len() >= MIN_ENTROPY_BLOCK {
                        out.high_entropy_bytes += block.len() as u64;
                    }
                }
            }
            iocs.feed(new);
            if out.first_nonzero.is_none() {
                out.first_nonzero = new
                    .iter()
                    .position(|&b| b != 0)
                    .map(|i| out.bytes + i as u64);
            }
            if out.head.len() < HEAD_KEEP {
                let room = HEAD_KEEP - out.head.len();
                out.head.extend_from_slice(head(new, room));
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
            if let Some((kind, note)) = sniff(&window[m.start()..]) {
                let sig = Signature {
                    kind,
                    offset: base + abs,
                    note,
                };
                if !out.firsts.iter().any(|s| s.kind == kind) {
                    out.firsts.push(sig.clone());
                }
                if out.signatures.len() < MAX_SIGNATURES {
                    out.signatures.push(sig);
                }
            }
        }
        searched_to = searched_to.max(limit);
        if !eof {
            let cut = window.len() - window.len().min(LOOKAHEAD);
            window.drain(..cut);
            window_start += cut as u64;
        }
    }
    out.sha256 = hex::encode(sha.finalize());
    out.entropy_mean = if entropy_bytes == 0 {
        0.0
    } else {
        weighted / entropy_bytes as f64
    };
    out.iocs = iocs.hits;
    Ok(out)
}

/// Turns a decoder error into end of input, so a stream that goes bad is scanned up to there.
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
    pub offset: u64,
    pub codec: &'static str,
    pub scan: StreamScan,
    pub executable: Option<(SigKind, String)>,
    pub script: Vec<String>,
    pub capped: bool,
}

fn probe<R: Read>(mut decoder: R) -> bool {
    let mut out = vec![0u8; PROBE_OUTPUT];
    let mut n = 0;
    while n < PROBE_OUTPUT {
        match decoder.read(&mut out[n..]) {
            Ok(0) => break,
            Ok(k) => n += k,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            // Input cut at the probe limit is not corruption.
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof && n >= PROBE_MIN_OUTPUT => break,
            Err(_) => return false,
        }
    }
    n >= PROBE_MIN_OUTPUT
}

fn zlib_header(d: &[u8]) -> bool {
    d.len() >= 2
        && d[0] & 0x0f == 8
        && d[0] >> 4 <= 7
        && (u16::from(d[0]) * 256 + u16::from(d[1])) % 31 == 0
        && d[1] & 0x20 == 0
}

/// Inflates the `codec` stream at `start` (at most `avail` input and
/// [`INFLATE_CAP`] output bytes), scans it, and returns the input consumed if known.
fn inflate_scan(
    file: &mut File,
    start: u64,
    avail: u64,
    codec: &str,
) -> io::Result<(StreamScan, u64)> {
    file.seek(SeekFrom::Start(start))?;
    let input = BufReader::new((&mut *file).take(avail));
    match codec {
        "zlib" => {
            let mut d = ZlibDecoder::new(input);
            let scan = scan_stream(Lenient(&mut d).take(INFLATE_CAP), 0, None)?;
            Ok((scan, d.total_in()))
        }
        "gzip" => Ok((
            scan_stream(Lenient(GzDecoder::new(input)).take(INFLATE_CAP), 0, None)?,
            0,
        )),
        _ => {
            let mut d = DeflateDecoder::new(input);
            let scan = scan_stream(Lenient(&mut d).take(INFLATE_CAP), 0, None)?;
            Ok((scan, d.total_in()))
        }
    }
}

fn describe_inflated(offset: u64, codec: &'static str, scan: StreamScan) -> Inflated {
    let executable = scan.sigs(SigKind::is_executable).first().map(|s| {
        (
            s.kind,
            format!("{} at decompressed offset {}", s.note, s.offset),
        )
    });
    Inflated {
        offset,
        codec,
        executable,
        script: script_indicators(&scan.head),
        capped: scan.bytes >= INFLATE_CAP,
        scan,
    }
}

/// Inflates and scans every Deflate or zlib stream that decodes cleanly in the
/// region's first KiB (a harmless one must not hide a later one). The bool is
/// set when the stream or output budget ran out.
fn find_inflated(
    file: &mut File,
    region_start: u64,
    region_len: u64,
    first_nonzero: Option<u64>,
    budget: &mut u64,
) -> io::Result<(Vec<Inflated>, bool)> {
    let head = read_at(
        file,
        region_start,
        (region_len as usize).min(INFLATE_WINDOW + PROBE_INPUT),
    )?;
    let max_off = head.len().min(INFLATE_WINDOW + 1);
    // A payload follows the writer's padding, so it need not be aligned.
    let mut offsets: Vec<usize> = (0..max_off.min(INFLATE_FINE_WINDOW)).collect();
    offsets.extend((INFLATE_FINE_WINDOW..max_off).step_by(4));
    offsets.extend(
        first_nonzero
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| n < head.len()),
    );
    offsets.sort_unstable();
    offsets.dedup();
    let mut found = Vec::new();
    let mut skip_to = 0usize;
    for off in offsets {
        if off < skip_to {
            continue;
        }
        let input = &head[off..head.len().min(off + PROBE_INPUT)];
        let codec = if probe(DeflateDecoder::new(input)) {
            "deflate"
        } else if zlib_header(input) && probe(ZlibDecoder::new(input)) {
            "zlib"
        } else {
            continue;
        };
        if found.len() >= MAX_STREAMS || *budget == 0 {
            return Ok((found, true));
        }
        let start = region_start + off as u64;
        let (scan, consumed) = inflate_scan(file, start, region_len - off as u64, codec)?;
        *budget = budget.saturating_sub(scan.bytes);
        skip_to = off + consumed.max(1) as usize;
        found.push(describe_inflated(start, codec, scan));
    }
    Ok((found, false))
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

/// Script indicator names in a text sample (empty if it is not text).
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

pub struct RegionReport {
    pub scan: StreamScan,
    pub inflated: Vec<Inflated>,
    /// A stream or output budget ran out while looking for compressed data.
    pub incomplete: bool,
    pub samples: Vec<(u64, Vec<String>)>,
    pub text_findings: Vec<Finding>,
}

fn analyze_region(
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
    let mut budget = INFLATE_BUDGET;
    let (mut inflated, mut incomplete) =
        find_inflated(file, offset, length, scan.first_nonzero, &mut budget)?;
    // A gzip member is recognised by its header.
    for sig in scan
        .sigs(|k| k == SigKind::Gzip)
        .into_iter()
        .take(MAX_STREAMS)
    {
        if inflated.iter().any(|i| i.offset == sig.offset) {
            continue;
        }
        if budget == 0 {
            incomplete = true;
            break;
        }
        let (s, _) = inflate_scan(file, sig.offset, length - (sig.offset - offset), "gzip")?;
        budget = budget.saturating_sub(s.bytes);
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
            text_findings.extend(
                template::analyze(&text, Origin::Text, Some(offset + rel), "the extra data")
                    .into_iter()
                    .filter(|f| f.severity >= Severity::High && f.id != "LLMMAN-IOC-OLLIE"),
            );
        }
    }
    text_findings.sort_by(|a, b| a.id.cmp(&b.id));
    text_findings.dedup_by(|a, b| a.id == b.id);
    Ok(RegionReport {
        scan,
        inflated,
        incomplete,
        samples,
        text_findings,
    })
}

#[derive(Debug, Clone, Default)]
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

/// A ZIP member name as shown: at most 200 characters.
pub fn display_name(name: &str) -> String {
    name.chars().take(200).collect()
}

const EOCD_LEN: usize = 22;
const MAX_CD_READ: u64 = 16 << 20;
const MAX_ZIP_NAMES: usize = 4096;
const MAX_CODE_MEMBERS: usize = 64;

/// The ZIP at the end of `file`, parsed without extracting; `None` unless its offsets fit the file.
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
        if entries == 0xffff || cd_size == 0xffff_ffff || cd_off == 0xffff_ffff {
            // ZIP64: its locator sits just before the record.
            if pos >= 20 && &tail[pos - 20..pos - 16] == b"PK\x06\x07" {
                return Ok(Some(ZipInfo {
                    entries,
                    zip64: true,
                    ..ZipInfo::default()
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
        let cd = read_at(file, cd_start, cd_size.min(MAX_CD_READ) as usize)?;
        if entries > 0 && !cd.starts_with(b"PK\x01\x02") {
            continue;
        }
        let mut info = ZipInfo {
            start: cd_start - cd_off,
            entries,
            ..ZipInfo::default()
        };
        let mut at = 0usize;
        for _ in 0..entries {
            let Some(h) = cd.get(at..at + 46).filter(|h| &h[..4] == b"PK\x01\x02") else {
                break;
            };
            let len = |o: usize| u16::from_le_bytes([h[o], h[o + 1]]) as usize;
            let Some(raw) = cd.get(at + 46..at + 46 + len(28)) else {
                break;
            };
            let name = String::from_utf8_lossy(raw);
            if is_code_member(&name) && info.code_members.len() < MAX_CODE_MEMBERS {
                info.code_members.push(display_name(&name));
            }
            if info.names.len() < MAX_ZIP_NAMES {
                info.names.push(display_name(&name));
            }
            at += 46 + len(28) + len(30) + len(32);
        }
        return Ok(Some(info));
    }
    Ok(None)
}

pub fn zip_finding(info: &ZipInfo, file_len: u64) -> Finding {
    let code = !info.code_members.is_empty();
    let mut detail = format!(
        "A ZIP archive with {} member(s) is appended to this file (ZIP is read from the end, so the file is also a valid archive). ",
        info.entries
    );
    if info.zip64 {
        detail.push_str("It uses ZIP64, whose members are not listed. ");
    } else if !info.names.is_empty() {
        let more = if info.names.len() > 24 { ", ..." } else { "" };
        detail.push_str(&format!(
            "Members: {}{more}. ",
            info.names[..info.names.len().min(24)].join(", ")
        ));
    }
    if code {
        detail.push_str(&format!(
            "It contains code a Python zipimport or an unzip-and-run step executes: {}.",
            info.code_members[..info.code_members.len().min(8)].join(", ")
        ));
    }
    Finding::new(
        "LLMMAN-ZIP-POLYGLOT",
        Severity::critical_if(code),
        if code {
            "File is also a ZIP archive carrying code"
        } else {
            "File is also a ZIP archive"
        },
        detail.trim_end(),
    )
    .at(info.start, file_len.saturating_sub(info.start))
    .with_evidence(info.names.first().map_or(b"", |n| n.as_bytes()))
}

/// Retitles the main finding of `found` and puts `lead` before its detail.
pub fn relabel(found: &mut [Finding], title: &str, lead: &str) {
    if let Some(main) = found.first_mut() {
        main.title = title.into();
        main.detail = format!("{lead}{}", main.detail);
    }
}

/// Up to `n` of `sigs` as `kind at offset N`, with each note if `with_note`.
pub fn describe(sigs: &[&Signature], n: usize, with_note: bool) -> String {
    sigs.iter()
        .take(n)
        .map(|g| {
            let note = if with_note {
                format!(" ({})", g.note)
            } else {
                String::new()
            };
            format!("{} at offset {}{note}", g.kind.name(), g.offset)
        })
        .collect::<Vec<_>>()
        .join("; ")
}

/// Findings for `length` unexpected bytes at `offset`: one `id` finding (high,
/// critical for a known payload) and one per kind of content found. `what` says
/// where they are; `skip_zip` leaves the appended-ZIP finding to the caller.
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

    let execs = s.sigs(SigKind::is_executable);
    if let Some(first) = execs.first() {
        critical = true;
        classes.push(format!("{} at offset {}", first.kind.name(), first.offset));
        out.push(
            Finding::new(
                "LLMMAN-PAYLOAD-EXECUTABLE",
                Severity::Critical,
                "Executable hidden in the model file",
                format!("{what} holds a native executable: {}. A dropper that knows the offset can carve it out and run it.", describe(&execs, 8, true)),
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
                Severity::critical_if(exec),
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
            .with_evidence(head(&inf.scan.head, 48)),
        );
        let where_ = format!("The payload decompressed from offset {}", inf.offset);
        if let Some(f) = ioc::finding_for(&inf.scan.iocs, &where_) {
            critical = true;
            out.push(f.unlocated());
        }
    }
    if report.incomplete {
        out.push(Finding::partial(
            Severity::High,
            "Compressed data not fully inspected",
            format!("{what} has more compressed streams than the {MAX_STREAMS} stream or {} MiB output budget allows; the rest were not inflated.", INFLATE_BUDGET >> 20),
        ));
    }

    let archives = s.sigs(|k| matches!(k, SigKind::Gzip | SigKind::SevenZip | SigKind::Rar));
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
                    describe(&archives, 6, false)
                ),
            )
            .at(first.offset, 3)
            .with_evidence(&read_at(file, first.offset, 16)?),
        );
    }

    let zips = s.sigs(|k| k == SigKind::Zip);
    if let (Some(first), false) = (zips.first(), skip_zip) {
        let code: Vec<String> = zips
            .iter()
            .filter(|g| is_code_member(&g.note))
            .map(|g| display_name(&g.note))
            .collect();
        critical |= !code.is_empty();
        classes.push(format!("ZIP local header at offset {}", first.offset));
        let names: Vec<String> = zips
            .iter()
            .take(12)
            .map(|g| display_name(&g.note))
            .collect();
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
                    names.join(", "),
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
    out.extend(report.text_findings.iter().cloned());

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
            .with_evidence(head(&s.head, 32)),
        );
    }

    if let Some(f) = ioc::finding_for(&s.iocs, what) {
        critical = true;
        classes.push("known olliE indicator".into());
        out.push(f);
    }

    let zero_note = match s.first_nonzero {
        Some(0) => String::new(),
        Some(n) => format!(" The first {n} bytes are zero."),
        None => " Every byte is zero.".to_string(),
    };
    let first_bytes = hex::encode(head(&s.head, 16));
    let contents = if classes.is_empty() {
        String::new()
    } else {
        format!(" Contents: {}.", classes.join("; "))
    };
    let mut main = Finding::new(
        id,
        Severity::critical_if(critical),
        "Data the format does not account for",
        format!(
            "{length} byte(s) {what}, starting at offset {offset}; the format does not account for them. sha256 {}; mean entropy {:.3} bits/byte; first bytes {first_bytes}.{zero_note}{contents}",
            s.sha256, s.entropy_mean
        ),
    )
    .at(offset, length)
    .with_evidence(head(&s.head, 48));
    main.evidence = main.evidence.map(|e| format!("hex {first_bytes} | {e}"));
    out.insert(0, main);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use super::*;
    use crate::scan::testutil::*;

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

    fn findings_of(bytes: &[u8]) -> Vec<Finding> {
        let (_t, mut f) = region(bytes);
        extra_data_findings(
            &mut f,
            "X",
            "in a test",
            0,
            bytes.len() as u64,
            &Options::default(),
            false,
        )
        .unwrap()
    }

    #[test]
    fn many_zip_member_headers_cannot_hide_a_later_executable() {
        let mut data = Vec::new();
        for _ in 0..MAX_SIGNATURES + 50 {
            data.extend_from_slice(&zip_with("a.txt", b"x"));
        }
        let at = data.len() as u64;
        data.extend_from_slice(&pe_stub(5000));
        let f = findings_of(&data);
        let exe = f
            .iter()
            .find(|f| f.id == "LLMMAN-PAYLOAD-EXECUTABLE")
            .expect("pe found");
        assert_eq!((exe.severity, exe.offset), (Severity::Critical, Some(at)));
        assert_eq!(f[0].severity, Severity::Critical);
        let (_t, mut file) = region(&data);
        let scan = scan_stream(&mut file, 0, None).unwrap();
        assert_eq!(scan.signatures.len(), MAX_SIGNATURES);
        assert_eq!(scan.sigs(SigKind::is_executable)[0].offset, at);
    }

    #[test]
    fn a_long_member_name_is_classified_whole_and_only_displayed_short() {
        let name = format!("{}.py", "d/".repeat(150));
        let zip = zip_with(&name, b"print(1)");
        let mut file = vec![7u8; 500];
        file.extend_from_slice(&zip);
        let (_t, mut f) = region(&file);
        let info = zip_at_end(&mut f, file.len() as u64).unwrap().expect("zip");
        assert_eq!(
            zip_finding(&info, file.len() as u64).severity,
            Severity::Critical
        );
        assert_eq!(info.names[0].chars().count(), 200);
        assert_eq!(info.code_members.len(), 1);
        // The same archive inside the region, found by its local header.
        let found = findings_of(&zip);
        let z = found
            .iter()
            .find(|f| f.id == "LLMMAN-ZIP-POLYGLOT")
            .unwrap();
        assert_eq!(z.severity, Severity::Critical);
    }

    #[test]
    fn a_benign_deflate_stream_before_a_malicious_one_hides_nothing() {
        let benign = deflate(&b"hello world ".repeat(1000));
        let evil = deflate(&pe_stub(40_000));
        let mut data = benign.clone();
        data.extend_from_slice(&evil);
        let f = findings_of(&data);
        let streams: Vec<&Finding> = f
            .iter()
            .filter(|f| f.id == "LLMMAN-PAYLOAD-COMPRESSED")
            .collect();
        assert_eq!(
            streams
                .iter()
                .map(|f| (f.offset, f.severity))
                .collect::<Vec<_>>(),
            [
                (Some(0), Severity::High),
                (Some(benign.len() as u64), Severity::Critical)
            ]
        );
        assert_eq!(f[0].severity, Severity::Critical);
    }

    #[test]
    fn deflate_streams_past_the_count_limit_are_reported_as_not_inflated() {
        let one = deflate(&[b'a'; 5000]);
        let data = one.repeat(MAX_STREAMS + 2);
        let f = findings_of(&data);
        assert_eq!(
            f.iter()
                .filter(|f| f.id == "LLMMAN-PAYLOAD-COMPRESSED")
                .count(),
            MAX_STREAMS
        );
        let p = f
            .iter()
            .find(|f| f.id == "LLMMAN-SCAN-PARTIAL")
            .expect("partial");
        assert_eq!(p.severity, Severity::High);
    }

    #[test]
    fn an_ioc_inside_a_payload_has_no_outer_file_offset_but_a_raw_one_does() {
        let mut inner = pe_stub(20_000);
        inner.extend_from_slice(b"technoarteng.com");
        let f = findings_of(&deflate(&inner));
        let ioc = f.iter().find(|f| f.id == "LLMMAN-IOC-OLLIE").unwrap();
        assert_eq!((ioc.offset, ioc.length), (None, None));
        let mut raw = vec![0u8; 64];
        raw.extend_from_slice(b"technoarteng.com");
        let f = findings_of(&raw);
        let ioc = f.iter().find(|f| f.id == "LLMMAN-IOC-OLLIE").unwrap();
        assert_eq!((ioc.offset, ioc.length), (Some(64), Some(16)));
    }
}
