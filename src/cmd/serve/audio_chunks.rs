//! Long uploads to `/v1/audio/transcriptions` on a llama-server backend.
//!
//! An upload over [`WINDOW_SECS`] is cut into chunks, each is transcribed in
//! order, and the replies are joined. Sent whole instead: a stream, any
//! `response_format` but `json` (timestamps would need an offset per chunk;
//! the backend rejects `text` here), and audio that is neither PCM WAV (cut without re-encoding)
//! nor a container `ffmpeg` converts to 16 kHz mono WAV.

use std::ops::Range;

use anyhow::Context;
use axum::body::{Body, Bytes};
use axum::http::{HeaderMap, StatusCode};
use axum::response::Response;
use reqwest::header::{CONTENT_LENGTH, TRANSFER_ENCODING};
use reqwest::Client;
use serde_json::Value;

use super::openai::{multipart_parser, part_head};
use super::relay::{post_proxied, relay};
use super::sched::ActivityGuard;
use super::{AppError, Target};
use crate::speech::wav::{u16_at, u32_at};

/// The longest audio sent in one request, in seconds. The encoder reads 30 s,
/// but on Voxtral Mini Q4_K_M (greedy, one clip in equal tiles) the transcript
/// was thin from about 20 s and lost most of the speech by 28 s, while 12 to
/// 18 s tiles kept it. No mmproj names a window, so one value serves all.
pub(super) const WINDOW_SECS: usize = 15;

/// A cut is looked for in the last this many seconds of a chunk, so that it
/// falls in a pause rather than mid-word.
const SEARCH_SECS: usize = 3;

/// The shortest chunk a cut may leave at the end: a stub makes a model invent words.
const MIN_TAIL_SECS: usize = 1;

/// A span of a second / this (20 ms) is compared for energy.
const PROBE_DIVISOR: usize = 50;

/// The longest audio that is chunked, in seconds; longer is sent whole, so a
/// request cannot fan out into thousands of chunks.
const MAX_SECS: usize = 3600;

/// What `ffmpeg` converts to.
const DECODED_RATE: u64 = 16000;

/// [`MAX_SECS`] of 16 kHz mono PCM16: the most `ffmpeg` may write.
const MAX_DECODED_BYTES: u64 = MAX_SECS as u64 * DECODED_RATE * 2;

/// The longest `fmt ` chunk body kept (`WAVE_FORMAT_EXTENSIBLE`); it is
/// copied into every chunk.
const MAX_FMT_LEN: usize = 40;

/// The lowest sample rate that is chunked, so a bogus rate cannot make millions of chunks.
const MIN_RATE: usize = 8000;

const FFMPEG_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(300);

/// A sample's width in bytes, and whether it is integer (8-bit unsigned,
/// the rest signed) or IEEE float.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Sample {
    Int(usize),
    Float(usize),
}

impl Sample {
    fn size(self) -> usize {
        let (Self::Int(n) | Self::Float(n)) = self;
        n
    }

    /// The sample at the start of `b`, as an amplitude in about -1..1.
    fn read(self, b: &[u8]) -> f32 {
        match self {
            Self::Int(n) => {
                // Left-aligned in an i32, so every width scales alike.
                let mut word = [0; 4];
                word[4 - n..].copy_from_slice(&b[..n]);
                if n == 1 {
                    word[3] ^= 0x80;
                }
                i32::from_le_bytes(word) as f32 / 2_147_483_648.0
            }
            Self::Float(4) => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            Self::Float(_) => {
                f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as f32
            }
        }
    }
}

/// A WAV file's layout, over bytes the caller keeps.
#[derive(Debug)]
struct Wav {
    /// The `fmt ` chunk body, written unchanged into every chunk.
    fmt: Vec<u8>,
    rate: u32,
    channels: usize,
    sample: Sample,
    /// Bytes per frame (one sample of every channel).
    block: usize,
    /// The sample bytes, a whole number of frames.
    data: Range<usize>,
}

impl Wav {
    /// The layout of an uncompressed WAV (integer PCM or IEEE float, also as
    /// `WAVE_FORMAT_EXTENSIBLE`); `None` for anything else. A `data` length
    /// past the end (or 0xFFFFFFFF, as a stream writes) runs to the end.
    fn parse(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
            return None;
        }
        let mut wav: Option<Self> = None;
        let mut pos = 12;
        while bytes.len().checked_sub(pos)? >= 8 {
            let id = &bytes[pos..pos + 4];
            let declared = u32_at(bytes, pos + 4) as usize;
            let body = pos + 8;
            let avail = bytes.len() - body;
            if id == b"data" {
                let mut wav = wav?;
                let len = declared.min(avail);
                wav.data = body..body + len - len % wav.block;
                return Some(wav);
            }
            if declared > avail {
                return None;
            }
            if id == b"fmt " {
                wav = Some(Self::from_fmt(&bytes[body..body + declared])?);
            }
            pos = body + declared + (declared & 1);
        }
        None
    }

    /// The layout a `fmt ` chunk body describes, with no data yet.
    fn from_fmt(body: &[u8]) -> Option<Self> {
        if !(16..=MAX_FMT_LEN).contains(&body.len()) {
            return None;
        }
        let mut tag = u16_at(body, 0);
        let channels = usize::from(u16_at(body, 2));
        let block = usize::from(u16_at(body, 12));
        if tag == 0xFFFE {
            // The sub-format GUID starts with the real tag.
            if body.len() < 26 {
                return None;
            }
            tag = u16_at(body, 24);
        }
        if channels == 0 || block == 0 || block % channels != 0 {
            return None;
        }
        let sample = match (tag, block / channels) {
            (1, n @ 1..=4) => Sample::Int(n),
            (3, n @ (4 | 8)) => Sample::Float(n),
            _ => return None,
        };
        let rate = u32_at(body, 4);
        (rate > 0).then(|| Self {
            fmt: body.to_vec(),
            rate,
            channels,
            sample,
            block,
            data: 0..0,
        })
    }

    fn frames(&self) -> usize {
        self.data.len() / self.block
    }

    /// Whether the audio is long enough to cut, and not too long to.
    fn is_chunked(&self) -> bool {
        is_chunked(self.frames(), self.rate as usize)
    }

    /// Mean square of the samples of frame `i` of `bytes` (the file this
    /// was parsed from).
    fn energy(&self, bytes: &[u8], i: usize) -> f32 {
        let at = self.data.start + i * self.block;
        let size = self.sample.size();
        let sum: f32 = (0..self.channels)
            .map(|c| {
                let v = self.sample.read(&bytes[at + c * size..]);
                v * v
            })
            .sum();
        sum / self.channels as f32
    }

    /// A WAV file of frames `range` of `bytes`, with this file's format.
    fn chunk(&self, bytes: &[u8], range: Range<usize>) -> Vec<u8> {
        let data = &bytes
            [self.data.start + range.start * self.block..self.data.start + range.end * self.block];
        let fmt_pad = self.fmt.len() & 1;
        let data_pad = data.len() & 1;
        let riff = 4 + 8 + self.fmt.len() + fmt_pad + 8 + data.len() + data_pad;
        let mut out = Vec::with_capacity(riff + 8);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(riff as u32).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&(self.fmt.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.fmt);
        out.resize(out.len() + fmt_pad, 0);
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(data);
        out.resize(out.len() + data_pad, 0);
        out
    }
}

/// Whether `frames` at `rate` last over [`WINDOW_SECS`] and up to [`MAX_SECS`],
/// at a `rate` of at least [`MIN_RATE`] (so a bogus one cannot make millions of chunks).
fn is_chunked(frames: usize, rate: usize) -> bool {
    rate >= MIN_RATE && frames > WINDOW_SECS * rate && frames <= MAX_SECS * rate
}

/// The frame boundaries `[0, .., total]` that cut `total` frames at `rate`
/// into chunks of at most [`WINDOW_SECS`]. Each cut is the middle of the
/// quietest span (by `energy` of a frame) in the last [`SEARCH_SECS`] before
/// the chunk is full, the latest if several tie, and leaves at least
/// [`MIN_TAIL_SECS`] behind it.
fn cut_points(total: usize, rate: usize, energy: impl Fn(usize) -> f32) -> Vec<usize> {
    let (window, search, min_tail) = (WINDOW_SECS * rate, SEARCH_SECS * rate, MIN_TAIL_SECS * rate);
    let probe = (rate / PROBE_DIVISOR).max(1);
    let step = (probe / 2).max(1);
    let mut cuts = vec![0];
    let mut start = 0;
    while total - start > window {
        let limit = start + window.min(total - start - min_tail);
        let lo = limit.saturating_sub(search).max(start + 1);
        let mut cut = limit;
        let mut quietest = f32::INFINITY;
        let mut pos = lo;
        while pos + probe <= limit {
            let e: f32 = (pos..pos + probe).map(&energy).sum();
            if e <= quietest {
                quietest = e;
                cut = pos + probe / 2;
            }
            pos += step;
        }
        cuts.push(cut);
        start = cut;
    }
    cuts.push(total);
    cuts
}

/// Whether `bytes` start like a container `ffmpeg` is asked to convert.
fn is_audio_container(bytes: &[u8]) -> bool {
    let head = |n: usize| bytes.get(..n).unwrap_or_default();
    head(3) == b"ID3"
        || head(4) == b"OggS"
        || head(4) == b"fLaC"
        || head(4) == [0x1A, 0x45, 0xDF, 0xA3]
        || bytes.get(4..8) == Some(b"ftyp")
        // an MPEG audio or ADTS AAC frame sync
        || (bytes.len() >= 2 && bytes[0] == 0xFF && bytes[1] & 0xE0 == 0xE0)
        // a RIFF/WAVE that is not PCM (ADPCM, a-law, ...)
        || (head(4) == b"RIFF" && bytes.get(8..12) == Some(b"WAVE"))
}

/// `bytes` as 16 kHz mono PCM16 WAV through `ffmpeg`; `None` if there is no
/// `ffmpeg`, it cannot read them, or the audio is longer than [`MAX_DECODED_BYTES`].
async fn ffmpeg_wav(bytes: &[u8]) -> Option<Vec<u8>> {
    let mut seed = [0u8; 4];
    crate::auth::fill_random(&mut seed).ok()?;
    let dir = std::env::temp_dir().join(format!(
        "llmman-stt-{}-{:08x}",
        std::process::id(),
        u32::from_le_bytes(seed)
    ));
    // Built first so a cancellation during the create still removes the directory.
    let cleanup = RemoveDirOnDrop(dir.clone());
    let mut builder = tokio::fs::DirBuilder::new();
    #[cfg(unix)]
    builder.mode(0o700);
    if let Err(e) = builder.create(&dir).await {
        if e.kind() == std::io::ErrorKind::AlreadyExists {
            // not ours to remove
            std::mem::forget(cleanup);
        }
        return None;
    }
    let (src, dst) = (dir.join("in.bin"), dir.join("out.wav"));
    tokio::fs::write(&src, bytes).await.ok()?;
    let mut cmd = tokio::process::Command::new("ffmpeg");
    cmd.args(["-nostdin", "-loglevel", "error", "-y", "-i"])
        .arg(&src)
        .args(["-vn", "-map", "0:a:0", "-ac", "1", "-ar"])
        .arg(DECODED_RATE.to_string())
        .args(["-c:a", "pcm_s16le", "-fs"])
        .arg(MAX_DECODED_BYTES.to_string())
        .args(["-f", "wav"])
        .arg(&dst)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .kill_on_drop(true);
    let status = tokio::time::timeout(FFMPEG_TIMEOUT, cmd.status())
        .await
        .ok()?
        .ok()?;
    // `-fs` stops at the first packet that reaches the limit, so a file at
    // or past it was cut short.
    if !status.success() || tokio::fs::metadata(&dst).await.ok()?.len() >= MAX_DECODED_BYTES {
        return None;
    }
    tokio::fs::read(&dst).await.ok()
}

/// Removes the directory when dropped, including when the request is cancelled
/// (and if it was never created).
struct RemoveDirOnDrop(std::path::PathBuf);

impl Drop for RemoveDirOnDrop {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// An upload longer than [`WINDOW_SECS`], ready to be sent in chunks.
pub(super) struct LongAudio {
    boundary: String,
    /// The form's parts as `(head, data)` in request order, `None` standing
    /// in for the audio.
    parts: Vec<Option<(Vec<u8>, Vec<u8>)>>,
    /// WAV of the whole upload, and its layout.
    audio: Vec<u8>,
    wav: Wav,
    /// Frame ranges, one per chunk.
    chunks: Vec<Range<usize>>,
    /// The [`DEFAULTS`] the form does not set.
    defaults: Vec<(&'static str, &'static str)>,
}

/// Fields each chunk gets unless the form sets them. Greedy `temperature`:
/// at the backend's default sampling the same audio came back with 3 to 25
/// words run to run. `reasoning_effort` none: a reasoning model could open
/// its thinking channel on a chunk and loop until the token limit.
const DEFAULTS: [(&str, &str); 2] = [("temperature", "0"), ("reasoning_effort", "none")];

impl LongAudio {
    /// The request for chunk `i`: the upload's own form with the audio
    /// replaced by that chunk, as a WAV.
    fn body(&self, i: usize) -> Bytes {
        let chunk = self.wav.chunk(&self.audio, self.chunks[i].clone());
        let mut out = Vec::with_capacity(chunk.len() + 1024);
        let mut add = |head: &[u8], data: &[u8]| {
            out.extend_from_slice(head);
            out.extend_from_slice(data);
            out.extend_from_slice(b"\r\n");
        };
        for part in &self.parts {
            match part {
                Some((head, data)) => add(head, data),
                None => {
                    let disposition =
                        format!("form-data; name=\"file\"; filename=\"chunk-{}.wav\"", i + 1);
                    let head =
                        part_head(&self.boundary, disposition.as_bytes(), Some(b"audio/wav"));
                    add(&head, &chunk);
                }
            }
        }
        for (name, value) in &self.defaults {
            let disposition = format!("form-data; name=\"{name}\"");
            add(
                &part_head(&self.boundary, disposition.as_bytes(), None),
                value.as_bytes(),
            );
        }
        out.extend_from_slice(format!("--{}--\r\n", self.boundary).as_bytes());
        Bytes::from(out)
    }
}

/// The chunks of a transcription request, or `None` if it goes to the
/// backend as it came: not a recognisable audio upload, a stream, a reply
/// format that is not chunked, or audio of at most [`WINDOW_SECS`] or over [`MAX_SECS`].
pub(super) async fn plan(body: &Bytes, headers: &HeaderMap) -> Option<LongAudio> {
    let (boundary, mut multipart) = multipart_parser(body, headers)?;
    let mut parts = Vec::new();
    let mut file: Option<Vec<u8>> = None;
    let mut defaults = DEFAULTS.to_vec();
    while let Some(mut field) = multipart.next_field().await.ok()? {
        if (field.headers().keys()).any(|k| k != "content-disposition" && k != "content-type") {
            return None;
        }
        let disposition = field.headers().get("content-disposition")?.clone();
        let content_type = field.headers().get("content-type").cloned();
        let name = field.name().map(str::to_string);
        defaults.retain(|(k, _)| Some(*k) != name.as_deref());
        let mut data = Vec::new();
        while let Some(chunk) = field.chunk().await.ok()? {
            data.extend_from_slice(&chunk);
        }
        match name.as_deref() {
            Some("file") => {
                if file.replace(data).is_some() {
                    return None;
                }
                parts.push(None);
                continue;
            }
            Some("stream") if data.trim_ascii() == b"true" => return None,
            Some("response_format")
                if !matches!(std::str::from_utf8(&data).map(str::trim), Ok("" | "json")) =>
            {
                return None
            }
            _ => {}
        }
        let head = part_head(
            &boundary,
            disposition.as_bytes(),
            content_type.as_ref().map(|t| t.as_bytes()),
        );
        parts.push(Some((head, data)));
    }
    let upload = file?;
    let (audio, wav) = match Wav::parse(&upload) {
        Some(wav) => (upload, wav),
        None if is_audio_container(&upload) => {
            let audio = ffmpeg_wav(&upload).await?;
            let wav = Wav::parse(&audio)?;
            (audio, wav)
        }
        None => return None,
    };
    if !wav.is_chunked() {
        return None;
    }
    let cuts = cut_points(wav.frames(), wav.rate as usize, |i| wav.energy(&audio, i));
    let chunks = cuts.windows(2).map(|w| w[0]..w[1]).collect();
    Some(LongAudio {
        boundary,
        parts,
        audio,
        wav,
        chunks,
        defaults,
    })
}

/// `texts` as one transcript: each trimmed, empty ones dropped, a single
/// space between.
fn join_texts<S: AsRef<str>>(texts: impl IntoIterator<Item = S>) -> String {
    let mut out = String::new();
    for text in texts {
        let text = text.as_ref().trim();
        if text.is_empty() {
            continue;
        }
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(text);
    }
    out
}

/// Adds the numbers of `from` into `into`, through nested objects; other
/// values (`"type": "tokens"`) stay as `into` has them, and a key only
/// `from` has is taken.
fn add_usage(into: &mut Value, from: &Value) {
    if into.is_null() {
        *into = from.clone();
        return;
    }
    match (into, from) {
        (Value::Number(a), Value::Number(b)) => {
            let sum = match (a.as_u64(), b.as_u64()) {
                (Some(x), Some(y)) => Some(x.saturating_add(y).into()),
                _ => serde_json::Number::from_f64(
                    a.as_f64().unwrap_or_default() + b.as_f64().unwrap_or_default(),
                ),
            };
            if let Some(sum) = sum {
                *a = sum;
            }
        }
        (Value::Object(a), Value::Object(b)) => {
            for (key, value) in b {
                add_usage(a.entry(key).or_insert(Value::Null), value);
            }
        }
        _ => {}
    }
}

/// The reply to the whole request from the JSON replies to its chunks: the
/// first one with `text` joined and `usage` summed. `Err` names a reply
/// that is not JSON or has no `text`.
fn merge_json(replies: &[Bytes]) -> Result<Bytes, String> {
    let mut replies = replies
        .iter()
        .enumerate()
        .map(|(i, raw)| {
            let reply: Value = serde_json::from_slice(raw)
                .map_err(|e| format!("chunk {} of the transcription is not JSON: {e}", i + 1))?;
            if !reply["text"].is_string() {
                return Err(format!(
                    "chunk {} of the transcription has no \"text\"",
                    i + 1
                ));
            }
            Ok(reply)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let text = join_texts(replies.iter().filter_map(|r| r["text"].as_str()));
    let (merged, rest) = replies.split_first_mut().ok_or("no chunks")?;
    for usage in rest.iter().filter_map(|r| r.get("usage")) {
        add_usage(&mut merged["usage"], usage);
    }
    merged["text"] = text.into();
    serde_json::to_vec(merged)
        .map(Bytes::from)
        .map_err(|e| e.to_string())
}

/// Sends the chunks of `long` to `route` on `target` one after another and
/// answers with the one transcript. A chunk the backend refuses ends it:
/// that reply goes back unchanged.
pub(super) async fn transcribe(
    client: &Client,
    target: &Target,
    route: &str,
    headers: &HeaderMap,
    long: LongAudio,
    activity: ActivityGuard,
) -> Result<Response, AppError> {
    eprintln!(
        "[llmman] transcription audio is over {WINDOW_SECS} s: sent as {} chunks",
        long.chunks.len()
    );
    let mut replies = Vec::with_capacity(long.chunks.len());
    let mut head = None;
    for i in 0..long.chunks.len() {
        let resp = post_proxied(client, target, route, headers, long.body(i)).await?;
        if !resp.status().is_success() {
            return Ok(relay(resp, activity));
        }
        head.get_or_insert_with(|| (resp.status(), resp.headers().clone()));
        replies.push(
            resp.bytes()
                .await
                .context("read inference backend response")?,
        );
    }
    drop(activity);
    let body = merge_json(&replies).map_err(|e| AppError::status(StatusCode::BAD_GATEWAY, e))?;
    let (status, reply_headers) = head.context("no chunks")?;
    let mut resp = Response::new(Body::from(body));
    *resp.status_mut() = status;
    *resp.headers_mut() = reply_headers;
    resp.headers_mut().remove(CONTENT_LENGTH);
    resp.headers_mut().remove(TRANSFER_ENCODING);
    Ok(resp)
}

#[cfg(test)]
mod tests {
    use super::super::test_support::{multipart_parts, multipart_upload, Part, BOUNDARY};
    use super::*;

    const RATE: u32 = 8000;

    fn riff(fmt: &[u8], data: &[u8]) -> Vec<u8> {
        let mut out = b"RIFF".to_vec();
        out.extend_from_slice(&((4 + 8 + fmt.len() + 8 + data.len()) as u32).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&(fmt.len() as u32).to_le_bytes());
        out.extend_from_slice(fmt);
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(data);
        out
    }

    /// `secs` of a 440 Hz tone as a PCM16 mono WAV, with `gaps` (start s,
    /// length s) silent.
    fn tone(secs: usize, rate: u32, gaps: &[(f64, f64)]) -> Vec<u8> {
        let pcm: Vec<f32> = (0..secs * rate as usize)
            .map(|i| {
                let t = i as f64 / f64::from(rate);
                if gaps.iter().any(|(at, len)| t >= *at && t < at + len) {
                    0.0
                } else {
                    (f64::sin(t * 440.0 * std::f64::consts::TAU) * 0.4) as f32
                }
            })
            .collect();
        crate::mediagen::encode::wav(&pcm, 1, rate as i32)
    }

    fn samples_of(wav: &[u8]) -> Vec<i16> {
        let data = Wav::parse(wav).unwrap().data;
        let (pairs, _) = wav[data].as_chunks::<2>();
        pairs.iter().map(|b| i16::from_le_bytes(*b)).collect()
    }

    /// The layout of `file` and the cuts `plan` makes in it.
    fn cuts_of(file: &[u8]) -> (Wav, Vec<usize>) {
        let wav = Wav::parse(file).unwrap();
        let cuts = cut_points(wav.frames(), wav.rate as usize, |i| wav.energy(file, i));
        (wav, cuts)
    }

    #[test]
    fn a_split_wav_keeps_every_sample_and_has_valid_headers() {
        let file = tone(70, RATE, &[]);
        let (wav, cuts) = cuts_of(&file);
        assert_eq!((wav.rate, wav.channels), (RATE, 1));
        assert!(cuts.len() >= 4, "{cuts:?}");
        let mut joined = Vec::new();
        for w in cuts.windows(2) {
            let chunk = wav.chunk(&file, w[0]..w[1]);
            assert_eq!(Wav::parse(&chunk).unwrap().frames(), w[1] - w[0]);
            assert_eq!(u32_at(&chunk, 4) as usize + 8, chunk.len());
            joined.extend(samples_of(&chunk));
        }
        assert_eq!(joined, samples_of(&file));
    }

    #[test]
    fn the_cut_is_the_quietest_point_before_the_window_is_full() {
        // a pause 1.2 s before the end of the window, inside the 3 s search
        let gap = (WINDOW_SECS as f64 - 1.2, 0.2);
        let (_, cuts) = cuts_of(&tone(WINDOW_SECS + 12, RATE, &[gap]));
        assert_eq!(cuts.len(), 3, "{cuts:?}");
        let at = cuts[1] as f64 / f64::from(RATE);
        assert!(at >= gap.0 && at <= gap.0 + gap.1, "cut at {at} s");
    }

    #[test]
    fn a_gap_past_the_search_range_is_not_used() {
        let gap = (WINDOW_SECS as f64 - 6.0, 0.5);
        let (_, cuts) = cuts_of(&tone(WINDOW_SECS + 12, RATE, &[gap]));
        let at = cuts[1] as f64 / f64::from(RATE);
        assert!(
            at > (WINDOW_SECS - SEARCH_SECS) as f64 && at <= WINDOW_SECS as f64,
            "{at}"
        );
    }

    #[test]
    fn chunks_are_within_the_window_and_leave_no_stub() {
        let rate = RATE as usize;
        // a total just over the window leaves the tail as the stub to avoid
        for extra in [1, 123, rate / 2, rate] {
            for secs in [WINDOW_SECS, 2 * WINDOW_SECS, 3 * WINDOW_SECS, 200] {
                let total = secs * rate + extra;
                let cuts = cut_points(total, rate, |i| (i % 97) as f32);
                assert_eq!((cuts[0], *cuts.last().unwrap()), (0, total), "{secs}");
                for w in cuts.windows(2) {
                    assert!(
                        w[1] > w[0] && w[1] - w[0] <= WINDOW_SECS * rate,
                        "{secs}: {cuts:?}"
                    );
                }
                let tail = cuts[cuts.len() - 1] - cuts[cuts.len() - 2];
                assert!(tail >= MIN_TAIL_SECS * rate, "{secs}+{extra}: tail {tail}");
                let spans = cuts.len() - 1;
                assert_eq!(spans, total.div_ceil(WINDOW_SECS * rate), "{secs}");
            }
        }
    }

    #[test]
    fn a_flat_signal_is_cut_at_the_latest_point() {
        let cuts = cut_points(60 * 100, 100, |_| 0.25);
        let limit = WINDOW_SECS * 100;
        assert!(cuts[1] <= limit && cuts[1] > limit - 10, "{cuts:?}");
    }

    #[test]
    fn other_wav_encodings_are_split_whole_frames_at_a_time() {
        // stereo 24-bit
        let frames = 40 * RATE as usize;
        let mut data = Vec::new();
        for i in 0..frames {
            for c in 0..2u8 {
                let v = (i as i32 % 1000) * 300 + i32::from(c);
                data.extend_from_slice(&v.to_le_bytes()[..3]);
            }
        }
        let mut fmt = Vec::new();
        fmt.extend_from_slice(&1u16.to_le_bytes());
        fmt.extend_from_slice(&2u16.to_le_bytes());
        fmt.extend_from_slice(&RATE.to_le_bytes());
        fmt.extend_from_slice(&(RATE * 6).to_le_bytes());
        fmt.extend_from_slice(&6u16.to_le_bytes());
        fmt.extend_from_slice(&24u16.to_le_bytes());
        let file = riff(&fmt, &data);
        let wav = Wav::parse(&file).unwrap();
        assert_eq!(
            (wav.channels, wav.sample, wav.frames()),
            (2, Sample::Int(3), frames)
        );
        let chunk = wav.chunk(&file, 10..25);
        let inner = Wav::parse(&chunk).unwrap();
        assert_eq!(inner.fmt, fmt);
        assert_eq!(&chunk[inner.data.clone()], &data[10 * 6..25 * 6]);

        // float32 mono, as WAVE_FORMAT_EXTENSIBLE
        let mut ext = Vec::new();
        ext.extend_from_slice(&0xFFFEu16.to_le_bytes());
        ext.extend_from_slice(&1u16.to_le_bytes());
        ext.extend_from_slice(&RATE.to_le_bytes());
        ext.extend_from_slice(&(RATE * 4).to_le_bytes());
        ext.extend_from_slice(&4u16.to_le_bytes());
        ext.extend_from_slice(&32u16.to_le_bytes());
        ext.extend_from_slice(&22u16.to_le_bytes());
        ext.extend_from_slice(&32u16.to_le_bytes());
        ext.extend_from_slice(&4u32.to_le_bytes());
        ext.extend_from_slice(&3u16.to_le_bytes());
        ext.extend_from_slice(&[0; 14]);
        let floats: Vec<u8> = [0.5f32, -0.5]
            .iter()
            .flat_map(|f| f.to_le_bytes())
            .collect();
        let wav = Wav::parse(&riff(&ext, &floats)).unwrap();
        assert_eq!((wav.sample, wav.frames()), (Sample::Float(4), 2));
    }

    #[test]
    fn samples_read_as_amplitudes_whatever_their_width() {
        let amp = |sample: Sample, b: &[u8]| sample.read(b);
        assert_eq!(amp(Sample::Int(1), &[128]), 0.0);
        assert_eq!(amp(Sample::Int(1), &[0]), -1.0);
        assert_eq!(amp(Sample::Int(2), &[0x00, 0xC0]), -0.5);
        assert_eq!(amp(Sample::Int(3), &[0, 0, 0x40]), 0.5);
        assert_eq!(amp(Sample::Int(3), &[0xFF, 0xFF, 0xFF]), -1.0 / 8_388_608.0);
        assert_eq!(amp(Sample::Int(4), &[0, 0, 0, 0x80]), -1.0);
        assert_eq!(amp(Sample::Float(4), &0.25f32.to_le_bytes()), 0.25);
        assert_eq!(amp(Sample::Float(8), &(-0.25f64).to_le_bytes()), -0.25);
    }

    #[test]
    fn what_is_not_uncompressed_wav_is_not_parsed() {
        assert!(Wav::parse(b"").is_none());
        assert!(Wav::parse(b"ID3\x04 not a wav").is_none());
        // ADPCM
        let mut fmt = vec![0u8; 16];
        fmt[0] = 2;
        fmt[2] = 1;
        fmt[4..8].copy_from_slice(&RATE.to_le_bytes());
        fmt[12] = 1;
        assert!(Wav::parse(&riff(&fmt, &[0; 8])).is_none());
        // no fmt chunk before data
        let file = tone(1, RATE, &[]);
        let mut no_fmt = file[..12].to_vec();
        no_fmt.extend_from_slice(&file[36..]);
        assert!(Wav::parse(&no_fmt).is_none());
        // a truncated header
        assert!(Wav::parse(&file[..30]).is_none());
    }

    #[test]
    fn a_fmt_chunk_over_the_limit_is_not_parsed() {
        let fmt = |len: usize| {
            let mut fmt = vec![0u8; len];
            fmt[..2].copy_from_slice(&1u16.to_le_bytes());
            fmt[2..4].copy_from_slice(&1u16.to_le_bytes());
            fmt[4..8].copy_from_slice(&RATE.to_le_bytes());
            fmt[12..14].copy_from_slice(&2u16.to_le_bytes());
            fmt
        };
        let wav = Wav::parse(&riff(&fmt(MAX_FMT_LEN), &[0; 8])).unwrap();
        assert_eq!(wav.fmt.len(), MAX_FMT_LEN);
        assert!(Wav::parse(&riff(&fmt(MAX_FMT_LEN + 1), &[0; 8])).is_none());
        assert!(Wav::parse(&riff(&fmt(4096), &[0; 8])).is_none());
    }

    #[test]
    fn only_audio_between_the_window_and_the_limit_is_chunked() {
        let rate = MIN_RATE;
        assert!(!is_chunked(WINDOW_SECS * rate, rate));
        assert!(is_chunked(WINDOW_SECS * rate + 1, rate));
        assert!(is_chunked(MAX_SECS * rate, rate));
        assert!(!is_chunked(MAX_SECS * rate + 1, rate));
        assert!(!is_chunked(MAX_SECS * 100, 100));
        assert_eq!(MAX_DECODED_BYTES, 3600 * 16_000 * 2);
    }

    #[tokio::test]
    async fn a_wav_over_the_limit_is_sent_whole() {
        // 8-bit mono at the lowest chunked rate: just over MAX_SECS is ~29 MB
        let frames = MAX_SECS * MIN_RATE + 1;
        let mut fmt = vec![0u8; 16];
        fmt[..2].copy_from_slice(&1u16.to_le_bytes());
        fmt[2..4].copy_from_slice(&1u16.to_le_bytes());
        fmt[4..8].copy_from_slice(&RATE.to_le_bytes());
        fmt[12..14].copy_from_slice(&1u16.to_le_bytes());
        fmt[14..16].copy_from_slice(&8u16.to_le_bytes());
        let mut file = riff(&fmt, &vec![128; frames]);
        let wav = Wav::parse(&file).unwrap();
        assert_eq!(wav.frames(), frames);
        assert!(!wav.is_chunked());
        let (body, headers) = form(&file, &[]);
        assert!(plan(&body, &headers).await.is_none());
        // one frame less is planned
        file.truncate(file.len() - 1);
        let size = u32::try_from(file.len() - 8).unwrap();
        file[4..8].copy_from_slice(&size.to_le_bytes());
        let data_len = u32::try_from(frames - 1).unwrap();
        file[40..44].copy_from_slice(&data_len.to_le_bytes());
        let (body, headers) = form(&file, &[]);
        assert!(plan(&body, &headers).await.is_some());
    }

    #[test]
    fn the_cleanup_guard_removes_a_directory_and_tolerates_a_missing_one() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("work");
        drop(RemoveDirOnDrop(path.clone()));
        std::fs::create_dir(&path).unwrap();
        std::fs::write(path.join("in.bin"), b"x").unwrap();
        drop(RemoveDirOnDrop(path.clone()));
        assert!(!path.exists());
    }

    #[test]
    fn a_streamed_header_runs_to_the_end_of_the_input() {
        let mut file = tone(1, RATE, &[]);
        file.push(0); // half a frame
        file[40..44].copy_from_slice(&u32::MAX.to_le_bytes());
        let wav = Wav::parse(&file).unwrap();
        assert_eq!(wav.frames(), RATE as usize);
    }

    #[test]
    fn containers_are_recognised_by_their_first_bytes() {
        for head in [
            &b"ID3\x04\0\0"[..],
            b"OggS\0\x02",
            b"fLaC\0\0",
            &[0x1A, 0x45, 0xDF, 0xA3, 0x9F],
            b"\0\0\0\x20ftypM4A ",
            &[0xFF, 0xFB, 0x90, 0x00],
            &[0xFF, 0xF1, 0x50, 0x80],
        ] {
            assert!(is_audio_container(head), "{head:?}");
        }
        for head in [
            &b"{\"a\":1}"[..],
            b"",
            b"\xFF",
            b"hello world",
            &[0xFF, 0x00],
        ] {
            assert!(!is_audio_container(head), "{head:?}");
        }
    }

    #[test]
    fn transcripts_are_joined_by_one_space() {
        assert_eq!(join_texts(["a b", " c.\n", "", "d"]), "a b c. d");
        assert_eq!(join_texts(Vec::<&str>::new()), "");
        assert_eq!(join_texts(["only"]), "only");
    }

    fn reply(text: &str, usage: serde_json::Value) -> Bytes {
        Bytes::from(
            serde_json::json!({"type": "transcript.text.done", "text": text, "usage": usage})
                .to_string(),
        )
    }

    #[test]
    fn json_replies_merge_into_one_with_summed_usage() {
        let usage = |i, o| {
            serde_json::json!({
                "type": "tokens", "input_tokens": i, "output_tokens": o, "total_tokens": i + o,
                "input_token_details": {"text_tokens": 10, "audio_tokens": i - 10},
            })
        };
        let merged = merge_json(&[
            reply("one two", usage(300, 5)),
            reply("three", usage(250, 2)),
            reply(" four", usage(100, 1)),
        ])
        .unwrap();
        let merged: serde_json::Value = serde_json::from_slice(&merged).unwrap();
        assert_eq!(merged["type"], "transcript.text.done");
        assert_eq!(merged["text"], "one two three four");
        assert_eq!(merged["usage"]["type"], "tokens");
        assert_eq!(merged["usage"]["input_tokens"], 650);
        assert_eq!(merged["usage"]["output_tokens"], 8);
        assert_eq!(merged["usage"]["total_tokens"], 658);
        assert_eq!(merged["usage"]["input_token_details"]["text_tokens"], 30);
        assert_eq!(merged["usage"]["input_token_details"]["audio_tokens"], 620);
    }

    #[test]
    fn usage_sums_do_not_overflow_and_a_later_usage_is_taken_when_the_first_has_none() {
        let big = serde_json::json!({"n": u64::MAX, "seconds": 1.5});
        let merged = merge_json(&[
            Bytes::from(r#"{"text":"a"}"#),
            reply("b", big.clone()),
            reply("c", big),
        ])
        .unwrap();
        let merged: serde_json::Value = serde_json::from_slice(&merged).unwrap();
        assert_eq!(merged["usage"]["n"], u64::MAX);
        assert_eq!(merged["usage"]["seconds"], 3.0);
    }

    #[test]
    fn a_json_reply_without_text_is_an_error_not_a_partial_transcript() {
        let ok = reply("x", serde_json::json!({}));
        for bad in ["not json", r#"{"error":"boom"}"#, r#"{"text":3}"#] {
            let err = merge_json(&[ok.clone(), Bytes::from(bad)]).unwrap_err();
            assert!(err.contains("chunk 2"), "{err}");
        }
        // a reply with no usage at all merges too
        let bare = Bytes::from(r#"{"text":"y"}"#);
        let merged = merge_json(&[bare.clone(), bare]).unwrap();
        assert_eq!(&merged[..], br#"{"text":"y y"}"#);
    }

    fn form(audio: &[u8], extra: &[(&'static str, &'static str)]) -> (Bytes, HeaderMap) {
        let mut parts: Vec<Part> = vec![
            ("model", None, b"m"),
            ("file", Some(("voice.wav", "audio/wav")), audio),
        ];
        for (k, v) in extra {
            parts.push((k, None, v.as_bytes()));
        }
        multipart_upload(&parts)
    }

    #[tokio::test]
    async fn a_long_upload_is_planned_as_ordered_chunks_of_the_same_form() {
        let file = tone(70, RATE, &[]);
        let (body, headers) = form(
            &file,
            &[("prompt", "Transcribe."), ("response_format", "json")],
        );
        let long = plan(&body, &headers).await.unwrap();
        assert_eq!(long.chunks.len(), 5);
        let mut joined = Vec::new();
        for i in 0..long.chunks.len() {
            let chunk_body = long.body(i);
            let parts = multipart_parts(&chunk_body, &headers).await;
            let names: Vec<_> = parts.iter().map(|p| p.0.as_str()).collect();
            assert_eq!(
                names,
                [
                    "model",
                    "file",
                    "prompt",
                    "response_format",
                    "temperature",
                    "reasoning_effort"
                ]
            );
            assert_eq!(parts[4].3, b"0");
            assert_eq!(parts[5].3, b"none");
            assert_eq!(parts[0].3, b"m");
            assert_eq!(parts[2].3, b"Transcribe.");
            assert_eq!(parts[1].2.as_deref(), Some("audio/wav"));
            joined.extend(samples_of(&parts[1].3));
        }
        assert_eq!(joined, samples_of(&file));
    }

    #[tokio::test]
    async fn a_default_the_client_set_is_kept() {
        let (body, headers) = form(
            &tone(40, RATE, &[]),
            &[("temperature", "0.7"), ("reasoning_effort", "high")],
        );
        let long = plan(&body, &headers).await.unwrap();
        let chunk_body = long.body(0);
        let parts = multipart_parts(&chunk_body, &headers).await;
        for (name, value) in [("temperature", "0.7"), ("reasoning_effort", "high")] {
            let set: Vec<_> = parts.iter().filter(|p| p.0 == name).collect();
            assert_eq!(set.len(), 1, "{name}");
            assert_eq!(set[0].3, value.as_bytes());
        }
        let (body, headers) = form(&tone(40, RATE, &[]), &[("temperature", "0.7")]);
        let long = plan(&body, &headers).await.unwrap();
        let parts = multipart_parts(&long.body(0), &headers).await;
        assert!(parts
            .iter()
            .any(|p| p.0 == "reasoning_effort" && p.3 == b"none"));
    }

    #[tokio::test]
    async fn the_upload_is_held_once() {
        let file = tone(40, RATE, &[]);
        let (body, headers) = form(&file, &[("prompt", "p")]);
        let long = plan(&body, &headers).await.unwrap();
        let held: usize = long
            .parts
            .iter()
            .flatten()
            .map(|(h, d)| h.len() + d.len())
            .sum();
        assert!(held < 1024, "{held}");
        assert_eq!(long.audio.len(), file.len());
    }

    #[tokio::test]
    async fn anything_else_is_left_for_the_backend_as_it_came() {
        let long_wav = tone(WINDOW_SECS + 12, RATE, &[]);
        let short_wav = tone(WINDOW_SECS, RATE, &[]);
        let slow_wav = tone(WINDOW_SECS + 12, 100, &[]);
        let cases: Vec<(&str, (Bytes, HeaderMap))> = vec![
            ("at the window", form(&short_wav, &[])),
            ("a bogus sample rate", form(&slow_wav, &[])),
            ("a stream", form(&long_wav, &[("stream", "true")])),
            ("srt", form(&long_wav, &[("response_format", "srt")])),
            (
                "verbose_json",
                form(&long_wav, &[("response_format", "verbose_json")]),
            ),
            ("vtt", form(&long_wav, &[("response_format", "vtt")])),
            ("text", form(&long_wav, &[("response_format", "text")])),
            ("not audio", form(b"hello, this is not audio", &[])),
            ("empty", form(b"", &[])),
        ];
        for (what, (body, headers)) in cases {
            assert!(plan(&body, &headers).await.is_none(), "{what}");
        }
        // none of those is a reason to refuse a plain long upload
        for extra in [
            &[][..],
            &[("response_format", "json")],
            &[("stream", "false")],
        ] {
            let (body, headers) = form(&long_wav, extra);
            assert!(plan(&body, &headers).await.is_some(), "{extra:?}");
        }
        // no file, two files, not multipart, a part with extra headers
        let (body, headers) = multipart_upload(&[("model", None, b"m")]);
        assert!(plan(&body, &headers).await.is_none());
        let (body, headers) = multipart_upload(&[
            ("file", Some(("a.wav", "audio/wav")), &long_wav),
            ("file", Some(("b.wav", "audio/wav")), &long_wav),
        ]);
        assert!(plan(&body, &headers).await.is_none());
        let json = HeaderMap::new();
        assert!(plan(&Bytes::from_static(b"{}"), &json).await.is_none());
        let (_, headers) = form(&long_wav, &[]);
        let odd = format!(
            "--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"file\"\r\nX-Extra: 1\r\n\r\nabc\r\n--{BOUNDARY}--\r\n"
        );
        assert!(plan(&Bytes::from(odd), &headers).await.is_none());
    }

    /// Skipped where there is no `ffmpeg`.
    #[tokio::test]
    async fn a_long_flac_upload_is_converted_and_chunked() {
        if !crate::mediagen::encode::has_ffmpeg() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let (src, dst) = (dir.path().join("in.wav"), dir.path().join("out.flac"));
        std::fs::write(&src, tone(65, 16_000, &[])).unwrap();
        let status = std::process::Command::new("ffmpeg")
            .args(["-nostdin", "-loglevel", "error", "-y", "-i"])
            .arg(&src)
            .arg(&dst)
            .status()
            .unwrap();
        assert!(status.success());
        let flac = std::fs::read(&dst).unwrap();

        let (body, headers) = form(&flac, &[]);
        let long = plan(&body, &headers).await.unwrap();
        assert_eq!(long.chunks.len(), 5);
        assert_eq!(long.wav.rate, 16_000);
        assert_eq!(long.wav.frames(), 65 * 16_000);
        // a short one is not
        let (body, headers) = form(&flac[..flac.len() / 10], &[]);
        assert!(plan(&body, &headers).await.is_none());
    }
}
