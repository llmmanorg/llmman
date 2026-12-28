//! The speech worker's HTTP server: `POST /v1/audio/transcriptions` and
//! the `GET /v1/realtime` WebSocket transcription session over one loaded
//! Canary model, with the discovery routes the daemon polls
//! after a spawn (`/health`, `/v1/models`, `/props`). Requests are
//! parsed and bounded before the model is touched, then run one at a
//! time under the [`Worker`] mutex: mel features, encoder, decoder, per
//! clip of at most [`CLIP_SECONDS`] for longer audio. Each
//! request registers its own abort flag with the backend before it
//! computes; a client that goes away sets that flag, which stops the
//! running graph and the decoder loop, and cannot reach any other request.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use tokio::sync::Semaphore;

use anyhow::{bail, Result};
use axum::body::{Body, Bytes};
use axum::extract::{DefaultBodyLimit, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Value};

use super::align::Segment;
use super::decoder::{self, Decoder};
use super::encoder::Encoder;
use super::mel::{FeatureExtractor, MelConfig, MelError, Normalize};
use super::model::{CanaryModel, Frontend};
use super::prompt::PromptError;
use super::realtime::{realtime, COMMIT_SECONDS, IDLE_SECONDS, MAX_SESSIONS, WRITE_SECONDS};
use super::transcript::{self, Format, Granularity, Timing};
use super::wav::{self, WavError};
use crate::mediagen::backend::Backend;
use crate::mediagen::http::{self, Discovery};

/// Samples per second of the one accepted WAV encoding.
pub(crate) const SAMPLE_RATE: usize = 16_000;

/// Longest clip the model sees at once. Canary 1B v2 was trained on
/// utterances up to 40 s; longer audio is cut into equal clips of at most
/// this length, transcribed one by one and joined. NeMo's own
/// chunked script does the same with 40 s clips; its dynamic chunking
/// overlaps and merges them, which this does not.
pub const CLIP_SECONDS: usize = 30;

/// Room `max_body` leaves above `max_file` for the multipart framing and
/// the other fields.
pub(crate) const FRAMING_ALLOWANCE: usize = 64 << 10;

/// Caps a request before any audio is decoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    /// Longest `file` part in bytes, the cap the WAV parser applies.
    pub max_file: usize,
    /// Longest request body in bytes, multipart framing included; at
    /// least `max_file` plus [`FRAMING_ALLOWANCE`], so a file at its cap
    /// still fits. It also bounds the audio: 4 MiB of PCM16 at 16 kHz is
    /// about 131 s, five clips.
    pub max_body: usize,
    /// Most requests admitted at once, each holding up to `max_body` bytes
    /// while it waits for the worker; the rest wait before reading a body.
    pub max_inflight: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Limits {
            max_file: 4 << 20,
            max_body: (4 << 20) + FRAMING_ALLOWANCE,
            max_inflight: 8,
        }
    }
}

/// A rejected or failed request, rendered in the OpenAI error shape
/// `{"error": {"code", "message", "type"}}`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// 400: a missing, unknown or unacceptable field, or an unsupported
    /// language.
    Invalid(String),
    /// 413: the body or the audio exceeds its [`Limits`] cap.
    TooLarge(String),
    /// 415: the `file` part is not a PCM16 mono 16 kHz WAV.
    UnsupportedMedia(String),
    /// 499: the client went away and the compute was aborted. The code
    /// is nginx's "client closed request"; no client receives it over
    /// the wire, it marks the outcome in the worker's own accounting.
    Cancelled,
    /// 500: the pipeline failed.
    Failed(String),
    /// 400: a realtime `input_audio_buffer.commit` with nothing buffered;
    /// its own error type on the wire (`input_audio_buffer_commit_empty`).
    CommitEmpty,
    /// 504: a realtime commit did not finish within the deadline
    /// ([`COMMIT_SECONDS`] outside tests); `commit_timeout` on the wire.
    CommitTimeout(std::time::Duration),
    /// 429: the worker's queue is full; try again later.
    Busy(String),
    /// 503: an admitted request waited too long for its turn at the model.
    Unavailable(String),
}

/// Seconds a refused client is told to wait (`Retry-After`).
pub(crate) const RETRY_AFTER_SECONDS: &str = "5";

impl Error {
    /// The message of [`Error::CommitTimeout`].
    pub(crate) fn commit_timeout_message(limit: std::time::Duration) -> String {
        format!("the commit did not finish within {limit:?}, closing the session")
    }

    pub fn status(&self) -> StatusCode {
        match self {
            Error::Invalid(_) | Error::CommitEmpty => StatusCode::BAD_REQUEST,
            Error::TooLarge(_) => StatusCode::PAYLOAD_TOO_LARGE,
            Error::UnsupportedMedia(_) => StatusCode::UNSUPPORTED_MEDIA_TYPE,
            // Outside the registered range, so built from the number.
            Error::Cancelled => StatusCode::from_u16(499).expect("499 is a valid status code"),
            Error::Failed(_) => StatusCode::INTERNAL_SERVER_ERROR,
            Error::CommitTimeout(_) => StatusCode::GATEWAY_TIMEOUT,
            Error::Busy(_) => StatusCode::TOO_MANY_REQUESTS,
            Error::Unavailable(_) => StatusCode::SERVICE_UNAVAILABLE,
        }
    }
}

impl IntoResponse for Error {
    fn into_response(self) -> Response {
        let status = self.status();
        let (ty, msg) = match self {
            Error::Invalid(m) => ("invalid_request_error", m),
            Error::TooLarge(m) => ("invalid_request_error", m),
            Error::UnsupportedMedia(m) => ("invalid_request_error", m),
            Error::Cancelled => ("server_error", "the request was cancelled".to_string()),
            Error::Failed(m) => ("server_error", m),
            Error::CommitEmpty => ("input_audio_buffer_commit_empty", COMMIT_EMPTY.to_string()),
            Error::CommitTimeout(limit) => ("server_error", Error::commit_timeout_message(limit)),
            Error::Busy(m) | Error::Unavailable(m) => ("server_error", m),
        };
        let mut res = http::error_response(status, ty, &msg);
        if matches!(
            status,
            StatusCode::TOO_MANY_REQUESTS | StatusCode::SERVICE_UNAVAILABLE
        ) {
            res.headers_mut().insert(
                header::RETRY_AFTER,
                axum::http::HeaderValue::from_static(RETRY_AFTER_SECONDS),
            );
        }
        res
    }
}

/// The language of a request or session that names none.
pub(crate) const DEFAULT_LANGUAGE: &str = "en";

/// Message of [`Error::CommitEmpty`], llama-server's wording.
pub(crate) const COMMIT_EMPTY: &str = "input audio buffer is empty";

/// A parsed transcription request, ready for the mel front end.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Request {
    /// PCM16 mono 16 kHz samples from the `file` part.
    pub samples: Vec<i16>,
    /// The `language` field; absent, empty or `auto` resolves to [`default_language`].
    pub language: String,
}

/// The language a request or session takes when it names none: [`DEFAULT_LANGUAGE`] when
/// `languages` lists it, else the model's first, so the reply always names one the model
/// speaks. A model with no language gets the [`PromptError::UnsupportedLanguage`] 400.
pub(crate) fn default_language(languages: &[String]) -> Result<String, Error> {
    if languages.iter().any(|l| l == DEFAULT_LANGUAGE) {
        return Ok(DEFAULT_LANGUAGE.to_owned());
    }
    languages.first().cloned().ok_or_else(|| {
        Error::Invalid(PromptError::UnsupportedLanguage(DEFAULT_LANGUAGE.to_owned()).to_string())
    })
}

/// Rejects a body longer than `max_body` before anything reads it.
fn check_body_len(len: usize, limits: &Limits) -> Result<(), Error> {
    if len > limits.max_body {
        return Err(Error::TooLarge(format!(
            "the request body exceeds {} bytes",
            limits.max_body
        )));
    }
    Ok(())
}

/// Stores a field seen once; a repeat is a client error.
fn once<T>(slot: &mut Option<T>, name: &str, value: T) -> Result<(), Error> {
    if slot.is_some() {
        return Err(Error::Invalid(format!("field \"{name}\" is repeated")));
    }
    *slot = Some(value);
    Ok(())
}

pub(crate) struct Form {
    pub(crate) file: Bytes,
    /// As sent; `None` when absent or empty.
    pub(crate) language: Option<String>,
    /// `None` when absent or blank; only [`Dialect::Extended`] accepts it.
    pub(crate) prompt: Option<String>,
    /// As sent, absent or empty means JSON.
    pub(crate) response_format: Option<String>,
    pub(crate) granularities: Vec<String>,
    pub(crate) diarization: bool,
    pub(crate) target_language: Option<String>,
    /// `None` when absent or empty; only [`Dialect::Streaming`] accepts it.
    pub(crate) chunk_ms: Option<String>,
}

/// The set of fields a worker takes; anything outside it is a 400.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Dialect {
    /// `file`, `model`, `language` and `response_format`, plus `temperature`
    /// and `prompt`, taken and ignored, and `stream`, which must be `false`, from
    /// generic OpenAI clients: Canary and Whisper.
    Canary,
    /// The speech-LM worker's: Canary's plus `prompt`, `diarization` and the rest of its own.
    Extended,
    /// The streaming ASR worker's: `chunk_ms` is the streaming chunk in ms; no prompt, diarization
    /// or translation.
    Streaming,
}

impl Dialect {
    fn fields(self) -> &'static str {
        match self {
            Dialect::Canary => {
                "file, model, language, response_format, temperature, prompt and stream"
            }
            Dialect::Extended => {
                "file, model, language, prompt, response_format, timestamp_granularities[], \
                 diarization and target_language"
            }
            Dialect::Streaming => {
                "file, model, language, response_format, timestamp_granularities[] and chunk_ms"
            }
        }
    }
}

/// Longest `prompt` taken, in bytes: an instruction, not a document.
const MAX_PROMPT_BYTES: usize = 8 << 10;

/// `prompt` if the decoder can take it as an instruction.
fn check_prompt(prompt: String) -> Result<String, Error> {
    if prompt.len() > MAX_PROMPT_BYTES {
        return Err(Error::Invalid(format!(
            "prompt is {} bytes, the limit is {MAX_PROMPT_BYTES}",
            prompt.len()
        )));
    }
    if prompt.contains('\0') {
        return Err(Error::Invalid("prompt must not contain a NUL byte".into()));
    }
    Ok(prompt)
}

/// Parses a `multipart/form-data` transcription body into its fields.
///
/// `file` and `model` are required. A field outside the [`Dialect`]'s set is rejected, so a
/// client learns at once that e.g. `temperature` does not reach the model. The body length is
/// checked against `limits.max_body` before parsing.
pub(crate) async fn parse_form(
    body: &[u8],
    content_type: &str,
    limits: &Limits,
    dialect: Dialect,
) -> Result<Form, Error> {
    check_body_len(body.len(), limits)?;
    let boundary = multer::parse_boundary(content_type)
        .map_err(|_| Error::Invalid("the body must be multipart/form-data".into()))?;
    let chunk = Bytes::copy_from_slice(body);
    let stream = futures::stream::once(async { Ok::<_, std::io::Error>(chunk) });
    let mut multipart = multer::Multipart::new(stream, boundary);
    let malformed = |e: multer::Error| Error::Invalid(format!("malformed multipart body: {e}"));

    let mut file: Option<Bytes> = None;
    let mut model: Option<String> = None;
    let mut language: Option<String> = None;
    let mut response_format: Option<String> = None;
    let mut prompt: Option<String> = None;
    let mut granularities: Vec<String> = Vec::new();
    let mut diarization: Option<String> = None;
    let mut target_language: Option<String> = None;
    let mut chunk_ms: Option<String> = None;
    let mut ignored_prompt: Option<String> = None;
    let mut temperature: Option<String> = None;
    let mut stream_field: Option<String> = None;
    while let Some(field) = multipart.next_field().await.map_err(malformed)? {
        let name = field
            .name()
            .ok_or_else(|| Error::Invalid("a form field has no name".into()))?
            .to_owned();
        match name.as_str() {
            "file" => once(&mut file, &name, field.bytes().await.map_err(malformed)?)?,
            "model" => once(&mut model, &name, field.text().await.map_err(malformed)?)?,
            "language" => once(&mut language, &name, field.text().await.map_err(malformed)?)?,
            "response_format" => once(
                &mut response_format,
                &name,
                field.text().await.map_err(malformed)?,
            )?,
            "prompt" if dialect == Dialect::Extended => {
                once(&mut prompt, &name, field.text().await.map_err(malformed)?)?
            }
            // Canary and Whisper use fixed special tokens with no free text, so a generic
            // client's `prompt` and `temperature` are read and dropped whole.
            "prompt" if dialect == Dialect::Canary => once(
                &mut ignored_prompt,
                &name,
                field.text().await.map_err(malformed)?,
            )?,
            "temperature" if dialect == Dialect::Canary => once(
                &mut temperature,
                &name,
                field.text().await.map_err(malformed)?,
            )?,
            "stream" if dialect == Dialect::Canary => once(
                &mut stream_field,
                &name,
                field.text().await.map_err(malformed)?,
            )?,
            "timestamp_granularities[]" | "timestamp_granularities"
                if dialect != Dialect::Canary =>
            {
                granularities.push(field.text().await.map_err(malformed)?)
            }
            "diarization" if dialect == Dialect::Extended => once(
                &mut diarization,
                &name,
                field.text().await.map_err(malformed)?,
            )?,
            "target_language" if dialect == Dialect::Extended => once(
                &mut target_language,
                &name,
                field.text().await.map_err(malformed)?,
            )?,
            "chunk_ms" if dialect == Dialect::Streaming => {
                once(&mut chunk_ms, &name, field.text().await.map_err(malformed)?)?
            }
            other => {
                return Err(Error::Invalid(format!(
                    "unknown field \"{other}\": the accepted fields are {}",
                    dialect.fields()
                )))
            }
        }
    }
    let file = file.ok_or_else(|| Error::Invalid("field \"file\" is required".into()))?;
    model.ok_or_else(|| Error::Invalid("field \"model\" is required".into()))?;
    let response_format = response_format.filter(|f| !f.is_empty());
    if let Some(stream) = stream_field.as_deref().map(str::trim) {
        if !stream.is_empty() && !stream.eq_ignore_ascii_case("false") {
            return Err(Error::Invalid(format!(
                "stream {stream:?} is not supported, only false is"
            )));
        }
    }
    let diarization = match diarization.as_deref().map(str::trim) {
        None | Some("") | Some("false") | Some("0") => false,
        Some("true") | Some("1") => true,
        Some(other) => {
            return Err(Error::Invalid(format!(
                "diarization {other:?} is not true or false"
            )))
        }
    };
    Ok(Form {
        file,
        language: language.filter(|l| !l.is_empty()),
        prompt: prompt
            .filter(|p| !p.trim().is_empty())
            .map(check_prompt)
            .transpose()?,
        response_format,
        granularities,
        diarization,
        target_language: target_language.filter(|l| !l.trim().is_empty()),
        chunk_ms: chunk_ms.filter(|c| !c.trim().is_empty()),
    })
}

/// The PCM16 mono 16 kHz samples of a WAV `file`, at most `limits.max_file` bytes.
pub(crate) fn decode_wav(file: &[u8], limits: &Limits) -> Result<Vec<i16>, Error> {
    wav::parse(file, limits.max_file).map_err(|e| match e {
        WavError::TooLarge => {
            Error::TooLarge(format!("the audio file exceeds {} bytes", limits.max_file))
        }
        e => Error::UnsupportedMedia(format!("the file must be a PCM16 mono 16 kHz WAV: {e}")),
    })
}

/// Canary and Whisper have clip boundaries but no word alignment.
pub(super) async fn clip_form(
    body: &[u8],
    content_type: &str,
    limits: &Limits,
) -> Result<(Form, Format), Error> {
    let form = parse_form(body, content_type, limits, Dialect::Canary).await?;
    let name = form.response_format.as_deref().unwrap_or("json");
    match Format::parse(name) {
        Some(format @ (Format::Json | Format::Text | Format::VerboseJson)) => Ok((form, format)),
        _ => Err(Error::Invalid(format!(
            "response_format {name:?} is not supported, the formats are json, text and verbose_json"
        ))),
    }
}

/// Parses a Canary transcription body ([`parse_form`]); a `language` that is absent, empty or
/// `auto` (Canary detects none, so it means the model's default) is [`default_language`] of
/// `languages`, the model's.
pub async fn parse_transcription(
    body: &[u8],
    content_type: &str,
    limits: &Limits,
    languages: &[String],
) -> Result<Request, Error> {
    let (req, _) = canary_request(body, content_type, limits, languages).await?;
    Ok(req)
}

async fn canary_request(
    body: &[u8],
    content_type: &str,
    limits: &Limits,
    languages: &[String],
) -> Result<(Request, Format), Error> {
    let (form, format) = clip_form(body, content_type, limits).await?;
    let samples = decode_wav(&form.file, limits)?;
    let language = match form.language {
        Some(l) if !l.trim().is_empty() && !l.trim().eq_ignore_ascii_case("auto") => l,
        _ => default_language(languages)?,
    };
    Ok((Request { samples, language }, format))
}

/// The `/v1/audio/transcriptions` reply: `text` plus OpenAI's `usage` of type `duration`, the
/// audio length in seconds from `samples` at [`SAMPLE_RATE`] (`decode_wav` takes no other).
pub(crate) fn transcription_reply(text: &str, samples: usize) -> Value {
    json!({
        "text": text,
        "usage": {"type": "duration", "seconds": samples as f64 / SAMPLE_RATE as f64},
    })
}

/// Classifies a pipeline failure. `cancelled` says the abort flag was
/// set, so a compute failure is the stop the client asked for by
/// leaving. The handler rejects an unsupported language before the
/// pipeline runs, so a prompt error here is a model-file fault.
pub(crate) fn compute_error(e: anyhow::Error, cancelled: bool) -> Error {
    if cancelled && e.downcast_ref::<PromptError>().is_none() {
        return Error::Cancelled;
    }
    Error::Failed(e.to_string())
}

/// One loaded model with the backend it lives on and the graphs over it.
pub struct Worker {
    // Dropped in this order: the weights before their backend.
    model: CanaryModel,
    enc: Encoder,
    dec: Decoder,
    be: Backend,
    /// The front end the file asks for ([`mel_front_end`]), its tables
    /// built once here and read by every clip.
    mel: FeatureExtractor,
}

/// Shortest hop the worker computes, 5 ms: a clip then yields at most
/// twice the recipe's frames, which bounds the encoder's work per clip
/// whatever a file's header says.
const MIN_HOP: u64 = 80;
/// Longest hop the worker computes: a full clip must yield the two frames
/// per-feature normalization needs, so a longer one would refuse every
/// transcription instead of the load.
const MAX_HOP: u64 = (CLIP_SECONDS * SAMPLE_RATE / 2) as u64;
/// Longest FFT the worker computes, eight times the recipe's.
const MAX_N_FFT: u64 = 4096;

/// The mel front end `frontend` (`stt.frontend.*`) describes, with its
/// tables built, or why this worker cannot compute it: the file must ask
/// for log-mel features over a Hann window at 16 kHz, the one rate the
/// WAV parser admits, with per-feature or no normalization. Every numeric
/// setting is honoured and range-checked, so a file with another hop or
/// FFT size gets the frames it expects instead of the default recipe's;
/// the hop stays within [`MIN_HOP`] and [`MAX_HOP`] and the FFT within
/// [`MAX_N_FFT`], so a header cannot make one clip arbitrarily expensive.
pub fn mel_front_end(frontend: &Frontend) -> Result<FeatureExtractor> {
    if frontend.kind != "mel" {
        bail!(
            "stt.frontend.type {:?}: only mel features are computed",
            frontend.kind
        );
    }
    if frontend.window != "hann" {
        bail!(
            "stt.frontend.window {:?}: only hann is computed",
            frontend.window
        );
    }
    let normalize = match frontend.normalize.as_str() {
        "per_feature" => Normalize::PerFeature,
        "" | "none" => Normalize::None,
        other => bail!("stt.frontend.normalize {other:?}: only per_feature or none is computed"),
    };
    if frontend.sample_rate != SAMPLE_RATE as u64 {
        bail!(
            "stt.frontend.sample_rate {}: the worker accepts {SAMPLE_RATE} Hz WAV only",
            frontend.sample_rate
        );
    }
    if frontend.hop_length < MIN_HOP {
        bail!(
            "stt.frontend.hop_length {}: the worker computes hops of at least {MIN_HOP} samples",
            frontend.hop_length
        );
    }
    if frontend.hop_length > MAX_HOP {
        bail!(
            "stt.frontend.hop_length {}: the worker computes hops of at most {MAX_HOP} samples",
            frontend.hop_length
        );
    }
    if frontend.n_fft > MAX_N_FFT {
        bail!(
            "stt.frontend.n_fft {}: the worker computes FFTs of at most {MAX_N_FFT}",
            frontend.n_fft
        );
    }
    let to_usize = |name: &str, v: u64| -> Result<usize> {
        usize::try_from(v).map_err(|_| anyhow::anyhow!("stt.frontend.{name} {v} is out of range"))
    };
    let cfg = MelConfig {
        n_mels: to_usize("num_mels", frontend.num_mels)?,
        sample_rate: SAMPLE_RATE as u32,
        n_fft: to_usize("n_fft", frontend.n_fft)?,
        win_length: to_usize("win_length", frontend.win_length)?,
        hop: to_usize("hop_length", frontend.hop_length)?,
        preemph: f64::from(frontend.pre_emphasis),
        f_min: f64::from(frontend.f_min),
        f_max: f64::from(frontend.f_max),
        normalize,
        ..MelConfig::default()
    };
    // The field checks, then the filterbank the fields describe: a header
    // the fields admit can still yield weights the features cannot use.
    // The tables built here serve every clip of every request.
    FeatureExtractor::new(cfg).map_err(|e| anyhow::anyhow!("stt.frontend: {e}"))
}

impl Worker {
    /// Checks the model against the encoder and decoder graphs and its
    /// front end against what [`mel_front_end`] computes.
    pub fn new(be: Backend, model: CanaryModel) -> Result<Worker> {
        let mel = mel_front_end(&model.hp().frontend)?;
        let enc = Encoder::new(&model, &be)?;
        let dec = Decoder::new(&model)?;
        Ok(Worker {
            model,
            enc,
            dec,
            be,
            mel,
        })
    }

    /// Runs the whole pipeline for one request with `gone` as the
    /// backend's abort flag, one clip at a time (see [`CLIP_SECONDS`]).
    /// The caller holds the worker lock, so no compute is running when
    /// the previous request's flag is replaced.
    fn transcribe(
        &mut self,
        samples: &[i16],
        language: &str,
        gone: Arc<AtomicBool>,
    ) -> Result<Vec<Clip>, Error> {
        self.be.set_abort_flag(gone);
        let mut clips = Vec::new();
        for clip in clip_ranges(samples.len(), CLIP_SECONDS * SAMPLE_RATE) {
            if self.be.cancelled() {
                return Err(Error::Cancelled);
            }
            clips.push(Clip {
                end: clip.end,
                text: self.transcribe_clip(&samples[clip], language)?,
            });
        }
        Ok(clips)
    }

    /// Mel features, encoder and decoder over one clip.
    fn transcribe_clip(&mut self, samples: &[i16], language: &str) -> Result<String, Error> {
        // The mel stage asks the backend's abort flag between frame
        // blocks, so a client that left stops the work here too, not only
        // in the encoder and decoder computes.
        let be = &self.be;
        let mel = self
            .mel
            .features(samples, &mut || be.cancelled())
            .map_err(|e| match e {
                MelError::TooShort => Error::Invalid(format!("the audio is too short: {e}")),
                MelError::InvalidConfig(_) => Error::Failed(e.to_string()),
                MelError::Cancelled => Error::Cancelled,
            })?;
        if is_silent(samples) {
            return Ok(String::new());
        }
        let run = self
            .enc
            .run(&self.model, &self.be, &mel, &[])
            .map_err(|e| compute_error(e, self.be.cancelled()))?;
        let out = decoder::transcribe(
            &self.dec,
            &self.model,
            &self.be,
            &run.out,
            run.frames,
            language,
            true,
        )
        .map_err(|e| compute_error(e, self.be.cancelled()))?;
        Ok(out.text.trim().to_owned())
    }
}

/// `len` samples as the fewest equal clips of at most `max` each, so a
/// long recording never ends in a stub: 31 s at a 30 s cap is two clips
/// of 15.5 s. Empty input is one empty clip, which the mel front end
/// refuses as too short.
fn clip_ranges(len: usize, max: usize) -> impl Iterator<Item = std::ops::Range<usize>> {
    let n = len.div_ceil(max.max(1)).max(1);
    (0..n).map(move |i| i * len / n..(i + 1) * len / n)
}

/// Whether every sample is zero, which no model needs to see.
pub(super) fn is_silent(samples: &[i16]) -> bool {
    samples.iter().all(|&s| s == 0)
}

/// A decoded clip and its exclusive end in the original PCM samples.
/// A silent clip still occupies its full interval.
pub(super) struct Clip {
    pub(super) text: String,
    pub(super) end: usize,
}

impl AsRef<str> for Clip {
    fn as_ref(&self) -> &str {
        &self.text
    }
}

fn clip_reply(clips: Vec<Clip>, language: &str, format: Format) -> Response {
    let text = join_clips(&clips);
    let samples = clips.last().map_or(0, |clip| clip.end);
    match format {
        Format::Json => Json(transcription_reply(&text, samples)).into_response(),
        Format::Text => format!("{text}\n").into_response(),
        Format::VerboseJson => {
            let mut start = 0.0;
            let segments = clips
                .into_iter()
                .filter_map(|clip| {
                    let end = clip.end as f64 / SAMPLE_RATE as f64;
                    let start = std::mem::replace(&mut start, end);
                    (!clip.text.is_empty()).then_some(Segment {
                        text: clip.text,
                        start,
                        end,
                        speaker: None,
                        words: 0..0,
                    })
                })
                .collect();
            let timing = Timing {
                words: vec![],
                segments,
                duration: samples as f64 / SAMPLE_RATE as f64,
            };
            let gran = Granularity {
                word: false,
                segment: true,
            };
            Json(transcript::verbose_json(
                "transcribe",
                language,
                &text,
                &timing,
                gran,
            ))
            .into_response()
        }
        Format::Srt | Format::Vtt => unreachable!("clip_form rejects subtitle formats"),
    }
}

/// Joins transcribed clips into one transcript.
///
/// Adjacent non-empty clips are separated by a single ASCII space unless the
/// boundary is between scripts written without spaces between words, or
/// hugs East Asian opening, closing, or middle-dot punctuation, where no
/// space belongs. Empty and whitespace-only clips are skipped, and outer whitespace
/// on each clip is trimmed so clips carrying boundary spaces do not produce
/// double spaces.
pub(crate) fn join_clips<S: AsRef<str>>(clips: &[S]) -> String {
    let cap = clips.iter().map(|c| c.as_ref().len()).sum::<usize>() + clips.len().saturating_sub(1);
    let mut out = String::with_capacity(cap);
    for clip in clips {
        let clip = clip.as_ref().trim();
        if clip.is_empty() {
            continue;
        }
        if out
            .chars()
            .next_back()
            .zip(clip.chars().next())
            .is_some_and(|(prev, next)| needs_space(prev, next))
        {
            out.push(' ');
        }
        out.push_str(clip);
    }
    out
}

fn needs_space(prev: char, next: char) -> bool {
    !(is_unspaced(prev) && is_unspaced(next)
        || no_space_after_cjk_punct(prev)
        || no_space_before_cjk_punct(next))
}

/// Chinese, Japanese, Thai, Lao, Khmer and Myanmar characters and East Asian
/// fullwidth/halfwidth punctuation, which join across clip boundaries without
/// a space. Excludes Korean Hangul (which uses spaces between words),
/// ideographic space (U+3000), and fullwidth Latin letters or digits.
fn is_unspaced(c: char) -> bool {
    matches!(
        c,
        '\u{0E01}'..='\u{0E3A}'
            | '\u{0E40}'..='\u{0EFF}'
            | '\u{1000}'..='\u{109F}'
            | '\u{1780}'..='\u{17FF}'
            | '\u{19E0}'..='\u{19FF}'
            | '\u{2E80}'..='\u{2FDF}'
            | '\u{3001}'..='\u{303F}'
            | '\u{3040}'..='\u{309F}'
            | '\u{30A0}'..='\u{30FF}'
            | '\u{3100}'..='\u{312F}'
            | '\u{31A0}'..='\u{31BF}'
            | '\u{31F0}'..='\u{31FF}'
            | '\u{3400}'..='\u{4DBF}'
            | '\u{4E00}'..='\u{9FFF}'
            | '\u{A9E0}'..='\u{A9FF}'
            | '\u{AA60}'..='\u{AA7F}'
            | '\u{F900}'..='\u{FAFF}'
            | '\u{FE30}'..='\u{FE4F}'
            | '\u{FF01}'..='\u{FF0F}'
            | '\u{FF1A}'..='\u{FF20}'
            | '\u{FF3B}'..='\u{FF40}'
            | '\u{FF5B}'..='\u{FF9F}'
            | '\u{1B000}'..='\u{1B16F}'
            | '\u{20000}'..='\u{323AF}'
    )
}

fn no_space_after_cjk_punct(c: char) -> bool {
    matches!(
        c,
        '〈' | '《'
            | '「'
            | '『'
            | '【'
            | '〔'
            | '〖'
            | '〘'
            | '〚'
            | '〝'
            | '・'
            | '（'
            | '［'
            | '｛'
            | '｟'
            | '｢'
            | '･'
    )
}

fn no_space_before_cjk_punct(c: char) -> bool {
    matches!(
        c,
        '、' | '。'
            | '〉'
            | '》'
            | '」'
            | '』'
            | '】'
            | '〕'
            | '〗'
            | '〙'
            | '〛'
            | '〞'
            | '〟'
            | '・'
            | '！'
            | '）'
            | '，'
            | '．'
            | '：'
            | '；'
            | '？'
            | '］'
            | '｝'
            | '｠'
            | '｡'
            | '｣'
            | '､'
            | '･'
    )
}

pub struct Server {
    worker: Mutex<Worker>,
    limits: Limits,
    /// `limits.max_inflight` permits, one per admitted request, held by
    /// the blocking task so a client that leaves does not free one early.
    inflight: Arc<Semaphore>,
    /// `general.languages`, checked before a request waits for the lock.
    pub(crate) languages: Vec<String>,
    /// The loaded model's name, carried by the session events.
    pub(crate) model: String,
    /// [`MAX_SESSIONS`] permits, one per open `/v1/realtime` session for
    /// its whole life. Separate from `inflight`: a session never queues
    /// behind the one-shot route's admission, it is refused at once.
    pub(crate) sessions: Arc<Semaphore>,
    /// How long a session may stay silent; [`IDLE_SECONDS`] outside tests.
    pub(crate) idle: std::time::Duration,
    /// How long one outbound frame may take; [`WRITE_SECONDS`] outside
    /// tests.
    pub(crate) write: std::time::Duration,
    /// How long one commit may take, lock wait included;
    /// [`COMMIT_SECONDS`] outside tests.
    pub(crate) commit: std::time::Duration,
}

pub(crate) type Shared = Arc<Server>;

/// Lives in the handler future for as long as its request. Dropping it,
/// which axum does when the client goes away, sets this request's own
/// flag: the compute it is registered with stops, a compute not yet
/// started sees it and is skipped, and no other request shares it.
pub(crate) struct Guard {
    pub(crate) gone: Arc<AtomicBool>,
}

impl Guard {
    pub(crate) fn new() -> Guard {
        Guard {
            gone: Arc::new(AtomicBool::new(false)),
        }
    }
}

impl Drop for Guard {
    fn drop(&mut self) {
        self.gone.store(true, Ordering::SeqCst);
    }
}

/// The turn at the model, waited for at most `wait`: first come, first served; a client that
/// leaves while waiting drops this future and its place.
pub(crate) async fn take_turn(
    turn: &Arc<Semaphore>,
    wait: std::time::Duration,
) -> Result<tokio::sync::OwnedSemaphorePermit, Error> {
    match tokio::time::timeout(wait, turn.clone().acquire_owned()).await {
        Ok(Ok(turn)) => Ok(turn),
        Ok(Err(e)) => Err(Error::Failed(format!("the queue is closed: {e}"))),
        Err(_) => Err(Error::Unavailable(format!(
            "the request waited {} s for the model, try again later",
            wait.as_secs()
        ))),
    }
}

/// The `response_format` field, `json` when absent.
pub(crate) fn response_format(field: Option<&str>) -> Result<Format, Error> {
    match field {
        None => Ok(Format::Json),
        Some(f) => Format::parse(f).ok_or_else(|| {
            Error::Invalid(format!(
                "response_format {f:?} is not supported, the formats are {}",
                Format::ALL
            ))
        }),
    }
}

/// Takes the worker lock and runs the pipeline with `gone` as its abort
/// flag, unless the client already left.
pub(super) fn run_locked(
    s: &Server,
    gone: &Arc<AtomicBool>,
    req: &Request,
) -> Result<Vec<Clip>, Error> {
    let mut worker = s.worker.lock().unwrap_or_else(|e| e.into_inner());
    if gone.load(Ordering::SeqCst) {
        return Err(Error::Cancelled);
    }
    worker.transcribe(&req.samples, &req.language, gone.clone())
}

/// What the daemon learns from the discovery routes; `family` is the listing's `details.family`.
pub(crate) fn discovery(family: &'static str, model_name: String, model_path: String) -> Discovery {
    Discovery {
        model_name,
        model_path,
        capabilities: vec!["audio"],
        family,
        modalities: json!({
            "vision": false, "video": false, "audio": true,
            "image_generation": false, "video_generation": false, "audio_generation": false,
        }),
        extra_props: serde_json::Map::new(),
    }
}

/// The 400 for the text routes.
pub(crate) const NOT_SUPPORTED: &str =
    "the loaded model transcribes audio, use /v1/audio/transcriptions";

/// Most bytes and seconds spent reading and discarding a refused body: replying and closing while
/// the client is still sending resets the connection, so the daemon's proxy would report a 500
/// instead of the 413 or 429. The limit is the daemon's own 200 MiB cap.
const DRAIN_LIMIT: usize = 200 << 20;
const DRAIN_SECONDS: u64 = 30;

pub(crate) async fn drain(body: Body) {
    drain_stream(body.into_data_stream()).await;
}

async fn drain_stream<E>(mut stream: impl futures::Stream<Item = Result<Bytes, E>> + Unpin) {
    use futures::StreamExt as _;
    let mut seen = 0usize;
    let _ = tokio::time::timeout(std::time::Duration::from_secs(DRAIN_SECONDS), async {
        while let Some(Ok(chunk)) = stream.next().await {
            seen += chunk.len();
            if seen > DRAIN_LIMIT {
                break;
            }
        }
    })
    .await;
}

/// Reads at most `limits.max_body` bytes. An over-limit declared length or stream is drained
/// ([`drain`]) before the refusal, which is the JSON 413 rather than axum's plain-text one.
async fn read_body(headers: &HeaderMap, body: Body, limits: &Limits) -> Result<Bytes, Error> {
    use futures::StreamExt as _;
    if let Some(len) = headers
        .get(header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<usize>().ok())
    {
        if let Err(e) = check_body_len(len, limits) {
            drain(body).await;
            return Err(e);
        }
    }
    let mut stream = body.into_data_stream();
    let mut out: Vec<u8> = Vec::new();
    while let Some(chunk) = stream.next().await {
        let chunk =
            chunk.map_err(|e| Error::Invalid(format!("could not read the request body: {e}")))?;
        if out.len() + chunk.len() > limits.max_body {
            // what is already read counts against the drain
            drain_stream(stream).await;
            return Err(Error::TooLarge(format!(
                "the request body exceeds {} bytes",
                limits.max_body
            )));
        }
        out.extend_from_slice(&chunk);
    }
    Ok(Bytes::from(out))
}

/// Waits for a permit of `inflight` (held by the caller until its compute ends), then reads the
/// body within `limits`.
pub(crate) async fn read_transcription(
    inflight: &Arc<Semaphore>,
    headers: &HeaderMap,
    body: Body,
    limits: &Limits,
) -> Result<(tokio::sync::OwnedSemaphorePermit, Bytes, String), Error> {
    read_transcription_with(inflight, headers, body, limits, false).await
}

/// [`read_transcription`]; with `reject_when_full` a request finding every permit taken gets a
/// 429 at once, which bounds the bodies held and the clients kept waiting.
pub(crate) async fn read_transcription_with(
    inflight: &Arc<Semaphore>,
    headers: &HeaderMap,
    body: Body,
    limits: &Limits,
    reject_when_full: bool,
) -> Result<(tokio::sync::OwnedSemaphorePermit, Bytes, String), Error> {
    // Owned, so it can move into the blocking task of the handler and
    // outlive its future when the client leaves; the semaphore is never
    // closed.
    let permit = if reject_when_full {
        match inflight.clone().try_acquire_owned() {
            Ok(permit) => permit,
            Err(_) => {
                drain(body).await;
                return Err(Error::Busy(format!(
                    "the worker has {} requests queued, try again later",
                    limits.max_inflight
                )));
            }
        }
    } else {
        inflight
            .clone()
            .acquire_owned()
            .await
            .map_err(|e| Error::Failed(format!("admission failed: {e}")))?
    };
    let body = read_body(headers, body, limits).await?;
    let content_type = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .ok_or_else(|| Error::Invalid("the body must be multipart/form-data".into()))?
        .to_owned();
    Ok((permit, body, content_type))
}

/// POST /v1/audio/transcriptions: admitted by `inflight`, then the parsed
/// request runs on a blocking thread under the worker lock; the reply is
/// [`clip_reply`].
async fn transcriptions(
    State(s): State<Shared>,
    headers: HeaderMap,
    body: Body,
) -> Result<Response, Error> {
    let (permit, body, content_type) =
        read_transcription(&s.inflight, &headers, body, &s.limits).await?;
    let (req, format) = canary_request(&body, &content_type, &s.limits, &s.languages).await?;
    if !s.languages.contains(&req.language) {
        return Err(Error::Invalid(
            PromptError::UnsupportedLanguage(req.language).to_string(),
        ));
    }
    transcription_task(permit, format, move |gone| {
        let clips = run_locked(&s, &gone, &req)?;
        Ok((clips, req.language))
    })
    .await
}

/// Hold admission until the blocking compute ends, including if the client
/// disconnects and the request drops its abort guard.
pub(super) async fn transcription_task(
    permit: tokio::sync::OwnedSemaphorePermit,
    format: Format,
    run: impl FnOnce(Arc<AtomicBool>) -> Result<(Vec<Clip>, String), Error> + Send + 'static,
) -> Result<Response, Error> {
    let guard = Guard::new();
    let gone = guard.gone.clone();
    let (clips, language) = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        run(gone)
    })
    .await
    .map_err(|e| Error::Failed(format!("transcription task failed: {e}")))??;
    // The guard drops here; its flag stays registered with the backend
    // until the next request replaces it, and nothing computes before then.
    drop(guard);
    Ok(clip_reply(clips, &language, format))
}

/// The worker's routes over `worker`, with [`Limits::default`], plus the
/// discovery routes and the text route refusals every worker shares
/// ([`http`]).
pub fn router(worker: Worker, model_name: String, model_path: String) -> Router {
    let limits = Limits::default();
    let s = Arc::new(Server {
        languages: worker.model.hp().languages.clone(),
        worker: Mutex::new(worker),
        limits,
        inflight: Arc::new(Semaphore::new(limits.max_inflight)),
        model: model_name.clone(),
        sessions: Arc::new(Semaphore::new(MAX_SESSIONS)),
        idle: std::time::Duration::from_secs(IDLE_SECONDS),
        write: std::time::Duration::from_secs(WRITE_SECONDS),
        commit: std::time::Duration::from_secs(COMMIT_SECONDS),
    });
    Router::new()
        .route(
            "/v1/audio/transcriptions",
            // `read_body` applies the cap itself, with the JSON reply.
            post(transcriptions).layer(DefaultBodyLimit::disable()),
        )
        .route("/v1/realtime", get(realtime))
        .with_state(s)
        .merge(http::discovery_routes(discovery(
            "canary", model_name, model_path,
        )))
        .merge(http::text_routes_refused(NOT_SUPPORTED))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    const BOUNDARY: &str = "llmman-test-boundary";

    fn content_type() -> String {
        format!("multipart/form-data; boundary={BOUNDARY}")
    }

    /// One `form-data` part; `filename` marks a file part.
    fn part(name: &str, filename: Option<&str>, body: &[u8]) -> Vec<u8> {
        let mut out =
            format!("--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"{name}\"").into_bytes();
        if let Some(filename) = filename {
            out.extend_from_slice(
                format!("; filename=\"{filename}\"\r\nContent-Type: audio/wav").as_bytes(),
            );
        }
        out.extend_from_slice(b"\r\n\r\n");
        out.extend_from_slice(body);
        out.extend_from_slice(b"\r\n");
        out
    }

    fn multipart(parts: &[Vec<u8>]) -> Vec<u8> {
        let mut out = parts.concat();
        out.extend_from_slice(format!("--{BOUNDARY}--\r\n").as_bytes());
        out
    }

    /// A PCM16 16 kHz WAV with `channels` channels, laid out as the
    /// fixture `fleurs-en.wav` is (a 16-byte `fmt ` chunk then `data`).
    fn wav(channels: u16, samples: &[i16]) -> Vec<u8> {
        let block_align = channels * 2;
        let mut fmt = Vec::new();
        fmt.extend_from_slice(&1u16.to_le_bytes());
        fmt.extend_from_slice(&channels.to_le_bytes());
        fmt.extend_from_slice(&16_000u32.to_le_bytes());
        fmt.extend_from_slice(&(16_000 * u32::from(block_align)).to_le_bytes());
        fmt.extend_from_slice(&block_align.to_le_bytes());
        fmt.extend_from_slice(&16u16.to_le_bytes());
        let data: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&((4 + 8 + fmt.len() + 8 + data.len()) as u32).to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&(fmt.len() as u32).to_le_bytes());
        out.extend_from_slice(&fmt);
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&data);
        out
    }

    const SAMPLES: [i16; 4] = [0, -1, 32767, -32768];

    fn small_limits() -> Limits {
        Limits {
            max_file: 512,
            max_body: 1024,
            max_inflight: 1,
        }
    }

    fn languages(list: &[&str]) -> Vec<String> {
        list.iter().map(|l| l.to_string()).collect()
    }

    async fn parse(body: &[u8], limits: &Limits) -> Result<Request, Error> {
        parse_transcription(body, &content_type(), limits, &languages(&["en", "de"])).await
    }

    async fn parse_for(body: &[u8], list: &[&str]) -> Result<Request, Error> {
        parse_transcription(body, &content_type(), &small_limits(), &languages(list)).await
    }

    fn good_parts() -> Vec<Vec<u8>> {
        vec![
            part("file", Some("a.wav"), &wav(1, &SAMPLES)),
            part("model", None, b"docker.io/ai/canary:latest"),
        ]
    }

    #[tokio::test]
    async fn good_request_parses_samples_with_the_default_language() {
        let req = parse(&multipart(&good_parts()), &small_limits())
            .await
            .unwrap();
        assert_eq!(req.samples, SAMPLES);
        assert_eq!(req.language, "en");
    }

    #[tokio::test]
    async fn language_and_json_response_format_are_accepted() {
        let mut parts = good_parts();
        parts.push(part("language", None, b"de"));
        parts.push(part("response_format", None, b"json"));
        let req = parse(&multipart(&parts), &small_limits()).await.unwrap();
        assert_eq!(req.language, "de");
    }

    #[tokio::test]
    async fn missing_file_is_400() {
        let body = multipart(&[part("model", None, b"m")]);
        let err = parse(&body, &small_limits()).await.unwrap_err();
        assert_eq!(err, Error::Invalid("field \"file\" is required".into()));
        assert_eq!(err.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn missing_model_is_400() {
        let body = multipart(&[part("file", Some("a.wav"), &wav(1, &SAMPLES))]);
        let err = parse(&body, &small_limits()).await.unwrap_err();
        assert_eq!(err, Error::Invalid("field \"model\" is required".into()));
    }

    #[tokio::test]
    async fn unknown_field_is_400() {
        let mut parts = good_parts();
        parts.push(part("verbosity", None, b"high"));
        let err = parse(&multipart(&parts), &small_limits())
            .await
            .unwrap_err();
        assert_eq!(err.status(), StatusCode::BAD_REQUEST);
        assert!(matches!(err, Error::Invalid(m) if m.contains("unknown field \"verbosity\"")));
    }

    /// Handy-Air's field set: `temperature` and `prompt` carry nothing Canary can use and
    /// `stream=false` asks for the one reply shape there is.
    #[tokio::test]
    async fn generic_client_fields_are_accepted_and_ignored() {
        let mut parts = good_parts();
        parts.push(part("temperature", None, b"0"));
        parts.push(part("prompt", None, b"canoe, kayak"));
        parts.push(part("stream", None, b" False "));
        let req = parse(&multipart(&parts), &small_limits()).await.unwrap();
        assert_eq!(req.samples, SAMPLES);
        let mut parts = good_parts();
        parts.push(part("stream", None, b""));
        parse(&multipart(&parts), &small_limits()).await.unwrap();
    }

    #[tokio::test]
    async fn stream_true_is_400() {
        let mut parts = good_parts();
        parts.push(part("stream", None, b"true"));
        let err = parse(&multipart(&parts), &small_limits())
            .await
            .unwrap_err();
        assert_eq!(
            err,
            Error::Invalid("stream \"true\" is not supported, only false is".into())
        );
        assert_eq!(err.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn repeated_temperature_is_400() {
        let mut parts = good_parts();
        parts.push(part("temperature", None, b"0"));
        parts.push(part("temperature", None, b"1"));
        let err = parse(&multipart(&parts), &small_limits())
            .await
            .unwrap_err();
        assert_eq!(
            err,
            Error::Invalid("field \"temperature\" is repeated".into())
        );
    }

    #[tokio::test]
    async fn a_missing_or_auto_language_is_the_models_default() {
        let body = multipart(&good_parts());
        assert_eq!(
            parse_for(&body, &["de", "fr"]).await.unwrap().language,
            "de"
        );
        let mut parts = good_parts();
        parts.push(part("language", None, b"Auto"));
        let body = multipart(&parts);
        assert_eq!(
            parse_for(&body, &["de", "fr"]).await.unwrap().language,
            "de"
        );
        let mut parts = good_parts();
        parts.push(part("language", None, b"en"));
        let body = multipart(&parts);
        assert_eq!(
            parse_for(&body, &["en", "de"]).await.unwrap().language,
            "en"
        );
        let err = parse_for(&multipart(&good_parts()), &[]).await.unwrap_err();
        assert_eq!(
            err,
            Error::Invalid(PromptError::UnsupportedLanguage("en".into()).to_string())
        );
    }

    #[test]
    fn default_language_is_en_else_the_first_else_an_error() {
        assert_eq!(default_language(&languages(&["fr", "en"])).unwrap(), "en");
        assert_eq!(default_language(&languages(&["de", "fr"])).unwrap(), "de");
        assert_eq!(
            default_language(&[]).unwrap_err(),
            Error::Invalid(PromptError::UnsupportedLanguage("en".into()).to_string())
        );
    }

    #[test]
    fn transcription_reply_carries_the_duration_as_usage() {
        let reply = transcription_reply("hi", 2 * SAMPLE_RATE);
        assert_eq!(reply["text"], "hi");
        assert_eq!(reply["usage"]["type"], "duration");
        assert_eq!(reply["usage"]["seconds"], 2.0);
        let reply = transcription_reply("", 3 * SAMPLE_RATE / 2);
        assert_eq!(reply["usage"]["seconds"], 1.5);
    }

    #[tokio::test]
    async fn the_extended_dialect_takes_a_prompt_and_canary_drops_it() {
        let mut parts = good_parts();
        parts.push(part("prompt", None, b"  Context terms: canoe.  "));
        let body = multipart(&parts);
        let form = parse_form(&body, &content_type(), &small_limits(), Dialect::Extended)
            .await
            .unwrap();
        assert_eq!(form.prompt.as_deref(), Some("  Context terms: canoe.  "));
        let form = parse_form(&body, &content_type(), &small_limits(), Dialect::Canary)
            .await
            .unwrap();
        assert_eq!(form.prompt, None);
        let mut blank = good_parts();
        blank.push(part("prompt", None, b" \n"));
        let form = parse_form(
            &multipart(&blank),
            &content_type(),
            &small_limits(),
            Dialect::Extended,
        )
        .await
        .unwrap();
        assert_eq!(form.prompt, None);
        let mut twice = good_parts();
        twice.push(part("prompt", None, b"a"));
        twice.push(part("prompt", None, b"b"));
        assert!(parse_form(
            &multipart(&twice),
            &content_type(),
            &small_limits(),
            Dialect::Extended
        )
        .await
        .is_err());
    }

    #[tokio::test]
    async fn the_extended_dialect_takes_timestamps_diarization_and_a_target() {
        let mut parts = good_parts();
        parts.push(part("response_format", None, b"verbose_json"));
        parts.push(part("timestamp_granularities[]", None, b"word"));
        parts.push(part("timestamp_granularities[]", None, b"segment"));
        parts.push(part("diarization", None, b"true"));
        parts.push(part("target_language", None, b"de"));
        let form = parse_form(
            &multipart(&parts),
            &content_type(),
            &small_limits(),
            Dialect::Extended,
        )
        .await
        .unwrap();
        assert_eq!(form.response_format.as_deref(), Some("verbose_json"));
        assert_eq!(form.granularities, vec!["word", "segment"]);
        assert!(form.diarization);
        assert_eq!(form.target_language.as_deref(), Some("de"));
        for (name, value) in [
            ("timestamp_granularities[]", "word"),
            ("diarization", "true"),
            ("target_language", "de"),
        ] {
            let mut parts = good_parts();
            parts.push(part(name, None, value.as_bytes()));
            let err = parse(&multipart(&parts), &small_limits())
                .await
                .unwrap_err();
            assert_eq!(err.status(), StatusCode::BAD_REQUEST, "{name}");
        }
        let mut bad = good_parts();
        bad.push(part("diarization", None, b"maybe"));
        let err = parse_form(
            &multipart(&bad),
            &content_type(),
            &small_limits(),
            Dialect::Extended,
        )
        .await
        .map(|_| ())
        .unwrap_err();
        assert!(matches!(err, Error::Invalid(m) if m.contains("diarization")));
    }

    #[tokio::test]
    async fn repeated_field_is_400() {
        let mut parts = good_parts();
        parts.push(part("model", None, b"again"));
        let err = parse(&multipart(&parts), &small_limits())
            .await
            .unwrap_err();
        assert_eq!(err, Error::Invalid("field \"model\" is repeated".into()));
    }

    #[tokio::test]
    async fn clip_formats_keep_json_usage_and_render_text_or_clip_times() {
        for name in [
            None,
            Some(""),
            Some("json"),
            Some("text"),
            Some("verbose_json"),
        ] {
            let mut parts = good_parts();
            if let Some(name) = name {
                parts.push(part("response_format", None, name.as_bytes()));
            }
            let (req, format) = canary_request(
                &multipart(&parts),
                &content_type(),
                &small_limits(),
                &languages(&["zh"]),
            )
            .await
            .unwrap();
            let permit = Arc::new(Semaphore::new(1)).acquire_owned().await.unwrap();
            let response = transcription_task(permit, format, move |_| {
                let clips = clip_ranges(31 * SAMPLE_RATE, CLIP_SECONDS * SAMPLE_RATE)
                    .zip(["你好", "世界"])
                    .map(|(range, text)| Clip {
                        text: text.into(),
                        end: range.end,
                    })
                    .collect();
                Ok((clips, req.language))
            })
            .await
            .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            let (head, body) = response.into_parts();
            let bytes = axum::body::to_bytes(body, 4096).await.unwrap();
            if name == Some("text") {
                assert_eq!(
                    head.headers[header::CONTENT_TYPE],
                    "text/plain; charset=utf-8"
                );
                assert_eq!(bytes, "你好世界\n");
                continue;
            }
            assert_eq!(head.headers[header::CONTENT_TYPE], "application/json");
            let reply: Value = serde_json::from_slice(&bytes).unwrap();
            if name == Some("verbose_json") {
                assert_eq!(
                    reply,
                    json!({
                        "task": "transcribe", "language": "zh", "duration": 31.0, "text": "你好世界",
                        "segments": [
                            {"id": 0, "seek": 0, "start": 0.0, "end": 15.5, "text": "你好"},
                            {"id": 1, "seek": 0, "start": 15.5, "end": 31.0, "text": "世界"}
                        ]
                    })
                );
            } else {
                assert_eq!(reply, transcription_reply("你好世界", 31 * SAMPLE_RATE));
            }
        }
    }

    #[tokio::test]
    async fn an_empty_clip_has_no_segment_but_keeps_its_time() {
        let clips = ["", "a", "", "b"]
            .iter()
            .zip(1..)
            .map(|(text, end)| Clip {
                text: text.to_string(),
                end: end * SAMPLE_RATE,
            })
            .collect();
        let body = clip_reply(clips, "en", Format::VerboseJson).into_body();
        let bytes = axum::body::to_bytes(body, 4096).await.unwrap();
        let reply: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(reply["duration"], 4.0);
        assert_eq!(
            reply["segments"],
            json!([
                {"id": 0, "seek": 0, "start": 1.0, "end": 2.0, "text": "a"},
                {"id": 1, "seek": 0, "start": 3.0, "end": 4.0, "text": "b"}
            ])
        );
    }

    #[test]
    fn only_all_zero_samples_are_silent() {
        assert!(is_silent(&[0; 4]));
        assert!(!is_silent(&[0, 0, 1, 0]));
    }

    #[tokio::test]
    async fn bad_response_format_is_400() {
        for name in ["srt", "vtt", "unknown"] {
            let mut parts = good_parts();
            parts.push(part("response_format", None, name.as_bytes()));
            let err = parse(&multipart(&parts), &small_limits())
                .await
                .unwrap_err();
            assert_eq!(err.status(), StatusCode::BAD_REQUEST);
            assert!(matches!(err, Error::Invalid(m) if m.contains(&format!("{name:?}"))));
        }
    }

    #[tokio::test]
    async fn non_multipart_content_type_is_400() {
        let err = parse_transcription(b"{}", "application/json", &small_limits(), &[])
            .await
            .unwrap_err();
        assert_eq!(err.status(), StatusCode::BAD_REQUEST);
    }

    /// The default body cap leaves room above the file cap, and a file at
    /// its cap passes both length checks: it fails later, as not a WAV.
    #[tokio::test]
    async fn a_file_at_its_cap_fits_the_body_cap() {
        let limits = Limits::default();
        assert!(limits.max_body >= limits.max_file + FRAMING_ALLOWANCE);
        let limits = Limits {
            max_file: 512,
            max_body: 512 + 256,
            max_inflight: 1,
        };
        let body = multipart(&[
            part("file", Some("a.wav"), &[b'x'; 512]),
            part("model", None, b"canary"),
        ]);
        assert!(body.len() <= limits.max_body, "{}", body.len());
        let err = parse(&body, &limits).await.unwrap_err();
        assert_eq!(err.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE, "{err:?}");
        let body = multipart(&[
            part("file", Some("a.wav"), &[b'x'; 513]),
            part("model", None, b"canary"),
        ]);
        let err = parse(&body, &limits).await.unwrap_err();
        assert!(
            matches!(err, Error::TooLarge(ref m) if m.contains("audio file")),
            "{err:?}"
        );
    }

    #[tokio::test]
    async fn body_above_the_limit_is_413_before_parsing() {
        let limits = Limits {
            max_file: 32,
            max_body: 64,
            max_inflight: 1,
        };
        // Not even multipart: the length check runs first.
        let err = parse(&[b'x'; 65], &limits).await.unwrap_err();
        assert_eq!(err.status(), StatusCode::PAYLOAD_TOO_LARGE);
        assert!(matches!(err, Error::TooLarge(_)));
    }

    fn pinned_frontend() -> Frontend {
        Frontend {
            kind: "mel".into(),
            num_mels: 128,
            sample_rate: 16_000,
            n_fft: 512,
            win_length: 400,
            hop_length: 160,
            window: "hann".into(),
            normalize: "per_feature".into(),
            pre_emphasis: 0.97,
            f_min: 0.0,
            f_max: 8000.0,
        }
    }

    /// The pinned file's front end is the default recipe, the header's
    /// f32 pre-emphasis aside; another hop is honoured; a window or rate
    /// the worker cannot compute is refused by name at load, not
    /// transcribed with the wrong preprocessing.
    #[test]
    fn mel_front_end_follows_the_frontend_and_refuses_what_it_cannot_compute() {
        assert_eq!(
            mel_front_end(&pinned_frontend()).unwrap().config(),
            &MelConfig {
                preemph: f64::from(0.97f32),
                ..MelConfig::default()
            }
        );

        let mut hop = pinned_frontend();
        hop.hop_length = 320;
        assert_eq!(mel_front_end(&hop).unwrap().config().hop, 320);

        let mut window = pinned_frontend();
        window.window = "hamming".into();
        let err = mel_front_end(&window).unwrap_err().to_string();
        assert!(err.contains("stt.frontend.window"), "{err}");

        let mut rate = pinned_frontend();
        rate.sample_rate = 8_000;
        let err = mel_front_end(&rate).unwrap_err().to_string();
        assert!(err.contains("sample_rate"), "{err}");

        let mut fft = pinned_frontend();
        fft.n_fft = 500;
        let err = mel_front_end(&fft).unwrap_err().to_string();
        assert!(err.contains("power of two"), "{err}");

        // A header cannot make a clip arbitrarily expensive.
        let mut tiny_hop = pinned_frontend();
        tiny_hop.hop_length = 1;
        let err = mel_front_end(&tiny_hop).unwrap_err().to_string();
        assert!(err.contains("hop_length"), "{err}");
        let mut huge_hop = pinned_frontend();
        huge_hop.hop_length = MAX_HOP + 1;
        let err = mel_front_end(&huge_hop).unwrap_err().to_string();
        assert!(err.contains("hop_length"), "{err}");
        let mut huge_fft = pinned_frontend();
        huge_fft.n_fft = 65_536;
        let err = mel_front_end(&huge_fft).unwrap_err().to_string();
        assert!(err.contains("n_fft"), "{err}");

        // The fields pass, the filterbank they describe does not: refused
        // at load, not on every request.
        let mut subnormal = pinned_frontend();
        subnormal.f_max = f32::from_bits(1);
        let err = mel_front_end(&subnormal).unwrap_err().to_string();
        assert!(err.contains("filterbank"), "{err}");
    }

    #[test]
    fn clips_are_equal_and_never_a_stub() {
        let ranges = |len, max| clip_ranges(len, max).collect::<Vec<_>>();
        assert_eq!(ranges(10, 30), vec![0..10]);
        assert_eq!(ranges(30, 30), vec![0..30]);
        assert_eq!(ranges(31, 30), vec![0..15, 15..31]);
        assert_eq!(
            ranges(131, 30),
            vec![0..26, 26..52, 52..78, 78..104, 104..131]
        );
        assert_eq!(ranges(0, 30), vec![0..0]);
        // Every clip is within the cap and the clips tile the input.
        for len in [1usize, 29, 30, 31, 59, 60, 61, 1000] {
            let r = ranges(len, 30);
            assert!(r.iter().all(|c| c.len() <= 30), "{len}: {r:?}");
            assert_eq!(r.first().unwrap().start, 0);
            assert_eq!(r.last().unwrap().end, len);
            assert!(r.windows(2).all(|w| w[0].end == w[1].start), "{len}: {r:?}");
        }
    }

    #[test]
    fn join_clips_omits_space_between_unspaced_scripts_while_keeping_word_boundaries() {
        // Pure Chinese and Japanese (Han, Hiragana, Katakana, prolonged mark, iteration/zero, Bopomofo, Ext B, halfwidth Katakana).
        assert_eq!(join_clips(&["今天天气", "很好"]), "今天天气很好");
        assert_eq!(
            join_clips(&["今日は", "いい天気です"]),
            "今日はいい天気です"
        );
        assert_eq!(join_clips(&["東京", "タワー"]), "東京タワー");
        assert_eq!(join_clips(&["コーヒー", "を飲む"]), "コーヒーを飲む");
        assert_eq!(join_clips(&["日", "々"]), "日々");
        assert_eq!(join_clips(&["二", "〇二六"]), "二〇二六");
        assert_eq!(join_clips(&["ㄅㄆ", "ㄇㄈ"]), "ㄅㄆㄇㄈ");
        assert_eq!(join_clips(&["ｱｲｳ", "ｴｵ"]), "ｱｲｳｴｵ");
        assert_eq!(
            join_clips(&["\u{20000}", "\u{20001}"]),
            "\u{20000}\u{20001}"
        );
        assert_eq!(join_clips(&["\u{1B002}", "の"]), "\u{1B002}の");

        // Thai, Lao, Khmer and Myanmar.
        assert_eq!(join_clips(&["สวัสดี", "ครับ"]), "สวัสดีครับ");
        assert_eq!(join_clips(&["ສະບາຍ", "ດີ"]), "ສະບາຍດີ");
        assert_eq!(join_clips(&["សួស្តី", "អ្នក"]), "សួស្តីអ្នក");
        assert_eq!(join_clips(&["မင်္ဂလာ", "ပါ"]), "မင်္ဂလာပါ");
        assert_eq!(join_clips(&["ใช้", "Whisper"]), "ใช้ Whisper");

        // English, accented Latin, and Korean Hangul preserve word boundaries.
        assert_eq!(join_clips(&["Hello", "world"]), "Hello world");
        assert_eq!(
            join_clips(&["Hello world.", "How are you?"]),
            "Hello world. How are you?"
        );
        assert_eq!(join_clips(&["café", "naïve"]), "café naïve");
        assert_eq!(
            join_clips(&["안녕하세요", "반갑습니다"]),
            "안녕하세요 반갑습니다"
        );

        // Mixed CJK and Latin keep a word boundary around Latin words.
        assert_eq!(join_clips(&["我用了", "Whisper"]), "我用了 Whisper");
        assert_eq!(join_clips(&["Whisper", "模型很好用"]), "Whisper 模型很好用");
        assert_eq!(join_clips(&["Hello", "世界"]), "Hello 世界");
        assert_eq!(join_clips(&["Hello,", "世界"]), "Hello, 世界");
        assert_eq!(join_clips(&["你好。", "Hello"]), "你好。 Hello");

        // CJK punctuation joins tightly with CJK and hugs opening/closing marks across Latin.
        assert_eq!(
            join_clips(&["今天天气很好。", "我们去散步吧。"]),
            "今天天气很好。我们去散步吧。"
        );
        assert_eq!(
            join_clips(&["今天天气很好", "，我们去散步。"]),
            "今天天气很好，我们去散步。"
        );
        assert_eq!(join_clips(&["真的吗？", "是的！"]), "真的吗？是的！");
        assert_eq!(join_clips(&["她说", "「你好」"]), "她说「你好」");
        assert_eq!(
            join_clips(&["「你好。」", "「再见。」"]),
            "「你好。」「再见。」"
        );
        assert_eq!(
            join_clips(&["我用了 Rust", "，效果很好。"]),
            "我用了 Rust，效果很好。"
        );
        assert_eq!(
            join_clips(&["他提到了「", "Whisper", "」模型"]),
            "他提到了「Whisper」模型"
        );
        assert_eq!(join_clips(&["Whisper・", "Canary"]), "Whisper・Canary");
        assert_eq!(join_clips(&["Whisper", "・Canary"]), "Whisper・Canary");
        assert_eq!(join_clips(&["Hello", "（中文）"]), "Hello （中文）");
        assert_eq!(
            join_clips(&["你好（Hello）", "world"]),
            "你好（Hello） world"
        );

        // Digits never glue together across clip boundaries.
        assert_eq!(join_clips(&["2025", "2026"]), "2025 2026");
        assert_eq!(join_clips(&["Chapter 1", "2"]), "Chapter 1 2");
        assert_eq!(join_clips(&["2026", "年"]), "2026 年");
        assert_eq!(join_clips(&["第", "3章"]), "第 3章");
        assert_eq!(join_clips(&["二〇二六", "年"]), "二〇二六年");

        // Empty and whitespace-only clips (including ideographic space) are skipped.
        assert_eq!(join_clips::<&str>(&[]), "");
        assert_eq!(join_clips(&[""]), "");
        assert_eq!(join_clips(&["", "   ", "\t\n", "\u{3000}"]), "");
        assert_eq!(join_clips(&["", "你好", "", "世界", ""]), "你好世界");
        assert_eq!(join_clips(&["你好", "\u{3000}", "世界"]), "你好世界");
        assert_eq!(
            join_clips(&["", "Hello", "   ", "world", ""]),
            "Hello world"
        );

        // Pre-existing outer whitespace does not create double spaces or stray CJK gaps;
        // internal whitespace within a clip is preserved untouched.
        assert_eq!(join_clips(&["Hello ", "world"]), "Hello world");
        assert_eq!(join_clips(&["Hello", " world"]), "Hello world");
        assert_eq!(join_clips(&["Hello ", " world"]), "Hello world");
        assert_eq!(join_clips(&["你好 ", "世界"]), "你好世界");
        assert_eq!(join_clips(&["你好", " 世界"]), "你好世界");
        assert_eq!(
            join_clips(&["  Hello   world  ", "  again  "]),
            "Hello   world again"
        );

        // Multi-clip sequences with alternating scripts, punctuation, and empty clips.
        assert_eq!(
            join_clips(&["第一段", "", "第二段。", "第三段"]),
            "第一段第二段。第三段"
        );
        assert_eq!(
            join_clips(&["今天讨论", "Whisper", "和", "Canary", "两个模型。"]),
            "今天讨论 Whisper 和 Canary 两个模型。"
        );
        assert_eq!(
            join_clips(&[
                "前半は日本語",
                "です。",
                "",
                "Next is English.",
                "後半も",
                "日本語です。",
            ]),
            "前半は日本語です。 Next is English. 後半も日本語です。"
        );
    }

    #[tokio::test]
    async fn stereo_wav_is_415() {
        let body = multipart(&[
            part("file", Some("a.wav"), &wav(2, &SAMPLES)),
            part("model", None, b"m"),
        ]);
        let err = parse(&body, &small_limits()).await.unwrap_err();
        assert_eq!(err.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);
        assert!(matches!(err, Error::UnsupportedMedia(m) if m.contains("channel count 2")));
    }

    #[tokio::test]
    async fn non_wav_file_is_415() {
        let body = multipart(&[
            part("file", Some("a.mp3"), b"ID3\x04\x00\x00\x00\x00\x00\x00"),
            part("model", None, b"m"),
        ]);
        let err = parse(&body, &small_limits()).await.unwrap_err();
        assert_eq!(err.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);
    }

    #[test]
    fn other_prompt_errors_and_failures_map_to_500_or_cancelled() {
        let e = anyhow::Error::from(PromptError::MissingSpecial("pnc".into()));
        assert_eq!(
            compute_error(e, true).status(),
            StatusCode::INTERNAL_SERVER_ERROR
        );
        let e = anyhow::anyhow!("graph compute cancelled");
        assert_eq!(compute_error(e, true), Error::Cancelled);
        let e = anyhow::anyhow!("graph compute failed with status 2");
        assert_eq!(
            compute_error(e, false).status(),
            StatusCode::INTERNAL_SERVER_ERROR
        );
    }

    #[test]
    fn dropping_the_guard_sets_its_own_flag() {
        let gone = Arc::new(AtomicBool::new(false));
        let other = Arc::new(AtomicBool::new(false));
        let guard = Guard { gone: gone.clone() };
        assert!(!gone.load(Ordering::SeqCst));
        drop(guard);
        assert!(gone.load(Ordering::SeqCst));
        assert!(!other.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn error_renders_the_openai_shape() {
        let resp = Error::TooLarge("too big".into()).into_response();
        assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["error"]["code"], 413);
        assert_eq!(v["error"]["message"], "too big");
        assert_eq!(v["error"]["type"], "invalid_request_error");
        assert_eq!(Error::Cancelled.status().as_u16(), 499);
    }

    /// Cancellation rests on axum dropping a handler's future when its
    /// HTTP/1 client closes the socket mid-request: the [`Guard`] inside
    /// drops with it. A served route pins that, without a model.
    #[tokio::test]
    async fn a_client_that_leaves_mid_request_drops_the_handler() {
        use std::time::{Duration, Instant};
        use tokio::io::AsyncWriteExt;

        let gone = Arc::new(AtomicBool::new(false));
        let flag = gone.clone();
        let app = Router::new().route(
            "/slow",
            post(move || {
                let flag = flag.clone();
                async move {
                    let _guard = Guard { gone: flag };
                    tokio::time::sleep(Duration::from_secs(30)).await;
                    "done"
                }
            }),
        );
        let addr = serve(app).await;

        let mut sock = tokio::net::TcpStream::connect(addr).await.unwrap();
        sock.write_all(b"POST /slow HTTP/1.1\r\nHost: t\r\nContent-Length: 0\r\n\r\n")
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert!(
            !gone.load(Ordering::SeqCst),
            "the handler ran before the client left"
        );
        drop(sock);

        let deadline = Instant::now() + Duration::from_secs(5);
        while !gone.load(Ordering::SeqCst) && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(
            gone.load(Ordering::SeqCst),
            "the handler kept running after its client left"
        );
    }

    /// Serves `app` on a loopback port and returns its address.
    pub(crate) async fn serve(app: Router) -> std::net::SocketAddr {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        addr
    }

    /// A body of `chunks` chunks of `size` bytes, counting what is read.
    fn counting_body(
        chunks: usize,
        size: usize,
        read: Arc<std::sync::atomic::AtomicUsize>,
    ) -> Body {
        use futures::StreamExt as _;
        let stream = futures::stream::iter(0..chunks).map(move |_| {
            read.fetch_add(size, Ordering::SeqCst);
            Ok::<_, std::io::Error>(Bytes::from(vec![0u8; size]))
        });
        Body::from_stream(stream)
    }

    #[tokio::test]
    async fn a_refused_body_is_read_to_the_end_before_the_refusal() {
        use futures::StreamExt as _;
        let limits = Limits {
            max_file: 8,
            max_body: 100,
            max_inflight: 1,
        };
        // over the cap while streaming: the whole 1000 bytes are read first
        let read = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let err = read_body(
            &HeaderMap::new(),
            counting_body(10, 100, read.clone()),
            &limits,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, Error::TooLarge(_)), "{err:?}");
        assert_eq!(read.load(Ordering::SeqCst), 1000);
        let mut headers = HeaderMap::new();
        headers.insert(header::CONTENT_LENGTH, "1000".parse().unwrap());
        let read = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let err = read_body(&headers, counting_body(10, 100, read.clone()), &limits)
            .await
            .unwrap_err();
        assert_eq!(err.status(), StatusCode::PAYLOAD_TOO_LARGE);
        assert_eq!(read.load(Ordering::SeqCst), 1000);
        let inflight = Arc::new(Semaphore::new(1));
        let _held = inflight.clone().try_acquire_owned().unwrap();
        let read = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let err = read_transcription_with(
            &inflight,
            &HeaderMap::new(),
            counting_body(5, 100, read.clone()),
            &limits,
            true,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, Error::Busy(_)));
        assert_eq!(read.load(Ordering::SeqCst), 500);
        let read = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let ok = read_body(&HeaderMap::new(), counting_body(2, 50, read), &limits)
            .await
            .unwrap();
        assert_eq!(ok.len(), 100);
        let _ = futures::stream::empty::<()>().next().await;
    }

    #[tokio::test]
    async fn a_full_queue_is_a_429_and_a_long_wait_a_503_with_retry_after() {
        let limits = Limits {
            max_file: 8,
            max_body: 4096,
            max_inflight: 1,
        };
        let inflight = Arc::new(Semaphore::new(1));
        let mut headers = HeaderMap::new();
        headers.insert(
            header::CONTENT_TYPE,
            "multipart/form-data; boundary=x".parse().unwrap(),
        );
        let (permit, body, _) =
            read_transcription_with(&inflight, &headers, Body::from(vec![0u8; 4]), &limits, true)
                .await
                .unwrap();
        assert_eq!(body.len(), 4);
        let refused =
            read_transcription_with(&inflight, &headers, Body::from(vec![0u8; 4]), &limits, true)
                .await
                .unwrap_err();
        assert!(
            matches!(&refused, Error::Busy(m) if m.contains("1 requests queued")),
            "{refused:?}"
        );
        assert_eq!(refused.status(), StatusCode::TOO_MANY_REQUESTS);
        let res = refused.into_response();
        assert_eq!(res.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(res.headers()[header::RETRY_AFTER], RETRY_AFTER_SECONDS);
        drop(permit);
        assert!(read_transcription_with(
            &inflight,
            &headers,
            Body::from(vec![0u8; 4]),
            &limits,
            true
        )
        .await
        .is_ok());
        let late = Error::Unavailable("waited".into());
        assert_eq!(late.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            late.into_response().headers()[header::RETRY_AFTER],
            RETRY_AFTER_SECONDS
        );
    }

    #[tokio::test]
    async fn read_body_caps_the_stream_and_the_declared_length() {
        let limits = Limits {
            max_file: 8,
            max_body: 16,
            max_inflight: 1,
        };
        let mut headers = HeaderMap::new();
        headers.insert(header::CONTENT_LENGTH, "17".parse().unwrap());
        let err = read_body(&headers, Body::from(vec![0u8; 17]), &limits)
            .await
            .unwrap_err();
        assert_eq!(err.status(), StatusCode::PAYLOAD_TOO_LARGE);

        // A stream with no declared length still stops at the cap.
        let stream = futures::stream::iter(vec![
            Ok::<_, std::io::Error>(Bytes::from(vec![0u8; 10])),
            Ok(Bytes::from(vec![0u8; 10])),
        ]);
        let err = read_body(&HeaderMap::new(), Body::from_stream(stream), &limits)
            .await
            .unwrap_err();
        assert_eq!(err.status(), StatusCode::PAYLOAD_TOO_LARGE);

        let ok = read_body(&HeaderMap::new(), Body::from(vec![0u8; 16]), &limits)
            .await
            .unwrap();
        assert_eq!(ok.len(), 16);
    }

    #[test]
    fn a_prompt_with_a_nul_or_over_the_limit_is_a_400() {
        assert_eq!(
            check_prompt("Context: canoe.".into()).unwrap(),
            "Context: canoe."
        );
        for bad in ["a\0b".to_string(), "x".repeat(MAX_PROMPT_BYTES + 1)] {
            assert!(matches!(check_prompt(bad), Err(Error::Invalid(_))));
        }
        assert!(check_prompt("x".repeat(MAX_PROMPT_BYTES)).is_ok());
    }
}
