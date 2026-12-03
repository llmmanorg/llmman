//! Speech worker of the Nemotron streaming ASR models (Nemotron Speech Streaming 0.6B,
//! Nemotron 3.5 ASR Streaming 0.6B): `POST /v1/audio/transcriptions` over the
//! cache-aware encoder and RNN-T decoder ([`super::asr_stream`]), `GET /v1/realtime`
//! ([`super::asr_realtime`]) and the discovery routes. Requests are parsed and bounded
//! like the other workers' ([`super::server`]); a file goes in whole and is read in chunks.
//!
//! `language` is the multilingual model's prompt (a locale, a bare code or `auto`, which is
//! also the default); the English model takes English or nothing. `chunk_ms` is 80, 160,
//! 320 (multilingual only), 560 or 1120; a file uses 1120.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::Result;
use axum::body::Body;
use axum::extract::{DefaultBodyLimit, State};
use axum::http::{header, HeaderMap, HeaderValue};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::json;
use tokio::sync::Semaphore;

use super::align::{self, Word};
use super::asr::{AsrHParams, AsrModel, Prompt, Prompts, Vocab};
use super::asr_encoder::Encoder;
use super::asr_realtime;
use super::asr_stream::{ChunkOut, Stream};
use super::realtime::Config;
use super::rnnt::Emitted;
use super::server::{
    compute_error, decode_wav, discovery, parse_form, read_transcription_with, response_format,
    take_turn, Dialect, Error, Guard, Limits, FRAMING_ALLOWANCE, NOT_SUPPORTED, SAMPLE_RATE,
};
use super::transcript::{self, Format, Granularity, Timing};
use crate::mediagen::backend::Backend;
use crate::mediagen::http;

/// Largest WAV the route takes: an hour of 16 kHz PCM16 and its header.
pub const MAX_FILE: usize = 112 << 20;
pub const MAX_SECONDS: usize = 3600;
/// Requests the worker holds at once: one running, the rest queued.
pub const QUEUE_SLOTS: usize = 8;
pub const QUEUE_WAIT_SECONDS: u64 = 300;
/// 13 frames of lookahead = a 1120 ms chunk, the most accurate setting of the model cards.
pub const OFFLINE_RIGHT_CONTEXT: usize = 13;
/// Seconds of audio the offline route pushes between two looks at the abort flag.
const OFFLINE_BLOCK_SECONDS: usize = 4;
/// Most 1 ms sleeps a block of a file waits for realtime sessions.
const YIELD_STEPS: u32 = 50;
pub const FRAME_SECONDS: f64 = 0.08;

pub fn limits() -> Limits {
    Limits {
        max_file: MAX_FILE,
        max_body: MAX_FILE + FRAMING_ALLOWANCE,
        max_inflight: QUEUE_SLOTS,
    }
}

/// Rejects audio too short for the front end or over the limit.
pub fn check_length(samples: usize, hop: usize) -> Result<(), Error> {
    if samples < 2 * hop {
        return Err(Error::Invalid(format!(
            "the audio is too short: {samples} samples, the minimum is {} ({} ms)",
            2 * hop,
            2 * hop * 1000 / SAMPLE_RATE
        )));
    }
    if samples > MAX_SECONDS * SAMPLE_RATE {
        return Err(Error::Invalid(format!(
            "the audio is {:.1} s, the limit is {MAX_SECONDS} s",
            samples as f64 / SAMPLE_RATE as f64
        )));
    }
    Ok(())
}

/// The prompt for a `language` field, a 400 when the model has none.
pub fn resolve_prompt(prompts: &Prompts, language: Option<&str>) -> Result<Prompt, Error> {
    prompts
        .resolve(language.unwrap_or(""))
        .map_err(|e| Error::Invalid(e.to_string()))
}

pub fn resolve_right(
    hp: &AsrHParams,
    chunk_ms: Option<usize>,
    default: usize,
) -> Result<usize, Error> {
    match chunk_ms {
        None => Ok(default),
        Some(ms) => hp
            .right_ctx_for_ms(ms)
            .map_err(|e| Error::Invalid(e.to_string())),
    }
}

#[derive(Debug, Clone, Default)]
pub struct Options {
    pub language: Option<String>,
    pub chunk_ms: Option<usize>,
    /// Time the words (`verbose_json`, `srt`, `vtt`).
    pub timing: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Transcript {
    pub text: String,
    /// The language asked for, or what the model tagged under `auto` (empty if none).
    pub language: String,
    pub timing: Option<Timing>,
}

pub struct AsrWorker {
    // Dropped in this order: the encoders' buffers and the weights before
    // their backend.
    encoders: HashMap<usize, Encoder>,
    model: AsrModel,
    be: Backend,
}

impl AsrWorker {
    pub fn new(be: Backend, model: AsrModel) -> AsrWorker {
        AsrWorker {
            encoders: HashMap::new(),
            model,
            be,
        }
    }

    pub fn prompt(&self, language: Option<&str>) -> Result<Prompt, Error> {
        resolve_prompt(&self.model.prompts, language)
    }

    pub fn right_for(&self, chunk_ms: Option<usize>, default: usize) -> Result<usize, Error> {
        resolve_right(&self.model.hp, chunk_ms, default)
    }

    /// The caller holds the worker lock.
    pub fn set_abort_flag(&mut self, gone: Arc<AtomicBool>) {
        self.be.set_abort_flag(gone);
    }

    fn ensure_encoder(&mut self, right: usize) -> Result<()> {
        if !self.encoders.contains_key(&right) {
            let t0 = Instant::now();
            let enc = Encoder::new(&self.model, &self.be, right)?;
            eprintln!(
                "[llmman] asr: positional projections for {} ms chunks in {:.2?}",
                AsrHParams::chunk_ms(right),
                t0.elapsed()
            );
            self.encoders.insert(right, enc);
        }
        Ok(())
    }

    pub fn new_stream(&mut self, right: usize, prompt: &Prompt) -> Result<Stream> {
        self.ensure_encoder(right)?;
        Stream::new(&self.model, &self.be, right, prompt)
    }

    /// Pushes `pcm` and runs the chunks it completes; `finish` ends the stream.
    /// The caller holds the worker lock.
    pub fn advance(
        &mut self,
        stream: &mut Stream,
        pcm: &[i16],
        finish: bool,
    ) -> Result<Vec<ChunkOut>> {
        self.ensure_encoder(stream.right_ctx())?;
        if !pcm.is_empty() {
            stream.push(&self.model, pcm)?;
        }
        let enc = &self.encoders[&stream.right_ctx()];
        stream.advance(&self.model, &self.be, enc, finish)
    }

    pub fn vocab(&self) -> &Vocab {
        &self.model.vocab
    }
}

/// Locks the worker for one step, `gone` aborting the compute in it.
fn locked<'a>(
    worker: &'a Mutex<AsrWorker>,
    gone: &Arc<AtomicBool>,
) -> std::sync::MutexGuard<'a, AsrWorker> {
    let mut w = worker.lock().unwrap_or_else(|e| e.into_inner());
    w.set_abort_flag(gone.clone());
    w
}

/// An offline request's stream, freed under the worker lock on every exit: its buffers are on
/// the backend a realtime step may be using. Never drop it while holding the lock.
struct Held<'a> {
    stream: Option<Stream>,
    worker: &'a Mutex<AsrWorker>,
}

impl<'a> Held<'a> {
    fn new(worker: &'a Mutex<AsrWorker>) -> Held<'a> {
        Held {
            stream: None,
            worker,
        }
    }
}

impl Drop for Held<'_> {
    fn drop(&mut self) {
        if self.stream.is_some() {
            let _worker = self.worker.lock().unwrap_or_else(|e| e.into_inner());
            self.stream = None;
        }
    }
}

/// The worker is locked per few seconds of audio, not per request, so realtime sessions and
/// other requests step in between.
pub fn transcribe(
    worker: &Mutex<AsrWorker>,
    waiting: &AtomicUsize,
    samples: &[i16],
    opts: &Options,
    gone: &Arc<AtomicBool>,
) -> Result<Transcript, Error> {
    let cancelled = || gone.load(Ordering::SeqCst);
    let (prompt, right) = {
        let w = locked(worker, gone);
        check_length(samples.len(), w.model.hp.hop)?;
        (
            w.prompt(opts.language.as_deref())?,
            w.right_for(opts.chunk_ms, OFFLINE_RIGHT_CONTEXT)?,
        )
    };
    let duration = samples.len() as f64 / SAMPLE_RATE as f64;
    let t0 = Instant::now();
    let mut held = Held::new(worker);
    held.stream = Some(
        locked(worker, gone)
            .new_stream(right, &prompt)
            .map_err(|e| compute_error(e, cancelled()))?,
    );
    let Some(stream) = held.stream.as_mut() else {
        unreachable!("set above");
    };
    let (mut encode, mut decode, mut chunks) = (Duration::ZERO, Duration::ZERO, 0usize);
    let blocks = samples
        .chunks(OFFLINE_BLOCK_SECONDS * SAMPLE_RATE)
        .map(|b| (b, false))
        .chain([(&samples[..0], true)]);
    for (block, finish) in blocks {
        if cancelled() {
            return Err(Error::Cancelled);
        }
        let mut courtesy = 0;
        while waiting.load(Ordering::SeqCst) > 0 && courtesy < YIELD_STEPS && !cancelled() {
            std::thread::sleep(Duration::from_millis(1));
            courtesy += 1;
        }
        let outs = locked(worker, gone)
            .advance(stream, block, finish)
            .map_err(|e| compute_error(e, cancelled()))?;
        for c in outs {
            encode += c.encode;
            decode += c.decode;
            chunks += 1;
        }
    }
    let text = stream.text();
    let language = stream.language();
    let timing = opts.timing.then(|| {
        let w = worker.lock().unwrap_or_else(|e| e.into_inner());
        timing_of(w.vocab(), stream.tokens(), duration)
    });
    eprintln!(
        "[llmman] asr: {duration:.1} s of audio in {chunks} chunks of {} ms: encoder \
         {encode:.2?}, decoder {decode:.2?}, total {:.2?}, {} tokens, language {}",
        AsrHParams::chunk_ms(right),
        t0.elapsed(),
        stream.tokens().len(),
        if language.is_empty() { "-" } else { &language }
    );
    Ok(Transcript {
        text,
        language,
        timing,
    })
}

/// A word runs from the frame of its first token to the frame after its last. A transducer
/// emits a token when the frame completing it arrives, so these are emission times.
pub fn timing_of(vocab: &Vocab, tokens: &[Emitted], duration: f64) -> Timing {
    let mut words: Vec<Word> = Vec::new();
    let mut open = false;
    for e in tokens {
        let Some(piece) = vocab.piece(e.token) else {
            continue;
        };
        let (text, joins) = super::asr::word_piece(piece);
        if text.is_empty() {
            open &= joins;
            continue;
        }
        let start = (e.frame as f64 * FRAME_SECONDS).min(duration);
        let end = ((e.frame + 1) as f64 * FRAME_SECONDS).min(duration);
        match (open && joins, words.last_mut()) {
            (true, Some(w)) => {
                w.text.push_str(&text);
                w.end = end;
            }
            _ => words.push(Word {
                text,
                start,
                end,
                speaker: None,
            }),
        }
        open = true;
    }
    let segments = align::segments(&words);
    Timing {
        words,
        segments,
        duration,
    }
}

pub(super) struct Server {
    pub(super) worker: Mutex<AsrWorker>,
    limits: Limits,
    inflight: Arc<Semaphore>,
    /// One permit: whoever holds it has the model for a request or a
    /// realtime step; requests queue for it in order.
    pub(super) turn: Arc<Semaphore>,
    pub(super) queue_wait: Duration,
    pub(super) realtime: Config,
    /// Realtime batches waiting for the worker lock. The std mutex is not fair: a file yields to
    /// them between blocks or a long file starves the sessions.
    pub(super) waiting: AtomicUsize,
    pub(super) model: String,
    /// The model's header and prompts, readable without the worker lock.
    pub(super) hp: AsrHParams,
    pub(super) prompts: Prompts,
}

type Shared = Arc<Server>;

fn render(format: Format, gran: Granularity, out: Transcript) -> Result<Response, Error> {
    let language = if out.language.is_empty() {
        "und"
    } else {
        &out.language
    };
    let mut res = match format {
        Format::Json => Json(json!({"text": out.text})).into_response(),
        Format::Text => (
            [(header::CONTENT_TYPE, format.content_type())],
            format!("{}\n", out.text),
        )
            .into_response(),
        Format::VerboseJson => match &out.timing {
            Some(t) => Json(transcript::verbose_json(
                "transcribe",
                language,
                &out.text,
                t,
                gran,
            ))
            .into_response(),
            None => Json(json!({"task": "transcribe", "language": language, "text": out.text}))
                .into_response(),
        },
        Format::Srt | Format::Vtt => {
            let Some(t) = &out.timing else {
                return Err(Error::Failed("no word times were computed".into()));
            };
            let body = if format == Format::Srt {
                transcript::srt(&t.segments)
            } else {
                transcript::vtt(&t.segments)
            };
            ([(header::CONTENT_TYPE, format.content_type())], body).into_response()
        }
    };
    if !out.language.is_empty() {
        if let Ok(v) = HeaderValue::from_str(&out.language) {
            res.headers_mut().insert(LANGUAGE_HEADER, v);
        }
    }
    Ok(res)
}

/// The language of a transcript: the one asked for or the one detected.
pub const LANGUAGE_HEADER: &str = "x-llmman-language";

fn parse_chunk_ms(field: Option<&str>) -> Result<Option<usize>, Error> {
    field
        .map(|v| {
            v.trim()
                .parse::<usize>()
                .map_err(|_| Error::Invalid(format!("chunk_ms {v:?} is not a whole number of ms")))
        })
        .transpose()
}

/// Admitted, parsed and bounded like the Canary worker's; runs on a blocking thread under
/// the worker lock.
async fn transcriptions(
    State(s): State<Shared>,
    headers: HeaderMap,
    body: Body,
) -> Result<Response, Error> {
    let (permit, body, content_type) =
        read_transcription_with(&s.inflight, &headers, body, &s.limits, true).await?;
    let form = parse_form(&body, &content_type, &s.limits, Dialect::Streaming).await?;
    drop(body);
    let format = response_format(form.response_format.as_deref())?;
    if !form.granularities.is_empty() && format != Format::VerboseJson {
        return Err(Error::Invalid(
            "timestamp_granularities[] needs response_format=verbose_json".into(),
        ));
    }
    let gran = Granularity::parse(&form.granularities).map_err(Error::Invalid)?;
    let chunk_ms = parse_chunk_ms(form.chunk_ms.as_deref())?;
    let samples = decode_wav(&form.file, &s.limits)?;
    drop(form.file);
    let opts = Options {
        language: form.language,
        chunk_ms,
        timing: format.needs_timing()
            || (format == Format::VerboseJson && !form.granularities.is_empty()),
    };
    let guard = Guard::new();
    let gone = guard.gone.clone();
    let turn = take_turn(&s.turn, s.queue_wait).await?;
    let out = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let _turn = turn;
        if gone.load(Ordering::SeqCst) {
            return Err(Error::Cancelled);
        }
        transcribe(&s.worker, &s.waiting, &samples, &opts, &gone)
    })
    .await
    .map_err(|e| Error::Failed(format!("transcription task failed: {e}")))??;
    drop(guard);
    render(format, gran, out)
}

async fn translations() -> Result<Response, Error> {
    Err(Error::Invalid(
        "this model transcribes speech and does not translate: use /v1/audio/transcriptions".into(),
    ))
}

/// The worker's routes plus the discovery routes and shared text-route refusals ([`http`]).
pub fn router(worker: AsrWorker, model_name: String, model_path: String) -> Router {
    let model = model_name.clone();
    let (hp, prompts) = (worker.model.hp.clone(), worker.model.prompts.clone());
    let limits = limits();
    let s = Arc::new(Server {
        worker: Mutex::new(worker),
        limits,
        inflight: Arc::new(Semaphore::new(limits.max_inflight)),
        turn: Arc::new(Semaphore::new(1)),
        queue_wait: Duration::from_secs(QUEUE_WAIT_SECONDS),
        realtime: Config::new(asr_realtime::STEP_SECONDS),
        waiting: AtomicUsize::new(0),
        model,
        hp,
        prompts,
    });
    Router::new()
        .route(
            "/v1/audio/transcriptions",
            // `read_body` applies the cap itself, with the JSON reply.
            post(transcriptions).layer(DefaultBodyLimit::disable()),
        )
        .route("/v1/audio/translations", post(translations))
        .route("/v1/realtime", get(asr_realtime::realtime))
        .with_state(s)
        .merge(http::discovery_routes(discovery(
            "fastconformer_rnnt",
            model_name,
            model_path,
        )))
        .merge(http::text_routes_refused(NOT_SUPPORTED))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::speech::asr::tests::en_info;
    use axum::http::StatusCode;

    #[test]
    fn an_hour_of_wav_fits_the_file_limit() {
        let l = limits();
        assert!(MAX_SECONDS * SAMPLE_RATE * 2 + 44 <= l.max_file);
        assert!(l.max_body < 200 << 20);
    }

    #[test]
    fn audio_length_is_checked_against_the_front_end_and_the_limit() {
        assert!(check_length(320, 160).is_ok());
        assert!(check_length(MAX_SECONDS * SAMPLE_RATE, 160).is_ok());
        for n in [0, 1, 319] {
            let e = check_length(n, 160).unwrap_err();
            assert!(
                matches!(&e, Error::Invalid(m) if m.contains("too short")),
                "{e:?}"
            );
        }
        let e = check_length(MAX_SECONDS * SAMPLE_RATE + 1, 160).unwrap_err();
        assert!(
            matches!(&e, Error::Invalid(m) if m.contains("3600.0 s, the limit is 3600 s")),
            "{e:?}"
        );
    }

    #[test]
    fn chunk_ms_is_a_whole_number() {
        assert_eq!(parse_chunk_ms(None).unwrap(), None);
        assert_eq!(parse_chunk_ms(Some(" 160 ")).unwrap(), Some(160));
        assert!(matches!(
            parse_chunk_ms(Some("fast")),
            Err(Error::Invalid(_))
        ));
        assert!(matches!(parse_chunk_ms(Some("-1")), Err(Error::Invalid(_))));
    }

    fn vocab() -> Vocab {
        let pieces = [
            "<unk>",
            "\u{2581}hel",
            "lo",
            "\u{2581}wor",
            "ld",
            ".",
            "\u{2581}bye",
            "<en-US>",
        ];
        let mut info = en_info();
        info.metadata.insert(
            "asr.tokenizer.vocab".into(),
            crate::gguf::Value::Array(
                pieces
                    .iter()
                    .map(|p| crate::gguf::Value::String(p.to_string()))
                    .collect(),
            ),
        );
        info.metadata
            .insert("asr.rnnt.vocab_size".into(), crate::gguf::Value::U32(9));
        info.metadata
            .insert("asr.rnnt.blank_id".into(), crate::gguf::Value::U32(8));
        let hp = AsrHParams::from_info(&info).unwrap();
        Vocab::from_info(&info, &hp).unwrap()
    }

    fn at(token: usize, frame: usize) -> Emitted {
        Emitted { token, frame }
    }

    #[test]
    fn words_get_the_frames_of_their_tokens() {
        let v = vocab();
        // hel(2) lo(3) | wor(10) ld(11) .(12) | bye(30) <en-US>(31)
        let tokens = [
            at(1, 2),
            at(2, 3),
            at(3, 10),
            at(4, 11),
            at(5, 12),
            at(6, 30),
            at(7, 31),
        ];
        let t = timing_of(&v, &tokens, 3.0);
        let words: Vec<(&str, f64, f64)> = t
            .words
            .iter()
            .map(|w| (w.text.as_str(), w.start, w.end))
            .collect();
        assert_eq!(
            words,
            vec![
                ("hello", 0.16, 0.32),
                ("world.", 0.8, 1.04),
                ("bye", 2.4, 2.48)
            ]
        );
        assert_eq!(t.segments.len(), 2);
        assert_eq!(t.segments[0].text, "hello world.");
        assert_eq!(t.duration, 3.0);
    }

    #[test]
    fn word_times_never_pass_the_audio() {
        let v = vocab();
        let t = timing_of(&v, &[at(1, 100)], 2.0);
        assert_eq!((t.words[0].start, t.words[0].end), (2.0, 2.0));
        assert!(timing_of(&v, &[], 1.0).words.is_empty());
    }

    #[tokio::test]
    async fn replies_keep_the_openai_shapes_and_name_the_language() {
        let out = || Transcript {
            text: "Hi there.".into(),
            language: "en-US".into(),
            timing: Some(timing_of(&vocab(), &[at(1, 0), at(2, 1)], 1.0)),
        };
        let gran = Granularity {
            word: true,
            segment: true,
        };
        let res = render(Format::Json, gran, out()).unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        assert_eq!(res.headers()[LANGUAGE_HEADER], "en-US");
        let bytes = axum::body::to_bytes(res.into_body(), 1 << 20)
            .await
            .unwrap();
        assert_eq!(&bytes[..], br#"{"text":"Hi there."}"#);
        let res = render(Format::VerboseJson, gran, out()).unwrap();
        let bytes = axum::body::to_bytes(res.into_body(), 1 << 20)
            .await
            .unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["language"], "en-US");
        assert_eq!(v["words"][0]["word"], "hello");
        let res = render(Format::Srt, gran, out()).unwrap();
        assert_eq!(
            res.headers()[header::CONTENT_TYPE],
            "application/x-subrip; charset=utf-8"
        );
        let mut none = out();
        none.timing = None;
        none.language = String::new();
        assert!(render(Format::Vtt, gran, none.clone()).is_err());
        let res = render(Format::VerboseJson, gran, none).unwrap();
        assert!(res.headers().get(LANGUAGE_HEADER).is_none());
        let bytes = axum::body::to_bytes(res.into_body(), 1 << 20)
            .await
            .unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["language"], "und");
    }
}
