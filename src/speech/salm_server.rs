//! Speech worker of a Nemotron Transcribe model: `POST /v1/audio/transcriptions`
//! and `/v1/audio/translations` over the [`Pee`] encoder and the libllama
//! [`Decoder`], plus the discovery routes the daemon polls after a spawn. Replies
//! and request parsing follow the Canary worker ([`super::server`]); here the audio
//! goes in whole (up to an hour, windowed by the encoder), `language` is only a
//! hint, `prompt` is the model's instruction, and word/segment times come from the
//! encoder file's CTC head ([`super::ctc`], [`super::align`]).

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{bail, Result};
use axum::body::Body;
use axum::extract::{DefaultBodyLimit, State};
use axum::http::{header, HeaderMap, HeaderValue};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::json;
use tokio::sync::Semaphore;

use super::align;
use super::ctc::{self, CtcHead};
use super::loop_guard::Cycle;
use super::mel::{FeatureExtractor, MelError};
use super::pee::Pee;
use super::realtime::Config;
use super::salm::{self, Decoder, Stop, Task};
use super::salm_realtime;
use super::server::{
    compute_error, decode_wav, discovery, parse_form, read_transcription_with, response_format,
    take_turn, Dialect, Error, Guard, Limits, FRAMING_ALLOWANCE, NOT_SUPPORTED, SAMPLE_RATE,
};
use super::transcript::{self, Format, Granularity, Timing};
use crate::mediagen::backend::Backend;
use crate::mediagen::http;

/// Largest WAV the route takes: an hour of 16 kHz PCM16 and its header.
pub const MAX_FILE: usize = 112 << 20;

/// [`MAX_FILE`] and [`QUEUE_SLOTS`] requests admitted at once (each holds up to a
/// body's bytes); the next gets a 429.
pub fn limits() -> Limits {
    Limits {
        max_file: MAX_FILE,
        max_body: MAX_FILE + FRAMING_ALLOWANCE,
        max_inflight: QUEUE_SLOTS,
    }
}

/// One running, the rest queued.
pub const QUEUE_SLOTS: usize = 8;

/// Seconds an admitted request waits for the model before a 503 (retryable).
pub const QUEUE_WAIT_SECONDS: u64 = 300;

/// Rejects audio whose length the model cannot take, before any model runs.
pub fn check_length(samples: usize) -> Result<(), Error> {
    if samples < salm::MIN_SAMPLES {
        return Err(Error::Invalid(format!(
            "the audio is too short: {samples} samples, the minimum is {} (20 ms)",
            salm::MIN_SAMPLES
        )));
    }
    check_max_length(samples)
}

/// Whisper shares the one-hour limit, but has no 20 ms minimum.
pub(super) fn check_max_length(samples: usize) -> Result<(), Error> {
    if samples > salm::MAX_SECONDS * SAMPLE_RATE {
        return Err(Error::Invalid(format!(
            "the audio is {:.1} s, the limit is {} s",
            samples as f64 / SAMPLE_RATE as f64,
            salm::MAX_SECONDS
        )));
    }
    Ok(())
}

/// Set when a transcript is incomplete: `repetition` (loop guard cut the tail) or `token-budget`.
pub const STOP_HEADER: &str = "x-llmman-decode-stop";

/// Set on a `verbose_json` reply whose word alignment failed (text present, no times).
pub const TIMESTAMPS_HEADER: &str = "x-llmman-timestamps";

#[derive(Debug, Clone, PartialEq)]
pub struct Transcript {
    pub text: String,
    pub stop: Stop,
    /// `Some` when the request asked for times and the alignment worked.
    pub timing: Option<Timing>,
    /// Why there is no `timing` although it was asked for.
    pub timing_error: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct Options {
    pub language: Option<String>,
    /// The `prompt` field: the instruction that replaces the served one.
    pub prompt: Option<String>,
    pub task: Task,
    /// English when absent.
    pub target: Option<String>,
    pub speakers: bool,
    pub timing: bool,
    /// No log line: a realtime hypothesis, one of many.
    pub quiet: bool,
}

pub struct SalmWorker {
    // Drop order matters: decoder, CTC head and encoder weights before their backend.
    dec: Decoder,
    ctc: Option<CtcHead>,
    pee: Pee,
    be: Backend,
    fe: FeatureExtractor,
    encoder_path: PathBuf,
    has_ctc: bool,
}

impl SalmWorker {
    /// Checks that the decoder takes the encoder's output and that the
    /// front end is the one rate the WAV parser admits.
    pub fn new(be: Backend, pee: Pee, dec: Decoder, encoder_path: PathBuf) -> Result<SalmWorker> {
        let hp = pee.hparams();
        if hp.proj_dim != dec.n_embd() {
            bail!(
                "the encoder projects to {} values per frame, the decoder takes {}: they are not \
                 the files of one model",
                hp.proj_dim,
                dec.n_embd()
            );
        }
        if hp.sample_rate as usize != SAMPLE_RATE {
            bail!(
                "pee.preprocessor.sample_rate {}: the worker accepts {SAMPLE_RATE} Hz WAV only",
                hp.sample_rate
            );
        }
        let fe = pee.mel_front_end()?;
        let has_ctc = crate::gguf::read_info(&encoder_path)?
            .u64("ctc.vocab_size")
            .is_some();
        Ok(SalmWorker {
            dec,
            ctc: None,
            pee,
            be,
            fe,
            encoder_path,
            has_ctc,
        })
    }

    pub fn can_time(&self) -> bool {
        self.has_ctc
    }

    fn ctc(&mut self) -> Result<&CtcHead> {
        if self.ctc.is_none() {
            let hp = self.pee.hparams();
            let window = (hp.online_len, hp.left_context, hp.right_context);
            self.ctc = Some(CtcHead::load(
                &self.encoder_path,
                &self.be,
                hp.asr.d_model,
                window,
            )?);
        }
        self.ctc
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("the CTC head is not loaded"))
    }

    fn heard_words(&mut self, states: &[f32]) -> Result<usize> {
        let _ = self.ctc()?;
        let ctc = self
            .ctc
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("the CTC head is not loaded"))?;
        let ids = ctc::collapse(&ctc.greedy(&self.be, states)?, ctc.blank());
        Ok(ctc.tokenizer().decode(&ids).split_whitespace().count())
    }

    /// The CTC head's greedy output anchors the search, then the transcript's
    /// tokens are forced through its emissions.
    fn align(&mut self, text: &str, states: &[f32], duration: f64) -> Result<Timing> {
        let _ = self.ctc()?;
        let ctc = self
            .ctc
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("the CTC head is not loaded"))?;
        let targets = align::targets(ctc.tokenizer(), text);
        if targets.units.is_empty() {
            return Ok(Timing {
                words: Vec::new(),
                segments: Vec::new(),
                duration,
            });
        }
        if targets.labels.is_empty() {
            bail!("none of the transcript's characters is in the timestamp head's vocabulary");
        }
        let greedy = ctc.greedy(&self.be, states)?;
        let frames = greedy.len();
        let anchors = align::anchors(&align::greedy_tokens(&greedy, ctc.blank()), &targets.labels);
        let path = align::forced_path(frames, &targets.labels, &anchors, |band| {
            ctc.emissions(&self.be, states, band, &targets.labels)
        })?;
        let spans = align::token_spans(&path, targets.labels.len());
        let words = align::word_rows(&targets, &spans, duration / frames as f64, duration);
        let segments = align::segments(&words);
        Ok(Timing {
            words,
            segments,
            duration,
        })
    }

    /// The transcript of `samples`, with `gone` as the abort flag of the
    /// backend and the decoder. The caller holds the worker lock.
    pub fn transcribe(
        &mut self,
        samples: &[i16],
        opts: &Options,
        gone: Arc<AtomicBool>,
    ) -> Result<Transcript, Error> {
        check_length(samples.len())?;
        let duration = samples.len() as f64 / SAMPLE_RATE as f64;
        let turn = salm::plan_prompt(&salm::PromptRequest {
            task: opts.task,
            instruction: opts.prompt.as_deref(),
            language: opts.language.as_deref(),
            target: opts.target.as_deref(),
            speakers: opts.speakers,
        })
        .map_err(Error::Invalid)?;
        if opts.prompt.is_some() {
            if let Some(token) = self
                .dec
                .special_token_in(&turn)
                .map_err(|e| Error::Failed(e.to_string()))?
            {
                return Err(Error::Invalid(format!(
                    "the prompt must not contain the special token {token}"
                )));
            }
        }
        if opts.timing && !self.has_ctc {
            return Err(Error::Invalid(
                "this encoder file has no CTC timestamp head: timestamps are not available".into(),
            ));
        }
        let empty = || Transcript {
            text: String::new(),
            stop: Stop::EndOfTurn,
            timing: opts.timing.then(|| Timing {
                words: Vec::new(),
                segments: Vec::new(),
                duration,
            }),
            timing_error: None,
        };
        if salm::near_silent(samples) {
            return Ok(empty());
        }
        self.be.set_abort_flag(gone.clone());
        self.dec.set_abort_flag(gone.clone());
        let cancelled = || gone.load(Ordering::SeqCst);
        let t0 = Instant::now();
        let be = &self.be;
        let mel = self
            .fe
            .features(samples, &mut || be.cancelled())
            .map_err(|e| match e {
                MelError::Cancelled => Error::Cancelled,
                e => Error::Failed(e.to_string()),
            })?;
        let t_mel = t0.elapsed();
        let enc = self
            .pee
            .encode_with(&self.be, &mel, opts.timing || self.has_ctc)
            .map_err(|e| compute_error(e, cancelled()))?;
        let t_enc = t0.elapsed();
        // noise or a tone: the decoder would invent text
        if !enc.voice {
            eprintln!("[llmman] salm: no voice in {duration:.1} s of audio");
            return Ok(empty());
        }
        let (before, after) =
            salm::split_user_turn(&turn).map_err(|e| Error::Failed(e.to_string()))?;
        let tokens = |text: String| {
            self.dec
                .tokenize(&text)
                .map_err(|e| Error::Failed(e.to_string()))
        };
        let prefix = tokens(format!("{}{before}", salm::CHAT_PREFIX))?;
        let suffix = tokens(format!("{after}{}", salm::CHAT_SUFFIX))?;
        let budget = salm::max_new_tokens(samples.len(), SAMPLE_RATE);
        let out = self
            .dec
            .generate(
                &prefix,
                &enc.embeddings,
                &suffix,
                budget,
                salm::replay_floor(samples.len(), SAMPLE_RATE),
                &cancelled,
            )
            .map_err(|e| compute_error(e, cancelled()))?;
        let t_dec = t0.elapsed();
        let mut text = out.text.trim().to_owned();
        // a decode cut at its budget or by a replay may have run past the audio;
        // the CTC head says how much speech there is
        if let (true, Some(states)) = (
            matches!(out.stop, Stop::Budget | Stop::Repetition(Cycle::Replay))
                && is_source_text(opts),
            enc.states.as_deref(),
        ) {
            match self.heard_words(states) {
                Ok(heard) => {
                    if let Some(kept) = salm::trim_to_heard(&text, heard) {
                        eprintln!(
                            "[llmman] salm: the head hears {heard} words, the decode wrote {}: \
                             cut to {}",
                            text.split_whitespace().count(),
                            kept.split_whitespace().count()
                        );
                        text = kept.to_owned();
                    }
                }
                Err(e) if cancelled() => return Err(compute_error(e, true)),
                Err(e) => eprintln!("[llmman] salm: could not count the audio's words: {e:#}"),
            }
        }
        let (mut timing, mut timing_error) = (None, None);
        if let (true, Some(states)) = (opts.timing, enc.states.as_deref()) {
            match self.align(&text, states, duration) {
                Ok(t) => timing = Some(t),
                Err(e) if cancelled() => return Err(compute_error(e, true)),
                Err(e) => {
                    eprintln!("[llmman] salm: word alignment failed: {e:#}");
                    timing_error = Some(format!("{e:#}"));
                }
            }
        }
        if !opts.quiet {
            eprintln!(
                "[llmman] salm: {duration:.1} s of audio, {} frames: mel {:.2?}, encoder {:.2?}, \
             decoder {:.2?} ({} tokens{}){}",
                enc.frames,
                t_mel,
                t_enc - t_mel,
                t_dec - t_enc,
                out.decoded,
                match out.stop {
                    Stop::EndOfTurn => String::new(),
                    Stop::Budget => ", at the budget".to_owned(),
                    Stop::Repetition(c) => format!(
                        ", stopped by the loop guard ({c:?}), kept {} tokens",
                        out.tokens
                    ),
                },
                if opts.timing {
                    format!(", alignment {:.2?}", t0.elapsed() - t_dec)
                } else {
                    String::new()
                }
            );
        }
        Ok(Transcript {
            text,
            stop: out.stop,
            timing,
            timing_error,
        })
    }
}

/// True when the text is the speech as spoken (what the CTC word count measures),
/// not a translation or an answer to the client's instruction.
fn is_source_text(opts: &Options) -> bool {
    opts.task == Task::Transcribe && opts.prompt.is_none()
}

pub(super) struct Server {
    pub(super) worker: Mutex<SalmWorker>,
    limits: Limits,
    inflight: Arc<Semaphore>,
    can_time: bool,
    /// One permit: its holder has the model; requests queue in order within [`Server::queue_wait`].
    pub(super) turn: Arc<Semaphore>,
    pub(super) queue_wait: std::time::Duration,
    pub(super) realtime: Config,
    pub(super) model: String,
}

type Shared = Arc<Server>;

fn render(
    format: Format,
    task: &str,
    language: &str,
    gran: Granularity,
    out: Transcript,
) -> Result<Response, Error> {
    let mut res =
        match format {
            Format::Json => Json(json!({"text": out.text})).into_response(),
            Format::Text => (
                [(header::CONTENT_TYPE, format.content_type())],
                format!("{}\n", out.text),
            )
                .into_response(),
            Format::VerboseJson => match &out.timing {
                Some(t) => Json(transcript::verbose_json(task, language, &out.text, t, gran))
                    .into_response(),
                None => Json(json!({"task": task, "language": language, "text": out.text}))
                    .into_response(),
            },
            Format::Srt | Format::Vtt => {
                let Some(t) = &out.timing else {
                    return Err(Error::Failed(format!(
                        "word alignment failed: {}",
                        out.timing_error.as_deref().unwrap_or("unknown")
                    )));
                };
                let body = if format == Format::Srt {
                    transcript::srt(&t.segments)
                } else {
                    transcript::vtt(&t.segments)
                };
                ([(header::CONTENT_TYPE, format.content_type())], body).into_response()
            }
        };
    if let Some(stop) = out.stop.header() {
        res.headers_mut()
            .insert(STOP_HEADER, HeaderValue::from_static(stop));
    }
    if format.needs_timing() && out.timing.is_none() {
        res.headers_mut()
            .insert(TIMESTAMPS_HEADER, HeaderValue::from_static("unavailable"));
    }
    Ok(res)
}

/// Shared by both routes: admitted and parsed like the Canary worker's, then run
/// on a blocking thread under the worker lock.
async fn handle(s: Shared, headers: HeaderMap, body: Body, task: Task) -> Result<Response, Error> {
    let (permit, body, content_type) =
        read_transcription_with(&s.inflight, &headers, body, &s.limits, true).await?;
    let form = parse_form(&body, &content_type, &s.limits, Dialect::Extended).await?;
    drop(body);
    let format = response_format(form.response_format.as_deref())?;
    let translating = task == Task::Translate;
    if translating && format.needs_timing() {
        return Err(Error::Invalid(
            "a translation has no word times: response_format is json or text".into(),
        ));
    }
    if translating && (form.diarization || !form.granularities.is_empty()) {
        return Err(Error::Invalid(
            "a translation takes neither diarization nor timestamp_granularities[]".into(),
        ));
    }
    if !translating && form.target_language.is_some() {
        return Err(Error::Invalid(
            "target_language belongs to /v1/audio/translations".into(),
        ));
    }
    if !form.granularities.is_empty() && format != Format::VerboseJson {
        return Err(Error::Invalid(
            "timestamp_granularities[] needs response_format=verbose_json".into(),
        ));
    }
    let gran = Granularity::parse(&form.granularities).map_err(Error::Invalid)?;
    if format.needs_timing() && !s.can_time {
        return Err(Error::Invalid(
            "this encoder file has no CTC timestamp head: timestamps are not available".into(),
        ));
    }
    let samples = decode_wav(&form.file, &s.limits)?;
    drop(form.file);
    check_length(samples.len())?;
    let language = form.language.clone().unwrap_or_else(|| "und".into());
    let opts = Options {
        language: form.language,
        prompt: form.prompt,
        task,
        target: form.target_language,
        speakers: form.diarization,
        timing: format.needs_timing(),
        quiet: false,
    };
    let guard = Guard::new();
    let gone = guard.gone.clone();
    // first come, first served; a client that leaves drops this future and its place
    let turn = take_turn(&s.turn, s.queue_wait).await?;
    let out = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let _turn = turn;
        let mut worker = s.worker.lock().unwrap_or_else(|e| e.into_inner());
        if gone.load(Ordering::SeqCst) {
            return Err(Error::Cancelled);
        }
        worker.transcribe(&samples, &opts, gone)
    })
    .await
    .map_err(|e| Error::Failed(format!("transcription task failed: {e}")))??;
    drop(guard);
    let task_name = if translating {
        "translate"
    } else {
        "transcribe"
    };
    render(format, task_name, &language, gran, out)
}

/// POST /v1/audio/transcriptions.
async fn transcriptions(
    State(s): State<Shared>,
    headers: HeaderMap,
    body: Body,
) -> Result<Response, Error> {
    handle(s, headers, body, Task::Transcribe).await
}

/// POST /v1/audio/translations: the speech, in the language of
/// `target_language` (English by default).
async fn translations(
    State(s): State<Shared>,
    headers: HeaderMap,
    body: Body,
) -> Result<Response, Error> {
    handle(s, headers, body, Task::Translate).await
}

/// Routes over `worker` with [`limits`], plus discovery and text-route refusals ([`http`]).
pub fn router(worker: SalmWorker, model_name: String, model_path: String) -> Router {
    let model = model_name.clone();
    let limits = limits();
    let s = Arc::new(Server {
        can_time: worker.can_time(),
        worker: Mutex::new(worker),
        limits,
        inflight: Arc::new(Semaphore::new(limits.max_inflight)),
        turn: Arc::new(Semaphore::new(1)),
        queue_wait: std::time::Duration::from_secs(QUEUE_WAIT_SECONDS),
        realtime: Config::new(salm_realtime::COMMIT_SECONDS),
        model,
    });
    Router::new()
        .route(
            "/v1/audio/transcriptions",
            // `read_body` applies the cap itself, with the JSON reply.
            post(transcriptions).layer(DefaultBodyLimit::disable()),
        )
        .route("/v1/realtime", get(salm_realtime::realtime))
        .route(
            "/v1/audio/translations",
            post(translations).layer(DefaultBodyLimit::disable()),
        )
        .with_state(s)
        .merge(http::discovery_routes(discovery(
            "nemotron_h_moe",
            model_name,
            model_path,
        )))
        .merge(http::text_routes_refused(NOT_SUPPORTED))
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::StatusCode;

    #[test]
    fn an_hour_of_wav_fits_the_file_limit_and_the_body_limit_leaves_framing_room() {
        let l = limits();
        let hour = salm::MAX_SECONDS * SAMPLE_RATE * 2 + 44;
        assert!(hour <= l.max_file);
        assert!(l.max_body >= l.max_file + FRAMING_ALLOWANCE);
        // the daemon proxy takes bodies up to 200 MiB
        assert!(l.max_body < 200 << 20);
    }

    #[test]
    fn only_the_speech_as_spoken_is_measured_by_the_heard_word_count() {
        let mut o = Options::default();
        assert!(is_source_text(&o));
        o.speakers = true;
        assert!(is_source_text(&o));
        o.task = Task::Translate;
        assert!(!is_source_text(&o));
        o.task = Task::Transcribe;
        o.prompt = Some("Answer in French.".into());
        assert!(!is_source_text(&o));
    }

    fn transcript(timing: bool, stop: Stop) -> Transcript {
        Transcript {
            text: "Hi there.".into(),
            stop,
            timing: timing.then(|| Timing {
                words: vec![
                    align::Word {
                        text: "Hi".into(),
                        start: 0.0,
                        end: 0.4,
                        speaker: None,
                    },
                    align::Word {
                        text: "there.".into(),
                        start: 0.5,
                        end: 1.0,
                        speaker: None,
                    },
                ],
                segments: vec![align::Segment {
                    text: "Hi there.".into(),
                    start: 0.0,
                    end: 1.0,
                    speaker: None,
                    words: 0..2,
                }],
                duration: 1.2,
            }),
            timing_error: (!timing).then(|| "no path".to_owned()),
        }
    }

    fn gran() -> Granularity {
        Granularity {
            word: true,
            segment: true,
        }
    }

    async fn body(res: Response) -> (StatusCode, HeaderMap, String) {
        let (parts, body) = res.into_parts();
        let bytes = axum::body::to_bytes(body, 1 << 20).await.unwrap();
        (
            parts.status,
            parts.headers,
            String::from_utf8(bytes.to_vec()).unwrap(),
        )
    }

    #[tokio::test]
    async fn json_and_text_replies_keep_their_shapes_and_flag_a_cut_decode() {
        let res = render(
            Format::Json,
            "transcribe",
            "und",
            gran(),
            transcript(false, Stop::EndOfTurn),
        )
        .unwrap();
        let (status, headers, text) = body(res).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(text, r#"{"text":"Hi there."}"#);
        assert!(headers.get(STOP_HEADER).is_none() && headers.get(TIMESTAMPS_HEADER).is_none());
        let res = render(
            Format::Text,
            "transcribe",
            "und",
            gran(),
            transcript(false, Stop::Repetition(Cycle::Replay)),
        )
        .unwrap();
        let (_, headers, text) = body(res).await;
        assert_eq!(text, "Hi there.\n");
        assert_eq!(headers[header::CONTENT_TYPE], "text/plain; charset=utf-8");
        assert_eq!(headers[STOP_HEADER], "repetition");
    }

    #[tokio::test]
    async fn timed_replies_need_the_alignment_and_verbose_json_degrades_without_it() {
        let res = render(
            Format::VerboseJson,
            "transcribe",
            "en",
            gran(),
            transcript(true, Stop::EndOfTurn),
        )
        .unwrap();
        let (_, _, text) = body(res).await;
        let v: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(v["words"][1]["word"], "there.");
        assert_eq!(v["segments"][0]["end"], 1.0);
        assert_eq!(v["duration"], 1.2);
        let res = render(
            Format::VerboseJson,
            "transcribe",
            "en",
            gran(),
            transcript(false, Stop::EndOfTurn),
        )
        .unwrap();
        let (status, headers, text) = body(res).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(headers[TIMESTAMPS_HEADER], "unavailable");
        let v: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(v["text"], "Hi there.");
        assert!(v.get("words").is_none() && v.get("segments").is_none());
        let res = render(
            Format::Srt,
            "transcribe",
            "en",
            gran(),
            transcript(true, Stop::EndOfTurn),
        )
        .unwrap();
        let (_, headers, text) = body(res).await;
        assert!(text.starts_with("1\n00:00:00,000 --> 00:00:01,000\nHi there."));
        assert_eq!(
            headers[header::CONTENT_TYPE],
            "application/x-subrip; charset=utf-8"
        );
        let failed = render(
            Format::Vtt,
            "transcribe",
            "en",
            gran(),
            transcript(false, Stop::EndOfTurn),
        );
        assert!(matches!(failed, Err(Error::Failed(m)) if m.contains("no path")));
    }

    #[test]
    fn audio_length_is_checked_against_the_models_bounds() {
        assert!(check_length(320).is_ok());
        assert!(check_length(salm::MAX_SECONDS * SAMPLE_RATE).is_ok());
        let short = check_length(319).unwrap_err();
        assert!(
            matches!(&short, Error::Invalid(m) if m.contains("too short")),
            "{short:?}"
        );
        assert!(matches!(check_length(0), Err(Error::Invalid(_))));
        let long = check_length(salm::MAX_SECONDS * SAMPLE_RATE + 1).unwrap_err();
        assert!(
            matches!(&long, Error::Invalid(m) if m.contains("3600.0 s, the limit is 3600 s")),
            "{long:?}"
        );
    }
}
