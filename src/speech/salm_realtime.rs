//! `GET /v1/realtime` for the Nemotron Transcribe worker: a transcription WebSocket in the
//! shape of the Canary worker's ([`super::realtime`]), plus what a speech-LM that reads
//! whole utterances allows:
//!
//! - incremental text: a buffered utterance is re-decoded as audio arrives whenever the worker
//!   is free (never ahead of a commit); `...transcription.delta` carries the words two
//!   successive hypotheses agree on (a sent word is never retracted). `...completed` holds the
//!   final decode of all the item's audio and is authoritative.
//! - turn detection: `turn_detection` `server_vad` commits after N ms of silence following
//!   speech, or at the quietest point near [`UTTERANCE_SECONDS`]; without it the client commits.
//!
//! Decoding is behind [`Decode`], so the session loop is tested without a 20 GB model.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::extract::ws::{WebSocket, WebSocketUpgrade};
use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::{IntoResponse, Response};
use serde_json::{json, Value};
use tokio::sync::OwnedSemaphorePermit;
use tokio::task::JoinHandle;

use super::realtime::{
    self, admit, buffer_cleared, buffer_committed, capped, direct_hit, object, recv_event,
    session_id, transcription_completed, transcription_delta, ClientEvent, Config, Conn, Received,
    PCM_FORMAT,
};
use super::salm_server::{Options, Server};
use super::server::{Error, Guard, SAMPLE_RATE};

/// Longest buffered utterance a client may build up between commits.
pub const BUFFER_SECONDS: usize = 300;
pub const BUFFER_SAMPLES: usize = BUFFER_SECONDS * SAMPLE_RATE;
/// Longest speech turn detection lets pass without a cut, and the longest buffer that gets
/// incremental text.
pub const UTTERANCE_SECONDS: usize = 30;
/// New audio that makes a further hypothesis worth decoding: 0.8 s.
const HOP_SAMPLES: usize = SAMPLE_RATE * 4 / 5;
/// Audio below which nothing is decoded: 0.4 s.
const MIN_SAMPLES: usize = SAMPLE_RATE * 2 / 5;
const MAX_QUEUED_ITEMS: usize = 8;
pub const COMMIT_SECONDS: u64 = 600;
const DEFAULT_SILENCE_MS: u32 = 700;
const MIN_SILENCE_MS: u32 = 200;
const MAX_SILENCE_MS: u32 = 5000;

/// Frame of the energy measure: 20 ms.
const FRAME: usize = SAMPLE_RATE / 50;
/// Speech must be this far above the session's quiet floor (dB) and above this absolute level
/// (dBFS); the bar never rises above the second level, so a buffer with no quiet in it still
/// finds its speech. The floor follows quiet down at once and up by [`FLOOR_RISE_DB`] per
/// measurement, so loud stretches do not carry it away.
const SPEECH_OVER_FLOOR_DB: f32 = 8.0;
const SPEECH_MIN_DBFS: f32 = -55.0;
const SPEECH_MAX_BAR_DBFS: f32 = -35.0;
const FLOOR_RISE_DB: f32 = 0.05;
/// Consecutive frames that count as speech: 100 ms.
const SPEECH_RUN: usize = 5;
/// Speech a buffer needs to be worth decoding: 0.25 s; a noise burst past [`SPEECH_RUN`] is not
/// an utterance.
const MIN_SPEECH_FRAMES: usize = 12;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Activity {
    /// Loud runs of at least [`SPEECH_RUN`] frames add up to [`MIN_SPEECH_FRAMES`].
    pub speech: bool,
    /// Whether any such run exists, a noise burst included.
    pub any_run: bool,
    /// Samples after the last loud run.
    pub trailing_silence: usize,
}

fn frame_db(frame: &[i16]) -> f32 {
    let sum: f64 = frame.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
    let rms = (sum / frame.len().max(1) as f64).sqrt() / 32768.0;
    (20.0 * (rms + 1e-9).log10()) as f32
}

/// The 10th percentile of the 20 ms frame levels of `buf`, dBFS.
pub fn quiet_floor(buf: &[i16]) -> Option<f32> {
    let mut dbs: Vec<f32> = buf
        .as_chunks::<FRAME>()
        .0
        .iter()
        .map(|f| frame_db(f))
        .collect();
    if dbs.len() < SPEECH_RUN {
        return None;
    }
    dbs.sort_by(|a, b| a.total_cmp(b));
    Some(dbs[dbs.len() / 10])
}

/// [`analyze`] against `floor`, then updates it: down to the buffer's own floor at once, up by at
/// most [`FLOOR_RISE_DB`].
pub fn measure(buf: &[i16], floor: &mut Option<f32>) -> Activity {
    let act = analyze(buf, *floor);
    if let Some(own) = quiet_floor(buf) {
        *floor = Some(match *floor {
            Some(f) if own > f => f + (own - f).min(FLOOR_RISE_DB),
            _ => own,
        });
    }
    act
}

/// Energy of `buf` against `floor` (the buffer's own [`quiet_floor`] when `None`).
pub fn analyze(buf: &[i16], floor: Option<f32>) -> Activity {
    let dbs: Vec<f32> = buf
        .as_chunks::<FRAME>()
        .0
        .iter()
        .map(|f| frame_db(f))
        .collect();
    let Some(own) = quiet_floor(buf) else {
        return Activity {
            speech: false,
            any_run: false,
            trailing_silence: buf.len(),
        };
    };
    let floor = floor.unwrap_or(own);
    let threshold = (floor + SPEECH_OVER_FLOOR_DB).clamp(SPEECH_MIN_DBFS, SPEECH_MAX_BAR_DBFS);
    let (mut run, mut last_speech, mut frames) = (0usize, None, 0usize);
    for (i, &d) in dbs.iter().enumerate() {
        if d > threshold {
            run += 1;
            if run == SPEECH_RUN {
                frames += SPEECH_RUN;
            } else if run > SPEECH_RUN {
                frames += 1;
            }
            if run >= SPEECH_RUN {
                last_speech = Some(i);
            }
        } else {
            run = 0;
        }
    }
    match last_speech {
        Some(i) => Activity {
            speech: frames >= MIN_SPEECH_FRAMES,
            any_run: true,
            trailing_silence: buf.len() - (i + 1) * FRAME,
        },
        None => Activity {
            speech: false,
            any_run: false,
            trailing_silence: buf.len(),
        },
    }
}

/// Whether the last 20 ms are already below the speech threshold.
pub(super) fn ends_in_quiet_frame(buf: &[i16]) -> bool {
    frame_db(&buf[buf.len().saturating_sub(FRAME)..]) <= SPEECH_MIN_DBFS
}

pub fn quietest_cut(buf: &[i16], window: usize) -> usize {
    let from = buf.len().saturating_sub(window) / FRAME * FRAME;
    buf[from..]
        .as_chunks::<FRAME>()
        .0
        .iter()
        .enumerate()
        .min_by(|a, b| frame_db(a.1).total_cmp(&frame_db(b.1)))
        .map_or(buf.len(), |(i, _)| from + i * FRAME)
}

#[derive(Debug, Default)]
pub struct Agreement {
    emitted: usize,
    previous: Vec<String>,
}

fn same_word(a: &str, b: &str) -> bool {
    let key = |w: &str| -> String {
        w.chars()
            .filter(|c| c.is_alphanumeric())
            .flat_map(char::to_lowercase)
            .collect()
    };
    key(a) == key(b)
}

impl Agreement {
    /// The new stable text after hypothesis `text`: the words it and the previous hypothesis both
    /// start with, past those already handed out, with a leading space after earlier text.
    pub fn update(&mut self, text: &str) -> Option<String> {
        let words: Vec<String> = text.split_whitespace().map(str::to_owned).collect();
        let common = words
            .iter()
            .zip(&self.previous)
            .take_while(|(a, b)| same_word(a, b))
            .count();
        self.previous = words.clone();
        self.take(&words[..common])
    }

    /// What of `final_text` extends what was handed out; `None` when it differs (the completed event
    /// holds the truth) or adds nothing.
    pub fn finish(&mut self, final_text: &str) -> Option<String> {
        let words: Vec<String> = final_text.split_whitespace().map(str::to_owned).collect();
        let agrees = words
            .iter()
            .zip(&self.previous)
            .take(self.emitted)
            .all(|(a, b)| same_word(a, b));
        if !agrees || words.len() < self.emitted {
            return None;
        }
        self.take(&words)
    }

    fn take(&mut self, words: &[String]) -> Option<String> {
        if words.len() <= self.emitted {
            return None;
        }
        let mut out = words[self.emitted..].join(" ");
        if self.emitted > 0 {
            out.insert(0, ' ');
        }
        self.emitted = words.len();
        Some(out)
    }

    pub fn reset(&mut self) {
        *self = Agreement::default();
    }
}

/// Decoding for a session. `gone` is the abort flag of the decode.
pub trait Decode: Send + Sync + 'static {
    fn finish(
        &self,
        samples: &[i16],
        language: Option<&str>,
        gone: Arc<AtomicBool>,
    ) -> Result<String, Error>;
    /// A hypothesis for audio still arriving; `None` when the worker is busy.
    fn partial(
        &self,
        samples: &[i16],
        language: Option<&str>,
        gone: Arc<AtomicBool>,
    ) -> Result<Option<String>, Error>;
}

impl Decode for Server {
    fn finish(
        &self,
        samples: &[i16],
        language: Option<&str>,
        gone: Arc<AtomicBool>,
    ) -> Result<String, Error> {
        // the same queue as the HTTP requests, so a final waits its turn
        let turn = tokio::runtime::Handle::current()
            .block_on(self.turn.clone().acquire_owned())
            .map_err(|e| Error::Failed(format!("the queue is closed: {e}")))?;
        let mut worker = self.worker.lock().unwrap_or_else(|e| e.into_inner());
        if gone.load(Ordering::SeqCst) {
            return Err(Error::Cancelled);
        }
        let _turn = turn;
        let opts = Options {
            language: language.map(str::to_owned),
            ..Options::default()
        };
        worker.transcribe(samples, &opts, gone).map(|t| t.text)
    }

    fn partial(
        &self,
        samples: &[i16],
        language: Option<&str>,
        gone: Arc<AtomicBool>,
    ) -> Result<Option<String>, Error> {
        // a hypothesis never waits and never takes a turn ahead of a request
        let Ok(turn) = self.turn.clone().try_acquire_owned() else {
            return Ok(None);
        };
        let mut worker = self.worker.lock().unwrap_or_else(|e| e.into_inner());
        if gone.load(Ordering::SeqCst) {
            return Err(Error::Cancelled);
        }
        let _turn = turn;
        let opts = Options {
            language: language.map(str::to_owned),
            quiet: true,
            ..Options::default()
        };
        worker
            .transcribe(samples, &opts, gone)
            .map(|t| Some(t.text))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Settings {
    pub language: Option<String>,
    /// `silence_duration_ms` of server turn detection; `None` is off.
    pub vad_silence_ms: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Event {
    Update {
        rate: Option<u32>,
        language: Option<String>,
        /// `Some(None)` turns detection off, `Some(Some(ms))` on.
        vad: Option<Option<u32>>,
    },
    Other(ClientEvent),
}

/// Parses one client frame. `session.update` is read here (it carries `turn_detection`); every
/// other event is [`ClientEvent`]'s. `room` more samples may be appended, `limit` in all.
pub fn parse_event(text: &str, room: usize, limit: usize) -> Result<Event, Error> {
    let v: Value =
        serde_json::from_str(text).map_err(|e| Error::Invalid(format!("invalid JSON: {e}")))?;
    if v["type"].as_str() != Some("session.update") {
        return ClientEvent::parse_with_limit(text, room, limit).map(Event::Other);
    }
    let input = object(object(object(&v, "session")?, "audio")?, "input")?;
    let format = object(input, "format")?;
    match &format["type"] {
        Value::Null => {}
        Value::String(t) if t == PCM_FORMAT => {}
        other => {
            return Err(Error::Invalid(format!(
                "session.audio.input.format.type {other}: the worker accepts {PCM_FORMAT:?} only"
            )))
        }
    }
    let rate = match &format["rate"] {
        Value::Null => None,
        r => Some(
            r.as_u64()
                .and_then(|r| u32::try_from(r).ok())
                .ok_or_else(|| {
                    Error::Invalid("session.audio.input.format.rate must be an integer".into())
                })?,
        ),
    };
    let language = match &object(input, "transcription")?["language"] {
        Value::Null => None,
        Value::String(l) => Some(l.clone()),
        _ => {
            return Err(Error::Invalid(
                "session.audio.input.transcription.language must be a string".into(),
            ))
        }
    };
    let vad = match input.get("turn_detection") {
        None => None,
        Some(Value::Null) => Some(None),
        Some(Value::Object(o)) => {
            if o.get("type").and_then(Value::as_str) != Some("server_vad") {
                return Err(Error::Invalid(
                    "session.audio.input.turn_detection.type must be \"server_vad\"".into(),
                ));
            }
            let ms = match o.get("silence_duration_ms") {
                None | Some(Value::Null) => DEFAULT_SILENCE_MS,
                Some(v) => v
                    .as_u64()
                    .and_then(|v| u32::try_from(v).ok())
                    .filter(|v| (MIN_SILENCE_MS..=MAX_SILENCE_MS).contains(v))
                    .ok_or_else(|| {
                        Error::Invalid(format!(
                            "silence_duration_ms must be {MIN_SILENCE_MS} to {MAX_SILENCE_MS}"
                        ))
                    })?,
            };
            Some(Some(ms))
        }
        Some(_) => {
            return Err(Error::Invalid(
                "session.audio.input.turn_detection must be an object or null".into(),
            ))
        }
    };
    Ok(Event::Update {
        rate,
        language,
        vad,
    })
}

fn session_event(ty: &str, id: &str, model: &str, s: &Settings) -> Value {
    realtime::session_event(
        ty,
        realtime::session_object(
            id,
            model,
            SAMPLE_RATE as u32,
            s.language.as_deref().unwrap_or_default(),
            vad_object(s.vad_silence_ms),
        ),
    )
}

pub fn vad_object(silence_ms: Option<u32>) -> Value {
    silence_ms.map_or(
        Value::Null,
        |ms| json!({"type": "server_vad", "silence_duration_ms": ms}),
    )
}

/// A committed utterance waiting for the model, with the language it was committed under.
struct Final {
    item: String,
    audio: Vec<i16>,
    agreed: Agreement,
    language: Option<String>,
}

pub struct Rt {
    pub settings: Settings,
    buffer: Vec<i16>,
    next_item: u64,
    /// Bumped when the buffer is committed or cleared: a hypothesis for
    /// an older one is dropped.
    generation: u64,
    finals: VecDeque<Final>,
    agreement: Agreement,
    partial_len: usize,
    /// The session's quiet floor, dBFS, once any audio was measured.
    floor: Option<f32>,
}

impl Rt {
    pub fn new() -> Rt {
        Rt {
            settings: Settings::default(),
            buffer: Vec::new(),
            next_item: 0,
            generation: 0,
            finals: VecDeque::new(),
            agreement: Agreement::default(),
            partial_len: 0,
            floor: None,
        }
    }

    fn measure(&mut self) -> Activity {
        measure(&self.buffer, &mut self.floor)
    }

    /// The id the buffered utterance has, or will have when committed.
    pub fn item(&self) -> String {
        format!("item_{}", self.next_item)
    }

    pub fn room(&self) -> usize {
        BUFFER_SAMPLES.saturating_sub(self.buffer.len())
    }

    fn reset_partials(&mut self) {
        self.generation += 1;
        self.agreement.reset();
        self.partial_len = 0;
    }

    fn commit_front(&mut self, n: usize) -> Result<String, Error> {
        if n == 0 {
            return Err(Error::CommitEmpty);
        }
        if self.finals.len() >= MAX_QUEUED_ITEMS {
            return Err(Error::Failed(format!(
                "{MAX_QUEUED_ITEMS} utterances are waiting for the model, try again later"
            )));
        }
        let item = self.item();
        self.next_item += 1;
        let rest = self.buffer.split_off(n);
        let audio = std::mem::replace(&mut self.buffer, rest);
        let agreed = std::mem::take(&mut self.agreement);
        self.finals.push_back(Final {
            item: item.clone(),
            audio,
            agreed,
            language: self.settings.language.clone(),
        });
        self.reset_partials();
        Ok(item)
    }

    pub fn commit(&mut self) -> Result<String, Error> {
        self.commit_front(self.buffer.len())
    }

    pub fn clear(&mut self) {
        self.buffer.clear();
        self.reset_partials();
    }

    /// [`Rt::commit_front`] into `committed`. A full queue is an error only when nothing was
    /// committed yet; otherwise the rest of the audio waits in the buffer and this returns false.
    fn commit_some(&mut self, n: usize, committed: &mut Vec<String>) -> Result<bool, Error> {
        match self.commit_front(n) {
            Ok(item) => {
                committed.push(item);
                Ok(true)
            }
            Err(e) if committed.is_empty() => Err(e),
            Err(_) => Ok(false),
        }
    }

    /// Takes `samples` and, under server turn detection, commits each finished utterance.
    pub fn append(&mut self, samples: &[i16]) -> Result<Vec<String>, Error> {
        if samples.len() > self.room() {
            return Err(Error::TooLarge(format!(
                "the audio buffer holds at most {BUFFER_SAMPLES} samples"
            )));
        }
        self.buffer.extend_from_slice(samples);
        let mut committed = Vec::new();
        let Some(silence_ms) = self.settings.vad_silence_ms else {
            return Ok(committed);
        };
        let silence = SAMPLE_RATE * silence_ms as usize / 1000;
        loop {
            let act = self.measure();
            if act.any_run && !act.speech && act.trailing_silence >= silence {
                // a burst of noise, not an utterance
                self.buffer.clear();
                self.reset_partials();
                break;
            }
            if !act.any_run {
                // keep half a second before the speech that may come
                let keep = SAMPLE_RATE / 2;
                if self.buffer.len() > 4 * keep {
                    let drop = self.buffer.len() - keep;
                    self.buffer.drain(..drop);
                    self.reset_partials();
                }
                break;
            }
            if act.trailing_silence >= silence {
                self.commit_some(self.buffer.len(), &mut committed)?;
                break;
            }
            if self.buffer.len() >= UTTERANCE_SECONDS * SAMPLE_RATE {
                let cut = quietest_cut(&self.buffer, 5 * SAMPLE_RATE).max(MIN_SAMPLES);
                if !self.commit_some(cut, &mut committed)? {
                    break;
                }
                continue;
            }
            break;
        }
        Ok(committed)
    }

    fn wants_partial(&mut self) -> bool {
        let n = self.buffer.len();
        (MIN_SAMPLES..=UTTERANCE_SECONDS * SAMPLE_RATE).contains(&n)
            && n >= self.partial_len + HOP_SAMPLES
            && self.measure().speech
    }
}

impl Default for Rt {
    fn default() -> Rt {
        Rt::new()
    }
}

enum Kind {
    Partial { item: String, generation: u64 },
    Final { item: String, agreed: Agreement },
}

struct Job {
    kind: Kind,
    guard: Guard,
    handle: JoinHandle<Result<Option<String>, Error>>,
    started: Instant,
}

fn spawn_job<D: Decode>(
    d: &Arc<D>,
    permit: &Arc<OwnedSemaphorePermit>,
    kind: Kind,
    samples: Vec<i16>,
    language: Option<String>,
) -> Job {
    let guard = Guard::new();
    let gone = guard.gone.clone();
    let (d, permit) = (d.clone(), permit.clone());
    let partial = matches!(kind, Kind::Partial { .. });
    let handle = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        if partial {
            d.partial(&samples, language.as_deref(), gone)
        } else {
            d.finish(&samples, language.as_deref(), gone).map(Some)
        }
    });
    Job {
        kind,
        guard,
        handle,
        started: Instant::now(),
    }
}

/// GET /v1/realtime. The daemon's relay sends no `Origin`; a request that
/// has one is a page hitting the worker directly and is refused.
pub(super) async fn realtime(
    State(s): State<Arc<Server>>,
    headers: HeaderMap,
    ws: WebSocketUpgrade,
) -> Response {
    if direct_hit(&headers) {
        return axum::http::StatusCode::FORBIDDEN.into_response();
    }
    let cfg = s.realtime.clone();
    let model = s.model.clone();
    capped(ws).on_upgrade(move |socket| run(s, cfg, model, socket))
}

pub async fn run<D: Decode>(d: Arc<D>, cfg: Config, model: String, socket: WebSocket) {
    let mut conn = Conn {
        socket,
        write: cfg.write,
    };
    let Some(permit) = admit(&mut conn, &cfg.sessions).await else {
        return;
    };
    let permit = Arc::new(permit);
    let id = session_id();
    let mut rt = Rt::new();
    if conn
        .send(session_event("session.created", &id, &model, &rt.settings))
        .await
        .is_err()
    {
        return;
    }
    let mut job: Option<Job> = None;
    let mut previous_item: Option<String> = None;
    let mut last_event = Instant::now();
    loop {
        // the next decode: an utterance to finish before a hypothesis
        if job.is_none() {
            if let Some(f) = rt.finals.pop_front() {
                job = Some(spawn_job(
                    &d,
                    &permit,
                    Kind::Final {
                        item: f.item,
                        agreed: f.agreed,
                    },
                    f.audio,
                    f.language,
                ));
            } else if rt.wants_partial() {
                rt.partial_len = rt.buffer.len();
                job = Some(spawn_job(
                    &d,
                    &permit,
                    Kind::Partial {
                        item: rt.item(),
                        generation: rt.generation,
                    },
                    rt.buffer.clone(),
                    rt.settings.language.clone(),
                ));
            }
        }
        let final_running = matches!(job.as_ref().map(|j| &j.kind), Some(Kind::Final { .. }));
        // the idle clock stands still while the worker is busy with a final
        // and restarts when its reply is sent
        let idle = if final_running {
            Duration::from_secs(24 * 3600)
        } else {
            cfg.idle
        };
        let commit_deadline = match job.as_ref() {
            Some(j) if final_running => {
                Some(tokio::time::Instant::from_std(j.started + cfg.commit))
            }
            _ => None,
        };
        let text = tokio::select! {
            biased;
            joined = async {
                match job.as_mut() {
                    Some(j) => (&mut j.handle).await,
                    None => std::future::pending().await,
                }
            } => {
                let finished = job.take();
                let Some(finished) = finished else { continue };
                let result = joined
                    .map_err(|e| Error::Failed(format!("transcription task failed: {e}")))
                    .and_then(|r| r);
                match (finished.kind, result) {
                    (Kind::Partial { item, generation }, Ok(Some(text))) => {
                        if generation == rt.generation {
                            if let Some(delta) = rt.agreement.update(&text) {
                                if conn.send(transcription_delta(&item, &delta)).await.is_err() {
                                    return;
                                }
                            }
                        }
                    }
                    (Kind::Partial { .. }, Ok(None) | Err(Error::Cancelled)) => {}
                    (Kind::Partial { .. }, Err(e)) => {
                        if conn.send_error(&e).await.is_err() {
                            return;
                        }
                    }
                    (Kind::Final { item, mut agreed }, Ok(text)) => {
                        let text = text.unwrap_or_default();
                        if let Some(rest) = agreed.finish(&text) {
                            if conn.send(transcription_delta(&item, &rest)).await.is_err() {
                                return;
                            }
                        }
                        if conn.send(transcription_completed(&item, &text)).await.is_err() {
                            return;
                        }
                        last_event = Instant::now();
                    }
                    (Kind::Final { .. }, Err(e)) => {
                        if conn.send_error(&e).await.is_err() {
                            return;
                        }
                        last_event = Instant::now();
                    }
                }
                continue;
            }
            () = async {
                match commit_deadline {
                    Some(at) => tokio::time::sleep_until(at).await,
                    None => std::future::pending().await,
                }
            } => {
                drop(job.take());
                conn.refuse(&Error::CommitTimeout(cfg.commit)).await;
                return;
            }
            got = recv_event(&mut conn, idle, &mut last_event) => match got {
                Received::Text(text) => text,
                Received::Binary => {
                    let e = Error::Invalid("events are JSON text frames, not binary".into());
                    if conn.send_error(&e).await.is_err() {
                        return;
                    }
                    continue;
                }
                Received::Idle => {
                    let e = Error::Invalid(format!(
                        "no client event for {} s, closing the session",
                        cfg.idle.as_secs()
                    ));
                    conn.refuse(&e).await;
                    return;
                }
                Received::Gone => return,
            },
        };
        let outcome: Result<Vec<Value>, Error> = match parse_event(&text, rt.room(), BUFFER_SAMPLES)
        {
            Err(e) => Err(e),
            Ok(Event::Update {
                rate,
                language,
                vad,
            }) => {
                if let Some(rate) = rate.filter(|&r| r as usize != SAMPLE_RATE) {
                    Err(Error::Invalid(format!(
                        "audio.input.format.rate {rate}: the worker accepts {SAMPLE_RATE} Hz PCM16 only"
                    )))
                } else {
                    if let Some(l) = language {
                        rt.settings.language = Some(l).filter(|l| !l.is_empty());
                    }
                    if let Some(v) = vad {
                        rt.settings.vad_silence_ms = v;
                    }
                    Ok(vec![session_event(
                        "session.updated",
                        &id,
                        &model,
                        &rt.settings,
                    )])
                }
            }
            Ok(Event::Other(ClientEvent::Append(samples))) => rt.append(&samples).map(|items| {
                items
                    .into_iter()
                    .map(|item| {
                        let ev = buffer_committed(previous_item.as_deref(), &item);
                        previous_item = Some(item);
                        ev
                    })
                    .collect()
            }),
            Ok(Event::Other(ClientEvent::Commit)) => rt.commit().map(|item| {
                let ev = buffer_committed(previous_item.as_deref(), &item);
                previous_item = Some(item);
                vec![ev]
            }),
            Ok(Event::Other(ClientEvent::Clear)) => {
                rt.clear();
                Ok(vec![buffer_cleared()])
            }
            Ok(Event::Other(ClientEvent::Unknown(ty))) => {
                Err(Error::Invalid(format!("unknown event type {ty:?}")))
            }
            Ok(Event::Other(ClientEvent::SessionUpdate { .. })) => Ok(Vec::new()),
        };
        // a commit or clear makes the running hypothesis stale: stop it
        if let Some(Job {
            kind: Kind::Partial { generation, .. },
            guard,
            ..
        }) = &job
        {
            if *generation != rt.generation {
                guard.gone.store(true, Ordering::SeqCst);
            }
        }
        let sent = match outcome {
            Ok(events) => {
                let mut ok = Ok(());
                for ev in events {
                    ok = conn.send(ev).await;
                    if ok.is_err() {
                        break;
                    }
                }
                ok
            }
            Err(e) => conn.send_error(&e).await,
        };
        if sent.is_err() {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::speech::server::tests::serve;
    use axum::routing::get;
    use axum::Router;
    use base64::Engine as _;
    use futures::{SinkExt as _, StreamExt as _};
    use tokio::sync::Semaphore;
    use tokio_tungstenite::tungstenite::Message as WsMessage;

    /// `ms` of a loud 220 Hz tone.
    fn tone(ms: usize) -> Vec<i16> {
        (0..SAMPLE_RATE * ms / 1000)
            .map(|i| {
                (12_000.0 * (i as f32 * 220.0 * std::f32::consts::TAU / 16_000.0).sin()) as i16
            })
            .collect()
    }

    /// `ms` of faint noise.
    fn hush(ms: usize) -> Vec<i16> {
        (0..SAMPLE_RATE * ms / 1000)
            .map(|i| if i % 7 < 3 { 3 } else { -3 })
            .collect()
    }

    #[test]
    fn energy_finds_speech_and_the_silence_after_it() {
        let mut buf = hush(500);
        buf.extend(tone(800));
        buf.extend(hush(900));
        let a = analyze(&buf, None);
        assert!(a.speech);
        assert!(
            (a.trailing_silence as i64 - (SAMPLE_RATE * 900 / 1000) as i64).abs() <= FRAME as i64,
            "{}",
            a.trailing_silence
        );
        assert!(!analyze(&hush(2000), None).speech);
        assert!(!analyze(&vec![0; 32_000], None).speech);
        assert!(!analyze(&[], None).speech);
        let mut click = hush(1000);
        click[8000] = 20_000;
        assert!(!analyze(&click, None).speech);
    }

    #[test]
    fn the_cut_falls_in_the_quietest_frame_of_the_tail() {
        let mut buf = tone(6000);
        let gap = buf.len() - 3 * SAMPLE_RATE;
        buf[gap..gap + 400].iter_mut().for_each(|s| *s = 0);
        buf.extend(tone(1000));
        let cut = quietest_cut(&buf, 5 * SAMPLE_RATE);
        assert!(cut >= gap - FRAME && cut <= gap + 400, "{cut} vs {gap}");
    }

    #[test]
    fn two_hypotheses_agree_on_a_prefix_and_a_word_goes_out_once() {
        let mut a = Agreement::default();
        assert_eq!(a.update("the birch"), None);
        assert_eq!(a.update("The birch canoe").as_deref(), Some("The birch"));
        assert_eq!(a.update("the birch canoe slid").as_deref(), Some(" canoe"));
        // a changed word before the emitted ones takes nothing back
        assert_eq!(a.update("the beach canoe slid on"), None);
        assert_eq!(
            a.update("the beach canoe slid on the").as_deref(),
            Some(" slid on")
        );
        assert_eq!(a.finish("the birch canoe slid on the end"), None);
        assert_eq!(
            a.finish("the beach canoe slid on the end").as_deref(),
            Some(" the end")
        );
        assert_eq!(a.finish("the beach canoe slid on the end"), None);
        a.reset();
        assert_eq!(a.finish("A B").as_deref(), Some("A B"));
        let mut b = Agreement::default();
        b.update("one two");
        b.update("one two three");
        assert_eq!(b.finish("won too three four"), None);
    }

    #[test]
    fn session_update_reads_turn_detection() {
        let ev = |td: &str| {
            parse_event(
                &format!(
                    r#"{{"type":"session.update","session":{{"audio":{{"input":{{{td}}}}}}}}}"#
                ),
                BUFFER_SAMPLES,
                BUFFER_SAMPLES,
            )
        };
        assert_eq!(
            ev(r#""turn_detection":{"type":"server_vad"}"#).unwrap(),
            Event::Update {
                rate: None,
                language: None,
                vad: Some(Some(700))
            }
        );
        assert_eq!(
            ev(r#""turn_detection":{"type":"server_vad","silence_duration_ms":300},"transcription":{"language":"fr"}"#).unwrap(),
            Event::Update { rate: None, language: Some("fr".into()), vad: Some(Some(300)) }
        );
        assert_eq!(
            ev(r#""turn_detection":null"#).unwrap(),
            Event::Update {
                rate: None,
                language: None,
                vad: Some(None)
            }
        );
        assert_eq!(
            ev("").unwrap(),
            Event::Update {
                rate: None,
                language: None,
                vad: None
            }
        );
        for bad in [
            r#""turn_detection":{"type":"semantic_vad"}"#,
            r#""turn_detection":{"type":"server_vad","silence_duration_ms":10}"#,
            r#""turn_detection":{"type":"server_vad","silence_duration_ms":"x"}"#,
            r#""turn_detection":3"#,
            r#""format":{"type":"audio/pcmu"}"#,
        ] {
            assert!(matches!(ev(bad), Err(Error::Invalid(_))), "{bad}");
        }
        assert_eq!(
            parse_event(r#"{"type":"input_audio_buffer.commit"}"#, 10, 10).unwrap(),
            Event::Other(ClientEvent::Commit)
        );
        assert!(parse_event("nope", 10, 10).is_err());
    }

    #[test]
    fn turn_detection_commits_an_utterance_after_its_silence() {
        let mut rt = Rt::new();
        rt.settings.vad_silence_ms = Some(700);
        let mut audio = hush(400);
        audio.extend(tone(1000));
        // not yet: 300 ms of silence after the speech
        audio.extend(hush(300));
        assert!(rt.append(&audio).unwrap().is_empty());
        assert!(rt.finals.is_empty());
        let items = rt.append(&hush(500)).unwrap();
        assert_eq!(items, vec!["item_0"]);
        assert_eq!(rt.finals.len(), 1);
        assert!(rt.buffer.is_empty());
        assert_eq!(rt.item(), "item_1");
        for _ in 0..10 {
            rt.append(&hush(1000)).unwrap();
        }
        assert!(rt.buffer.len() <= 4 * SAMPLE_RATE / 2 + SAMPLE_RATE);
        assert_eq!(rt.finals.len(), 1);
    }

    #[test]
    fn a_full_queue_is_an_error_only_before_the_first_commit_of_an_append() {
        let mut rt = Rt::new();
        for _ in 0..MAX_QUEUED_ITEMS - 1 {
            rt.append(&tone(100)).unwrap();
            rt.commit().unwrap();
        }
        rt.append(&tone(1000)).unwrap();
        let mut committed = Vec::new();
        assert!(rt.commit_some(8000, &mut committed).unwrap());
        assert_eq!(committed.len(), 1);
        assert!(!rt.commit_some(4000, &mut committed).unwrap());
        assert_eq!(committed.len(), 1);
        let mut none = Vec::new();
        assert!(matches!(
            rt.commit_some(4000, &mut none),
            Err(Error::Failed(_))
        ));
    }

    #[test]
    fn a_commit_keeps_the_language_it_was_made_with() {
        let mut rt = Rt::new();
        rt.settings.language = Some("fr".into());
        rt.append(&tone(1000)).unwrap();
        rt.commit().unwrap();
        rt.settings.language = Some("de".into());
        assert_eq!(rt.finals[0].language.as_deref(), Some("fr"));
    }

    #[test]
    fn unbroken_speech_is_cut_at_the_quietest_point() {
        let mut rt = Rt::new();
        rt.settings.vad_silence_ms = Some(700);
        let mut audio = tone(26_000);
        let gap = audio.len();
        audio.extend(vec![0i16; 480]);
        audio.extend(tone(5_000));
        let items = rt.append(&audio).unwrap();
        assert_eq!(items, vec!["item_0"]);
        let first = &rt.finals[0].audio;
        assert!(
            first.len() >= gap - FRAME && first.len() <= gap + 480,
            "{}",
            first.len()
        );
        assert!(rt.buffer.len() > 4 * SAMPLE_RATE);
    }

    #[test]
    fn a_manual_session_commits_what_the_client_says() {
        let mut rt = Rt::new();
        assert!(matches!(rt.commit(), Err(Error::CommitEmpty)));
        rt.append(&tone(1000)).unwrap();
        assert!(rt.append(&tone(1000)).unwrap().is_empty());
        assert_eq!(rt.commit().unwrap(), "item_0");
        assert!(matches!(rt.commit(), Err(Error::CommitEmpty)));
        rt.append(&tone(500)).unwrap();
        rt.clear();
        assert!(rt.buffer.is_empty());
        for _ in 0..MAX_QUEUED_ITEMS {
            rt.append(&tone(100)).unwrap();
            rt.commit().ok();
        }
        rt.append(&tone(100)).unwrap();
        assert!(matches!(rt.commit(), Err(Error::Failed(_))));
    }

    /// A decoder that hears one word per 0.5 s of audio.
    struct Fake {
        busy: AtomicBool,
        finals: std::sync::atomic::AtomicUsize,
    }

    fn words(n: usize) -> String {
        (0..n)
            .map(|i| format!("w{i}"))
            .collect::<Vec<_>>()
            .join(" ")
    }

    impl Decode for Fake {
        fn finish(
            &self,
            samples: &[i16],
            language: Option<&str>,
            _: Arc<AtomicBool>,
        ) -> Result<String, Error> {
            self.finals.fetch_add(1, Ordering::SeqCst);
            Ok(format!(
                "{} [{}]",
                words(samples.len() / (SAMPLE_RATE / 2)),
                language.unwrap_or("-")
            ))
        }
        fn partial(
            &self,
            samples: &[i16],
            _: Option<&str>,
            _: Arc<AtomicBool>,
        ) -> Result<Option<String>, Error> {
            if self.busy.load(Ordering::SeqCst) {
                return Ok(None);
            }
            Ok(Some(words(samples.len() / (SAMPLE_RATE / 2))))
        }
    }

    async fn start(d: Arc<Fake>) -> std::net::SocketAddr {
        async fn handler(
            State((d, cfg)): State<(Arc<Fake>, Config)>,
            ws: WebSocketUpgrade,
        ) -> Response {
            ws.on_upgrade(move |s| run(d, cfg, "m".into(), s))
        }
        let cfg = Config {
            sessions: Arc::new(Semaphore::new(2)),
            idle: Duration::from_secs(5),
            write: Duration::from_secs(5),
            commit: Duration::from_secs(5),
        };
        serve(
            Router::new()
                .route("/v1/realtime", get(handler))
                .with_state((d, cfg)),
        )
        .await
    }

    type Ws = tokio_tungstenite::WebSocketStream<
        tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
    >;

    async fn connect(addr: std::net::SocketAddr) -> Ws {
        let (ws, _) = tokio_tungstenite::connect_async(format!("ws://{addr}/v1/realtime"))
            .await
            .unwrap();
        ws
    }

    async fn event(ws: &mut Ws) -> Value {
        let read = async {
            loop {
                match ws.next().await {
                    Some(Ok(WsMessage::Text(t))) => break serde_json::from_str(&t).unwrap(),
                    Some(Ok(_)) => continue,
                    other => panic!("socket ended: {other:?}"),
                }
            }
        };
        tokio::time::timeout(Duration::from_secs(10), read)
            .await
            .expect("no event")
    }

    async fn send(ws: &mut Ws, v: Value) {
        ws.send(WsMessage::Text(v.to_string())).await.unwrap();
    }

    fn append(samples: &[i16]) -> Value {
        let bytes: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        json!({"type": "input_audio_buffer.append",
               "audio": base64::engine::general_purpose::STANDARD.encode(bytes)})
    }

    #[tokio::test]
    async fn a_session_streams_deltas_and_completes_on_commit() {
        let fake = Arc::new(Fake {
            busy: AtomicBool::new(false),
            finals: 0.into(),
        });
        let addr = start(fake.clone()).await;
        let mut ws = connect(addr).await;
        assert_eq!(event(&mut ws).await["type"], "session.created");
        send(
            &mut ws,
            json!({"type": "session.update", "session": {"audio": {"input": {
            "transcription": {"language": "fr"}}}}}),
        )
        .await;
        let updated = event(&mut ws).await;
        assert_eq!(updated["type"], "session.updated");
        assert_eq!(
            updated["session"]["audio"]["input"]["transcription"]["language"],
            "fr"
        );
        // 1 s then 1 s more: two hypotheses, so the first words are stable
        send(&mut ws, append(&tone(1000))).await;
        send(&mut ws, append(&tone(1000))).await;
        send(&mut ws, append(&tone(1000))).await;
        let mut heard = String::new();
        while heard.split_whitespace().count() < 2 {
            let ev = event(&mut ws).await;
            assert_eq!(
                ev["type"], "conversation.item.input_audio_transcription.delta",
                "{ev}"
            );
            assert_eq!(ev["item_id"], "item_0");
            heard.push_str(ev["delta"].as_str().unwrap());
            send(&mut ws, append(&tone(1000))).await;
        }
        assert!(heard.starts_with("w0 w1"), "{heard}");
        send(&mut ws, json!({"type": "input_audio_buffer.commit"})).await;
        let mut completed = None;
        while completed.is_none() {
            let ev = event(&mut ws).await;
            match ev["type"].as_str().unwrap() {
                "input_audio_buffer.committed" => assert_eq!(ev["item_id"], "item_0"),
                "conversation.item.input_audio_transcription.delta" => {
                    heard.push_str(ev["delta"].as_str().unwrap());
                }
                "conversation.item.input_audio_transcription.completed" => completed = Some(ev),
                other => panic!("{other}: {ev}"),
            }
        }
        let completed = completed.unwrap();
        assert_eq!(completed["item_id"], "item_0");
        assert!(completed["transcript"].as_str().unwrap().ends_with("[fr]"));
        assert_eq!(fake.finals.load(Ordering::SeqCst), 1);
        send(&mut ws, json!({"type": "input_audio_buffer.commit"})).await;
        let err = event(&mut ws).await;
        assert_eq!(err["error"]["type"], "input_audio_buffer_commit_empty");
    }

    #[tokio::test]
    async fn a_busy_worker_gets_no_hypotheses_and_turn_detection_commits_alone() {
        let fake = Arc::new(Fake {
            busy: AtomicBool::new(true),
            finals: 0.into(),
        });
        let addr = start(fake.clone()).await;
        let mut ws = connect(addr).await;
        event(&mut ws).await;
        send(
            &mut ws,
            json!({"type": "session.update", "session": {"audio": {"input": {
            "turn_detection": {"type": "server_vad", "silence_duration_ms": 300}}}}}),
        )
        .await;
        assert_eq!(
            event(&mut ws).await["session"]["audio"]["input"]["turn_detection"]
                ["silence_duration_ms"],
            300
        );
        send(&mut ws, append(&tone(1500))).await;
        send(&mut ws, append(&hush(600))).await;
        let committed = event(&mut ws).await;
        assert_eq!(committed["type"], "input_audio_buffer.committed");
        // no hypothesis ran, so the words all arrive with the final
        let delta = event(&mut ws).await;
        assert_eq!(
            delta["type"],
            "conversation.item.input_audio_transcription.delta"
        );
        let done = event(&mut ws).await;
        assert_eq!(
            done["type"],
            "conversation.item.input_audio_transcription.completed"
        );
        let transcript = done["transcript"].as_str().unwrap();
        assert!(transcript.starts_with("w0 w1 w2"));
        assert!(transcript.starts_with(delta["delta"].as_str().unwrap()));
    }

    #[tokio::test]
    async fn the_session_cap_and_a_stray_event() {
        let fake = Arc::new(Fake {
            busy: AtomicBool::new(false),
            finals: 0.into(),
        });
        let addr = start(fake).await;
        let mut a = connect(addr).await;
        let mut b = connect(addr).await;
        event(&mut a).await;
        event(&mut b).await;
        let mut c = connect(addr).await;
        let refused = event(&mut c).await;
        assert_eq!(refused["type"], "error");
        send(&mut a, json!({"type": "response.create"})).await;
        assert_eq!(
            event(&mut a).await["error"]["type"],
            "invalid_request_error"
        );
    }
}
