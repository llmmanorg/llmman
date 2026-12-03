//! `GET /v1/realtime` for the Nemotron streaming ASR worker: a transcription WebSocket in
//! the shape of the other workers' ([`super::realtime`]) over a model that streams.
//! Audio goes straight into the cache-aware encoder ([`super::asr_stream`]) and every chunk
//! that adds text sends a `...transcription.delta` at once: text the model has decided on,
//! never retracted. A chunk is 1 + R encoder frames of 80 ms (80..1120 ms, the model cards).
//!
//! An item ends with `input_audio_buffer.commit` or `server_vad` silence: the stream is
//! finished, which flushes the last words, and `...completed` carries the whole transcript
//! and language. The next audio starts a new item on a fresh stream. `session.update` takes
//! `audio.input.transcription.language` and, as an extension, `chunk_ms`, both applying to
//! the next item; deltas carry extension fields `audio_end_ms` and `compute_ms`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::extract::ws::{WebSocket, WebSocketUpgrade};
use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::{IntoResponse, Response};
use serde_json::{json, Value};
use tokio::task::JoinHandle;

use super::asr::{AsrHParams, Prompt};
use super::asr_server::{resolve_prompt, resolve_right, Server, MAX_SECONDS};
use super::asr_stream::Stream;
use super::realtime::{
    self, admit, buffer_cleared, buffer_committed, capped, direct_hit, object, recv_event,
    session_id, ClientEvent, Config, Conn, Received,
};
use super::salm_realtime::{measure, parse_event, vad_object, Event};
use super::server::{Error, Guard, SAMPLE_RATE};

/// Samples a session holds waiting for the model; it runs faster than real time, so a client
/// this far ahead is refused.
pub const PENDING_SAMPLES: usize = 60 * SAMPLE_RATE;
pub const ITEM_SAMPLES: usize = MAX_SECONDS * SAMPLE_RATE;
/// Committed items waiting for the worker, per session; each takes a stream of caches.
const MAX_QUEUED_ITEMS: usize = 8;
/// Seconds one batch of audio or a commit may take, queue included.
pub const STEP_SECONDS: u64 = 120;
/// Audio kept for the energy measure of turn detection: 30 s.
const VAD_WINDOW: usize = 30 * SAMPLE_RATE;

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Settings {
    /// `None` is `auto` (or English for the English model).
    pub language: Option<String>,
    pub chunk_ms: Option<usize>,
    pub vad_silence_ms: Option<u32>,
}

/// The `session.audio.input.transcription.chunk_ms` of a `session.update`.
pub fn parse_chunk_ms(text: &str) -> Result<Option<usize>, Error> {
    let v: Value = match serde_json::from_str(text) {
        Ok(v) => v,
        Err(_) => return Ok(None),
    };
    if v["type"].as_str() != Some("session.update") {
        return Ok(None);
    }
    let input = object(object(object(&v, "session")?, "audio")?, "input")?;
    match &object(input, "transcription")?["chunk_ms"] {
        Value::Null => Ok(None),
        c => c
            .as_u64()
            .and_then(|c| usize::try_from(c).ok())
            .map(Some)
            .ok_or_else(|| {
                Error::Invalid(
                    "session.audio.input.transcription.chunk_ms must be a whole number of ms"
                        .into(),
                )
            }),
    }
}

fn session_event(ty: &str, id: &str, model: &str, s: &Settings, default_ms: usize) -> Value {
    let mut session = realtime::session_object(
        id,
        model,
        SAMPLE_RATE as u32,
        s.language.as_deref().unwrap_or_default(),
        vad_object(s.vad_silence_ms),
    );
    session["audio"]["input"]["transcription"]["chunk_ms"] =
        json!(s.chunk_ms.unwrap_or(default_ms));
    realtime::session_event(ty, session)
}

#[derive(Debug, Clone, PartialEq)]
pub enum Out {
    Delta {
        item: String,
        text: String,
        audio_end_ms: usize,
        compute_ms: u64,
    },
    Completed {
        item: String,
        transcript: String,
        language: String,
        audio_ms: usize,
    },
}

impl Out {
    pub fn event(&self) -> Value {
        match self {
            Out::Delta {
                item,
                text,
                audio_end_ms,
                compute_ms,
            } => {
                let mut ev = realtime::transcription_delta(item, text);
                ev["audio_end_ms"] = json!(audio_end_ms);
                ev["compute_ms"] = json!(compute_ms);
                ev
            }
            Out::Completed {
                item,
                transcript,
                language,
                audio_ms,
            } => {
                let mut ev = realtime::transcription_completed(item, transcript);
                ev["audio_ms"] = json!(audio_ms);
                if !language.is_empty() {
                    ev["language"] = json!(language);
                }
                ev
            }
        }
    }
}

#[derive(Debug, Clone)]
struct Plan {
    right: usize,
    prompt: Prompt,
}

enum Cmd {
    Audio(String, Plan, Vec<i16>),
    Commit(String),
    Clear,
}

/// What a batch left behind: the open stream, what to tell the client, and the failure that cut
/// the batch short (earlier outputs, e.g. an acknowledged commit, still count). `_keep` makes
/// the server outlive the stream, whose buffers belong to its backend.
struct Batch {
    stream: Option<Stream>,
    outs: Vec<Out>,
    error: Option<Error>,
    _keep: Arc<Server>,
}

/// Runs `cmds` over `stream` under the worker lock; the first failure ends the batch.
fn run_batch(
    s: &Arc<Server>,
    mut stream: Option<Stream>,
    cmds: Vec<Cmd>,
    gone: &Arc<AtomicBool>,
) -> Batch {
    s.waiting.fetch_add(1, Ordering::SeqCst);
    let mut worker = s.worker.lock().unwrap_or_else(|e| e.into_inner());
    s.waiting.fetch_sub(1, Ordering::SeqCst);
    worker.set_abort_flag(gone.clone());
    let cancelled = || gone.load(Ordering::SeqCst);
    let fail = |e: anyhow::Error| super::server::compute_error(e, cancelled());
    let mut outs = Vec::new();
    let mut run = |cmd: Cmd, stream: &mut Option<Stream>| -> Result<(), Error> {
        if cancelled() {
            return Err(Error::Cancelled);
        }
        match cmd {
            Cmd::Audio(item, plan, pcm) => {
                if stream.is_none() {
                    *stream = Some(worker.new_stream(plan.right, &plan.prompt).map_err(fail)?);
                }
                let Some(st) = stream.as_mut() else {
                    return Ok(());
                };
                let chunks = worker.advance(st, &pcm, false).map_err(fail)?;
                push_deltas(&mut outs, &item, chunks);
            }
            Cmd::Commit(item) => {
                let Some(mut st) = stream.take() else {
                    return Ok(());
                };
                let chunks = worker.advance(&mut st, &[], true).map_err(fail)?;
                push_deltas(&mut outs, &item, chunks);
                outs.push(Out::Completed {
                    item,
                    transcript: st.text(),
                    language: st.language(),
                    audio_ms: st.samples() * 1000 / SAMPLE_RATE,
                });
            }
            Cmd::Clear => *stream = None,
        }
        Ok(())
    };
    let mut error = None;
    for cmd in cmds {
        if let Err(e) = run(cmd, &mut stream) {
            error = Some(e);
            break;
        }
    }
    Batch {
        stream,
        outs,
        error,
        _keep: s.clone(),
    }
}

fn queued_items(cmds: &[Cmd]) -> usize {
    cmds.iter().filter(|c| matches!(c, Cmd::Commit(_))).count()
}

fn queue_full() -> Error {
    Error::Failed(format!(
        "{MAX_QUEUED_ITEMS} items are waiting for the model, try again later"
    ))
}

/// Drops the queued audio of the open item, keeping earlier items' audio and commits (the client
/// was told they are committed); returns the samples still queued.
fn discard_item(cmds: &mut Vec<Cmd>, open: Option<&str>) -> usize {
    cmds.retain(|c| !matches!(c, Cmd::Audio(item, ..) if Some(item.as_str()) == open));
    cmds.iter()
        .map(|c| match c {
            Cmd::Audio(_, _, pcm) => pcm.len(),
            _ => 0,
        })
        .sum()
}

fn push_deltas(outs: &mut Vec<Out>, item: &str, chunks: Vec<super::asr_stream::ChunkOut>) {
    for c in chunks {
        if c.text.is_empty() {
            continue;
        }
        outs.push(Out::Delta {
            item: item.to_owned(),
            text: c.text,
            audio_end_ms: (c.first_frame + c.frames) * 80,
            compute_ms: (c.encode + c.decode).as_millis() as u64,
        });
    }
}

struct Vad {
    recent: Vec<i16>,
    floor: Option<f32>,
    spoke: bool,
}

impl Vad {
    fn new() -> Vad {
        Vad {
            recent: Vec::new(),
            floor: None,
            spoke: false,
        }
    }

    fn reset(&mut self) {
        self.recent.clear();
        self.spoke = false;
    }

    /// True when speech was followed by `silence_ms` of quiet. Fed in window-sized slices so speech
    /// early in a long append is seen before the window moves past it.
    fn feed(&mut self, samples: &[i16], silence_ms: u32) -> bool {
        let quiet = SAMPLE_RATE * silence_ms as usize / 1000;
        for part in samples.chunks(VAD_WINDOW) {
            self.recent.extend_from_slice(part);
            if self.recent.len() > VAD_WINDOW {
                let drop = self.recent.len() - VAD_WINDOW;
                self.recent.drain(..drop);
            }
            let act = measure(&self.recent, &mut self.floor);
            self.spoke |= act.speech;
            if self.spoke && act.trailing_silence >= quiet {
                return true;
            }
        }
        false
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
    capped(ws).on_upgrade(move |socket| run(s, cfg, socket))
}

struct Job {
    /// Dropped with the job: stops its compute.
    _guard: Guard,
    handle: JoinHandle<Batch>,
    started: Instant,
}

async fn run(s: Arc<Server>, cfg: Config, socket: WebSocket) {
    let mut conn = Conn {
        socket,
        write: cfg.write,
    };
    let Some(_permit) = admit(&mut conn, &cfg.sessions).await else {
        return;
    };
    let id = session_id();
    let model = s.model.clone();
    let hp = s.hp.clone();
    let default_ms = AsrHParams::chunk_ms(hp.default_right_ctx);
    let mut settings = Settings::default();
    if conn
        .send(session_event(
            "session.created",
            &id,
            &model,
            &settings,
            default_ms,
        ))
        .await
        .is_err()
    {
        return;
    }
    // Dropped in this order: the stream before the server whose backend
    // owns its buffers.
    let mut stream: Option<Stream> = None;
    let mut job: Option<Job> = None;
    let mut cmds: Vec<Cmd> = Vec::new();
    let mut pending = 0usize;
    let mut item_samples = 0usize;
    let mut open_item: Option<String> = None;
    let mut next_item = 0u64;
    let mut previous_item: Option<String> = None;
    let mut vad = Vad::new();
    let mut last_event = Instant::now();
    loop {
        if job.is_none() && !cmds.is_empty() {
            let guard = Guard::new();
            let gone = guard.gone.clone();
            let batch = std::mem::take(&mut cmds);
            pending = 0;
            let st = stream.take();
            let server = s.clone();
            let handle = tokio::task::spawn_blocking(move || run_batch(&server, st, batch, &gone));
            job = Some(Job {
                _guard: guard,
                handle,
                started: Instant::now(),
            });
        }
        // the idle clock stands still while the worker is busy
        let idle = if job.is_some() {
            Duration::from_secs(24 * 3600)
        } else {
            cfg.idle
        };
        let deadline = job
            .as_ref()
            .map(|j| tokio::time::Instant::from_std(j.started + cfg.commit));
        let text = tokio::select! {
            biased;
            joined = async {
                match job.as_mut() {
                    Some(j) => (&mut j.handle).await,
                    None => std::future::pending().await,
                }
            } => {
                let Some(_finished) = job.take() else { continue };
                match joined {
                    Ok(batch) => {
                        stream = batch.stream;
                        for out in &batch.outs {
                            if conn.send(out.event()).await.is_err() {
                                return;
                            }
                        }
                        // the item the batch failed on is gone with its audio
                        // and the client's commits behind it: end the session
                        if let Some(e) = batch.error {
                            if !matches!(e, Error::Cancelled) {
                                conn.refuse(&e).await;
                            }
                            return;
                        }
                    }
                    Err(e) => {
                        let e = Error::Failed(format!("transcription task failed: {e}"));
                        conn.refuse(&e).await;
                        return;
                    }
                }
                last_event = Instant::now();
                continue;
            }
            () = async {
                match deadline {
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
        let room = PENDING_SAMPLES.saturating_sub(pending);
        let parsed = parse_event(&text, room, PENDING_SAMPLES)
            .and_then(|ev| parse_chunk_ms(&text).map(|ms| (ev, ms)));
        let outcome: Result<Vec<Value>, Error> = match parsed {
            Err(e) => Err(e),
            Ok((
                Event::Update {
                    rate,
                    language,
                    vad: vad_update,
                },
                chunk_ms,
            )) => {
                let checked = (|| {
                    if let Some(rate) = rate.filter(|&r| r as usize != SAMPLE_RATE) {
                        return Err(Error::Invalid(format!(
                            "audio.input.format.rate {rate}: the worker accepts {SAMPLE_RATE} Hz PCM16 only"
                        )));
                    }
                    let language = match language {
                        Some(l) => {
                            let l = Some(l).filter(|l| !l.is_empty());
                            resolve_prompt(&s.prompts, l.as_deref())?;
                            Some(l)
                        }
                        None => None,
                    };
                    let chunk_ms = match chunk_ms {
                        Some(ms) => {
                            hp.right_ctx_for_ms(ms)
                                .map_err(|e| Error::Invalid(e.to_string()))?;
                            Some(ms)
                        }
                        None => None,
                    };
                    Ok((language, chunk_ms))
                })();
                checked.map(|(language, chunk_ms)| {
                    if let Some(l) = language {
                        settings.language = l;
                    }
                    if let Some(ms) = chunk_ms {
                        settings.chunk_ms = Some(ms);
                    }
                    if let Some(v) = vad_update {
                        settings.vad_silence_ms = v;
                    }
                    vec![session_event(
                        "session.updated",
                        &id,
                        &model,
                        &settings,
                        default_ms,
                    )]
                })
            }
            Ok((Event::Other(ClientEvent::Append(samples)), _)) => {
                if samples.is_empty() {
                    Err(Error::Invalid(
                        "input_audio_buffer.append holds no audio".into(),
                    ))
                } else if queued_items(&cmds) >= MAX_QUEUED_ITEMS {
                    Err(queue_full())
                } else if item_samples + samples.len() > ITEM_SAMPLES {
                    Err(Error::TooLarge(format!(
                        "an item holds at most {MAX_SECONDS} s of audio, commit it"
                    )))
                } else {
                    let plan = plan_of(&s, &settings);
                    plan.map(|plan| {
                        let item = open_item
                            .get_or_insert_with(|| {
                                let item = format!("item_{next_item}");
                                next_item += 1;
                                item
                            })
                            .clone();
                        item_samples += samples.len();
                        pending += samples.len();
                        let commit = settings
                            .vad_silence_ms
                            .is_some_and(|ms| vad.feed(&samples, ms));
                        cmds.push(Cmd::Audio(item.clone(), plan, samples));
                        let mut events = Vec::new();
                        if commit {
                            cmds.push(Cmd::Commit(item.clone()));
                            events.push(buffer_committed(previous_item.as_deref(), &item));
                            previous_item = Some(item);
                            open_item = None;
                            item_samples = 0;
                            vad.reset();
                        }
                        events
                    })
                }
            }
            Ok((Event::Other(ClientEvent::Commit), _)) => match open_item.take() {
                None => Err(Error::CommitEmpty),
                Some(item) if queued_items(&cmds) >= MAX_QUEUED_ITEMS => {
                    open_item = Some(item);
                    Err(queue_full())
                }
                Some(item) => {
                    cmds.push(Cmd::Commit(item.clone()));
                    let ev = buffer_committed(previous_item.as_deref(), &item);
                    previous_item = Some(item);
                    item_samples = 0;
                    vad.reset();
                    Ok(vec![ev])
                }
            },
            Ok((Event::Other(ClientEvent::Clear), _)) => {
                pending = discard_item(&mut cmds, open_item.as_deref());
                cmds.push(Cmd::Clear);
                open_item = None;
                item_samples = 0;
                vad.reset();
                Ok(vec![buffer_cleared()])
            }
            Ok((Event::Other(ClientEvent::Unknown(ty)), _)) => {
                Err(Error::Invalid(format!("unknown event type {ty:?}")))
            }
            Ok((Event::Other(ClientEvent::SessionUpdate { .. }), _)) => Ok(Vec::new()),
        };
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

/// The plan of an item that starts now. The model's header is read
/// without the worker lock, which a batch may hold for a while.
fn plan_of(s: &Server, settings: &Settings) -> Result<Plan, Error> {
    Ok(Plan {
        right: resolve_right(&s.hp, settings.chunk_ms, s.hp.default_right_ctx)?,
        prompt: resolve_prompt(&s.prompts, settings.language.as_deref())?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn update(extra: &str) -> String {
        format!(
            r#"{{"type":"session.update","session":{{"audio":{{"input":{{"transcription":{{{extra}}}}}}}}}}}"#
        )
    }

    #[test]
    fn chunk_ms_comes_from_the_transcription_object_of_a_session_update() {
        assert_eq!(parse_chunk_ms(&update("")).unwrap(), None);
        assert_eq!(
            parse_chunk_ms(&update(r#""chunk_ms":160"#)).unwrap(),
            Some(160)
        );
        assert_eq!(
            parse_chunk_ms(&update(r#""chunk_ms":null,"language":"es""#)).unwrap(),
            None
        );
        for bad in [
            r#""chunk_ms":"fast""#,
            r#""chunk_ms":-80"#,
            r#""chunk_ms":1.5"#,
        ] {
            let e = parse_chunk_ms(&update(bad)).unwrap_err();
            assert!(
                matches!(&e, Error::Invalid(m) if m.contains("chunk_ms")),
                "{bad}: {e:?}"
            );
        }
        // other events and garbage are the event parser's to refuse
        assert_eq!(
            parse_chunk_ms(r#"{"type":"input_audio_buffer.commit"}"#).unwrap(),
            None
        );
        assert_eq!(parse_chunk_ms("not json").unwrap(), None);
    }

    #[test]
    fn the_session_names_its_language_chunk_and_turn_detection() {
        let mut s = Settings::default();
        let ev = session_event("session.created", "sess_0", "m", &s, 1120);
        assert_eq!(ev["type"], "session.created");
        let input = &ev["session"]["audio"]["input"];
        assert_eq!(input["transcription"]["chunk_ms"], 1120);
        assert_eq!(input["transcription"]["language"], "");
        assert!(input["turn_detection"].is_null());
        s.language = Some("es-ES".into());
        s.chunk_ms = Some(160);
        s.vad_silence_ms = Some(700);
        let ev = session_event("session.updated", "sess_0", "m", &s, 1120);
        let input = &ev["session"]["audio"]["input"];
        assert_eq!(input["transcription"]["chunk_ms"], 160);
        assert_eq!(input["transcription"]["language"], "es-ES");
        assert_eq!(input["turn_detection"]["silence_duration_ms"], 700);
    }

    #[test]
    fn deltas_and_completions_carry_their_item_and_the_extension_fields() {
        let d = Out::Delta {
            item: "item_3".into(),
            text: " world".into(),
            audio_end_ms: 1360,
            compute_ms: 12,
        }
        .event();
        assert_eq!(
            d["type"],
            "conversation.item.input_audio_transcription.delta"
        );
        assert_eq!(
            (d["item_id"].as_str(), d["delta"].as_str()),
            (Some("item_3"), Some(" world"))
        );
        assert_eq!(
            (d["audio_end_ms"].as_u64(), d["compute_ms"].as_u64()),
            (Some(1360), Some(12))
        );
        let c = Out::Completed {
            item: "item_3".into(),
            transcript: "hello world".into(),
            language: "de-DE".into(),
            audio_ms: 2000,
        }
        .event();
        assert_eq!(
            c["type"],
            "conversation.item.input_audio_transcription.completed"
        );
        assert_eq!(
            (c["transcript"].as_str(), c["language"].as_str()),
            (Some("hello world"), Some("de-DE"))
        );
        let none = Out::Completed {
            item: "i".into(),
            transcript: String::new(),
            language: String::new(),
            audio_ms: 0,
        }
        .event();
        assert!(none.get("language").is_none());
    }

    /// `ms` of a 220 Hz tone at 8000 (speech by the energy measure) or zeros.
    fn tone(ms: usize) -> Vec<i16> {
        (0..16 * ms)
            .map(|i| {
                (8000.0 * (2.0 * std::f64::consts::PI * 220.0 * i as f64 / 16_000.0).sin()) as i16
            })
            .collect()
    }

    #[test]
    fn turn_detection_commits_after_the_silence_that_follows_speech() {
        let mut vad = Vad::new();
        let feed = |v: &mut Vad, pcm: &[i16]| -> Option<usize> {
            pcm.chunks(1600)
                .position(|c| v.feed(c, 700))
                .map(|i| i * 100)
        };
        assert_eq!(feed(&mut vad, &vec![0i16; 16_000 * 3]), None);
        // speech, then silence: the commit comes 700 ms into it
        let mut vad = Vad::new();
        assert_eq!(feed(&mut vad, &tone(1500)), None);
        let at = feed(&mut vad, &vec![0i16; 16_000 * 2]).expect("commits");
        assert!((600..=900).contains(&at), "{at}");
        vad.reset();
        assert_eq!(feed(&mut vad, &vec![0i16; 16_000]), None);
    }

    #[test]
    fn speech_early_in_a_long_append_still_ends_the_turn() {
        let mut pcm = tone(1500);
        pcm.extend(vec![0i16; 16_000 * 31]);
        assert!(Vad::new().feed(&pcm, 700));
    }

    #[test]
    fn clearing_the_open_item_keeps_the_commits_before_it() {
        let plan = || Plan {
            right: 1,
            prompt: Prompt {
                index: None,
                key: String::new(),
                auto: false,
            },
        };
        let a = "item_0".to_string();
        let b = "item_1".to_string();
        let mut cmds = vec![
            Cmd::Audio(a.clone(), plan(), vec![0; 100]),
            Cmd::Commit(a.clone()),
            Cmd::Audio(b.clone(), plan(), vec![0; 50]),
        ];
        assert_eq!(queued_items(&cmds), 1);
        assert_eq!(discard_item(&mut cmds, Some(&b)), 100);
        assert!(matches!(
            cmds.as_slice(),
            [Cmd::Audio(x, ..), Cmd::Commit(y)] if *x == a && *y == a
        ));
        assert_eq!(discard_item(&mut cmds, None), 100);
        assert_eq!(cmds.len(), 2);
    }
}
