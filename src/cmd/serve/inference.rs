//! Follows each inference request to the end of its reply for
//! `crate::metrics::inference`. `usage::record_usage` drives it: one
//! [`Meter`] per request, which records when dropped, and [`Notes`] the
//! handlers leave on the way.

use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use axum::body::Bytes;
use axum::http::StatusCode;
use futures::StreamExt;
use tokio::time::Instant;

use crate::metrics::inference::{self as metrics, Finished, Outcome, Route};
use crate::usage::{Decoder, Dialect, Tokens};
use crate::wire::milestones::Observer;
use crate::wire::sse::LineBuffer;

use super::usage::{lock, with_capture, with_capture_handle, Capture};
use super::{ChatUpstream, Target};

/// What the handlers know of a request and its reply does not say.
#[derive(Default)]
pub(super) struct Notes {
    /// The model, where it went, and whether the name can be a label.
    model: Option<(String, Route, bool)>,
    /// The hosted model is in its provider's list.
    listed: bool,
    /// Set by [`watch_chat`], which sees the engine's own stream.
    first_token: Arc<OnceLock<Instant>>,
    watched: bool,
    /// What the engine's own replies said, where the client gets a
    /// translation, which may leave some out or have a zero for it.
    engine: Option<Said>,
    /// How many of those there are: a web search asks the model again.
    replies: u32,
    /// One of the model's replies reported no tokens.
    uncounted: bool,
    rejected: bool,
    /// Only loads or unloads a model.
    no_inference: bool,
    /// The prompt tokens of a reply that has no field for them.
    prompt: Option<u64>,
}

/// The tokens a reply reports and the time its engine spent generating.
type Said = (Option<Tokens>, Option<Duration>);

fn said(reply: &Decoder) -> Said {
    (reply.tokens(), reply.generation())
}

/// Two replies of one request together. Their time is known only if both
/// said theirs.
fn both(a: Said, b: Said) -> Said {
    let tokens = match (a.0, b.0) {
        (Some(mut sum), Some(more)) => {
            sum.add(&more);
            Some(sum)
        }
        (a, b) => a.or(b),
    };
    (tokens, a.1.zip(b.1).map(|(a, b)| a + b))
}

fn note(f: impl FnOnce(&mut Notes)) {
    with_capture(|capture| f(&mut capture.notes));
}

/// The request is for `model`, `stored` here or not known to be.
pub(super) fn note_local(model: &str, stored: bool) {
    note(|n| n.model = Some((model.to_string(), Route::Local, stored)));
}

/// Whether the provider lists the model asked of it.
pub(super) fn note_listed(listed: bool) {
    note(|n| n.listed = listed);
}

/// The request was turned away by a full queue.
pub(super) fn note_rejected() {
    note(|n| n.rejected = true);
}

/// The request generates nothing whatever comes of it.
pub(super) fn note_no_inference() {
    note(|n| n.no_inference = true);
}

/// The reply is to a prompt of `tokens` and cannot say so.
pub(super) fn note_prompt(tokens: u64) {
    note(|n| n.prompt = Some(tokens));
}

/// The model's reply had no token counts, and the client's cannot say so.
pub(super) fn note_uncounted() {
    note(|n| n.uncounted = true);
}

impl Notes {
    /// See `usage::note_target`, which calls this.
    pub(super) fn target(&mut self, model: &str, target: &Target) {
        self.model = Some(match target {
            Target::Local(_) => (model.to_string(), Route::Local, true),
            Target::Peer(_) => (model.to_string(), Route::Peer, false),
            // A provider that takes any name must not make a series of it.
            Target::Remote(remote) if !self.listed => {
                let prefix = crate::providers::REMOTE_PREFIX;
                let model = format!("{prefix}{}/{}", remote.provider, metrics::OTHER);
                (model, Route::Hosted, true)
            }
            Target::Remote(_) => (model.to_string(), Route::Hosted, true),
        });
        self.first_token = Default::default();
        self.watched = false;
        self.engine = None;
        self.replies = 0;
        self.uncounted = false;
    }
}

/// `upstream` read on its way to the routes that translate it, which may
/// hold its first token back and drop the engine's own timing. `counts_as` is
/// the target's.
pub(super) fn watch_chat(mut upstream: ChatUpstream, counts_as: Option<&str>) -> ChatUpstream {
    let mut metered = None;
    with_capture_handle(|capture| {
        let mut held = lock(capture);
        if held.metered && upstream.status.is_success() {
            let content_type = super::usage::content_type(&upstream.headers);
            let streamed = crate::usage::is_stream(content_type);
            let mut reply = Decoder::new(Dialect::OpenAi, content_type, false);
            if let Some(counts_as) = counts_as {
                reply = reply.counts_as(counts_as);
            }
            held.notes.watched = streamed;
            held.notes.replies += 1;
            metered = Some(Watch {
                capture: capture.clone(),
                at: held.notes.first_token.clone(),
                first: match streamed {
                    true => FirstToken::new("/v1/chat/completions", Dialect::OpenAi),
                    false => FirstToken::Done,
                },
                reply,
            });
        }
    });
    if let Some(watch) = metered {
        let body = futures::stream::unfold((upstream.body, watch), |(mut body, mut watch)| async {
            let item = body.next().await;
            if let Some(Ok(chunk)) = &item {
                watch.chunk(chunk);
            }
            item.map(|item| (item, (body, watch)))
        });
        upstream.body = body.boxed();
    }
    upstream
}

/// One engine reply [`watch_chat`] reads, noted when dropped: at its end,
/// or cut off.
struct Watch {
    capture: Arc<Mutex<Capture>>,
    at: Arc<OnceLock<Instant>>,
    first: FirstToken,
    reply: Decoder,
}

impl Watch {
    fn chunk(&mut self, chunk: &Bytes) {
        self.first.observe(chunk, &self.at);
        self.reply.feed(chunk.clone());
    }
}

impl Drop for Watch {
    fn drop(&mut self) {
        self.reply.finish();
        let last = said(&self.reply);
        let notes = &mut lock(&self.capture).notes;
        notes.uncounted |= last.0.is_none();
        notes.engine = Some(match notes.engine {
            Some(before) => both(before, last),
            None => last,
        });
    }
}

/// Longest line read for a first token.
const LINE_LIMIT: usize = 1 << 20;

/// Finds the first generated token of a streamed reply, then stops looking.
enum FirstToken {
    Events(Box<Observer>),
    /// The native API's NDJSON, as a peer sends it.
    Json(LineBuffer),
    Done,
}

impl FirstToken {
    fn new(route: &str, dialect: Dialect) -> Self {
        match dialect {
            Dialect::Ollama => Self::Json(LineBuffer::with_limit(LINE_LIMIT)),
            _ if route == "/v1/completions" => {
                Self::Events(Box::new(Observer::completions(LINE_LIMIT)))
            }
            _ if route == "/infill" => Self::Events(Box::new(Observer::infill(LINE_LIMIT))),
            _ => Observer::new(dialect, LINE_LIMIT)
                .map_or(Self::Done, |events| Self::Events(Box::new(events))),
        }
    }

    fn observe(&mut self, chunk: &[u8], at: &OnceLock<Instant>) {
        let (found, over) = match self {
            Self::Done => return,
            Self::Events(events) => {
                let seen = events.observe(chunk);
                (seen.milestones.token, seen.ended.is_some())
            }
            Self::Json(lines) => {
                let found = lines.push(chunk).iter().any(|line| ndjson_token(line));
                (found, lines.overflowed())
            }
        };
        if found {
            let _ = at.set(Instant::now());
        }
        if found || over {
            *self = Self::Done;
        }
    }
}

/// Whether a line of a native NDJSON stream carries generated output.
fn ndjson_token(line: &str) -> bool {
    let Ok(v) = serde_json::from_str::<serde_json::Value>(line) else {
        return false;
    };
    let text = |v: &serde_json::Value| v.as_str().is_some_and(|s| !s.is_empty());
    let message = &v["message"];
    [
        &v["response"],
        &v["thinking"],
        &message["content"],
        &message["thinking"],
    ]
    .into_iter()
    .any(text)
        || message["tool_calls"]
            .as_array()
            .is_some_and(|calls| !calls.is_empty())
}

/// How the body of a reply ended.
#[derive(Clone, Copy, PartialEq)]
enum End {
    /// It did not: the client left.
    Dropped,
    Clean,
    Broken,
}

/// One inference request. Records when dropped: at the end of the reply, or
/// when the client goes away before it.
pub(super) struct Meter {
    capture: Arc<Mutex<Capture>>,
    route: String,
    dialect: Dialect,
    started: Instant,
    status: Option<StatusCode>,
    watch: Option<FirstToken>,
    end: End,
    /// Of a successful reply, once its body was read.
    outcome: Option<Outcome>,
    /// What the reply the client was sent says.
    reply: Said,
    /// What the provider's own says, where that is another.
    provider: Option<Said>,
}

impl Meter {
    /// The meter of a request to `route`, or `None` if it runs no model.
    /// `path` is the request's own: Gemini names the method there.
    pub(super) fn new(route: &str, path: &str, capture: &Arc<Mutex<Capture>>) -> Option<Self> {
        let dialect = match route {
            "/api/embeddings" => Dialect::Ollama,
            _ => Dialect::of_route(route)?,
        };
        if dialect == Dialect::Gemini
            && !crate::wire::gemini::gemini_method(path).is_some_and(|(_, m)| m.generates())
        {
            return None;
        }
        lock(capture).metered = true;
        Some(Self {
            capture: capture.clone(),
            route: route.to_string(),
            dialect,
            started: Instant::now(),
            status: None,
            watch: None,
            end: End::Dropped,
            outcome: None,
            reply: Said::default(),
            provider: None,
        })
    }

    pub(super) fn dialect(&self) -> Dialect {
        self.dialect
    }

    /// The handler has answered with `status`, and a stream or not.
    pub(super) fn answered(&mut self, status: StatusCode, streamed: bool) {
        self.status = Some(status);
        if streamed && !lock(&self.capture).notes.watched {
            self.watch = Some(FirstToken::new(&self.route, self.dialect));
        }
    }

    /// A chunk of the reply passes. Free once the first token has.
    pub(super) fn observe(&mut self, chunk: &[u8]) {
        if let Some(watch) = &mut self.watch {
            watch.observe(chunk, &lock(&self.capture).notes.first_token);
            if matches!(watch, FirstToken::Done) {
                self.watch = None;
            }
        }
    }

    /// The reply's body is over, whole or cut off by an error.
    pub(super) fn body_ended(&mut self, whole: bool) {
        // A stream may still end after its error.
        if self.end == End::Dropped {
            self.end = if whole { End::Clean } else { End::Broken };
        }
    }

    /// Reads what the reply said and how it ended, off what the client was
    /// sent and off the provider's own reply where that was translated.
    pub(super) fn judge(&mut self, reply: &Decoder, upstream: &[Arc<Mutex<Decoder>>]) {
        self.reply = said(reply);
        self.provider = upstream.iter().map(|u| said(&lock(u))).reduce(both);
        if self.provider.is_some() {
            let uncounted = upstream.iter().any(|u| lock(u).tokens().is_none());
            lock(&self.capture).notes.uncounted = uncounted;
        }
        let failed = reply.failed() || upstream.iter().any(|u| lock(u).failed());
        // Some OpenAI-style engines end a stream without saying so.
        let whole = match self.dialect {
            Dialect::OpenAi => upstream.last().is_none_or(|u| lock(u).ended()),
            _ => reply.ended(),
        };
        self.outcome = Some(match self.end {
            End::Broken => Outcome::Failed,
            _ if failed => Outcome::Failed,
            End::Clean if whole => Outcome::Ok,
            End::Clean => Outcome::Failed,
            End::Dropped if reply.ended() => Outcome::Ok,
            End::Dropped => Outcome::Cancelled,
        });
    }
}

/// The outcome an error status says.
fn outcome_of(status: StatusCode) -> Outcome {
    match status {
        StatusCode::NOT_FOUND => Outcome::NotFound,
        StatusCode::TOO_MANY_REQUESTS => Outcome::Rejected,
        // Asked for what the model or its engine cannot do.
        StatusCode::NOT_IMPLEMENTED => Outcome::ClientError,
        s if s.is_client_error() => Outcome::ClientError,
        s if s.is_success() => Outcome::Ok,
        _ => Outcome::Failed,
    }
}

impl Drop for Meter {
    fn drop(&mut self) {
        let now = Instant::now();
        let notes = std::mem::take(&mut lock(&self.capture).notes);
        if notes.no_inference {
            return;
        }
        let outcome = match (self.status, self.outcome) {
            _ if notes.rejected => Outcome::Rejected,
            (None, _) => Outcome::Cancelled,
            (Some(status), Some(outcome)) if status.is_success() => outcome,
            (Some(status), _) => outcome_of(status),
        };
        // The nearest to the engine knows best.
        let (tokens, generation) = self.provider.or(notes.engine).unwrap_or(self.reply);
        let generates_nothing = matches!(
            self.route.as_str(),
            "/api/embed" | "/api/embeddings" | "/v1/embeddings" | "/v1/rerank"
        );
        let tokens = tokens.or_else(|| notes.prompt.map(|n| Tokens::new(n, 0, 0, 0)));
        let ok = outcome == Outcome::Ok;
        let first = notes.first_token.get().copied();
        let output = tokens.map_or(0, |t| t.output);
        // A reply sent whole says when it began only through the engine's
        // own timing.
        let first_token = match (first, generation) {
            (Some(first), _) => Some(first - self.started),
            (None, Some(spent)) if ok => (now - self.started).checked_sub(spent),
            _ => None,
        };
        let per_token = match (generation, first) {
            _ if !ok || output < 2 => None,
            (Some(spent), _) => Some(spent.div_f64(output as f64)),
            // Between two replies the engine was not generating.
            (None, Some(_)) if notes.replies > 1 => None,
            (None, Some(first)) => Some((now - first).div_f64((output - 1) as f64)),
            (None, None) => None,
        };
        let (model, route, known) = notes
            .model
            .unwrap_or_else(|| (metrics::OTHER.to_string(), Route::None, true));
        metrics::record(Finished {
            // A peer that answered has the model.
            known: known || (route == Route::Peer && self.status.is_some_and(|s| s.is_success())),
            model,
            route,
            outcome,
            tokens,
            without_usage: (tokens.is_none() || notes.uncounted) && (ok || first.is_some()),
            first_token: first_token.filter(|_| !generates_nothing),
            per_token: per_token.filter(|_| !generates_nothing),
        });
    }
}
