//! [`record_usage`] reads token usage off each generation reply on its
//! way to the client and appends it to `crate::usage`'s ledger. A provider's
//! reply bound for a client of another dialect is read before it is
//! translated ([`read_reply`]), since a translation drops what the client's
//! dialect has no field for. The reply cannot say where the request went (a
//! provider's names its own model id, a hybrid pair's neither half), so
//! `ensure_model` reports that via [`note_target`] through a task-local
//! scoped around the handler.

use std::sync::{Arc, Mutex};

use axum::body::{Body, HttpBody as _};
use axum::extract::{MatchedPath, Request, State};
use axum::http::header::CONTENT_TYPE;
use axum::http::{HeaderMap, StatusCode};
use axum::middleware::Next;
use axum::response::Response;
use chrono::{Datelike, Timelike};
use futures::{StreamExt, TryStreamExt};
use serde_json::Value;

use crate::providers::Cost;
use crate::usage::{Decoder, Dialect, LedgerEntry, LedgerLine};

use super::{aggregation, now_rfc3339, AppState, ChatBody, Target};

tokio::task_local! {
    static CAPTURE: Arc<Mutex<Capture>>;
}

#[derive(Default)]
struct Capture {
    routed: Option<Routed>,
    /// Reads the provider's own reply ([`read_reply`]).
    upstream: Option<Arc<Mutex<Decoder>>>,
    /// [`ask_for_stream_usage`] asked for a chunk the client did not.
    strip_usage_chunk: bool,
}

struct Routed {
    model: String,
    provider: Option<String>,
    cost: Option<Cost>,
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// Records that the current request went to `target` as `model`; the
/// last call wins. A no-op outside [`record_usage`].
pub(super) fn note_target(model: &str, target: &Target) {
    let _ = CAPTURE.try_with(|capture| {
        let (provider, cost) = match target {
            Target::Remote(remote) => (Some(remote.provider.clone()), remote.cost.clone()),
            Target::Local(_) | Target::Peer(_) => (None, None),
        };
        let mut capture = lock(capture);
        capture.routed = Some(Routed {
            model: model.to_string(),
            provider,
            cost,
        });
        capture.upstream = None;
    });
}

/// `body`, the reply of `provider` in `dialect` with its `headers`, read for
/// the ledger as it is relayed, in place of the translation the client gets.
pub(super) fn read_reply(
    provider: &str,
    dialect: Dialect,
    headers: &HeaderMap,
    body: ChatBody,
) -> ChatBody {
    let reply = Decoder::new(dialect, content_type(headers), false).provider(provider);
    let reply = Arc::new(Mutex::new(reply));
    let noted = CAPTURE.try_with(|capture| lock(capture).upstream = Some(reply.clone()));
    if noted.is_err() {
        return body;
    }
    body.inspect_ok(move |chunk| lock(&reply).observe(chunk))
        .boxed()
}

fn content_type(headers: &HeaderMap) -> Option<&str> {
    headers.get(CONTENT_TYPE).and_then(|v| v.to_str().ok())
}

/// Sets `stream_options.include_usage` on a streamed OpenAI request so
/// the ledger has usage to read; if the client had not, the chunk is
/// stripped from its stream again. A no-op outside [`record_usage`].
pub(super) fn ask_for_stream_usage(req: &mut Value) {
    let _ = CAPTURE.try_with(|capture| {
        let asked = req
            .pointer("/stream_options/include_usage")
            .and_then(Value::as_bool);
        if req.get("stream").and_then(Value::as_bool) != Some(true) || asked == Some(true) {
            return;
        }
        let Some(o) = req.as_object_mut() else {
            return;
        };
        let options = o
            .entry("stream_options")
            .or_insert_with(|| serde_json::json!({}));
        if options.is_null() {
            *options = serde_json::json!({});
        }
        if let Some(options) = options.as_object_mut() {
            options.insert("include_usage".to_string(), Value::Bool(true));
            lock(capture).strip_usage_chunk = true;
        }
    });
}

/// Appends each successful, routed generation reply's usage to the
/// ledger. A local reply to a peer's hop ([`aggregation::HOP`]) is the
/// forwarding daemon's to record; the header is the client's to set, so
/// a provider-routed one is recorded regardless.
pub(super) async fn record_usage(
    State(state): State<AppState>,
    req: Request,
    next: Next,
) -> Response {
    let Some(log) = state.0.usage_log.clone() else {
        return next.run(req).await;
    };
    let route = req
        .extensions()
        .get::<MatchedPath>()
        .map(|p| p.as_str().to_string());
    let dialect = route.as_deref().and_then(Dialect::of_route);
    let (Some(route), Some(dialect)) = (route, dialect) else {
        return next.run(req).await;
    };
    if req.method() != axum::http::Method::POST {
        return next.run(req).await;
    }
    let hopped = req.headers().contains_key(aggregation::HOP);
    let time = now_rfc3339();
    let client = req
        .headers()
        .get(axum::http::header::USER_AGENT)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let id = req
        .extensions()
        .get::<crate::promptlog::PromptId>()
        .map(|id| id.0.clone());

    let capture = Arc::new(Mutex::new(Capture::default()));
    let response = CAPTURE.scope(capture.clone(), next.run(req)).await;
    let Capture {
        routed,
        upstream,
        strip_usage_chunk,
    } = std::mem::take(&mut *lock(&capture));
    let routed =
        routed.filter(|r| response.status().is_success() && !(hopped && r.provider.is_none()));
    let Some(routed) = routed else {
        return response;
    };
    let mut decoder = Decoder::new(dialect, content_type(response.headers()), strip_usage_chunk);
    if let Some(provider) = &routed.provider {
        decoder = decoder.provider(provider);
    }
    let mut pending = Pending {
        log,
        id,
        time,
        route,
        client,
        routed,
        decoder,
        upstream,
    };

    let (mut parts, body) = response.into_parts();
    if strip_usage_chunk {
        // A relayed `Content-Length` counts the chunk.
        parts.headers.remove(axum::http::header::CONTENT_LENGTH);
    }
    let limit = crate::usage::BODY_LIMIT as u64;
    if body.size_hint().exact().is_some_and(|len| len <= limit) {
        // Already in memory (see `track_metrics`): read it whole, keeping
        // the reply's `Content-Length`. Anything larger streams below.
        return match axum::body::to_bytes(body, usize::MAX).await {
            Ok(bytes) => {
                let out = pending.decoder.feed(bytes);
                let rest = pending.decoder.finish();
                let body = if rest.is_empty() {
                    Body::from(out)
                } else {
                    Body::from([&out[..], &rest[..]].concat())
                };
                Response::from_parts(parts, body)
            }
            Err(e) => {
                parts.status = StatusCode::BAD_GATEWAY;
                parts.headers.remove(axum::http::header::CONTENT_LENGTH);
                Response::from_parts(parts, Body::from(format!("reading the reply: {e}")))
            }
        };
    }

    // `pending` records when the stream drops: at its end, or early when
    // the client disconnects.
    let stream = body
        .into_data_stream()
        .map(Some)
        .chain(futures::stream::once(async { None }))
        .filter_map(move |item| {
            let out = match item {
                Some(Ok(chunk)) => Ok(pending.decoder.feed(chunk)),
                Some(Err(e)) => Err(e),
                None => Ok(pending.decoder.finish()),
            };
            futures::future::ready(match out {
                Ok(bytes) if bytes.is_empty() => None,
                out => Some(out),
            })
        });
    Response::from_parts(parts, Body::from_stream(stream))
}

/// Whether `time` (RFC 3339) is in DeepSeek's peak hours: 01:00 to 04:00 and
/// 06:00 to 10:00 UTC, Monday to Friday. Chinese public holidays are off-peak
/// but announced year by year, so they count as peak here.
pub(super) fn is_peak(time: &str) -> bool {
    chrono::DateTime::parse_from_rfc3339(time).is_ok_and(|time| {
        let time = time.to_utc();
        time.weekday().number_from_monday() <= 5 && matches!(time.hour(), 1..=3 | 6..=9)
    })
}

/// One request's ledger entry, written when dropped.
struct Pending {
    log: std::path::PathBuf,
    id: Option<String>,
    time: String,
    route: String,
    client: Option<String>,
    routed: Routed,
    decoder: Decoder,
    /// Reads the provider's own reply, where the client gets a translation.
    upstream: Option<Arc<Mutex<Decoder>>>,
}

impl Drop for Pending {
    fn drop(&mut self) {
        if let Some(upstream) = self.upstream.take() {
            std::mem::swap(&mut self.decoder, &mut lock(&upstream));
        }
        self.decoder.finish();
        let tokens = self.decoder.tokens();
        let overflowed = self.decoder.overflowed();
        if tokens.is_none() && !overflowed {
            return;
        }
        let id = self
            .id
            .take()
            .unwrap_or_else(|| crate::promptlog::new_id(&self.time, &self.route, b""));
        let peak = is_peak(&self.time);
        let (rate, cost) = self.decoder.price(self.routed.cost.as_ref(), peak);
        let entry = LedgerEntry {
            id,
            time: std::mem::take(&mut self.time),
            route: std::mem::take(&mut self.route),
            model: std::mem::take(&mut self.routed.model),
            provider: self.routed.provider.take(),
            client: self.client.take(),
            tokens,
            rate,
            cost,
        };
        let line = LedgerLine { entry, overflowed };
        if let Err(e) = line.append(&self.log) {
            eprintln!("[llmman] warning: usage ledger {}: {e}", self.log.display());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peak_hours_are_weekday_mornings_in_utc() {
        for (time, peak) in [
            ("2026-12-28T00:59:59Z", false),
            ("2026-12-28T01:00:00Z", true),
            ("2026-12-28T03:59:59Z", true),
            ("2026-12-28T04:00:00Z", false),
            ("2026-12-28T06:00:00Z", true),
            ("2026-12-28T09:59:59Z", true),
            ("2026-12-28T10:00:00Z", false),
            ("2026-12-28T09:30:00+08:00", true),
            ("2026-12-25T02:00:00Z", true),
            ("2026-12-26T02:00:00Z", false),
            ("2026-12-27T07:00:00Z", false),
            ("not a time", false),
        ] {
            assert_eq!(is_peak(time), peak, "{time}");
        }
    }

    #[test]
    fn the_ledger_marks_skipped_lines_even_if_the_only_report_was_skipped() {
        let dir = tempfile::tempdir().unwrap();
        let log = dir.path().join(crate::usage::FILE);
        let usage = r#"data: {"usage":{"prompt_tokens":7,"completion_tokens":2}}"#;
        let record = |body: &str| {
            let mut pending = Pending {
                log: log.clone(),
                id: Some("a".repeat(40)),
                time: "2026-09-10T14:02:11Z".into(),
                route: "/v1/chat/completions".into(),
                client: None,
                routed: Routed {
                    model: "m".into(),
                    provider: Some("p".into()),
                    cost: Some(Cost::flat(1.0, 2.0)),
                },
                decoder: Decoder::stream(Dialect::OpenAi).line_limit(usage.len()),
                upstream: None,
            };
            pending.decoder.observe(body.as_bytes());
        };
        record("data: [DONE]\n");
        record(usage);
        record(&format!("{usage} \n{usage}"));
        record(&format!("{usage} "));
        let lines: Vec<Value> = crate::promptlog::read_lines(&log).unwrap();
        assert_eq!(lines.len(), 3);
        assert!(lines[0].get("overflowed").is_none());
        assert_eq!(lines[1]["overflowed"], true);
        assert_eq!(lines[0]["tokens"]["output"], 2);
        assert!(lines[0]["cost"].as_f64().unwrap() > 0.0);
        assert_eq!(lines[1]["tokens"], lines[0]["tokens"]);
        assert_eq!(lines[1]["cost"], lines[0]["cost"]);
        assert_eq!(lines[2]["overflowed"], true);
        assert_eq!(lines[2].get("tokens"), Some(&Value::Null));
        assert!(lines[2].get("cost").is_none() && lines[2].get("rate").is_none());
        assert_eq!(crate::usage::read(&log).unwrap().len(), 2);
        let raw: Vec<LedgerLine> = crate::promptlog::read_lines(&log).unwrap();
        assert_eq!(serde_json::to_value(raw).unwrap(), Value::Array(lines));
    }
}
