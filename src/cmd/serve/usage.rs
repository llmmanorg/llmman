//! [`record_usage`] reads token usage off each generation reply on its
//! way to the client and appends it to `crate::usage`'s ledger. A provider's
//! reply bound for a client of another dialect is read before it is
//! translated ([`read_reply`]), since a translation drops what the client's
//! dialect has no field for. The reply cannot say where the request went (a
//! provider's names its own model id, a hybrid pair's neither half), so
//! `ensure_model` reports that via [`note_target`] through a task-local
//! scoped around the handler.
//!
//! The same reading of the reply serves `/metrics`: see [`inference`].

use std::future::Future;
use std::sync::{Arc, Mutex};

use axum::body::{Body, Bytes, HttpBody as _};
use axum::extract::{MatchedPath, Request, State};
use axum::http::header::CONTENT_TYPE;
use axum::http::{HeaderMap, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use chrono::{Datelike, Timelike};
use futures::{StreamExt, TryStreamExt};
use serde_json::Value;

use crate::hybrid::Reply;
use crate::providers::Cost;
use crate::usage::{Decoder, Dialect, LedgerEntry, LedgerLine, Rate, Tokens};

use super::spend::Bill;
use super::{
    aggregation, inference, now_rfc3339, AppError, AppState, ChatBody, RemoteTarget, Target,
};

tokio::task_local! {
    static CAPTURE: Arc<Mutex<Capture>>;
}

#[derive(Default)]
pub(super) struct Capture {
    routed: Option<Routed>,
    /// Each reads one reply of the provider itself ([`read_reply`]): more
    /// than one where the model was asked again ([`Scope`]).
    upstream: Vec<Arc<Mutex<Decoder>>>,
    /// [`ask_for_stream_usage`] asked for a chunk the client did not.
    strip_usage_chunk: bool,
    /// The ledger is on and takes this route.
    logged: bool,
    /// An [`inference::Meter`] follows the request.
    pub(super) metered: bool,
    pub(super) notes: inference::Notes,
    /// What the request says of its reply, for a hybrid pair's estimate.
    reply: Reply,
    /// It arrived in peak hours ([`is_peak`]).
    peak: bool,
    hybrid: Option<Hybrid>,
    /// How many of `upstream` the bill counts already.
    settled: usize,
}

impl Capture {
    fn bill(&mut self) -> Option<&mut Bill> {
        self.hybrid.as_mut()?.bill.as_mut()
    }

    /// The model answered and is asked again, with `added_bytes` more: what
    /// that answer cost stays owed whatever becomes of the next.
    fn again(&mut self, added_bytes: u64) {
        let catalog = self.routed.as_ref().and_then(|r| r.cost.as_ref());
        let last = self.upstream.get(self.settled..).and_then(<[_]>::last);
        let bill = self.hybrid.as_mut().and_then(|h| h.bill.as_mut());
        if let (Some(reply), Some(bill)) = (last, bill) {
            let mut reply = lock(reply);
            reply.finish();
            settle(bill, &reply, catalog, self.peak, End::Whole);
            bill.again(added_bytes);
        }
        self.settled = self.upstream.len();
    }
}

/// How a reply ended.
#[derive(Clone, Copy, PartialEq)]
enum End {
    /// In full, so usage it has not reported never comes.
    Whole,
    /// Early: what was relayed says how much of it there was.
    CutShort,
    /// In an error, after llmman read it for itself: nothing says how much.
    Lost,
}

/// Counts `reply` against the daily cap at its price. Zero tokens are no
/// usage, as no prompt is empty, unless the provider says it charged for
/// them, which has no rate.
fn settle(bill: &mut Bill, reply: &Decoder, catalog: Option<&Cost>, peak: bool, end: End) {
    let (rate, cost) = reply.price(catalog, peak);
    let charged = cost.is_some() && rate.is_none();
    let reported = reply
        .tokens()
        .filter(|t| charged || t.input > 0 || t.output > 0);
    match reported.and(cost) {
        Some(cost) if !reply.awaits_output() => bill.cost(crate::usage::nano_usd(cost)),
        _ if end == End::Lost => bill.unreported(),
        Some(_) => bill.cut_short(reported.zip(rate)),
        None if end == End::CutShort || reply.failed() => bill.cut_short(None),
        None => bill.unreported(),
    }
}

/// A request a hybrid pair sent to its hosted half.
struct Hybrid {
    reason: &'static str,
    /// Held against the daily cap, if there is one.
    bill: Option<Bill>,
}

struct Routed {
    model: String,
    provider: Option<String>,
    /// [`Target::counts_as`].
    counts_as: Option<String>,
    cost: Option<Cost>,
}

pub(super) fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// Runs `f` on what is known of the current request, if anything reads it.
pub(super) fn with_capture(f: impl FnOnce(&mut Capture)) {
    with_capture_handle(|capture| f(&mut lock(capture)));
}

/// [`with_capture`], for what outlives the handler.
pub(super) fn with_capture_handle(f: impl FnOnce(&Arc<Mutex<Capture>>)) {
    let _ = CAPTURE.try_with(f);
}

/// Records that the current request went to `target` as `model`; the
/// last call wins. A no-op outside [`record_usage`].
pub(super) fn note_target(model: &str, target: &Target) {
    with_capture(|capture| {
        let (provider, cost) = match target {
            Target::Remote(remote) => (Some(remote.provider.clone()), remote.cost.clone()),
            Target::Local(_) | Target::Peer(_) => (None, None),
        };
        capture.routed = Some(Routed {
            model: model.to_string(),
            provider,
            counts_as: target.counts_as().map(str::to_string),
            cost,
        });
        capture.upstream.clear();
        capture.notes.target(model, target);
    });
}

/// The current request, for model calls made after its handler returned.
pub(super) struct Scope(Option<Arc<Mutex<Capture>>>);

impl Scope {
    pub(super) fn current() -> Self {
        Self(CAPTURE.try_with(Arc::clone).ok())
    }

    /// Runs `call`, which asks the model again with `added_bytes` more.
    pub(super) async fn again<F: Future>(&self, added_bytes: u64, call: F) -> F::Output {
        match &self.0 {
            Some(capture) => {
                lock(capture).again(added_bytes);
                CAPTURE.scope(capture.clone(), call).await
            }
            None => call.await,
        }
    }
}

/// `body`, the reply of `remote` in `dialect` with its `headers`, read for
/// the ledger as it is relayed, in place of the translation the client gets.
pub(super) fn read_reply(
    remote: &RemoteTarget,
    dialect: Dialect,
    headers: &HeaderMap,
    body: ChatBody,
) -> ChatBody {
    let reply = Decoder::new(dialect, content_type(headers), false)
        .provider(&remote.provider)
        .counts_as(&remote.counts_as);
    let reply = Arc::new(Mutex::new(reply));
    let noted = CAPTURE.try_with(|capture| lock(capture).upstream.push(reply.clone()));
    if noted.is_err() {
        return body;
    }
    body.inspect_ok(move |chunk| lock(&reply).observe(chunk))
        .boxed()
}

pub(super) fn content_type(headers: &HeaderMap) -> Option<&str> {
    headers.get(CONTENT_TYPE).and_then(|v| v.to_str().ok())
}

/// Records what the current request says of its reply.
pub(super) fn note_reply(reply: Reply) {
    with_capture(|capture| capture.reply = reply);
}

/// What [`note_reply`] recorded, and whether the request arrived in peak
/// hours; `None` if the current request's usage is not being recorded.
pub(super) fn noted_reply() -> Option<(Reply, bool)> {
    let mut noted = None;
    with_capture(|capture| {
        noted = capture.logged.then_some((capture.reply, capture.peak));
    });
    noted
}

/// Records that a hybrid pair sent the current request to its hosted half
/// for `reason`. A no-op outside [`record_usage`].
pub(super) fn note_hybrid(reason: &'static str, bill: Option<Bill>) {
    with_capture(|capture| capture.hybrid = Some(Hybrid { reason, bill }));
}

fn with_bill(f: impl FnOnce(&mut Bill)) {
    with_capture(|capture| {
        if let Some(bill) = capture.bill() {
            f(bill);
        }
    });
}

/// Records that the current request is being sent to a provider.
pub(super) fn note_sent() {
    with_bill(Bill::sent);
}

/// Records how the provider answered what [`note_sent`] announced. A failure
/// past connecting may have cost something, so it is not a refusal.
pub(super) fn note_answer(answer: &anyhow::Result<reqwest::Response>) {
    with_bill(|bill| match answer {
        Ok(resp) if resp.status().is_success() => bill.answered(),
        Ok(_) => bill.refused(),
        Err(e) => {
            let sent = e
                .downcast_ref::<reqwest::Error>()
                .is_some_and(|e| !e.is_connect() && !e.is_builder());
            if !sent {
                bill.refused();
            }
        }
    });
}

/// Sets `stream_options.include_usage` on a streamed OpenAI request so
/// the ledger has usage to read; if the client had not, the chunk is
/// stripped from its stream again. A no-op unless the ledger is on.
pub(super) fn ask_for_stream_usage(req: &mut Value) {
    with_capture(|capture| {
        let asked = req
            .pointer("/stream_options/include_usage")
            .and_then(Value::as_bool);
        let streams = req.get("stream").and_then(Value::as_bool) == Some(true);
        if !capture.logged || !streams || asked == Some(true) {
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
            capture.strip_usage_chunk = true;
        }
    });
}

/// Appends each routed generation reply's usage to the ledger; a failed
/// one's too if a model had answered part of it. A local reply to a
/// peer's hop ([`aggregation::HOP`]) is the forwarding daemon's to record;
/// the header is the client's to set, so a provider-routed one is recorded
/// regardless. With `metered`, every inference request is also followed by
/// an [`inference::Meter`].
pub(super) async fn record_usage(
    State((state, metered)): State<(AppState, bool)>,
    req: Request,
    next: Next,
) -> Response {
    let route = req
        .extensions()
        .get::<MatchedPath>()
        .map(|p| p.as_str().to_string());
    let Some(route) = route.filter(|_| req.method() == axum::http::Method::POST) else {
        return next.run(req).await;
    };
    // Gemini's countTokens shares a route with generation and reports no usage.
    let dialect = Dialect::of_route(&route).filter(|_| !req.uri().path().ends_with(":countTokens"));
    let log = state.0.usage_log.clone().filter(|_| dialect.is_some());
    let time = now_rfc3339();
    let capture = Arc::new(Mutex::new(Capture {
        logged: log.is_some(),
        peak: is_peak(&time),
        ..Default::default()
    }));
    let mut meter = metered
        .then(|| inference::Meter::new(&route, req.uri().path(), &capture))
        .flatten();
    let dialect = meter.as_ref().map(inference::Meter::dialect).or(dialect);
    let Some(dialect) = dialect.filter(|_| log.is_some() || meter.is_some()) else {
        return next.run(req).await;
    };
    let hopped = req.headers().contains_key(aggregation::HOP);
    let client = req
        .headers()
        .get(axum::http::header::USER_AGENT)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let id = req
        .extensions()
        .get::<crate::promptlog::PromptId>()
        .map(|id| id.0.clone());

    let response = CAPTURE.scope(capture.clone(), next.run(req)).await;
    let status = response.status();
    let success = status.is_success();
    let content_type = content_type(response.headers());
    if let Some(meter) = &mut meter {
        meter.answered(status, crate::usage::is_stream(content_type));
    }
    let (answered, provider, counts_as, strip_usage_chunk) = {
        let capture = lock(&capture);
        let routed = capture.routed.as_ref();
        let answered = success || !capture.upstream.is_empty();
        let provider = routed.map(|r| r.provider.clone());
        let counts_as = routed.and_then(|r| r.counts_as.clone());
        (answered, provider, counts_as, capture.strip_usage_chunk)
    };
    let recorded = |p: &Option<String>| !(hopped && p.is_none());
    let log = log.filter(|_| provider.as_ref().is_some_and(recorded));
    // An error's body says nothing its status did not.
    if !answered || (log.is_none() && meter.is_none()) {
        return response;
    }
    let mut decoder = Decoder::new(dialect, content_type, strip_usage_chunk);
    if let Some(provider) = provider.flatten() {
        decoder = decoder.provider(&provider);
    }
    if let Some(counts_as) = counts_as {
        decoder = decoder.counts_as(&counts_as);
    }
    let mut pending = Pending {
        log,
        id,
        time,
        route,
        client,
        decoder,
        capture,
        end: if success { End::CutShort } else { End::Lost },
        meter,
    };
    pending.relayed(0);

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
                let out = pending.feed(bytes);
                let rest = pending.decoder.finish();
                pending.ended(true);
                let body = if rest.is_empty() {
                    Body::from(out)
                } else {
                    Body::from([&out[..], &rest[..]].concat())
                };
                Response::from_parts(parts, body)
            }
            Err(e) => {
                pending.ended(false);
                AppError::status(StatusCode::BAD_GATEWAY, format!("reading the reply: {e}"))
                    .into_response()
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
                Some(Ok(chunk)) => {
                    if let Some(meter) = &mut pending.meter {
                        meter.observe(&chunk);
                    }
                    Ok(pending.feed(chunk))
                }
                Some(Err(e)) => {
                    pending.ended(false);
                    Err(e)
                }
                None => {
                    pending.ended(true);
                    Ok(pending.decoder.finish())
                }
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
    /// `None` where only the metrics want the reply read.
    log: Option<std::path::PathBuf>,
    id: Option<String>,
    time: String,
    route: String,
    client: Option<String>,
    decoder: Decoder,
    /// Its `upstream` is read instead, where the client gets a translation.
    capture: Arc<Mutex<Capture>>,
    end: End,
    meter: Option<inference::Meter>,
}

impl Pending {
    /// Reads a chunk of the reply; returns what to send on in its place.
    fn feed(&mut self, chunk: Bytes) -> Bytes {
        self.relayed(chunk.len());
        self.decoder.feed(chunk)
    }

    fn relayed(&self, bytes: usize) {
        if self.log.is_none() {
            return;
        }
        if let Some(bill) = lock(&self.capture).bill() {
            bill.relayed(bytes);
        }
    }

    /// The body is over, whole or cut off by an error.
    fn ended(&mut self, whole: bool) {
        if whole && self.end == End::CutShort {
            self.end = End::Whole;
        }
        if let Some(meter) = &mut self.meter {
            meter.body_ended(whole);
        }
    }
}

/// What the replies behind one entry add up to.
#[derive(Default)]
struct Total {
    tokens: Option<Tokens>,
    rate: Option<Rate>,
    cost: Option<f64>,
    overflowed: bool,
}

impl Total {
    /// Adds a reply at its own price: the tier goes by the prompt of one
    /// call. The rate stays while it explains the whole cost.
    fn add(&mut self, reply: &mut Decoder, catalog: Option<&Cost>, peak: bool) {
        reply.finish();
        self.overflowed |= reply.overflowed();
        let Some(tokens) = reply.tokens() else {
            return;
        };
        let (rate, cost) = reply.price(catalog, peak);
        match &mut self.tokens {
            Some(sum) => {
                sum.add(&tokens);
                self.rate = self.rate.filter(|_| self.rate == rate);
                self.cost = self.cost.zip(cost).map(|(before, cost)| before + cost);
            }
            None => (self.tokens, self.rate, self.cost) = (Some(tokens), rate, cost),
        }
    }
}

impl Drop for Pending {
    fn drop(&mut self) {
        let capture = {
            let mut held = lock(&self.capture);
            // Those are the meter's, which drops after this.
            let notes = std::mem::take(&mut held.notes);
            let rest = Capture {
                notes,
                ..Default::default()
            };
            std::mem::replace(&mut *held, rest)
        };
        if let Some(meter) = &mut self.meter {
            self.decoder.finish();
            for reply in &capture.upstream {
                lock(reply).finish();
            }
            meter.judge(&self.decoder, &capture.upstream);
        }
        let (Some(log), Some(routed)) = (self.log.take(), capture.routed) else {
            return;
        };
        let (catalog, peak) = (routed.cost.as_ref(), capture.peak);
        let mut hybrid = capture.hybrid;
        let mut bill = hybrid.as_mut().and_then(|h| h.bill.as_mut());
        if self.end == End::Whole && self.decoder.failed() {
            // The translation also knows of a connection that broke.
            self.end = End::CutShort;
        }
        let mut total = Total::default();
        let mut add = |reply: &mut Decoder, settled: bool| {
            total.add(reply, catalog, peak);
            if let Some(bill) = bill.as_mut().filter(|_| !settled) {
                settle(bill, reply, catalog, peak, self.end);
            }
        };
        for (n, reply) in capture.upstream.iter().enumerate() {
            add(&mut lock(reply), n < capture.settled);
        }
        if capture.upstream.is_empty() {
            add(&mut self.decoder, false);
        }
        let Total {
            tokens,
            rate,
            cost,
            overflowed,
        } = total;
        if tokens.is_none() && !overflowed {
            return;
        }
        let id = self
            .id
            .take()
            .unwrap_or_else(|| crate::promptlog::new_id(&self.time, &self.route, b""));
        let entry = LedgerEntry {
            id,
            time: std::mem::take(&mut self.time),
            route: std::mem::take(&mut self.route),
            model: routed.model,
            provider: routed.provider,
            client: self.client.take(),
            tokens,
            rate,
            cost,
        };
        let line = LedgerLine {
            entry,
            overflowed,
            hybrid: hybrid.map(|h| h.reason.to_string()),
        };
        crate::promptlog::append_later("usage ledger", &log, &line);
    }
}

/// Runs `f` as a handler of the request `capture` is of.
#[cfg(test)]
pub(super) async fn scoped<F: std::future::Future>(
    capture: Arc<Mutex<Capture>>,
    f: F,
) -> F::Output {
    CAPTURE.scope(capture, f).await
}

#[cfg(test)]
mod tests {
    use super::super::spend::Spend;
    use super::*;

    /// On one fixed day, so no test can straddle midnight.
    fn spend() -> Arc<Spend> {
        let today = || chrono::NaiveDate::from_ymd_opt(2026, 3, 10).unwrap();
        Spend::load_with(1, std::path::Path::new("no-such-ledger"), today).unwrap()
    }

    /// A dollar a thousand tokens, and at most a thousand of them out.
    fn bill(spend: &Arc<Spend>) -> Bill {
        let mut model = crate::providers::Model::new("m");
        model.cost = Some(Cost::flat(1000.0, 1000.0));
        model.max_output = Some(1000);
        let estimate = crate::hybrid::Estimate::of(&model, Some(400), Reply::default()).unwrap();
        Bill::new(spend.reserve(estimate.most()), estimate)
    }

    /// A request for a provider's model at `cost`.
    fn capture(
        cost: Option<Cost>,
        bill: Option<Bill>,
        upstream: Option<Decoder>,
    ) -> Arc<Mutex<Capture>> {
        let reason = "size";
        Arc::new(Mutex::new(Capture {
            routed: Some(Routed {
                model: "m".into(),
                provider: Some("p".into()),
                counts_as: None,
                cost,
            }),
            upstream: upstream
                .into_iter()
                .map(|reply| Arc::new(Mutex::new(reply)))
                .collect(),
            hybrid: bill.map(|bill| Hybrid {
                reason,
                bill: Some(bill),
            }),
            ..Default::default()
        }))
    }

    const MILLI: u64 = 1_000_000;

    #[tokio::test]
    async fn only_a_request_that_may_have_been_accepted_owes_its_prompt() {
        let reply = |status: u16| {
            let reply = axum::http::Response::builder().status(status).body("");
            Ok(reqwest::Response::from(reply.unwrap()))
        };
        let unsendable = reqwest::Client::new().get("no url").send().await;
        for (answer, owed) in [
            (None, 100),
            (Some(reply(200)), 1100),
            (Some(reply(429)), 0),
            (Some(unsendable.map_err(Into::into)), 0),
            (Some(Err(anyhow::anyhow!("signing failed"))), 0),
        ] {
            let spend = spend();
            let capture = Arc::new(Mutex::new(Capture::default()));
            CAPTURE.sync_scope(capture, || {
                note_hybrid("size", Some(bill(&spend)));
                note_sent();
                if let Some(answer) = &answer {
                    note_answer(answer);
                }
            });
            assert_eq!(spend.spent(), owed * MILLI, "{answer:?}");
        }
    }

    /// A Messages stream opens with the prompt's real count and a
    /// placeholder for the output, which the ledger takes as it is.
    #[test]
    fn a_messages_stream_cut_short_counts_more_than_its_placeholder() {
        let dir = tempfile::tempdir().unwrap();
        let log = dir.path().join(crate::usage::FILE);
        let start = "data: {\"type\":\"message_start\",\"message\":{\"usage\":\
                     {\"input_tokens\":50,\"output_tokens\":1}}}\n\n";
        let end = "data: {\"type\":\"message_delta\",\"usage\":{\"output_tokens\":3}}\n\n";
        // Translated from a stream that reports no usage.
        let no_start = start.replace("50", "0").replace(":1}", ":0}");
        let no_usage = format!("{no_start}{}", end.replace('3', "0"));
        // At twice the ordinary rate.
        let fast = start.replace(":1}", ":1,\"speed\":\"fast\"}");
        let relayed = |body: &str| body.len().div_ceil(4) as u64;
        for (body, whole, owed) in [
            (start.to_string(), false, 50 + relayed(start)),
            (format!("{start}{end}"), false, 53),
            (no_start.clone(), false, 100 + relayed(&no_start)),
            (no_usage.clone(), false, 100 + relayed(&no_usage)),
            (no_usage, true, 1100),
            (fast.clone(), false, 2 * (50 + relayed(&fast))),
            (format!("{fast}{end}"), true, 2 * 53),
        ] {
            let spend = spend();
            let mut bill = bill(&spend);
            bill.sent();
            bill.answered();
            let mut pending = Pending {
                log: Some(log.clone()),
                id: Some("a".repeat(40)),
                time: "2026-09-10T14:02:11Z".into(),
                route: "/v1/messages".into(),
                client: None,
                decoder: Decoder::stream(Dialect::Anthropic),
                capture: capture(
                    Some(Cost {
                        modes: vec![("fast".into(), 2.0)],
                        ..Cost::flat(1000.0, 1000.0)
                    }),
                    Some(bill),
                    None,
                ),
                end: if whole { End::Whole } else { End::CutShort },
                meter: None,
            };
            pending.feed(Bytes::from(body));
            drop(pending);
            assert_eq!(spend.spent(), owed * MILLI);
        }
        let lines: Vec<LedgerLine> = crate::promptlog::read_lines(&log).unwrap();
        let output = |l: &LedgerLine| l.entry.tokens.unwrap().output;
        assert_eq!(
            lines.iter().map(output).collect::<Vec<_>>(),
            [1, 3, 0, 0, 0, 1, 3]
        );
    }

    /// Whatever the tokens would cost, and even where there are none or no
    /// price is known.
    #[test]
    fn a_charge_the_provider_reports_is_what_counts() {
        let dir = tempfile::tempdir().unwrap();
        let log = dir.path().join(crate::usage::FILE);
        for (priced, usage, owed) in [
            (true, r#""prompt_tokens":9,"completion_tokens":9"#, 18),
            (false, r#""prompt_tokens":9,"completion_tokens":9"#, 0),
            (
                false,
                r#""prompt_tokens":9,"completion_tokens":9,"cost_in_usd_ticks":5000000000"#,
                500,
            ),
            (
                true,
                r#""prompt_tokens":9,"completion_tokens":9,"cost_in_usd_ticks":5000000000"#,
                500,
            ),
            (
                true,
                r#""prompt_tokens":0,"completion_tokens":0,"cost_in_usd_ticks":5000000000"#,
                500,
            ),
            (true, r#""prompt_tokens":0,"completion_tokens":0"#, 1100),
        ] {
            let spend = spend();
            let mut bill = if priced {
                bill(&spend)
            } else {
                Bill::new(spend.reserve(0), crate::hybrid::Estimate::unpriced())
            };
            bill.sent();
            bill.answered();
            let mut upstream = Decoder::document(Dialect::OpenAi).provider("xai");
            upstream.observe(format!(r#"{{"choices":[],"usage":{{{usage}}}}}"#).as_bytes());
            drop(Pending {
                log: Some(log.clone()),
                id: Some("a".repeat(40)),
                time: "2026-09-10T14:02:11Z".into(),
                route: "/v1/messages".into(),
                client: None,
                decoder: Decoder::document(Dialect::Anthropic),
                capture: capture(
                    priced.then(|| Cost::flat(1000.0, 1000.0)),
                    Some(bill),
                    Some(upstream),
                ),
                end: End::Whole,
                meter: None,
            });
            assert_eq!(spend.spent(), owed * MILLI, "{usage}");
        }
    }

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
                log: Some(log.clone()),
                id: Some("a".repeat(40)),
                time: "2026-09-10T14:02:11Z".into(),
                route: "/v1/chat/completions".into(),
                client: None,
                decoder: Decoder::stream(Dialect::OpenAi).line_limit(usage.len()),
                capture: capture(Some(Cost::flat(1.0, 2.0)), None, None),
                end: End::Whole,
                meter: None,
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
