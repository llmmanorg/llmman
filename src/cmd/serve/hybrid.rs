//! Hybrid pairs: which half of a `local+cloud` reference serves a
//! request, and the one retry when the local half turns it down.
//!
//! A request nobody pinned leaves this machine for its size, for the queue
//! in front of the local model ([`queue_rule`], opt-in) or on that retry,
//! and only while [`admit`] finds the day's spending under its cap.
//!
//! The half is chosen from an estimate of the request's size (see
//! [`crate::hybrid`] for the reference syntax and the routing rule
//! itself), so the choice can be wrong. A local backend's own context
//! refusal is exact and arrives before any output, which is what makes
//! [`with_hybrid_fallback`]'s second attempt on the hosted half
//! possible at all. What the rest of the daemon sees of a resolved pair
//! is [`resolve_hybrid_side`]'s own doc comment.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard};

use anyhow::Context;
use axum::body::{Body, Bytes};
use axum::http::{HeaderMap, StatusCode};
use axum::response::Response;
use futures::StreamExt;

use super::sched::ActivityGuard;
use super::spend::{Bill, Spend};
use super::{
    aggregation, context_overflow_message, ensure_model_for, load_identity, metrics,
    provider_catalog, running_key, usage, AppError, AppState, ContextOverflow, LoadOptions, Target,
    Task,
};
use crate::fmt::nano_dollars;
use crate::hybrid::{Backlog, Decision, Estimate, Reason, Reply, Side};
use crate::providers::Wire;

/// `[hybrid]` as the daemon applies it.
#[derive(Default)]
pub(super) struct Hybrid {
    /// Requests that may wait for a local model; `None`: no queue rule.
    pub(super) queue: Option<u32>,
    /// `None`: no cap.
    pub(super) spend: Option<Arc<Spend>>,
    /// See [`Waiting`]. Empty without a queue rule.
    waiting: Mutex<HashMap<String, u32>>,
}

impl Hybrid {
    /// The configured rules, with today's spend read from `usage_log`. A cap
    /// without a ledger is an error: a restart would forget what was spent.
    pub(super) fn from_config(usage_log: Option<&Path>) -> anyhow::Result<Self> {
        let policy = crate::config::hybrid().map_err(anyhow::Error::msg)?;
        if let Some(queue) = policy.queue {
            eprintln!(
                "[llmman] hybrid pairs go to their hosted half once {queue} are waiting for the \
                 local model"
            );
        }
        let spend = match policy.daily_nano_usd {
            None => None,
            Some(cap) => {
                let log = usage_log.context(
                    "a daily hybrid spending cap needs the usage ledger: unset LLMMAN_NOUSAGE",
                )?;
                let spend = Spend::load(cap, log)
                    .with_context(|| format!("read usage ledger {}", log.display()))?;
                eprintln!(
                    "[llmman] hybrid pairs may spend {} a day (local time), {} spent today",
                    nano_dollars(cap),
                    nano_dollars(spend.spent())
                );
                Some(spend)
            }
        };
        Ok(Self {
            queue: policy.queue,
            spend,
            waiting: Mutex::default(),
        })
    }

    fn waiting(&self) -> MutexGuard<'_, HashMap<String, u32>> {
        self.waiting.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// One request bound for a local model that has no claim on it yet: waiting
/// for its load, or about to be counted in `in_flight`. Keyed by
/// [`load_identity`], which a pull does not change.
pub(super) struct Waiting {
    state: AppState,
    key: String,
}

impl Waiting {
    /// Counts a request for the model `key`, if anything reads the count.
    pub(super) fn enter(state: &AppState, key: &str) -> Option<Self> {
        state.0.hybrid.queue?;
        *state.0.hybrid.waiting().entry(key.to_string()).or_default() += 1;
        Some(Self {
            state: state.clone(),
            key: key.to_string(),
        })
    }
}

impl Drop for Waiting {
    fn drop(&mut self) {
        let mut waiting = self.state.0.hybrid.waiting();
        if let Some(n) = waiting.get_mut(&self.key) {
            *n -= 1;
            if *n == 0 {
                waiting.remove(&self.key);
            }
        }
    }
}

/// Why a request that should have gone to the hosted half was kept here.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Hold {
    /// The day's spending, reservations included, has reached the cap.
    Cap { total: u64, cap: u64 },
    /// The hosted model has no known price, so a cap cannot be kept.
    NoPrice,
    /// The usage ledger does not cover this route, so neither can one.
    Unrecorded,
}

impl Hold {
    /// The `reason` of `llmman_hybrid_decisions_total`.
    fn as_str(&self) -> &'static str {
        match self {
            Self::Cap { .. } => "spending_cap",
            Self::NoPrice => "no_price",
            Self::Unrecorded => "unrecorded",
        }
    }
}

impl std::fmt::Display for Hold {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cap { total, cap } => write!(
                f,
                "{} of the {} daily cap is spent or reserved",
                nano_dollars(*total),
                nano_dollars(*cap)
            ),
            Self::NoPrice => write!(f, "no known price to hold against the daily cap"),
            Self::Unrecorded => write!(f, "this route's cost is not recorded for the daily cap"),
        }
    }
}

/// The half [`resolve_hybrid_side`] picked.
pub(super) struct Chosen {
    pub(super) model: String,
    /// Set when the queue rule let the request stay.
    pub(super) waiting: Option<Waiting>,
}

/// Picks which half of a hybrid pair serves this request and returns
/// that half's own ordinary reference (see [`crate::hybrid`]).
/// Substitution rather than a third [`Target`] variant, so the rest of
/// [`ensure_model`] and every proxy past it serve a pair unchanged.
/// The only I/O is [`running_key`]'s store read and, under a cap, the
/// provider catalog a hosted request needs anyway.
///
/// The queue rule is for generation: an embedding from another model would
/// not match the ones before it, and a preload (`stays`) is for the local one.
pub(super) async fn resolve_hybrid_side(
    state: &AppState,
    pair: &crate::hybrid::Pair<'_>,
    headers: Option<&HeaderMap>,
    opts: LoadOptions,
    task: Task,
) -> Result<Chosen, AppError> {
    let pin = request_pin(headers)?;
    let request_bytes = declared_length(headers);
    // Only when the size rule can decide: `route` ignores the budget
    // for a pinned request and for one that declared no length, and
    // resolving one reads the store and takes the manager lock.
    let budget = match (pin, request_bytes) {
        (None, Some(_)) => local_budget(state, pair.local).await,
        _ => None,
    };
    let mut decision = crate::hybrid::route(pin, request_bytes, budget);
    let mut waiting = None;
    let queue = state.0.hybrid.queue.filter(|_| !opts.stays);
    if let (Reason::LocalFirst, Some(limit), Task::Generate) = (decision.reason, queue, task) {
        match queue_rule(state, pair.local, headers, limit).await {
            Ok(counted) => waiting = counted,
            Err(reason) => {
                if !opts.completion || takes_completions(&pair.remote_ref()).await {
                    decision = Decision {
                        side: Side::Cloud,
                        reason,
                    }
                }
            }
        }
    }

    let mut why = match decision.reason {
        Reason::Pinned => format!("pinned by {}", crate::hybrid::ROUTE_HEADER),
        Reason::Overflow { bytes, budget } => format!(
            "{} request exceeds the {} this host serves locally",
            crate::fmt::human_size(bytes),
            crate::fmt::human_size(budget)
        ),
        Reason::Queue { waiting, limit } => {
            format!("{waiting} waiting for the local model, {limit} allowed")
        }
        Reason::Refused => "refused by the local model".to_string(),
        Reason::LocalFirst => "no reason to leave this machine".to_string(),
    };
    let mut label = decision.reason.as_str();
    if decision.side == Side::Cloud {
        let hosted = pair.remote_ref();
        if let Err(hold) = admit(state, &hosted, decision.reason, request_bytes).await {
            decision.side = Side::Local;
            why = format!("{why}; kept local: {hold}");
            label = hold.as_str();
        }
    }
    metrics::record_hybrid_decision(decision.side.as_str(), label);
    // The sides differ in cost and in where the data goes, so every
    // request says which way it went. `{:?}`, as the request logs do:
    // both names come straight from the request.
    eprintln!(
        "[llmman] hybrid {:?} + {:?} -> {} ({why})",
        pair.local,
        pair.remote_ref(),
        decision.side.as_str()
    );
    Ok(Chosen {
        model: pair.side_ref(decision.side),
        waiting,
    })
}

/// The request's `Content-Length`: all that is knowable of its size before
/// the body is parsed. A chunked request declares none.
fn declared_length(headers: Option<&HeaderMap>) -> Option<u64> {
    headers?
        .get(reqwest::header::CONTENT_LENGTH)?
        .to_str()
        .ok()?
        .trim()
        .parse()
        .ok()
}

/// Whether `hosted` is known to have a `/v1/completions`; see
/// [`super::refusal::wire_refusal`].
async fn takes_completions(hosted: &str) -> bool {
    let Some((provider, _)) = crate::providers::split_remote_ref(hosted) else {
        return false;
    };
    provider_catalog().await.is_ok_and(|catalog| {
        catalog
            .get(provider)
            .is_some_and(|p| p.wire != Wire::Anthropic)
    })
}

/// Applies the queue rule to a request for the local model `local`: why it
/// goes to the hosted half, or, as it stays, its place among those waiting.
/// Looked at and counted under one lock, so a burst cannot slip past.
async fn queue_rule(
    state: &AppState,
    local: &str,
    headers: Option<&HeaderMap>,
    limit: u32,
) -> Result<Option<Waiting>, Reason> {
    let key = running_key(state, local);
    let load_id = match state.0.mounted.find(local) {
        Some(m) => m.name.clone(),
        // An invalid reference is refused where it is loaded.
        None => load_identity(&state.0.store_path, local).unwrap_or_else(|_| local.to_string()),
    };
    let mut mgr = state.0.manager.lock().await;
    let waiting = state.0.hybrid.waiting().get(&load_id).copied().unwrap_or(0);
    let loaded = mgr.running.get_mut(&key);
    let backlog = match loaded.and_then(|m| m.process.is_alive().then_some(m)) {
        Some(m) => m.parallel_slots.map_or(Backlog::Unknown, |slots| {
            let active = m.in_flight.saturating_add(waiting);
            Backlog::Loaded { active, slots }
        }),
        // A peer may be about to serve it, and its queue is not known here.
        _ if headers.is_some_and(|h| aggregation::aggregates(state, h)) => Backlog::Unknown,
        _ => Backlog::Loading { waiting },
    };
    match crate::hybrid::queue_overflow(backlog, limit) {
        Some(reason) => Err(reason),
        None => Ok(Waiting::enter(state, &load_id)),
    }
}

/// Lets a request go to `hosted` for `reason`, marking it so in the usage
/// ledger and reserving its estimated cost under the cap; or says why not.
/// A pinned request always goes, counted where its cost is known.
async fn admit(
    state: &AppState,
    hosted: &str,
    reason: Reason,
    request_bytes: Option<u64>,
) -> Result<(), Hold> {
    let bill = match &state.0.hybrid.spend {
        Some(spend) => match reserve(spend, hosted, reason, request_bytes).await {
            Ok(bill) => Some(bill),
            // The provider may still say what it charged.
            Err(Hold::NoPrice) if reason == Reason::Pinned => {
                Some(Bill::new(spend.reserve(0), Estimate::unpriced()))
            }
            Err(_) if reason == Reason::Pinned => None,
            Err(hold) => return Err(hold),
        },
        None => None,
    };
    usage::note_hybrid(reason.as_str(), bill);
    Ok(())
}

async fn reserve(
    spend: &Arc<Spend>,
    hosted: &str,
    reason: Reason,
    request_bytes: Option<u64>,
) -> Result<Bill, Hold> {
    let Some((reply, peak)) = usage::noted_reply() else {
        return Err(Hold::Unrecorded);
    };
    let estimate = match crate::providers::split_remote_ref(hosted) {
        Some((provider, model)) => provider_catalog().await.ok().and_then(|catalog| {
            let estimate = Estimate::of(catalog.model(provider, model)?, request_bytes, reply)?;
            Some(if peak { estimate.at_peak() } else { estimate })
        }),
        None => None,
    };
    let Some(estimate) = estimate else {
        if spend.warn_once(hosted) {
            eprintln!(
                "[llmman] warning: no known price for {hosted:?}: with a daily spending cap set, \
                 hybrid pairs go there only when pinned, which counts only if the provider says \
                 what it charged"
            );
        }
        return Err(Hold::NoPrice);
    };
    let reservation = if reason == Reason::Pinned {
        spend.reserve(estimate.most())
    } else {
        let cap = spend.cap;
        spend
            .try_reserve(estimate.most())
            .map_err(|total| Hold::Cap { total, cap })?
    };
    Ok(Bill::new(reservation, estimate))
}

/// The largest request this pair's local half is routed with, in bytes.
///
/// Four bytes per token of the window its runner actually got — the
/// same window `llmman launch` reads back and declares to the
/// integration (see `local_context_window` in cmd::launch), so the two
/// figures agree. Order of precedence:
///
/// 1. An explicit `LLMMAN_HYBRID_LOCAL_BYTES`, the budget the user
///    stated rather than one llmman derived.
/// 2. The loaded half's own window.
/// 3. `hybrid_local_bytes`, the daemon-wide figure, while the half is
///    unloaded, dead, or reports no window (`Engine::Mlx`, a vLLM left
///    to its own length). Falling back, not disabling the rule: an
///    unknown window is not a boundless one.
async fn local_budget(state: &AppState, local: &str) -> Option<u64> {
    if state.0.hybrid_local_bytes_explicit {
        return state.0.hybrid_local_bytes;
    }
    let key = running_key(state, local);
    // A crashed runner stays in `running` until the next `check_running`
    // reaps it. Budget as if unloaded, so a large request still routes
    // local and reloads it, rather than being sent away by a window the
    // process took with it.
    let loaded = state
        .0
        .manager
        .lock()
        .await
        .running
        .get_mut(&key)
        .and_then(|m| m.process.is_alive().then_some(m.context_window))
        .flatten();
    loaded
        .and_then(crate::hybrid::budget_bytes_for_ctx)
        .or(state.0.hybrid_local_bytes)
}

/// The side a request pinned itself to, if any; a 400 when unreadable.
/// Raw bytes reach [`crate::hybrid::parse_pin`] so a non-UTF-8 value is
/// rejected rather than read as absent.
pub(super) fn request_pin(
    headers: Option<&HeaderMap>,
) -> Result<Option<crate::hybrid::Side>, AppError> {
    let mut values = headers
        .map(|h| h.get_all(crate::hybrid::ROUTE_HEADER).iter())
        .into_iter()
        .flatten();
    let value = values.next();
    // Two values is not a pin, whichever came first.
    if values.next().is_some() {
        return Err(AppError::status(
            StatusCode::BAD_REQUEST,
            format!("{} given more than once", crate::hybrid::ROUTE_HEADER),
        ));
    }
    crate::hybrid::parse_pin(value.map(|v| v.as_bytes()))
        .map_err(|e| AppError(e, StatusCode::BAD_REQUEST))
}

/// The hosted half a hybrid pair falls back to when its local half
/// refuses a request as too large: `None` for anything but a pair, and
/// for a pair pinned local, whose pin is never overridden.
fn hybrid_fallback(
    model_ref: &str,
    headers: Option<&HeaderMap>,
) -> Result<Option<String>, AppError> {
    let Some(pair) = crate::hybrid::split_ref(model_ref) else {
        return Ok(None);
    };
    Ok((request_pin(headers)? != Some(crate::hybrid::Side::Local)).then(|| pair.remote_ref()))
}

/// Serves a generating request through `send` against the target
/// [`ensure_model`] picks, retrying once on a hybrid pair's hosted half
/// when the local half refuses the request as over its context. The
/// byte budget is an estimate; the refusal is exact and arrives before
/// any output. Without the retry an agent sees the context error,
/// compacts its history and stays local.
///
/// The refusal is `post_chat`'s [`ContextOverflow`] or, for a raw
/// relay, the backend's own 400, read only when a fallback exists so a
/// plain local model's error passes through untouched.
///
/// `reply` is what the request says of its reply's length, for the estimate
/// held against the daily cap.
pub(super) async fn send_with_hybrid_fallback<F, Fut>(
    state: &AppState,
    model_ref: &str,
    headers: Option<&HeaderMap>,
    opts: LoadOptions,
    reply: Reply,
    send: F,
) -> Result<Response, AppError>
where
    F: Fn(String, Target, ActivityGuard) -> Fut,
    Fut: std::future::Future<Output = Result<Response, AppError>>,
{
    usage::note_reply(reply);
    // Only Ollama's empty chat and generate requests set `stays` here.
    // They preload a model without asking it to generate text.
    let task = if opts.stays {
        Task::Other
    } else {
        Task::Generate
    };
    let resolve = |m: String| async move { ensure_model_for(state, &m, headers, opts, task).await };
    let retry = |hosted: String, refusal: String| async move {
        let held = admit(state, &hosted, Reason::Refused, declared_length(headers)).await;
        let (side, label, kept) = match &held {
            Ok(()) => (Side::Cloud, Reason::Refused.as_str(), String::new()),
            Err(hold) => (Side::Local, hold.as_str(), format!("; kept local: {hold}")),
        };
        metrics::record_hybrid_decision(side.as_str(), label);
        eprintln!(
            "[llmman] hybrid {model_ref:?} -> {} ({refusal}{kept})",
            side.as_str()
        );
        held.is_ok()
    };
    with_hybrid_fallback(model_ref, headers, resolve, retry, send).await
}

/// [`send_with_hybrid_fallback`] with `ensure_model` abstracted, so the
/// retry itself is testable. `retry` is told the hosted half and the local
/// refusal, and says whether the retry may go; otherwise the client gets
/// that refusal.
pub(super) async fn with_hybrid_fallback<R, RFut, A, AFut, F, Fut>(
    model_ref: &str,
    headers: Option<&HeaderMap>,
    resolve: R,
    retry: A,
    send: F,
) -> Result<Response, AppError>
where
    R: Fn(String) -> RFut,
    RFut: std::future::Future<Output = Result<(String, Target, ActivityGuard), AppError>>,
    A: Fn(String, String) -> AFut,
    AFut: std::future::Future<Output = bool>,
    F: Fn(String, Target, ActivityGuard) -> Fut,
    Fut: std::future::Future<Output = Result<Response, AppError>>,
{
    let (model, target, guard) = resolve(model_ref.to_string()).await?;
    let fallback = match target {
        Target::Local(_) => hybrid_fallback(model_ref, headers)?,
        _ => None,
    };
    let Some(cloud) = fallback else {
        return send(model, target, guard).await;
    };
    let (refusal, reply) = match send(model, target, guard).await {
        Ok(resp) => {
            let (refusal, resp) = local_context_overflow(resp).await;
            (refusal, Ok(resp))
        }
        Err(err) => {
            let overflow = err.0.downcast_ref::<ContextOverflow>();
            (overflow.map(|o| o.refusal.clone()), Err(err))
        }
    };
    let Some(refusal) = refusal else {
        return reply;
    };
    if !retry(cloud.clone(), refusal).await {
        return reply;
    }
    drop(reply);
    let (model, target, guard) = resolve(cloud).await?;
    send(model, target, guard).await
}

/// Largest 400 body [`local_context_overflow`] reads to classify it.
/// llama-server's is one short JSON object.
const OVERFLOW_BODY_LIMIT: usize = 64 * 1024;

/// The backend's context refusal, if a relayed response is one, and the
/// response intact. Only a 400 is read, up to [`OVERFLOW_BODY_LIMIT`];
/// whatever was read is put back in front of the rest.
async fn local_context_overflow(resp: Response) -> (Option<String>, Response) {
    if resp.status() != StatusCode::BAD_REQUEST {
        return (None, resp);
    }
    let (parts, body) = resp.into_parts();
    let mut rest = body.into_data_stream();
    let mut head = Vec::new();
    while head.len() <= OVERFLOW_BODY_LIMIT {
        match rest.next().await {
            Some(Ok(chunk)) => head.extend_from_slice(&chunk),
            // A read error is the client's to see, as it would have been.
            Some(Err(_)) | None => break,
        }
    }
    let refusal = (head.len() <= OVERFLOW_BODY_LIMIT)
        .then(|| context_overflow_message(parts.status, &String::from_utf8_lossy(&head)))
        .flatten();
    let head = futures::stream::once(futures::future::ready(Ok(Bytes::from(head))));
    let body = Body::from_stream(head.chain(rest));
    (refusal, Response::from_parts(parts, body))
}

#[cfg(test)]
mod tests {
    use super::super::test_support::{headers_with, HOSTED, PAIR};
    use super::*;

    /// Only a pair falls back, and never one the caller pinned local:
    /// that pin is the promise the data stays on this machine.
    #[test]
    fn only_an_unpinned_pair_has_a_hosted_half_to_fall_back_to() {
        assert_eq!(
            hybrid_fallback(PAIR, Some(&headers_with(&[]))).unwrap(),
            Some(HOSTED.to_string())
        );
        assert_eq!(
            hybrid_fallback(PAIR, None).unwrap(),
            Some(HOSTED.to_string())
        );
        assert_eq!(
            hybrid_fallback(PAIR, Some(&headers_with(&[("x-llmman-route", "local")]))).unwrap(),
            None
        );
        assert_eq!(hybrid_fallback("gemma4", None).unwrap(), None);
        assert_eq!(hybrid_fallback(HOSTED, None).unwrap(), None);
    }

    /// A relayed 400 is inspected and either taken as the refusal or
    /// handed back intact; nothing else is touched.
    #[tokio::test]
    async fn a_relayed_response_is_only_intercepted_when_it_is_the_refusal() {
        let llama = r#"{"error":{"code":400,"message":"request (9 tokens) exceeds the available context size (8 tokens), try increasing it","type":"exceed_context_size_error"}}"#;
        // No Content-Length: proxy_rewriting_model strips it.
        let resp = |status: StatusCode, body: &'static str| {
            Response::builder()
                .status(status)
                .body(Body::from(body))
                .unwrap()
        };
        let other = r#"{"error":{"code":400,"message":"invalid grammar"}}"#;
        for (body, refused) in [(llama, true), (other, false)] {
            let (refusal, passed) =
                local_context_overflow(resp(StatusCode::BAD_REQUEST, body)).await;
            assert_eq!(
                refusal.is_some_and(|r| r.contains("exceeds the available context size")),
                refused,
                "{body}"
            );
            assert_eq!(passed.status(), StatusCode::BAD_REQUEST);
            let passed = axum::body::to_bytes(passed.into_body(), usize::MAX)
                .await
                .unwrap();
            assert_eq!(passed, body.as_bytes(), "body reattached intact");
        }

        let (refusal, ok) = local_context_overflow(resp(StatusCode::OK, "data: {}")).await;
        assert_eq!((refusal, ok.status()), (None, StatusCode::OK));

        // Past the read limit: not classified, and nothing lost.
        let big: &'static str = String::from_utf8(vec![b'x'; OVERFLOW_BODY_LIMIT + 10])
            .unwrap()
            .leak();
        let (refusal, passed) = local_context_overflow(resp(StatusCode::BAD_REQUEST, big)).await;
        assert_eq!(refusal, None);
        let body = axum::body::to_bytes(passed.into_body(), usize::MAX)
            .await
            .unwrap();
        assert_eq!(body.len(), big.len());
    }
}
