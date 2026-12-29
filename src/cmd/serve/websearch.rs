//! Web search on the HTTP side: Ollama's `/api/web_search` and
//! `/api/web_fetch`, and the hosted web search of `/v1/messages` and
//! `/v1/responses` for a model that has none.
//!
//! For the latter the model is offered a function ([`crate::wire::websearch`]),
//! and [`relay`] reads its reply round by round: text goes on to the client
//! as it arrives, a call to that function is kept back and run, and the model
//! is asked again with the results as tool messages. The client sees one
//! reply. A request that asks for no web search never gets here, nor does any
//! while `[search]` is not configured.

use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::Response;
use axum::Json;
use futures::stream::BoxStream;
use futures::StreamExt;
use serde::Deserialize;
use serde_json::{json, Map, Value};

use super::apierror::Checked;
use super::relay::{folded, sse};
use super::sched::ActivityGuard;
use super::stream::bytes_to_lines;
use super::{
    chat_body, daemon_key_spendable, send_chat_completion, usage, AppError, AppState, ChatBody,
    Target,
};
use crate::websearch::{Failure, FailureKind, Page, Query, Search};
use crate::wire::ids::gen_id;
use crate::wire::websearch::{self as wire, Offer, SearchEvent};
use crate::wire::{Dialect, LineConverter};

// ---------------------------------------------------------------------------
// /api/web_search and /api/web_fetch
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct SearchRequest {
    #[serde(default)]
    query: String,
    #[serde(default)]
    max_results: Option<i64>,
}

#[derive(Deserialize)]
struct FetchRequest {
    #[serde(default)]
    url: String,
}

/// `POST /api/web_search`, and `/api/experimental/web_search`, where a local
/// Ollama serves it.
pub(super) async fn handle_web_search(
    State(state): State<AppState>,
    headers: HeaderMap,
    Checked(body): Checked<Bytes>,
) -> Result<Json<Value>, AppError> {
    let request: SearchRequest = parse(&body)?;
    let text = request.query.trim().to_string();
    if text.is_empty() {
        return Err(bad_request("query is required"));
    }
    if text.chars().count() > crate::websearch::MAX_QUERY_CHARS {
        return Err(bad_request("query is too long"));
    }
    refuse_strangers(&state, &headers)?;
    let max_results = match request.max_results {
        None | Some(0) => crate::websearch::DEFAULT_RESULTS,
        Some(n) => n.clamp(1, crate::websearch::MAX_RESULTS as i64) as usize,
    };
    let hits = state
        .0
        .web_search
        .search(&Query {
            text,
            max_results,
            domains: Default::default(),
        })
        .await
        .map_err(failed)?;
    let results: Vec<Value> = hits
        .into_iter()
        .map(|hit| json!({ "title": hit.title, "url": hit.url, "content": hit.content }))
        .collect();
    Ok(Json(json!({ "results": results })))
}

/// `POST /api/web_fetch`, and `/api/experimental/web_fetch`.
pub(super) async fn handle_web_fetch(
    State(state): State<AppState>,
    headers: HeaderMap,
    Checked(body): Checked<Bytes>,
) -> Result<Json<Page>, AppError> {
    let request: FetchRequest = parse(&body)?;
    if request.url.trim().is_empty() {
        return Err(bad_request("url is required"));
    }
    refuse_strangers(&state, &headers)?;
    let page = state.0.web_search.fetch(&request.url).await;
    Ok(Json(page.map_err(failed)?))
}

/// `GET /llmman/web-search`: every service and whether it is set up, for
/// `llmman providers --search`. No secret, ever.
pub(super) async fn handle_services(State(state): State<AppState>) -> Json<Value> {
    let search = &state.0.web_search;
    Json(json!({ "fetch": search.fetches_from(), "services": search.services() }))
}

fn parse<T: serde::de::DeserializeOwned>(body: &Bytes) -> Result<T, AppError> {
    if body.trim_ascii().is_empty() {
        return Err(bad_request("missing request body"));
    }
    serde_json::from_slice(body).map_err(|e| bad_request(format!("invalid request body: {e}")))
}

fn bad_request(message: impl Into<String>) -> AppError {
    AppError::status(StatusCode::BAD_REQUEST, message)
}

/// A search spends the daemon's key and a fetch its network position, so both
/// are for whoever may spend a provider key ([`daemon_key_spendable`]).
fn refuse_strangers(state: &AppState, headers: &HeaderMap) -> Result<(), AppError> {
    if daemon_key_spendable(state, Some(headers)) {
        return Ok(());
    }
    Err(AppError::status(
        StatusCode::FORBIDDEN,
        "web search and fetch are for this machine's own clients: set LLMMAN_API_KEYS to use \
         them from elsewhere",
    ))
}

/// 403 for a feature that is off, as Ollama answers.
fn failed(failure: Failure) -> AppError {
    let status = match failure.kind {
        FailureKind::Setup => StatusCode::FORBIDDEN,
        FailureKind::Request => StatusCode::BAD_REQUEST,
        FailureKind::RateLimited => StatusCode::TOO_MANY_REQUESTS,
        FailureKind::Unreachable | FailureKind::Server | FailureKind::Refused => {
            StatusCode::BAD_GATEWAY
        }
    };
    AppError(failure.into(), status)
}

// ---------------------------------------------------------------------------
// Hosted web search
// ---------------------------------------------------------------------------

/// What runs the searches of this request's model: `None` when `[search]` is
/// not configured, or for a caller that may not spend it.
pub(super) fn available<'a>(state: &'a AppState, headers: &HeaderMap) -> Option<&'a Arc<Search>> {
    let search = &state.0.web_search;
    (search.enabled() && daemon_key_spendable(state, Some(headers))).then_some(search)
}

/// A request whose model is offered web search.
pub(super) struct Searching {
    search: Arc<Search>,
    offer: Offer,
}

impl Searching {
    /// `None` when `req` asks for no web search or there is none to offer.
    pub(super) fn of(
        search: Option<&Arc<Search>>,
        dialect: Dialect,
        req: &Value,
    ) -> Result<Option<Self>, AppError> {
        let Some(search) = search else {
            return Ok(None);
        };
        let offer = match dialect {
            Dialect::Anthropic => wire::offer_messages(req),
            _ => wire::offer_responses(req),
        };
        Ok(offer
            .map_err(|e| AppError(e, StatusCode::BAD_REQUEST))?
            .map(|offer| Self {
                search: search.clone(),
                offer,
            }))
    }

    /// The request to translate for the model.
    pub(super) fn request(&self) -> &Value {
        &self.offer.request
    }
}

/// Relays the reply to `chat_req`, which offers `searching`'s function, as
/// `converter` writes it, running the searches the model asks for. `body` is
/// the first round's reply.
#[allow(clippy::too_many_arguments)]
pub(super) async fn relay(
    client: &reqwest::Client,
    target: &Target,
    searching: Searching,
    chat_req: Value,
    model: &str,
    body: ChatBody,
    activity: ActivityGuard,
    mut converter: impl LineConverter,
    streaming: bool,
) -> Response {
    let Searching { search, offer } = searching;
    let limits = ["max_tokens", "max_completion_tokens"]
        .into_iter()
        .filter_map(|field| Some((field, chat_req[field].as_u64()?)))
        .collect();
    let mut rounds = Rounds {
        limits,
        client: client.clone(),
        target: target.clone(),
        model: model.to_string(),
        chat_req,
        added_bytes: 0,
        search,
        tool: offer.tool,
        terms: offer.terms,
        phase: Phase::Reading(bytes_to_lines(body).boxed()),
        out: VecDeque::new(),
        round: Round::default(),
        usage: None,
        withdrawn: false,
        ledger: usage::Scope::current(),
    };
    fn feed<C: LineConverter>(converter: &mut C, step: Step) -> String {
        match step {
            Step::Line(line) => converter.line(&line),
            Step::Search(event) => converter.search(&event),
        }
    }
    // Dropped with the reply when the client goes away, and with it whichever
    // search or model request is under way.
    if streaming {
        let steps = futures::stream::unfold(rounds, |mut rounds| async move {
            rounds.next().await.map(|step| (step, rounds))
        });
        return sse(steps, activity, converter, feed);
    }
    while let Some(step) = rounds.next().await {
        feed(&mut converter, step);
    }
    drop(activity);
    folded(converter, Vec::new())
}

/// What the client's converter is fed.
enum Step {
    Line(String),
    Search(SearchEvent),
}

enum Phase {
    Reading(BoxStream<'static, String>),
    /// The calls still to run, the first of them announced.
    Searching(VecDeque<Call>),
    Asking,
    Done,
}

/// A tool call as its fragments arrive.
#[derive(Default)]
struct Call {
    id: String,
    name: String,
    arguments: String,
    /// The id of its search events.
    event: String,
    /// The fragments, until it is clear whose call this is.
    held: Vec<Value>,
}

impl Call {
    /// What to search for, if the model said so in the way it was told to.
    fn query(&self) -> Option<String> {
        let arguments: Value = serde_json::from_str(&self.arguments).ok()?;
        let query = arguments["query"].as_str()?.trim();
        (!query.is_empty()).then(|| query.to_string())
    }
}

/// One request to the model.
#[derive(Default)]
struct Round {
    /// Calls not known to be the client's, by `tool_calls` index.
    calls: BTreeMap<usize, Call>,
    /// Indices of the client's own calls, passed on.
    client_calls: Vec<usize>,
    text: String,
    /// The reasoning, and the field it came in.
    reasoning: Option<(&'static str, String)>,
    finish_reason: Option<String>,
    usage: Option<Value>,
}

struct Rounds {
    client: reqwest::Client,
    target: Target,
    model: String,
    chat_req: Value,
    /// By how much `chat_req` grew since it was last sent.
    added_bytes: u64,
    /// The token limits of the client's request, by field.
    limits: Vec<(&'static str, u64)>,
    search: Arc<Search>,
    tool: String,
    terms: wire::Terms,
    phase: Phase,
    out: VecDeque<Step>,
    round: Round,
    usage: Option<Value>,
    /// The function is no longer offered: the model used up its searches.
    withdrawn: bool,
    /// Has the usage ledger and the spending cap count every round.
    ledger: usage::Scope,
}

impl Rounds {
    async fn next(&mut self) -> Option<Step> {
        loop {
            if let Some(step) = self.out.pop_front() {
                return Some(step);
            }
            match &mut self.phase {
                Phase::Reading(lines) => match lines.next().await {
                    Some(line) if is_done(&line) => self.end_round(),
                    Some(line) => self.line(line),
                    None => self.end_round(),
                },
                Phase::Searching(calls) => {
                    let call = calls.pop_front()?;
                    self.run(call).await;
                }
                Phase::Asking => match self.ask().await {
                    Ok(body) => self.phase = Phase::Reading(bytes_to_lines(body).boxed()),
                    Err(e) => {
                        // Part of the reply is with the client already.
                        let error = json!({ "error": { "message": format!("{:#}", e.0) } });
                        self.out.push_back(Step::Line(format!("data: {error}")));
                        self.phase = Phase::Done;
                    }
                },
                Phase::Done => return None,
            }
        }
    }

    /// Passes a line of the model's stream on, less what is not for the
    /// client: calls of the search function, and this round's own ending.
    fn line(&mut self, line: String) {
        let chunk = line
            .strip_prefix("data:")
            .and_then(|data| serde_json::from_str::<Value>(data).ok());
        let Some(mut chunk) = chunk else {
            self.out.push_back(Step::Line(line));
            return;
        };
        let round = &mut self.round;
        if let Some(usage) = chunk.get_mut("usage").map(Value::take) {
            if usage.is_object() {
                round.usage = Some(usage);
            }
        }
        if let Some(choice) = chunk
            .pointer_mut("/choices/0")
            .filter(|choice| choice.is_object())
        {
            if let Some(reason) = choice["finish_reason"].take().as_str() {
                if !reason.is_empty() && reason != "null" {
                    round.finish_reason = Some(reason.to_string());
                }
            }
            let delta = &mut choice["delta"];
            if let Some(text) = delta["content"].as_str() {
                round.text.push_str(text);
            }
            let thought = ["reasoning_content", "reasoning"]
                .into_iter()
                .find_map(|field| Some((field, delta[field].as_str()?)));
            if let Some((field, text)) = thought {
                let (_, all) = round.reasoning.get_or_insert((field, String::new()));
                all.push_str(text);
            }
            let fragments = match delta.get_mut("tool_calls").map(Value::take) {
                Some(Value::Array(fragments)) => fragments,
                _ => Vec::new(),
            };
            let theirs: Vec<Value> = fragments
                .into_iter()
                .enumerate()
                .flat_map(|(position, fragment)| round.sort(position, fragment, &self.tool))
                .collect();
            if let Some(delta) = delta.as_object_mut() {
                delta.shift_remove("tool_calls");
                if !theirs.is_empty() {
                    delta.insert("tool_calls".to_string(), Value::Array(theirs));
                }
            }
        } else if chunk.get("error").is_none() {
            // The usage chunk: one is sent at the end for all rounds.
            return;
        }
        self.out.push_back(Step::Line(format!("data: {chunk}")));
    }

    /// The end of the model's stream: runs its searches, or ends the reply.
    fn end_round(&mut self) {
        let mut round = std::mem::take(&mut self.round);
        if let Some(usage) = round.usage.take() {
            self.usage = Some(match self.usage.take() {
                Some(before) => add_usage(before, usage, self.target.is_remote()),
                None => usage,
            });
        }
        let (searches, strays): (Vec<_>, Vec<_>) = std::mem::take(&mut round.calls)
            .into_iter()
            .partition(|(_, call)| call.name == self.tool);
        for (index, call) in strays {
            round.client_calls.push(index);
            self.out
                .push_back(delta_line(json!({ "tool_calls": call.held })));
        }
        let mut searches: VecDeque<Call> = searches.into_iter().map(|(_, call)| call).collect();
        // Cut short, a call may be missing its end; and a function that is
        // no longer offered is not run.
        let runs = !matches!(round.finish_reason.as_deref(), None | Some("length"));
        if searches.is_empty() || !runs || self.withdrawn {
            // Nothing is left of the calls it announced.
            let nothing_to_call = !searches.is_empty() && round.client_calls.is_empty();
            return self.end_reply(match round.finish_reason {
                Some(reason) if reason != "length" && nothing_to_call => Some("stop".into()),
                reason => reason,
            });
        }
        for call in &mut searches {
            call.event = gen_id();
            if call.id.is_empty() {
                call.id = format!("call_{}", call.event);
            }
        }
        if round.client_calls.is_empty() {
            let message = self.assistant_message(&round, &searches);
            self.push_message(message);
        }
        self.round = round;
        self.announce(searches);
    }

    /// Ends the reply for `reason`; without one the stream was cut off, which
    /// the converter finds out by its ending here.
    fn end_reply(&mut self, reason: Option<String>) {
        self.phase = Phase::Done;
        let Some(reason) = reason else {
            return;
        };
        let end = json!({ "choices": [{ "index": 0, "delta": {}, "finish_reason": reason }] });
        self.out.push_back(Step::Line(format!("data: {end}")));
        if let Some(usage) = self.usage.take() {
            let usage = json!({ "choices": [], "usage": usage });
            self.out.push_back(Step::Line(format!("data: {usage}")));
        }
        self.out.push_back(Step::Line("data: [DONE]".to_string()));
    }

    /// The round's reply as the message the results answer.
    fn assistant_message(&self, round: &Round, searches: &VecDeque<Call>) -> Value {
        let calls: Vec<Value> = searches
            .iter()
            .map(|call| {
                // A template that reads arguments needs them to be an object.
                let object = serde_json::from_str::<Map<String, Value>>(&call.arguments).is_ok();
                json!({
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": self.tool,
                        "arguments": if object { &call.arguments } else { "{}" },
                    },
                })
            })
            .collect();
        let mut message = json!({ "role": "assistant", "content": null, "tool_calls": calls });
        if !round.text.is_empty() {
            message["content"] = json!(round.text);
        }
        // Thinking models expect it back within a turn; hosted APIs differ on
        // the field and some refuse it.
        if let Some((field, text)) = round
            .reasoning
            .as_ref()
            .filter(|_| !self.target.is_remote())
        {
            message[*field] = json!(text);
        }
        message
    }

    fn push_message(&mut self, message: Value) {
        if let Some(messages) = self.chat_req["messages"].as_array_mut() {
            self.added_bytes += message.to_string().len() as u64;
            messages.push(message);
        }
    }

    /// Tells the client of the next search, which runs on the next step.
    fn announce(&mut self, calls: VecDeque<Call>) {
        if let Some(call) = calls.front() {
            self.out.push_back(Step::Search(SearchEvent::Started {
                id: call.event.clone(),
                query: call.query().unwrap_or_default(),
            }));
        }
        self.phase = Phase::Searching(calls);
    }

    /// Runs one search, then turns to the next one or to the model.
    async fn run(&mut self, call: Call) {
        let query = call.query();
        let outcome = match &query {
            _ if self.terms.max_uses == 0 => Err("max_uses_exceeded"),
            None => Err("invalid_tool_input"),
            Some(q) if q.chars().count() > crate::websearch::MAX_QUERY_CHARS => {
                Err("query_too_long")
            }
            Some(text) => self
                .search
                .search(&Query {
                    text: text.clone(),
                    max_results: self.terms.max_results,
                    domains: self.terms.domains.clone(),
                })
                .await
                .map(wire::trimmed)
                // What went wrong is in the log: it is the operator's.
                .map_err(|failure| match failure.kind {
                    FailureKind::RateLimited => "too_many_requests",
                    _ => "unavailable",
                }),
        };
        let refused = outcome.is_err() && self.terms.max_uses == 0;
        self.terms.max_uses = self.terms.max_uses.saturating_sub(1);
        let mut text = match &outcome {
            Ok(hits) => wire::result_text(hits),
            Err(code) => wire::error_text(code),
        };
        if self.terms.max_uses == 0 {
            text.push_str("\n\nNo more searches are allowed: answer with what you have.");
        }
        self.out.push_back(Step::Search(SearchEvent::Finished {
            id: call.event,
            query: query.unwrap_or_default(),
            outcome,
        }));
        let more = match &mut self.phase {
            Phase::Searching(calls) => std::mem::take(calls),
            _ => VecDeque::new(),
        };
        if !self.round.client_calls.is_empty() {
            // The client answers its own calls, in a request that brings
            // these results back.
            if more.is_empty() {
                return self.end_reply(Some("tool_calls".to_string()));
            }
        } else {
            self.push_message(json!({
                "role": "tool", "tool_call_id": call.id, "content": text,
            }));
            if refused && !self.withdrawn {
                self.withdraw();
            }
            if more.is_empty() {
                if self.limits_left().any(|(_, left)| left == 0) {
                    return self.end_reply(Some("length".to_string()));
                }
                self.round = Round::default();
                self.phase = Phase::Asking;
                return;
            }
        }
        self.announce(more);
    }

    /// Stops offering the function to a model that asked for more than it may.
    fn withdraw(&mut self) {
        self.withdrawn = true;
        let Some(req) = self.chat_req.as_object_mut() else {
            return;
        };
        let left = match req.get_mut("tools").and_then(Value::as_array_mut) {
            Some(tools) => {
                tools.retain(|t| t["function"]["name"] != self.tool.as_str());
                tools.len()
            }
            None => 0,
        };
        if left == 0 {
            for field in ["tools", "tool_choice", "parallel_tool_calls"] {
                req.shift_remove(field);
            }
        }
    }

    /// What is left of the client's token limits, which are for its whole
    /// reply.
    fn limits_left(&self) -> impl Iterator<Item = (&'static str, u64)> + '_ {
        let used = |u: &Value| u["completion_tokens"].as_u64();
        let spent = self.usage.as_ref().and_then(used).unwrap_or(0);
        self.limits
            .iter()
            .map(move |(field, limit)| (*field, limit.saturating_sub(spent)))
    }

    /// Sends the conversation so far to the model.
    async fn ask(&mut self) -> Result<ChatBody, AppError> {
        // A forced call was made; forcing it again would never end.
        if let Some(choice) = self.chat_req.get_mut("tool_choice") {
            if *choice != "none" {
                *choice = json!("auto");
            }
        }
        let left: Vec<_> = self.limits_left().collect();
        for (field, left) in left {
            self.chat_req[field] = json!(left);
        }
        let call = send_chat_completion(&self.client, &self.target, &self.chat_req, &self.model);
        let added_bytes = std::mem::take(&mut self.added_bytes);
        let upstream = self.ledger.again(added_bytes, call).await?;
        chat_body(&self.target, upstream).await
    }
}

impl Round {
    /// Takes one fragment of a tool call and returns what of it, and of those
    /// before it, is for the client.
    fn sort(&mut self, position: usize, fragment: Value, tool: &str) -> Vec<Value> {
        let index = fragment["index"]
            .as_u64()
            .map_or(position, |index| index as usize);
        if self.client_calls.contains(&index) {
            return vec![fragment];
        }
        let call = self.calls.entry(index).or_default();
        let text = |v: &Value| v.as_str().unwrap_or_default().to_string();
        if call.id.is_empty() {
            call.id = text(&fragment["id"]);
        }
        call.name.push_str(&text(&fragment["function"]["name"]));
        call.arguments
            .push_str(&text(&fragment["function"]["arguments"]));
        call.held.push(fragment);
        // A name can come in pieces, so a beginning of the tool's own waits.
        if tool.starts_with(&call.name) {
            return Vec::new();
        }
        self.client_calls.push(index);
        self.calls
            .remove(&index)
            .map(|call| call.held)
            .unwrap_or_default()
    }
}

/// The end of a chat-completions stream, which each round has.
fn is_done(line: &str) -> bool {
    line.strip_prefix("data:")
        .is_some_and(|data| data.trim() == "[DONE]")
}

fn delta_line(delta: Value) -> Step {
    let chunk = json!({ "choices": [{ "index": 0, "delta": delta, "finish_reason": null }] });
    Step::Line(format!("data: {chunk}"))
}

/// The usage of a reply whose rounds so far used `before` and whose last used
/// `round`. A hosted model bills every round's prompt, so they add up. A
/// local one's last prompt holds the earlier ones, and clients read it as how
/// full the context is.
fn add_usage(before: Value, round: Value, billed: bool) -> Value {
    if billed {
        return add_numbers(before, round);
    }
    let mut total = round;
    for field in ["completion_tokens", "completion_tokens_details"] {
        if let Some(earlier) = before.get(field) {
            total[field] = add_numbers(earlier.clone(), total[field].take());
        }
    }
    let count = |field: &str| total[field].as_u64().unwrap_or(0);
    total["total_tokens"] = json!(count("prompt_tokens") + count("completion_tokens"));
    total
}

/// Every number of two objects of one shape, added.
fn add_numbers(a: Value, b: Value) -> Value {
    match (a, b) {
        (Value::Object(mut a), Value::Object(b)) => {
            for (key, value) in b {
                let sum = match a.get_mut(&key).map(Value::take) {
                    Some(earlier) => add_numbers(earlier, value),
                    None => value,
                };
                a.insert(key, sum);
            }
            Value::Object(a)
        }
        (a, b) => match (a.as_u64(), b.as_u64()) {
            (Some(x), Some(y)) => json!(x + y),
            _ if b.is_null() => a,
            _ => b,
        },
    }
}

#[cfg(test)]
mod tests;
