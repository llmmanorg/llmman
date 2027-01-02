//! Wire translation: any client dialect to any upstream wire, as functions
//! and state machines over bytes and `serde_json`. Nothing here does I/O,
//! reads the environment or keeps global state.
//!
//! A request in one of five client [`Dialect`]s is made one chat completion,
//! which is sent as it is (OpenAI [`Wire`]) or made a Messages request.
//!
//! - [`translate_request`] builds the upstream request and the
//!   [`ReplyContext`] that reads the answer back.
//! - [`Transcoder`] reads the upstream's reply as it arrives and writes the
//!   client's dialect: SSE, NDJSON for Ollama, or one JSON object for a
//!   client that did not stream. [`translate_response`] does the same for a
//!   reply held whole.
//!
//! The client dialects are in [`responses`], [`messages`], [`gemini`],
//! [`ollama`] and [`openai`]; [`anthropic`] is the Messages upstream,
//! [`websearch`] is web search for a model that has none, [`sse`] reads a
//! chat-completions stream, [`milestones`] times the first
//! generated token of a reply read by a client, [`relabel`] puts the client's
//! model name into a provider's reply, [`fields`] reads the `model` and
//! `stream` of a native request, [`history`] its conversation and [`agents`]
//! says which coding agent sent it.
//!
//! ```
//! use llmman::providers::Wire;
//! use llmman::wire::{translate_request, Dialect, Target, Transcoder};
//!
//! let request = serde_json::json!({ "model": "gpt-x", "input": "Say hi.", "stream": true });
//! let t = translate_request(Dialect::Responses, Wire::OpenAi, &request, &Target::new("llama3"))
//!     .unwrap();
//! assert_eq!(t.route, "/v1/chat/completions");
//! assert_eq!(t.body["messages"][0]["content"], "Say hi.");
//!
//! // The upstream's chat-completions stream comes back as Responses events.
//! let mut transcoder = Transcoder::new(Dialect::Responses, Wire::OpenAi, &t.reply, t.streaming);
//! let mut out = transcoder.feed(llmman::wire::SAMPLE_CHAT_STREAM.as_bytes()).to_vec();
//! out.extend_from_slice(&transcoder.finish());
//! let out = String::from_utf8(out).unwrap();
//! assert!(out.contains("event: response.output_text.delta"));
//! assert!(out.contains("event: response.completed"));
//! ```

use std::collections::BTreeMap;

use bytes::Bytes;
use serde_json::{json, Value};

use crate::providers::Wire;
use crate::reasoning::Facts;

pub mod agents;
pub mod anthropic;
pub mod fields;
pub mod gemini;
pub mod history;
pub mod ids;
pub mod messages;
pub mod milestones;
pub mod ollama;
pub mod openai;
pub mod relabel;
pub mod responses;
pub mod sse;
pub mod types;
pub mod websearch;

/// A chat-completions stream that says `Hi` and stops, for the examples in
/// these docs.
#[doc(hidden)]
pub const SAMPLE_CHAT_STREAM: &str = concat!(
    "data: {\"id\":\"c1\",\"model\":\"m\",\"choices\":[{\"index\":0,",
    "\"delta\":{\"role\":\"assistant\",\"content\":\"Hi\"},\"finish_reason\":null}]}\n\n",
    "data: {\"id\":\"c1\",\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{},",
    "\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":3,",
    "\"completion_tokens\":1,\"total_tokens\":4}}\n\n",
    "data: [DONE]\n\n",
);

/// A client's API dialect: the shape of its requests and of the replies it
/// reads. Also the dialect of a usage report ([`crate::usage::Decoder`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Dialect {
    /// Ollama's `/api/chat` and `/api/generate`: NDJSON chunks.
    Ollama,
    /// OpenAI chat completions, the canonical body every other dialect is
    /// translated to.
    OpenAi,
    /// Anthropic Messages (`/v1/messages`).
    Anthropic,
    /// OpenAI Responses (`/v1/responses`).
    Responses,
    /// Gemini `generateContent` and `streamGenerateContent`.
    Gemini,
}

impl Dialect {
    /// The content type of this dialect's reply: `stream` for a streamed
    /// one, else the one JSON object.
    pub fn content_type(self, stream: bool) -> &'static str {
        match (self, stream) {
            (_, false) => "application/json",
            (Dialect::Ollama, true) => "application/x-ndjson",
            (_, true) => "text/event-stream",
        }
    }
}

/// The OpenAI chat-completions route, appended to a provider's base URL.
pub const CHAT_COMPLETIONS_ROUTE: &str = openai::CHAT_COMPLETIONS_ROUTE;

/// Bounds on what one translated reply may hold. A reply over one fails with
/// [`FailureKind::Limit`]. They are for a caller that serves replies it did
/// not choose: without them (the default) a reply is as long as the upstream
/// makes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// The longest line of the upstream's stream.
    pub line_bytes: usize,
    /// The most tool calls in one reply.
    pub tool_calls: usize,
    /// The most bytes of arguments in one tool call, and of its name.
    pub tool_argument_bytes: usize,
    /// The most bytes of text (answer and refusal together) in one reply,
    /// and of reasoning in one reply.
    pub output_bytes: usize,
}

/// Why a translated reply failed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Failure {
    pub kind: FailureKind,
    /// The whole reason. It can quote the upstream's own words, the prompt or
    /// a credential, so a caller that logs a failure logs [`Failure::kind`]
    /// and keeps this for the client or nobody.
    pub detail: String,
}

impl Failure {
    /// The upstream reported an error in the stream; `detail` is its message.
    pub fn upstream(detail: impl Into<String>) -> Self {
        Self::of(FailureKind::Upstream, detail)
    }

    /// The upstream sent something the dialect has no form for.
    pub fn unsupported(detail: impl Into<String>) -> Self {
        Self::of(FailureKind::Unsupported, detail)
    }

    /// The reply went over a [`Limits`] bound.
    pub fn limit(detail: impl Into<String>) -> Self {
        Self::of(FailureKind::Limit, detail)
    }

    /// The stream was cut off, or was not a stream of chat completions.
    pub fn malformed(detail: impl Into<String>) -> Self {
        Self::of(FailureKind::Malformed, detail)
    }

    fn of(kind: FailureKind, detail: impl Into<String>) -> Self {
        Self {
            kind,
            detail: detail.into(),
        }
    }
}

/// What kind of failure a [`Failure`] is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FailureKind {
    /// The upstream reported an error in the stream.
    Upstream,
    /// The upstream announced something the dialect cannot carry, such as a
    /// finish reason it does not know.
    Unsupported,
    /// The reply went over a [`Limits`] bound.
    Limit,
    /// The stream ended before the reply was whole, or was not a stream of
    /// chat completions.
    Malformed,
}

impl FailureKind {
    /// A fixed name for the kind, safe to log: it never quotes the stream.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Upstream => "upstream",
            Self::Unsupported => "unsupported",
            Self::Limit => "limit",
            Self::Malformed => "malformed",
        }
    }

    /// A fixed sentence for the kind, safe to show a client: it never quotes
    /// the stream.
    pub fn summary(self) -> &'static str {
        match self {
            Self::Upstream => "the upstream reported an error",
            Self::Unsupported => "the upstream sent something that cannot be translated",
            Self::Limit => "the reply is longer than the limit allows",
            Self::Malformed => "the upstream's stream ended before the reply was whole",
        }
    }
}

/// A converter of one chat-completion SSE stream into a dialect's stream,
/// line by line. Implemented by each dialect's `StreamConverter`.
pub trait LineConverter: Send + 'static {
    /// Translates one upstream line (its line ending already stripped) to
    /// the text to send on.
    fn line(&mut self, line: &str) -> String;
    /// The end of the upstream stream, including one that ended without
    /// `[DONE]`.
    fn finish(&mut self) -> String;
    /// Whether the reply failed: it was cut off, or the upstream reported an
    /// error in-band. Meaningful after [`LineConverter::fold`].
    fn failed(&self) -> bool;
    /// The reply held whole: every line, folded into the one object a client
    /// that did not ask to stream gets.
    fn fold(&mut self, lines: Vec<String>) -> Value;
    /// Why the reply failed, for the converters that say.
    fn failure(&self) -> Option<&Failure> {
        None
    }
    /// Reports a web search run for the reply between two of its lines.
    /// Nothing, for a dialect that has no form for one.
    fn search(&mut self, _event: &websearch::SearchEvent) -> String {
        String::new()
    }
    /// Ends the reply with `failure` for a reason only the caller can see,
    /// and returns what to send on. Nothing, for the converters that have no
    /// way to say so.
    fn abort(&mut self, _failure: Failure) -> String {
        String::new()
    }
}

macro_rules! line_converter {
    ($($t:ty),*) => {$(
        impl LineConverter for $t {
            fn line(&mut self, line: &str) -> String {
                Self::line(self, line)
            }
            fn finish(&mut self) -> String {
                Self::finish(self)
            }
            fn failed(&self) -> bool {
                Self::failed(self)
            }
            fn fold(&mut self, lines: Vec<String>) -> Value {
                Self::fold(self, lines)
            }
        }
    )*};
}
line_converter!(gemini::StreamConverter, ollama::StreamConverter);

impl LineConverter for messages::StreamConverter {
    fn line(&mut self, line: &str) -> String {
        Self::line(self, line)
    }
    fn finish(&mut self) -> String {
        Self::finish(self)
    }
    fn failed(&self) -> bool {
        Self::failed(self)
    }
    fn fold(&mut self, lines: Vec<String>) -> Value {
        Self::fold(self, lines)
    }
    fn search(&mut self, event: &websearch::SearchEvent) -> String {
        Self::search(self, event)
    }
}

impl LineConverter for responses::StreamConverter {
    fn line(&mut self, line: &str) -> String {
        Self::line(self, line)
    }
    fn finish(&mut self) -> String {
        Self::finish(self)
    }
    fn failed(&self) -> bool {
        Self::failed(self)
    }
    fn fold(&mut self, lines: Vec<String>) -> Value {
        Self::fold(self, lines)
    }
    fn failure(&self) -> Option<&Failure> {
        Self::failure(self)
    }
    fn abort(&mut self, failure: Failure) -> String {
        Self::abort(self, failure)
    }
    fn search(&mut self, event: &websearch::SearchEvent) -> String {
        Self::search(self, event)
    }
}

// ---------------------------------------------------------------------------
// Requests
// ---------------------------------------------------------------------------

/// Where a request is going, and what is known about it.
#[derive(Clone, Debug)]
pub struct Target {
    /// The model id the upstream is asked for.
    pub model: String,
    /// The model name the client asked for, which the reply echoes; the
    /// request's own `model` when `None`.
    pub client_model: Option<String>,
    /// The upstream provider's id, `None` for a local engine. A provider
    /// gets the quirks it needs ([`openai::provider_compat`]): llama-server's
    /// fields removed, reasoning mapped, sampling parameters dropped where it
    /// rejects them.
    pub provider: Option<String>,
    /// The largest reply the model gives, which bounds `max_tokens` on the
    /// Anthropic wire (it 400s a value above the ceiling).
    pub max_output: Option<u32>,
    /// Whether the provider refuses `stream_options`.
    pub refuses_stream_options: bool,
    /// What is known about the model ([`crate::reasoning`]).
    pub facts: Option<Facts>,
    /// Overrides the client's own `stream`. Gemini names the method in the
    /// URL rather than the body, so say it here; without it a Gemini
    /// request is not streamed.
    pub stream: Option<bool>,
}

impl Target {
    /// A target that takes the model `model`.
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            client_model: None,
            provider: None,
            max_output: None,
            refuses_stream_options: false,
            facts: None,
            stream: None,
        }
    }

    /// The upstream provider's id.
    pub fn provider(mut self, provider: impl Into<String>) -> Self {
        self.provider = Some(provider.into());
        self
    }

    /// The model name the reply echoes.
    pub fn client_model(mut self, model: impl Into<String>) -> Self {
        self.client_model = Some(model.into());
        self
    }

    /// The largest reply the model gives.
    pub fn max_output(mut self, tokens: u32) -> Self {
        self.max_output = Some(tokens);
        self
    }

    /// What is known about the model.
    pub fn facts(mut self, facts: Facts) -> Self {
        self.facts = Some(facts);
        self
    }

    /// Whether to stream, whatever the client's own request says.
    pub fn stream(mut self, stream: bool) -> Self {
        self.stream = Some(stream);
        self
    }
}

/// What reads an upstream's reply back as the client's dialect.
#[derive(Clone, Debug, Default)]
pub struct ReplyContext {
    /// The model name the reply echoes.
    pub model: String,
    /// The upstream provider's id, if known. Google and xAI leave thinking
    /// out of the output count, and only for them is what the total has
    /// beyond its parts reported as thinking.
    pub provider: Option<String>,
    /// The client's request, which a Responses reply echoes into its
    /// `response` objects.
    pub request: Value,
    /// The tool names a Messages request had to shorten, restored in the
    /// reply.
    pub tool_names: BTreeMap<String, String>,
    /// The schema tool injected for a `response_format` on the Anthropic
    /// wire, which the reply reads back as content.
    pub json_tool: Option<String>,
    /// Which Ollama endpoint the request was.
    pub ollama: Option<ollama::Endpoint>,
    /// An Ollama request's `top_logprobs`: how many of the likeliest tokens
    /// the reply lists beside each one.
    pub top_logprobs: Option<i64>,
    /// Bounds on the reply: the longest line of the upstream's stream for
    /// every dialect, and for a Responses client also the most tool calls and
    /// the most bytes the reply may hold. Unbounded when `None`.
    pub limits: Option<Limits>,
    /// How a Responses reply reports the chat completion.
    pub responses: responses::Options,
}

/// An upstream request.
#[derive(Clone, Debug)]
pub struct Translated {
    /// The request body for the upstream's wire.
    pub body: Value,
    /// The route to POST to, appended to the provider's base URL.
    pub route: &'static str,
    /// Headers the wire needs besides the credential.
    pub headers: Vec<(&'static str, &'static str)>,
    /// Whether the client asked for a stream; the upstream is always asked
    /// for one except by an OpenAI chat client that did not.
    pub streaming: bool,
    /// What reads the reply: give it to [`Transcoder::new`].
    pub reply: ReplyContext,
}

/// Translates a `dialect_in` request into the request `upstream_wire` takes.
///
/// The body is first made a chat completion: a Responses request by
/// [`responses::from_responses_request`], a Messages request by
/// [`messages::from_messages_request`], a Gemini request by
/// [`gemini::gemini_oai_request`], an Ollama one by [`ollama::chat_request`]
/// or [`ollama::generate_request`]. For a provider ([`Target::provider`])
/// the chat completion is made acceptable to it, and for the Anthropic wire it
/// is then made a Messages request ([`anthropic::upstream_request`]).
///
/// Fails on a request that cannot be carried: a malformed one, or content
/// the upstream wire has no form for (audio on the Anthropic wire).
pub fn translate_request(
    dialect_in: Dialect,
    upstream_wire: Wire,
    body: &Value,
    target: &Target,
) -> anyhow::Result<Translated> {
    let client_model = target
        .client_model
        .clone()
        .or_else(|| {
            body.get("model")
                .and_then(Value::as_str)
                .map(str::to_string)
        })
        .unwrap_or_else(|| target.model.clone());
    let mut reply = ReplyContext {
        model: client_model,
        provider: target.provider.clone(),
        ..ReplyContext::default()
    };
    let (mut chat, streaming) = match dialect_in {
        Dialect::OpenAi => {
            anyhow::ensure!(body.is_object(), "the chat request must be a JSON object");
            (
                body.clone(),
                body.get("stream").and_then(Value::as_bool).unwrap_or(false),
            )
        }
        Dialect::Responses => {
            reply.request = body.clone();
            (
                responses::from_responses_request(body)?,
                body.get("stream").and_then(Value::as_bool).unwrap_or(false),
            )
        }
        Dialect::Anthropic => {
            let (chat, names) = messages::from_messages_request(body, &target.model)?;
            reply.tool_names = names;
            (chat, messages::streaming(body)?)
        }
        Dialect::Gemini => {
            let request: gemini::GeminiRequest = serde_json::from_value(body.clone())?;
            let mut chat = gemini::gemini_oai_request(target.model.clone(), &request)?;
            if target.provider.is_some() {
                openai::ask_for_json(&mut chat);
            }
            (serde_json::to_value(chat)?, false)
        }
        Dialect::Ollama => ollama_to_chat(body, target, &mut reply)?,
    };
    let streaming = target.stream.unwrap_or(streaming);
    chat["model"] = json!(target.model);
    // Every other dialect asks its upstream for a stream whatever the client
    // chose; a chat request is forwarded as written, so the override is
    // written into it, or the reply would not be the kind the client is told.
    if dialect_in == Dialect::OpenAi && target.stream.is_some() {
        chat["stream"] = json!(streaming);
        if !streaming {
            if let Some(object) = chat.as_object_mut() {
                object.shift_remove("stream_options");
            }
        }
    }
    if let Some(provider) = &target.provider {
        let facts = target
            .facts
            .clone()
            .unwrap_or_else(|| Facts::for_provider(provider, &target.model));
        openai::provider_compat(
            &mut chat,
            &openai::Upstream {
                provider,
                model: &target.model,
                wire: upstream_wire,
                refuses_stream_options: target.refuses_stream_options,
            },
            &facts,
        );
    }
    match upstream_wire {
        Wire::OpenAi => Ok(Translated {
            body: chat,
            route: CHAT_COMPLETIONS_ROUTE,
            headers: Vec::new(),
            streaming,
            reply,
        }),
        Wire::Anthropic => {
            let request = anthropic::upstream_request(&chat, target.max_output)?;
            reply.json_tool = request.json_tool.clone();
            let mut headers = vec![(anthropic::VERSION_HEADER, anthropic::VERSION)];
            headers.extend(request.beta.map(|beta| (anthropic::BETA_HEADER, beta)));
            Ok(Translated {
                body: request.body,
                route: anthropic::MESSAGES_ROUTE,
                headers,
                streaming,
                reply,
            })
        }
    }
}

/// An Ollama `/api/chat` or `/api/generate` body as a chat completion, and
/// whether it streams (Ollama's default).
fn ollama_to_chat(
    body: &Value,
    target: &Target,
    reply: &mut ReplyContext,
) -> anyhow::Result<(Value, bool)> {
    use types::{OllamaChatRequest, OllamaGenerateRequest};
    let (mut request, endpoint, stream) = if body.get("messages").is_some() {
        let req: OllamaChatRequest = serde_json::from_value(body.clone())?;
        ollama::check_think(&req.think)?;
        ollama::check_format(&req.format)?;
        ollama::check_options(&req.options)?;
        ollama::check_top_logprobs(req.top_logprobs)?;
        reply.top_logprobs = req.top_logprobs;
        let chat = ollama::chat_request(&req, target.model.clone(), &req.think);
        (chat, ollama::Endpoint::Chat, req.stream)
    } else {
        let req: OllamaGenerateRequest = serde_json::from_value(body.clone())?;
        if let Some(field) = ollama::unsupported_generate_field(&req) {
            anyhow::bail!("the {field:?} field of /api/generate is not supported");
        }
        ollama::check_think(&req.think)?;
        ollama::check_format(&req.format)?;
        ollama::check_options(&req.options)?;
        ollama::check_top_logprobs(req.top_logprobs)?;
        reply.top_logprobs = req.top_logprobs;
        let chat = ollama::generate_request(&req, target.model.clone(), &req.think);
        (chat, ollama::Endpoint::Generate, req.stream)
    };
    request.stream_options = Some(json!({ "include_usage": true }));
    if target.provider.is_some() {
        openai::ask_for_json(&mut request);
    }
    reply.ollama = Some(endpoint);
    Ok((serde_json::to_value(request)?, stream))
}

// ---------------------------------------------------------------------------
// Replies
// ---------------------------------------------------------------------------

/// What reads an upstream's stream and what it makes of it.
enum Mode {
    /// An OpenAI chat client on an OpenAI upstream: nothing to translate.
    Passthrough,
    /// An OpenAI chat client on the Anthropic wire: the provider's events
    /// read back as chunks, or folded into one completion.
    Chat,
    /// Any other dialect.
    Convert(Box<dyn LineConverter>),
}

/// Reads an upstream's reply as it arrives and writes the client's dialect:
/// a state machine fed bytes that returns bytes.
///
/// A client that asked to stream gets SSE (NDJSON for Ollama) as the
/// upstream's lines arrive; one that did not gets nothing from
/// [`Transcoder::feed`] and the whole JSON object from
/// [`Transcoder::finish`], with [`Transcoder::failed`] set when the reply was
/// cut off or the upstream reported an error, which a caller answers with a
/// 502.
pub struct Transcoder {
    dialect: Dialect,
    streaming: bool,
    mode: Mode,
    /// The provider's Messages events, read as chat-completion chunks.
    pre: Option<anthropic::StreamConverter>,
    upstream_lines: sse::LineBuffer,
    chat_lines: sse::LineBuffer,
    folded: Vec<String>,
    failed: bool,
    /// A failure the transcoder saw itself: a line over the limit.
    failure: Option<Failure>,
    finished: bool,
}

impl Transcoder {
    /// A transcoder writing `dialect_out`, reading an upstream that speaks
    /// `upstream_wire`; `reply` and `streaming` are what
    /// [`translate_request`] returned.
    pub fn new(
        dialect_out: Dialect,
        upstream_wire: Wire,
        reply: &ReplyContext,
        streaming: bool,
    ) -> Self {
        let pre = (upstream_wire == Wire::Anthropic).then(|| {
            anthropic::StreamConverter::new(&reply.model).json_tool(reply.json_tool.clone())
        });
        let provider = reply.provider.as_deref();
        let mode = match dialect_out {
            Dialect::OpenAi if pre.is_none() => Mode::Passthrough,
            Dialect::OpenAi => Mode::Chat,
            Dialect::Responses => Mode::Convert(Box::new(
                responses::StreamConverter::new(&reply.model, &reply.request)
                    .options(reply.responses)
                    .limits(reply.limits)
                    .provider(provider),
            )),
            Dialect::Anthropic => Mode::Convert(Box::new(
                messages::StreamConverter::new(&reply.model, reply.tool_names.clone())
                    .provider(provider),
            )),
            Dialect::Gemini => {
                Mode::Convert(Box::new(gemini::StreamConverter::new().provider(provider)))
            }
            Dialect::Ollama => Mode::Convert(Box::new(
                ollama::StreamConverter::new(
                    reply.ollama.unwrap_or(ollama::Endpoint::Chat),
                    &reply.model,
                )
                .top_logprobs(reply.top_logprobs)
                .provider(provider),
            )),
        };
        Self {
            dialect: dialect_out,
            streaming,
            mode,
            pre,
            upstream_lines: lines(reply.limits),
            chat_lines: lines(reply.limits),
            folded: Vec::new(),
            failed: false,
            failure: None,
            finished: false,
        }
    }

    /// The content type of the reply.
    pub fn content_type(&self) -> &'static str {
        self.dialect.content_type(self.streaming)
    }

    /// Whether the reply failed: cut off, or an error from the upstream.
    /// Meaningful after [`Transcoder::finish`], for a client that did not
    /// stream; a streamed reply that failed ends without its closing event.
    pub fn failed(&self) -> bool {
        self.failed
    }

    /// Why the reply failed, as soon as it has: the upstream's own error, a
    /// stream that ended before the reply was whole, a finish reason or a
    /// [`Limits`] bound. Only a Responses reply says why; for the other
    /// dialects it is `None` whether or not the reply [`Transcoder::failed`].
    pub fn failure(&self) -> Option<&Failure> {
        self.failure.as_ref().or_else(|| match &self.mode {
            Mode::Convert(converter) => converter.failure(),
            _ => None,
        })
    }

    /// Reads the next bytes of the upstream's reply; returns what to send
    /// the client now.
    pub fn feed(&mut self, bytes: &[u8]) -> Bytes {
        if self.finished {
            return Bytes::new();
        }
        if matches!(self.mode, Mode::Passthrough) {
            return Bytes::copy_from_slice(bytes);
        }
        let mut out = String::new();
        for line in self.upstream_lines.push(bytes) {
            self.upstream_line(&line, &mut out);
        }
        self.check_lines(&mut out);
        Bytes::from(out)
    }

    /// Ends the reply if a line of the upstream's stream went over the limit.
    fn check_lines(&mut self, out: &mut String) {
        if self.failure.is_some()
            || !(self.upstream_lines.overflowed() || self.chat_lines.overflowed())
        {
            return;
        }
        let failure =
            Failure::limit("a line of the upstream's stream is longer than the limit allows");
        if let Mode::Convert(converter) = &mut self.mode {
            let events = converter.abort(failure.clone());
            if self.streaming {
                out.push_str(&events);
            }
        }
        self.failed = true;
        self.failure = Some(failure);
    }

    /// The end of the upstream's reply: returns the rest of the stream, or
    /// for a client that did not stream, the whole object.
    pub fn finish(&mut self) -> Bytes {
        if std::mem::replace(&mut self.finished, true) {
            return Bytes::new();
        }
        if matches!(self.mode, Mode::Passthrough) {
            return Bytes::new();
        }
        let mut out = String::new();
        if let Some(tail) = self.upstream_lines.finish() {
            self.upstream_line(&tail, &mut out);
        }
        self.check_lines(&mut out);
        // A reply that failed is not finished off: the Messages reader would
        // close it with the stop reason it had, as if it had completed.
        if self.failure.is_none() {
            if let Some(pre) = self.pre.as_mut() {
                let text = pre.finish();
                self.chat_text(&text, &mut out);
                if let Some(tail) = self.chat_lines.finish() {
                    self.chat_line(&tail, &mut out);
                }
            }
        }
        match &mut self.mode {
            Mode::Passthrough => {}
            Mode::Chat if self.streaming => {}
            Mode::Chat if self.failure.is_some() => {
                self.failed = true;
                if let Some(failure) = &self.failure {
                    out.push_str(&error_body(failure).to_string());
                }
            }
            Mode::Chat => {
                let pre = self
                    .pre
                    .as_ref()
                    .expect("the chat mode reads the Anthropic wire");
                let (failed, body) = match pre.error() {
                    Some(error) => (true, json!({ "error": error })),
                    None if !pre.finished() => (
                        true,
                        json!({ "error": {
                            "message": "the upstream closed the stream before finishing",
                            "type": "server_error",
                        } }),
                    ),
                    None => (false, pre.completion()),
                };
                self.failed |= failed;
                out.push_str(&body.to_string());
            }
            // A stream that failed ends as it is: the closing event would say
            // it completed.
            Mode::Convert(_) if self.streaming && self.failure.is_some() => {}
            Mode::Convert(converter) if self.streaming => out.push_str(&converter.finish()),
            Mode::Convert(converter) => {
                let body = match &self.failure {
                    Some(failure) if converter.failure().is_none() => error_body(failure),
                    _ => converter.fold(std::mem::take(&mut self.folded)),
                };
                self.failed |= converter.failed();
                out.push_str(&body.to_string());
            }
        }
        Bytes::from(out)
    }

    /// One line of the upstream's stream.
    fn upstream_line(&mut self, line: &str, out: &mut String) {
        if self.failure.is_some() {
            return;
        }
        match self.pre.as_mut() {
            Some(pre) => {
                let text = pre.line(line);
                self.chat_text(&text, out);
            }
            None => self.chat_line(line, out),
        }
    }

    /// Chat-completion SSE text the Anthropic reader wrote.
    fn chat_text(&mut self, text: &str, out: &mut String) {
        if matches!(self.mode, Mode::Chat) {
            if self.streaming {
                out.push_str(text);
            } else {
                for line in self.chat_lines.push(text.as_bytes()) {
                    self.folded.push(line);
                }
            }
            return;
        }
        for line in self.chat_lines.push(text.as_bytes()) {
            self.chat_line(&line, out);
        }
    }

    /// One line of chat-completion SSE.
    fn chat_line(&mut self, line: &str, out: &mut String) {
        match &mut self.mode {
            Mode::Convert(converter) if self.streaming => out.push_str(&converter.line(line)),
            Mode::Convert(_) => self.folded.push(line.to_string()),
            Mode::Chat | Mode::Passthrough => {}
        }
    }
}

/// A line buffer that holds what `limits` allows.
fn lines(limits: Option<Limits>) -> sse::LineBuffer {
    match limits {
        Some(limits) => sse::LineBuffer::with_limit(limits.line_bytes),
        None => sse::LineBuffer::new(),
    }
}

/// A reply translated whole.
#[derive(Clone, Debug)]
pub struct TranslatedResponse {
    /// False when the reply failed: it was cut off, or the upstream reported
    /// an error in-band. A caller answers with a 502, the body being the error.
    pub ok: bool,
    /// The reply as one JSON object in the client's dialect.
    pub body: Value,
    /// Why it failed, for a Responses reply ([`Transcoder::failure`]).
    pub failure: Option<Failure>,
}

/// Translates an upstream's whole reply `body` into the one JSON object a
/// `dialect_out` client that did not stream expects.
///
/// `body` is the stream the upstream sent, as [`translate_request`] asked for
/// it, or an OpenAI upstream's one `chat.completion` object (which is
/// replayed as a stream first). `reply` is what [`translate_request`]
/// returned.
///
/// An OpenAI chat client on an OpenAI upstream is handed the upstream's
/// completion as it is, and nothing else: an `{"error": ...}` object, a stream
/// or any other body is a failure, since there is no stream to fold it from.
pub fn translate_response(
    dialect_out: Dialect,
    upstream_wire: Wire,
    reply: &ReplyContext,
    body: &[u8],
) -> TranslatedResponse {
    if dialect_out == Dialect::OpenAi && upstream_wire == Wire::OpenAi {
        return whole_chat_completion(body);
    }
    let synthesized;
    let mut reply = std::borrow::Cow::Borrowed(reply);
    let body = match serde_json::from_slice::<Value>(body) {
        Ok(completion) if upstream_wire == Wire::OpenAi && completion.get("choices").is_some() => {
            synthesized = match completion_as_stream(&completion) {
                Ok(stream) => stream,
                Err(failure) => return failed_reply(failure),
            };
            // The lines of that stream are made here, as long as the
            // completion is; the body was bounded when it was read.
            if let Some(limits) = reply.limits {
                reply.to_mut().limits = Some(Limits {
                    line_bytes: usize::MAX,
                    ..limits
                });
            }
            synthesized.as_bytes()
        }
        _ => body,
    };
    let mut transcoder = Transcoder::new(dialect_out, upstream_wire, &reply, false);
    let mut out = transcoder.feed(body).to_vec();
    out.extend_from_slice(&transcoder.finish());
    let value = serde_json::from_slice(&out).unwrap_or(Value::Null);
    TranslatedResponse {
        ok: !transcoder.failed(),
        body: value,
        failure: transcoder.failure().cloned(),
    }
}

/// The reply of a failure that no converter has a form for: an error object.
fn error_body(failure: &Failure) -> Value {
    json!({ "error": { "message": failure.detail, "type": "server_error" } })
}

fn failed_reply(failure: Failure) -> TranslatedResponse {
    TranslatedResponse {
        ok: false,
        body: error_body(&failure),
        failure: Some(failure),
    }
}

/// What an upstream's `error` value says: its `message`, or all of it when it
/// has none.
fn error_detail(error: &Value) -> String {
    error
        .get("message")
        .and_then(Value::as_str)
        .map_or_else(|| error.to_string(), str::to_string)
}

/// An upstream's whole reply to a chat client that is handed it unchanged:
/// the completion, or why it is not one.
fn whole_chat_completion(body: &[u8]) -> TranslatedResponse {
    match serde_json::from_slice::<Value>(body) {
        Ok(value) if value.get("error").is_some_and(|error| !error.is_null()) => {
            let error = &value["error"];
            let detail = error_detail(error);
            TranslatedResponse {
                ok: false,
                body: value,
                failure: Some(Failure::upstream(detail)),
            }
        }
        Ok(value) if value.get("choices").is_some_and(Value::is_array) => TranslatedResponse {
            ok: true,
            body: value,
            failure: None,
        },
        _ => failed_reply(Failure::malformed(
            "the upstream's reply is not a chat completion",
        )),
    }
}

/// One chat completion replayed as the chat-completions stream that would
/// have made it: its text with its `logprobs`, then its tool calls, then the
/// finish reason and usage, then `[DONE]`. A tool call that is not an object
/// is a malformed reply.
fn completion_as_stream(completion: &Value) -> Result<String, Failure> {
    let chunk = |delta: Value, finish_reason: Value| {
        json!({
            "id": completion.get("id").cloned().unwrap_or(Value::Null),
            "model": completion.get("model").cloned().unwrap_or(Value::Null),
            "choices": [{ "index": 0, "delta": delta, "finish_reason": finish_reason }],
        })
    };
    let mut chunks = Vec::new();
    let choice = completion["choices"].as_array().and_then(|c| c.first());
    let message = choice.map(|c| &c["message"]).unwrap_or(&Value::Null);
    let mut text = json!({ "role": "assistant" });
    for key in [
        "reasoning_content",
        "reasoning",
        "thinking",
        "content",
        "refusal",
    ] {
        if let Some(value) = message.get(key).filter(|v| v.is_string()) {
            text[key] = value.clone();
        }
    }
    let mut text = chunk(text, Value::Null);
    if let Some(logprobs) = choice.and_then(|c| c.get("logprobs")) {
        text["choices"][0]["logprobs"] = logprobs.clone();
    }
    chunks.push(text);
    if let Some(calls) = message.get("tool_calls").and_then(Value::as_array) {
        let mut indexed = Vec::with_capacity(calls.len());
        for (index, call) in calls.iter().enumerate() {
            let mut call = call.clone();
            let Some(object) = call.as_object_mut() else {
                return Err(Failure::malformed(
                    "a tool call in the upstream's reply is not an object",
                ));
            };
            object.insert("index".to_string(), json!(index));
            indexed.push(call);
        }
        chunks.push(chunk(json!({ "tool_calls": indexed }), Value::Null));
    }
    let finish = choice
        .and_then(|c| c.get("finish_reason"))
        .cloned()
        .unwrap_or(Value::Null);
    let mut last = chunk(json!({}), finish);
    if let Some(usage) = completion.get("usage").filter(|u| u.is_object()) {
        last["usage"] = usage.clone();
    }
    chunks.push(last);
    let mut out: String = chunks.iter().map(|c| format!("data: {c}\n\n")).collect();
    out.push_str("data: [DONE]\n\n");
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every client dialect, on both upstream wires, builds a request for
    /// that wire's route.
    #[test]
    fn every_dialect_reaches_both_wires() {
        let bodies = [
            (
                Dialect::OpenAi,
                json!({ "model": "m", "messages": [{ "role": "user", "content": "hi" }] }),
            ),
            (Dialect::Responses, json!({ "model": "m", "input": "hi" })),
            (
                Dialect::Anthropic,
                json!({
                    "model": "m", "max_tokens": 8,
                    "messages": [{ "role": "user", "content": "hi" }]
                }),
            ),
            (
                Dialect::Gemini,
                json!({ "contents": [{ "role": "user", "parts": [{ "text": "hi" }] }] }),
            ),
            (
                Dialect::Ollama,
                json!({ "model": "m", "messages": [{ "role": "user", "content": "hi" }] }),
            ),
            (Dialect::Ollama, json!({ "model": "m", "prompt": "hi" })),
        ];
        for (dialect, body) in &bodies {
            for (wire, route) in [
                (Wire::OpenAi, "/v1/chat/completions"),
                (Wire::Anthropic, "/v1/messages"),
            ] {
                let t = translate_request(*dialect, wire, body, &Target::new("up")).unwrap();
                assert_eq!(t.route, route, "{dialect:?} on {wire:?}");
                assert_eq!(t.body["model"], "up", "{dialect:?} on {wire:?}");
                assert!(t.body["messages"].is_array(), "{dialect:?} on {wire:?}");
            }
        }
    }

    #[test]
    fn the_client_decides_whether_to_stream_unless_the_target_does() {
        let streamed = |dialect, body: Value, target: &Target| {
            translate_request(dialect, Wire::OpenAi, &body, target)
                .unwrap()
                .streaming
        };
        let plain = Target::new("up");
        assert!(!streamed(
            Dialect::Responses,
            json!({ "input": "x" }),
            &plain
        ));
        assert!(streamed(
            Dialect::Responses,
            json!({ "input": "x", "stream": true }),
            &plain
        ));
        // Ollama streams unless told not to.
        let ollama = json!({ "model": "m", "prompt": "x" });
        assert!(streamed(Dialect::Ollama, ollama.clone(), &plain));
        assert!(!streamed(
            Dialect::Ollama,
            json!({ "model": "m", "prompt": "x", "stream": false }),
            &plain
        ));
        assert!(!streamed(
            Dialect::Ollama,
            ollama,
            &Target::new("up").stream(false)
        ));
        let gemini = json!({ "contents": [{ "parts": [{ "text": "x" }] }] });
        assert!(!streamed(Dialect::Gemini, gemini.clone(), &plain));
        assert!(streamed(
            Dialect::Gemini,
            gemini,
            &Target::new("up").stream(true)
        ));
    }

    #[test]
    fn a_provider_gets_its_quirks_and_the_anthropic_wire_its_headers() {
        let body = json!({
            "model": "client", "reasoning_effort": "high", "top_k": 5,
            "messages": [{ "role": "user", "content": "hi" }],
        });
        let target = Target::new("o3").provider("openai");
        let t = translate_request(Dialect::OpenAi, Wire::OpenAi, &body, &target).unwrap();
        assert_eq!(t.body["reasoning_effort"], "high");
        assert!(t.body.get("top_k").is_none());
        assert_eq!(t.reply.model, "client");

        let target = Target::new("claude-sonnet-4-5")
            .provider("anthropic")
            .max_output(1000);
        let big = json!({ "model": "c", "max_tokens": 50_000,
            "messages": [{ "role": "user", "content": "hi" }] });
        let t = translate_request(Dialect::OpenAi, Wire::Anthropic, &big, &target).unwrap();
        assert_eq!(t.body["max_tokens"], 1000);
        assert!(t.headers.contains(&("anthropic-version", "2023-06-01")));
    }

    #[test]
    fn a_malformed_request_is_an_error() {
        let target = Target::new("up");
        assert!(translate_request(
            Dialect::Anthropic,
            Wire::OpenAi,
            &json!({ "model": "m" }),
            &target
        )
        .is_err());
        assert!(translate_request(
            Dialect::Ollama,
            Wire::OpenAi,
            &json!({ "model": "m", "prompt": "x", "think": 3 }),
            &target
        )
        .is_err());
    }

    /// Feeds `chunks` through a transcoder and returns what it wrote.
    fn transcode(
        dialect: Dialect,
        wire: Wire,
        reply: &ReplyContext,
        streaming: bool,
        chunks: &[&[u8]],
    ) -> (String, bool) {
        let mut transcoder = Transcoder::new(dialect, wire, reply, streaming);
        let mut out = Vec::new();
        for chunk in chunks {
            out.extend_from_slice(&transcoder.feed(chunk));
        }
        out.extend_from_slice(&transcoder.finish());
        (String::from_utf8(out).unwrap(), transcoder.failed())
    }

    /// `data:` with no space after the colon is the same line, in every dialect.
    #[test]
    fn a_data_line_needs_no_space_after_the_colon() {
        let reply = ReplyContext {
            model: "m".into(),
            request: json!({ "model": "m" }),
            ..ReplyContext::default()
        };
        let tight = SAMPLE_CHAT_STREAM.replace("data: ", "data:");
        for dialect in [
            Dialect::Ollama,
            Dialect::Gemini,
            Dialect::Anthropic,
            Dialect::Responses,
        ] {
            for streaming in [true, false] {
                let (out, failed) = transcode(
                    dialect,
                    Wire::OpenAi,
                    &reply,
                    streaming,
                    &[tight.as_bytes()],
                );
                assert!(
                    out.contains("Hi") && !failed,
                    "{dialect:?} {streaming}: {out}"
                );
            }
        }
    }

    /// Thinking that only the total has reaches every client of a provider
    /// known to count it there, and none as output where it is not known.
    #[test]
    fn a_translation_counts_thinking_as_its_provider_does() {
        let chat = json!({ "model": "m", "messages": [{ "role": "user", "content": "Hi" }] });
        let usage = json!({ "prompt_tokens": 11, "completion_tokens": 4, "total_tokens": 33 });
        let completion = json!({
            "choices": [{ "index": 0, "finish_reason": "stop",
                          "message": { "role": "assistant", "content": "Hi" } }],
            "usage": usage,
        });
        let stream = completion_as_stream(&completion).unwrap();
        for (provider, output) in [(None, 4), (Some("openai"), 4), (Some("google"), 22)] {
            let mut target = Target::new("m");
            target.provider = provider.map(str::to_string);
            let reply = translate_request(Dialect::OpenAi, Wire::OpenAi, &chat, &target)
                .unwrap()
                .reply;
            for dialect in [
                Dialect::Responses,
                Dialect::Anthropic,
                Dialect::Gemini,
                Dialect::Ollama,
            ] {
                let streamed =
                    transcode(dialect, Wire::OpenAi, &reply, true, &[stream.as_bytes()]).0;
                let whole = translate_response(
                    dialect,
                    Wire::OpenAi,
                    &reply,
                    completion.to_string().as_bytes(),
                );
                for (kind, text) in [
                    (dialect.content_type(true), streamed),
                    (dialect.content_type(false), whole.body.to_string()),
                ] {
                    let mut told = crate::usage::Decoder::new(dialect, Some(kind), false);
                    told.observe(text.as_bytes());
                    told.finish();
                    let tokens = told.tokens().unwrap();
                    let label = format!("{provider:?} {dialect:?} {text}");
                    assert_eq!((tokens.input, tokens.output), (11, output), "{label}");
                    // These two have a total, which keeps what was not placed.
                    if matches!(dialect, Dialect::Responses | Dialect::Gemini) {
                        assert_eq!(told.unexplained(), 22 - output, "{label}");
                    }
                }
            }
        }
    }

    /// The stream is read the same whatever way the network cut it.
    #[test]
    fn a_stream_split_anywhere_reads_the_same() {
        let reply = ReplyContext {
            model: "m".into(),
            request: json!({ "model": "m" }),
            ..ReplyContext::default()
        };
        let bytes = SAMPLE_CHAT_STREAM.as_bytes();
        for dialect in [
            Dialect::Responses,
            Dialect::Anthropic,
            Dialect::Gemini,
            Dialect::Ollama,
        ] {
            let whole = transcode(dialect, Wire::OpenAi, &reply, true, &[bytes]);
            assert!(!whole.0.is_empty(), "{dialect:?}");
            let singly: Vec<&[u8]> = bytes.chunks(7).collect();
            let split = transcode(dialect, Wire::OpenAi, &reply, true, &singly);
            // Ids and clocks differ; the shape is what matters.
            let shape = |text: &str| -> Vec<String> {
                text.lines()
                    .filter(|l| l.starts_with("event:"))
                    .map(str::to_string)
                    .collect()
            };
            assert_eq!(shape(&whole.0), shape(&split.0), "{dialect:?}");
            assert_eq!(
                whole.0.lines().count(),
                split.0.lines().count(),
                "{dialect:?}"
            );
        }
    }

    #[test]
    fn a_client_that_did_not_stream_gets_one_object() {
        let reply = ReplyContext {
            model: "m".into(),
            request: json!({ "model": "m" }),
            ..ReplyContext::default()
        };
        let bytes = SAMPLE_CHAT_STREAM.as_bytes();
        for (dialect, check) in [
            (Dialect::Responses, "/output/0/content/0/text"),
            (Dialect::Anthropic, "/content/0/text"),
            (Dialect::Gemini, "/candidates/0/content/parts/0/text"),
            (Dialect::Ollama, "/message/content"),
        ] {
            let (out, failed) = transcode(dialect, Wire::OpenAi, &reply, false, &[bytes]);
            assert!(!failed, "{dialect:?}");
            let object: Value = serde_json::from_str(&out).unwrap();
            assert_eq!(
                object.pointer(check),
                Some(&json!("Hi")),
                "{dialect:?}: {out}"
            );
        }
    }

    #[test]
    fn a_reply_cut_off_before_it_finished_has_failed() {
        let reply = ReplyContext {
            model: "m".into(),
            ..ReplyContext::default()
        };
        let cut = "data: {\"choices\":[{\"delta\":{\"content\":\"Hi\"}}]}\n\n";
        for dialect in [Dialect::Anthropic, Dialect::Gemini, Dialect::Ollama] {
            let (_, failed) = transcode(dialect, Wire::OpenAi, &reply, false, &[cut.as_bytes()]);
            assert!(failed, "{dialect:?}");
        }
    }

    /// A reply held whole is one JSON object even when a line went over the
    /// limit: the failure events of a stream are not mixed into it.
    #[test]
    fn a_line_over_the_limit_fails_a_whole_responses_reply_as_one_object() {
        let reply = ReplyContext {
            model: "m".into(),
            limits: Some(Limits {
                line_bytes: 64,
                tool_calls: 8,
                tool_argument_bytes: 1 << 10,
                output_bytes: 1 << 10,
            }),
            ..ReplyContext::default()
        };
        let long = format!("data: {{\"x\":\"{}\"}}\n\n", "y".repeat(200));
        let t = translate_response(Dialect::Responses, Wire::OpenAi, &reply, long.as_bytes());
        assert!(!t.ok);
        assert_eq!(t.failure.expect("a failure").kind, FailureKind::Limit);
        assert_eq!(t.body["status"], "failed", "{}", t.body);
    }

    /// A bound on a line fails the reply the moment the line is too long,
    /// wherever in the stream the cut falls, and the Responses client is told.
    #[test]
    fn a_line_over_the_limit_ends_a_responses_reply() {
        let limits = Limits {
            line_bytes: 64,
            tool_calls: 8,
            tool_argument_bytes: 1 << 10,
            output_bytes: 1 << 10,
        };
        let reply = ReplyContext {
            model: "m".into(),
            limits: Some(limits),
            ..ReplyContext::default()
        };
        let long = format!("data: {{\"x\":\"{}\"}}\n\n", "y".repeat(200));
        // In one chunk, and split across many.
        for chunks in [
            vec![long.as_bytes().to_vec()],
            long.as_bytes().chunks(7).map(<[u8]>::to_vec).collect(),
        ] {
            let mut transcoder = Transcoder::new(Dialect::Responses, Wire::OpenAi, &reply, true);
            let mut out = String::new();
            for chunk in &chunks {
                out.push_str(std::str::from_utf8(&transcoder.feed(chunk)).unwrap());
            }
            out.push_str(std::str::from_utf8(&transcoder.finish()).unwrap());
            assert!(out.contains("event: response.failed"), "{out}");
            assert!(!out.contains("response.completed"));
            let failure = transcoder.failure().expect("a failure");
            assert_eq!(failure.kind, FailureKind::Limit);
            assert!(transcoder.failed());
        }
        // A line within the bound is read as it always was.
        let mut transcoder = Transcoder::new(Dialect::Responses, Wire::OpenAi, &reply, true);
        let line = "data: {\"choices\":[{\"delta\":{\"content\":\"Hi\"}}]}\n\n";
        assert!(line.len() <= 64);
        transcoder.feed(line.as_bytes());
        assert!(transcoder.failure().is_none());
    }

    /// Why a whole reply failed travels with it, and a refusal in a whole
    /// completion is a refusal in the reply.
    #[test]
    fn a_whole_reply_says_why_it_failed_and_keeps_a_refusal() {
        let reply = ReplyContext {
            model: "m".into(),
            request: json!({}),
            ..ReplyContext::default()
        };
        let refused = json!({ "id": "c", "choices": [{
            "finish_reason": "stop",
            "message": { "content": null, "refusal": "I cannot." } }] });
        let t = translate_response(
            Dialect::Responses,
            Wire::OpenAi,
            &reply,
            refused.to_string().as_bytes(),
        );
        assert!(t.ok && t.failure.is_none());
        assert_eq!(
            t.body["output"][0]["content"],
            json!([{ "type": "refusal", "refusal": "I cannot." }])
        );
        let cut = json!({ "id": "c", "choices": [] });
        let t = translate_response(
            Dialect::Responses,
            Wire::OpenAi,
            &reply,
            cut.to_string().as_bytes(),
        );
        assert!(!t.ok);
        assert_eq!(t.failure.unwrap().kind, FailureKind::Malformed);
        assert_eq!(t.body["status"], "failed");
    }

    /// The stream made of a whole completion has lines as long as the
    /// completion, which is not the upstream's doing; the other bounds hold.
    #[test]
    fn a_whole_completion_is_not_held_to_the_line_limit() {
        let limits = Limits {
            line_bytes: 64,
            tool_calls: 8,
            tool_argument_bytes: 1 << 10,
            output_bytes: 1 << 10,
        };
        let reply = ReplyContext {
            model: "m".into(),
            request: json!({}),
            limits: Some(limits),
            ..ReplyContext::default()
        };
        let completion = |text: String| {
            json!({ "id": "c", "choices": [{
                "finish_reason": "stop", "message": { "content": text } }] })
            .to_string()
        };
        let long = completion("x".repeat(500));
        let t = translate_response(Dialect::Responses, Wire::OpenAi, &reply, long.as_bytes());
        assert!(t.ok, "{:?}", t.failure);
        assert_eq!(t.body["output"][0]["content"][0]["text"], "x".repeat(500));
        let too_long = completion("x".repeat(2000));
        let t = translate_response(
            Dialect::Responses,
            Wire::OpenAi,
            &reply,
            too_long.as_bytes(),
        );
        assert_eq!(t.failure.unwrap().kind, FailureKind::Limit);
    }

    #[test]
    fn an_openai_reply_on_an_openai_wire_passes_through() {
        let reply = ReplyContext::default();
        let (out, failed) = transcode(
            Dialect::OpenAi,
            Wire::OpenAi,
            &reply,
            true,
            &[b"data: {\"x\":1}\n\n", b"data: [DONE]\n\n"],
        );
        assert_eq!(out, "data: {\"x\":1}\n\ndata: [DONE]\n\n");
        assert!(!failed);
    }

    /// A Messages stream from an Anthropic-only provider, read as each
    /// dialect.
    #[test]
    fn an_anthropic_upstream_reaches_every_dialect() {
        let upstream = concat!(
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":3}}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,",
            "\"delta\":{\"type\":\"text_delta\",\"text\":\"Hi\"}}\n\n",
            "event: message_delta\n",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},",
            "\"usage\":{\"output_tokens\":1}}\n\n",
            "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
        );
        let reply = ReplyContext {
            model: "m".into(),
            request: json!({ "model": "m" }),
            ..ReplyContext::default()
        };
        for (dialect, check) in [
            (Dialect::OpenAi, "/choices/0/message/content"),
            (Dialect::Responses, "/output/0/content/0/text"),
            (Dialect::Anthropic, "/content/0/text"),
            (Dialect::Gemini, "/candidates/0/content/parts/0/text"),
            (Dialect::Ollama, "/message/content"),
        ] {
            let (out, failed) = transcode(
                dialect,
                Wire::Anthropic,
                &reply,
                false,
                &[upstream.as_bytes()],
            );
            assert!(!failed, "{dialect:?}: {out}");
            let object: Value = serde_json::from_str(&out).unwrap();
            assert_eq!(
                object.pointer(check),
                Some(&json!("Hi")),
                "{dialect:?}: {out}"
            );
        }
        let (_, failed) = transcode(
            Dialect::OpenAi,
            Wire::Anthropic,
            &reply,
            false,
            &[b"event: message_start\ndata: {\"type\":\"message_start\"}\n\n"],
        );
        assert!(failed);
    }

    #[test]
    fn a_whole_chat_completion_is_translated_too() {
        let completion = json!({
            "id": "c1", "model": "m",
            "choices": [{
                "index": 0, "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant", "content": "ok",
                    "tool_calls": [{
                        "id": "call_1", "type": "function",
                        "function": { "name": "f", "arguments": "{\"a\":1}" }
                    }]
                }
            }],
            "usage": { "prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7 }
        });
        let reply = ReplyContext {
            model: "m".into(),
            ..ReplyContext::default()
        };
        let bytes = serde_json::to_vec(&completion).unwrap();
        let message = translate_response(Dialect::Anthropic, Wire::OpenAi, &reply, &bytes);
        assert!(message.ok, "{}", message.body);
        assert_eq!(message.body["content"][0]["text"], "ok", "{}", message.body);
        assert_eq!(message.body["content"][1]["type"], "tool_use");
        assert_eq!(message.body["content"][1]["input"], json!({ "a": 1 }));
        assert_eq!(message.body["stop_reason"], "tool_use");
        assert_eq!(message.body["usage"]["output_tokens"], 2);

        let same = translate_response(Dialect::OpenAi, Wire::OpenAi, &reply, &bytes);
        assert_eq!(same.body, completion);
    }

    /// An `/api/generate` request that would be answered from the prompt
    /// alone is refused, as the daemon refuses it.
    #[test]
    fn an_ollama_generate_option_the_adapter_cannot_render_is_refused() {
        let target = Target::new("up");
        for extra in [
            json!({ "suffix": "tail" }),
            json!({ "template": "{{ .Prompt }}" }),
            json!({ "raw": true }),
        ] {
            let mut body = json!({ "model": "m", "prompt": "prefix" });
            body.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            let err = translate_request(Dialect::Ollama, Wire::OpenAi, &body, &target).unwrap_err();
            assert!(err.to_string().contains("/api/generate"), "{err}");
        }
        let ok = json!({ "model": "m", "prompt": "prefix", "raw": false, "suffix": "" });
        assert!(translate_request(Dialect::Ollama, Wire::OpenAi, &ok, &target).is_ok());
    }

    /// An Ollama request's `top_logprobs` reaches the reply, and one out of
    /// range is refused, `logprobs` or not.
    #[test]
    fn an_ollama_top_logprobs_is_checked_and_shapes_the_reply() {
        let target = Target::new("up");
        for route in [json!({ "messages": [] }), json!({ "prompt": "hi" })] {
            let translate = |top_logprobs: i64, logprobs: bool| {
                let mut body = route.clone();
                body["model"] = json!("m");
                body["logprobs"] = json!(logprobs);
                body["top_logprobs"] = json!(top_logprobs);
                translate_request(Dialect::Ollama, Wire::OpenAi, &body, &target)
            };
            for bad in [-1, 21] {
                for logprobs in [true, false] {
                    let err = translate(bad, logprobs).unwrap_err();
                    assert_eq!(err.to_string(), "top_logprobs must be between 0 and 20");
                }
            }
            for (top_logprobs, listed) in [(0, false), (1, true), (20, true)] {
                let translated = translate(top_logprobs, true).unwrap();
                // The engine is asked for at least one, and sends as many.
                let asked = top_logprobs.max(1);
                assert_eq!(translated.body["top_logprobs"], asked);
                let alternatives: Vec<Value> = (0..asked)
                    .map(|i| json!({ "token": format!("t{i}"), "logprob": -0.5 - i as f64 }))
                    .collect();
                let mut transcoder =
                    Transcoder::new(Dialect::Ollama, Wire::OpenAi, &translated.reply, true);
                let piece = json!({ "choices": [{ "delta": { "content": "Hi" }, "logprobs": { "content": [{
                    "token": "Hi", "logprob": -0.5, "top_logprobs": alternatives
                }] } }] });
                let line = transcoder.feed(format!("data: {piece}\n\n").as_bytes());
                let line: Value = serde_json::from_slice(&line).unwrap();
                let token = &line["logprobs"][0];
                assert_eq!(token["logprob"], -0.5, "{line}");
                let expected = listed.then(|| json!(alternatives));
                assert_eq!(token.get("top_logprobs"), expected.as_ref(), "{line}");
            }
        }
    }

    /// A whole completion keeps its `logprobs` for an Ollama request on
    /// either endpoint, as a stream does.
    #[test]
    fn a_whole_completion_keeps_its_logprobs_for_ollama() {
        let target = Target::new("up");
        let completion = json!({ "choices": [{
            "finish_reason": "stop",
            "message": { "role": "assistant", "content": "Hi" },
            "logprobs": { "content": [{ "token": "Hi", "logprob": -0.5,
                "top_logprobs": [{ "token": "Hi", "logprob": -0.5 }] }] }
        }] });
        let bytes = completion.to_string();
        for route in [json!({ "messages": [] }), json!({ "prompt": "hi" })] {
            let mut body = route;
            body["model"] = json!("m");
            body["logprobs"] = json!(true);
            body["top_logprobs"] = json!(1);
            let reply = translate_request(Dialect::Ollama, Wire::OpenAi, &body, &target)
                .unwrap()
                .reply;
            let t = translate_response(Dialect::Ollama, Wire::OpenAi, &reply, bytes.as_bytes());
            assert!(t.ok, "{}", t.body);
            assert_eq!(
                t.body["logprobs"],
                json!([{ "token": "Hi", "logprob": -0.5,
                    "top_logprobs": [{ "token": "Hi", "logprob": -0.5 }] }]),
                "{}",
                t.body
            );
        }
    }

    /// A chat request that is not an object is an error to answer, not a
    /// panic.
    #[test]
    fn a_chat_request_that_is_not_an_object_is_an_error() {
        let target = Target::new("up").provider("openai");
        for body in [json!([]), json!("hi"), json!(null), json!(3)] {
            for wire in [Wire::OpenAi, Wire::Anthropic] {
                let err = translate_request(Dialect::OpenAi, wire, &body, &target).unwrap_err();
                assert!(err.to_string().contains("JSON object"), "{err}");
            }
        }
    }

    /// The target's `stream` is the flag of the request a chat client's
    /// upstream gets, so the reply is the kind the client is told it is.
    #[test]
    fn a_stream_override_reaches_the_upstream_chat_request() {
        let messages = json!([{ "role": "user", "content": "hi" }]);
        let sent = |body: Value, target: &Target| {
            translate_request(Dialect::OpenAi, Wire::OpenAi, &body, target).unwrap()
        };
        let streaming = json!({
            "model": "m", "messages": messages, "stream": true,
            "stream_options": { "include_usage": true },
        });
        let t = sent(streaming.clone(), &Target::new("up").stream(false));
        assert!(!t.streaming);
        assert_eq!(t.body["stream"], false);
        assert!(t.body.get("stream_options").is_none());

        let plain = json!({ "model": "m", "messages": messages });
        let t = sent(plain, &Target::new("up").stream(true));
        assert!(t.streaming);
        assert_eq!(t.body["stream"], true);

        // No override: the request goes as the client wrote it.
        let t = sent(streaming.clone(), &Target::new("up"));
        assert!(t.streaming);
        assert_eq!(t.body["stream"], true);
        assert_eq!(t.body["stream_options"], json!({ "include_usage": true }));

        // Another dialect's upstream request streams whatever the client chose.
        let ollama = json!({ "model": "m", "prompt": "x", "stream": false });
        let t =
            translate_request(Dialect::Ollama, Wire::OpenAi, &ollama, &Target::new("up")).unwrap();
        assert!(!t.streaming);
        assert_eq!(t.body["stream"], true);
    }

    /// A line over the limit ends the reply as a failure: no dialect then
    /// writes the closing chunk that says it completed, and a whole reply is
    /// the error.
    #[test]
    fn a_line_over_the_limit_never_ends_a_reply_as_complete() {
        let reply = ReplyContext {
            model: "m".into(),
            request: json!({}),
            limits: Some(Limits {
                line_bytes: 80,
                tool_calls: 8,
                tool_argument_bytes: 1 << 10,
                output_bytes: 1 << 10,
            }),
            ..ReplyContext::default()
        };
        let finish =
            "data: {\"choices\":[{\"delta\":{\"content\":\"Hi\"},\"finish_reason\":\"stop\"}]}\n\n";
        assert!(finish.len() < 80);
        let long = format!("data: {{\"usage\":{{\"x\":\"{}\"}}}}\n\n", "y".repeat(200));
        let stream = [finish, long.as_str()].concat();
        // What each dialect closes a reply with; Gemini has no closing event.
        for (dialect, closing) in [
            (Dialect::Ollama, Some("\"done\":true")),
            (Dialect::Anthropic, Some("message_stop")),
            (Dialect::Gemini, None),
        ] {
            let (out, failed) =
                transcode(dialect, Wire::OpenAi, &reply, true, &[stream.as_bytes()]);
            assert!(failed, "{dialect:?}");
            if let Some(closing) = closing {
                assert!(!out.contains(closing), "{dialect:?}: {out}");
            }

            let (out, failed) =
                transcode(dialect, Wire::OpenAi, &reply, false, &[stream.as_bytes()]);
            assert!(failed, "{dialect:?}");
            let object: Value = serde_json::from_str(&out).unwrap();
            assert!(object.get("error").is_some(), "{dialect:?}: {out}");
        }
    }

    /// JSON mode without a schema is also asked for in the prompt, of a
    /// provider and for the dialects whose clients do not know OpenAI's rule.
    #[test]
    fn json_mode_from_gemini_and_ollama_is_asked_of_a_provider_in_the_prompt() {
        let text = "List three colors";
        let messages = json!([{ "role": "user", "content": text }]);
        let object = json!({ "type": "json_object" });
        for (dialect, body, asked) in [
            (
                Dialect::Gemini,
                json!({
                    "contents": [{ "role": "user", "parts": [{ "text": text }] }],
                    "generationConfig": { "responseMimeType": "application/json" },
                }),
                true,
            ),
            (
                Dialect::Ollama,
                json!({ "model": "m", "messages": messages, "format": "json" }),
                true,
            ),
            (
                Dialect::Ollama,
                json!({ "model": "m", "prompt": text, "format": "json" }),
                true,
            ),
            (
                Dialect::OpenAi,
                json!({ "model": "m", "messages": messages, "response_format": object }),
                false,
            ),
            (
                Dialect::Responses,
                json!({ "model": "m", "input": text, "text": { "format": object } }),
                false,
            ),
        ] {
            let sent = |wire: Wire, target: &Target| {
                translate_request(dialect, wire, &body, target)
                    .unwrap()
                    .body
            };
            let hosted = Target::new("up").provider("groq");
            let chat = sent(Wire::OpenAi, &hosted);
            assert_eq!(chat["response_format"], object, "{body}");
            assert_eq!(chat["messages"][0]["role"] == "system", asked, "{chat}");
            let claude = sent(Wire::Anthropic, &Target::new("up").provider("anthropic"));
            assert_eq!(claude.get("system").is_some(), asked, "{claude}");
            let local = sent(Wire::OpenAi, &Target::new("up"));
            assert_eq!(local["messages"][0]["role"], "user", "{local}");
        }
    }

    /// The request shapes `agy` was observed to send to a Gemini endpoint
    /// (`streamGenerateContent?alt=sse`): the effort control's level, and
    /// with none chosen a dynamic budget. The level reaches the upstream as
    /// its reasoning effort, whichever wire it speaks.
    #[test]
    fn an_agy_effort_level_reaches_the_upstream() {
        let request = |config: Value| {
            json!({
                "contents": [{ "role": "user", "parts": [{ "text": "say hi" }] }],
                "generationConfig": { "maxOutputTokens": 4096, "thinkingConfig": config },
            })
        };
        let translate = |wire: Wire, target: Target, config: Value| {
            translate_request(Dialect::Gemini, wire, &request(config), &target)
                .unwrap()
                .body
        };
        let hosted = || Target::new("some-model").provider("openrouter");
        for (sent, level) in [
            ("LOW", "low"),
            ("MEDIUM", "medium"),
            ("HIGH", "high"),
            ("XHIGH", "xhigh"),
            ("MAX", "max"),
        ] {
            let config = json!({ "includeThoughts": true, "thinkingLevel": sent });
            let body = translate(Wire::OpenAi, hosted(), config.clone());
            assert_eq!(body["reasoning_effort"], level, "{sent}");
            assert!(body.get("chat_template_kwargs").is_none(), "{sent}");
            // A local engine reads it from its template instead.
            let local = translate(Wire::OpenAi, Target::new("m"), config);
            assert_eq!(
                local["chat_template_kwargs"],
                json!({ "enable_thinking": true, "reasoning_effort": level }),
                "{sent}"
            );
        }
        // The default session asks for no level.
        let dynamic = json!({ "includeThoughts": true, "thinkingBudget": -1 });
        let body = translate(Wire::OpenAi, hosted(), dynamic.clone());
        assert!(body.get("reasoning_effort").is_none());
        assert!(body.get("chat_template_kwargs").is_none());
        let body = translate(Wire::OpenAi, Target::new("m"), dynamic);
        assert!(body.get("chat_template_kwargs").is_none());
        // On the Anthropic wire the level becomes the model's thinking.
        let target = Target::new("claude-sonnet-4-5")
            .provider("anthropic")
            .max_output(16_000);
        let high = json!({ "includeThoughts": true, "thinkingLevel": "HIGH" });
        let body = translate(Wire::Anthropic, target, high);
        assert_eq!(body["thinking"]["type"], "enabled");
    }

    /// The same on the Anthropic wire: the Messages reader would close a
    /// reply that had its stop reason with `[DONE]` or a completion, so a
    /// reply that went over the limit is not finished off at all.
    #[test]
    fn a_line_over_the_limit_does_not_finish_an_anthropic_upstream_reply() {
        let reply = ReplyContext {
            model: "m".into(),
            request: json!({}),
            limits: Some(Limits {
                line_bytes: 200,
                tool_calls: 8,
                tool_argument_bytes: 1 << 10,
                output_bytes: 1 << 10,
            }),
            ..ReplyContext::default()
        };
        let stream = [
            concat!(
                "event: message_start\n",
                "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":3}}}\n\n",
                "event: content_block_delta\n",
                "data: {\"type\":\"content_block_delta\",\"index\":0,",
                "\"delta\":{\"type\":\"text_delta\",\"text\":\"Hi\"}}\n\n",
                "event: message_delta\n",
                "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},",
                "\"usage\":{\"output_tokens\":1}}\n\n",
            ),
            format!("data: {{\"x\":\"{}\"}}\n\n", "y".repeat(400)).as_str(),
        ]
        .concat();
        let (out, failed) = transcode(
            Dialect::OpenAi,
            Wire::Anthropic,
            &reply,
            true,
            &[stream.as_bytes()],
        );
        assert!(failed);
        assert!(!out.contains("[DONE]"), "{out}");
        let (out, failed) = transcode(
            Dialect::OpenAi,
            Wire::Anthropic,
            &reply,
            false,
            &[stream.as_bytes()],
        );
        assert!(failed);
        let object: Value = serde_json::from_str(&out).unwrap();
        assert!(object.get("error").is_some(), "{out}");
        assert!(object.get("choices").is_none(), "{out}");
        let (out, failed) = transcode(
            Dialect::Ollama,
            Wire::Anthropic,
            &reply,
            true,
            &[stream.as_bytes()],
        );
        assert!(failed);
        assert!(!out.contains("\"done\":true"), "{out}");
    }

    /// An OpenAI chat client on an OpenAI upstream gets a completion as it
    /// is; an in-band error, a stream or anything else is a failure.
    #[test]
    fn a_whole_reply_for_a_chat_client_is_a_completion_or_a_failure() {
        let reply = ReplyContext::default();
        let run =
            |body: &str| translate_response(Dialect::OpenAi, Wire::OpenAi, &reply, body.as_bytes());

        let error = run(r#"{"error":{"message":"overloaded","type":"server_error"}}"#);
        assert!(!error.ok);
        assert_eq!(error.body["error"]["message"], "overloaded");
        assert_eq!(error.failure.unwrap().kind, FailureKind::Upstream);

        let stream = run("data: {\"choices\":[]}\n\ndata: [DONE]\n\n");
        assert!(!stream.ok);
        assert_eq!(stream.failure.unwrap().kind, FailureKind::Malformed);
        assert!(stream.body["error"]["message"].is_string());

        assert!(!run("").ok);
        assert!(!run("{}").ok);

        // A null error is none, and the completion is kept whole.
        let whole = run(r#"{"error":null,"choices":[{"message":{"content":"Hi"}}]}"#);
        assert!(whole.ok && whole.failure.is_none());
        assert_eq!(whole.body["choices"][0]["message"]["content"], "Hi");
    }

    /// A tool call that is not an object is a malformed reply on a translated
    /// route, and passes through where nothing is translated.
    #[test]
    fn a_tool_call_that_is_not_an_object_is_a_malformed_reply() {
        let completion = json!({ "id": "c", "choices": [{
            "finish_reason": "tool_calls",
            "message": { "content": null, "tool_calls": ["bad"] } }] });
        let bytes = completion.to_string();
        let reply = ReplyContext {
            model: "m".into(),
            request: json!({}),
            ..ReplyContext::default()
        };
        for dialect in [
            Dialect::Responses,
            Dialect::Anthropic,
            Dialect::Gemini,
            Dialect::Ollama,
        ] {
            let t = translate_response(dialect, Wire::OpenAi, &reply, bytes.as_bytes());
            assert!(!t.ok, "{dialect:?}");
            assert_eq!(
                t.failure.unwrap().kind,
                FailureKind::Malformed,
                "{dialect:?}"
            );
        }
        let t = translate_response(Dialect::OpenAi, Wire::OpenAi, &reply, bytes.as_bytes());
        assert!(t.ok);
        assert_eq!(t.body, completion);
    }

    #[test]
    fn content_types_follow_the_dialect_and_the_mode() {
        assert_eq!(Dialect::Ollama.content_type(true), "application/x-ndjson");
        assert_eq!(Dialect::Responses.content_type(true), "text/event-stream");
        assert_eq!(Dialect::Gemini.content_type(false), "application/json");
    }
}
