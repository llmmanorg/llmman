//! The Ollama dialect: `/api/chat` and `/api/generate` requests onto a chat
//! completion, and a chat-completions stream back into Ollama's chunks.

use std::time::{Duration, Instant};

use super::sse::{data_payload, oai_chunk_to_content, RawContentExtractor};
use super::types::*;

/// One SSE line as an Ollama chunk's worth of change. `done` is set once per
/// reply, on the chunk that carries the tool calls, `done_reason` and metrics.
#[derive(Default, Debug)]
pub struct OllamaDelta {
    pub content: String,
    pub thinking: Option<String>,
    pub tool_calls: Option<Vec<OllamaToolCall>>,
    /// The tokens this line's piece of the reply carried, if it carried any.
    pub logprobs: Option<Vec<TokenLogprob>>,
    pub done: bool,
    pub done_reason: Option<String>,
    pub metrics: OllamaMetrics,
}

/// Decode state spanning one reply. An OpenAI stream ends with a finish
/// chunk, a choiceless usage chunk and `[DONE]` (llama-server puts usage on
/// the finish chunk); Ollama sends one `done` chunk with everything, so the
/// finish is held until `[DONE]` or [`OllamaLineDecoder::finish`].
pub struct OllamaLineDecoder {
    pub tool_calls_acc: std::cell::RefCell<std::collections::BTreeMap<usize, ToolCallAccumulator>>,
    pub content_extractor: std::cell::RefCell<RawContentExtractor>,
    pub finish_reason: std::cell::RefCell<Option<String>>,
    pub usage: std::cell::Cell<Option<OAIUsage>>,
    pub timings: std::cell::Cell<Option<LlamaTimings>>,
    pub done_sent: std::cell::Cell<bool>,
    /// The upstream reported an error: nothing after it is a completion.
    pub error: std::cell::RefCell<Option<String>>,
    /// For `total_duration` and `load_duration`.
    pub started: Instant,
    pub load_duration: Duration,
    /// The provider counts thinking in the total alone
    /// ([`OllamaLineDecoder::provider`]).
    pub thinking_apart: bool,
}

impl OllamaLineDecoder {
    pub fn new(started: Instant, load_duration: Duration) -> Self {
        Self {
            tool_calls_acc: std::cell::RefCell::new(std::collections::BTreeMap::new()),
            content_extractor: std::cell::RefCell::new(RawContentExtractor::new()),
            finish_reason: std::cell::RefCell::new(None),
            usage: std::cell::Cell::new(None),
            timings: std::cell::Cell::new(None),
            done_sent: std::cell::Cell::new(false),
            error: std::cell::RefCell::new(None),
            started,
            load_duration,
            thinking_apart: false,
        }
    }

    /// The provider whose reply this is, if known: some count thinking in
    /// the total alone ([`super::ReplyContext::provider`]).
    pub fn provider(mut self, provider: Option<&str>) -> Self {
        self.thinking_apart = provider.is_some_and(super::openai::leaves_thinking_out);
        self
    }

    /// Error message reported by the upstream, if any.
    pub fn error(&self) -> Option<String> {
        self.error.borrow().clone()
    }

    /// `None` for a line that is no SSE payload or has nothing to relay yet.
    pub fn decode(&self, line: &str) -> Option<OllamaDelta> {
        let payload = data_payload(line)?;
        if self.error.borrow().is_some() {
            return None;
        }
        accumulate_tool_call_deltas(payload, &self.tool_calls_acc);
        let mut logprobs = None;
        if let Ok(chunk) = serde_json::from_str::<OAIChunk>(payload) {
            if let Some(error) = chunk.error.as_ref().filter(|error| !error.is_null()) {
                if !self.done_sent.get() {
                    *self.error.borrow_mut() = Some(super::error_detail(error));
                }
                return None;
            }
            if let Some(usage) = chunk.usage {
                self.usage.set(Some(usage));
            }
            if let Some(timings) = chunk.timings {
                self.timings.set(Some(timings));
            }
            logprobs = chunk.choices.into_iter().next().and_then(token_logprobs);
        }
        let (content, thinking, finish) = oai_chunk_to_content(payload)?;
        let (content, thinking) = self
            .content_extractor
            .borrow_mut()
            .process(content, thinking);
        // `[DONE]` (an empty reason) after a finish chunk is the done chunk.
        let done = match finish {
            Some(reason) if reason.is_empty() => self.finish_reason.borrow().is_some(),
            Some(reason) => {
                *self.finish_reason.borrow_mut() = Some(reason);
                false
            }
            None => false,
        };
        let mut delta = if done {
            self.done_delta(content, thinking)
        } else {
            OllamaDelta {
                content,
                thinking,
                ..Default::default()
            }
        };
        delta.logprobs = logprobs;
        Some(delta)
    }

    /// The end of the stream without `[DONE]`: the done chunk if a finish
    /// reason was seen, else nothing, as for a stream that reported an error.
    pub fn finish(&self) -> Option<OllamaDelta> {
        if self.error.borrow().is_some() || self.finish_reason.borrow().is_none() {
            return None;
        }
        (!self.done_sent.get()).then(|| self.done_delta(String::new(), None))
    }

    pub fn done_delta(&self, mut content: String, thinking: Option<String>) -> OllamaDelta {
        if self.done_sent.replace(true) {
            return OllamaDelta {
                content,
                thinking,
                ..Default::default()
            };
        }
        content.push_str(&self.content_extractor.borrow_mut().flush());
        let drained = std::mem::take(&mut *self.tool_calls_acc.borrow_mut());
        let reason = self.finish_reason.borrow().clone().unwrap_or_default();
        OllamaDelta {
            content,
            thinking,
            tool_calls: finalize_tool_calls(&drained),
            logprobs: None,
            done: true,
            done_reason: Some(ollama_done_reason(&reason)),
            metrics: self.metrics(),
        }
    }

    pub fn metrics(&self) -> OllamaMetrics {
        let ns = |ms: f64| (ms * 1_000_000.0) as u64;
        let usage = self.usage.get();
        let timings = self.timings.get();
        let total = self.started.elapsed();
        // `prompt_eval_count` is the whole prompt, cached prefix included;
        // llama-server's `prompt_n` is not, so `cache_n` is added back.
        let cached = usage.map(|u| {
            let details = &u.prompt_tokens_details;
            let read = details.cached_tokens.unwrap_or(0).min(u.prompt_tokens);
            let written = details
                .cache_write_tokens
                .unwrap_or(0)
                .min(u.prompt_tokens - read);
            (
                u.prompt_tokens,
                details.cached_tokens.map(|_| read),
                written,
            )
        });
        OllamaMetrics {
            total_duration: Some(total.as_nanos() as u64),
            load_duration: Some(self.load_duration.as_nanos() as u64),
            prompt_eval_count: timings
                .map(|t| t.prompt_n.saturating_add(t.cache_n.unwrap_or(0)))
                .or(cached.map(|c| c.0)),
            prompt_eval_cached_count: timings.and_then(|t| t.cache_n).or(cached.and_then(|c| c.1)),
            prompt_eval_cache_write_count: cached.map(|c| c.2).filter(|&n| n > 0),
            prompt_eval_duration: timings.map(|t| ns(t.prompt_ms)),
            eval_count: timings
                .map(|t| t.predicted_n)
                .or(usage.map(|u| u.output(self.thinking_apart).output)),
            // Only the backend can time generation apart from the prompt.
            eval_duration: timings.map(|t| ns(t.predicted_ms)),
        }
    }
}

/// The tokens of a streamed choice's `logprobs.content`, in Ollama's shape:
/// `None` for a piece without any, or with a list that does not read as one.
fn token_logprobs(choice: OAIChunkChoice) -> Option<Vec<TokenLogprob>> {
    #[derive(serde::Deserialize)]
    struct Logprobs {
        content: Vec<TokenLogprob>,
    }
    let logprobs: Logprobs = serde_json::from_str(choice.logprobs?.get()).ok()?;
    (!logprobs.content.is_empty()).then_some(logprobs.content)
}

/// A reply's `logprobs` for a request's `top_logprobs`: without one, or with
/// `0`, each token comes alone, as in Ollama. The engine is asked for one
/// all the same, which is dropped here.
pub fn reply_logprobs(
    mut logprobs: Option<Vec<TokenLogprob>>,
    top_logprobs: Option<i64>,
) -> Option<Vec<TokenLogprob>> {
    if top_logprobs.unwrap_or(0) == 0 {
        for token in logprobs.iter_mut().flatten() {
            token.top_logprobs.clear();
        }
    }
    logprobs
}

/// Ollama's `done_reason`: `length` or `stop`, a tool-calling turn included.
pub fn ollama_done_reason(finish_reason: &str) -> String {
    match finish_reason {
        "length" => "length".to_string(),
        _ => "stop".to_string(),
    }
}

/// A reply accumulated into the one object a non-streaming request gets;
/// `done` stays false if the upstream never finished.
#[derive(Default)]
pub struct OllamaFold {
    pub content: String,
    pub thinking: Option<String>,
    pub tool_calls: Option<Vec<OllamaToolCall>>,
    /// Every line's tokens, in order.
    pub logprobs: Option<Vec<TokenLogprob>>,
    pub done: bool,
    pub done_reason: Option<String>,
    pub metrics: OllamaMetrics,
}

impl OllamaFold {
    pub fn push(&mut self, delta: OllamaDelta) {
        self.content.push_str(&delta.content);
        if let Some(t) = delta.thinking {
            self.thinking.get_or_insert_with(String::new).push_str(&t);
        }
        if let Some(tokens) = delta.logprobs {
            self.logprobs.get_or_insert_with(Vec::new).extend(tokens);
        }
        if delta.done {
            self.tool_calls = delta.tool_calls;
            self.done = true;
            self.done_reason = delta.done_reason;
            self.metrics = delta.metrics;
        }
    }

    /// The done chunk this fold stands for.
    pub fn into_delta(self) -> OllamaDelta {
        OllamaDelta {
            content: self.content,
            thinking: self.thinking,
            tool_calls: self.tool_calls,
            logprobs: self.logprobs,
            done: true,
            done_reason: self.done_reason,
            metrics: self.metrics,
        }
    }
}

/// Folds lines through a fresh decoder.
pub fn fold_ollama_lines<I: IntoIterator<Item = String>>(lines: I) -> OllamaFold {
    let decoder = OllamaLineDecoder::new(Instant::now(), Duration::ZERO);
    let mut fold = OllamaFold::default();
    for line in lines {
        if let Some(delta) = decoder.decode(&line) {
            fold.push(delta);
        }
    }
    if let Some(delta) = decoder.finish() {
        fold.push(delta);
    }
    fold
}

/// Which Ollama endpoint's chunks a reply is built into.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Endpoint {
    /// `/api/chat`: the text is `message.content`.
    Chat,
    /// `/api/generate`: the text is `response`.
    Generate,
}

/// Translates a chat-completion SSE stream into Ollama's NDJSON chunks, or
/// folds it into the one object a `stream: false` caller gets.
pub struct StreamConverter {
    decoder: OllamaLineDecoder,
    endpoint: Endpoint,
    model: String,
    top_logprobs: Option<i64>,
    failed: bool,
    error_sent: bool,
}

impl StreamConverter {
    /// `model` is the name the client asked for, echoed into every chunk.
    pub fn new(endpoint: Endpoint, model: &str) -> Self {
        Self {
            decoder: OllamaLineDecoder::new(Instant::now(), Duration::ZERO),
            endpoint,
            model: model.to_string(),
            top_logprobs: None,
            failed: false,
            error_sent: false,
        }
    }

    /// The request's `top_logprobs`, for [`reply_logprobs`].
    pub fn top_logprobs(mut self, top_logprobs: Option<i64>) -> Self {
        self.top_logprobs = top_logprobs;
        self
    }

    /// The provider whose reply this is ([`OllamaLineDecoder::provider`]).
    pub fn provider(mut self, provider: Option<&str>) -> Self {
        self.decoder = self.decoder.provider(provider);
        self
    }

    fn chunk(&self, delta: OllamaDelta) -> serde_json::Value {
        let created_at = super::ids::now_rfc3339();
        let logprobs = reply_logprobs(delta.logprobs, self.top_logprobs);
        let chunk = match self.endpoint {
            Endpoint::Chat => serde_json::to_value(OllamaChatChunk {
                model: self.model.clone(),
                created_at,
                message: OllamaMessage {
                    role: "assistant".into(),
                    content: delta.content,
                    thinking: delta.thinking,
                    tool_calls: delta.tool_calls,
                    ..Default::default()
                },
                done: delta.done,
                done_reason: delta.done_reason,
                logprobs,
                metrics: delta.metrics,
            }),
            Endpoint::Generate => serde_json::to_value(OllamaGenerateChunk {
                model: self.model.clone(),
                created_at,
                response: delta.content,
                thinking: delta.thinking,
                done: delta.done,
                done_reason: delta.done_reason,
                logprobs,
                metrics: delta.metrics,
            }),
        };
        chunk.unwrap_or_default()
    }

    fn ndjson(&self, delta: Option<OllamaDelta>) -> String {
        delta
            .map(|delta| self.chunk(delta).to_string() + "\n")
            .unwrap_or_default()
    }

    /// Translates one upstream SSE line, line ending already stripped.
    pub fn line(&mut self, line: &str) -> String {
        if self.error_sent {
            return String::new();
        }
        let delta = self.decoder.decode(line);
        if let Some(err) = self.decoder.error() {
            self.error_sent = true;
            return serde_json::json!({ "error": err }).to_string() + "\n";
        }
        self.ndjson(delta)
    }

    /// End of the stream: the `done` chunk if it ended without `[DONE]` after
    /// a finish reason, else nothing.
    pub fn finish(&mut self) -> String {
        if self.error_sent {
            return String::new();
        }
        self.ndjson(self.decoder.finish())
    }

    /// Whether the last [`StreamConverter::fold`] failed: cut off, or an
    /// upstream error.
    pub fn failed(&self) -> bool {
        self.failed
    }

    /// The whole reply as one object, or an error object.
    pub fn fold<I, S>(&mut self, lines: I) -> serde_json::Value
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut fold = OllamaFold::default();
        for line in lines {
            if let Some(delta) = self.decoder.decode(line.as_ref()) {
                fold.push(delta);
            }
        }
        if let Some(delta) = self.decoder.finish() {
            fold.push(delta);
        }
        if let Some(err) = self.decoder.error() {
            self.failed = true;
            return serde_json::json!({ "error": err });
        }
        if !fold.done {
            self.failed = true;
            return serde_json::json!({
                "error": "inference backend closed the connection before finishing"
            });
        }
        self.chunk(fold.into_delta())
    }
}

/// Ollama's `options` under their OpenAI (or llama-server) names. Knobs with
/// no chat-completion equivalent (`num_ctx`, `num_keep`, `mirostat*`, ...) are
/// left out; `num_ctx` sizes a local engine's load, which is the caller's.
pub fn options_to_oai(options: &Option<serde_json::Value>) -> OAIChatRequest {
    OAIChatRequest {
        temperature: opt_f64(options, "temperature"),
        top_p: opt_f64(options, "top_p"),
        // `-1` and `-2` (no limit, fill the context) mean no cap.
        max_tokens: opt_u32(options, "num_predict"),
        repeat_penalty: opt_f64(options, "repeat_penalty"),
        seed: opt_u64(options, "seed"),
        stop: opt_stop(options),
        presence_penalty: opt_f64(options, "presence_penalty"),
        frequency_penalty: opt_f64(options, "frequency_penalty"),
        top_k: opt_u32(options, "top_k"),
        min_p: opt_f64(options, "min_p"),
        typical_p: opt_f64(options, "typical_p"),
        repeat_last_n: repeat_last_n(options, None),
        ..Default::default()
    }
}

/// Ollama's `repeat_last_n` for an engine loaded with a `window`-token
/// context: a negative count is the whole window, and a larger one is cut to
/// it, since llama-server allocates a buffer that size. With no window known,
/// a negative count is left out.
pub fn repeat_last_n(options: &Option<serde_json::Value>, window: Option<u32>) -> Option<u32> {
    if opt_f64(options, "repeat_last_n")? <= -1.0 {
        return window;
    }
    let n = opt_u64(options, "repeat_last_n")?;
    u32::try_from(window.map_or(n, |w| n.min(u64::from(w)))).ok()
}

/// Ollama's `stop`: a string or an array of strings.
fn opt_stop(options: &Option<serde_json::Value>) -> Option<Vec<String>> {
    match options.as_ref()?.get("stop")? {
        serde_json::Value::String(s) => Some(vec![s.clone()]),
        serde_json::Value::Array(a) => Some(
            a.iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect(),
        ),
        _ => None,
    }
}

fn opt_f64(opts: &Option<serde_json::Value>, key: &str) -> Option<f32> {
    opts.as_ref()?.get(key)?.as_f64().map(|f| f as f32)
}

/// An unsigned integer option. Floats are truncated toward zero, so
/// `10.5` reads as `10` and `-1.9` as `-1`. Negative, non-numeric and
/// out-of-range values are dropped.
pub(crate) fn opt_u64(opts: &Option<serde_json::Value>, key: &str) -> Option<u64> {
    let v = opts.as_ref()?.get(key)?;
    if let Some(n) = v.as_u64() {
        return Some(n);
    }
    if !v.is_f64() {
        return None;
    }
    let f = v.as_f64()?.trunc();
    // 2^64 is exactly representable as f64, and is the first value past u64.
    if (0.0..18_446_744_073_709_551_616.0).contains(&f) {
        Some(f as u64)
    } else {
        None
    }
}

fn opt_u32(opts: &Option<serde_json::Value>, key: &str) -> Option<u32> {
    u32::try_from(opt_u64(opts, key)?).ok()
}

/// Ollama's 400 for a `think` that is neither a boolean nor a string.
pub fn check_think(think: &Option<serde_json::Value>) -> anyhow::Result<()> {
    match think {
        None
        | Some(
            serde_json::Value::Null | serde_json::Value::Bool(_) | serde_json::Value::String(_),
        ) => Ok(()),
        Some(_) => anyhow::bail!("think must be a boolean or string"),
    }
}

/// Ollama options that are read as numbers. A value sent as text, such as
/// "0.2", would otherwise be dropped without a word. Integer options accept
/// floats too, which their readers truncate toward zero.
const NUMBER_OPTIONS: [&str; 13] = [
    "temperature",
    "top_p",
    "num_predict",
    "repeat_penalty",
    "repeat_last_n",
    "typical_p",
    "seed",
    "presence_penalty",
    "frequency_penalty",
    "top_k",
    "min_p",
    "num_ctx",
    "num_thread",
];

/// The 400 for an option llmman reads whose type it would otherwise ignore.
/// Only the options that are read are checked, unknown ones stay ignored,
/// null counts as not set, and negative numbers stay valid (num_predict: -1
/// means no limit, and seed: -1 is common).
pub fn check_options(options: &Option<serde_json::Value>) -> anyhow::Result<()> {
    let Some(opts) = options.as_ref().and_then(|o| o.as_object()) else {
        return Ok(());
    };
    for key in NUMBER_OPTIONS {
        match opts.get(key) {
            None | Some(serde_json::Value::Null) => {}
            Some(v) if v.is_number() => {}
            Some(_) => anyhow::bail!("option \"{key}\" must be a number"),
        }
    }
    match opts.get("stop") {
        None | Some(serde_json::Value::Null | serde_json::Value::String(_)) => {}
        Some(serde_json::Value::Array(items)) if items.iter().all(|v| v.is_string()) => {}
        Some(_) => anyhow::bail!("option \"stop\" must be a string or a list of strings"),
    }
    Ok(())
}

/// The 400 for a `format` that [`format_to_response_format`] would drop. An
/// empty string is accepted as absent, since some clients always send the field.
pub fn check_format(format: &Option<serde_json::Value>) -> anyhow::Result<()> {
    match format {
        None | Some(serde_json::Value::Null | serde_json::Value::Object(_)) => Ok(()),
        Some(serde_json::Value::String(s)) if s.is_empty() || s == "json" => Ok(()),
        Some(_) => anyhow::bail!("format must be \"json\" or a JSON Schema object"),
    }
}

/// Ollama's 400 for a `top_logprobs` out of range, with `logprobs` or not.
pub fn check_top_logprobs(top_logprobs: Option<i64>) -> anyhow::Result<()> {
    anyhow::ensure!(
        (0..=20).contains(&top_logprobs.unwrap_or(0)),
        "top_logprobs must be between 0 and 20"
    );
    Ok(())
}

/// The `top_logprobs` to ask the engine for. At least one: llama-server lists
/// 20 when it is left out, and sends no `logprobs` at all for `0`.
fn engine_top_logprobs(logprobs: bool, top_logprobs: Option<i64>) -> Option<i64> {
    logprobs.then(|| top_logprobs.unwrap_or(0).max(1))
}

/// The chat completion for an `/api/chat` request. `think` is the request's
/// after the model's own levels are applied ([`crate::reasoning::resolve_think`]).
pub fn chat_request(
    req: &OllamaChatRequest,
    wire_model: String,
    think: &Option<serde_json::Value>,
) -> OAIChatRequest {
    let mut messages: Vec<OAIMessage> = req.messages.iter().map(ollama_message_to_oai).collect();
    pair_tool_results(&mut messages);
    OAIChatRequest {
        model: wire_model,
        messages,
        stream: true,
        chat_template_kwargs: crate::reasoning::think_to_chat_template_kwargs(think),
        tools: req.tools.clone(),
        response_format: format_to_response_format(&req.format),
        logprobs: req.logprobs.then_some(true),
        top_logprobs: engine_top_logprobs(req.logprobs, req.top_logprobs),
        ..options_to_oai(&req.options)
    }
}

/// Gives each `tool` message the id of the call it answers: a client may name
/// a result by `tool_name` alone, or by nothing for its only call. An id the
/// client sent stays, and each call is answered once.
fn pair_tool_results(messages: &mut [OAIMessage]) {
    let mut pending: Vec<(String, String)> = Vec::new();
    for message in messages {
        match message.role.as_str() {
            "assistant" => {
                if let Some(calls) = &message.tool_calls {
                    pending = calls
                        .iter()
                        .map(|call| (call.id.clone(), call.function.name.clone()))
                        .collect();
                }
            }
            "tool" => {
                let given = message.tool_call_id.clone().filter(|id| !id.is_empty());
                let position = match (&given, &message.name) {
                    (Some(id), _) => pending.iter().position(|(pending, _)| pending == id),
                    (None, Some(name)) => pending.iter().position(|(_, call)| call == name),
                    (None, None) => (!pending.is_empty()).then_some(0),
                };
                if let Some(position) = position {
                    let (id, _) = pending.remove(position);
                    message.tool_call_id = Some(id);
                }
            }
            _ => {}
        }
    }
}

/// The `/api/generate` option llmman cannot serve, if the request sets one:
/// Ollama renders `raw`, `suffix` and `template` itself, and sending only the
/// prompt would answer a different question.
pub fn unsupported_generate_field(req: &OllamaGenerateRequest) -> Option<&'static str> {
    if req.raw {
        Some("raw")
    } else if req.suffix.as_deref().is_some_and(|s| !s.is_empty()) {
        Some("suffix")
    } else if req.template.as_deref().is_some_and(|t| !t.is_empty()) {
        Some("template")
    } else {
        None
    }
}

/// The chat completion for an `/api/generate` request: the prompt as one user
/// turn with the images, under the system prompt if any.
pub fn generate_request(
    req: &OllamaGenerateRequest,
    wire_model: String,
    think: &Option<serde_json::Value>,
) -> OAIChatRequest {
    let user = OllamaMessage {
        role: "user".into(),
        content: req.prompt.clone(),
        images: req.images.clone(),
        ..Default::default()
    };
    let messages = req
        .system
        .as_deref()
        .filter(|s| !s.is_empty())
        .map(|s| OAIMessage::text("system", s))
        .into_iter()
        .chain(std::iter::once(ollama_message_to_oai(&user)))
        .collect();
    OAIChatRequest {
        model: wire_model,
        messages,
        stream: true,
        chat_template_kwargs: crate::reasoning::think_to_chat_template_kwargs(think),
        tools: None,
        response_format: format_to_response_format(&req.format),
        logprobs: req.logprobs.then_some(true),
        top_logprobs: engine_top_logprobs(req.logprobs, req.top_logprobs),
        ..options_to_oai(&req.options)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn check_format_accepts_json_a_schema_and_absent_values_only() {
        let schema = serde_json::json!({ "type": "object", "properties": {} });
        for ok in [
            None,
            Some(serde_json::json!(null)),
            Some(serde_json::json!("")),
            Some(serde_json::json!("json")),
            Some(schema),
        ] {
            assert!(check_format(&ok).is_ok(), "{ok:?}");
        }
        for bad in [
            serde_json::json!("JSON"),
            serde_json::json!("{\"type\":\"object\"}"),
            serde_json::json!(true),
            serde_json::json!(["json"]),
        ] {
            let error = check_format(&Some(bad.clone())).expect_err(&bad.to_string());
            assert_eq!(
                error.to_string(),
                "format must be \"json\" or a JSON Schema object"
            );
        }
    }

    /// Regression test: llama-server's SSE stream signals "done" twice per
    /// response, once on the chunk carrying a real `finish_reason`, then
    /// again on the trailing literal `"[DONE]"` line, so whatever reads
    /// `oai_chunk_to_content`'s `done` flag sees it `true` more than once.
    /// `stream_ollama` drains the accumulator (`std::mem::take`, mirrored
    /// here) rather than just reading it on each such occurrence, so a
    /// tool call is finalized, and so delivered to the client, exactly
    /// once, never twice.
    #[test]
    fn draining_the_accumulator_on_finalize_prevents_delivering_a_tool_call_twice() {
        let acc = std::cell::RefCell::new(std::collections::BTreeMap::new());
        accumulate_tool_call_deltas(
            r#"{"choices":[{"delta":{"tool_calls":[
                {"index":0,"function":{"name":"get_weather","arguments":"{}"}}
            ]},"finish_reason":"tool_calls"}]}"#,
            &acc,
        );

        let first = finalize_tool_calls(&std::mem::take(&mut *acc.borrow_mut()));
        assert!(
            first.is_some(),
            "the first done signal must still deliver the tool call"
        );

        let second = finalize_tool_calls(&std::mem::take(&mut *acc.borrow_mut()));
        assert_eq!(
            second, None,
            "a second done signal (the trailing [DONE] line) must not re-deliver it"
        );
    }

    /// Ported from ollama's api/client_test.go (TestClientStream /
    /// TestClientDo malformed-payload cases) and openai streaming-chunk
    /// tests: each SSE payload either yields (content, thinking, done) or
    /// is skipped entirely (None) when malformed, a bad chunk must never
    /// abort the whole stream.
    /// Content and thinking each concatenate in order; non-SSE lines and
    /// the trailing `[DONE]` add nothing.
    #[test]
    fn fold_ollama_lines_concatenates_deltas() {
        let lines = [
            "",
            r#"data: {"choices":[{"delta":{"reasoning_content":"let me "},"finish_reason":null}]}"#,
            r#"data: {"choices":[{"delta":{"reasoning_content":"think"},"finish_reason":null}]}"#,
            r#"data: {"choices":[{"delta":{"content":"Hello"},"finish_reason":null}]}"#,
            ": keep-alive",
            r#"data: {"choices":[{"delta":{"content":", world"},"finish_reason":"stop"}]}"#,
            "data: [DONE]",
        ]
        .map(String::from);
        let fold = fold_ollama_lines(lines);
        assert_eq!(fold.content, "Hello, world");
        assert_eq!(fold.thinking.as_deref(), Some("let me think"));
        assert_eq!(fold.tool_calls, None);
        assert!(fold.done);
    }

    /// The finish chunk, a trailing usage chunk and `[DONE]` fold into one
    /// done chunk: tool calls with the backend's id and Ollama's index,
    /// `done_reason: stop` for a tool-calling turn (as Ollama reports it),
    /// and the usage as `prompt_eval_count`/`eval_count`.
    #[test]
    fn fold_ollama_lines_keeps_tool_calls_across_a_second_done_line() {
        let lines = [
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_abc","function":{"name":"get_weather","arguments":"{\"city\":"}}]},"finish_reason":null}]}"#,
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"Ankara\"}"}}]},"finish_reason":null}]}"#,
            r#"data: {"choices":[{"delta":{"content":""},"finish_reason":"tool_calls"}]}"#,
            r#"data: {"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":7}}"#,
            "data: [DONE]",
        ]
        .map(String::from);
        let fold = fold_ollama_lines(lines);
        let calls = fold.tool_calls.expect("survive the trailing [DONE]");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id.as_deref(), Some("call_abc"));
        assert_eq!(calls[0].function.index, 0);
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(calls[0].function.arguments["city"], "Ankara");
        assert_eq!(fold.done_reason.as_deref(), Some("stop"));
        assert_eq!(fold.metrics.prompt_eval_count, Some(12));
        assert_eq!(fold.metrics.eval_count, Some(7));
        assert!(fold.metrics.total_duration.is_some());
    }

    /// Gemini's OpenAI-compatible endpoint (the `google` provider) sends
    /// each tool call whole, on the finish chunk, with no `index`. The
    /// call, and the finish that chunk carries, must still come through.
    #[test]
    fn fold_ollama_lines_keeps_a_tool_call_sent_without_an_index() {
        let lines = [
            r#"data: {"choices":[{"delta":{"role":"assistant","tool_calls":[{"id":"0","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]},"finish_reason":"tool_calls","index":0}]}"#,
            r#"data: {"choices":[],"usage":{"prompt_tokens":20,"completion_tokens":5}}"#,
            "data: [DONE]",
        ]
        .map(String::from);
        let fold = fold_ollama_lines(lines);
        assert!(fold.done, "the finish chunk was dropped");
        let calls = fold.tool_calls.expect("the tool call was dropped");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id.as_deref(), Some("0"));
        assert_eq!(calls[0].function.index, 0);
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(calls[0].function.arguments["city"], "Paris");
    }

    /// A provider's cached prefix is in the prompt count; an over-report is
    /// clamped to the prompt.
    #[test]
    fn a_providers_cached_prefix_is_part_of_the_prompt_count() {
        let metrics = |usage: &str| {
            let lines = [
                r#"data: {"choices":[{"delta":{"content":"a"},"finish_reason":"stop"}]}"#
                    .to_string(),
                format!(r#"data: {{"choices":[],"usage":{usage}}}"#),
                "data: [DONE]".to_string(),
            ];
            fold_ollama_lines(lines).metrics
        };
        let m = metrics(
            r#"{"prompt_tokens":100,"completion_tokens":2,"prompt_tokens_details":{"cached_tokens":80,"cache_write_tokens":15}}"#,
        );
        assert_eq!(m.prompt_eval_count, Some(100));
        assert_eq!(m.prompt_eval_cached_count, Some(80));
        assert_eq!(m.prompt_eval_cache_write_count, Some(15));
        let m = metrics(r#"{"prompt_tokens":10,"prompt_tokens_details":{"cached_tokens":80}}"#);
        assert_eq!(
            (m.prompt_eval_count, m.prompt_eval_cached_count),
            (Some(10), Some(10))
        );
        assert_eq!(m.prompt_eval_cache_write_count, None);
    }

    /// A cache hit does not shrink the prompt count: the cached part moves
    /// to `prompt_eval_cached_count`.
    #[test]
    fn a_cache_hit_leaves_the_prompt_count_whole() {
        let counts = |timings: &str| {
            let lines = [
                r#"data: {"choices":[{"delta":{"content":"a"},"finish_reason":"stop"}]}"#
                    .to_string(),
                format!(r#"data: {{"choices":[],"timings":{timings}}}"#),
                "data: [DONE]".to_string(),
            ];
            let m = fold_ollama_lines(lines).metrics;
            (m.prompt_eval_count, m.prompt_eval_cached_count)
        };
        let timings = |prompt_n: u64, cache_n: &str| {
            format!(
                r#"{{"prompt_n":{prompt_n},"prompt_ms":1.0,{cache_n}"predicted_n":1,"predicted_ms":1.0}}"#
            )
        };
        assert_eq!(
            counts(&timings(5422, r#""cache_n":0,"#)),
            (Some(5422), Some(0))
        );
        assert_eq!(
            counts(&timings(4, r#""cache_n":5418,"#)),
            (Some(5422), Some(5418))
        );
        // A llama-server too old to report `cache_n` has nothing to add.
        assert_eq!(counts(&timings(7, "")), (Some(7), None));
    }

    /// The done chunk is sent once, at `[DONE]`, never at the finish
    /// chunk too; a stream that ends without `[DONE]` is closed by
    /// `finish` when a finish reason was seen. `length` survives, and
    /// llama-server's `timings` supply the counts and durations.
    #[test]
    fn the_decoder_emits_one_done_chunk() {
        let decoder = OllamaLineDecoder::new(Instant::now(), Duration::from_millis(5));
        assert!(
            !decoder
                .decode(r#"data: {"choices":[{"delta":{"content":"a"},"finish_reason":null}]}"#)
                .unwrap()
                .done
        );
        let finish = decoder
            .decode(
                r#"data: {"choices":[{"delta":{"content":"b"},"finish_reason":"length"}],"timings":{"prompt_n":3,"prompt_ms":10.0,"cache_n":1,"predicted_n":2,"predicted_ms":20.0}}"#,
            )
            .unwrap();
        assert_eq!(finish.content, "b");
        assert!(!finish.done, "the finish chunk is not the done chunk");
        let done = decoder.decode("data: [DONE]").unwrap();
        assert!(done.done);
        assert_eq!(done.done_reason.as_deref(), Some("length"));
        assert_eq!(done.metrics.prompt_eval_count, Some(4));
        assert_eq!(done.metrics.prompt_eval_cached_count, Some(1));
        assert_eq!(done.metrics.eval_count, Some(2));
        assert_eq!(done.metrics.prompt_eval_duration, Some(10_000_000));
        assert_eq!(done.metrics.eval_duration, Some(20_000_000));
        assert_eq!(done.metrics.load_duration, Some(5_000_000));
        assert!(!decoder.decode("data: [DONE]").unwrap().done);
        assert!(decoder.finish().is_none());

        let without_done = OllamaLineDecoder::new(Instant::now(), Duration::ZERO);
        without_done
            .decode(r#"data: {"choices":[{"delta":{"content":"a"},"finish_reason":"stop"}]}"#);
        let closed = without_done
            .finish()
            .expect("a seen finish closes the stream");
        assert!(closed.done);
        assert_eq!(closed.done_reason.as_deref(), Some("stop"));
        assert!(without_done.finish().is_none());

        // `[DONE]` with no finish chunk is truncation, not completion.
        let cut = OllamaLineDecoder::new(Instant::now(), Duration::ZERO);
        assert!(!cut.decode("data: [DONE]").unwrap().done);
        assert!(cut.finish().is_none());
    }

    /// A response with no output folds to empty values.
    #[test]
    fn fold_ollama_lines_handles_an_empty_response() {
        let lines = [r#"data: {"choices":[{"delta":{"content":""},"finish_reason":"stop"}]}"#]
            .map(String::from);
        let fold = fold_ollama_lines(lines);
        assert!(fold.content.is_empty() && fold.thinking.is_none() && fold.tool_calls.is_none());
        assert!(fold.done);
    }

    /// A backend that dies mid-response leaves no terminal chunk, which is
    /// the only signal the reply is truncated.
    #[test]
    fn fold_ollama_lines_reports_a_missing_terminal_chunk() {
        let lines =
            [r#"data: {"choices":[{"delta":{"content":"half a sen"},"finish_reason":null}]}"#]
                .map(String::from);
        let fold = fold_ollama_lines(lines);
        assert_eq!(fold.content, "half a sen");
        assert!(!fold.done, "no terminal chunk means the reply is truncated");
    }

    /// Every Ollama option with a chat-completion spelling is mapped;
    /// `num_predict: -1` (no limit) is no cap, and `stop` takes both forms.
    #[test]
    fn options_to_oai_maps_the_documented_sampling_options() {
        let oai = options_to_oai(&Some(serde_json::json!({
            "temperature": 0.5, "top_p": 0.9, "top_k": 40, "min_p": 0.05,
            "typical_p": 0.7, "repeat_last_n": 128,
            "seed": 42, "num_predict": -1, "repeat_penalty": 1.1,
            "presence_penalty": 0.1, "frequency_penalty": 0.2,
            "stop": ["a", "b"], "num_ctx": 8192
        })));
        assert_eq!(oai.temperature, Some(0.5));
        assert_eq!(oai.top_k, Some(40));
        assert_eq!(oai.min_p, Some(0.05));
        assert_eq!(oai.typical_p, Some(0.7));
        assert_eq!(oai.repeat_last_n, Some(128));
        assert_eq!(oai.seed, Some(42));
        assert_eq!(oai.max_tokens, None);
        assert_eq!(oai.presence_penalty, Some(0.1));
        assert_eq!(oai.frequency_penalty, Some(0.2));
        assert_eq!(
            oai.stop.as_deref(),
            Some(&["a".to_string(), "b".to_string()][..])
        );
        let one = options_to_oai(&Some(
            serde_json::json!({ "stop": "END", "num_predict": 8 }),
        ));
        assert_eq!(one.stop.as_deref(), Some(&["END".to_string()][..]));
        assert_eq!(one.max_tokens, Some(8));
        // `repeat_last_n` is fitted to the loaded window: `-1` is all of
        // it, a larger count is cut to it, and a smaller one is kept.
        let last_n = |n: serde_json::Value| {
            repeat_last_n(&Some(serde_json::json!({ "repeat_last_n": n })), Some(4096))
        };
        assert_eq!(last_n(serde_json::json!(-1)), Some(4096));
        assert_eq!(last_n(serde_json::json!(8192)), Some(4096));
        assert_eq!(last_n(serde_json::json!(4_294_967_297u64)), Some(4096));
        assert_eq!(last_n(serde_json::json!(64)), Some(64));
        assert_eq!(last_n(serde_json::json!(-2)), Some(4096));
        assert_eq!(last_n(serde_json::json!(64.9)), Some(64));
        assert_eq!(
            repeat_last_n(&Some(serde_json::json!({})), Some(4096)),
            None
        );
        assert_eq!(repeat_last_n(&None, Some(4096)), None);
        // With no window known, `-1` is left out of the JSON, not sent.
        let negative = options_to_oai(&Some(serde_json::json!({ "repeat_last_n": -1 })));
        assert_eq!(negative.repeat_last_n, None);
        assert!(serde_json::to_value(&negative)
            .unwrap()
            .get("repeat_last_n")
            .is_none());
        assert_eq!(options_to_oai(&None).seed, None);
        // A count past `u32` is no limit, not a small wrapped one.
        let wide =
            serde_json::json!({ "num_predict": 4_294_967_297u64, "top_k": 4_294_967_298u64 });
        let oai = options_to_oai(&Some(wide));
        assert_eq!((oai.max_tokens, oai.top_k), (None, None));
    }

    /// Ported from ollama's server/routes_options_test.go concept
    /// (api.Options blob -> typed option values): numeric options are
    /// pulled out of the Ollama `options` blob by key, and missing keys,
    /// wrong-typed values, or an absent blob all yield None instead of
    /// erroring.
    #[test]
    fn option_extractors_ported_ollama_options_blob_cases() {
        let opts = Some(serde_json::json!({
            "temperature": 0.5,
            "top_p": 0.9,
            "num_predict": 128,
            "stop": ["### User:"]
        }));
        assert_eq!(opt_f64(&opts, "temperature"), Some(0.5));
        assert_eq!(opt_f64(&opts, "top_p"), Some(0.9));
        assert_eq!(opt_u32(&opts, "num_predict"), Some(128));
        // Missing key.
        assert_eq!(opt_f64(&opts, "repeat_penalty"), None);
        // Wrong type for the extractor.
        assert_eq!(opt_u32(&opts, "stop"), None);
        // No options blob at all.
        assert_eq!(opt_f64(&None, "temperature"), None);
        assert_eq!(opt_u32(&None, "num_predict"), None);
    }
    /// An upstream error after the finish chunk is an error, not a `done`.
    #[test]
    fn an_error_after_the_finish_chunk_is_not_a_completion() {
        let lines = [
            r#"data: {"choices":[{"delta":{"content":"Hi"},"finish_reason":"stop"}]}"#,
            r#"data: {"error":{"message":"overloaded"}}"#,
            "data: [DONE]",
        ];
        let mut streaming = StreamConverter::new(Endpoint::Chat, "m");
        let mut out = String::new();
        for line in lines {
            out.push_str(&streaming.line(line));
        }
        out.push_str(&streaming.finish());
        assert!(!out.contains("\"done\":true"), "{out}");
        let chunks: Vec<serde_json::Value> = out
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(chunks.len(), 2, "{chunks:?}");
        assert_eq!(chunks[1], serde_json::json!({ "error": "overloaded" }));

        let mut folded = StreamConverter::new(Endpoint::Chat, "m");
        let body = folded.fold(lines);
        assert!(folded.failed());
        assert_eq!(body, serde_json::json!({ "error": "overloaded" }));

        // Error without a `.message` string falls back to the whole error value.
        let mut raw_error = StreamConverter::new(Endpoint::Chat, "m");
        let body = raw_error.fold([r#"data: {"error":{"code":503}}"#, "data: [DONE]"]);
        assert!(raw_error.failed());
        assert_eq!(body, serde_json::json!({ "error": r#"{"code":503}"# }));

        // Without the error line, a finish chunk then EOF still completes.
        let mut eof = StreamConverter::new(Endpoint::Chat, "m");
        let _ = eof.line(lines[0]);
        assert!(eof.finish().contains("\"done\":true"));
        // A `null` error is none.
        let mut null = StreamConverter::new(Endpoint::Chat, "m");
        let _ =
            null.line(r#"data: {"error":null,"choices":[{"delta":{},"finish_reason":"stop"}]}"#);
        assert!(null.finish().contains("\"done\":true"));
    }

    /// `null` token breakdowns, which OpenAI's usage type allows, drop
    /// nothing from the chunk that has them.
    #[test]
    fn null_token_breakdowns_keep_the_chunk_text_finish_and_usage() {
        let chunk = r#"{"choices":[{"delta":{"content":"Hi"},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5,"prompt_tokens_details":null,"completion_tokens_details":null}}"#;
        let fold = fold_ollama_lines([format!("data: {chunk}"), "data: [DONE]".to_string()]);
        assert!(fold.done);
        assert_eq!(fold.content, "Hi");
        assert_eq!(fold.done_reason.as_deref(), Some("stop"));
        assert_eq!(fold.metrics.prompt_eval_count, Some(3));
        assert_eq!(fold.metrics.eval_count, Some(2));
        let parsed: OAIChunk = serde_json::from_str(chunk).unwrap();
        let usage = parsed.usage.unwrap();
        assert_eq!(usage.prompt_tokens_details.cached_tokens, None);
        assert_eq!(usage.completion_tokens_details.reasoning_tokens, None);
        // The same chunk in Gemini's usage names.
        let metadata = crate::wire::gemini::gemini_usage_metadata(chunk).unwrap();
        assert_eq!(metadata["promptTokenCount"], 3);
    }

    /// Two pieces with `logprobs` as llama-server sends them (it adds each
    /// token's `id`): every streamed line lists its own token, `"stream":
    /// false` lists them all, and a reply without any has no `logprobs`.
    #[test]
    fn logprobs_are_listed_on_each_line_and_joined_when_folded() {
        let piece = |text: &str, logprobs: serde_json::Value| {
            let choice = serde_json::json!({
                "delta": { "content": text }, "finish_reason": null, "logprobs": logprobs
            });
            format!("data: {}", serde_json::json!({ "choices": [choice] }))
        };
        let engine = |text: &str, logprob: f64| {
            let entry = serde_json::json!({
                "id": 7, "token": text, "bytes": text.as_bytes(), "logprob": logprob
            });
            let mut token = entry.clone();
            token["top_logprobs"] = serde_json::json!([
                entry, { "id": 9, "token": "?", "bytes": [63], "logprob": -4.5 }
            ]);
            serde_json::json!({ "content": [token] })
        };
        let ollama = |text: &str, logprob: f64| {
            let entry = serde_json::json!({
                "token": text, "logprob": logprob, "bytes": text.as_bytes()
            });
            let mut token = entry.clone();
            token["top_logprobs"] = serde_json::json!([
                entry, { "token": "?", "logprob": -4.5, "bytes": [63] }
            ]);
            token
        };
        let finish = r#"data: {"choices":[{"delta":{},"finish_reason":"stop","logprobs":null}]}"#;
        let end = [finish.to_string(), "data: [DONE]".to_string()];
        let stream = |lines: &[String]| -> Vec<serde_json::Value> {
            let mut converter = StreamConverter::new(Endpoint::Chat, "m").top_logprobs(Some(2));
            let mut out: String = lines.iter().map(|line| converter.line(line)).collect();
            out.push_str(&converter.finish());
            out.lines()
                .map(|line| serde_json::from_str(line).unwrap())
                .collect()
        };

        let mut lines = vec![
            piece("Hi", engine("Hi", -0.25)),
            piece("!", engine("!", -1.5)),
        ];
        lines.extend(end.clone());
        let chunks = stream(&lines);
        assert_eq!(chunks.len(), 4, "{chunks:?}");
        assert_eq!(chunks[0]["message"]["content"], "Hi");
        assert_eq!(
            chunks[0]["logprobs"],
            serde_json::json!([ollama("Hi", -0.25)])
        );
        assert_eq!(
            chunks[1]["logprobs"],
            serde_json::json!([ollama("!", -1.5)])
        );
        assert!(chunks[2].get("logprobs").is_none(), "{}", chunks[2]);
        assert_eq!(chunks[3]["done"], true);
        assert!(chunks[3].get("logprobs").is_none(), "{}", chunks[3]);

        let body = StreamConverter::new(Endpoint::Generate, "m")
            .top_logprobs(Some(2))
            .fold(&lines);
        assert_eq!(body["response"], "Hi!");
        assert_eq!(
            body["logprobs"],
            serde_json::json!([ollama("Hi", -0.25), ollama("!", -1.5)])
        );

        // No `top_logprobs`, or `0`: the tokens alone.
        for top_logprobs in [None, Some(0)] {
            let body = StreamConverter::new(Endpoint::Chat, "m")
                .top_logprobs(top_logprobs)
                .fold(&lines);
            assert_eq!(
                body["logprobs"],
                serde_json::json!([
                    { "token": "Hi", "logprob": -0.25, "bytes": [72, 105] },
                    { "token": "!", "logprob": -1.5, "bytes": [33] }
                ])
            );
        }

        // A request that did not ask: `null`, as OpenAI sends it, or no key.
        let mut plain = vec![
            piece("Hi", serde_json::Value::Null),
            r#"data: {"choices":[{"delta":{"content":"!"},"finish_reason":null}]}"#.to_string(),
        ];
        plain.extend(end);
        let chunks = stream(&plain);
        assert_eq!(
            chunks[0]["message"],
            serde_json::json!({ "role": "assistant", "content": "Hi" })
        );
        for chunk in &chunks {
            assert!(chunk.get("logprobs").is_none(), "{chunk}");
        }
        let body = StreamConverter::new(Endpoint::Chat, "m").fold(&plain);
        assert_eq!(body["message"]["content"], "Hi!");
        assert!(body.get("logprobs").is_none(), "{body}");
    }

    /// The engine is asked for `logprobs` only by a request that sets it:
    /// llama-server refuses a `top_logprobs` that comes alone. It is always
    /// asked for at least one of the likeliest tokens.
    #[test]
    fn logprobs_reach_the_engine_only_when_asked_for() {
        let chat = |extra: serde_json::Value| {
            let mut body = serde_json::json!({ "model": "m", "messages": [] });
            body.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            let req: OllamaChatRequest = serde_json::from_value(body).unwrap();
            serde_json::to_value(chat_request(&req, "up".into(), &None)).unwrap()
        };
        let asked = chat(serde_json::json!({ "logprobs": true, "top_logprobs": 3 }));
        assert_eq!(asked["logprobs"], true);
        assert_eq!(asked["top_logprobs"], 3);
        for tokens_alone in [
            serde_json::json!({ "logprobs": true }),
            serde_json::json!({ "logprobs": true, "top_logprobs": 0 }),
        ] {
            let oai = chat(tokens_alone);
            assert_eq!(oai["logprobs"], true);
            assert_eq!(oai["top_logprobs"], 1);
        }
        for not_asked in [
            serde_json::json!({}),
            serde_json::json!({ "logprobs": false, "top_logprobs": 3 }),
        ] {
            let oai = chat(not_asked);
            assert!(oai.get("logprobs").is_none() && oai.get("top_logprobs").is_none());
        }

        let req: OllamaGenerateRequest = serde_json::from_value(serde_json::json!({
            "model": "m", "prompt": "hi", "logprobs": true, "top_logprobs": 2
        }))
        .unwrap();
        let oai = serde_json::to_value(generate_request(&req, "up".into(), &None)).unwrap();
        assert_eq!(oai["logprobs"], true);
        assert_eq!(oai["top_logprobs"], 2);
    }

    fn call(id: Option<&str>, name: &str) -> OllamaToolCall {
        OllamaToolCall {
            id: id.map(str::to_string),
            function: OllamaToolCallFunction {
                name: name.to_string(),
                arguments: serde_json::json!({}),
                ..Default::default()
            },
        }
    }

    fn chat(messages: Vec<OllamaMessage>) -> Vec<OAIMessage> {
        let req = OllamaChatRequest {
            model: "m".into(),
            messages,
            stream: true,
            options: None,
            think: None,
            tools: None,
            format: None,
            keep_alive: None,
            logprobs: false,
            top_logprobs: None,
        };
        chat_request(&req, "up".into(), &None).messages
    }

    fn result(name: Option<&str>, id: Option<&str>) -> OllamaMessage {
        OllamaMessage {
            role: "tool".into(),
            content: "ok".into(),
            tool_name: name.map(str::to_string),
            tool_call_id: id.map(str::to_string),
            ..Default::default()
        }
    }

    /// A result named only by tool name gets the id minted for its call, an
    /// id the client sent is kept, and a call is answered once.
    #[test]
    fn a_result_named_by_tool_name_gets_the_id_minted_for_its_call() {
        let assistant = OllamaMessage {
            role: "assistant".into(),
            tool_calls: Some(vec![
                call(None, "lookup"),
                call(None, "inspect"),
                call(None, "lookup"),
            ]),
            ..Default::default()
        };
        let messages = chat(vec![
            assistant,
            result(Some("inspect"), None),
            result(Some("lookup"), None),
            result(Some("lookup"), None),
            result(Some("lookup"), None),
        ]);
        let minted: Vec<String> = messages[0]
            .tool_calls
            .as_ref()
            .unwrap()
            .iter()
            .map(|c| c.id.clone())
            .collect();
        assert_eq!(minted.len(), 3);
        assert_eq!(messages[1].tool_call_id.as_ref(), Some(&minted[1]));
        assert_eq!(messages[2].tool_call_id.as_ref(), Some(&minted[0]));
        assert_eq!(messages[3].tool_call_id.as_ref(), Some(&minted[2]));
        // Nothing left to answer: the extra result stays as it was.
        assert_eq!(messages[4].tool_call_id, None);

        // No name and no id: the calls in order.
        let assistant = OllamaMessage {
            role: "assistant".into(),
            tool_calls: Some(vec![call(Some("call_a"), "f"), call(Some("call_b"), "g")]),
            ..Default::default()
        };
        let messages = chat(vec![assistant, result(None, None), result(None, None)]);
        assert_eq!(messages[1].tool_call_id.as_deref(), Some("call_a"));
        assert_eq!(messages[2].tool_call_id.as_deref(), Some("call_b"));

        // An explicit id is kept, and its call is spent.
        let assistant = OllamaMessage {
            role: "assistant".into(),
            tool_calls: Some(vec![call(Some("call_a"), "f"), call(Some("call_b"), "f")]),
            ..Default::default()
        };
        let messages = chat(vec![
            assistant,
            result(Some("f"), Some("call_b")),
            result(Some("f"), None),
        ]);
        assert_eq!(messages[1].tool_call_id.as_deref(), Some("call_b"));
        assert_eq!(messages[2].tool_call_id.as_deref(), Some("call_a"));
    }

    #[test]
    fn a_generate_option_that_changes_the_prompt_is_unsupported() {
        let req = |extra: serde_json::Value| {
            let mut body = serde_json::json!({ "model": "m", "prompt": "prefix" });
            body.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            serde_json::from_value::<OllamaGenerateRequest>(body).unwrap()
        };
        assert_eq!(
            unsupported_generate_field(&req(serde_json::json!({}))),
            None
        );
        assert_eq!(
            unsupported_generate_field(&req(
                serde_json::json!({ "raw": false, "suffix": "", "template": "" })
            )),
            None
        );
        for (extra, field) in [
            (serde_json::json!({ "suffix": "tail" }), "suffix"),
            (
                serde_json::json!({ "template": "{{ .Prompt }}" }),
                "template",
            ),
            (serde_json::json!({ "raw": true }), "raw"),
        ] {
            assert_eq!(unsupported_generate_field(&req(extra)), Some(field));
        }
    }

    #[test]
    fn check_options_names_an_option_sent_with_the_wrong_type() {
        let check = |options: serde_json::Value| check_options(&Some(options));
        for good in [
            serde_json::json!({}),
            serde_json::json!({"temperature": 0.2, "num_predict": 100, "stop": "END"}),
            serde_json::json!({"unknown_option": "text", "mirostat": "x"}),
            serde_json::json!({"temperature": null, "stop": null, "num_ctx": null}),
            serde_json::json!({"num_predict": -1, "seed": -1, "temperature": 0}),
            serde_json::json!({"stop": ["a", "b"], "num_ctx": 4096, "num_thread": 4}),
            serde_json::json!({"num_predict": 10.5, "top_k": 2.5, "seed": 7.9}),
            serde_json::json!({"num_ctx": 4096.5, "num_thread": 4.5, "seed": -1.9}),
        ] {
            assert!(check(good.clone()).is_ok(), "{good}");
        }
        for (bad, message) in [
            (
                serde_json::json!({"temperature": "0.2"}),
                "option \"temperature\" must be a number",
            ),
            (
                serde_json::json!({"num_predict": "100"}),
                "option \"num_predict\" must be a number",
            ),
            (
                serde_json::json!({"seed": true}),
                "option \"seed\" must be a number",
            ),
            (
                serde_json::json!({"num_ctx": "4096"}),
                "option \"num_ctx\" must be a number",
            ),
            (
                serde_json::json!({"num_thread": [4]}),
                "option \"num_thread\" must be a number",
            ),
            (
                serde_json::json!({"stop": 3}),
                "option \"stop\" must be a string or a list of strings",
            ),
            (
                serde_json::json!({"stop": ["a", 1]}),
                "option \"stop\" must be a string or a list of strings",
            ),
            (
                serde_json::json!({"num_predict": true}),
                "option \"num_predict\" must be a number",
            ),
            (
                serde_json::json!({"top_k": [2]}),
                "option \"top_k\" must be a number",
            ),
            (
                serde_json::json!({"seed": "7"}),
                "option \"seed\" must be a number",
            ),
            (
                serde_json::json!({"num_ctx": true}),
                "option \"num_ctx\" must be a number",
            ),
        ] {
            let err = check(bad.clone()).unwrap_err().to_string();
            assert_eq!(err, message, "{bad}");
        }
        assert!(check_options(&None).is_ok());
        assert!(check_options(&Some(serde_json::json!("not an object"))).is_ok());
    }

    #[test]
    fn integer_option_readers_truncate_floats_toward_zero() {
        let opts = Some(serde_json::json!({
            "num_predict": 10.5, "top_k": 2.9, "seed": 42.7
        }));
        assert_eq!(opt_u32(&opts, "num_predict"), Some(10));
        assert_eq!(opt_u32(&opts, "top_k"), Some(2));
        assert_eq!(opt_u64(&opts, "seed"), Some(42));
        let oai = options_to_oai(&opts);
        assert_eq!(oai.max_tokens, Some(10));
        assert_eq!(oai.top_k, Some(2));
        assert_eq!(oai.seed, Some(42));

        // Negative values are truncated toward zero and, like negative
        // integers, leave the unsigned readers unset.
        let negative = Some(serde_json::json!({
            "num_predict": -1.9, "top_k": -1.9, "seed": -1.9
        }));
        assert!(check_options(&negative).is_ok());
        let oai = options_to_oai(&negative);
        assert_eq!(oai.max_tokens, None);
        assert_eq!(oai.top_k, None);
        assert_eq!(oai.seed, None);

        let read = |v: serde_json::Value| opt_u64(&Some(serde_json::json!({ "n": v })), "n");
        assert_eq!(read(serde_json::json!(-0.5)), Some(0));
        assert_eq!(read(serde_json::json!(0.9)), Some(0));
        assert_eq!(read(serde_json::json!(10.0)), Some(10));
        assert_eq!(read(serde_json::json!(u64::MAX)), Some(u64::MAX));
        assert_eq!(read(serde_json::json!(1.8446744073709552e19)), None);
        assert_eq!(read(serde_json::json!(1e300)), None);
        assert_eq!(read(serde_json::json!("10.5")), None);
        assert_eq!(read(serde_json::Value::Null), None);

        let bound = |v: serde_json::Value| opt_u32(&Some(serde_json::json!({ "n": v })), "n");
        assert_eq!(bound(serde_json::json!(4_294_967_295.9)), Some(u32::MAX));
        assert_eq!(bound(serde_json::json!(4_294_967_296.0)), None);
    }
}
