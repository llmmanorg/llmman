//! The Ollama and OpenAI chat wire types the translators read and write.

use serde::{Deserialize, Serialize};

use super::ids::gen_id;

// Ollama API types

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct OllamaMessage {
    pub role: String,
    #[serde(default)]
    pub content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking: Option<String>,
    /// Base64 image bytes without a `data:` prefix, one per attached image;
    /// only on a request message.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub images: Option<Vec<String>>,
    /// The tools an assistant message calls; also read back from a request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<OllamaToolCall>>,
    /// On a `role: "tool"` message, the tool and the call the result is for;
    /// older clients send only the name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

/// Ollama's tool call: `arguments` is a decoded JSON object and there is no
/// `type`.
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
pub struct OllamaToolCall {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    pub function: OllamaToolCallFunction,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
pub struct OllamaToolCallFunction {
    #[serde(default)]
    pub index: usize,
    pub name: String,
    pub arguments: serde_json::Value,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct OllamaChatRequest {
    pub model: String,
    #[serde(default)]
    pub messages: Vec<OllamaMessage>,
    #[serde(default = "bool_true")]
    pub stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub options: Option<serde_json::Value>,
    /// A boolean or a thinking level.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub think: Option<serde_json::Value>,
    /// Tool definitions, in OpenAI's `tools` shape.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<serde_json::Value>,
    /// `"json"`, or a JSON Schema object.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keep_alive: Option<serde_json::Value>,
    /// Asks for each token's log probability, as `logprobs` on the reply.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub logprobs: bool,
    /// How many of the likeliest tokens to list beside each one, 0 to 20;
    /// signed so that a negative one gets that message too.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_logprobs: Option<i64>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct OllamaGenerateRequest {
    pub model: String,
    #[serde(default)]
    pub prompt: String,
    #[serde(default = "bool_true")]
    pub stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub options: Option<serde_json::Value>,
    /// How long the model stays loaded; `0` with an empty prompt unloads it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keep_alive: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub think: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub images: Option<Vec<String>>,
    /// Ollama renders these itself; a request that sets one is refused
    /// rather than served wrongly. `context` is deprecated and ignored.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suffix: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub template: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub raw: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context: Option<serde_json::Value>,
    /// See [`OllamaChatRequest::logprobs`].
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub logprobs: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_logprobs: Option<i64>,
}

/// Ollama's `format` as an OpenAI `response_format`: `"json"` is JSON-object
/// mode, a schema object is structured output, anything else is no request.
pub fn format_to_response_format(format: &Option<serde_json::Value>) -> Option<serde_json::Value> {
    match format {
        Some(serde_json::Value::String(s)) if s == "json" => {
            Some(serde_json::json!({ "type": "json_object" }))
        }
        Some(schema @ serde_json::Value::Object(_)) => Some(serde_json::json!({
            "type": "json_schema",
            "json_schema": { "name": "response", "schema": schema, "strict": true }
        })),
        _ => None,
    }
}

#[derive(Debug, Serialize)]
pub struct OllamaChatChunk {
    pub model: String,
    pub created_at: String,
    pub message: OllamaMessage,
    pub done: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub done_reason: Option<String>,
    /// The tokens of this chunk, for a request that set `logprobs`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<Vec<TokenLogprob>>,
    #[serde(flatten)]
    pub metrics: OllamaMetrics,
}

#[derive(Debug, Serialize)]
pub struct OllamaGenerateChunk {
    pub model: String,
    pub created_at: String,
    pub response: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking: Option<String>,
    pub done: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub done_reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<Vec<TokenLogprob>>,
    #[serde(flatten)]
    pub metrics: OllamaMetrics,
}

/// One token and its log probability: an entry of Ollama's `logprobs`, read
/// from an entry of a chat completion's `logprobs.content`. `top_logprobs`
/// holds the likeliest tokens at that position, each without a list of its own.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TokenLogprob {
    pub token: String,
    pub logprob: f64,
    /// The token's UTF-8 bytes: a character can span tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bytes: Option<Vec<u8>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub top_logprobs: Vec<TokenLogprob>,
}

/// Ollama's metrics, on the `done` chunk only: durations in nanoseconds,
/// counts in tokens, from the upstream's `usage` or llama-server's `timings`.
#[derive(Debug, Serialize, Deserialize, Default, Clone, PartialEq)]
pub struct OllamaMetrics {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_duration: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub load_duration: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_eval_count: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_eval_cached_count: Option<u64>,
    /// Not Ollama's: the part of `prompt_eval_count` written to a provider's cache.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_eval_cache_write_count: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_eval_duration: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eval_count: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eval_duration: Option<u64>,
}

// OpenAI types

#[derive(Debug, Serialize, PartialEq, Default)]
pub struct OAIMessage {
    pub role: String,
    /// A string, or an array of content parts for a multimodal message.
    pub content: serde_json::Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<OAIToolCall>>,
    /// On a `role: "tool"` message, the tool and the call the result is for.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl OAIMessage {
    /// A plain text message.
    pub fn text(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: serde_json::Value::String(content.into()),
            ..Default::default()
        }
    }
}

/// OpenAI's tool call: `function.arguments` is a JSON-encoded string, not an
/// object as in [`OllamaToolCall`].
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct OAIToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub type_: &'static str,
    pub function: OAIToolCallFunction,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct OAIToolCallFunction {
    pub name: String,
    pub arguments: String,
}

/// One [`OllamaMessage`] as an OpenAI message: `images` become `image_url`
/// (or `input_audio`) parts after the text, `tool_calls` get re-encoded
/// arguments and an id where they lack one, and a tool result's `tool_name` and
/// `tool_call_id` become `name` and `tool_call_id`.
pub fn ollama_message_to_oai(m: &OllamaMessage) -> OAIMessage {
    let content = match &m.images {
        Some(images) if !images.is_empty() => {
            let mut parts = Vec::with_capacity(images.len() + 1);
            if !m.content.is_empty() {
                parts.push(serde_json::json!({ "type": "text", "text": m.content }));
            }
            for image in images {
                // Ollama's `images` also carries audio.
                if let Some(format) = audio_format_base64(image) {
                    parts.push(serde_json::json!({
                        "type": "input_audio",
                        "input_audio": { "data": image, "format": format }
                    }));
                } else {
                    parts.push(serde_json::json!({
                        "type": "image_url",
                        "image_url": { "url": image_data_uri(image) }
                    }));
                }
            }
            serde_json::Value::Array(parts)
        }
        _ => serde_json::Value::String(m.content.clone()),
    };
    let tool_calls = m.tool_calls.as_ref().map(|calls| {
        calls
            .iter()
            .map(|c| OAIToolCall {
                id: c
                    .id
                    .clone()
                    .filter(|id| !id.is_empty())
                    .unwrap_or_else(|| format!("call_{}", gen_id())),
                type_: "function",
                function: OAIToolCallFunction {
                    name: c.function.name.clone(),
                    arguments: c.function.arguments.to_string(),
                },
            })
            .collect()
    });
    OAIMessage {
        role: m.role.clone(),
        content,
        tool_calls,
        name: m.tool_name.clone(),
        tool_call_id: m.tool_call_id.clone(),
    }
}

/// A bare base64 image as a `data:` URI. The `image/png` label is a
/// placeholder: llama.cpp sniffs the real format. A data URI passes through.
pub fn image_data_uri(base64_bytes: &str) -> String {
    if base64_bytes.starts_with("data:") {
        base64_bytes.to_string()
    } else {
        format!("data:image/png;base64,{base64_bytes}")
    }
}

/// The audio format of bare base64, from its first 12 bytes (16 chars), by
/// llama.cpp's own rules. `None` is an image.
pub fn audio_format_base64(base64_bytes: &str) -> Option<&'static str> {
    use base64::Engine as _;
    let head = base64::engine::general_purpose::STANDARD
        .decode(base64_bytes.get(..16)?)
        .ok()?;
    match head.as_slice() {
        [b'R', b'I', b'F', b'F', _, _, _, _, b'W', b'A', b'V', b'E'] => Some("wav"),
        [b'I', b'D', b'3', ..] | [0xFF, 0xE0..=0xFF, ..] => Some("mp3"),
        [b'f', b'L', b'a', b'C', ..] => Some("flac"),
        _ => None,
    }
}

#[derive(Debug, Serialize, Default)]
pub struct OAIChatRequest {
    pub model: String,
    pub messages: Vec<OAIMessage>,
    pub stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    // The daemon fills in `DEFAULT_REPEAT_PENALTY` where this is `None`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub repeat_penalty: Option<f32>,
    // Left out, not `null`, unless the client asked for a thinking override.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chat_template_kwargs: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_format: Option<serde_json::Value>,
    /// The rest of Ollama's `options`. `top_k`, `min_p`, `typical_p` and
    /// `repeat_last_n` are llama.cpp extensions, dropped for a provider like
    /// `repeat_penalty`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frequency_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub typical_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub repeat_last_n: Option<u32>,
    /// `true` or left out: llama-server refuses `top_logprobs` without it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_logprobs: Option<i64>,
    /// `{"include_usage": true}` for a typed request, which buys the counts
    /// of Ollama's `done` chunk.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream_options: Option<serde_json::Value>,
    // llama-server's thinking budget and its closing message.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_budget_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_budget_message: Option<&'static str>,
}

/// Ollama's default `repeat_penalty` (1.0, which is also llama-server's), used
/// where a request sets none so the upstream always gets an explicit value.
pub const DEFAULT_REPEAT_PENALTY: f32 = 1.0;

#[derive(Debug, Deserialize)]
pub struct OAIChunk {
    #[serde(default)]
    pub choices: Vec<OAIChunkChoice>,
    /// The trailing usage chunk, or llama-server's final chunk.
    #[serde(default)]
    pub usage: Option<OAIUsage>,
    /// llama-server's own timings on its final chunk.
    #[serde(default)]
    pub timings: Option<LlamaTimings>,
    /// The provider's in-band `{"error": ...}`, `null` where there is none.
    #[serde(default)]
    pub error: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize, Default, Clone, Copy)]
pub struct OAIUsage {
    #[serde(default)]
    pub prompt_tokens: u64,
    #[serde(default)]
    pub completion_tokens: u64,
    #[serde(default)]
    pub total_tokens: u64,
    #[serde(default, deserialize_with = "null_as_default")]
    pub prompt_tokens_details: OAIPromptTokensDetails,
    #[serde(default, deserialize_with = "null_as_default")]
    pub completion_tokens_details: OAICompletionTokensDetails,
}

impl OAIUsage {
    /// The output billed and the thinking among it
    /// ([`super::openai::billed_output`]).
    pub(super) fn output(&self) -> (u64, u64) {
        let (output, reasoning) = super::openai::billed_output(
            self.prompt_tokens,
            self.completion_tokens,
            self.completion_tokens_details.reasoning_tokens,
            self.total_tokens,
        );
        (output, reasoning.unwrap_or(0))
    }
}

/// A field that may be absent or `null`, either of which is the default:
/// `#[serde(default)]` alone takes only the absent one.
fn null_as_default<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Default + Deserialize<'de>,
{
    Ok(Option::<T>::deserialize(deserializer)?.unwrap_or_default())
}

#[derive(Debug, Deserialize, Default, Clone, Copy)]
pub struct OAICompletionTokensDetails {
    #[serde(default)]
    pub reasoning_tokens: Option<u64>,
}

#[derive(Debug, Deserialize, Default, Clone, Copy)]
pub struct OAIPromptTokensDetails {
    #[serde(default)]
    pub cached_tokens: Option<u64>,
    #[serde(default)]
    pub cache_write_tokens: Option<u64>,
}

#[derive(Debug, Deserialize, Default, Clone, Copy)]
pub struct LlamaTimings {
    #[serde(default)]
    pub prompt_n: u64,
    #[serde(default)]
    pub prompt_ms: f64,
    #[serde(default)]
    pub cache_n: Option<u64>,
    #[serde(default)]
    pub predicted_n: u64,
    #[serde(default)]
    pub predicted_ms: f64,
}

#[derive(Debug, Deserialize)]
pub struct OAIChunkChoice {
    pub delta: OAIChunkDelta,
    pub finish_reason: Option<String>,
    /// `{"content": [...]}` for a request that set `logprobs`, else absent
    /// or `null`. Kept as text: only the Ollama dialect reads it, and a
    /// shape of the provider's own must not cost the chunk its text.
    #[serde(default)]
    pub logprobs: Option<Box<serde_json::value::RawValue>>,
}

#[derive(Debug, Deserialize)]
pub struct OAIChunkDelta {
    pub content: Option<String>,
    /// Reasoning text, spelled `reasoning_content` (llama-server), `reasoning`
    /// (vLLM) or `thinking`.
    pub reasoning_content: Option<String>,
    pub reasoning: Option<String>,
    pub thinking: Option<String>,
    #[serde(default)]
    pub tool_calls: Option<Vec<OAIToolCallDelta>>,
}

/// One fragment of a streamed tool call: `id` and `name` usually arrive whole
/// in the first delta of an `index`, `arguments` as pieces of a JSON string.
#[derive(Debug, Deserialize, Default)]
pub struct OAIToolCallDelta {
    /// Absent from Gemini's OpenAI-compatible endpoint; the call's position
    /// stands in for it.
    #[serde(default)]
    pub index: Option<usize>,
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub function: Option<OAIToolCallFunctionDelta>,
}

#[derive(Debug, Deserialize, Default)]
pub struct OAIToolCallFunctionDelta {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub arguments: Option<String>,
}

/// One tool call's fragments ([`OAIToolCallDelta`]) put together.
#[derive(Default, Clone)]
pub struct ToolCallAccumulator {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

/// The tool-call deltas of an SSE payload; none for `[DONE]`, a payload
/// without any, or one that does not parse.
pub fn oai_chunk_tool_call_deltas(payload: &str) -> Vec<OAIToolCallDelta> {
    if payload == "[DONE]" {
        return Vec::new();
    }
    serde_json::from_str::<OAIChunk>(payload)
        .ok()
        .and_then(|c| c.choices.into_iter().next())
        .and_then(|c| c.delta.tool_calls)
        .unwrap_or_default()
}

/// Folds an SSE payload's tool-call deltas into `acc` by `index`.
pub fn accumulate_tool_call_deltas(
    payload: &str,
    acc: &std::cell::RefCell<std::collections::BTreeMap<usize, ToolCallAccumulator>>,
) {
    let deltas = oai_chunk_tool_call_deltas(payload);
    if deltas.is_empty() {
        return;
    }
    let mut acc = acc.borrow_mut();
    for (position, delta) in deltas.into_iter().enumerate() {
        let entry = acc.entry(delta.index.unwrap_or(position)).or_default();
        if let Some(id) = delta.id.filter(|id| !id.is_empty()) {
            if entry.id.is_empty() {
                entry.id = id;
            }
        }
        if let Some(f) = delta.function {
            if let Some(name) = f.name {
                entry.name.push_str(&name);
            }
            if let Some(args) = f.arguments {
                entry.arguments.push_str(&args);
            }
        }
    }
}

/// The accumulated calls as Ollama's `tool_calls`, with `arguments` parsed
/// back to an object; `None` when there are none.
pub fn finalize_tool_calls(
    acc: &std::collections::BTreeMap<usize, ToolCallAccumulator>,
) -> Option<Vec<OllamaToolCall>> {
    if acc.is_empty() {
        return None;
    }
    Some(
        acc.iter()
            .map(|(index, c)| OllamaToolCall {
                // Ollama mints `call_<...>` for a backend that sent none.
                id: Some(if c.id.is_empty() {
                    format!("call_{}", gen_id())
                } else {
                    c.id.clone()
                }),
                function: OllamaToolCallFunction {
                    index: *index,
                    name: c.name.clone(),
                    arguments: serde_json::from_str(&c.arguments)
                        .unwrap_or_else(|_| serde_json::json!({})),
                },
            })
            .collect(),
    )
}

pub fn bool_true() -> bool {
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_to_response_format_maps_json_string_and_schema_object() {
        assert_eq!(
            format_to_response_format(&Some(serde_json::json!("json"))),
            Some(serde_json::json!({ "type": "json_object" }))
        );
        let schema = serde_json::json!({
            "type": "object",
            "properties": { "answer": { "type": "string" } }
        });
        assert_eq!(
            format_to_response_format(&Some(schema.clone())),
            Some(serde_json::json!({
                "type": "json_schema",
                "json_schema": { "name": "response", "schema": schema, "strict": true }
            }))
        );
    }

    #[test]
    fn format_to_response_format_is_a_no_op_when_absent_or_unrecognized() {
        assert_eq!(format_to_response_format(&None), None);
        // Ollama documents only "json" and a schema object, anything else
        // (a bare bool/number/other string) has no equivalent, same as an
        // unrecognized `think` shape in think_to_chat_template_kwargs.
        assert_eq!(
            format_to_response_format(&Some(serde_json::json!(true))),
            None
        );
        assert_eq!(
            format_to_response_format(&Some(serde_json::json!("text"))),
            None
        );
    }

    #[test]
    fn ollama_message_to_oai_plain_text_has_string_content_and_no_extras() {
        let m = OllamaMessage {
            role: "user".into(),
            content: "hi".into(),
            ..Default::default()
        };
        let oai = ollama_message_to_oai(&m);
        assert_eq!(oai.role, "user");
        assert_eq!(oai.content, serde_json::json!("hi"));
        assert_eq!(oai.tool_calls, None);
        assert_eq!(oai.name, None);
    }

    #[test]
    fn ollama_message_to_oai_with_images_builds_a_content_parts_array() {
        let m = OllamaMessage {
            role: "user".into(),
            content: "what is this?".into(),
            images: Some(vec!["Zm9v".into()]),
            ..Default::default()
        };
        let oai = ollama_message_to_oai(&m);
        assert_eq!(
            oai.content,
            serde_json::json!([
                { "type": "text", "text": "what is this?" },
                { "type": "image_url", "image_url": { "url": "data:image/png;base64,Zm9v" } }
            ])
        );
    }

    #[test]
    fn ollama_message_to_oai_with_only_an_image_omits_the_empty_text_part() {
        let m = OllamaMessage {
            role: "user".into(),
            images: Some(vec!["Zm9v".into()]),
            ..Default::default()
        };
        let oai = ollama_message_to_oai(&m);
        assert_eq!(
            oai.content,
            serde_json::json!([
                { "type": "image_url", "image_url": { "url": "data:image/png;base64,Zm9v" } }
            ])
        );
    }

    #[test]
    fn ollama_message_to_oai_carries_tool_calls_and_re_encodes_arguments_as_a_string() {
        let m = OllamaMessage {
            role: "assistant".into(),
            tool_calls: Some(vec![OllamaToolCall {
                id: None,
                function: OllamaToolCallFunction {
                    index: 0,
                    name: "get_weather".into(),
                    arguments: serde_json::json!({ "city": "nyc" }),
                },
            }]),
            ..Default::default()
        };
        let oai = ollama_message_to_oai(&m);
        let calls = oai.tool_calls.expect("tool_calls must be carried over");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "get_weather");
        // OpenAI's function.arguments is a JSON-*encoded string*, unlike
        // Ollama's already-decoded object.
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&calls[0].function.arguments).unwrap(),
            serde_json::json!({ "city": "nyc" })
        );
    }

    #[test]
    fn ollama_message_to_oai_maps_tool_name_to_name_on_a_tool_result_message() {
        let m = OllamaMessage {
            role: "tool".into(),
            content: "72F and sunny".into(),
            tool_name: Some("get_weather".into()),
            tool_call_id: Some("call_abc".into()),
            ..Default::default()
        };
        let oai = ollama_message_to_oai(&m);
        assert_eq!(oai.name.as_deref(), Some("get_weather"));
        assert_eq!(oai.tool_call_id.as_deref(), Some("call_abc"));
    }

    /// A call's own id (`api.ToolCall.ID`) is kept, so a strict template
    /// can match its result; one without gets a `call_` id.
    #[test]
    fn ollama_message_to_oai_keeps_a_tool_calls_own_id() {
        let m = OllamaMessage {
            role: "assistant".into(),
            tool_calls: Some(vec![
                OllamaToolCall {
                    id: Some("call_given".into()),
                    ..Default::default()
                },
                OllamaToolCall::default(),
                OllamaToolCall {
                    id: Some(String::new()),
                    ..Default::default()
                },
            ]),
            ..Default::default()
        };
        let calls = ollama_message_to_oai(&m).tool_calls.unwrap();
        assert_eq!(calls[0].id, "call_given");
        assert!(calls[1].id.starts_with("call_"), "{}", calls[1].id);
        assert!(calls[2].id.starts_with("call_"), "{}", calls[2].id);
    }

    /// The system prompt and images of a generate request become the
    /// system turn and the user turn's image parts.
    #[test]
    fn generate_system_and_images_become_messages() {
        let user = OllamaMessage {
            role: "user".into(),
            content: "what is this".into(),
            images: Some(vec!["AAAA".into()]),
            ..Default::default()
        };
        let oai = ollama_message_to_oai(&user);
        assert_eq!(oai.content[0]["text"], "what is this");
        assert_eq!(oai.content[1]["type"], "image_url");
    }

    #[test]
    fn image_data_uri_wraps_bare_base64_and_passes_through_existing_data_uris() {
        assert_eq!(image_data_uri("Zm9v"), "data:image/png;base64,Zm9v");
        assert_eq!(
            image_data_uri("data:image/jpeg;base64,Zm9v"),
            "data:image/jpeg;base64,Zm9v"
        );
    }

    /// Regression test for OpenAI's own streaming tool-call shape: `id`
    /// and `function.name` normally arrive whole in the first delta for a
    /// given `index`, while `function.arguments` is only complete, valid
    /// JSON once every fragment across possibly-many chunks is
    /// concatenated, never fragment-by-fragment.
    #[test]
    fn tool_call_accumulator_assembles_fragmented_streaming_deltas() {
        let acc = std::cell::RefCell::new(std::collections::BTreeMap::new());
        accumulate_tool_call_deltas(
            r#"{"choices":[{"delta":{"tool_calls":[
                {"index":0,"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":"}}
            ]},"finish_reason":null}]}"#,
            &acc,
        );
        accumulate_tool_call_deltas(
            r#"{"choices":[{"delta":{"tool_calls":[
                {"index":0,"function":{"arguments":"\"nyc\"}"}}
            ]},"finish_reason":null}]}"#,
            &acc,
        );
        let calls = finalize_tool_calls(&acc.borrow()).expect("must assemble one tool call");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(
            calls[0].function.arguments,
            serde_json::json!({ "city": "nyc" })
        );
    }

    #[test]
    fn finalize_tool_calls_is_none_when_no_tool_calls_were_made() {
        assert_eq!(
            finalize_tool_calls(&std::collections::BTreeMap::new()),
            None
        );
    }

    #[test]
    fn finalize_tool_calls_falls_back_to_an_empty_object_on_unparseable_arguments() {
        let mut acc = std::collections::BTreeMap::new();
        acc.insert(
            0,
            ToolCallAccumulator {
                name: "f".into(),
                arguments: "not json".into(),
                ..Default::default()
            },
        );
        let calls = finalize_tool_calls(&acc).unwrap();
        assert_eq!(calls[0].function.arguments, serde_json::json!({}));
    }

    #[test]
    fn oai_chunk_tool_call_deltas_is_empty_for_done_sentinel_and_ordinary_content() {
        assert!(oai_chunk_tool_call_deltas("[DONE]").is_empty());
        assert!(oai_chunk_tool_call_deltas(
            r#"{"choices":[{"delta":{"content":"hi"},"finish_reason":null}]}"#
        )
        .is_empty());
    }

    #[test]
    fn finalize_tool_calls_mints_distinct_hex_ids_for_empty_ids() {
        let mut acc = std::collections::BTreeMap::new();
        for (i, name) in [(0, "a"), (1, "b")] {
            acc.insert(
                i,
                ToolCallAccumulator {
                    id: String::new(),
                    name: name.into(),
                    arguments: "{}".into(),
                },
            );
        }
        let calls = finalize_tool_calls(&acc).unwrap();
        let id0 = calls[0].id.as_deref().unwrap();
        let id1 = calls[1].id.as_deref().unwrap();
        assert_ne!(id0, id1);
        for id in [id0, id1] {
            let hex = id.strip_prefix("call_").expect("call_ prefix");
            assert_eq!(hex.len(), 32, "{id}");
            assert!(hex.bytes().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f')));
        }
    }
}
