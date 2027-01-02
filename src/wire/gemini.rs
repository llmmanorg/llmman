//! The Gemini `generateContent` client dialect: a request onto an OpenAI chat
//! completion, and a chat-completions stream back into Gemini's SSE events or
//! one folded response.

use serde::Deserialize;

use super::sse::{data_payload, oai_chunk_to_content};
use super::types::{accumulate_tool_call_deltas, format_to_response_format, ToolCallAccumulator};
use super::types::{OAIChatRequest, OAIChunk, OAIMessage, OAIToolCall, OAIToolCallFunction};
use base64::Engine as _;

// ---------------------------------------------------------------------------
// Gemini API types (AGY integration)
// ---------------------------------------------------------------------------

/// Google's API takes every field in camelCase or snake_case, and its own
/// REST examples mix the two; the fields are camelCase once parsed.
#[derive(Debug, Deserialize)]
pub struct GeminiRequest {
    #[serde(default)]
    pub contents: Vec<GeminiContent>,
    #[serde(default, rename = "systemInstruction", alias = "system_instruction")]
    pub system_instruction: Option<GeminiContent>,
    #[serde(
        default,
        rename = "generationConfig",
        alias = "generation_config",
        deserialize_with = "generation_config"
    )]
    pub generation_config: Option<serde_json::Value>,
    #[serde(default, deserialize_with = "tools")]
    pub tools: Option<serde_json::Value>,
    #[serde(
        default,
        rename = "toolConfig",
        alias = "tool_config",
        deserialize_with = "tool_config"
    )]
    pub tool_config: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
pub struct GeminiContent {
    #[serde(default)]
    pub role: String,
    #[serde(default, deserialize_with = "parts")]
    pub parts: Vec<serde_json::Value>,
}

/// Renames the snake_case keys of one object, leaving the values alone: they
/// can hold the caller's own names, such as a function's arguments.
fn camel_case_keys(value: &mut serde_json::Value) {
    let Some(object) = value.as_object_mut() else {
        return;
    };
    if !object.keys().any(|key| key.contains('_')) {
        return;
    }
    for (key, value) in std::mem::take(object) {
        let mut words = key.split('_');
        let mut camel = words.next().unwrap_or_default().to_string();
        for word in words {
            let mut chars = word.chars();
            camel.extend(chars.next().map(|first| first.to_ascii_uppercase()));
            camel.push_str(chars.as_str());
        }
        object.insert(camel, value);
    }
}

fn camel_case_member(value: &mut serde_json::Value, key: &str) {
    if let Some(member) = value.get_mut(key) {
        camel_case_keys(member);
    }
}

fn parts<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<serde_json::Value>, D::Error> {
    let mut parts = Vec::<serde_json::Value>::deserialize(d)?;
    for part in &mut parts {
        camel_case_keys(part);
        camel_case_member(part, "inlineData");
    }
    Ok(parts)
}

fn generation_config<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<Option<serde_json::Value>, D::Error> {
    let mut config = Option::<serde_json::Value>::deserialize(d)?;
    if let Some(config) = &mut config {
        camel_case_keys(config);
        camel_case_member(config, "thinkingConfig");
    }
    Ok(config)
}

fn tools<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<serde_json::Value>, D::Error> {
    let mut tools = Option::<serde_json::Value>::deserialize(d)?;
    for tool in tools
        .iter_mut()
        .filter_map(serde_json::Value::as_array_mut)
        .flatten()
    {
        camel_case_keys(tool);
        for declaration in tool
            .get_mut("functionDeclarations")
            .and_then(serde_json::Value::as_array_mut)
            .into_iter()
            .flatten()
        {
            camel_case_keys(declaration);
        }
    }
    Ok(tools)
}

fn tool_config<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<Option<serde_json::Value>, D::Error> {
    let mut config = Option::<serde_json::Value>::deserialize(d)?;
    if let Some(config) = &mut config {
        camel_case_keys(config);
        camel_case_member(config, "functionCallingConfig");
    }
    Ok(config)
}

/// Converts Gemini content parts into the OpenAI-compatible content shape.
pub fn gemini_content(parts: &[serde_json::Value]) -> Result<serde_json::Value, String> {
    let mut content = Vec::new();
    for part in parts {
        // Replayed reasoning must not become visible assistant content.
        if part.get("thought").and_then(serde_json::Value::as_bool) == Some(true) {
            continue;
        }
        if let Some(text) = part.get("text").and_then(serde_json::Value::as_str) {
            content.push(serde_json::json!({"type": "text", "text": text}));
        } else if let Some(data) = part.get("inlineData") {
            let mime_type = data
                .get("mimeType")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default();
            // `None` for a picture, else the audio format.
            let audio = match mime_type {
                "image/png" | "image/jpeg" | "image/webp" | "image/gif" => None,
                "audio/wav" | "audio/x-wav" => Some("wav"),
                "audio/mpeg" | "audio/mp3" => Some("mp3"),
                "audio/flac" | "audio/x-flac" => Some("flac"),
                other => {
                    return Err(format!(
                        "unsupported attachment type {other:?}: use a PNG, JPEG, WebP or GIF \
                         picture, or WAV, MP3 or FLAC audio"
                    ))
                }
            };
            let bytes = data
                .get("data")
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| "Gemini inlineData requires base64 data".to_string())?;
            base64::engine::general_purpose::STANDARD
                .decode(bytes)
                .map_err(|_| "Gemini inlineData must be valid base64".to_string())?;
            content.push(match audio {
                Some(format) => serde_json::json!({
                    "type": "input_audio",
                    "input_audio": {"data": bytes, "format": format}
                }),
                None => serde_json::json!({
                    "type": "image_url",
                    "image_url": {"url": format!("data:{mime_type};base64,{bytes}")}
                }),
            });
        } else if part.get("functionCall").is_none() && part.get("functionResponse").is_none() {
            return Err("unsupported Gemini content part".to_string());
        }
    }
    match content.len() {
        0 => Ok(serde_json::Value::String(String::new())),
        1 if content[0]["type"] == "text" => Ok(serde_json::Value::String(
            content[0]["text"].as_str().unwrap_or_default().to_string(),
        )),
        _ => Ok(serde_json::Value::Array(content)),
    }
}

/// Converts a complete Gemini conversation, including function calls, to chat messages.
pub fn gemini_messages(req: &GeminiRequest) -> Result<Vec<OAIMessage>, String> {
    let mut messages = Vec::new();
    let mut pending_calls =
        std::collections::BTreeMap::<String, std::collections::VecDeque<String>>::new();
    let mut used_call_ids = req
        .contents
        .iter()
        .flat_map(|content| &content.parts)
        .flat_map(|part| [part.get("functionCall"), part.get("functionResponse")])
        .flatten()
        .filter_map(|call| call.get("id").and_then(serde_json::Value::as_str))
        .map(str::to_string)
        .collect::<std::collections::BTreeSet<_>>();
    let mut next_call_id = 0;
    let mut new_call_id = |name: &str| loop {
        let id = format!("call_{name}_{next_call_id}");
        next_call_id += 1;
        if used_call_ids.insert(id.clone()) {
            break id;
        }
    };
    if let Some(system) = &req.system_instruction {
        let content = gemini_content(&system.parts)?;
        if content != serde_json::Value::String(String::new()) {
            messages.push(OAIMessage {
                role: "system".into(),
                content,
                tool_calls: None,
                name: None,
                tool_call_id: None,
            });
        }
    }
    for content in &req.contents {
        let role = if content.role == "model" {
            "assistant"
        } else {
            "user"
        };
        let message_content = gemini_content(&content.parts)?;
        let mut calls = Vec::new();
        for call in content
            .parts
            .iter()
            .filter_map(|part| part.get("functionCall"))
        {
            let Some(name) = call.get("name").and_then(serde_json::Value::as_str) else {
                continue;
            };
            let id = call
                .get("id")
                .and_then(serde_json::Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| new_call_id(name));
            pending_calls
                .entry(name.to_string())
                .or_default()
                .push_back(id.clone());
            calls.push(OAIToolCall {
                id,
                type_: "function",
                function: OAIToolCallFunction {
                    name: name.to_string(),
                    arguments: call
                        .get("args")
                        .cloned()
                        .unwrap_or_else(|| serde_json::json!({}))
                        .to_string(),
                },
            });
        }
        let message = (message_content != serde_json::Value::String(String::new())
            || !calls.is_empty())
        .then_some(OAIMessage {
            role: role.to_string(),
            content: message_content,
            tool_calls: (!calls.is_empty()).then_some(calls),
            name: None,
            tool_call_id: None,
        });
        let mut responses = Vec::new();
        for response in content
            .parts
            .iter()
            .filter_map(|part| part.get("functionResponse"))
        {
            let Some(name) = response.get("name").and_then(serde_json::Value::as_str) else {
                continue;
            };
            let id = if let Some(id) = response.get("id").and_then(serde_json::Value::as_str) {
                if let Some(calls) = pending_calls.get_mut(name) {
                    if let Some(index) = calls.iter().position(|call| call == id) {
                        calls.remove(index);
                    }
                }
                id.to_string()
            } else {
                pending_calls
                    .get_mut(name)
                    .and_then(std::collections::VecDeque::pop_front)
                    .unwrap_or_else(|| new_call_id(name))
            };
            responses.push(OAIMessage {
                role: "tool".into(),
                content: serde_json::Value::String(
                    response
                        .get("response")
                        .cloned()
                        .unwrap_or(serde_json::Value::Null)
                        .to_string(),
                ),
                tool_calls: None,
                name: Some(name.to_string()),
                tool_call_id: Some(id),
            });
        }
        if role == "assistant" {
            messages.extend(message);
            messages.extend(responses);
        } else {
            messages.extend(responses);
            messages.extend(message);
        }
    }
    Ok(messages)
}

/// Normalize protobuf Schema nodes without changing example/default data.
pub fn normalize_gemini_schema(schema: &mut serde_json::Value) {
    visit_schemas(schema, &normalize_node);
}

fn normalize_node(schema: &mut serde_json::Value) {
    camel_case_keys(schema);
    if let Some(serde_json::Value::String(kind)) = schema.get_mut("type") {
        match kind.as_str() {
            "STRING" | "NUMBER" | "INTEGER" | "BOOLEAN" | "ARRAY" | "OBJECT" | "NULL" => {
                *kind = kind.to_ascii_lowercase();
            }
            _ => {}
        }
    }
    // Protobuf's JSON writes a 64-bit integer as a string.
    for key in [
        "minItems",
        "maxItems",
        "minLength",
        "maxLength",
        "minProperties",
        "maxProperties",
    ] {
        if let Some(limit) = schema.get_mut(key) {
            if let Some(number) = limit.as_str().and_then(|text| text.parse::<u64>().ok()) {
                *limit = number.into();
            }
        }
    }
}

/// Spells `nullable` as JSON Schema does. Only for a response: a chat template
/// may read `nullable`, and a `type` that is one string, in a tool's schema.
fn allow_null(schema: &mut serde_json::Value) {
    let Some(object) = schema.as_object_mut() else {
        return;
    };
    if object.get("nullable") != Some(&true.into()) {
        return;
    }
    object.shift_remove("nullable");
    if let Some(kind) = object.get_mut("type").filter(|kind| kind.is_string()) {
        *kind = serde_json::json!([kind.take(), "null"]);
    }
    for (key, null) in [
        ("enum", serde_json::Value::Null),
        ("anyOf", serde_json::json!({"type": "null"})),
    ] {
        if let Some(options) = object
            .get_mut(key)
            .and_then(serde_json::Value::as_array_mut)
        {
            options.push(null);
        }
    }
}

/// Runs `visit` on a schema and on every schema inside it.
fn visit_schemas(schema: &mut serde_json::Value, visit: &impl Fn(&mut serde_json::Value)) {
    visit(schema);
    for key in ["properties", "$defs", "definitions"] {
        if let Some(map) = schema
            .get_mut(key)
            .and_then(serde_json::Value::as_object_mut)
        {
            for child in map.values_mut() {
                visit_schemas(child, visit);
            }
        }
    }
    for key in ["items", "additionalProperties"] {
        if let Some(child) = schema.get_mut(key) {
            visit_schemas(child, visit);
        }
    }
    for key in ["anyOf", "oneOf", "allOf", "prefixItems"] {
        if let Some(variants) = schema
            .get_mut(key)
            .and_then(serde_json::Value::as_array_mut)
        {
            for variant in variants {
                visit_schemas(variant, visit);
            }
        }
    }
}

pub fn gemini_tools(
    tools: &Option<serde_json::Value>,
    config: &Option<serde_json::Value>,
) -> Option<serde_json::Value> {
    let allowed_names = config
        .as_ref()
        .and_then(|config| config.get("functionCallingConfig"))
        .filter(|config| config.get("mode").and_then(serde_json::Value::as_str) == Some("ANY"))
        .and_then(|config| config.get("allowedFunctionNames"))
        .and_then(serde_json::Value::as_array)
        .filter(|names| !names.is_empty())
        .map(|names| {
            names
                .iter()
                .filter_map(serde_json::Value::as_str)
                .collect::<std::collections::BTreeSet<_>>()
        });
    let tools = tools
        .as_ref()?
        .as_array()?
        .iter()
        .flat_map(|tool| {
            tool.get("functionDeclarations")
                .and_then(serde_json::Value::as_array)
                .into_iter()
                .flatten()
        })
        .filter_map(|declaration| {
            let name = declaration.get("name")?.as_str()?;
            if allowed_names
                .as_ref()
                .is_some_and(|names| !names.contains(name))
            {
                return None;
            }
            let parameters = declaration
                .get("parametersJsonSchema")
                .cloned()
                .or_else(|| {
                    declaration.get("parameters").cloned().map(|mut schema| {
                        normalize_gemini_schema(&mut schema);
                        schema
                    })
                })
                .unwrap_or_else(|| serde_json::json!({"type": "object"}));
            let mut function = serde_json::json!({"name": name, "parameters": parameters});
            if let Some(description) = declaration.get("description") {
                function["description"] = description.clone();
            }
            Some(serde_json::json!({"type": "function", "function": function}))
        })
        .collect::<Vec<_>>();
    (!tools.is_empty()).then_some(serde_json::Value::Array(tools))
}

pub fn gemini_tool_choice(
    config: &Option<serde_json::Value>,
) -> Result<Option<serde_json::Value>, String> {
    let Some(config) = config
        .as_ref()
        .and_then(|config| config.get("functionCallingConfig"))
    else {
        return Ok(None);
    };
    let mode = config
        .get("mode")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("AUTO");
    let names = config
        .get("allowedFunctionNames")
        .and_then(serde_json::Value::as_array)
        .map(|names| {
            names
                .iter()
                .filter_map(serde_json::Value::as_str)
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    match (mode, names.as_slice()) {
        ("AUTO", []) => Ok(None),
        ("NONE", []) => Ok(Some(serde_json::json!("none"))),
        ("ANY", _) => Ok(Some(serde_json::json!("required"))),
        _ => Err("unsupported Gemini functionCallingConfig".to_string()),
    }
}

/// Maps backend completion reasons to Gemini's finish-reason vocabulary.
pub fn gemini_finish_reason(reason: Option<&str>) -> &'static str {
    match reason {
        Some("length") | Some("max_tokens") => "MAX_TOKENS",
        Some("content_filter") => "SAFETY",
        _ => "STOP",
    }
}

/// Rewrites one OpenAI SSE payload into a Gemini SSE payload.
pub fn gemini_sse_line(
    payload: &str,
    calls: &std::cell::RefCell<std::collections::BTreeMap<usize, ToolCallAccumulator>>,
    finished: &std::cell::Cell<bool>,
) -> String {
    gemini_sse_event(payload, calls, finished)
        .map(|event| format!("data: {event}\n\n"))
        .unwrap_or_default()
}

/// The Gemini event one OpenAI SSE payload becomes, or `None` for a
/// payload with nothing to relay (an empty delta, `[DONE]` after the
/// finish chunk). A backend `{"error": ...}` payload is relayed as is.
pub fn gemini_sse_event(
    payload: &str,
    calls: &std::cell::RefCell<std::collections::BTreeMap<usize, ToolCallAccumulator>>,
    finished: &std::cell::Cell<bool>,
) -> Option<serde_json::Value> {
    if let Ok(event) = serde_json::from_str::<serde_json::Value>(payload) {
        if event.get("error").is_some_and(|error| !error.is_null()) {
            return Some(event);
        }
    }
    accumulate_tool_call_deltas(payload, calls);
    let usage = gemini_usage_metadata(payload);
    let Some((content, thinking, done)) = oai_chunk_to_content(payload) else {
        return usage.map(|usage| serde_json::json!({"usageMetadata": usage}));
    };
    // `[DONE]` is framing, not a finish: only a chunk with a finish reason
    // ends the candidate, so a stream cut before one is not a complete reply.
    let finish_reason = done
        .as_deref()
        .filter(|reason| !reason.is_empty())
        .map(|reason| gemini_finish_reason(Some(reason)));

    if let Some(finish_reason) = finish_reason.filter(|_| !finished.replace(true)) {
        let calls = calls.borrow();
        let mut used: std::collections::BTreeSet<String> = calls
            .values()
            .filter(|call| !call.id.is_empty())
            .map(|call| call.id.clone())
            .collect();
        let tool_parts = calls
            .iter()
            .map(|(index, call)| {
                let id = if !call.id.is_empty() {
                    call.id.clone()
                } else {
                    unused_id(format!("call_{}_{}", call.name, index), &mut used)
                };
                serde_json::json!({
                    "functionCall": {
                        "id": id,
                        "name": call.name,
                        "args": serde_json::from_str::<serde_json::Value>(&call.arguments)
                            .ok()
                            .filter(serde_json::Value::is_object)
                            .unwrap_or_else(|| serde_json::json!({}))
                    }
                })
            })
            .collect::<Vec<_>>();
        let parts = gemini_parts(thinking.as_deref(), &content, tool_parts);
        Some(gemini_response(parts, Some(finish_reason), usage))
    } else {
        let parts = gemini_parts(thinking.as_deref(), &content, Vec::new());
        if !parts.is_empty() {
            Some(gemini_response(parts, None, usage))
        } else {
            usage.map(|usage| serde_json::json!({"usageMetadata": usage}))
        }
    }
}

/// `base`, or `base` with a number added where `used` already has it; then
/// taken.
fn unused_id(base: String, used: &mut std::collections::BTreeSet<String>) -> String {
    let mut id = base.clone();
    let mut n = 1;
    while !used.insert(id.clone()) {
        n += 1;
        id = format!("{base}_{n}");
    }
    id
}

/// A candidate's parts in Gemini's order: thoughts, visible text, calls.
pub fn gemini_parts(
    thought: Option<&str>,
    text: &str,
    calls: Vec<serde_json::Value>,
) -> Vec<serde_json::Value> {
    let mut parts = Vec::new();
    if let Some(thought) = thought.filter(|thought| !thought.is_empty()) {
        parts.push(serde_json::json!({"text": thought, "thought": true}));
    }
    if !text.is_empty() {
        parts.push(serde_json::json!({"text": text}));
    }
    parts.extend(calls);
    parts
}

/// One `GenerateContentResponse` (or stream chunk) around a single candidate.
pub fn gemini_response(
    parts: Vec<serde_json::Value>,
    finish_reason: Option<&str>,
    usage: Option<serde_json::Value>,
) -> serde_json::Value {
    let mut candidate = serde_json::json!({
        "content": {"role": "model", "parts": parts},
        "index": 0,
    });
    if let Some(reason) = finish_reason {
        candidate["finishReason"] = reason.into();
    }
    let mut response = serde_json::json!({"candidates": [candidate]});
    if let Some(usage) = usage {
        response["usageMetadata"] = usage;
    }
    response
}

/// Folds a backend SSE stream into the one response a `generateContent`
/// caller expects. `Err` carries the backend's `{"error": ...}` event, or
/// one for a stream that ended before its finish chunk.
pub fn fold_gemini_stream<I, S>(lines: I) -> Result<serde_json::Value, serde_json::Value>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let calls = std::cell::RefCell::new(std::collections::BTreeMap::new());
    let finished = std::cell::Cell::new(false);
    let mut thought = String::new();
    let mut text = String::new();
    let mut function_calls = Vec::new();
    let mut finish_reason = None;
    let mut usage = None;
    for line in lines {
        let Some(payload) = data_payload(line.as_ref()) else {
            continue;
        };
        let Some(event) = gemini_sse_event(payload, &calls, &finished) else {
            continue;
        };
        if event.get("error").is_some() {
            return Err(event);
        }
        if let Some(reported) = event.get("usageMetadata") {
            usage = Some(reported.clone());
        }
        let candidate = &event["candidates"][0];
        if let Some(reason) = candidate["finishReason"].as_str() {
            finish_reason = Some(reason.to_string());
        }
        for part in candidate["content"]["parts"]
            .as_array()
            .into_iter()
            .flatten()
        {
            if part.get("functionCall").is_some() {
                function_calls.push(part.clone());
            } else if let Some(delta) = part["text"].as_str() {
                if part["thought"] == true {
                    thought.push_str(delta);
                } else {
                    text.push_str(delta);
                }
            }
        }
    }
    let Some(finish_reason) = finish_reason else {
        return Err(serde_json::json!({
            "error": {
                "code": 502,
                "message": "upstream stream ended before completion",
                "status": "UNAVAILABLE",
            }
        }));
    };
    let parts = gemini_parts(Some(&thought), &text, function_calls);
    Ok(gemini_response(parts, Some(&finish_reason), usage))
}

/// Translates a chat-completion SSE stream into Gemini's SSE events, or
/// folds it into one `generateContent` response.
///
/// Feed each upstream line to [`StreamConverter::line`]; each returns the
/// SSE text to relay. Tool calls are held until the finish chunk, then sent
/// whole.
#[derive(Default)]
pub struct StreamConverter {
    calls: std::cell::RefCell<std::collections::BTreeMap<usize, ToolCallAccumulator>>,
    finished: std::cell::Cell<bool>,
    failed: bool,
}

impl StreamConverter {
    pub fn new() -> Self {
        Self::default()
    }

    /// Translates one upstream SSE line, line ending already stripped; a line
    /// that is not a `data: ` payload translates to nothing.
    pub fn line(&mut self, line: &str) -> String {
        data_payload(line).map_or_else(String::new, |payload| {
            gemini_sse_line(payload, &self.calls, &self.finished)
        })
    }

    /// End of the upstream stream. Gemini's stream has no terminator, so
    /// there is nothing to add.
    pub fn finish(&mut self) -> String {
        String::new()
    }

    /// Whether the last [`StreamConverter::fold`] was an error: the
    /// backend's in-band error, or a stream that ended before its finish.
    pub fn failed(&self) -> bool {
        self.failed
    }

    /// The one response a `generateContent` caller expects, or the error
    /// event ([`fold_gemini_stream`]).
    pub fn fold<I, S>(&mut self, lines: I) -> serde_json::Value
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        match fold_gemini_stream(lines) {
            Ok(response) => response,
            Err(error) => {
                self.failed = true;
                error
            }
        }
    }
}

/// Extracts OpenAI token usage into Gemini's usage metadata field names.
/// A cached prefix is `cachedContentTokenCount`, inside `promptTokenCount`;
/// reasoning is `thoughtsTokenCount`, outside `candidatesTokenCount`.
pub fn gemini_usage_metadata(payload: &str) -> Option<serde_json::Value> {
    let usage = serde_json::from_str::<OAIChunk>(payload).ok()?.usage?;
    let (output, thoughts) = usage.output();
    let thoughts = thoughts.min(output);
    let mut metadata = serde_json::json!({
        "promptTokenCount": usage.prompt_tokens,
        "candidatesTokenCount": output - thoughts,
        "totalTokenCount": if usage.total_tokens == 0 {
            usage.prompt_tokens + output
        } else {
            usage.total_tokens
        },
    });
    if let Some(cached) = usage.prompt_tokens_details.cached_tokens.filter(|&n| n > 0) {
        metadata["cachedContentTokenCount"] = cached.into();
    }
    if thoughts > 0 {
        metadata["thoughtsTokenCount"] = thoughts.into();
    }
    Some(metadata)
}

/// The Gemini API methods the pinned route serves: `v1beta/models/<model>:<method>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GeminiMethod {
    /// `streamGenerateContent`: the SSE stream AGY's agent loop reads.
    Stream,
    /// `generateContent`: the same answer folded into one JSON object.
    Generate,
    /// `countTokens`: the prompt's token count, no generation.
    CountTokens,
}

impl GeminiMethod {
    /// Whether the method's body is a prompt `llmman log` should record.
    pub fn generates(self) -> bool {
        !matches!(self, Self::CountTokens)
    }
}

/// Splits a Gemini method path into the model AGY named (ignored by the
/// pinned route, but it must be present) and the method it called.
pub fn gemini_method(path: &str) -> Option<(&str, GeminiMethod)> {
    let (model, method) = path.rsplit_once(':')?;
    if model.is_empty() {
        return None;
    }
    let method = match method {
        "streamGenerateContent" => GeminiMethod::Stream,
        "generateContent" => GeminiMethod::Generate,
        "countTokens" => GeminiMethod::CountTokens,
        _ => return None,
    };
    Some((model, method))
}

/// `generationConfig`'s structured output as an OpenAI `response_format`.
/// `responseSchema` may name its types in upper case, as a tool's schema may.
fn gemini_response_format(config: &serde_json::Value) -> Option<serde_json::Value> {
    let mime = config
        .get("responseMimeType")
        .and_then(serde_json::Value::as_str);
    // A bare label, which a schema would put in quotes.
    if mime == Some("text/x.enum") {
        return None;
    }
    let schema = |key: &str| config.get(key).filter(|schema| schema.is_object()).cloned();
    let format = schema("responseJsonSchema")
        .or_else(|| {
            let mut schema = schema("responseSchema")?;
            normalize_gemini_schema(&mut schema);
            visit_schemas(&mut schema, &allow_null);
            Some(schema)
        })
        .or_else(|| (mime == Some("application/json")).then(|| "json".into()));
    let mut format = format_to_response_format(&format)?;
    // Gemini lets a property be optional, which OpenAI's strict mode refuses.
    if let Some(json_schema) = format.get_mut("json_schema") {
        json_schema["strict"] = false.into();
    }
    Some(format)
}

/// Builds the backend chat request for one Gemini request.
pub fn gemini_oai_request(model: String, req: &GeminiRequest) -> anyhow::Result<OAIChatRequest> {
    let generation = req.generation_config.as_ref();
    let field = |key: &str| generation.and_then(|config| config.get(key));
    let float = |key: &str| {
        field(key)
            .and_then(serde_json::Value::as_f64)
            .map(|value| value as f32)
    };
    let count = |key: &str| {
        field(key)
            .and_then(serde_json::Value::as_u64)
            .and_then(|value| u32::try_from(value).ok())
    };
    let seed = field("seed")
        .map(|value| {
            let signed = value
                .as_i64()
                .and_then(|value| i32::try_from(value).ok())
                .ok_or_else(|| {
                    anyhow::anyhow!("Gemini generationConfig.seed must be a signed 32-bit integer")
                })?;
            u64::try_from(signed).map_err(|_| {
                anyhow::anyhow!(
                    "negative Gemini generationConfig.seed is unsupported by this backend adapter"
                )
            })
        })
        .transpose()?;
    let tools = gemini_tools(&req.tools, &req.tool_config);
    // llama-server refuses a `response_format` beside tools.
    let response_format = generation
        .filter(|_| tools.is_none())
        .and_then(gemini_response_format);
    Ok(OAIChatRequest {
        model,
        messages: gemini_messages(req).map_err(|error| anyhow::anyhow!(error))?,
        stream: true,
        temperature: float("temperature"),
        top_p: float("topP"),
        max_tokens: count("maxOutputTokens"),
        // The thinking request travels as the template kwargs a local engine
        // reads, which a provider-bound request turns into `reasoning_effort`.
        chat_template_kwargs: generation
            .and_then(|config| crate::reasoning::Request::from_gemini(config).template_kwargs()),
        tools,
        tool_choice: gemini_tool_choice(&req.tool_config)
            .map_err(|error| anyhow::anyhow!(error))?,
        response_format,
        seed,
        stop: field("stopSequences")
            .and_then(serde_json::Value::as_array)
            .map(|sequences| {
                sequences
                    .iter()
                    .filter_map(serde_json::Value::as_str)
                    .map(str::to_string)
                    .collect()
            }),
        presence_penalty: float("presencePenalty"),
        frequency_penalty: float("frequencyPenalty"),
        top_k: count("topK"),
        stream_options: Some(serde_json::json!({"include_usage": true})),
        ..Default::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cached_prefix_reaches_the_usage_metadata() {
        let cached = gemini_usage_metadata(
            r#"{"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":2,"prompt_tokens_details":{"cached_tokens":6}}}"#,
        )
        .unwrap();
        assert_eq!(cached["promptTokenCount"], 10);
        assert_eq!(cached["cachedContentTokenCount"], 6);
        let thinking = gemini_usage_metadata(
            r#"{"choices":[],"usage":{"prompt_tokens":1,"completion_tokens":9,"completion_tokens_details":{"reasoning_tokens":7}}}"#,
        )
        .unwrap();
        assert_eq!(thinking["candidatesTokenCount"], 2);
        assert_eq!(thinking["thoughtsTokenCount"], 7);
        let plain = gemini_usage_metadata(
            r#"{"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":2}}"#,
        )
        .unwrap();
        assert!(plain.get("cachedContentTokenCount").is_none());
    }

    #[test]
    fn gemini_terminal_stream_event_preserves_content_and_finish_reason() {
        let calls = std::cell::RefCell::new(std::collections::BTreeMap::new());
        let finished = std::cell::Cell::new(false);
        let event = gemini_sse_line(
            r#"{"choices":[{"delta":{"content":"done"},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}"#,
            &calls,
            &finished,
        );

        let payload = event
            .strip_prefix("data: ")
            .and_then(|event| event.strip_suffix("\n\n"))
            .expect("Gemini SSE event");
        let response: serde_json::Value = serde_json::from_str(payload).expect("valid JSON event");
        assert_eq!(
            response["candidates"][0]["content"]["parts"][0]["text"],
            "done"
        );
        assert_eq!(response["candidates"][0]["finishReason"], "STOP");
        assert_eq!(
            response["usageMetadata"],
            serde_json::json!({
                "promptTokenCount": 3,
                "candidatesTokenCount": 2,
                "totalTokenCount": 5,
            })
        );
    }

    /// A call with no id is named after its name and index; where a call the
    /// upstream did name already has that id, the minted one is another.
    #[test]
    fn a_minted_call_id_never_repeats_one_the_upstream_sent() {
        let calls = std::cell::RefCell::new(std::collections::BTreeMap::new());
        let finished = std::cell::Cell::new(false);
        let event = gemini_sse_event(
            r#"{"choices":[{"delta":{"tool_calls":[
                {"index":0,"function":{"name":"lookup","arguments":"{}"}},
                {"index":1,"id":"call_lookup_0","function":{"name":"lookup","arguments":"{}"}}
            ]},"finish_reason":"tool_calls"}]}"#,
            &calls,
            &finished,
        )
        .expect("the finish event");
        let ids: Vec<&str> = event["candidates"][0]["content"]["parts"]
            .as_array()
            .unwrap()
            .iter()
            .map(|part| part["functionCall"]["id"].as_str().unwrap())
            .collect();
        assert_eq!(ids.len(), 2);
        assert_ne!(ids[0], ids[1], "{ids:?}");
        assert!(ids.contains(&"call_lookup_0"), "{ids:?}");
    }

    #[test]
    fn gemini_inline_image_becomes_an_openai_image_part() {
        let content = gemini_content(&[serde_json::json!({
            "inlineData": {"mimeType": "image/png", "data": "aGVsbG8="}
        })])
        .expect("supported inline image");

        assert_eq!(
            content,
            serde_json::json!([{
                "type": "image_url",
                "image_url": {"url": "data:image/png;base64,aGVsbG8="}
            }])
        );
    }

    #[test]
    fn gemini_inline_audio_becomes_an_openai_audio_part() {
        for (mime, format) in [
            ("audio/wav", "wav"),
            ("audio/x-wav", "wav"),
            ("audio/mpeg", "mp3"),
            ("audio/mp3", "mp3"),
            ("audio/flac", "flac"),
            ("audio/x-flac", "flac"),
        ] {
            let content = gemini_content(&[serde_json::json!({
                "inlineData": {"mimeType": mime, "data": "aGVsbG8="}
            })]);
            assert_eq!(
                content,
                Ok(serde_json::json!([{
                    "type": "input_audio",
                    "input_audio": {"data": "aGVsbG8=", "format": format}
                }])),
                "{mime}"
            );
        }
    }

    #[test]
    fn an_unsupported_gemini_attachment_is_named() {
        let error = gemini_content(&[serde_json::json!({
            "inlineData": {"mimeType": "application/pdf", "data": "aGVsbG8="}
        })])
        .unwrap_err();
        assert_eq!(
            error,
            "unsupported attachment type \"application/pdf\": use a PNG, JPEG, WebP or GIF \
             picture, or WAV, MP3 or FLAC audio"
        );
    }

    #[test]
    fn gemini_fields_are_read_in_snake_case_too() {
        let camel = serde_json::json!({
            "systemInstruction": {"parts": [{"text": "Answer in French."}]},
            "contents": [
                {"role": "user", "parts": [
                    {"text": "What is this?"},
                    {"inlineData": {"mimeType": "image/png", "data": "aGk="}}
                ]},
                {"role": "model", "parts": [{"functionCall": {
                    "id": "c1", "name": "look_up", "args": {"max_items": 1}
                }}]},
                {"role": "user", "parts": [{"functionResponse": {
                    "id": "c1", "name": "look_up", "response": {"first_hit": "a_b"}
                }}]}
            ],
            "generationConfig": {
                "maxOutputTokens": 5,
                "stopSequences": ["END"],
                "topP": 0.5,
                "thinkingConfig": {"thinkingBudget": 0}
            },
            "tools": [{"functionDeclarations": [{
                "name": "look_up",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {"max_items": {"anyOf": [{"type": "INTEGER"}]}}
                }
            }]}],
            "toolConfig": {"functionCallingConfig": {
                "mode": "ANY", "allowedFunctionNames": ["look_up"]
            }}
        });
        let mut snake = camel.to_string();
        for (from, to) in [
            ("systemInstruction", "system_instruction"),
            ("inlineData", "inline_data"),
            ("mimeType", "mime_type"),
            ("functionCallingConfig", "function_calling_config"),
            ("functionCall", "function_call"),
            ("functionResponse", "function_response"),
            ("generationConfig", "generation_config"),
            ("maxOutputTokens", "max_output_tokens"),
            ("stopSequences", "stop_sequences"),
            ("topP", "top_p"),
            ("thinkingConfig", "thinking_config"),
            ("thinkingBudget", "thinking_budget"),
            ("functionDeclarations", "function_declarations"),
            ("anyOf", "any_of"),
            ("toolConfig", "tool_config"),
            ("allowedFunctionNames", "allowed_function_names"),
        ] {
            assert!(snake.contains(from), "{from}");
            snake = snake.replace(from, to);
        }
        let chat = |body: &str| {
            let request: GeminiRequest = serde_json::from_str(body).unwrap();
            serde_json::to_value(gemini_oai_request("m".into(), &request).unwrap()).unwrap()
        };

        let chat_from_snake = chat(&snake);
        assert_eq!(chat_from_snake, chat(&camel.to_string()));
        assert_eq!(
            chat_from_snake["messages"][0]["content"],
            "Answer in French."
        );
        // The caller's own names are not fields, so they stay as they are.
        assert_eq!(
            chat_from_snake["messages"][2]["tool_calls"][0]["function"]["arguments"],
            r#"{"max_items":1}"#
        );
        assert_eq!(
            chat_from_snake["messages"][3]["content"],
            r#"{"first_hit":"a_b"}"#
        );
        assert!(
            chat_from_snake["tools"][0]["function"]["parameters"]["properties"]["max_items"]
                .is_object()
        );
    }

    #[test]
    fn gemini_generation_controls_are_forwarded() {
        for (seed, presence, frequency, top_k) in [
            (42, -0.5, 0.75, 40),
            (0, 0.0, 0.0, 0),
            (i32::MAX as u64, 1.0, -1.0, u32::MAX),
        ] {
            let req: GeminiRequest = serde_json::from_value(serde_json::json!({
                "contents": [{"role": "user", "parts": [{"text": "hello"}]}],
                "generationConfig": {
                    "seed": seed,
                    "presencePenalty": presence,
                    "frequencyPenalty": frequency,
                    "topK": top_k
                }
            }))
            .unwrap();
            let request = gemini_oai_request("selected-model".into(), &req).unwrap();
            let body = serde_json::to_value(request).unwrap();
            assert_eq!(body["seed"], seed);
            assert_eq!(body["presence_penalty"], presence);
            assert_eq!(body["frequency_penalty"], frequency);
            assert_eq!(body["top_k"], top_k);
        }
    }

    #[test]
    fn gemini_generation_controls_without_representable_values_remain_unset() {
        for generation in [
            serde_json::Value::Null,
            serde_json::json!({}),
            serde_json::json!({"presencePenalty": "0.5", "frequencyPenalty": false, "topK": u64::from(u32::MAX) + 1}),
            serde_json::json!({"topK": 1.5}),
        ] {
            let req: GeminiRequest = serde_json::from_value(serde_json::json!({
                "generationConfig": generation
            }))
            .unwrap();
            let request = gemini_oai_request("selected-model".into(), &req).unwrap();
            assert_eq!(request.seed, None);
            assert_eq!(request.presence_penalty, None);
            assert_eq!(request.frequency_penalty, None);
            assert_eq!(request.top_k, None);
        }
    }

    fn response_format(
        generation: serde_json::Value,
        tools: serde_json::Value,
    ) -> Option<serde_json::Value> {
        let req: GeminiRequest = serde_json::from_value(serde_json::json!({
            "generationConfig": generation,
            "tools": tools
        }))
        .unwrap();
        gemini_oai_request("selected-model".into(), &req)
            .unwrap()
            .response_format
    }

    #[test]
    fn gemini_response_schemas_become_a_json_schema_format() {
        let upper = serde_json::json!({
            "type": "OBJECT",
            "properties": {"tags": {"type": "ARRAY", "items": {"type": "STRING"}}}
        });
        let lower = serde_json::json!({
            "type": "object",
            "properties": {"tags": {"type": "array", "items": {"type": "string"}}}
        });
        let other = serde_json::json!({"type": "integer"});
        let mime = "application/json";
        for (generation, schema) in [
            (
                serde_json::json!({"responseMimeType": mime, "responseSchema": upper}),
                &lower,
            ),
            (
                serde_json::json!({"responseMimeType": mime, "responseJsonSchema": other}),
                &other,
            ),
            (
                serde_json::json!({"responseJsonSchema": other, "responseSchema": upper}),
                &other,
            ),
            (
                serde_json::json!({"responseJsonSchema": null, "responseSchema": upper}),
                &lower,
            ),
        ] {
            assert_eq!(
                response_format(generation.clone(), serde_json::Value::Null),
                Some(serde_json::json!({
                    "type": "json_schema",
                    "json_schema": {"name": "response", "schema": schema, "strict": false}
                })),
                "{generation}"
            );
        }
    }

    /// Every other value, and data that only looks like a limit, is unchanged.
    #[test]
    fn gemini_response_schema_limits_sent_as_strings_become_numbers() {
        let schema = |one, two, three| {
            serde_json::json!({
                "type": "object", "minProperties": one, "maxProperties": three,
                "properties": {
                    "minItems": {"type": "string", "minLength": one, "maxLength": two},
                    "tags": {
                        "type": "array", "minItems": one, "maxItems": two,
                        "items": {"type": "string", "maxLength": three}
                    },
                    "odd": {"type": "string", "minLength": "-1", "maxLength": "many", "pattern": "1"}
                },
                "default": {"minItems": "1"}, "example": {"maxLength": "2"}
            })
        };
        let strings = schema(
            serde_json::json!("1"),
            serde_json::json!("2"),
            serde_json::json!("3"),
        );
        let numbers = schema(1.into(), 2.into(), 3.into());
        for sent in [&strings, &numbers] {
            let format = response_format(
                serde_json::json!({"responseSchema": sent}),
                serde_json::Value::Null,
            );
            assert_eq!(format.unwrap()["json_schema"]["schema"], numbers);
        }
    }

    #[test]
    fn a_nullable_gemini_schema_allows_null_in_a_response_only() {
        let schema = serde_json::json!({
            "type": "OBJECT", "nullable": true,
            "properties": {
                "size": {"type": "STRING", "nullable": true, "enum": ["s", "m"]},
                "list": {"type": "ARRAY", "items": {"type": "INTEGER", "nullable": true}},
                "either": {"nullable": true, "anyOf": [{"type": "STRING"}, {"type": "NUMBER"}]},
                "always": {"type": "STRING", "nullable": false}
            },
            "example": {"nullable": true}
        });
        let format = response_format(
            serde_json::json!({"responseSchema": schema}),
            serde_json::Value::Null,
        );
        assert_eq!(
            format.unwrap()["json_schema"]["schema"],
            serde_json::json!({
                "type": ["object", "null"],
                "properties": {
                    "size": {"type": ["string", "null"], "enum": ["s", "m", null]},
                    "list": {"type": "array", "items": {"type": ["integer", "null"]}},
                    "either": {"anyOf": [{"type": "string"}, {"type": "number"}, {"type": "null"}]},
                    "always": {"type": "string", "nullable": false}
                },
                "example": {"nullable": true}
            })
        );

        let tools = Some(serde_json::json!([{"functionDeclarations": [
            {"name": "f", "parameters": {"type": "STRING", "nullable": true}}
        ]}]));
        assert_eq!(
            gemini_tools(&tools, &None).unwrap()[0]["function"]["parameters"],
            serde_json::json!({"type": "string", "nullable": true})
        );
    }

    #[test]
    fn a_gemini_json_mime_type_alone_becomes_a_json_object_format() {
        let json = serde_json::json!({"responseMimeType": "application/json"});
        let object = Some(serde_json::json!({"type": "json_object"}));
        assert_eq!(
            response_format(json.clone(), serde_json::Value::Null),
            object
        );
        // A built-in tool is not passed on, so there is nothing to conflict with.
        let search = serde_json::json!([{"googleSearch": {}}]);
        assert_eq!(response_format(json, search), object);

        for generation in [
            serde_json::Value::Null,
            serde_json::json!({}),
            serde_json::json!({"responseMimeType": "text/plain"}),
            serde_json::json!({
                "responseMimeType": "text/x.enum",
                "responseSchema": {"type": "STRING", "enum": ["red", "blue"]}
            }),
        ] {
            assert_eq!(response_format(generation, serde_json::Value::Null), None);
        }
    }

    #[test]
    fn gemini_tools_leave_out_the_response_format() {
        let tools = serde_json::json!([{"functionDeclarations": [{"name": "inspect"}]}]);
        for generation in [
            serde_json::json!({"responseMimeType": "application/json"}),
            serde_json::json!({"responseSchema": {"type": "OBJECT"}}),
            serde_json::json!({"responseJsonSchema": {"type": "object"}}),
        ] {
            assert_eq!(response_format(generation, tools.clone()), None);
        }
    }

    #[test]
    fn gemini_tool_config_constrains_backend_tools_to_all_allowed_names() {
        let config = Some(serde_json::json!({
            "functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": ["inspect", "search"]}
        }));
        let tools = Some(serde_json::json!([{
            "functionDeclarations": [
                {"name": "inspect", "parameters": {"type": "object"}},
                {"name": "search", "parameters": {"type": "object"}},
                {"name": "delete", "parameters": {"type": "object"}}
            ]
        }]));

        assert_eq!(
            gemini_tool_choice(&config).expect("supported tool config"),
            Some(serde_json::json!("required"))
        );
        assert_eq!(
            gemini_tools(&tools, &config),
            Some(serde_json::json!([
                {"type": "function", "function": {"name": "inspect", "parameters": {"type": "object"}}},
                {"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}}
            ]))
        );
    }

    #[test]
    fn gemini_empty_or_omitted_allow_list_keeps_all_tools() {
        let tools = Some(serde_json::json!([{
            "functionDeclarations": [{"name": "inspect"}, {"name": "search"}]
        }]));
        let expected = Some(serde_json::json!([
            {"type": "function", "function": {"name": "inspect", "parameters": {"type": "object"}}},
            {"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}}
        ]));
        for config in [
            serde_json::json!({"functionCallingConfig": {"mode": "ANY"}}),
            serde_json::json!({"functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": []}}),
        ] {
            let config = Some(config);
            assert_eq!(gemini_tools(&tools, &config), expected);
            assert_eq!(
                gemini_tool_choice(&config).unwrap(),
                Some(serde_json::json!("required"))
            );
        }
    }

    #[test]
    fn gemini_function_responses_without_ids_match_prior_calls_across_content_blocks() {
        let req = GeminiRequest {
            contents: vec![
                GeminiContent {
                    role: "model".into(),
                    parts: vec![
                        serde_json::json!({"functionCall": {"name": "lookup", "args": {"id": 1}}}),
                        serde_json::json!({"functionCall": {"name": "lookup", "args": {"id": 2}}}),
                    ],
                },
                GeminiContent {
                    role: "user".into(),
                    parts: vec![
                        serde_json::json!({"functionResponse": {"name": "lookup", "response": {"id": 1}}}),
                    ],
                },
                GeminiContent {
                    role: "user".into(),
                    parts: vec![
                        serde_json::json!({"functionResponse": {"name": "lookup", "response": {"id": 2}}}),
                    ],
                },
            ],
            system_instruction: None,
            generation_config: None,
            tools: None,
            tool_config: None,
        };

        let messages = gemini_messages(&req).expect("valid Gemini tool conversation");
        let calls = messages[0]
            .tool_calls
            .as_ref()
            .expect("assistant tool calls");
        assert_eq!(
            messages[1].tool_call_id.as_deref(),
            Some(calls[0].id.as_str())
        );
        assert_eq!(
            messages[2].tool_call_id.as_deref(),
            Some(calls[1].id.as_str())
        );
    }

    #[test]
    fn gemini_explicit_function_response_id_is_not_reused_as_a_fallback() {
        let req = GeminiRequest {
            contents: vec![
                GeminiContent {
                    role: "model".into(),
                    parts: vec![
                        serde_json::json!({"functionCall": {"id": "first", "name": "lookup"}}),
                        serde_json::json!({"functionCall": {"id": "second", "name": "lookup"}}),
                    ],
                },
                GeminiContent {
                    role: "user".into(),
                    parts: vec![
                        serde_json::json!({"functionResponse": {"id": "first", "name": "lookup"}}),
                    ],
                },
                GeminiContent {
                    role: "user".into(),
                    parts: vec![serde_json::json!({"functionResponse": {"name": "lookup"}})],
                },
            ],
            system_instruction: None,
            generation_config: None,
            tools: None,
            tool_config: None,
        };

        let messages = gemini_messages(&req).expect("valid Gemini tool conversation");
        assert_eq!(messages[1].tool_call_id.as_deref(), Some("first"));
        assert_eq!(messages[2].tool_call_id.as_deref(), Some("second"));
    }

    #[test]
    fn gemini_generated_ids_do_not_collide_with_supplied_ids() {
        for explicit_first in [true, false] {
            let mut parts = vec![
                serde_json::json!({"functionCall": {"id": "call_lookup_0", "name": "lookup"}}),
                serde_json::json!({"functionCall": {"name": "lookup"}}),
            ];
            if !explicit_first {
                parts.reverse();
            }
            let req: GeminiRequest = serde_json::from_value(serde_json::json!({
                "contents": [
                    {"role": "model", "parts": parts},
                    {"role": "user", "parts": [
                        {"functionResponse": {"name": "lookup", "response": {}}},
                        {"functionResponse": {"name": "lookup", "response": {}}}
                    ]},
                    {"role": "model", "parts": [
                        {"functionCall": {"id": "call_lookup_1", "name": "lookup"}},
                        {"functionCall": {"name": "lookup"}}
                    ]},
                    {"role": "user", "parts": [
                        {"functionResponse": {"name": "lookup", "response": {}}},
                        {"functionResponse": {"name": "lookup", "response": {}}}
                    ]}
                ]
            }))
            .unwrap();
            let messages = gemini_messages(&req).unwrap();
            let ids: Vec<_> = messages
                .iter()
                .filter_map(|message| message.tool_calls.as_ref())
                .flatten()
                .map(|call| call.id.as_str())
                .collect();
            assert_eq!(
                ids.iter().collect::<std::collections::BTreeSet<_>>().len(),
                4
            );
            assert_eq!(ids[usize::from(!explicit_first)], "call_lookup_0");
            assert_eq!(ids[2], "call_lookup_1");
            let response_ids: Vec<_> = messages
                .iter()
                .filter_map(|message| message.tool_call_id.as_deref())
                .collect();
            assert_eq!(response_ids, ids);
        }
    }

    #[test]
    fn gemini_method_parses_the_three_served_methods_only() {
        assert_eq!(
            gemini_method("v1beta/models/gemini-3.1-pro-preview:streamGenerateContent"),
            Some(("v1beta/models/gemini-3.1-pro-preview", GeminiMethod::Stream))
        );
        assert_eq!(
            gemini_method("v1beta/models/gemini-3.1-flash-lite-preview:generateContent"),
            Some((
                "v1beta/models/gemini-3.1-flash-lite-preview",
                GeminiMethod::Generate
            ))
        );
        assert_eq!(
            gemini_method("v1beta/models/m:countTokens"),
            Some(("v1beta/models/m", GeminiMethod::CountTokens))
        );
        for path in [
            ":streamGenerateContent",
            "v1beta/models/m:embedContent",
            "v1beta/models/m",
            "v1beta/models",
        ] {
            assert_eq!(gemini_method(path), None, "{path}");
        }
        assert!(GeminiMethod::Stream.generates());
        assert!(GeminiMethod::Generate.generates());
        assert!(!GeminiMethod::CountTokens.generates());
    }

    /// The `google` provider's OpenAI endpoint sends a whole tool call,
    /// with no `index`, on its finish chunk.
    #[test]
    fn folding_a_stream_keeps_a_call_sent_without_an_index() {
        let response = fold_gemini_stream([
            r#"data: {"choices":[{"delta":{"role":"assistant","tool_calls":[{"id":"0","type":"function","function":{"name":"lookup","arguments":"{\"id\":1}"}}]},"finish_reason":"tool_calls","index":0}]}"#,
            "data: [DONE]",
        ])
        .expect("complete stream");

        assert_eq!(
            response["candidates"][0]["content"]["parts"],
            serde_json::json!([{"functionCall": {"id": "0", "name": "lookup", "args": {"id": 1}}}])
        );
    }

    #[test]
    fn folding_a_stream_joins_deltas_and_keeps_calls_finish_and_usage() {
        let response = fold_gemini_stream([
            r#"data: {"choices":[{"delta":{"reasoning_content":"hm"}}]}"#,
            r#"data: {"choices":[{"delta":{"reasoning_content":"m."}}]}"#,
            r#"data: {"choices":[{"delta":{"content":"po"}}]}"#,
            "",
            r#"data: {"choices":[{"delta":{"content":"ng"}}]}"#,
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"lookup","arguments":"{\"id\":"}}]}}]}"#,
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"1}"}}]}}]}"#,
            r#"data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}"#,
            r#"data: {"choices":[],"usage":{"prompt_tokens":7,"completion_tokens":5,"total_tokens":12}}"#,
            "data: [DONE]",
        ])
        .expect("complete stream");

        assert_eq!(
            response,
            serde_json::json!({
                "candidates": [{
                    "content": {"role": "model", "parts": [
                        {"text": "hmm.", "thought": true},
                        {"text": "pong"},
                        {"functionCall": {"id": "call_1", "name": "lookup", "args": {"id": 1}}}
                    ]},
                    "finishReason": "STOP",
                    "index": 0,
                }],
                "usageMetadata": {
                    "promptTokenCount": 7,
                    "candidatesTokenCount": 5,
                    "totalTokenCount": 12,
                }
            })
        );
    }

    #[test]
    fn folding_a_stream_relays_a_backend_error_or_an_early_end() {
        let error = fold_gemini_stream([
            r#"data: {"choices":[{"delta":{"content":"partial"}}]}"#,
            r#"data: {"error":{"message":"upstream failed","type":"api_error"}}"#,
        ])
        .unwrap_err();
        assert_eq!(error["error"]["message"], "upstream failed");

        let error = fold_gemini_stream([r#"data: {"choices":[{"delta":{"content":"partial"}}]}"#])
            .unwrap_err();
        assert_eq!(
            error["error"]["message"],
            "upstream stream ended before completion"
        );
        assert_eq!(error["error"]["code"], 502);
        assert_eq!(error["error"]["status"], "UNAVAILABLE");
    }

    /// `[DONE]` closes the framing, not the reply: text then `[DONE]` with no
    /// finish chunk is a cut stream, folded or streamed.
    #[test]
    fn a_done_sentinel_without_a_finish_chunk_is_not_a_finish() {
        let text = r#"data: {"choices":[{"delta":{"content":"partial"}}]}"#;
        let error = fold_gemini_stream([text, "data: [DONE]"]).unwrap_err();
        assert_eq!(
            error["error"]["message"],
            "upstream stream ended before completion"
        );
        let mut converter = StreamConverter::new();
        let out = converter.line(text) + &converter.line("data: [DONE]") + &converter.finish();
        assert!(out.contains("partial"), "{out}");
        assert!(!out.contains("finishReason"), "{out}");
        let body = converter.fold([text, "data: [DONE]"]);
        assert!(converter.failed(), "{body}");

        // A real finish chunk is kept, and the sentinel after it adds nothing.
        let finish = r#"data: {"choices":[{"delta":{"content":"ng"},"finish_reason":"length"}]}"#;
        let response = fold_gemini_stream([text, finish, "data: [DONE]"]).unwrap();
        assert_eq!(response["candidates"][0]["finishReason"], "MAX_TOKENS");
        let mut converter = StreamConverter::new();
        let out = converter.line(finish) + &converter.line("data: [DONE]");
        assert_eq!(out.matches("finishReason").count(), 1, "{out}");
    }

    #[test]
    fn gemini_tool_schema_normalizes_nested_types_without_changing_data() {
        let schema = serde_json::json!({
            "type": "OBJECT", "required": ["type"],
            "properties": {
                "type": {"type": "STRING", "enum": ["OBJECT", "STRING"]},
                "values": {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
                    "count": {"type": "INTEGER"}, "score": {"type": "NUMBER"},
                    "enabled": {"type": "BOOLEAN"}}}},
                "optional": {"anyOf": [{"type": "STRING"}, {"type": "NULL"}]}
            },
            "default": {"type": "OBJECT"}, "example": {"type": "STRING"}
        });
        let tools = Some(serde_json::json!([{"functionDeclarations": [
            {"name": "proto", "parameters": schema},
            {"name": "json", "parametersJsonSchema": schema}
        ]}]));
        let result = gemini_tools(&tools, &None).unwrap();
        let normalized = &result[0]["function"]["parameters"];
        assert_eq!(normalized["type"], "object");
        assert_eq!(normalized["properties"]["type"]["type"], "string");
        assert_eq!(
            normalized["properties"]["type"]["enum"],
            schema["properties"]["type"]["enum"]
        );
        assert_eq!(normalized["properties"]["values"]["type"], "array");
        let items = &normalized["properties"]["values"]["items"];
        assert_eq!(items["type"], "object");
        assert_eq!(items["properties"]["count"]["type"], "integer");
        assert_eq!(items["properties"]["score"]["type"], "number");
        assert_eq!(items["properties"]["enabled"]["type"], "boolean");
        assert_eq!(
            normalized["properties"]["optional"]["anyOf"][1]["type"],
            "null"
        );
        assert_eq!(normalized["default"], schema["default"]);
        assert_eq!(normalized["example"], schema["example"]);
        assert_eq!(normalized["required"], schema["required"]);
        assert_eq!(result[1]["function"]["parameters"], schema);
    }

    #[test]
    fn replayed_thought_parts_do_not_become_assistant_content() {
        let req: GeminiRequest = serde_json::from_value(serde_json::json!({
            "contents": [
                {"role": "model", "parts": [{"text": "private reasoning", "thought": true}]},
                {"role": "model", "parts": [
                    {"text": "more reasoning", "thought": true},
                    {"text": "visible answer", "thought": false},
                    {"functionCall": {"name": "lookup", "args": {}}}
                ]}
            ]
        }))
        .unwrap();
        let messages = gemini_messages(&req).unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].content, "visible answer");
        assert_eq!(
            messages[0].tool_calls.as_ref().unwrap()[0].function.name,
            "lookup"
        );
    }

    #[test]
    fn gemini_sse_preserves_usage_on_non_terminal_and_empty_delta_chunks() {
        let lines = [
            r#"data: {"choices":[{"delta":{"content":"hi"},"finish_reason":null}],"usage":{"prompt_tokens":4,"completion_tokens":1,"total_tokens":5}}"#,
            r#"data: {"choices":[{"delta":{},"finish_reason":"stop"}]}"#,
            r#"data: {"choices":[{"delta":{},"finish_reason":null}],"usage":{"prompt_tokens":4,"completion_tokens":2,"total_tokens":6}}"#,
            "data: [DONE]",
        ];
        let calls = std::cell::RefCell::new(std::collections::BTreeMap::new());
        let finished = std::cell::Cell::new(false);
        let first = gemini_sse_event(lines[0].strip_prefix("data: ").unwrap(), &calls, &finished)
            .expect("non-terminal content chunk with usage");
        assert_eq!(first["candidates"][0]["content"]["parts"][0]["text"], "hi");
        assert_eq!(first["usageMetadata"]["totalTokenCount"], 5);

        let folded = fold_gemini_stream(lines).expect("folded response");
        assert_eq!(folded["candidates"][0]["content"]["parts"][0]["text"], "hi");
        assert_eq!(folded["candidates"][0]["finishReason"], "STOP");
        assert_eq!(folded["usageMetadata"]["promptTokenCount"], 4);
        assert_eq!(folded["usageMetadata"]["candidatesTokenCount"], 2);
        assert_eq!(folded["usageMetadata"]["totalTokenCount"], 6);
    }

    #[test]
    fn gemini_function_call_args_non_object_json_falls_back_to_empty_object() {
        let lines = [
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"ping","arguments":"null"}}]},"finish_reason":"tool_calls"}]}"#,
            "data: [DONE]",
        ];
        let folded = fold_gemini_stream(lines).expect("folded tool call");
        assert_eq!(
            folded["candidates"][0]["content"]["parts"][0]["functionCall"],
            serde_json::json!({"id": "c1", "name": "ping", "args": {}})
        );
    }

    #[test]
    fn gemini_tool_schema_normalizes_combinators_defs_and_additional_properties() {
        let mut schema = serde_json::json!({
            "type": "OBJECT",
            "properties": {
                "choice": {"oneOf": [{"type": "STRING"}, {"type": "INTEGER"}]},
                "combined": {"allOf": [{"type": "OBJECT", "additionalProperties": {"type": "NUMBER"}}]},
                "tuple": {"type": "ARRAY", "prefixItems": [{"type": "BOOLEAN"}]},
                "closed": {"type": "OBJECT", "additionalProperties": false}
            },
            "$defs": {"Item": {"type": "STRING"}},
            "definitions": {"Legacy": {"type": "INTEGER"}}
        });
        normalize_gemini_schema(&mut schema);
        assert_eq!(schema["properties"]["choice"]["oneOf"][0]["type"], "string");
        assert_eq!(
            schema["properties"]["choice"]["oneOf"][1]["type"],
            "integer"
        );
        assert_eq!(
            schema["properties"]["combined"]["allOf"][0]["additionalProperties"]["type"],
            "number"
        );
        assert_eq!(
            schema["properties"]["tuple"]["prefixItems"][0]["type"],
            "boolean"
        );
        assert_eq!(
            schema["properties"]["closed"]["additionalProperties"],
            false
        );
        assert_eq!(schema["$defs"]["Item"]["type"], "string");
        assert_eq!(schema["definitions"]["Legacy"]["type"], "integer");
    }
}
