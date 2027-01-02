//! The OpenAI Responses client dialect, for providers and engines that speak
//! only chat completions (Codex speaks only `/v1/responses`). A port of
//! Ollama's `openai/responses.go`, with these differences:
//!
//! - Tool calls arrive as argument fragments, so they are assembled and
//!   emitted at completion.
//! - Reasoning input items are dropped unless [`Options::reasoning_text`] reads
//!   them back; Ollama's server-side `web_search`/`tool_search` are dropped
//!   (a caller that can search offers it first: [`super::websearch`]).
//! - `tool_choice` and `text.format` are forwarded; `allowed_tools` offers
//!   only the functions it allows.
//! - `namespace` members flatten to `namespace_member`, since providers
//!   enforce `^[a-zA-Z0-9_-]{1,128}$`.
//! - `custom` (freeform) tools become functions taking one `input` string,
//!   and a call to one comes back as a `custom_tool_call`.
//!
//! Translating is lenient: a field with no chat spelling is dropped. A caller
//! that would rather refuse asks [`unsupported`] first; one that wants more
//! of a reply sets [`Options`] and [`crate::wire::Limits`] on the
//! [`crate::wire::ReplyContext`].

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{json, Map, Value};

use super::ids::{gen_id, now_unix};
use super::websearch::{self, Hit, SearchEvent};
use super::{Failure, Limits};
use crate::reasoning::Request;

/// Why a request that refers to stored state is refused.
const STATELESS: &str = "previous_response_id and conversation refer to stored state, which this \
stateless translation does not keep; send the complete input instead";

/// Whether a request refers to stored state: a non-null `previous_response_id`
/// or `conversation`. `store: true` alone does not.
pub fn references_state(request: &Map<String, Value>) -> bool {
    ["previous_response_id", "conversation"]
        .into_iter()
        .any(|field| request.get(field).is_some_and(|value| !value.is_null()))
}

/// Ollama's `FromResponsesRequest`: `developer` becomes `system`, the request
/// always streams with usage in the final chunk, and `input_file` is an error.
pub fn from_responses_request(req: &Value) -> anyhow::Result<Value> {
    anyhow::ensure!(!req.as_object().is_some_and(references_state), STATELESS);
    let available_tools = req
        .get("tools")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let names = ToolNames::new(&available_tools);
    let mut messages: Vec<Value> = Vec::new();

    if let Some(instructions) = req.get("instructions").and_then(Value::as_str) {
        if !instructions.is_empty() {
            messages.push(json!({ "role": "system", "content": instructions }));
        }
    }

    match req.get("input") {
        Some(Value::String(prompt)) if !prompt.is_empty() => {
            messages.push(json!({ "role": "user", "content": prompt }));
        }
        Some(Value::Array(items)) => {
            // Reasoning is read back only in the current agentic turn: after
            // the last user message.
            let turn = items
                .iter()
                .rposition(|item| {
                    item["role"] == "user"
                        && matches!(item["type"].as_str(), None | Some("message"))
                })
                .map_or(0, |last_user| last_user + 1);
            let mut replay = Replay::default();
            for (i, item) in items.iter().enumerate() {
                let next = items.get(i + 1);
                push_input_item(&mut messages, item, next, &names, &mut replay, i >= turn)?;
            }
        }
        _ => {}
    }
    let messages = images_after_tool_results(messages);

    let mut chat = json!({
        "model": req.get("model").cloned().unwrap_or(Value::Null),
        "messages": messages,
        "stream": true,
        "stream_options": { "include_usage": true },
    });

    let mut tools = names.chat_tools();
    let allowed = match req.get("tool_choice") {
        Some(choice) => allowed_tools(choice, &names)?,
        None => None,
    };
    if let Some(allowed) = &allowed {
        tools.retain(|t| {
            allowed
                .wire_names
                .contains(t["function"]["name"].as_str().unwrap_or(""))
        });
        anyhow::ensure!(
            !(allowed.required && tools.is_empty()),
            "tool_choice allowed_tools requires a call but allows none of the request's functions"
        );
    }
    if !tools.is_empty() {
        chat["tools"] = Value::Array(tools);
        if let Some(choice) = req.get("tool_choice") {
            chat["tool_choice"] = match &allowed {
                Some(allowed) if allowed.required => json!("required"),
                Some(_) => json!("auto"),
                None => tool_choice(choice, &names),
            };
        }
        if let Some(parallel) = req.get("parallel_tool_calls").filter(|v| v.is_boolean()) {
            chat["parallel_tool_calls"] = parallel.clone();
        }
    }

    for (from, to) in [
        ("temperature", "temperature"),
        ("top_p", "top_p"),
        ("presence_penalty", "presence_penalty"),
        ("frequency_penalty", "frequency_penalty"),
        ("seed", "seed"),
        ("max_output_tokens", "max_tokens"),
        ("user", "user"),
        ("safety_identifier", "safety_identifier"),
    ] {
        if let Some(v) = req.get(from).filter(|v| !v.is_null()) {
            chat[to] = v.clone();
        }
    }
    // Ollama's `think` level and verbosity; chat completions calls them
    // `reasoning_effort` and `verbosity`.
    Request::from_responses(req).write_chat(&mut chat);

    // Ollama's `format`; chat completions calls it `response_format`.
    if let Some(format) = req.pointer("/text/format").filter(|f| f.is_object()) {
        if format.get("type").and_then(Value::as_str) == Some("json_object") {
            chat["response_format"] = json!({ "type": "json_object" });
        } else if format.get("type").and_then(Value::as_str) == Some("json_schema") {
            if let Some(schema) = format.get("schema") {
                let mut json_schema = json!({ "schema": schema });
                for key in ["name", "description", "strict"] {
                    if let Some(v) = format.get(key).filter(|v| !v.is_null()) {
                        json_schema[key] = v.clone();
                    }
                }
                chat["response_format"] =
                    json!({ "type": "json_schema", "json_schema": json_schema });
            }
        }
    }
    Ok(chat)
}

/// Request fields translated to chat completions.
const TRANSLATED: [&str; 16] = [
    "model",
    "instructions",
    "input",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "reasoning",
    "stream",
    "text",
    "temperature",
    "top_p",
    "max_output_tokens",
    "presence_penalty",
    "frequency_penalty",
    "seed",
    "user",
];

/// Request fields accepted without a chat equivalent: hints, and settings
/// about stored state, which a stateless translation never keeps.
/// `client_metadata` is the free-form object Codex sends with every request.
const IGNORED_HINTS: [&str; 8] = [
    "store",
    "metadata",
    "prompt_cache_key",
    "service_tier",
    "safety_identifier",
    "stream_options",
    "include",
    "client_metadata",
];

/// The `include` values accepted. Encrypted reasoning is never returned.
const ACCEPTED_INCLUDES: [&str; 1] = ["reasoning.encrypted_content"];

/// The first thing in a request that [`from_responses_request`] would drop or
/// cannot carry, as a reason that names it; `None` when everything is
/// translated or is a hint meant to be ignored (`store`, `metadata`,
/// `prompt_cache_key`, `service_tier`, ...). For a caller that would rather
/// answer `400` than serve a request with something missing.
///
/// ```
/// use llmman::wire::responses::unsupported;
///
/// let fine = serde_json::json!({ "input": "hi", "store": false });
/// assert_eq!(unsupported(&fine), None);
/// let asked = serde_json::json!({ "input": "hi", "background": true });
/// assert!(unsupported(&asked).unwrap().contains("background"));
/// ```
pub fn unsupported(req: &Value) -> Option<String> {
    check(req).err()
}

fn check(req: &Value) -> Result<(), String> {
    const THIS: &str = "this translation";
    let object = req
        .as_object()
        .ok_or_else(|| "a Responses request must be a JSON object".to_string())?;
    if references_state(object) {
        return Err(STATELESS.to_string());
    }
    for (field, value) in object {
        let accepted = TRANSLATED.contains(&field.as_str())
            || IGNORED_HINTS.contains(&field.as_str())
            || (matches!(field.as_str(), "previous_response_id" | "conversation")
                && value.is_null())
            || (field == "truncation" && matches!(value.as_str(), None | Some("disabled")))
            || (field == "background" && matches!(value, Value::Null | Value::Bool(false)));
        if !accepted {
            return Err(format!(
                "Responses field {field:?} is not supported by {THIS}"
            ));
        }
    }
    if let Some(include) = object.get("include").filter(|v| !v.is_null()) {
        let values = include
            .as_array()
            .ok_or_else(|| "include must be an array".to_string())?;
        if let Some(other) = values
            .iter()
            .find(|v| !v.as_str().is_some_and(|v| ACCEPTED_INCLUDES.contains(&v)))
        {
            return Err(format!("include {other} is not supported by {THIS}"));
        }
    }
    match object.get("instructions") {
        None | Some(Value::Null | Value::String(_)) => {}
        Some(_) => return Err("instructions must be a string".to_string()),
    }
    if let Some(text) = object.get("text").filter(|v| !v.is_null()) {
        check_text(text)?;
    }
    match object.get("reasoning") {
        None | Some(Value::Null) => {}
        Some(Value::Object(reasoning)) => {
            if let Some(key) = reasoning
                .keys()
                .find(|key| !matches!(key.as_str(), "effort" | "summary" | "generate_summary"))
            {
                return Err(format!("reasoning.{key} is not supported by {THIS}"));
            }
            if reasoning
                .get("effort")
                .is_some_and(|effort| !effort.is_null() && !effort.is_string())
            {
                return Err("reasoning.effort must be a string".to_string());
            }
        }
        Some(_) => return Err("reasoning must be an object".to_string()),
    }
    let functions = check_tools(object)?;
    check_tool_choice(object.get("tool_choice"), functions)?;
    let mut has_input = object
        .get("instructions")
        .and_then(Value::as_str)
        .is_some_and(|text| !text.is_empty());
    match object.get("input") {
        None | Some(Value::Null) => {}
        Some(Value::String(_)) => has_input = true,
        Some(Value::Array(items)) => {
            for item in items {
                has_input |= check_item(item)?;
            }
        }
        Some(_) => return Err("input must be a string or an array of items".to_string()),
    }
    if !has_input {
        return Err("input must contain at least one message".to_string());
    }
    Ok(())
}

fn check_text(text: &Value) -> Result<(), String> {
    let text = text
        .as_object()
        .ok_or_else(|| "text must be an object".to_string())?;
    for (key, value) in text {
        match key.as_str() {
            "format" => match value.get("type").and_then(Value::as_str) {
                Some("json_schema") if value.get("schema").is_none() => {
                    return Err("text.format json_schema needs a schema".to_string())
                }
                Some("json_schema" | "json_object" | "text") => {}
                _ => return Err("unsupported Responses text format".to_string()),
            },
            // A style hint only some models take: checked here, and passed
            // on only where the model's facts say it is accepted.
            "verbosity" if value.is_null() || value.is_string() => {}
            "verbosity" => return Err("text.verbosity must be a string".to_string()),
            other => return Err(format!("text.{other} is not supported by this translation")),
        }
    }
    Ok(())
}

/// Whether `tool` is the hosted web search an optional request may omit.
fn is_hosted_search(tool: &Value) -> bool {
    matches!(
        tool["type"].as_str(),
        Some("web_search" | "web_search_preview")
    )
}

/// Checks the tools and returns how many functions (freeform tools
/// included) they offer.
fn check_tools(object: &Map<String, Value>) -> Result<usize, String> {
    let tools = match object.get("tools") {
        None | Some(Value::Null) => return Ok(0),
        Some(Value::Array(tools)) => tools,
        Some(_) => return Err("tools must be an array".to_string()),
    };
    let mut functions = 0;
    for tool in tools.iter().filter(|tool| !is_hosted_search(tool)) {
        let kind = tool["type"].as_str().unwrap_or("function");
        if !matches!(kind, "function" | "custom" | "namespace") {
            return Err(format!(
                "hosted tool {kind:?} is not supported by this translation"
            ));
        }
        if !tool["name"].is_string() {
            return Err("tool requires a name".to_string());
        }
        if kind == "namespace" {
            let members = tool["tools"]
                .as_array()
                .ok_or_else(|| "invalid tool namespace".to_string())?;
            for member in members {
                let kind = member["type"].as_str().unwrap_or("function");
                if !matches!(kind, "function" | "custom") {
                    return Err(format!("unsupported namespace tool type {kind:?}"));
                }
                if !member["name"].is_string() {
                    return Err("tool requires a name".to_string());
                }
            }
            functions += members.len();
        } else {
            functions += 1;
        }
    }
    // Required search must not degrade to an ungrounded answer.
    if functions == 0
        && tools.iter().any(is_hosted_search)
        && object.get("tool_choice").and_then(Value::as_str) == Some("required")
    {
        return Err(
            "hosted web search is required but this translation cannot provide it".to_string(),
        );
    }
    Ok(functions)
}

fn check_tool_choice(choice: Option<&Value>, functions: usize) -> Result<(), String> {
    match choice {
        None | Some(Value::Null) => Ok(()),
        Some(Value::String(choice)) => match choice.as_str() {
            "auto" | "none" => Ok(()),
            "required" if functions == 0 => {
                Err("tool_choice required needs at least one function tool".to_string())
            }
            "required" => Ok(()),
            other => Err(format!("unsupported tool_choice {other:?}")),
        },
        Some(choice @ Value::Object(_)) => {
            match (choice["type"].as_str(), choice["name"].as_str(), functions) {
                (Some("allowed_tools"), ..) => Ok(()),
                (Some("function" | "custom"), Some(_), 0) => {
                    Err("tool_choice names a tool that is not declared".to_string())
                }
                (Some("function" | "custom"), Some(_), _) => Ok(()),
                (Some(kind), ..) => Err(format!(
                    "tool_choice {kind:?} is not supported by this translation"
                )),
                (None, ..) => Err("tool_choice must be a string or a typed object".to_string()),
            }
        }
        Some(_) => Err("tool_choice must be a string or a typed object".to_string()),
    }
}

/// Checks one input item; returns whether it is something to say to the
/// model (everything but reasoning is).
fn check_item(item: &Value) -> Result<bool, String> {
    let object = item
        .as_object()
        .ok_or_else(|| "input items must be objects".to_string())?;
    let required = |field: &str| {
        object
            .get(field)
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty())
            .map(|_| ())
            .ok_or_else(|| format!("Responses input item requires {field}"))
    };
    match item["type"].as_str().unwrap_or("message") {
        "message" => {
            let role = item["role"].as_str().unwrap_or("user");
            if !matches!(role, "user" | "assistant" | "system" | "developer") {
                return Err(format!("unsupported message role {role:?}"));
            }
            check_content(item.get("content"))?;
        }
        "function_call" | "custom_tool_call" => {
            required("call_id")?;
            required("name")?;
        }
        "function_call_output" if uncalled_output(item).is_some() => {}
        "function_call_output" | "custom_tool_call_output" => {
            required("call_id")?;
            check_content(item.get("output"))?;
        }
        "reasoning" => return Ok(false),
        other => {
            return Err(format!(
                "Responses input item type {other:?} is not supported by this translation"
            ))
        }
    }
    Ok(true)
}

/// Message or tool output content: text, and images that name a URL.
fn check_content(content: Option<&Value>) -> Result<(), String> {
    let Some(Value::Array(parts)) = content else {
        return Ok(());
    };
    for part in parts {
        match part["type"].as_str() {
            Some("input_text" | "output_text" | "text" | "refusal") => {}
            Some("input_image") if part["image_url"].is_string() => {}
            other => {
                return Err(format!(
                    "content part {} is not supported by this translation",
                    other.unwrap_or("without a type")
                ))
            }
        }
    }
    Ok(())
}

/// An `allowed_tools` choice: the functions it allows, by wire name, and
/// whether one must be called.
struct AllowedTools {
    wire_names: BTreeSet<String>,
    required: bool,
}

/// `choice` as [`AllowedTools`] when it is one, or an error for a mode other
/// than `auto` or `required`. Offering only the allowed functions holds every
/// engine to them; a hosted tool it allows is dropped.
fn allowed_tools(choice: &Value, names: &ToolNames) -> anyhow::Result<Option<AllowedTools>> {
    if choice.get("type").and_then(Value::as_str) != Some("allowed_tools") {
        return Ok(None);
    }
    let required = match choice.get("mode").and_then(Value::as_str) {
        Some("auto") => false,
        Some("required") => true,
        mode => {
            anyhow::bail!("tool_choice allowed_tools mode must be auto or required, not {mode:?}")
        }
    };
    let wire_names = choice
        .get("tools")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|tool| is_callable(tool.get("type").and_then(Value::as_str)))
        .map(|tool| {
            let name = tool.get("name").and_then(Value::as_str).unwrap_or("");
            let namespace = tool.get("namespace").and_then(Value::as_str).unwrap_or("");
            names.wire_name_for_call(namespace, name)
        })
        .collect();
    Ok(Some(AllowedTools {
        wire_names,
        required,
    }))
}

/// `tool_choice` differs only in its object form: the Responses API
/// names the function at the top level, chat completions nests it, under
/// its wire name in [`ToolNames`]. A choice of a hosted tool, which
/// [`ToolNames`] drops, becomes `auto`.
fn tool_choice(choice: &Value, names: &ToolNames) -> Value {
    let Value::Object(o) = choice else {
        return choice.clone();
    };
    if !is_callable(o.get("type").and_then(Value::as_str)) {
        return json!("auto");
    }
    let name = o.get("name").and_then(Value::as_str).unwrap_or("");
    let namespace = o.get("namespace").and_then(Value::as_str).unwrap_or("");
    json!({ "type": "function", "function": { "name": names.wire_name_for_call(namespace, name) } })
}

/// Appends the chat message(s) one `input` item stands for; `next` is the
/// following item, for the assistant-message merge.
fn push_input_item(
    messages: &mut Vec<Value>,
    item: &Value,
    next: Option<&Value>,
    names: &ToolNames,
    replay: &mut Replay,
    current_turn: bool,
) -> anyhow::Result<()> {
    let role = item.get("role").and_then(Value::as_str);
    // The `{"role", "content"}` shorthand has no `type`.
    let kind = item
        .get("type")
        .and_then(Value::as_str)
        .filter(|t| !t.is_empty())
        .unwrap_or(if role.is_some() { "message" } else { "" });
    if let Some(text) = uncalled_output(item) {
        replay.pending = None;
        messages.push(json!({ "role": "user", "content": text }));
        return Ok(());
    }
    match kind {
        "message" => {
            let role = match role.unwrap_or("user") {
                "developer" => "system",
                role => role,
            };
            let content = convert_responses_content(item.get("content").unwrap_or(&Value::Null))?;
            if role == "assistant" && merge_replayed_assistant(messages, &content, next) {
                if let Some(last) = messages.last_mut() {
                    replay.attach(last);
                }
                return Ok(());
            }
            let mut message = json!({ "role": role, "content": content });
            if role == "assistant" {
                replay.attach(&mut message);
            } else {
                replay.pending = None;
            }
            messages.push(message);
        }
        kind @ ("function_call" | "custom_tool_call") => {
            let arguments = if kind == "custom_tool_call" {
                json!({ "input": item.get("input").cloned().unwrap_or(Value::Null) }).to_string()
            } else {
                match item.get("arguments") {
                    Some(Value::String(s)) => s.clone(),
                    Some(other) if !other.is_null() => other.to_string(),
                    _ => String::new(),
                }
            };
            let name = item.get("name").and_then(Value::as_str).unwrap_or("");
            let namespace = item.get("namespace").and_then(Value::as_str).unwrap_or("");
            let call = json!({
                "id": call_id(item)?,
                "type": "function",
                "function": {
                    "name": names.wire_name_for_call(namespace, name),
                    "arguments": arguments,
                },
            });
            append_response_tool_call(messages, call);
            if let Some(last) = messages.last_mut() {
                replay.attach(last);
            }
        }
        "function_call_output" | "custom_tool_call_output" => {
            replay.pending = None;
            let output = match item.get("output") {
                Some(Value::String(s)) => json!(s),
                Some(Value::Array(_)) => convert_responses_content(&item["output"])?,
                Some(other) if !other.is_null() => json!(other.to_string()),
                _ => json!(""),
            };
            messages.push(json!({
                "role": "tool",
                "tool_call_id": call_id(item)?,
                "content": output,
            }));
        }
        // Reasoning this translation returned is read back in the current
        // turn; anything else (encrypted or summary-only state of another
        // provider, or an earlier turn) has no chat input. A built-in tool
        // call is history metadata, as Ollama treats it.
        "reasoning" if current_turn => replay.add(item),
        "reasoning" | "web_search_call" => {}
        // `compaction` and anything else carries context this cannot
        // replay; refused, as Ollama's decoder refuses unknown items.
        other => anyhow::bail!("unsupported input item type: {other:?}"),
    }
    Ok(())
}

/// The chat fields upstreams return reasoning text in, and the id prefix of
/// the Responses reasoning item that records which one carried it, so a
/// later request can put the text back in the same field.
const REASONING_FIELDS: [(&str, &str); 2] =
    [("reasoning_content", "rs_rc_"), ("reasoning", "rs_rf_")];

/// The chat field to read reasoning back in, when `item_id` is one this
/// translation minted.
fn replay_field(item_id: &str) -> Option<&'static str> {
    REASONING_FIELDS
        .iter()
        .find(|(_, prefix)| item_id.starts_with(prefix))
        .map(|(field, _)| *field)
}

/// Drops the ids of the reasoning items this translation minted from a request
/// bound for a Responses upstream, which never held them and may answer "item
/// not found". The items stay, and one with encrypted content keeps its id.
pub fn forget_minted_reasoning_ids(request: &mut Map<String, Value>) {
    for item in request
        .get_mut("input")
        .and_then(Value::as_array_mut)
        .into_iter()
        .flatten()
    {
        let minted = item["type"] == "reasoning"
            && item["id"].as_str().and_then(replay_field).is_some()
            && item["encrypted_content"].as_str().is_none_or(str::is_empty);
        if minted {
            if let Some(item) = item.as_object_mut() {
                item.shift_remove("id");
            }
        }
    }
}

/// Reasoning text from this translation's own earlier replies, waiting for
/// the assistant message it preceded.
#[derive(Default)]
struct Replay {
    pending: Option<(&'static str, String)>,
}

impl Replay {
    fn add(&mut self, item: &Value) {
        let Some(field) = item["id"].as_str().and_then(replay_field) else {
            return;
        };
        let text: String = item["content"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|part| part["type"] == "reasoning_text")
            .filter_map(|part| part["text"].as_str())
            .collect();
        if text.is_empty() {
            return;
        }
        match &mut self.pending {
            Some((_, pending)) => pending.push_str(&text),
            None => self.pending = Some((field, text)),
        }
    }

    /// Puts the pending reasoning on `message`, an assistant message.
    fn attach(&mut self, message: &mut Value) {
        if let Some((field, text)) = self.pending.take() {
            match message.get_mut(field) {
                Some(Value::String(existing)) => existing.push_str(&text),
                _ => message[field] = Value::String(text),
            }
        }
    }
}

/// The text of an output that answers no call, named and without a `call_id`:
/// codex 0.170.0 adds one after `create_goal`. It is sent as a user message,
/// there being no tool call for a tool message to follow.
fn uncalled_output(item: &Value) -> Option<String> {
    if item["type"] != "function_call_output" || !item["call_id"].is_null() {
        return None;
    }
    let name = item["name"].as_str().filter(|name| !name.is_empty())?;
    let output = item["output"].as_str()?;
    Some(
        match item["namespace"].as_str().filter(|ns| !ns.is_empty()) {
            Some(namespace) => format!("{namespace}.{name}: {output}"),
            None => format!("{name}: {output}"),
        },
    )
}

/// A call item's `call_id`, which a tool result is matched to its call by.
fn call_id(item: &Value) -> anyhow::Result<&str> {
    item.get("call_id")
        .and_then(Value::as_str)
        .filter(|id| !id.is_empty())
        .ok_or_else(|| anyhow::anyhow!("Responses input item requires call_id"))
}

/// Whether a tool or tool choice of this `type` is one the model can call as
/// a function: a function proper or a freeform (`custom`) tool.
fn is_callable(kind: Option<&str>) -> bool {
    matches!(kind, Some("function" | "custom"))
}

/// Chat tool results are text only for many upstreams: every tool result
/// keeps its place in order as text, and the images a result returned follow
/// the group in one user message.
fn images_after_tool_results(messages: Vec<Value>) -> Vec<Value> {
    let mut out = Vec::with_capacity(messages.len());
    let mut images = Vec::new();
    for mut message in messages {
        if message["role"] != "tool" && !images.is_empty() {
            out.push(json!({ "role": "user", "content": std::mem::take(&mut images) }));
        }
        if message["role"] == "tool" && message["content"].is_array() {
            let parts = message["content"].take();
            let mut text = String::new();
            for part in parts.as_array().into_iter().flatten() {
                if part["type"] == "image_url" {
                    images.push(json!({ "type": "text", "text": format!(
                        "Image returned by tool call {}:",
                        message["tool_call_id"].as_str().unwrap_or_default()
                    ) }));
                    images.push(part.clone());
                } else if let Some(value) = part["text"].as_str() {
                    text.push_str(value);
                }
            }
            message["content"] = json!(text);
        }
        out.push(message);
    }
    if !images.is_empty() {
        out.push(json!({ "role": "user", "content": images }));
    }
    out
}

/// Ollama's merge: an assistant message followed by the output of a call
/// the previous assistant message made is folded into that message, so
/// the tool result still directly follows its call.
fn merge_replayed_assistant(messages: &mut [Value], content: &Value, next: Option<&Value>) -> bool {
    let Some(output_call_id) = next
        .filter(|n| {
            matches!(
                n.get("type").and_then(Value::as_str),
                Some("function_call_output" | "custom_tool_call_output")
            )
        })
        .and_then(|n| n.get("call_id").and_then(Value::as_str))
    else {
        return false;
    };
    let Some(last) = messages.last_mut() else {
        return false;
    };
    if last.get("role").and_then(Value::as_str) != Some("assistant") {
        return false;
    }
    let carries_call = last
        .get("tool_calls")
        .and_then(Value::as_array)
        .is_some_and(|calls| {
            calls
                .iter()
                .any(|c| c.get("id").and_then(Value::as_str) == Some(output_call_id))
        });
    if !carries_call {
        return false;
    }
    let content = content_text(content);
    if !content.is_empty() {
        let existing = last.get("content").and_then(Value::as_str).unwrap_or("");
        let joined = if existing.is_empty() {
            content
        } else {
            format!("{existing}\n{content}")
        };
        last["content"] = Value::String(joined);
    }
    true
}

/// Ollama's `appendResponseToolCall`.
fn append_response_tool_call(messages: &mut Vec<Value>, call: Value) {
    if let Some(last) = messages.last_mut() {
        if last.get("role").and_then(Value::as_str) == Some("assistant") {
            match last.get_mut("tool_calls").and_then(Value::as_array_mut) {
                Some(calls) => calls.push(call),
                None => last["tool_calls"] = json!([call]),
            }
            return;
        }
    }
    messages.push(json!({ "role": "assistant", "tool_calls": [call] }));
}

/// The unique function name each tool goes to the model under, and the way
/// back. A top-level function keeps its name; a `namespace` member gets
/// [`qualify_namespace_tool_name`]'s, cut to [`MAX_FUNCTION_NAME_CHARS`], with
/// `_2`, `_3`, ... on a clash. Non-function tools are dropped.
struct ToolNames(Vec<OfferedFunction>);

struct OfferedFunction {
    placement: Placement,
    /// A freeform tool, offered as a function taking one `input` string.
    custom: bool,
    /// `""` unless a member of a top-level namespace.
    namespace: String,
    name: String,
    wire_name: String,
    /// The function as the client sent it.
    definition: Value,
}

#[derive(PartialEq)]
enum Placement {
    TopLevel,
    Member,
    /// A member of a namespace inside a namespace. Its calls come back
    /// under its wire name, with no namespace.
    Nested,
}

/// The function names `tools` go to the model under.
pub(super) fn wire_names(tools: &[Value]) -> Vec<String> {
    let names = ToolNames::new(tools).0;
    names
        .into_iter()
        .map(|function| function.wire_name)
        .collect()
}

impl ToolNames {
    fn new(tools: &[Value]) -> Self {
        let mut offered = Vec::new();
        for tool in tools {
            offered_functions(tool, &mut offered);
        }
        let mut used_wire_names: BTreeSet<String> = offered
            .iter()
            .filter(|function| function.placement == Placement::TopLevel)
            .map(|function| function.wire_name.clone())
            .collect();
        for function in offered
            .iter_mut()
            .filter(|function| function.placement != Placement::TopLevel)
        {
            let qualified: String = function
                .wire_name
                .chars()
                .take(MAX_FUNCTION_NAME_CHARS)
                .collect();
            function.wire_name = qualified.clone();
            let mut suffix = 1;
            while !used_wire_names.insert(function.wire_name.clone()) {
                suffix += 1;
                let suffix = format!("_{suffix}");
                let kept = MAX_FUNCTION_NAME_CHARS.saturating_sub(suffix.len());
                function.wire_name = qualified.chars().take(kept).collect::<String>() + &suffix;
            }
            if function.placement == Placement::Nested {
                function.name = function.wire_name.clone();
            }
        }
        Self(offered)
    }

    /// The chat completions `tools`.
    fn chat_tools(&self) -> Vec<Value> {
        self.0
            .iter()
            .map(|offered| {
                let mut function = json!({ "name": offered.wire_name });
                if offered.custom {
                    // A freeform tool takes one string; the grammar it
                    // follows, if any, is stated in the description.
                    let mut description = offered.definition["description"]
                        .as_str()
                        .unwrap_or_default()
                        .to_string();
                    if let Some(grammar) = offered
                        .definition
                        .pointer("/format/definition")
                        .and_then(Value::as_str)
                    {
                        description = format!(
                            "{description}\nThe input string must follow this grammar:\n{grammar}"
                        );
                    }
                    if !description.is_empty() {
                        function["description"] = json!(description);
                    }
                    function["parameters"] = json!({
                        "type": "object",
                        "properties": { "input": { "type": "string" } },
                        "required": ["input"],
                    });
                } else {
                    for key in ["description", "parameters", "strict"] {
                        if let Some(v) = offered.definition.get(key).filter(|v| !v.is_null()) {
                            function[key] = v.clone();
                        }
                    }
                }
                json!({ "type": "function", "function": function })
            })
            .collect()
    }

    /// Whether the tool the model called by `wire_name` is a freeform one.
    fn is_custom(&self, wire_name: &str) -> bool {
        self.0
            .iter()
            .any(|function| function.custom && function.wire_name == wire_name)
    }

    /// The wire name of `name` in `namespace`; for a name not offered, the
    /// qualified one.
    fn wire_name(&self, namespace: &str, name: &str) -> String {
        self.0
            .iter()
            .find(|function| function.namespace == namespace && function.name == name)
            .map(|function| function.wire_name.clone())
            .unwrap_or_else(|| qualify_namespace_tool_name(namespace, name))
    }

    /// The wire name of `name` in `namespace`, or, with no namespace, of
    /// the tool [`Self::client_name`] finds for `name`.
    fn wire_name_for_call(&self, namespace: &str, name: &str) -> String {
        if namespace.is_empty() {
            let (namespace, name) = self.client_name(name);
            self.wire_name(&namespace, &name)
        } else {
            self.wire_name(namespace, name)
        }
    }

    /// Ollama's `responsesToolCallName`: `(namespace, name)` for `called`,
    /// a wire name or a member spelled `namespace.name` or
    /// `namespace:name`; `("", called)` for anything else.
    fn client_name(&self, called: &str) -> (String, String) {
        if let Some(function) = self.0.iter().find(|function| function.wire_name == called) {
            return (function.namespace.clone(), function.name.clone());
        }
        for function in self
            .0
            .iter()
            .filter(|function| function.placement == Placement::Member)
        {
            if !function.namespace.is_empty()
                && (called == format!("{}.{}", function.namespace, function.name)
                    || called == format!("{}:{}", function.namespace, function.name))
            {
                return (function.namespace.clone(), function.name.clone());
            }
        }
        (String::new(), called.to_string())
    }
}

/// Ollama's `convertTools`: the functions `tool` offers, each under the
/// name it would have without a clash.
fn offered_functions(tool: &Value, out: &mut Vec<OfferedFunction>) {
    let name_of = |t: &Value| {
        t.get("name")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string()
    };
    match tool
        .get("type")
        .and_then(Value::as_str)
        .or(Some("function"))
    {
        Some(kind @ ("function" | "custom")) => {
            let name = name_of(tool);
            out.push(OfferedFunction {
                placement: Placement::TopLevel,
                custom: kind == "custom",
                namespace: String::new(),
                wire_name: name.clone(),
                name,
                definition: tool.clone(),
            });
        }
        Some("namespace") => {
            let namespace = name_of(tool);
            for member in tool
                .get("tools")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                match member.get("type").and_then(Value::as_str) {
                    Some(kind @ ("function" | "custom")) => {
                        let name = name_of(member);
                        out.push(OfferedFunction {
                            placement: Placement::Member,
                            custom: kind == "custom",
                            wire_name: qualify_namespace_tool_name(&namespace, &name),
                            namespace: namespace.clone(),
                            name,
                            definition: member.clone(),
                        });
                    }
                    Some("namespace") => {
                        let mut inner = Vec::new();
                        offered_functions(member, &mut inner);
                        for mut function in inner {
                            function.wire_name =
                                qualify_namespace_tool_name(&namespace, &function.wire_name);
                            function.placement = Placement::Nested;
                            function.namespace = String::new();
                            function.name = function.wire_name.clone();
                            out.push(function);
                        }
                    }
                    _ => {}
                }
            }
        }
        _ => {}
    }
}

/// The longest function name providers accept.
const MAX_FUNCTION_NAME_CHARS: usize = 128;

/// Ollama's `qualifyNamespaceToolName`, with `_` wherever Ollama has `.`:
/// providers enforce `^[a-zA-Z0-9_-]{1,128}$` on function names (Anthropic
/// rejects Codex's `multi_agent_v1.spawn_agent`).
fn qualify_namespace_tool_name(namespace: &str, member: &str) -> String {
    if namespace.is_empty() || member.is_empty() {
        return member.to_string();
    }
    if let Some(rest) = member.strip_prefix(&format!("{namespace}.")) {
        return format!("{namespace}_{rest}");
    }
    if member.starts_with(&format!("{namespace}_")) {
        return member.to_string();
    }
    if member.starts_with('_') {
        return format!("{namespace}{member}");
    }
    format!("{namespace}_{member}")
}

/// Ollama's `convertResponsesContent`: a bare string when all text (every
/// provider accepts that), ordered `text`/`image_url` parts when an image
/// forces them. Unknown block types are an error, as in Ollama's decoder.
fn convert_responses_content(content: &Value) -> anyhow::Result<Value> {
    let Value::Array(blocks) = content else {
        return Ok(Value::String(content.as_str().unwrap_or("").to_string()));
    };
    let mut parts = Vec::new();
    let mut has_image = false;
    for block in blocks {
        match block.get("type").and_then(Value::as_str) {
            Some("input_text" | "output_text" | "text") => {
                let text = block.get("text").and_then(Value::as_str).unwrap_or("");
                parts.push(json!({ "type": "text", "text": text }));
            }
            // A replayed refusal is what the assistant said.
            Some("refusal") => {
                let text = block.get("refusal").and_then(Value::as_str).unwrap_or("");
                parts.push(json!({ "type": "text", "text": text }));
            }
            Some("input_image") => {
                // Without a URL (a `file_id`) the model would answer unseen.
                let url = block
                    .get("image_url")
                    .and_then(Value::as_str)
                    .filter(|u| !u.is_empty())
                    .ok_or_else(|| anyhow::anyhow!("input_image needs an image_url"))?;
                has_image = true;
                let mut image_url = json!({ "url": url });
                if let Some(detail) = block.get("detail").filter(|d| d.is_string()) {
                    image_url["detail"] = detail.clone();
                }
                parts.push(json!({ "type": "image_url", "image_url": image_url }));
            }
            Some("input_file") => anyhow::bail!("file inputs are not currently supported"),
            other => anyhow::bail!("unknown content type: {}", other.unwrap_or("")),
        }
    }
    if has_image {
        Ok(Value::Array(parts))
    } else {
        Ok(Value::String(content_text(&Value::Array(parts))))
    }
}

/// The text of a chat `content` value: the string itself, or its `text`
/// parts joined.
fn content_text(content: &Value) -> String {
    match content {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect(),
        _ => String::new(),
    }
}

/// A message content part's kind.
#[derive(Clone, Copy, PartialEq)]
enum PartKind {
    Text,
    Refusal,
}

/// How a Responses reply reports the chat completion. The default is Ollama's:
/// every finish is `completed`, reasoning a summary, a failure the upstream's words.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Options {
    /// Report a reply cut short (`length`, `content_filter`) as `incomplete`,
    /// and an unknown finish reason as a failure
    /// ([`super::FailureKind::Unsupported`]), not `completed`.
    pub honest_finish: bool,
    /// Report a provider cutoff when tool calls were emitted, leaving
    /// text-only replies and unknown finish reasons at their defaults.
    /// Named calls with complete JSON arguments stay completed. For raw
    /// freeform input, the last call to receive a fragment is presumed cut short.
    pub report_tool_truncation: bool,
    /// Return reasoning as `reasoning_text` content in an item whose id names
    /// the chat field it came in, and read it back into that field on the next
    /// request, as thinking models expect across tool calls. The default is a
    /// `summary_text` item.
    pub reasoning_text: bool,
    /// Say only what kind of failure it was in `response.failed`, never the
    /// upstream's message, which may quote the prompt. [`Failure::detail`] has it.
    pub generic_errors: bool,
}

/// One tool call, assembled from streamed argument fragments.
#[derive(Default)]
struct ToolCall {
    id: Option<String>,
    name: String,
    arguments: String,
}

/// Ollama's `ResponsesStreamConverter`, fed chat-completion SSE lines with
/// [`StreamConverter::line`] and [`StreamConverter::finish`]. Completion is
/// emitted on `[DONE]`, since usage follows the `finish_reason` chunk.
pub struct StreamConverter {
    // Configuration.
    response_id: String,
    item_id: String,
    model: String,
    request: Value,
    created_at: u64,
    options: Options,
    limits: Option<Limits>,
    thinking_apart: bool,

    // State.
    first_write: bool,
    output_index: usize,
    content_started: bool,
    /// The message's content parts in order, text or refusal, each with
    /// what has streamed into it so far. OpenAI sends one or the other;
    /// a backend sending both gets both, at their own indices.
    parts: Vec<(PartKind, String)>,
    sequence_number: u64,
    accumulated_thinking: String,
    reasoning_item_id: String,
    reasoning_started: bool,
    /// The chat field the reasoning arrived in.
    reasoning_field: &'static str,
    /// Reasoning items and message items opened so far, so a second of
    /// either has an id of its own.
    reasoning_items: usize,
    message_items: usize,
    /// The id of the message item that is open.
    message_id: String,
    /// Text and refusal received, one bound for both.
    output_bytes: usize,
    /// Reasoning received across the whole reply, bounded apart from the
    /// text: a reasoning item ending does not give its bytes back.
    reasoning_bytes: usize,
    tool_calls: BTreeMap<usize, ToolCall>,
    last_tool_fragment: Option<usize>,
    completed_items: Vec<Value>,
    usage: Option<Value>,
    saw_finish: bool,
    finish_reason: Option<String>,
    /// Why the reply is `incomplete`, once it is known to be.
    incomplete: Option<&'static str>,
    done: bool,
    error: Option<Value>,
    failure: Option<Failure>,
    /// What the web searches run for this reply found.
    hits: Vec<Hit>,
}

impl StreamConverter {
    /// `model` is the name the client asked for; `request` is echoed back
    /// into every `response` object as Ollama's `buildResponseObject` does.
    pub fn new(model: &str, request: &Value) -> Self {
        let suffix = gen_id();
        Self::with_ids(
            model,
            request,
            &format!("resp_{suffix}"),
            &format!("msg_{suffix}"),
            now_unix(),
        )
    }

    fn with_ids(
        model: &str,
        request: &Value,
        response_id: &str,
        item_id: &str,
        created_at: u64,
    ) -> Self {
        Self {
            response_id: response_id.to_string(),
            item_id: item_id.to_string(),
            model: model.to_string(),
            request: request.clone(),
            created_at,
            options: Options::default(),
            limits: None,
            thinking_apart: false,
            first_write: true,
            output_index: 0,
            content_started: false,
            parts: Vec::new(),
            sequence_number: 0,
            accumulated_thinking: String::new(),
            reasoning_item_id: String::new(),
            reasoning_started: false,
            reasoning_field: "reasoning_content",
            reasoning_items: 0,
            message_items: 0,
            message_id: String::new(),
            output_bytes: 0,
            reasoning_bytes: 0,
            tool_calls: BTreeMap::new(),
            last_tool_fragment: None,
            completed_items: Vec::new(),
            usage: None,
            saw_finish: false,
            finish_reason: None,
            incomplete: None,
            done: false,
            error: None,
            failure: None,
            hits: Vec::new(),
        }
    }

    /// How the reply reports the chat completion ([`Options`]).
    pub fn options(mut self, options: Options) -> Self {
        self.options = options;
        self
    }

    /// Bounds what the reply may hold; a reply over one fails with
    /// [`super::FailureKind::Limit`]. Without them nothing is bounded.
    pub fn limits(mut self, limits: Option<Limits>) -> Self {
        self.limits = limits;
        self
    }

    /// The provider whose reply this is, if known: some count thinking in
    /// the total alone ([`super::ReplyContext::provider`]).
    pub fn provider(mut self, provider: Option<&str>) -> Self {
        self.thinking_apart = provider.is_some_and(super::openai::leaves_thinking_out);
        self
    }

    /// Why the reply failed, once it has.
    pub fn failure(&self) -> Option<&Failure> {
        self.failure.as_ref()
    }

    /// Fails the reply from outside, for a reason the converter cannot see
    /// (the caller's own bound on a line): returns the `response.failed`
    /// event, or nothing if the reply already ended.
    pub fn abort(&mut self, failure: Failure) -> String {
        let mut out = self.first_write();
        out.push_str(&self.response_failed(failure));
        out
    }

    /// A web search as the `web_search_call` item OpenAI's own has.
    pub fn search(&mut self, event: &SearchEvent) -> String {
        if self.done {
            return String::new();
        }
        let mut out = self.first_write();
        let item = |id: &str, query: &str, status: &str| {
            json!({
                "id": format!("ws_{id}"),
                "type": "web_search_call",
                "status": status,
                "action": { "type": "search", "query": query, "queries": [query] },
            })
        };
        let output_index = self.output_index;
        match event {
            SearchEvent::Started { id, query } => {
                out.push_str(&self.finish_reasoning());
                out.push_str(&self.finish_message_item());
                let output_index = self.output_index;
                out.push_str(&self.new_event(
                    "response.output_item.added",
                    json!({ "output_index": output_index, "item": item(id, query, "in_progress") }),
                ));
                for kind in [
                    "response.web_search_call.in_progress",
                    "response.web_search_call.searching",
                ] {
                    out.push_str(&self.new_event(
                        kind,
                        json!({ "output_index": output_index, "item_id": format!("ws_{id}") }),
                    ));
                }
            }
            SearchEvent::Finished { id, query, outcome } => {
                let done = match outcome {
                    Ok(hits) => {
                        self.hits.extend(hits.iter().cloned());
                        let mut done = item(id, query, "completed");
                        let asked = |v: &Value| v == "web_search_call.action.sources";
                        if self.request["include"]
                            .as_array()
                            .is_some_and(|include| include.iter().any(asked))
                        {
                            done["action"]["sources"] = hits
                                .iter()
                                .map(|hit| json!({ "type": "url", "url": hit.url }))
                                .collect();
                        }
                        out.push_str(&self.new_event(
                            "response.web_search_call.completed",
                            json!({ "output_index": output_index, "item_id": format!("ws_{id}") }),
                        ));
                        done
                    }
                    Err(_) => item(id, query, "failed"),
                };
                out.push_str(&self.new_event(
                    "response.output_item.done",
                    json!({ "output_index": output_index, "item": done }),
                ));
                self.completed_items.push(done);
                self.output_index += 1;
            }
        }
        out
    }

    /// Translates one upstream SSE line, line ending already stripped.
    pub fn line(&mut self, line: &str) -> String {
        if self.done {
            return String::new();
        }
        let Some(payload) = line.strip_prefix("data:") else {
            return String::new();
        };
        let payload = payload.trim();
        let mut out = self.first_write();
        if payload == "[DONE]" {
            // Not proof of completion on its own, any more than EOF is.
            out.push_str(&self.conclude());
            return out;
        }
        let Ok(chunk) = serde_json::from_str::<Value>(payload) else {
            return out;
        };

        if let Some(usage) = chunk.get("usage").filter(|u| u.is_object()) {
            self.usage = Some(usage_of(usage, self.thinking_apart));
        }

        let Some(choice) = chunk
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|c| c.first())
        else {
            // The trailing usage chunk, or an in-band error.
            if let Some(error) = chunk.get("error") {
                let message = error
                    .get("message")
                    .and_then(Value::as_str)
                    .map(str::to_string)
                    .unwrap_or_else(|| error.to_string());
                out.push_str(&self.response_failed(Failure::upstream(message)));
            }
            return out;
        };
        let delta = choice.get("delta").unwrap_or(&Value::Null);

        // Reasoning first, as Ollama orders it. Field names: llama-server
        // and most providers, OpenRouter, llama.cpp git.
        let thinking = ["reasoning_content", "reasoning", "thinking"]
            .into_iter()
            .find_map(|k| delta.get(k).and_then(Value::as_str).map(|text| (k, text)))
            .filter(|(_, text)| !text.is_empty());
        if let Some((field, thinking)) = thinking {
            out.push_str(&self.process_thinking(field, thinking));
            if self.done {
                return out;
            }
        }

        // Fragments, unlike Ollama's whole `api.ToolCall`s: accumulated
        // until completion.
        if let Some(calls) = delta.get("tool_calls").and_then(Value::as_array) {
            for (position, call) in calls.iter().enumerate() {
                let index = call
                    .get("index")
                    .and_then(Value::as_u64)
                    .map(|i| i as usize)
                    .unwrap_or(position);
                if let Some(limits) = self.limits {
                    if index >= limits.tool_calls {
                        out.push_str(&self.response_failed(Failure::limit(
                            "the reply made more tool calls than the limit allows",
                        )));
                        return out;
                    }
                }
                let entry = self.tool_calls.entry(index).or_default();
                if let Some(id) = call
                    .get("id")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                {
                    entry.id.get_or_insert_with(|| id.to_string());
                }
                if let Some(function) = call.get("function") {
                    let name = function.get("name").and_then(Value::as_str).unwrap_or("");
                    let args = function
                        .get("arguments")
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    if let Some(limits) = self.limits {
                        if entry.name.len() + name.len() > limits.tool_argument_bytes {
                            out.push_str(&self.response_failed(Failure::limit(
                                "a tool call's name is longer than the limit allows",
                            )));
                            return out;
                        }
                        if entry.arguments.len() + args.len() > limits.tool_argument_bytes {
                            out.push_str(&self.response_failed(Failure::limit(
                                "a tool call's arguments are longer than the limit allows",
                            )));
                            return out;
                        }
                    }
                    entry.name.push_str(name);
                    entry.arguments.push_str(args);
                    if !name.is_empty() || !args.is_empty() {
                        self.last_tool_fragment = Some(index);
                    }
                }
            }
        }

        if let Some(content) = delta
            .get("content")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            out.push_str(&self.process_text_content(content));
            if self.done {
                return out;
            }
        }
        if let Some(refusal) = delta
            .get("refusal")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            out.push_str(&self.process_refusal(refusal));
            if self.done {
                return out;
            }
        }

        if let Some(reason) = choice
            .get("finish_reason")
            .and_then(Value::as_str)
            .filter(|r| !r.is_empty() && *r != "null")
        {
            self.saw_finish = true;
            self.finish_reason = Some(reason.to_string());
        }
        out
    }

    /// The end of the upstream's stream, by `[DONE]` or without it: the
    /// reply completes if a finish reason was seen, else it fails, for
    /// `bytes_to_lines` turns a dropped connection into EOF and partial
    /// output is not completion.
    fn conclude(&mut self) -> String {
        if self.saw_finish {
            self.process_completion()
        } else {
            self.response_failed(Failure::malformed(
                "the upstream ended the stream before a finish reason",
            ))
        }
    }

    /// End of upstream stream without `[DONE]`: completes if a
    /// `finish_reason` was seen, else fails.
    pub fn finish(&mut self) -> String {
        if self.done {
            return String::new();
        }
        let mut out = self.first_write();
        out.push_str(&self.conclude());
        out
    }

    /// Whether the response ended in `response.failed`.
    pub fn failed(&self) -> bool {
        self.error.is_some()
    }

    /// Ollama's `ToResponse`: the one `response` object a `stream: false`
    /// caller expects.
    pub fn fold<I, S>(&mut self, lines: I) -> Value
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        for line in lines {
            self.line(line.as_ref());
        }
        self.finish();
        self.final_response()
    }

    /// The `response` object as it stands once the stream is over.
    fn final_response(&self) -> Value {
        let items = self.completed_items.clone();
        let mut response = match &self.error {
            Some(error) => {
                let mut r = self.build_response_object("failed", items, self.usage.clone());
                r["error"] = error.clone();
                r
            }
            None => match self.incomplete {
                Some(reason) => {
                    let mut r = self.build_response_object("incomplete", items, self.usage.clone());
                    r["incomplete_details"] = json!({ "reason": reason });
                    r
                }
                None => self.build_response_object("completed", items, self.usage.clone()),
            },
        };
        response["completed_at"] = Value::from(now_unix());
        response
    }

    /// The status of an item that completes now: `incomplete` when the
    /// reply was cut short.
    fn item_status(&self) -> &'static str {
        if self.incomplete.is_some() {
            "incomplete"
        } else {
            "completed"
        }
    }

    // Chat gives one finish reason for the whole choice. A complete
    // object is evidence even for the last call (including wrapped input).
    fn tool_call_status(&self, index: usize, call: &ToolCall, custom: bool) -> &'static str {
        if self.incomplete.is_none() || !self.options.report_tool_truncation || call.name.is_empty()
        {
            return self.item_status();
        }
        let args = call.arguments.trim_start();
        let complete = if custom && !args.starts_with('{') {
            // Raw input has no closing delimiter. Use arrival order, since
            // parallel calls can interleave and resume at a lower index.
            !args.is_empty() && self.last_tool_fragment != Some(index)
        } else {
            serde_json::from_str::<Map<String, Value>>(&call.arguments).is_ok()
        };
        if complete {
            "completed"
        } else {
            self.item_status()
        }
    }

    /// Ollama emits `created`/`in_progress` with the first chunk.
    fn first_write(&mut self) -> String {
        if !self.first_write {
            return String::new();
        }
        self.first_write = false;
        let mut out = self.new_event(
            "response.created",
            json!({ "response": self.build_response_object("in_progress", Vec::new(), None) }),
        );
        out.push_str(&self.new_event(
            "response.in_progress",
            json!({ "response": self.build_response_object("in_progress", Vec::new(), None) }),
        ));
        out
    }

    /// Ollama's `buildResponseObject`, echoing the request.
    fn build_response_object(
        &self,
        status: &str,
        output: Vec<Value>,
        usage: Option<Value>,
    ) -> Value {
        let req = &self.request;
        let instructions = req
            .get("instructions")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(|s| Value::String(s.to_string()))
            .unwrap_or(Value::Null);
        let truncation = req
            .get("truncation")
            .cloned()
            .filter(|v| v.is_string())
            .unwrap_or_else(|| json!("disabled"));
        let tools = req
            .get("tools")
            .cloned()
            .filter(|v| v.is_array())
            .unwrap_or_else(|| json!([]));
        let text_format = req
            .pointer("/text/format")
            .cloned()
            .filter(|f| f.is_object())
            .unwrap_or_else(|| json!({ "type": "text" }));
        let reasoning = match req.get("reasoning") {
            Some(r) if r.get("effort").is_some() || r.get("summary").is_some() => json!({
                "effort": r.get("effort").cloned().unwrap_or(Value::Null),
                "summary": r.get("summary").cloned().unwrap_or(Value::Null),
            }),
            _ => Value::Null,
        };
        json!({
            "id": self.response_id,
            "object": "response",
            "created_at": self.created_at,
            "completed_at": Value::Null,
            "status": status,
            "incomplete_details": Value::Null,
            "model": self.model,
            "previous_response_id": Value::Null,
            "instructions": instructions,
            "output": output,
            "error": Value::Null,
            "tools": tools,
            "tool_choice": req.get("tool_choice").cloned().filter(|v| !v.is_null()).unwrap_or_else(|| json!("auto")),
            "truncation": truncation,
            "parallel_tool_calls": req.get("parallel_tool_calls").and_then(Value::as_bool).unwrap_or(true),
            "text": { "format": text_format },
            "top_p": req.get("top_p").cloned().filter(|v| v.is_number()).unwrap_or(json!(1.0)),
            "presence_penalty": 0,
            "frequency_penalty": 0,
            "top_logprobs": 0,
            "temperature": req.get("temperature").cloned().filter(|v| v.is_number()).unwrap_or(json!(1.0)),
            "reasoning": reasoning,
            "usage": usage,
            "max_output_tokens": req.get("max_output_tokens").cloned().unwrap_or(Value::Null),
            "max_tool_calls": Value::Null,
            // Never stored here, whatever was asked.
            "store": false,
            "background": req.get("background").and_then(Value::as_bool).unwrap_or(false),
            "service_tier": "default",
            "metadata": req.get("metadata").cloned().filter(|m| m.is_object()).unwrap_or_else(|| json!({})),
            "user": req.get("user").cloned().unwrap_or(Value::Null),
            "safety_identifier": req.get("safety_identifier").cloned().unwrap_or(Value::Null),
            "prompt_cache_key": Value::Null,
        })
    }

    /// Ollama's `processThinking`; `field` is the chat field it came in.
    fn process_thinking(&mut self, field: &'static str, thinking: &str) -> String {
        if self
            .limits
            .is_some_and(|limits| self.reasoning_bytes + thinking.len() > limits.output_bytes)
        {
            return self.response_failed(Failure::limit(
                "the reply's reasoning is longer than the limit allows",
            ));
        }
        // A reasoning item opens beside no other: the message so far is
        // complete, and any content after the reasoning is a message of its
        // own.
        let mut out = self.finish_message_item();
        if !self.reasoning_started {
            self.reasoning_started = true;
            self.reasoning_field = field;
            let suffix = self.response_id.trim_start_matches("resp_");
            let prefix = if self.options.reasoning_text {
                REASONING_FIELDS
                    .iter()
                    .find(|(name, _)| *name == field)
                    .map_or("rs_rc_", |(_, prefix)| prefix)
            } else {
                "rs_"
            };
            self.reasoning_item_id = match self.reasoning_items {
                0 => format!("{prefix}{suffix}"),
                n => format!("{prefix}{suffix}_{n}"),
            };
            self.reasoning_items += 1;
            let mut item =
                json!({ "id": self.reasoning_item_id, "type": "reasoning", "summary": [] });
            if self.options.reasoning_text {
                item["content"] = json!([]);
            }
            out.push_str(&self.new_event(
                "response.output_item.added",
                json!({ "output_index": self.output_index, "item": item }),
            ));
        }
        self.reasoning_bytes += thinking.len();
        self.accumulated_thinking.push_str(thinking);
        let event = if self.options.reasoning_text {
            json!({
                "item_id": self.reasoning_item_id,
                "output_index": self.output_index,
                "content_index": 0,
                "delta": thinking,
            })
        } else {
            json!({
                "item_id": self.reasoning_item_id,
                "output_index": self.output_index,
                "summary_index": 0,
                "delta": thinking,
            })
        };
        let kind = if self.options.reasoning_text {
            "response.reasoning_text.delta"
        } else {
            "response.reasoning_summary_text.delta"
        };
        out.push_str(&self.new_event(kind, event));
        out
    }

    /// Ollama's `finishReasoning`.
    fn finish_reasoning(&mut self) -> String {
        if !self.reasoning_started {
            return String::new();
        }
        let item_id = std::mem::take(&mut self.reasoning_item_id);
        let thinking = std::mem::take(&mut self.accumulated_thinking);
        let output_index = self.output_index;
        let text_mode = self.options.reasoning_text;
        let item = if text_mode {
            json!({
                "id": item_id,
                "type": "reasoning",
                "summary": [],
                "content": [{ "type": "reasoning_text", "text": thinking }],
            })
        } else {
            json!({
                "id": item_id,
                "type": "reasoning",
                "summary": [{ "type": "summary_text", "text": thinking }],
                "encrypted_content": thinking,
            })
        };
        self.completed_items.push(item.clone());
        self.reasoning_started = false;
        self.output_index += 1;

        let mut out = if text_mode {
            self.new_event(
                "response.reasoning_text.done",
                json!({ "item_id": item_id, "output_index": output_index, "content_index": 0, "text": thinking }),
            )
        } else {
            self.new_event(
                "response.reasoning_summary_text.done",
                json!({ "item_id": item_id, "output_index": output_index, "summary_index": 0, "text": thinking }),
            )
        };
        out.push_str(&self.new_event(
            "response.output_item.done",
            json!({ "output_index": output_index, "item": item }),
        ));
        out
    }

    /// Ollama's `processTextContent`.
    fn process_text_content(&mut self, content: &str) -> String {
        self.process_part(PartKind::Text, content)
    }

    /// A refusal streams like text, as a `refusal` part.
    fn process_refusal(&mut self, refusal: &str) -> String {
        self.process_part(PartKind::Refusal, refusal)
    }

    /// Appends `delta` to the message's current part of `kind`, opening
    /// the message and a new part as needed.
    fn process_part(&mut self, kind: PartKind, delta: &str) -> String {
        if self
            .limits
            .is_some_and(|limits| self.output_bytes + delta.len() > limits.output_bytes)
        {
            return self.response_failed(Failure::limit(
                "the reply's text is longer than the limit allows",
            ));
        }
        self.output_bytes += delta.len();
        let mut out = self.finish_reasoning();
        if !self.content_started {
            self.content_started = true;
            self.message_id = match self.message_items {
                0 => self.item_id.clone(),
                n => format!("{}_{n}", self.item_id),
            };
            self.message_items += 1;
            out.push_str(&self.new_event(
                "response.output_item.added",
                json!({
                    "output_index": self.output_index,
                    "item": {
                        "id": self.message_id,
                        "type": "message",
                        "status": "in_progress",
                        "role": "assistant",
                        "content": [],
                    },
                }),
            ));
        }
        if self.parts.last().is_none_or(|(k, _)| *k != kind) {
            self.parts.push((kind, String::new()));
            let index = self.parts.len() - 1;
            out.push_str(&self.new_event(
                "response.content_part.added",
                json!({
                    "item_id": self.message_id,
                    "output_index": self.output_index,
                    "content_index": index,
                    "part": part_json(kind, ""),
                }),
            ));
        }
        let index = self.parts.len() - 1;
        self.parts[index].1.push_str(delta);
        let (event, mut data) = match kind {
            PartKind::Text => ("response.output_text.delta", json!({ "logprobs": [] })),
            PartKind::Refusal => ("response.refusal.delta", json!({})),
        };
        data["item_id"] = json!(self.message_id);
        data["output_index"] = json!(self.output_index);
        data["content_index"] = json!(index);
        data["delta"] = json!(delta);
        out.push_str(&self.new_event(event, data));
        out
    }

    /// A part with its text whole, citing the search results it names.
    fn finished_part(&self, kind: PartKind, text: &str) -> Value {
        let mut part = part_json(kind, text);
        if kind == PartKind::Text && !self.hits.is_empty() {
            part["annotations"] = Value::Array(websearch::responses_annotations(text, &self.hits));
        }
        part
    }

    /// Ollama's `FinishMessageItem`, closing every part in order.
    fn finish_message_item(&mut self) -> String {
        if !self.content_started {
            return String::new();
        }
        self.content_started = false;
        let parts = std::mem::take(&mut self.parts);
        let item_id = self.message_id.clone();
        let output_index = self.output_index;
        let content: Vec<Value> = parts
            .iter()
            .map(|(kind, text)| self.finished_part(*kind, text))
            .collect();
        let item = json!({
            "id": item_id,
            "type": "message",
            "status": self.item_status(),
            "role": "assistant",
            "content": content,
        });
        self.completed_items.push(item.clone());
        self.output_index += 1;

        let mut out = String::new();
        for (index, (kind, text)) in parts.iter().enumerate() {
            let part = content[index].clone();
            for (n, annotation) in part["annotations"]
                .as_array()
                .into_iter()
                .flatten()
                .enumerate()
            {
                out.push_str(&self.new_event(
                    "response.output_text.annotation.added",
                    json!({
                        "item_id": item_id,
                        "output_index": output_index,
                        "content_index": index,
                        "annotation_index": n,
                        "annotation": annotation,
                    }),
                ));
            }
            let (event, mut data) = match kind {
                PartKind::Text => (
                    "response.output_text.done",
                    json!({ "text": text, "logprobs": [] }),
                ),
                PartKind::Refusal => ("response.refusal.done", json!({ "refusal": text })),
            };
            data["item_id"] = json!(item_id);
            data["output_index"] = json!(output_index);
            data["content_index"] = json!(index);
            out.push_str(&self.new_event(event, data));
            out.push_str(&self.new_event(
                "response.content_part.done",
                json!({ "item_id": item_id, "output_index": output_index, "content_index": index, "part": part }),
            ));
        }
        out.push_str(&self.new_event(
            "response.output_item.done",
            json!({ "output_index": output_index, "item": item }),
        ));
        out
    }

    /// Ollama's `emitFunctionCallEvents`, over the assembled calls.
    fn emit_function_call_events(&mut self) -> String {
        let mut out = String::new();
        let calls = std::mem::take(&mut self.tool_calls);
        let tools = self
            .request
            .get("tools")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let names = ToolNames::new(&tools);
        let suffix = self.response_id.trim_start_matches("resp_").to_string();
        let mut emitted = 0;
        for (i, (index, call)) in calls.into_iter().enumerate() {
            let output_index = self.output_index + i;
            let custom = names.is_custom(&call.name);
            let status = self.tool_call_status(index, &call, custom);
            let item_id = format!("{}_{suffix}_{i}", if custom { "ctc" } else { "fc" });
            let call_id = call.id.unwrap_or_else(|| format!("call_{suffix}_{i}"));
            let (namespace, name) = names.client_name(&call.name);

            // A freeform tool's input is decoded once whole; a function's
            // arguments are the text the model wrote.
            let (payload_field, payload) = if custom {
                ("input", custom_tool_input(&call.arguments))
            } else {
                ("arguments", Value::String(call.arguments.clone()))
            };
            let mut in_progress = json!({
                "id": item_id,
                "type": if custom { "custom_tool_call" } else { "function_call" },
                "status": "in_progress",
                "call_id": call_id,
                "name": name,
                payload_field: "",
            });
            let mut item = in_progress.clone();
            item["status"] = json!(status);
            item[payload_field] = payload.clone();
            if !namespace.is_empty() {
                in_progress["namespace"] = Value::String(namespace.clone());
                item["namespace"] = Value::String(namespace);
            }
            self.completed_items.push(item.clone());

            out.push_str(&self.new_event(
                "response.output_item.added",
                json!({ "output_index": output_index, "item": in_progress }),
            ));
            let (delta, done) = if custom {
                (
                    "response.custom_tool_call_input.delta",
                    "response.custom_tool_call_input.done",
                )
            } else {
                (
                    "response.function_call_arguments.delta",
                    "response.function_call_arguments.done",
                )
            };
            out.push_str(&self.new_event(
                delta,
                json!({ "item_id": item_id, "output_index": output_index, "delta": payload }),
            ));
            out.push_str(&self.new_event(
                done,
                json!({ "item_id": item_id, "output_index": output_index, payload_field: payload }),
            ));
            out.push_str(&self.new_event(
                "response.output_item.done",
                json!({ "output_index": output_index, "item": item }),
            ));
            emitted += 1;
        }
        self.output_index += emitted;
        out
    }

    /// Ollama's `processCompletion`: text closes before the function calls
    /// it announced, as in OpenAI's own output.
    fn process_completion(&mut self) -> String {
        if self.done {
            return String::new();
        }
        if self.options.honest_finish
            || (self.options.report_tool_truncation && !self.tool_calls.is_empty())
        {
            match self.finish_reason.as_deref() {
                None | Some("stop" | "tool_calls" | "function_call") => {}
                Some("length") => self.incomplete = Some("max_output_tokens"),
                Some("content_filter") => self.incomplete = Some("content_filter"),
                Some(other) if self.options.honest_finish => {
                    let detail =
                        format!("the upstream finished with {other:?}, which is not known");
                    return self.response_failed(Failure::unsupported(detail));
                }
                Some(_) => {}
            }
        }
        self.done = true;
        let mut out = self.finish_reasoning();
        out.push_str(&self.finish_message_item());
        out.push_str(&self.emit_function_call_events());
        let response = self.final_response();
        let kind = if self.incomplete.is_some() {
            "response.incomplete"
        } else {
            "response.completed"
        };
        out.push_str(&self.new_event(kind, json!({ "response": response })));
        out
    }

    /// Ollama's `ResponseFailed`.
    fn response_failed(&mut self, failure: Failure) -> String {
        if self.done {
            return String::new();
        }
        self.done = true;
        let message = if self.options.generic_errors {
            failure.kind.summary().to_string()
        } else {
            failure.detail.clone()
        };
        self.error = Some(json!({ "code": "server_error", "message": message }));
        self.failure = Some(failure);
        let response = self.final_response();
        self.new_event("response.failed", json!({ "response": response }))
    }

    /// Ollama's `newEvent`, already framed as SSE.
    fn new_event(&mut self, kind: &str, mut data: Value) -> String {
        data["type"] = Value::String(kind.to_string());
        data["sequence_number"] = Value::from(self.sequence_number);
        self.sequence_number += 1;
        format!("event: {kind}\ndata: {data}\n\n")
    }
}

/// The input of a freeform tool call: the `input` string of the arguments
/// the model wrote, or the arguments as they are if the model did not.
fn custom_tool_input(arguments: &str) -> Value {
    serde_json::from_str::<Value>(arguments)
        .ok()
        .and_then(|value| value.get("input").cloned())
        .unwrap_or_else(|| Value::String(arguments.to_string()))
}

/// A message content part of `kind` holding `text`.
fn part_json(kind: PartKind, text: &str) -> Value {
    match kind {
        PartKind::Text => {
            json!({ "type": "output_text", "text": text, "annotations": [], "logprobs": [] })
        }
        PartKind::Refusal => json!({ "type": "refusal", "refusal": text }),
    }
}

/// A chat completion's `usage` in the Responses API's spelling. The total is
/// the sum, or the upstream's where that holds more.
fn usage_of(usage: &Value, thinking_apart: bool) -> Value {
    let n = |v: Option<&Value>| v.and_then(Value::as_u64).unwrap_or(0);
    let input = n(usage.get("prompt_tokens"));
    let billed = super::openai::chat_output(usage, thinking_apart);
    let mut out = json!({
        "input_tokens": input,
        "output_tokens": billed.output,
        "total_tokens": input
            .saturating_add(billed.output)
            .saturating_add(billed.unexplained),
        "input_tokens_details": {
            "cached_tokens": n(usage.pointer("/prompt_tokens_details/cached_tokens")),
        },
        "output_tokens_details": {
            "reasoning_tokens": billed.reasoning.unwrap_or(0),
        },
    });
    // Not OpenAI's field, but cache writes are billed above input.
    let written = n(usage.pointer("/prompt_tokens_details/cache_write_tokens"));
    if written > 0 {
        out["input_tokens_details"]["cache_write_tokens"] = written.into();
    }
    out
}

#[cfg(test)]
mod options_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cache_write_survives_the_translation() {
        let usage = json!({"prompt_tokens": 10, "prompt_tokens_details": {"cached_tokens": 4, "cache_write_tokens": 3}});
        assert_eq!(
            usage_of(&usage, false)["input_tokens_details"],
            json!({"cached_tokens": 4, "cache_write_tokens": 3})
        );
        let plain = usage_of(&json!({"prompt_tokens": 10}), false);
        assert!(plain["input_tokens_details"]
            .get("cache_write_tokens")
            .is_none());
    }

    /// Parses every `data:` line of an SSE text back into JSON events.
    pub(super) fn events(sse: &str) -> Vec<Value> {
        sse.lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }

    pub(super) fn kinds(events: &[Value]) -> Vec<&str> {
        events.iter().map(|e| e["type"].as_str().unwrap()).collect()
    }

    pub(super) fn roles(messages: &[Value]) -> Vec<&str> {
        messages
            .iter()
            .map(|m| m["role"].as_str().unwrap())
            .collect()
    }

    fn converter(request: Value) -> StreamConverter {
        StreamConverter::with_ids(
            "llmman.provider/mockprov/mock-model",
            &request,
            "resp_test",
            "msg_test",
            1_700_000_000,
        )
    }

    fn run(request: Value, lines: &[&str]) -> (StreamConverter, Vec<Value>) {
        let mut c = converter(request);
        let mut sse = String::new();
        for line in lines {
            sse.push_str(&c.line(line));
        }
        sse.push_str(&c.finish());
        (c, events(&sse))
    }

    // -- request ------------------------------------------------------------

    /// The shape Codex actually sends on its first turn: instructions, a
    /// developer message, a user message, function tools and a couple of
    /// tool types chat completions has no name for.
    #[test]
    fn a_codex_first_turn_becomes_chat_messages_and_function_tools() {
        let req = json!({
            "model": "claude-sonnet-5",
            "instructions": "You are Codex.",
            "input": [
                { "type": "message", "role": "developer", "content": [{ "type": "input_text", "text": "Sandbox: read-only." }] },
                { "type": "message", "role": "user", "content": [{ "type": "input_text", "text": "Reply OK" }] }
            ],
            "tools": [
                { "type": "function", "name": "shell", "description": "Run a command", "strict": false,
                  "parameters": { "type": "object", "properties": { "cmd": { "type": "string" } } } },
                { "type": "web_search" }
            ],
            "tool_choice": "auto",
            "parallel_tool_calls": true,
            "store": false,
            "stream": true,
            "include": ["reasoning.encrypted_content"],
            "prompt_cache_key": "abc",
            "max_output_tokens": 512
        });
        let chat = from_responses_request(&req).unwrap();

        assert_eq!(chat["model"], "claude-sonnet-5");
        assert_eq!(chat["stream"], true);
        assert_eq!(chat["stream_options"]["include_usage"], true);
        assert_eq!(chat["max_tokens"], 512);
        for gone in [
            "store",
            "include",
            "prompt_cache_key",
            "max_output_tokens",
            "instructions",
            "input",
        ] {
            assert!(chat.get(gone).is_none(), "{gone} leaked through");
        }

        let messages = chat["messages"].as_array().unwrap();
        assert_eq!(
            roles(messages),
            ["system", "system", "user"],
            "{messages:#?}"
        );
        assert_eq!(messages[0]["content"], "You are Codex.");
        assert_eq!(messages[1]["content"], "Sandbox: read-only.");
        assert_eq!(messages[2]["content"], "Reply OK");

        let tools = chat["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 1, "web_search must be dropped: {tools:#?}");
        assert_eq!(tools[0]["type"], "function");
        assert_eq!(tools[0]["function"]["name"], "shell");
        assert_eq!(tools[0]["function"]["description"], "Run a command");
        assert_eq!(tools[0]["function"]["parameters"]["type"], "object");
        assert_eq!(tools[0]["function"]["strict"], false);
        assert_eq!(chat["tool_choice"], "auto");
        assert_eq!(chat["parallel_tool_calls"], true);
    }

    /// The second turn after a tool call: the model's own text and
    /// function_call items come back as one assistant message with
    /// `tool_calls`, its output as a `tool` message, and its reasoning
    /// not at all.
    #[test]
    fn a_tool_call_round_trip_becomes_assistant_tool_calls_and_a_tool_message() {
        let req = json!({
            "model": "m",
            "input": [
                { "role": "user", "content": "list files" },
                { "type": "reasoning", "id": "rs_1", "summary": [{ "type": "summary_text", "text": "I should ls." }], "encrypted_content": "I should ls." },
                { "type": "message", "role": "assistant", "content": [{ "type": "output_text", "text": "Listing." }] },
                { "type": "function_call", "call_id": "call_1", "name": "shell", "arguments": "{\"cmd\":\"ls\"}" },
                { "type": "function_call", "call_id": "call_2", "name": "shell", "arguments": "{\"cmd\":\"pwd\"}" },
                { "type": "function_call_output", "call_id": "call_1", "output": "a\nb\n" },
                { "type": "function_call_output", "call_id": "call_2", "output": [{ "type": "input_text", "text": "/tmp" }] }
            ]
        });
        let chat = from_responses_request(&req).unwrap();
        let messages = chat["messages"].as_array().unwrap();
        assert_eq!(
            roles(messages),
            ["user", "assistant", "tool", "tool"],
            "{messages:#?}"
        );
        assert_eq!(messages[1]["content"], "Listing.");
        let calls = messages[1]["tool_calls"].as_array().unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0]["id"], "call_1");
        assert_eq!(calls[0]["type"], "function");
        assert_eq!(calls[0]["function"]["name"], "shell");
        assert_eq!(calls[0]["function"]["arguments"], "{\"cmd\":\"ls\"}");
        assert_eq!(calls[1]["id"], "call_2");
        assert_eq!(messages[2]["tool_call_id"], "call_1");
        assert_eq!(messages[2]["content"], "a\nb\n");
        assert_eq!(messages[3]["tool_call_id"], "call_2");
        assert_eq!(messages[3]["content"], "/tmp");
        assert!(chat.get("tools").is_none(), "no tools were offered");
        let all: String = chat.to_string();
        assert!(
            !all.contains("I should ls."),
            "reasoning must not reach the provider"
        );
    }

    /// Ollama's merge rule: an assistant message replayed between a
    /// function_call and its output is folded into the message that
    /// made the call, so the tool result still directly follows it.
    #[test]
    fn an_assistant_message_between_a_call_and_its_output_is_merged() {
        let req = json!({ "model": "m", "input": [
            { "role": "user", "content": "go" },
            { "type": "function_call", "call_id": "c1", "name": "f", "arguments": "{}" },
            { "type": "message", "role": "assistant", "content": "Working on it." },
            { "type": "function_call_output", "call_id": "c1", "output": "done" },
            { "type": "message", "role": "assistant", "content": "All done." }
        ]});
        let messages = from_responses_request(&req).unwrap()["messages"].clone();
        let messages = messages.as_array().unwrap();
        assert_eq!(
            roles(messages),
            ["user", "assistant", "tool", "assistant"],
            "{messages:#?}"
        );
        assert_eq!(messages[1]["content"], "Working on it.");
        assert_eq!(messages[1]["tool_calls"][0]["id"], "c1");
        assert_eq!(messages[3]["content"], "All done.");
    }

    /// The item codex 0.170.0 sent after `create_goal`, as captured.
    #[test]
    fn an_output_that_answers_no_call_is_a_user_message() {
        let injected = json!({
            "type": "function_call_output",
            "id": "fco_01a29f0f-5445-7212-974d-226da49adc40",
            "name": "goal_objective",
            "namespace": "agent",
            "output": "read from the agents directory and print some content"
        });
        let req = json!({ "model": "m", "input": [
            { "role": "user", "content": "go" },
            { "type": "function_call", "call_id": "call_1", "name": "create_goal", "arguments": "{}" },
            { "type": "function_call_output", "call_id": "call_1", "output": "ok" },
            injected,
        ]});
        assert_eq!(unsupported(&req), None);
        let messages = from_responses_request(&req).unwrap()["messages"].clone();
        assert_eq!(
            roles(messages.as_array().unwrap()),
            ["user", "assistant", "tool", "user"],
            "{messages:#?}"
        );
        assert_eq!(
            messages[3]["content"],
            "agent.goal_objective: read from the agents directory and print some content"
        );

        // Without a name it is a result whose call cannot be told.
        let mut nameless = req;
        nameless["input"][3].as_object_mut().unwrap().remove("name");
        assert!(from_responses_request(&nameless).is_err());
        assert!(unsupported(&nameless).unwrap().contains("call_id"));
    }

    /// A function call with no assistant text before it still needs an
    /// assistant message to hang off, with no `content` at all, which
    /// every provider accepts where an empty string is rejected by some.
    #[test]
    fn a_bare_function_call_gets_its_own_assistant_message() {
        let req = json!({ "model": "m", "input": [
            { "role": "user", "content": "go" },
            { "type": "function_call", "call_id": "c", "name": "f", "arguments": {"x": 1} },
            { "type": "function_call_output", "call_id": "c", "output": "done" }
        ]});
        let messages = from_responses_request(&req).unwrap()["messages"].clone();
        assert_eq!(messages[1]["role"], "assistant");
        assert!(messages[1].get("content").is_none(), "{:#?}", messages[1]);
        // Non-string arguments are serialized, never dropped.
        assert_eq!(
            messages[1]["tool_calls"][0]["function"]["arguments"],
            "{\"x\":1}"
        );
    }

    /// Ollama's namespace handling: a `namespace` tool is flattened into
    /// `namespace.member` functions on the way out, a `function_call`
    /// naming a member is qualified the same way on the way back in
    /// (whether it carries `namespace` or a dotted/colon name), and the
    /// model's call to one is reported under its namespace.
    #[test]
    fn namespace_tools_are_flattened_and_calls_to_them_qualified() {
        let tools = json!([
            { "type": "namespace", "name": "agents", "tools": [
                { "type": "function", "name": "spawn", "parameters": { "type": "object" } },
                { "type": "function", "name": "_wait" }
            ]},
            { "type": "function", "name": "shell" }
        ]);
        let req = json!({ "model": "m", "tools": tools, "input": [
            { "role": "user", "content": "go" },
            { "type": "function_call", "call_id": "c1", "namespace": "agents", "name": "spawn", "arguments": "{}" },
            { "type": "function_call", "call_id": "c2", "name": "agents:_wait", "arguments": "{}" },
            { "type": "function_call", "call_id": "c3", "name": "shell", "arguments": "{}" }
        ]});
        let chat = from_responses_request(&req).unwrap();
        let names: Vec<&str> = chat["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["function"]["name"].as_str().unwrap())
            .collect();
        assert_eq!(names, ["agents_spawn", "agents_wait", "shell"]);
        for name in names {
            assert!(
                name.chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-'),
                "{name} is not a chat-completions function name"
            );
        }
        let calls = chat["messages"][1]["tool_calls"].as_array().unwrap();
        assert_eq!(calls[0]["function"]["name"], "agents_spawn");
        assert_eq!(calls[1]["function"]["name"], "agents_wait");
        assert_eq!(calls[2]["function"]["name"], "shell");

        let lines = [
            r#"data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_x","function":{"name":"agents_spawn","arguments":"{}"}}]},"finish_reason":null}]}"#,
            r#"data: {"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}"#,
            "data: [DONE]",
        ];
        let (_, events) = run(json!({ "tools": tools }), &lines);
        let item = &events
            .iter()
            .find(|e| e["type"] == "response.output_item.done")
            .unwrap()["item"];
        assert_eq!(item["namespace"], "agents");
        assert_eq!(item["name"], "spawn");
    }

    #[test]
    fn a_string_input_is_one_user_message() {
        let chat = from_responses_request(&json!({ "model": "m", "input": "hi" })).unwrap();
        assert_eq!(
            chat["messages"],
            json!([{ "role": "user", "content": "hi" }])
        );
    }

    #[test]
    fn an_image_forces_the_array_content_form_and_text_alone_does_not() {
        let with_image = from_responses_request(&json!({ "model": "m", "input": [{
            "role": "user",
            "content": [
                { "type": "input_text", "text": "what is this" },
                { "type": "input_image", "image_url": "data:image/png;base64,AAAA" }
            ]
        }]}))
        .unwrap();
        let content = with_image["messages"][0]["content"].as_array().unwrap();
        assert_eq!(
            content[0],
            json!({ "type": "text", "text": "what is this" })
        );
        assert_eq!(content[1]["type"], "image_url");
        assert_eq!(content[1]["image_url"]["url"], "data:image/png;base64,AAAA");

        // Parts keep their order: an image before its caption stays before it.
        let image_first = from_responses_request(&json!({ "model": "m", "input": [{
            "role": "user",
            "content": [
                { "type": "input_image", "image_url": "data:image/png;base64,AAAA" },
                { "type": "input_text", "text": "caption" }
            ]
        }]}))
        .unwrap();
        let content = image_first["messages"][0]["content"].as_array().unwrap();
        assert_eq!(content[0]["type"], "image_url");
        assert_eq!(content[1]["text"], "caption");

        let detailed = from_responses_request(&json!({ "model": "m", "input": [{
            "role": "user",
            "content": [{ "type": "input_image", "image_url": "data:image/png;base64,AAAA", "detail": "high" }]
        }]})).unwrap();
        assert_eq!(
            detailed["messages"][0]["content"][0]["image_url"]["detail"],
            "high"
        );

        let audio = from_responses_request(&json!({ "model": "m", "input": [{
            "role": "user",
            "content": [{ "type": "input_audio", "audio_url": "data:audio/wav;base64,AAAA" }]
        }]}));
        assert!(audio.unwrap_err().to_string().contains("input_audio"));

        let by_id = from_responses_request(&json!({ "model": "m", "input": [{
            "role": "user",
            "content": [{ "type": "input_image", "file_id": "f" }]
        }]}));
        assert!(by_id.unwrap_err().to_string().contains("image_url"));

        // An item carrying context this cannot replay is refused too.
        let compaction = from_responses_request(&json!({ "model": "m", "input": [
            { "type": "compaction", "encrypted_content": "..." },
            { "role": "user", "content": "hi" }
        ]}));
        assert!(compaction.unwrap_err().to_string().contains("compaction"));

        let file = from_responses_request(&json!({ "model": "m", "input": [{
            "role": "user",
            "content": [{ "type": "input_file", "filename": "a.pdf", "file_data": "..." }]
        }]}));
        assert!(file.unwrap_err().to_string().contains("file inputs"));

        let text_only = from_responses_request(&json!({ "model": "m", "input": [{
            "role": "user",
            "content": [{ "type": "input_text", "text": "a" }, { "type": "input_text", "text": "b" }]
        }]})).unwrap();
        assert_eq!(text_only["messages"][0]["content"], "ab");
    }

    #[test]
    fn tool_choice_object_form_is_nested_the_chat_way() {
        let req = json!({ "model": "m", "input": "x",
            "tools": [{ "type": "function", "name": "f" }],
            "tool_choice": { "type": "function", "name": "f" } });
        assert_eq!(
            from_responses_request(&req).unwrap()["tool_choice"],
            json!({ "type": "function", "function": { "name": "f" } })
        );
        let req = json!({ "model": "m", "input": "x",
            "tools": [{ "type": "function", "name": "f" }], "tool_choice": "required" });
        assert_eq!(
            from_responses_request(&req).unwrap()["tool_choice"],
            "required"
        );

        // A forced namespace member gets the name the model is offered it
        // under, whether the namespace is explicit or in the name.
        let ns_tools = json!([{ "type": "namespace", "name": "ns", "tools": [{ "type": "function", "name": "f" }] }]);
        for choice in [
            json!({ "type": "function", "namespace": "ns", "name": "f" }),
            json!({ "type": "function", "name": "ns.f" }),
        ] {
            let req =
                json!({ "model": "m", "input": "x", "tools": ns_tools, "tool_choice": choice });
            assert_eq!(
                from_responses_request(&req).unwrap()["tool_choice"]["function"]["name"],
                "ns_f"
            );
        }
        // A choice of a dropped hosted tool is `auto`.
        let req = json!({ "model": "m", "input": "x",
            "tools": [{ "type": "function", "name": "f" }, { "type": "web_search" }],
            "tool_choice": { "type": "web_search" } });
        assert_eq!(from_responses_request(&req).unwrap()["tool_choice"], "auto");
    }

    /// `tool_choice` and `parallel_tool_calls` without any tools is a 400
    /// from OpenAI itself; when every tool was a non-function one they
    /// must go with them.
    #[test]
    fn tool_options_are_dropped_with_the_last_tool() {
        let req = json!({ "model": "m", "input": "x",
            "tools": [{ "type": "web_search" }], "tool_choice": "auto", "parallel_tool_calls": false });
        let chat = from_responses_request(&req).unwrap();
        assert!(chat.get("tools").is_none());
        assert!(chat.get("tool_choice").is_none());
        assert!(chat.get("parallel_tool_calls").is_none());
    }

    /// Ollama maps `reasoning.effort` to its think level and a
    /// `json_schema` text format to its `format`; the chat-completions
    /// spellings are `reasoning_effort` and `response_format`.
    #[test]
    fn reasoning_effort_and_json_schema_take_their_chat_spellings() {
        let req = json!({ "model": "m", "input": "x",
            "reasoning": { "effort": "high", "summary": "auto" },
            "text": { "format": { "type": "json_schema", "name": "answer", "strict": true,
                                  "schema": { "type": "object", "properties": { "ok": { "type": "boolean" } } } } } });
        let chat = from_responses_request(&req).unwrap();
        assert_eq!(chat["reasoning_effort"], "high");
        assert_eq!(chat["response_format"]["type"], "json_schema");
        assert_eq!(chat["response_format"]["json_schema"]["name"], "answer");
        assert_eq!(chat["response_format"]["json_schema"]["strict"], true);
        assert_eq!(
            chat["response_format"]["json_schema"]["schema"]["type"],
            "object"
        );

        let plain = from_responses_request(
            &json!({ "model": "m", "input": "x", "text": { "format": { "type": "text" } } }),
        )
        .unwrap();
        assert!(plain.get("response_format").is_none());

        let object = from_responses_request(
            &json!({ "model": "m", "input": "x", "text": { "format": { "type": "json_object" } } }),
        )
        .unwrap();
        assert_eq!(object["response_format"], json!({ "type": "json_object" }));
        assert!(plain.get("reasoning_effort").is_none());
    }

    // -- response -----------------------------------------------------------

    const TEXT_STREAM: &[&str] = &[
        "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}",
        "",
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"O\"},\"finish_reason\":null}]}",
        "",
        ": keep-alive",
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"K\"},\"finish_reason\":null}]}",
        "",
        "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}",
        "",
        "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":4,\"total_tokens\":14,\"prompt_tokens_details\":{\"cached_tokens\":3}}}",
        "",
        "data: [DONE]",
    ];

    fn text_request() -> Value {
        json!({ "model": "mock-model", "instructions": "Be terse.", "input": "hi",
                "temperature": 0.2, "max_output_tokens": 64, "tools": [{ "type": "function", "name": "f" }] })
    }

    /// The event sequence Codex requires, Ollama's, exactly, with the
    /// usage that only arrives after `finish_reason` still making it
    /// into `completed`, and the request echoed back into every
    /// `response` object.
    #[test]
    fn a_text_reply_is_ollamas_event_sequence() {
        let (c, events) = run(text_request(), TEXT_STREAM);
        assert_eq!(
            kinds(&events),
            [
                "response.created",
                "response.in_progress",
                "response.output_item.added",
                "response.content_part.added",
                "response.output_text.delta",
                "response.output_text.delta",
                "response.output_text.done",
                "response.content_part.done",
                "response.output_item.done",
                "response.completed",
            ]
        );
        assert!(!c.failed());

        let created = &events[0]["response"];
        assert_eq!(created["id"], "resp_test");
        assert_eq!(created["object"], "response");
        assert_eq!(created["status"], "in_progress");
        assert_eq!(created["model"], "llmman.provider/mockprov/mock-model");
        assert_eq!(created["output"], json!([]));
        assert!(created["usage"].is_null());
        assert!(created["completed_at"].is_null());
        // Ollama's buildResponseObject echoes the request.
        assert_eq!(created["instructions"], "Be terse.");
        assert_eq!(created["temperature"], 0.2);
        assert_eq!(created["top_p"], 1.0);
        assert_eq!(created["max_output_tokens"], 64);
        assert_eq!(created["tools"][0]["name"], "f");
        assert_eq!(created["tool_choice"], "auto");
        assert_eq!(created["truncation"], "disabled");
        assert_eq!(created["parallel_tool_calls"], true);

        // Supplied values are echoed rather than the defaults.
        let (_, echoed) = run(
            json!({ "tool_choice": "required", "parallel_tool_calls": false }),
            TEXT_STREAM,
        );
        assert_eq!(echoed[0]["response"]["tool_choice"], "required");
        assert_eq!(echoed[0]["response"]["parallel_tool_calls"], false);
        assert_eq!(created["text"]["format"]["type"], "text");
        assert_eq!(created["store"], false);
        assert_eq!(created["service_tier"], "default");
        assert!(created["reasoning"].is_null());

        assert_eq!(events[4]["delta"], "O");
        assert_eq!(events[4]["item_id"], "msg_test");
        assert_eq!(events[4]["output_index"], 0);
        assert_eq!(events[4]["content_index"], 0);
        assert_eq!(events[4]["logprobs"], json!([]));
        assert_eq!(events[5]["delta"], "K");

        let item = &events[8]["item"];
        assert_eq!(item["type"], "message");
        assert_eq!(item["role"], "assistant");
        assert_eq!(item["status"], "completed");
        assert_eq!(
            item["content"],
            json!([{ "type": "output_text", "text": "OK", "annotations": [], "logprobs": [] }])
        );

        let completed = &events[9]["response"];
        assert_eq!(completed["status"], "completed");
        assert!(completed["completed_at"].is_number());
        assert_eq!(completed["output"].as_array().unwrap().len(), 1);
        assert_eq!(completed["output"][0], *item);
        assert_eq!(completed["usage"]["input_tokens"], 10);
        assert_eq!(completed["usage"]["output_tokens"], 4);
        assert_eq!(completed["usage"]["total_tokens"], 14);
        assert_eq!(
            completed["usage"]["input_tokens_details"]["cached_tokens"],
            3
        );
        assert_eq!(
            completed["usage"]["output_tokens_details"]["reasoning_tokens"],
            0
        );

        // Sequence numbers are contiguous from zero.
        let seq: Vec<u64> = events
            .iter()
            .map(|e| e["sequence_number"].as_u64().unwrap())
            .collect();
        assert_eq!(seq, (0..events.len() as u64).collect::<Vec<_>>());
    }

    /// Every event is framed `event: <type>` / `data: <json>` with the
    /// type repeated inside, since Codex reads the JSON, not the name.
    #[test]
    fn events_are_framed_as_sse() {
        let mut c = converter(json!({}));
        let sse = c.line(TEXT_STREAM[0]);
        let mut lines = sse.lines();
        assert_eq!(lines.next(), Some("event: response.created"));
        let data = lines.next().unwrap().strip_prefix("data: ").unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(data).unwrap()["type"],
            "response.created"
        );
        assert_eq!(lines.next(), Some(""));
        assert_eq!(lines.next(), Some("event: response.in_progress"));
    }

    /// Fragmented, interleaved tool-call deltas (as OpenAI-compatible
    /// servers really stream parallel calls) come out as whole
    /// function_call items, in index order, after any text, each with
    /// Ollama's four events.
    #[test]
    fn tool_calls_are_assembled_into_function_call_items() {
        let lines = [
            r#"data: {"choices":[{"index":0,"delta":{"content":"Running."},"finish_reason":null}]}"#,
            r#"data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_a","type":"function","function":{"name":"shell","arguments":""}}]},"finish_reason":null}]}"#,
            r#"data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"id":"call_b","type":"function","function":{"name":"shell","arguments":"{\"cmd\":"}}]},"finish_reason":null}]}"#,
            r#"data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"cmd\":\"ls\"}"}}]},"finish_reason":null}]}"#,
            r#"data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"function":{"arguments":"\"pwd\"}"}}]},"finish_reason":null}]}"#,
            r#"data: {"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}"#,
            "data: [DONE]",
        ];
        let (_, events) = run(json!({}), &lines);
        let after_text: Vec<&str> = kinds(&events)[8..].to_vec();
        assert_eq!(
            after_text,
            [
                "response.output_item.added",
                "response.function_call_arguments.delta",
                "response.function_call_arguments.done",
                "response.output_item.done",
                "response.output_item.added",
                "response.function_call_arguments.delta",
                "response.function_call_arguments.done",
                "response.output_item.done",
                "response.completed",
            ]
        );
        let done: Vec<&Value> = events
            .iter()
            .filter(|e| e["type"] == "response.output_item.done")
            .map(|e| &e["item"])
            .collect();
        assert_eq!(done.len(), 3, "{events:#?}");
        assert_eq!(done[0]["type"], "message");
        assert_eq!(done[0]["content"][0]["text"], "Running.");
        assert_eq!(done[1]["type"], "function_call");
        assert_eq!(done[1]["call_id"], "call_a");
        assert_eq!(done[1]["name"], "shell");
        assert_eq!(done[1]["arguments"], "{\"cmd\":\"ls\"}");
        assert_eq!(done[1]["status"], "completed");
        assert!(done[1].get("namespace").is_none());
        assert_eq!(done[2]["call_id"], "call_b");
        assert_eq!(done[2]["arguments"], "{\"cmd\":\"pwd\"}");
        let added: Vec<&Value> = events
            .iter()
            .filter(|e| {
                e["type"] == "response.output_item.added" && e["item"]["type"] == "function_call"
            })
            .collect();
        assert_eq!(added[0]["item"]["status"], "in_progress");
        assert_eq!(added[0]["item"]["arguments"], "");
        assert_eq!(added[0]["output_index"], 1);
        assert_eq!(added[1]["output_index"], 2);

        let completed = events.last().unwrap();
        assert_eq!(completed["response"]["status"], "completed");
        let output = completed["response"]["output"].as_array().unwrap();
        assert_eq!(output.len(), 3);
        assert_eq!(output[1]["id"], "fc_test_0");
        assert_eq!(output[2]["id"], "fc_test_1");
        let arg_deltas: Vec<&str> = events
            .iter()
            .filter(|e| e["type"] == "response.function_call_arguments.delta")
            .map(|e| e["delta"].as_str().unwrap())
            .collect();
        assert_eq!(arg_deltas, ["{\"cmd\":\"ls\"}", "{\"cmd\":\"pwd\"}"]);
    }

    /// A provider that streams tool calls without ids still yields a
    /// usable `call_id`, since Codex sends it back verbatim.
    #[test]
    fn a_tool_call_without_an_id_is_given_one() {
        let lines = [
            r#"data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"name":"f","arguments":"{}"}}]},"finish_reason":null}]}"#,
            r#"data: {"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}"#,
            "data: [DONE]",
        ];
        let (_, events) = run(json!({}), &lines);
        let item = &events
            .iter()
            .find(|e| e["type"] == "response.output_item.done")
            .unwrap()["item"];
        assert_eq!(item["call_id"], "call_test_0");
        assert_eq!(item["name"], "f");
    }

    /// Reasoning is its own item, streamed as Ollama streams it -
    /// `reasoning_summary_text` deltas, a `summary_text` summary and the
    /// text again as `encrypted_content`, closed the moment the answer
    /// starts, under whichever of the three field names the provider
    /// uses.
    #[test]
    fn reasoning_precedes_the_message_as_its_own_item() {
        for field in ["reasoning_content", "reasoning", "thinking"] {
            let lines = [
                format!(
                    r#"data: {{"choices":[{{"index":0,"delta":{{"{field}":"Let me "}},"finish_reason":null}}]}}"#
                ),
                format!(
                    r#"data: {{"choices":[{{"index":0,"delta":{{"{field}":"think."}},"finish_reason":null}}]}}"#
                ),
                r#"data: {"choices":[{"index":0,"delta":{"content":"OK"},"finish_reason":null}]}"#
                    .to_string(),
                r#"data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#.to_string(),
                "data: [DONE]".to_string(),
            ];
            let refs: Vec<&str> = lines.iter().map(String::as_str).collect();
            let (_, events) = run(json!({}), &refs);
            assert_eq!(
                kinds(&events),
                [
                    "response.created",
                    "response.in_progress",
                    "response.output_item.added",
                    "response.reasoning_summary_text.delta",
                    "response.reasoning_summary_text.delta",
                    "response.reasoning_summary_text.done",
                    "response.output_item.done",
                    "response.output_item.added",
                    "response.content_part.added",
                    "response.output_text.delta",
                    "response.output_text.done",
                    "response.content_part.done",
                    "response.output_item.done",
                    "response.completed",
                ],
                "{field}"
            );
            assert_eq!(
                events[2]["item"],
                json!({ "id": "rs_test", "type": "reasoning", "summary": [] })
            );
            assert_eq!(events[3]["delta"], "Let me ");
            assert_eq!(events[3]["summary_index"], 0);
            assert_eq!(events[5]["text"], "Let me think.");
            let reasoning = &events[6]["item"];
            assert_eq!(reasoning["type"], "reasoning");
            assert_eq!(reasoning["id"], "rs_test");
            assert_eq!(
                reasoning["summary"],
                json!([{ "type": "summary_text", "text": "Let me think." }])
            );
            assert_eq!(reasoning["encrypted_content"], "Let me think.");
            assert_eq!(events[6]["output_index"], 0);
            assert_eq!(events[12]["output_index"], 1);
            let output = events[13]["response"]["output"].as_array().unwrap();
            assert_eq!(output.len(), 2);
            assert_eq!(output[0]["type"], "reasoning");
            assert_eq!(output[1]["type"], "message");
        }
    }

    /// `previous_response_id` cannot be honoured without a store and is
    /// refused rather than answered with the history missing.
    #[test]
    fn a_previous_response_id_is_refused() {
        let err =
            from_responses_request(&json!({ "input": "hi", "previous_response_id": "resp_1" }))
                .unwrap_err();
        assert!(err.to_string().contains("previous_response_id"), "{err}");
        assert!(
            from_responses_request(&json!({ "input": "hi", "previous_response_id": null })).is_ok()
        );
    }

    /// Fields with a chat-completion spelling are forwarded, and a
    /// replayed refusal is what the assistant said.
    #[test]
    fn user_verbosity_and_refusals_are_forwarded() {
        let chat = from_responses_request(&json!({
            "input": [
                { "role": "user", "content": "hi" },
                { "role": "assistant", "content": [{ "type": "refusal", "refusal": "I cannot." }] }
            ],
            "user": "u1", "text": { "verbosity": "low" }
        }))
        .unwrap();
        assert_eq!(chat["user"], "u1");
        assert_eq!(chat["verbosity"], "low");
        assert_eq!(chat["messages"][1]["content"], "I cannot.");
        let both = from_responses_request(
            &json!({ "input": "hi", "user": "u1", "safety_identifier": "s1" }),
        )
        .unwrap();
        assert_eq!(both["user"], "u1");
        assert_eq!(both["safety_identifier"], "s1");
    }

    /// Text and a refusal in one message are two parts at their own
    /// indices, both kept.
    #[test]
    fn mixed_text_and_refusal_are_separate_parts() {
        let lines = [
            r#"data: {"choices":[{"index":0,"delta":{"content":"Some"},"finish_reason":null}]}"#,
            r#"data: {"choices":[{"index":0,"delta":{"refusal":"No."},"finish_reason":null}]}"#,
            r#"data: {"choices":[{"index":0,"delta":{"content":" more"},"finish_reason":"stop"}]}"#,
            "data: [DONE]",
        ];
        let (_, events) = run(json!({}), &lines);
        let deltas: Vec<(String, u64)> = events
            .iter()
            .filter(|e| {
                e["type"]
                    .as_str()
                    .is_some_and(|t| t.ends_with(".delta") && !t.contains("reasoning"))
            })
            .map(|e| {
                (
                    e["type"].as_str().unwrap().to_string(),
                    e["content_index"].as_u64().unwrap(),
                )
            })
            .collect();
        assert_eq!(
            deltas,
            [
                ("response.output_text.delta".to_string(), 0),
                ("response.refusal.delta".to_string(), 1),
                ("response.output_text.delta".to_string(), 2),
            ]
        );
        let content = &events.last().unwrap()["response"]["output"][0]["content"];
        assert_eq!(content[0]["text"], "Some");
        assert_eq!(content[1]["refusal"], "No.");
        assert_eq!(content[2]["text"], " more");
    }

    /// A refusal streams as a `refusal` part with its own events, and the
    /// request's `metadata` and `user` come back on the response object.
    #[test]
    fn a_refusal_is_a_refusal_part() {
        let lines = [
            r#"data: {"choices":[{"index":0,"delta":{"refusal":"I can"},"finish_reason":null}]}"#,
            r#"data: {"choices":[{"index":0,"delta":{"refusal":"not."},"finish_reason":"stop"}]}"#,
            "data: [DONE]",
        ];
        let (_, events) = run(json!({ "metadata": { "k": "v" }, "user": "u1" }), &lines);
        let kinds: Vec<&str> = events.iter().map(|e| e["type"].as_str().unwrap()).collect();
        assert!(kinds.contains(&"response.refusal.delta"), "{kinds:?}");
        assert!(kinds.contains(&"response.refusal.done"), "{kinds:?}");
        assert!(!kinds.contains(&"response.output_text.delta"), "{kinds:?}");
        let last = events.last().unwrap();
        assert_eq!(
            last["response"]["output"][0]["content"][0],
            json!({ "type": "refusal", "refusal": "I cannot." })
        );
        assert_eq!(last["response"]["metadata"], json!({ "k": "v" }));
        assert_eq!(last["response"]["user"], "u1");
        assert_eq!(last["response"]["store"], false);
    }

    /// Ollama reports a truncated reply as `completed` with the text it
    /// got, not as `incomplete`; Codex shows the former and errors on
    /// the latter.
    #[test]
    fn a_length_finish_is_still_a_completed_response() {
        let lines = [
            r#"data: {"choices":[{"index":0,"delta":{"content":"partial"},"finish_reason":null}]}"#,
            r#"data: {"choices":[{"index":0,"delta":{},"finish_reason":"length"}]}"#,
            "data: [DONE]",
        ];
        let (c, events) = run(json!({}), &lines);
        let last = events.last().unwrap();
        assert_eq!(last["type"], "response.completed");
        assert_eq!(last["response"]["status"], "completed");
        assert!(last["response"]["incomplete_details"].is_null());
        assert_eq!(
            last["response"]["output"][0]["content"][0]["text"],
            "partial"
        );
        assert!(!c.failed());
    }

    /// Not every provider sends `[DONE]`; the end of the stream closes
    /// the response the same way, and only once.
    #[test]
    fn a_stream_without_done_is_completed_at_its_end_exactly_once() {
        let lines = [
            r#"data: {"choices":[{"index":0,"delta":{"content":"OK"},"finish_reason":null}]}"#,
            r#"data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#,
        ];
        let mut c = converter(json!({}));
        let mut sse = String::new();
        for line in lines {
            sse.push_str(&c.line(line));
        }
        sse.push_str(&c.finish());
        assert_eq!(c.finish(), "", "a second finish emits nothing");
        assert_eq!(c.line("data: [DONE]"), "", "nor does a late [DONE]");
        let events = events(&sse);
        assert_eq!(kinds(&events).last(), Some(&"response.completed"));
        assert_eq!(
            events
                .iter()
                .filter(|e| e["type"] == "response.completed")
                .count(),
            1
        );
    }

    /// A stream that ends without `[DONE]` or a `finish_reason` is a
    /// dropped connection, whether it produced nothing or half a reply;
    /// Codex must see a failure, not a truncated success.
    #[test]
    fn a_stream_cut_off_before_finishing_fails_the_response() {
        for lines in [
            &[][..],
            &[
                r#"data: {"choices":[{"index":0,"delta":{"content":"partial"},"finish_reason":null}]}"#,
            ][..],
        ] {
            let (c, events) = run(json!({}), lines);
            assert!(c.failed(), "{lines:?}");
            let failed = events.last().unwrap();
            assert_eq!(failed["type"], "response.failed");
            assert_eq!(failed["response"]["status"], "failed");
            assert_eq!(failed["response"]["error"]["code"], "server_error");
            assert!(failed["response"]["error"]["message"]
                .as_str()
                .unwrap()
                .contains("ended"));
            assert_eq!(
                events
                    .iter()
                    .filter(|e| e["type"] == "response.completed")
                    .count(),
                0
            );
        }
    }

    /// Some providers report an error in-band, as a `data:` line with an
    /// `error` object and no `choices`, after a 200. That is
    /// `response.failed`, with the provider's own message.
    #[test]
    fn an_in_band_error_fails_the_response_with_the_providers_message() {
        let lines = [
            r#"data: {"error":{"message":"Rate limit exceeded. Please try again later.","type":"rate_limit_error"}}"#,
            "data: [DONE]",
        ];
        let (c, events) = run(json!({}), &lines);
        assert!(c.failed());
        let failed = events
            .iter()
            .find(|e| e["type"] == "response.failed")
            .unwrap();
        assert_eq!(
            failed["response"]["error"]["message"],
            "Rate limit exceeded. Please try again later."
        );
        assert_eq!(
            events
                .iter()
                .filter(|e| e["type"] == "response.completed")
                .count(),
            0
        );
    }

    /// Non-`data:` lines, blanks, comments, `event:` names some servers
    /// add, and unparseable payloads produce nothing rather than noise
    /// (beyond the opening pair the first `data:` line triggers).
    #[test]
    fn noise_lines_are_ignored() {
        let mut c = converter(json!({}));
        for line in ["", ": ping", "event: message", "id: 7"] {
            assert_eq!(c.line(line), "", "{line:?}");
        }
        let opening = c.line("data: not json");
        assert_eq!(
            kinds(&events(&opening)),
            ["response.created", "response.in_progress"]
        );
        assert_eq!(c.line("data: still not json"), "");
    }

    /// `stream: false` callers get the one object `response.completed`
    /// would have carried.
    #[test]
    fn fold_yields_the_completed_response_object() {
        let response = converter(text_request()).fold(TEXT_STREAM);
        assert_eq!(response["object"], "response");
        assert_eq!(response["status"], "completed");
        assert_eq!(response["output"][0]["content"][0]["text"], "OK");
        assert_eq!(response["usage"]["total_tokens"], 14);
        assert_eq!(response["instructions"], "Be terse.");
        assert!(response["completed_at"].is_number());
        assert!(response["error"].is_null());
    }

    /// What the upstream's total has beyond the two is thinking only where
    /// the provider is known to count it there, but stays in the total.
    #[test]
    fn usage_totals_are_the_sum_and_what_the_upstream_has_beyond_it() {
        let usage = json!({ "prompt_tokens": 7, "completion_tokens": 5, "total_tokens": 99 });
        for (thinking_apart, output, reasoning) in [(false, 5, 0), (true, 92, 87)] {
            let usage = usage_of(&usage, thinking_apart);
            assert_eq!(usage["output_tokens"], output);
            assert_eq!(
                usage["output_tokens_details"]["reasoning_tokens"],
                reasoning
            );
            assert_eq!(usage["total_tokens"], 99);
        }
        let usage = json!({ "prompt_tokens": 7, "completion_tokens": 5, "total_tokens": 0 });
        let usage = usage_of(&usage, false);
        assert_eq!(usage["total_tokens"], 12);
        assert_eq!(usage["input_tokens_details"]["cached_tokens"], 0);
    }

    /// A standalone `muse_write_file` and `write_file` in namespace `muse`
    /// would both be `muse_write_file`; the member gets `_2`, and each
    /// call, replay and forced choice keeps to its own tool.
    #[test]
    fn a_member_named_like_a_standalone_function_gets_its_own_name() {
        let req = json!({
            "model": "m",
            "tools": [
                { "type": "namespace", "name": "muse", "tools": [
                    { "type": "function", "name": "write_file" }
                ]},
                { "type": "function", "name": "muse_write_file" }
            ],
            "tool_choice": { "type": "function", "name": "write_file", "namespace": "muse" },
            "input": [
                { "role": "user", "content": "go" },
                { "type": "function_call", "call_id": "c1", "name": "muse_write_file", "arguments": "{}" },
                { "type": "function_call_output", "call_id": "c1", "output": "ok" },
                { "type": "function_call", "call_id": "c2", "name": "write_file", "namespace": "muse", "arguments": "{}" },
                { "type": "function_call_output", "call_id": "c2", "output": "ok" }
            ]
        });
        let chat = from_responses_request(&req).unwrap();
        let offered: Vec<&str> = chat["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["function"]["name"].as_str().unwrap())
            .collect();
        assert_eq!(offered, ["muse_write_file_2", "muse_write_file"]);
        assert_eq!(chat["tool_choice"]["function"]["name"], "muse_write_file_2");
        let replayed: Vec<&str> = chat["messages"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|m| m["tool_calls"].as_array())
            .flatten()
            .map(|c| c["function"]["name"].as_str().unwrap())
            .collect();
        assert_eq!(replayed, ["muse_write_file", "muse_write_file_2"]);

        let names = ToolNames::new(req["tools"].as_array().unwrap());
        assert_eq!(
            names.client_name("muse_write_file"),
            (String::new(), "muse_write_file".into())
        );
        assert_eq!(
            names.client_name("muse_write_file_2"),
            ("muse".into(), "write_file".into())
        );
        assert_eq!(
            names.client_name("muse.write_file"),
            ("muse".into(), "write_file".into())
        );
    }

    /// Only the allowed functions are offered, and the mode becomes the
    /// chat completions `tool_choice`.
    #[test]
    fn allowed_tools_offers_only_the_functions_it_allows() {
        let tools = json!([
            { "type": "function", "name": "read_file" },
            { "type": "function", "name": "delete_file" },
            { "type": "namespace", "name": "muse", "tools": [{ "type": "function", "name": "bash" }] },
            { "type": "web_search" }
        ]);
        let translate = |choice: Value| {
            from_responses_request(&json!({
                "model": "m", "input": "x", "tools": tools, "tool_choice": choice
            }))
        };
        let offered = |chat: &Value| -> Vec<String> {
            chat["tools"]
                .as_array()
                .into_iter()
                .flatten()
                .map(|t| t["function"]["name"].as_str().unwrap().to_string())
                .collect()
        };

        let chat = translate(
            json!({ "type": "allowed_tools", "mode": "required", "tools": [
                { "type": "function", "name": "read_file" },
                { "type": "function", "name": "bash", "namespace": "muse" }
            ]}),
        )
        .unwrap();
        assert_eq!(offered(&chat), ["read_file", "muse_bash"]);
        assert_eq!(chat["tool_choice"], "required");

        let chat = translate(json!({ "type": "allowed_tools", "mode": "auto", "tools": [
            { "type": "function", "name": "read_file" }
        ]}))
        .unwrap();
        assert_eq!(offered(&chat), ["read_file"]);
        assert_eq!(chat["tool_choice"], "auto");

        // Allowing only a hosted tool leaves no tools and no choice.
        let chat = translate(json!({ "type": "allowed_tools", "mode": "auto", "tools": [
            { "type": "web_search" }
        ]}))
        .unwrap();
        assert!(chat.get("tools").is_none(), "{chat}");
        assert!(chat.get("tool_choice").is_none(), "{chat}");

        for refused in [
            json!({ "type": "allowed_tools", "mode": "required", "tools": [{ "type": "web_search" }] }),
            json!({ "type": "allowed_tools", "mode": "none", "tools": [] }),
        ] {
            assert!(translate(refused.clone()).is_err(), "{refused}");
        }
    }

    /// A clash on a name at the limit still gives a name within it.
    #[test]
    fn a_suffixed_name_stays_within_the_limit() {
        let member = "f".repeat(MAX_FUNCTION_NAME_CHARS - 3);
        let qualified = format!("ns_{member}");
        let names = ToolNames::new(&[
            json!({ "type": "function", "name": qualified }),
            json!({ "type": "namespace", "name": "ns", "tools": [{ "type": "function", "name": member }] }),
        ]);
        let wire = names.wire_name("ns", &member);
        assert_eq!(wire.chars().count(), MAX_FUNCTION_NAME_CHARS);
        assert!(wire.ends_with("_2"), "{wire}");
        assert_ne!(wire, qualified);
        assert_eq!(names.client_name(&wire), ("ns".into(), member));
    }

    /// A namespace and member that join past the limit still give a name
    /// within it, even when nothing clashes.
    #[test]
    fn a_long_qualified_name_is_cut_to_the_limit() {
        let (namespace, member) = ("n".repeat(64), "m".repeat(64));
        let names = ToolNames::new(&[json!({
            "type": "namespace", "name": namespace,
            "tools": [{ "type": "function", "name": member }]
        })]);
        let wire = names.wire_name(&namespace, &member);
        assert_eq!(wire.chars().count(), MAX_FUNCTION_NAME_CHARS);
        assert_eq!(names.client_name(&wire), (namespace, member));
    }

    #[test]
    fn qualify_namespace_tool_name_ported_cases() {
        assert_eq!(qualify_namespace_tool_name("", "f"), "f");
        assert_eq!(qualify_namespace_tool_name("ns", ""), "");
        assert_eq!(qualify_namespace_tool_name("ns", "f"), "ns_f");
        assert_eq!(qualify_namespace_tool_name("ns", "ns.f"), "ns_f");
        assert_eq!(qualify_namespace_tool_name("ns", "ns_f"), "ns_f");
        assert_eq!(qualify_namespace_tool_name("ns", "_f"), "ns_f");
    }
}
