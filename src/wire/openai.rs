//! The OpenAI chat-completions dialect: normalizations a strict chat template
//! needs on the way to a local engine, and the quirks of a provider.

use serde_json::Value;

use super::anthropic::sampling_compat;
use super::messages::content_text;
use super::types::{OAIChatRequest, OAIMessage};
use crate::providers::Wire;
use crate::reasoning::{apply_to_chat, Facts, Target};

/// The OpenAI chat-completions route, appended to a provider's base URL.
pub const CHAT_COMPLETIONS_ROUTE: &str = "/v1/chat/completions";

/// Merges `system` and `developer` messages before the first `assistant` turn
/// into one leading `system` message, joined by a blank line, since strict
/// chat templates refuse one anywhere but index 0. Any `system` or `developer`
/// message after the first `assistant` turn stays in place as a `"user"` turn
/// (dropping empty ones) so late reminders do not invalidate the prompt prefix
/// cache. Late reminders are kept out of assistant-tool-call -> tool-reply
/// sequences and folded into an adjacent plain `user` turn when one is present
/// so strict alternating-role templates and endpoints do not receive
/// consecutive `user` turns. Callers pass local targets only; a provider gets
/// the array as written.
pub fn consolidate_chat_system_messages(req: &mut serde_json::Value) {
    fn role(message: &serde_json::Value) -> &str {
        message.get("role").and_then(|v| v.as_str()).unwrap_or("")
    }
    fn leads(message: &serde_json::Value) -> bool {
        matches!(role(message), "system" | "developer")
    }
    fn is_plain_user(message: &serde_json::Value) -> bool {
        message.as_object().is_some_and(|m| {
            m.get("role").and_then(|v| v.as_str()) == Some("user")
                && m.keys().all(|k| k == "role" || k == "content")
        })
    }
    fn has_content(message: &serde_json::Value) -> bool {
        let mut check = MergedInstructions::default();
        check.push(message.get("content").unwrap_or(&serde_json::Value::Null));
        check.finish().is_some()
    }
    fn flush_pending(messages: &mut Vec<serde_json::Value>, pending: &mut Vec<serde_json::Value>) {
        if pending.is_empty() {
            return;
        }
        if messages.last().is_some_and(is_plain_user) {
            let mut merged = MergedInstructions::default();
            if let Some(existing) = messages.last().and_then(|m| m.get("content")) {
                merged.push(existing);
            }
            for content in pending.drain(..) {
                merged.push(&content);
            }
            if let (Some(content), Some(obj)) = (
                merged.finish(),
                messages
                    .last_mut()
                    .and_then(serde_json::Value::as_object_mut),
            ) {
                obj.insert("content".to_string(), content);
            }
            return;
        }
        let mut merged = MergedInstructions::default();
        for content in pending.drain(..) {
            merged.push(&content);
        }
        if let Some(content) = merged.finish() {
            messages.push(serde_json::json!({ "role": "user", "content": content }));
        }
    }

    let Some(messages) = req.get_mut("messages").and_then(|v| v.as_array_mut()) else {
        return;
    };
    let first_assistant = messages
        .iter()
        .position(|m| role(m) == "assistant")
        .unwrap_or(messages.len());
    let prefix_conforming = messages[..first_assistant]
        .iter()
        .enumerate()
        .all(|(i, m)| !leads(m) || i == 0)
        && messages.first().map(role) != Some("developer");
    let suffix_conforming = messages[first_assistant..].iter().all(|m| !leads(m));
    if prefix_conforming && suffix_conforming {
        return;
    }

    let tail = messages.split_off(first_assistant);
    if !prefix_conforming {
        let mut merged = MergedInstructions::default();
        messages.retain(|message| {
            if !leads(message) {
                return true;
            }
            merged.push(message.get("content").unwrap_or(&serde_json::Value::Null));
            false
        });
        if let Some(content) = merged.finish() {
            messages.insert(
                0,
                serde_json::json!({ "role": "system", "content": content }),
            );
        }
    }

    let mut pending: Vec<serde_json::Value> = Vec::new();
    for mut message in tail {
        if leads(&message) {
            if has_content(&message) {
                pending.push(
                    message
                        .get("content")
                        .cloned()
                        .unwrap_or(serde_json::Value::Null),
                );
            }
            continue;
        }
        if role(&message) == "tool" {
            // Keep tool replies contiguous with their assistant tool call.
            messages.push(message);
            continue;
        }
        if !pending.is_empty() && is_plain_user(&message) {
            let mut merged = MergedInstructions::default();
            for content in pending.drain(..) {
                merged.push(&content);
            }
            merged.push(message.get("content").unwrap_or(&serde_json::Value::Null));
            if let (Some(content), Some(obj)) = (merged.finish(), message.as_object_mut()) {
                obj.insert("content".to_string(), content);
            }
            messages.push(message);
            continue;
        }
        flush_pending(messages, &mut pending);
        messages.push(message);
    }
    flush_pending(messages, &mut pending);
}

/// Merges each run of adjacent `user` messages, and of `assistant` ones, into
/// one, as Ollama's `template.collate` does. A message with anything beside
/// `role` and `content` is left alone. Returns whether anything merged.
pub fn merge_adjacent_roles(req: &mut serde_json::Value) -> bool {
    fn mergeable_role(message: &serde_json::Value) -> Option<&str> {
        let message = message.as_object()?;
        let role = message.get("role")?.as_str()?;
        (matches!(role, "user" | "assistant")
            && message.keys().all(|key| key == "role" || key == "content"))
        .then_some(role)
    }

    let Some(messages) = req.get_mut("messages").and_then(|v| v.as_array_mut()) else {
        return false;
    };
    let mut merged_any = false;
    let mut merged = Vec::with_capacity(messages.len());
    let mut pending = std::mem::take(messages).into_iter().peekable();
    while let Some(first) = pending.next() {
        let Some(role) = mergeable_role(&first).map(str::to_owned) else {
            merged.push(first);
            continue;
        };
        let mut run = vec![first];
        while let Some(next) = pending.next_if(|m| mergeable_role(m) == Some(role.as_str())) {
            run.push(next);
        }
        if run.len() == 1 {
            merged.extend(run);
            continue;
        }
        merged_any = true;
        let mut content = MergedInstructions::default();
        for message in &run {
            content.push(message.get("content").unwrap_or(&serde_json::Value::Null));
        }
        merged.push(serde_json::json!({
            "role": role,
            "content": content.finish().unwrap_or_else(|| serde_json::json!("")),
        }));
    }
    *messages = merged;
    merged_any
}

/// Merged message content: one entry per message (its text parts joined by a
/// newline), entries joined by a blank line. A non-text block closes the run
/// and is kept, making the result a block array.
#[derive(Default)]
struct MergedInstructions {
    blocks: Vec<serde_json::Value>,
    text: Vec<String>,
}

impl MergedInstructions {
    fn push(&mut self, content: &serde_json::Value) {
        match content {
            serde_json::Value::Array(parts) => {
                // One entry per message, so parts and messages join differently.
                let mut run: Vec<&str> = Vec::new();
                for part in parts {
                    if part.get("type").and_then(|v| v.as_str()) == Some("text") {
                        // An empty part would add a stray newline.
                        let text = part.get("text").and_then(|v| v.as_str()).unwrap_or("");
                        if !text.is_empty() {
                            run.push(text);
                        }
                    } else {
                        // A non-text block ends the run it interrupts.
                        self.push_run(&mut run);
                        self.flush_text();
                        self.blocks.push(part.clone());
                    }
                }
                self.push_run(&mut run);
            }
            other => self.push_text(&content_text(other)),
        }
    }

    /// Takes `run`'s text parts as one instruction.
    fn push_run(&mut self, run: &mut Vec<&str>) {
        if run.is_empty() {
            return;
        }
        self.push_text(&std::mem::take(run).join("\n"));
    }

    fn push_text(&mut self, text: &str) {
        if !text.is_empty() {
            self.text.push(text.to_string());
        }
    }

    fn flush_text(&mut self) {
        if !self.text.is_empty() {
            let text = std::mem::take(&mut self.text).join("\n\n");
            self.blocks
                .push(serde_json::json!({"type": "text", "text": text}));
        }
    }

    /// A plain string when the instructions are text alone.
    fn finish(mut self) -> Option<serde_json::Value> {
        self.flush_text();
        match self.blocks.len() {
            0 => None,
            1 if self.blocks[0].get("type").and_then(|v| v.as_str()) == Some("text") => {
                self.blocks[0].get("text").cloned()
            }
            _ => Some(serde_json::Value::Array(self.blocks)),
        }
    }
}

/// llama-server's own request fields, which a strict provider (OpenAI, Mistral,
/// Groq) rejects the whole request over.
pub const LLAMA_FIELDS: &[&str] = &[
    "repeat_penalty",
    "chat_template_kwargs",
    "top_k",
    "min_p",
    "typical_p",
    "n_probs",
    "cache_prompt",
    "samplers",
    "id_slot",
    "n_keep",
    "n_indent",
    "dynatemp_range",
    "dynatemp_exponent",
    "mirostat",
    "mirostat_tau",
    "mirostat_eta",
    "dry_multiplier",
    "dry_base",
    "dry_allowed_length",
    "dry_penalty_last_n",
    "dry_sequence_breakers",
    "xtc_probability",
    "xtc_threshold",
    "top_n_sigma",
    "penalty_last_n",
    "repeat_last_n",
    "n_predict",
    "grammar",
    "grammar_lazy",
    "grammar_triggers",
    "preserved_tokens",
    "json_schema",
    "reasoning_format",
    "reasoning_budget",
    "thinking_forced_open",
    "return_progress",
    "return_tokens",
    "timings_per_token",
    "post_sampling_probs",
    "response_fields",
    "min_keep",
    "t_max_predict_ms",
    "t_max_prompt_ms",
    "ignore_eos",
    "lora",
];

/// Removes [`LLAMA_FIELDS`] from a request bound for a provider.
pub fn strip_llama_fields(req: &mut serde_json::Value) {
    if let Some(o) = req.as_object_mut() {
        for field in LLAMA_FIELDS {
            o.shift_remove(*field);
        }
    }
}

/// The output tokens a `usage` object bills, and the thinking among them.
///
/// Google and xAI leave thinking out of the output count, so it shows only in
/// the total (xAI also itemises it); everyone else counts it in, and their
/// total is input plus output. Itemised thinking is added only when the total
/// has room for all of it, so it is never counted twice.
pub(crate) fn billed_output(
    input: u64,
    output: u64,
    reasoning: Option<u64>,
    total: u64,
) -> (u64, Option<u64>) {
    let unexplained = total.saturating_sub(input).saturating_sub(output);
    let outside = match reasoning {
        Some(reasoning) if reasoning > unexplained => 0,
        Some(reasoning) => reasoning,
        None => unexplained,
    };
    (
        output.saturating_add(outside),
        reasoning.or((outside > 0).then_some(outside)),
    )
}

/// [`billed_output`] of a chat completion's `usage`.
pub(super) fn chat_output(usage: &Value) -> (u64, u64) {
    let n = |ptr: &str| usage.pointer(ptr).and_then(Value::as_u64);
    let (output, reasoning) = billed_output(
        n("/prompt_tokens").unwrap_or(0),
        n("/completion_tokens").unwrap_or(0),
        n("/completion_tokens_details/reasoning_tokens"),
        n("/total_tokens").unwrap_or(0),
    );
    (output, reasoning.unwrap_or(0))
}

/// The field a provider takes the output limit in: `max_completion_tokens` for
/// OpenAI, whose reasoning models refuse `max_tokens`; `max_tokens` elsewhere.
pub fn output_limit_field(provider: &str) -> &'static str {
    if provider == "openai" {
        "max_completion_tokens"
    } else {
        "max_tokens"
    }
}

/// What [`ask_for_json`] adds to the prompt.
const JSON_INSTRUCTION: &str = "Respond in JSON.";

/// Asks for JSON in the prompt of a JSON-mode request that never mentions it:
/// OpenAI refuses `json_object` otherwise, and the Anthropic wire has no such
/// mode. For a provider only; a local engine constrains the output itself.
///
/// The instruction joins the first system message, since some models take only
/// one, or becomes a leading one.
pub(crate) fn ask_for_json(req: &mut OAIChatRequest) {
    let json_mode = req
        .response_format
        .as_ref()
        .is_some_and(|format| format["type"] == "json_object");
    let mentioned = |m: &OAIMessage| {
        content_text(&m.content)
            .to_ascii_lowercase()
            .contains("json")
    };
    if !json_mode || req.messages.iter().any(mentioned) {
        return;
    }
    let system = req
        .messages
        .iter_mut()
        .find(|m| matches!(m.role.as_str(), "system" | "developer"));
    match system.map(|m| &mut m.content) {
        Some(Value::Array(parts)) => {
            parts.push(serde_json::json!({ "type": "text", "text": JSON_INSTRUCTION }));
        }
        Some(Value::String(text)) if !text.is_empty() => {
            text.push_str("\n\n");
            text.push_str(JSON_INSTRUCTION);
        }
        Some(empty) => *empty = JSON_INSTRUCTION.into(),
        None => req
            .messages
            .insert(0, OAIMessage::text("system", JSON_INSTRUCTION)),
    }
}

/// The provider a chat completion is bound for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Upstream<'a> {
    /// The provider's id (`openai`, `groq`, ...).
    pub provider: &'a str,
    /// The model id it is asked for.
    pub model: &'a str,
    /// What it speaks.
    pub wire: Wire,
    /// Whether it refuses `stream_options` (Cohere does).
    pub refuses_stream_options: bool,
}

/// Makes a chat completion acceptable to the provider it is bound for: the
/// thinking request is mapped ([`crate::reasoning::apply_to_chat`]),
/// llama-server's fields and an unwanted `stream_options` are removed,
/// `safety_identifier` goes only to OpenAI, and OpenAI's reasoning models get
/// `max_completion_tokens` and lose sampling overrides, as do newer Claude
/// models ([`sampling_compat`]).
pub fn provider_compat(req: &mut Value, upstream: &Upstream<'_>, facts: &Facts) {
    if !req.is_object() {
        return;
    }
    apply_to_chat(
        req,
        &Target::hosted(upstream.provider, upstream.model, upstream.wire),
        facts,
    );
    strip_llama_fields(req);
    let Some(o) = req.as_object_mut() else {
        return;
    };
    if upstream.refuses_stream_options {
        o.shift_remove("stream_options");
    }
    // Only OpenAI documents it; others reject an unknown field.
    if upstream.provider != "openai" {
        o.shift_remove("safety_identifier");
    }
    if upstream.wire == Wire::Anthropic {
        sampling_compat(upstream.model, o);
    }
    if upstream.provider != "openai" || !facts.reasons.unwrap_or(false) {
        return;
    }
    if let Some(max) = o.shift_remove("max_tokens") {
        o.entry(output_limit_field(upstream.provider))
            .or_insert(max);
    }
    if o.get("temperature").and_then(|t| t.as_f64()) != Some(1.0) {
        o.shift_remove("temperature");
    }
    for field in [
        "top_p",
        "presence_penalty",
        "frequency_penalty",
        "logprobs",
        "top_logprobs",
    ] {
        o.shift_remove(field);
    }
    if upstream.model.contains("gpt-5") || upstream.model.contains("gpt-6") {
        for field in ["stop", "logit_bias", "modalities", "prediction", "audio"] {
            o.shift_remove(field);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thinking_is_counted_once_wherever_it_is_reported() {
        for (input, output, reasoning, total, want) in [
            // Inside the output: OpenAI, DeepSeek, Groq, Kimi.
            (1_000, 5_000, Some(4_500), 6_000, (5_000, Some(4_500))),
            // Beside it: Google by the total alone, Vertex and xAI itemised.
            (11, 4, None, 33, (22, Some(18))),
            (1_000, 43, Some(431), 1_474, (474, Some(431))),
            (32, 9, Some(94), 135, (103, Some(94))),
            // A total with room for a part of the itemised thinking has
            // something else in it.
            (100, 50, Some(40), 170, (50, Some(40))),
            (100, 50, Some(0), 170, (50, Some(0))),
            // No total, or one below its parts.
            (100, 50, Some(40), 0, (50, Some(40))),
            (100, 50, None, 90, (50, None)),
            (100, 50, None, 150, (50, None)),
            (0, 1, None, u64::MAX, (u64::MAX, Some(u64::MAX - 1))),
        ] {
            assert_eq!(
                billed_output(input, output, reasoning, total),
                want,
                "{input}/{output}/{reasoning:?}/{total}"
            );
        }
    }

    #[test]
    fn only_openai_takes_max_completion_tokens() {
        assert_eq!(output_limit_field("openai"), "max_completion_tokens");
        for provider in ["groq", "openai-compatible", "anthropic", ""] {
            assert_eq!(output_limit_field(provider), "max_tokens", "{provider}");
        }
    }

    /// The messages of a request in `format`, after [`ask_for_json`].
    fn asked_for_json(format: Value, messages: &[(&str, Value)]) -> Value {
        let mut req = OAIChatRequest {
            messages: messages
                .iter()
                .map(|(role, content)| OAIMessage {
                    content: content.clone(),
                    ..OAIMessage::text(*role, "")
                })
                .collect(),
            response_format: (!format.is_null()).then_some(format),
            ..Default::default()
        };
        ask_for_json(&mut req);
        serde_json::to_value(req.messages).unwrap()
    }

    #[test]
    fn json_mode_is_asked_for_in_the_one_system_message() {
        use serde_json::json;
        let user = ("user", json!("List three colors"));
        let asked =
            |messages: &[(&str, Value)]| asked_for_json(json!({ "type": "json_object" }), messages);
        assert_eq!(
            asked(std::slice::from_ref(&user)),
            json!([
                { "role": "system", "content": "Respond in JSON." },
                { "role": "user", "content": "List three colors" }
            ])
        );
        let image = json!({ "type": "image_url", "image_url": { "url": "data:," } });
        for (role, content, want) in [
            (
                "system",
                json!("Be terse."),
                json!("Be terse.\n\nRespond in JSON."),
            ),
            (
                "developer",
                json!("Be terse."),
                json!("Be terse.\n\nRespond in JSON."),
            ),
            ("system", json!(""), json!("Respond in JSON.")),
            (
                "system",
                json!([image]),
                json!([image, { "type": "text", "text": "Respond in JSON." }]),
            ),
        ] {
            // Wherever it is, it stays the only one.
            for at in [0, 1] {
                let mut messages = vec![user.clone()];
                messages.insert(at, (role, content.clone()));
                let got = asked(&messages);
                assert_eq!(got.as_array().unwrap().len(), 2, "{got}");
                assert_eq!(got[at], json!({ "role": role, "content": want }));
            }
        }
    }

    #[test]
    fn json_mode_is_asked_for_only_when_no_text_mentions_it() {
        use serde_json::json;
        let object = json!({ "type": "json_object" });
        // Base64 can spell the word; only text counts as a mention.
        let image = json!({
            "type": "image_url",
            "image_url": { "url": "data:image/png;base64,JSON" }
        });
        for (format, messages, added) in [
            (object.clone(), vec![("user", json!("hi"))], true),
            (object.clone(), vec![("user", json!([image]))], true),
            (object.clone(), vec![("user", json!("as json"))], false),
            (object.clone(), vec![("user", json!("as Json"))], false),
            (
                object.clone(),
                vec![("system", json!("Use JSON.")), ("user", json!("hi"))],
                false,
            ),
            (
                object,
                vec![("user", json!([image, { "type": "text", "text": "JSON?" }]))],
                false,
            ),
            (
                json!({ "type": "json_schema", "json_schema": {} }),
                vec![("user", json!("hi"))],
                false,
            ),
            (Value::Null, vec![("user", json!("hi"))], false),
        ] {
            let before = asked_for_json(Value::Null, &messages);
            let after = asked_for_json(format.clone(), &messages);
            assert_eq!(after != before, added, "{format} {messages:?}");
        }
    }

    /// `safety_identifier` is OpenAI's own field on chat completions; any
    /// other provider rejects a field it does not know.
    #[test]
    fn a_safety_identifier_goes_only_to_openai() {
        for (provider, kept) in [("openai", true), ("groq", false), ("acme", false)] {
            let mut req = serde_json::json!({
                "model": "m", "safety_identifier": "user-1",
                "messages": [{ "role": "user", "content": "hi" }],
            });
            let upstream = Upstream {
                provider,
                model: "m",
                wire: Wire::OpenAi,
                refuses_stream_options: false,
            };
            provider_compat(&mut req, &upstream, &Facts::default());
            assert_eq!(req.get("safety_identifier").is_some(), kept, "{provider}");
        }
    }

    #[test]
    fn dropped_fields_leave_the_others_in_order() {
        let mut req = serde_json::from_str(
            r#"{"top_p":1,"safety_identifier":"u","model":"o3","temperature":0.5,"stream_options":{},"messages":[],"tools":[],"seed":1}"#,
        )
        .unwrap();
        let upstream = Upstream {
            provider: "openai",
            model: "o3",
            wire: Wire::OpenAi,
            refuses_stream_options: true,
        };
        let facts = Facts {
            reasons: Some(true),
            ..Default::default()
        };
        provider_compat(&mut req, &upstream, &facts);
        assert_eq!(
            req.to_string(),
            r#"{"safety_identifier":"u","model":"o3","messages":[],"tools":[],"seed":1}"#
        );
    }

    /// An agent runner sends one `system` message per toolset, which a
    /// strict template refuses past the first.
    #[test]
    fn consolidate_chat_system_messages_merges_them_into_one_leading_message() {
        let mut req = serde_json::json!({
            "model": "docker.io/ai/qwen3.5:0.8b",
            "messages": [
                {"role": "system", "content": "you are a helpful assistant"},
                {"role": "user", "content": "hi"},
                {"role": "system", "content": "## Shell Tools"},
                {"role": "developer", "content": [{"type": "text", "text": "## Filesystem Tools"}]}
            ]
        });

        consolidate_chat_system_messages(&mut req);

        assert_eq!(
            req["messages"],
            serde_json::json!([
                {"role": "system", "content":
                    "you are a helpful assistant\n\n## Shell Tools\n\n## Filesystem Tools"},
                {"role": "user", "content": "hi"}
            ])
        );
    }

    /// The common shape, and the one every ordinary request pays for:
    /// already-leading system message, returned byte for byte.
    #[test]
    fn consolidate_chat_system_messages_leaves_a_single_leading_one_alone() {
        let mut req = serde_json::json!({
            "messages": [
                {"role": "system", "content": "you are a helpful assistant"},
                {"role": "user", "content": "hi"}
            ]
        });
        let before = req.clone();
        consolidate_chat_system_messages(&mut req);
        assert_eq!(req, before);
    }

    /// Rebuilding a conforming request would flatten its content to text
    /// and drop every block that isn't.
    #[test]
    fn consolidate_chat_system_messages_keeps_block_content_when_conforming() {
        let mut req = serde_json::json!({
            "messages": [
                {"role": "system", "content": [
                    {"type": "text", "text": "be terse"},
                    {"type": "input_image", "image_url": "data:image/png;base64,AAAA"}
                ]},
                {"role": "user", "content": "hi"}
            ]
        });
        let before = req.clone();
        consolidate_chat_system_messages(&mut req);
        assert_eq!(req, before);
    }

    /// Folding content to text drops every block that isn't text, which
    /// forwards a truncated prompt with no error.
    #[test]
    fn consolidate_chat_system_messages_keeps_non_text_blocks_while_merging() {
        let mut req = serde_json::json!({
            "messages": [
                {"role": "system", "content": [
                    {"type": "text", "text": "be terse"},
                    {"type": "input_image", "image_url": "data:image/png;base64,AAAA"}
                ]},
                {"role": "user", "content": "hi"},
                {"role": "developer", "content": "and cite sources"}
            ]
        });

        consolidate_chat_system_messages(&mut req);

        assert_eq!(
            req["messages"],
            serde_json::json!([
                {"role": "system", "content": [
                    {"type": "text", "text": "be terse"},
                    {"type": "input_image", "image_url": "data:image/png;base64,AAAA"},
                    {"type": "text", "text": "and cite sources"}
                ]},
                {"role": "user", "content": "hi"}
            ])
        );
    }

    /// The blank line separates messages, so one message's own parts must
    /// not use it too, two parts would read as two instructions.
    #[test]
    fn consolidate_chat_system_messages_keep_a_messages_own_parts_off_the_blank_line() {
        let mut req = serde_json::json!({
            "messages": [
                {"role": "system", "content": [
                    {"type": "text", "text": "part one"},
                    {"type": "text", "text": "part two"}
                ]},
                {"role": "user", "content": "hi"},
                // Without this the request conforms and is returned as written.
                {"role": "developer", "content": "developer instruction"}
            ]
        });

        consolidate_chat_system_messages(&mut req);

        assert_eq!(
            req["messages"][0]["content"],
            "part one\npart two\n\ndeveloper instruction"
        );
    }

    /// A non-text block ends the run it interrupts: parts before it stay one
    /// instruction, parts after it start another. The image is the object
    /// shape an OpenAI client sends, asserted back whole, `push` clones a
    /// non-text block rather than reading it, so its shape does not matter.
    #[test]
    fn consolidate_chat_system_messages_let_a_non_text_block_end_the_run() {
        let image = serde_json::json!({
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64,AAAA", "detail": "high"}
        });
        let mut req = serde_json::json!({
            "messages": [
                {"role": "system", "content": [
                    {"type": "text", "text": "before one"},
                    {"type": "text", "text": "before two"},
                    image,
                    {"type": "text", "text": "after"}
                ]},
                {"role": "user", "content": "hi"},
                {"role": "developer", "content": "and cite sources"}
            ]
        });

        consolidate_chat_system_messages(&mut req);

        assert_eq!(
            req["messages"][0]["content"],
            serde_json::json!([
                {"type": "text", "text": "before one\nbefore two"},
                {"type": "image_url",
                 "image_url": {"url": "data:image/png;base64,AAAA", "detail": "high"}},
                {"type": "text", "text": "after\n\nand cite sources"}
            ])
        );
        // Non-instruction turns are left alone.
        assert_eq!(
            req["messages"][1],
            serde_json::json!({"role": "user", "content": "hi"})
        );
        assert_eq!(req["messages"].as_array().map(Vec::len), Some(2));
    }

    /// An empty part is dropped, not joined: it would otherwise leave a
    /// stray newline at either end of the run, or a blank line mid-message.
    #[test]
    fn consolidate_chat_system_messages_drop_empty_parts_from_the_run() {
        let cases = [
            // Leading, trailing and lone empties leave no trace.
            (
                serde_json::json!([{"type": "text", "text": "a"},
                                {"type": "text", "text": ""}]),
                "a\n\ndev",
            ),
            (
                serde_json::json!([{"type": "text", "text": ""},
                                {"type": "text", "text": "b"}]),
                "b\n\ndev",
            ),
            (
                serde_json::json!([{"type": "text", "text": ""},
                                {"type": "text", "text": ""}]),
                "dev",
            ),
            // One between two real parts does not split them.
            (
                serde_json::json!([{"type": "text", "text": "a"},
                                {"type": "text", "text": ""},
                                {"type": "text", "text": "b"}]),
                "a\nb\n\ndev",
            ),
        ];
        for (content, want) in cases {
            let mut req = serde_json::json!({
                "messages": [
                    {"role": "system", "content": content},
                    {"role": "user", "content": "hi"},
                    {"role": "developer", "content": "dev"}
                ]
            });
            consolidate_chat_system_messages(&mut req);
            assert_eq!(req["messages"][0]["content"], want);
        }
    }

    /// A late system turn is the shape templates reject, so it moves, and
    /// reorders relative to the user turn before it, as `/v1/messages` does.
    #[test]
    fn consolidate_chat_system_messages_moves_a_late_lone_system_turn_to_the_front() {
        let mut req = serde_json::json!({
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "system", "content": "a mid-conversation reminder"}
            ]
        });

        consolidate_chat_system_messages(&mut req);

        assert_eq!(
            req["messages"],
            serde_json::json!([
                {"role": "system", "content": "a mid-conversation reminder"},
                {"role": "user", "content": "hi"}
            ])
        );
    }

    /// A request with no system message must not gain one.
    #[test]
    fn consolidate_chat_system_messages_is_a_no_op_without_any() {
        let mut req = serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}]
        });
        let before = req.clone();
        consolidate_chat_system_messages(&mut req);
        assert_eq!(req, before);

        // An embeddings-shaped body has no `messages` at all.
        let mut input_only = serde_json::json!({"input": "hi"});
        let before = input_only.clone();
        consolidate_chat_system_messages(&mut input_only);
        assert_eq!(input_only, before);
    }

    /// An empty system message must not join a blank line into the merge.
    #[test]
    fn consolidate_chat_system_messages_drops_empty_ones() {
        let mut req = serde_json::json!({
            "messages": [
                {"role": "system", "content": ""},
                {"role": "user", "content": "hi"},
                {"role": "system", "content": "the only real instruction"}
            ]
        });

        consolidate_chat_system_messages(&mut req);

        assert_eq!(
            req["messages"],
            serde_json::json!([
                {"role": "system", "content": "the only real instruction"},
                {"role": "user", "content": "hi"}
            ])
        );
    }

    /// A system or developer message injected after the first assistant answer
    /// stays in place (merged into an adjacent user turn so strict alternating
    /// templates do not see consecutive user turns), leaving the leading system
    /// prompt and KV prefix cache untouched.
    #[test]
    fn consolidate_chat_system_messages_keeps_post_assistant_turns_in_place_as_user() {
        let mut req = serde_json::json!({
            "messages": [
                {"role": "system", "content": [
                    {"type": "text", "text": "base prompt"},
                    {"type": "input_image", "image_url": "data:image/png;base64,AAAA"}
                ]},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
                {"role": "developer", "content": "permissions changed"},
                {"role": "system", "content": ""},
                {"role": "system", "content": "cwd changed"},
                {"role": "user", "content": "next"}
            ]
        });

        consolidate_chat_system_messages(&mut req);

        assert_eq!(
            req["messages"],
            serde_json::json!([
                {"role": "system", "content": [
                    {"type": "text", "text": "base prompt"},
                    {"type": "input_image", "image_url": "data:image/png;base64,AAAA"}
                ]},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
                {"role": "user", "content": "permissions changed\n\ncwd changed\n\nnext"}
            ])
        );
    }

    /// A late system turn between an assistant tool call and its tool reply
    /// does not break tool-call adjacency, and folds into the user turn that
    /// follows (or emits a standalone user turn if none follows).
    #[test]
    fn consolidate_chat_system_messages_preserves_tool_reply_adjacency() {
        let mut with_user = serde_json::json!({
            "messages": [
                {"role": "system", "content": "base"},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": null, "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "ls", "arguments": "{}"}}
                ]},
                {"role": "system", "content": "reminder"},
                {"role": "tool", "tool_call_id": "c1", "content": "a.txt"},
                {"role": "user", "content": "thanks"}
            ]
        });
        consolidate_chat_system_messages(&mut with_user);
        assert_eq!(
            with_user["messages"],
            serde_json::json!([
                {"role": "system", "content": "base"},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": null, "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "ls", "arguments": "{}"}}
                ]},
                {"role": "tool", "tool_call_id": "c1", "content": "a.txt"},
                {"role": "user", "content": "reminder\n\nthanks"}
            ])
        );

        let mut without_user = serde_json::json!({
            "messages": [
                {"role": "system", "content": "base"},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": null, "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "ls", "arguments": "{}"}}
                ]},
                {"role": "developer", "content": "reminder"},
                {"role": "tool", "tool_call_id": "c1", "content": "a.txt"},
                {"role": "assistant", "content": "done"}
            ]
        });
        consolidate_chat_system_messages(&mut without_user);
        assert_eq!(
            without_user["messages"],
            serde_json::json!([
                {"role": "system", "content": "base"},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": null, "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "ls", "arguments": "{}"}}
                ]},
                {"role": "tool", "tool_call_id": "c1", "content": "a.txt"},
                {"role": "user", "content": "reminder"},
                {"role": "assistant", "content": "done"}
            ])
        );
    }

    /// A late system turn after a user turn (with no following user turn) folds
    /// into that preceding user turn rather than emitting two user turns in a row.
    #[test]
    fn consolidate_chat_system_messages_merges_trailing_system_into_preceding_user() {
        let mut req = serde_json::json!({
            "messages": [
                {"role": "system", "content": "base"},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
                {"role": "user", "content": "next"},
                {"role": "system", "content": "reminder"}
            ]
        });
        consolidate_chat_system_messages(&mut req);
        assert_eq!(
            req["messages"],
            serde_json::json!([
                {"role": "system", "content": "base"},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
                {"role": "user", "content": "next\n\nreminder"}
            ])
        );
    }

    /// The shapes from the report: a second user turn in a row, whether
    /// after the system prompt or deep in a conversation.
    #[test]
    fn merge_adjacent_roles_joins_a_run_into_one_turn() {
        let mut req = serde_json::json!({
            "model": "gemma3:1b",
            "messages": [
                {"role": "system", "content": "be terse"},
                {"role": "user", "content": "a"},
                {"role": "user", "content": [{"type": "text", "text": "b"}]},
            ]
        });
        assert!(merge_adjacent_roles(&mut req));
        assert_eq!(
            req["messages"],
            serde_json::json!([
                {"role": "system", "content": "be terse"},
                {"role": "user", "content": "a\n\nb"},
            ])
        );
        assert_eq!(req["model"], "gemma3:1b", "only the messages change");

        let mut req = serde_json::json!({
            "messages": [
                {"role": "user", "content": "q1"},
                {"role": "assistant", "content": "a1"},
                {"role": "assistant", "content": "a2"},
                {"role": "user", "content": "q2"},
                {"role": "user", "content": "q3"},
                {"role": "user", "content": "q4"},
            ]
        });
        assert!(merge_adjacent_roles(&mut req));
        assert_eq!(
            req["messages"],
            serde_json::json!([
                {"role": "user", "content": "q1"},
                {"role": "assistant", "content": "a1\n\na2"},
                {"role": "user", "content": "q2\n\nq3\n\nq4"},
            ])
        );
    }

    /// Nothing to merge is no change, and no claim of one.
    #[test]
    fn merge_adjacent_roles_leaves_an_alternating_request_alone() {
        let mut req = serde_json::json!({
            "messages": [
                {"role": "system", "content": "s"},
                {"role": "user", "content": [{"type": "text", "text": "a"}]},
                {"role": "assistant", "content": "b"},
                {"role": "user", "content": "c"},
            ]
        });
        let before = req.clone();
        assert!(!merge_adjacent_roles(&mut req));
        assert_eq!(req, before);

        let mut no_messages = serde_json::json!({"input": "hi"});
        assert!(!merge_adjacent_roles(&mut no_messages));
    }

    /// Tool turns are not two plain turns of one speaker: parallel results
    /// are separate `tool` messages with their own ids, and a call carries
    /// fields a merge would lose.
    #[test]
    fn merge_adjacent_roles_keeps_tool_turns_apart() {
        let call = serde_json::json!([{"id": "c1", "type": "function",
            "function": {"name": "f", "arguments": "{}"}}]);
        let mut req = serde_json::json!({
            "messages": [
                {"role": "user", "content": "go"},
                {"role": "assistant", "content": null, "tool_calls": call},
                {"role": "assistant", "content": "calling"},
                {"role": "assistant", "content": "again"},
                {"role": "tool", "tool_call_id": "c1", "content": "1"},
                {"role": "tool", "tool_call_id": "c2", "content": "2"},
                {"role": "user", "content": "x", "name": "alice"},
                {"role": "user", "content": "y"},
            ]
        });
        assert!(merge_adjacent_roles(&mut req));
        assert_eq!(
            req["messages"],
            serde_json::json!([
                {"role": "user", "content": "go"},
                {"role": "assistant", "content": null, "tool_calls": call},
                {"role": "assistant", "content": "calling\n\nagain"},
                {"role": "tool", "tool_call_id": "c1", "content": "1"},
                {"role": "tool", "tool_call_id": "c2", "content": "2"},
                {"role": "user", "content": "x", "name": "alice"},
                {"role": "user", "content": "y"},
            ])
        );
    }

    /// An image between two texts is kept in place rather than folded away,
    /// as when system messages merge.
    #[test]
    fn merge_adjacent_roles_keeps_non_text_blocks() {
        let image = serde_json::json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}});
        let mut req = serde_json::json!({
            "messages": [
                {"role": "user", "content": "look"},
                {"role": "user", "content": [image, {"type": "text", "text": "what is it"}]},
            ]
        });
        assert!(merge_adjacent_roles(&mut req));
        assert_eq!(
            req["messages"],
            serde_json::json!([{"role": "user", "content": [
                {"type": "text", "text": "look"},
                image,
                {"type": "text", "text": "what is it"},
            ]}])
        );

        // Two empty turns are still a turn, not a missing one.
        let mut req = serde_json::json!({
            "messages": [{"role": "user", "content": ""}, {"role": "user", "content": null}]
        });
        assert!(merge_adjacent_roles(&mut req));
        assert_eq!(
            req["messages"],
            serde_json::json!([{"role": "user", "content": ""}])
        );
    }
}
