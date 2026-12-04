//! The Responses API: the inbound `/v1/responses` routes.
//!
//! Codex speaks only `/v1/responses`. llama-server, `openai`, `groq` and
//! `openrouter` implement it; most OpenAI-compatible providers stop at
//! `/v1/chat/completions`, so the daemon bridges the two with
//! [`crate::wire::responses`] (the pure request and stream conversion, a port
//! of Ollama's `FromResponsesRequest` and `ResponsesStreamConverter`). An
//! Anthropic-wire provider has no Responses route and is bridged without
//! being asked (see the `anthropic` sibling module).
//!
//! This module is the routes and the fallback policy: [`handle_openai_responses`]
//! proxies to whichever target the request resolved to, and
//! [`remote_responses`] reaches for the conversion only once that provider
//! has answered the native route with a status [`falls_back_for`] treats as a
//! missing or broken route (404/405/501 from any provider, or any 5xx from
//! `opencode`), so one that implements the API keeps it. A local engine
//! always gets the conversion.

use anyhow::{anyhow, Context};
use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::Response;
use reqwest::Client;
use serde_json::Value;

use super::openai::{proxy_openai_generation, proxy_openai_passthrough};
use super::relay::{
    convert_upstream, relay, relay_chat_upstream, relay_rewriting_model,
    relay_stream_rewriting_model,
};
use super::sched::ActivityGuard;
use super::{remote_status, send_chat_completion, AppError, AppState, Target};
use crate::wire::responses::{from_responses_request, StreamConverter};

/// Whether a status code means the provider does not implement
/// `/v1/responses`: 404 Not Found, 405 Method Not Allowed, or
/// 501 Not Implemented. [`falls_back_for`] widens this for opencode.
fn falls_back(status: StatusCode) -> bool {
    matches!(
        status,
        StatusCode::NOT_FOUND | StatusCode::METHOD_NOT_ALLOWED | StatusCode::NOT_IMPLEMENTED
    )
}

/// [`falls_back`], plus any 5xx from a target whose gateway 5xxs the route
/// instead of 404ing it (`RemoteTarget::server_errors_on_responses`).
fn falls_back_for(target: &Target, status: StatusCode) -> bool {
    falls_back(status)
        || (status.is_server_error()
            && matches!(target, Target::Remote(remote) if remote.server_errors_on_responses()))
}

// -- OpenAI Responses API (/v1/responses) ------------------------------------
//
// A local engine is sent this module's translation as a chat completion. A
// remote provider gets the request as sent when it has /v1/responses, and
// the translation when it doesn't (see `remote_responses`).
pub(super) async fn handle_openai_responses(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, AppError> {
    proxy_openai_generation(&state, &headers, body, RESPONSES_ROUTE).await
}

/// The generating Responses route, the one Codex talks to.
pub(super) const RESPONSES_ROUTE: &str = "/v1/responses";

/// `/v1/responses` for a remote provider: natively when the provider has
/// it, as a translated chat completion when it doesn't.
///
/// The provider is asked first rather than consulted in a list (models.dev
/// has no capability data, and a list would go stale). A success is
/// relayed; a status that [`falls_back_for`] treats as the route being
/// missing or broken (404/405/501 from any provider, or any 5xx from
/// `opencode`) is retried as a chat completion; any other HTTP response is
/// relayed untouched. The retry happens before any body has been relayed.
pub(super) async fn remote_responses(
    client: &Client,
    target: &Target,
    headers: &HeaderMap,
    req: serde_json::Value,
    activity: ActivityGuard,
    canonical_model: String,
) -> Result<Response, AppError> {
    let streaming = req.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    // The Messages API has no Responses route; skip the 404 round trip.
    if !target.is_anthropic() {
        let body =
            Bytes::from(serde_json::to_vec(&req).context("re-serialize OpenAI request body")?);
        let mut native = target.authorize(client.post(target.url(RESPONSES_ROUTE)).body(body));
        if let Some(ct) = headers.get("content-type") {
            native = native.header("content-type", ct);
        }
        let resp = target
            .send(native)
            .await
            .with_context(|| format!("proxy request to {}", target.describe()))?;
        let status = resp.status();
        if status.is_success() {
            return if streaming {
                Ok(relay_stream_rewriting_model(
                    resp,
                    activity,
                    canonical_model,
                ))
            } else {
                relay_rewriting_model(resp, activity, &canonical_model).await
            };
        }
        if !falls_back_for(target, status) {
            return Ok(relay(resp, activity));
        }
        eprintln!(
            "[llmman] {} answered {RESPONSES_ROUTE} with {status}; retrying as a chat completion",
            target.describe()
        );
    }

    let chat_req = translate_request(&req)?;
    relay_translated(client, target, &req, chat_req, activity, canonical_model).await
}

/// [`from_responses_request`], its error a 400.
pub(super) fn translate_request(req: &Value) -> Result<Value, AppError> {
    from_responses_request(req).map_err(|e| AppError(e, StatusCode::BAD_REQUEST))
}

/// The fields [`carry_engine_fields`] leaves out: the Responses API's own,
/// which [`from_responses_request`] translates or drops, and Codex's
/// `client_metadata`, which carries its session ids.
const UNCARRIED_FIELDS: &[&str] = &[
    "background",
    "client_metadata",
    "conversation",
    "include",
    "input",
    "instructions",
    "max_output_tokens",
    "max_tool_calls",
    "metadata",
    "model",
    "parallel_tool_calls",
    "previous_response_id",
    "prompt",
    "prompt_cache_key",
    "prompt_cache_retention",
    "reasoning",
    "safety_identifier",
    "service_tier",
    "store",
    "stream",
    "stream_options",
    "temperature",
    "text",
    "tool_choice",
    "tools",
    "top_logprobs",
    "top_p",
    "truncation",
    "user",
];

/// Copies into `chat` each field of `req` outside [`UNCARRIED_FIELDS`] that
/// `chat` lacks, such as `repeat_penalty` or `top_k`. llama-server's own
/// Responses route passed them on, so a local model keeps them.
pub(super) fn carry_engine_fields(req: &Value, chat: &mut Value) {
    let (Some(request_fields), Some(chat_fields)) = (req.as_object(), chat.as_object_mut()) else {
        return;
    };
    for (key, value) in request_fields {
        if !UNCARRIED_FIELDS.contains(&key.as_str()) && !chat_fields.contains_key(key) {
            chat_fields.insert(key.clone(), value.clone());
        }
    }
}

/// Sends `chat_req`, translated from `req`, and relays the reply as the
/// Responses API reply to `req`, streamed or not as `req` asked. A 4xx, or
/// any error from a local engine, goes back as the backend sent it, as the
/// passthrough routes relay it.
pub(super) async fn relay_translated(
    client: &Client,
    target: &Target,
    req: &Value,
    chat_req: Value,
    activity: ActivityGuard,
    canonical_model: String,
) -> Result<Response, AppError> {
    let streaming = req.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let upstream = send_chat_completion(client, target, &chat_req, &canonical_model).await?;
    let status = upstream.status;
    if status.is_client_error() || (!status.is_success() && matches!(target, Target::Local(_))) {
        return Ok(relay_chat_upstream(upstream, activity));
    }
    if !status.is_success() {
        let body = upstream.text().await;
        return Err(AppError(
            anyhow!("{} {status}: {body}", target.describe()),
            remote_status(target, status),
        ));
    }

    let converter = StreamConverter::new(&canonical_model, req);
    Ok(convert_upstream(upstream.body, activity, converter, streaming).await)
}

pub(super) async fn handle_openai_responses_input_tokens(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, AppError> {
    // A token-counting call, not a generation request — repeat_penalty has
    // nothing to apply to here.
    proxy_openai_passthrough(&state, &headers, body, "/v1/responses/input_tokens").await
}

/// Applies both request-shape workarounds below to a local
/// `/v1/responses/input_tokens` body already parsed by
/// `resolve_openai_request`.
///
/// Local targets only, and applied after the target is known rather than
/// on the way in: both are workarounds for what *llama-server's*
/// Responses routes cannot accept. A provider that implements the
/// Responses API natively accepts the request Codex actually sent, and
/// forwarding a stripped one would silently cost it `web_search` and
/// every other non-function tool.
pub(super) fn sanitize_responses_request(req: &mut serde_json::Value) {
    filter_non_function_tools(req);
    consolidate_responses_instructions(req);
}

/// The routes [`sanitize_responses_request`] applies to.
pub(super) fn is_responses_route(llama_path: &str) -> bool {
    llama_path.starts_with("/v1/responses")
}

/// Strips any entry from the request's top-level `tools` array whose
/// `"type"` isn't `"function"` before proxying to llama-server, which
/// refuses the whole request over one (Codex's `web_search` and
/// `namespace` tools, for example) rather than skipping it.
pub(super) fn filter_non_function_tools(req: &mut serde_json::Value) {
    if let Some(tools) = req.get_mut("tools").and_then(|t| t.as_array_mut()) {
        tools.retain(|t| t.get("type").and_then(|v| v.as_str()) == Some("function"));
    }
}

/// Folds every `developer`/`system`-role item out of the request's `input`
/// array into the top-level `instructions` string, removing them from
/// `input`, before proxying to llama-server.
///
/// llama-server's own `/v1/responses` → chat-completions conversion
/// (`server_chat_convert_responses_to_chatcmpl` in llama.cpp's
/// `tools/server/server-chat.cpp`) unconditionally prepends one
/// `system`-role chat message built from `instructions`, but otherwise
/// forwards every `input` item's `role` field untouched. A later,
/// model-agnostic pass in llama.cpp's own chat-template layer
/// (`workaround::map_developer_role_to_system` in `common/chat.cpp`) then
/// unconditionally rewrites *every* remaining `role: "developer"` message
/// to `role: "system"`, wherever it sits in the array, with no
/// repositioning or merging. Real Codex requests routinely carry a
/// `developer`-role item further into `input` (permissions/skills
/// instructions) alongside the top-level `instructions` string, which
/// after that rewrite leaves two `system`-role messages in the
/// chat-completions request llama-server builds — the second one not at
/// index 0, which strict chat templates (Qwen3.5's included) reject
/// outright with "System message must be at the beginning". This is a
/// confirmed, currently-unresolved upstream llama.cpp gap (e.g.
/// ggml-org/llama.cpp#20733, ggml-org/llama.cpp#23423; a fix was proposed
/// and abandoned in ggml-org/llama.cpp#20079) rather than anything this
/// module's own /v1/messages-style message-building does, so it can't be
/// fixed the same way: this request goes to llama-server as sent. Folding
/// every developer/system input item into `instructions` here instead
/// keeps the request in a shape llama-server can never turn into more than
/// one system message, regardless of that upstream gap.
pub(super) fn consolidate_responses_instructions(req: &mut serde_json::Value) {
    let mut instructions = req
        .get("instructions")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    if let Some(input) = req.get_mut("input").and_then(|v| v.as_array_mut()) {
        input.retain(|item| {
            let role = item.get("role").and_then(|v| v.as_str()).unwrap_or("");
            if role != "developer" && role != "system" {
                return true;
            }
            if let Some(text) = responses_input_item_text(item) {
                if !text.is_empty() {
                    if !instructions.is_empty() {
                        instructions.push_str("\n\n");
                    }
                    instructions.push_str(&text);
                }
            }
            false
        });
    }

    if !instructions.is_empty() {
        req["instructions"] = serde_json::Value::String(instructions);
    }
}

/// Extracts the plain text of a Responses-API `input` message item —
/// `content` is either a bare string or an array of blocks (each with a
/// `"text"` field, e.g. `{"type":"input_text","text":"..."}`), the same
/// two shapes Anthropic's own message content takes.
pub(super) fn responses_input_item_text(item: &serde_json::Value) -> Option<String> {
    match item.get("content")? {
        serde_json::Value::String(s) => Some(s.clone()),
        serde_json::Value::Array(blocks) => Some(
            blocks
                .iter()
                .filter_map(|b| b.get("text").and_then(|t| t.as_str()))
                .collect::<Vec<_>>()
                .join(""),
        ),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// The translation's own fields win; the Responses API's are not
    /// carried; anything else is.
    #[test]
    fn carried_fields_never_replace_the_translations_own() {
        let req = json!({
            "model": "m", "input": "hi", "stream": true, "store": true,
            "max_output_tokens": 9, "max_tokens": 5, "top_k": 3, "seed": 7,
            "client_metadata": { "session_id": "s" }
        });
        let mut chat = from_responses_request(&req).unwrap();
        carry_engine_fields(&req, &mut chat);
        assert_eq!(chat["max_tokens"], 9);
        assert_eq!(chat["top_k"], 3);
        assert_eq!(chat["seed"], 7);
        assert!(chat.get("store").is_none());
        assert!(chat.get("input").is_none());
        assert!(chat.get("max_output_tokens").is_none());
        assert!(chat.get("client_metadata").is_none());
    }

    // -- fallback policy ----------------------------------------------------

    #[test]
    fn a_missing_or_broken_route_falls_back_and_a_refusal_does_not() {
        for status in [
            StatusCode::NOT_FOUND,
            StatusCode::METHOD_NOT_ALLOWED,
            StatusCode::NOT_IMPLEMENTED,
        ] {
            assert!(falls_back(status), "{status}");
        }
        for status in [
            StatusCode::OK,
            StatusCode::BAD_REQUEST,
            StatusCode::UNAUTHORIZED,
            StatusCode::FORBIDDEN,
            StatusCode::PAYMENT_REQUIRED,
            StatusCode::TOO_MANY_REQUESTS,
            StatusCode::UNPROCESSABLE_ENTITY,
            StatusCode::INTERNAL_SERVER_ERROR,
            StatusCode::BAD_GATEWAY,
            StatusCode::SERVICE_UNAVAILABLE,
        ] {
            assert!(!falls_back(status), "{status}");
        }
    }
}
