//! The Anthropic Messages API: the inbound `/v1/messages` route, and the
//! token count beside it.
//!
//! Every surface the daemon offers becomes one OpenAI chat completion
//! internally (see `CHAT_COMPLETIONS_ROUTE` in the parent). Inbound
//! `/v1/messages` is relayed as-is to a provider that speaks it
//! ([`relay_anthropic_messages`]) and translated by [`crate::wire::messages`]
//! otherwise; the translation for a provider that speaks only Messages
//! is [`crate::wire::anthropic`]. This module is the axum handlers only:
//! [`handle_anthropic_messages`] and [`handle_anthropic_count_tokens`]
//! resolve a target first, then relay or translate.

use anyhow::{anyhow, Context};
use axum::body::Bytes;
use axum::extract::State;
use axum::http::header::CONTENT_TYPE;
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use reqwest::Client;

use super::apierror::Checked;
use super::hybrid::{request_pin, send_with_hybrid_fallback};
use super::openai::{apply_default_repeat_penalty, local_engine};
use super::relay::{
    convert_upstream, relay_rewriting_model, relay_stream_rewriting_model, send_proxied,
};
use super::sched::{begin_activity, ActivityGuard};
use super::websearch::{self, Searching};
use super::{
    aggregation, backend_wire_model, chat_body, ensure_model_for, repeat_penalty_applies,
    send_chat_completion, token_count, AppError, AppState, ChatUpstream, Engine, LoadOptions,
    Target, Task, CHAT_INPUT_TOKENS_ROUTE,
};
use crate::hybrid::{split_ref, Reply, Side};
use crate::wire::anthropic::{COUNT_TOKENS_ROUTE, MESSAGES_ROUTE};
use crate::wire::{messages, Dialect};

// -- Anthropic /v1/messages --------------------------------------------------

/// The Anthropic Messages surface. The body is kept raw until the target
/// is known: a [`crate::providers::Wire::Anthropic`] provider gets it
/// relayed as sent (see [`relay_anthropic_messages`]); anything else
/// gets it translated into a chat completion and the reply back (see
/// [`messages`]).
pub(super) async fn handle_anthropic_messages(
    State(state): State<AppState>,
    headers: HeaderMap,
    Checked(body): Checked<Bytes>,
) -> Result<Response, AppError> {
    let raw = parse_request(&body)?;
    let model_ref = raw["model"].as_str().unwrap_or("").to_string();
    // No `request_threads`: the Anthropic Messages API has no Ollama
    // options blob, so there is no num_thread to forward.
    let opts = LoadOptions {
        session: aggregation::body_session(&state, &headers, &raw),
        ..LoadOptions::default()
    };
    send_with_hybrid_fallback(
        &state,
        &model_ref,
        Some(&headers),
        opts,
        Reply::asked(Some(&raw), &["max_tokens"]),
        |model, target, guard| anthropic_messages_to(&state, &headers, &raw, model, target, guard),
    )
    .await
}

fn parse_request(body: &Bytes) -> Result<serde_json::Value, AppError> {
    serde_json::from_slice(body).map_err(|e| {
        AppError(
            anyhow!("parse Anthropic request: {e}"),
            StatusCode::BAD_REQUEST,
        )
    })
}

/// The tokens a `/v1/messages` request would put in the prompt, without
/// answering it.
pub(super) async fn handle_anthropic_count_tokens(
    State(state): State<AppState>,
    headers: HeaderMap,
    Checked(body): Checked<Bytes>,
) -> Result<Response, AppError> {
    let raw = parse_request(&body)?;
    let asked = raw["model"].as_str().unwrap_or("");
    let model_ref = counted_ref(asked, &headers)?;
    let opts = LoadOptions {
        session: aggregation::body_session(&state, &headers, &raw),
        // A loaded pair's half is not passed on when busy, as for a message.
        stays: model_ref != asked,
        ..LoadOptions::default()
    };
    let (model, target, guard) =
        ensure_model_for(&state, model_ref, Some(&headers), opts, Task::Generate).await?;
    count_tokens_on(&state, &headers, &raw, model, target, guard).await
}

/// What to count `model_ref` on: a hybrid pair's local half unless the
/// request is pinned to the hosted one, as a count has no reason to leave
/// this machine; anything else as-is.
pub(super) fn counted_ref<'a>(
    model_ref: &'a str,
    headers: &HeaderMap,
) -> Result<&'a str, AppError> {
    Ok(match split_ref(model_ref) {
        Some(pair) if request_pin(Some(headers))? != Some(Side::Cloud) => pair.local,
        _ => model_ref,
    })
}

/// [`handle_anthropic_count_tokens`] against one resolved target.
///
/// llama-server counts a chat completion on a route of its own, which
/// generates nothing and takes a prompt past the context too, and a peer
/// has this one. Another engine, or either of those without its route, is
/// asked for one token, and its `prompt_tokens` is the count.
pub(super) async fn count_tokens_on(
    state: &AppState,
    headers: &HeaderMap,
    raw: &serde_json::Value,
    canonical_model: String,
    target: Target,
    guard: ActivityGuard,
) -> Result<Response, AppError> {
    let activity = begin_activity(guard, None).await;
    let wire_model = backend_wire_model(state, &target, &canonical_model).await;
    let client = &state.0.client;
    // A provider with this route has its own search.
    let searching = if target.is_anthropic() {
        None
    } else {
        searching_of(state, headers, raw)?
    };
    let request = searching.as_ref().map_or(raw, Searching::request);
    // Neither is part of a count, and a client may send its whole request.
    let mut counted = request.clone();
    if let Some(fields) = counted.as_object_mut() {
        fields.remove("max_tokens");
        fields.remove("stream");
    }
    if target.is_anthropic() {
        return relay_anthropic_messages(
            client,
            &target,
            COUNT_TOKENS_ROUTE,
            headers,
            &counted,
            &wire_model,
            activity,
        )
        .await;
    }
    if let Target::Remote(remote) = &target {
        return Err(AppError::status(
            StatusCode::NOT_IMPLEMENTED,
            format!(
                "provider {} has no {COUNT_TOKENS_ROUTE}, and counting with a generation there \
                 could cost money",
                remote.provider
            ),
        ));
    }

    let (mut chat_req, _) = messages::from_messages_request(request, &wire_model)
        .map_err(|e| AppError(e, StatusCode::BAD_REQUEST))?;
    let count = |tokens: u64| axum::Json(serde_json::json!({ "input_tokens": tokens }));

    let own_route = if matches!(target, Target::Peer(_)) {
        counted["model"] = wire_model.clone().into();
        // The search offered is this node's, as for the message itself.
        if let Some(serde_json::Value::Array(tools)) = counted.get_mut("tools") {
            tools.retain(|tool| tool.get("input_schema").is_some());
        }
        Some((COUNT_TOKENS_ROUTE, &counted))
    } else if local_engine(state, &target).await == Some(Engine::LlamaServer) {
        Some((CHAT_INPUT_TOKENS_ROUTE, &chat_req))
    } else {
        None
    };
    if let Some((route, request)) = own_route {
        let body = serde_json::to_vec(request).context("serialize count request")?;
        let json =
            HeaderMap::from_iter([(CONTENT_TYPE, HeaderValue::from_static("application/json"))]);
        let resp = send_proxied(client, &target, route, &json, body.into()).await?;
        if resp.status() != StatusCode::NOT_FOUND {
            let body = chat_body(&target, ChatUpstream::relay(resp)).await?;
            let tokens = token_count(&target, body, "/input_tokens").await?;
            drop(activity);
            return Ok(count(tokens).into_response());
        }
    }

    chat_req["max_tokens"] = 1.into();
    chat_req["stream"] = false.into();
    if let Some(fields) = chat_req.as_object_mut() {
        fields.remove("stream_options");
    }
    let upstream = send_chat_completion(client, &target, &chat_req, &wire_model).await?;
    let body = chat_body(&target, upstream).await?;
    let tokens = token_count(&target, body, "/usage/prompt_tokens").await?;
    drop(activity);
    Ok(count(tokens).into_response())
}

/// The search llmman runs for `raw`, if it asks for one it can run.
fn searching_of(
    state: &AppState,
    headers: &HeaderMap,
    raw: &serde_json::Value,
) -> Result<Option<Searching>, AppError> {
    let search = websearch::available(state, headers);
    Searching::of(search, Dialect::Anthropic, raw)
}

/// [`handle_anthropic_messages`] against one resolved target. The
/// response echoes the client's own `model` back, unchanged from before.
pub(super) async fn anthropic_messages_to(
    state: &AppState,
    headers: &HeaderMap,
    raw: &serde_json::Value,
    canonical_model: String,
    target: Target,
    guard: ActivityGuard,
) -> Result<Response, AppError> {
    // The Anthropic Messages API has no `keep_alive` field of its own —
    // `None` leaves it untouched, same as the OpenAI-compatible surface
    // (see resolve_openai_request's own comment on why).
    let activity = begin_activity(guard, None).await;

    // See backend_wire_model's own doc comment — usually just
    // canonical_model itself, but a different value for an Engine::Mlx
    // backend or a remote provider.
    let wire_model = backend_wire_model(state, &target, &canonical_model).await;

    if target.is_anthropic() {
        return relay_anthropic_messages(
            &state.0.client,
            &target,
            MESSAGES_ROUTE,
            headers,
            raw,
            &wire_model,
            activity,
        )
        .await;
    }

    let client_model = raw["model"].as_str().unwrap_or_default().to_string();
    let bad_request = |e| AppError(e, StatusCode::BAD_REQUEST);
    let streaming = messages::streaming(raw).map_err(bad_request)?;
    let searching = searching_of(state, headers, raw)?;
    let request = searching.as_ref().map_or(raw, Searching::request);
    let (mut chat_req, tool_names) =
        messages::from_messages_request(request, &wire_model).map_err(bad_request)?;
    if repeat_penalty_applies(&target) {
        apply_default_repeat_penalty(&mut chat_req);
    }
    let upstream = send_chat_completion(&state.0.client, &target, &chat_req, &wire_model).await?;
    let body = chat_body(&target, upstream).await?;

    let converter = messages::StreamConverter::new(&client_model, tool_names);
    let Some(searching) = searching else {
        return Ok(convert_upstream(body, activity, converter, streaming).await);
    };
    Ok(websearch::relay(
        &state.0.client,
        &target,
        searching,
        chat_req,
        &wire_model,
        body,
        activity,
        converter,
        streaming,
    )
    .await)
}

/// Headers a `/v1/messages` caller sets for the provider: opt-in
/// features and the API version it wrote against. Its credential is not
/// among them (see `Target::authorize`).
const ANTHROPIC_PASSTHROUGH_HEADERS: [&str; 2] = ["anthropic-beta", "anthropic-version"];

/// `/v1/messages`, or its token count, to a provider that speaks it:
/// relayed as sent, with only `model` rewritten out and back. Claude Code's cache breakpoints,
/// thinking and betas, which the [`messages`] translation has no
/// chat-completion form for, reach a provider intact.
pub(super) async fn relay_anthropic_messages(
    client: &Client,
    target: &Target,
    route: &str,
    headers: &HeaderMap,
    raw: &serde_json::Value,
    wire_model: &str,
    activity: ActivityGuard,
) -> Result<Response, AppError> {
    let client_model = raw["model"].as_str().unwrap_or_default().to_string();
    let streaming = raw["stream"].as_bool().unwrap_or(false);
    let mut body = raw.clone();
    body["model"] = serde_json::Value::String(wire_model.to_string());

    // `headers()` replaces the `authorize` default; `header()` would
    // append a second `anthropic-version`.
    let mut passthrough = HeaderMap::new();
    for name in ANTHROPIC_PASSTHROUGH_HEADERS {
        if let Some(value) = headers.get(name) {
            passthrough.insert(name, value.clone());
        }
    }
    // The credential's own betas (a subscription login's OAuth one) are
    // required for it to authenticate: the caller's list adds to them.
    if let (Some(caller), Target::Remote(remote)) = (headers.get("anthropic-beta"), target) {
        let required: Vec<&str> = remote
            .credential
            .iter()
            .flat_map(|c| &c.headers)
            .filter(|(name, _)| name.eq_ignore_ascii_case("anthropic-beta"))
            .map(|(_, value)| value.as_str())
            .collect();
        if !required.is_empty() {
            let mut merged = caller.to_str().unwrap_or_default().trim().to_string();
            for beta in required.iter().flat_map(|v| v.split(',')).map(str::trim) {
                if !merged.split(',').any(|b| b.trim() == beta) {
                    if !merged.is_empty() {
                        merged.push(',');
                    }
                    merged.push_str(beta);
                }
            }
            if let Ok(value) = merged.parse() {
                passthrough.insert("anthropic-beta", value);
            }
        }
    }
    let resp = target
        .send(
            target
                .authorize(client.post(target.url(route)))
                .headers(passthrough)
                .json(&body),
        )
        .await
        .with_context(|| format!("proxy request to {}", target.describe()))?;
    if streaming {
        return Ok(relay_stream_rewriting_model(
            resp,
            activity,
            client_model,
            headers,
        ));
    }
    relay_rewriting_model(resp, activity, &client_model).await
}
