//! The OpenAI-compatible `/v1/*` surface: `models`, `chat/completions`,
//! `completions` and `embeddings`, the media generation and transcription
//! routes, and the request preparation and relay the Responses and
//! Anthropic routes share with them.

use anyhow::Context;
use axum::body::{Body, Bytes};
use axum::extract::{Path, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use futures::StreamExt;
use tokio::time::{sleep, Duration, Instant};

use super::apierror::Checked;
use super::backend::{
    backend_json, extra_args_from_env, gguf_engine_from_env, llama_sets_slot_context,
    would_use_mlx, LLAMA_ARGS_VAR,
};
use super::hybrid::{request_pin, send_with_hybrid_fallback};
use super::ollama::{is_embedding_overflow, listed_rows, not_embedding_model, truncate_embedding};
use super::refusal::{explain_missing_route, unsupported_on_wire};
use super::relay::{
    proxy, proxy_buffered, proxy_rewriting_model, relay, relay_chat_upstream,
    stream_rewriting_model,
};
use super::responses::{
    carry_engine_fields, relay_translated, remote_responses, translate_request,
    RESPONSES_INPUT_TOKENS_ROUTE, RESPONSES_ROUTE,
};
use super::sched::{begin_activity, resolve_keep_alive, ActivityGuard};
use super::types::*;
use super::websearch::{self, Searching};
use super::{
    aggregation, backend_wire_model, ensure_model, ensure_model_for, provider_compat,
    running_by_digest, send_chat_completion, AppError, AppState, Engine, LoadOptions, Target, Task,
    CHAT_COMPLETIONS_ROUTE, CHAT_INPUT_TOKENS_ROUTE,
};
use crate::hybrid::Reply;
use crate::ordered::Ordered;
use crate::reasoning::{apply_to_chat, Facts};
use crate::wire::openai::{
    consolidate_chat_system_messages, merge_adjacent_roles, strip_llama_fields,
};
use crate::wire::Dialect;

pub(super) async fn handle_openai_models(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<impl IntoResponse, AppError> {
    let data = model_rows(&state, &headers, None).await?;
    Ok(Json(serde_json::json!({ "object": "list", "data": data })))
}

/// `GET /v1/models/{model}`: the row `/v1/models` lists for `model`.
pub(super) async fn handle_openai_model(
    State(state): State<AppState>,
    Checked(Path(model)): Checked<Path<String>>,
    headers: HeaderMap,
) -> Result<impl IntoResponse, AppError> {
    let not_found =
        || AppError::status(StatusCode::NOT_FOUND, format!("model '{model}' not found"));
    // No store holds a provider model.
    let reference = crate::shortnames::resolve(&model)
        .ok()
        .filter(|r| !crate::providers::is_remote_ref(r))
        .ok_or_else(not_found)?;
    model_rows(&state, &headers, Some(&reference))
        .await?
        .into_iter()
        .next()
        .map(Json)
        .ok_or_else(not_found)
}

/// The rows of `/v1/models`, or with `only` that model's alone.
async fn model_rows(
    state: &AppState,
    headers: &HeaderMap,
    only: Option<&str>,
) -> Result<Vec<serde_json::Value>, AppError> {
    let (store_path, cache_path) = (state.0.store_path.clone(), state.0.cache_path.clone());
    let mounted = state.0.mounted.clone();
    let only_model = only.map(str::to_owned);
    // Off the worker: an uncached header is blocking reads.
    let rows = tokio::task::spawn_blocking(move || -> anyhow::Result<_> {
        listed_rows(&store_path, &cache_path, &mounted, only_model.as_deref())
    })
    .await
    .context("list models task panicked")??;
    // A load with no reported fields is still loaded. A tag can also
    // refer to a model loaded by digest.
    let serving: Vec<_> = {
        let mgr = state.0.manager.lock().await;
        rows.iter()
            .map(|(img, _)| {
                let m = mgr.running.get(&img.reference).or_else(|| {
                    running_by_digest(&mgr.running, &img.reference, &img.digest).map(|(_, m)| m)
                })?;
                Some(m.model_facts.clone())
            })
            .collect()
    };
    // The environment counts even for a container, which does not inherit
    // it: whether llama-server runs in one is settled only at the load.
    let user_sizes_slots = llama_sets_slot_context(&extra_args_from_env(LLAMA_ARGS_VAR), true);
    let gguf_engine = gguf_engine_from_env();
    let mut data: Vec<serde_json::Value> = rows
        .into_iter()
        .zip(serving)
        .map(|((img, facts), serving)| {
            let mut entry = serde_json::json!({
                "id": img.reference,
                "object": "model",
                "created": img.modified_secs().unwrap_or(0),
                "owned_by": "llmman",
                // status field consumed by the web UI to track loaded/unloaded state
                "status": { "value": if serving.is_some() { "loaded" } else { "unloaded" } },
            });
            // `meta`/`architecture` size a model's context for clients. The
            // header and this daemon's configuration give them before
            // anything is loaded; a loaded llama-server's own then replace
            // them, key by key.
            if let Some(trained) = facts.context_length() {
                entry["meta"] = serde_json::json!({ "n_ctx_train": trained });
                if serving.is_none() && !user_sizes_slots {
                    if let Some(n_ctx) =
                        facts.starting_context_window(state, gguf_engine, &img.digest, img.size)
                    {
                        entry["meta"]["n_ctx"] = n_ctx.into();
                    }
                }
            }
            if let Some(input) = facts.input_modalities() {
                entry["architecture"] = serde_json::json!({
                    "input_modalities": input,
                    "output_modalities": facts.output_modalities(),
                });
            }
            if let Some(reported) = serving {
                entry.as_object_mut().unwrap().extend((*reported).clone());
            }
            entry
        })
        .collect();
    // As `handle_tags`; loaded anywhere counts as loaded. A peer's row only
    // changes one not loaded here, so peers are not asked about one that is.
    // Only for a registry or Hugging Face name: `resolve` passes paths and
    // other schemes through unchecked, `..` included, and an alias can map to one.
    let ask_peers = match only {
        Some(reference) => {
            crate::shortnames::is_registry_or_hf_ref(reference)
                && data
                    .first()
                    .is_none_or(|m| m["status"]["value"] != "loaded")
        }
        None => true,
    };
    if aggregation::aggregates(state, headers) && ask_peers {
        let path = only.map_or_else(|| "/v1/models".to_string(), crate::daemon::model_path);
        let asked_key = only.and_then(|reference| super::mounted::reference_key(reference).ok());
        for (_, peer) in aggregation::poll::<serde_json::Value>(state, &path).await {
            let peer_rows = match only {
                // Only a row for the model asked for, under any spelling of its
                // name: a peer may resolve the name differently, and a digest's
                // tag row may hold another digest.
                Some(_)
                    if peer["id"]
                        .as_str()
                        .and_then(|id| super::mounted::reference_key(id).ok())
                        .is_some_and(|key| asked_key.as_ref() == Some(&key)) =>
                {
                    std::slice::from_ref(&peer)
                }
                Some(_) => &[],
                None => peer["data"].as_array().map_or(&[][..], Vec::as_slice),
            };
            for m in peer_rows {
                match data.iter_mut().find(|have| have["id"] == m["id"]) {
                    // Loaded only there: its live facts too.
                    Some(have)
                        if m["status"]["value"] == "loaded"
                            && have["status"]["value"] != "loaded" =>
                    {
                        // A window already here, this daemon's or another peer's,
                        // is a prediction, not this peer's load.
                        if let Some(meta) = have["meta"].as_object_mut() {
                            meta.shift_remove("n_ctx");
                        }
                        if let Some(have) = have.as_object_mut() {
                            have.shift_remove("context_length");
                        }
                        for key in ["status", "meta", "architecture", "context_length"] {
                            if let Some(value) = m.get(key) {
                                have[key] = value.clone();
                            }
                        }
                    }
                    Some(_) => {}
                    None => data.push(m.clone()),
                }
            }
        }
    }
    // After the peer merge, so a row that took a peer's `meta` uses its `n_ctx`.
    for entry in &mut data {
        if entry.get("context_length").is_none() {
            if let Some(n_ctx) = entry["meta"]["n_ctx"].as_u64() {
                entry["context_length"] = n_ctx.into();
            }
        }
    }
    Ok(data)
}

/// What a backend reports for its model on `/v1/models` at load time:
/// llama-server's `meta` and `architecture`, and the window it serves as
/// `context_length`. `None` if it cannot be asked or reports none of them.
pub(super) async fn backend_model_facts(
    client: &reqwest::Client,
    engine: Engine,
    port: u16,
) -> Option<serde_json::Map<String, serde_json::Value>> {
    let body = backend_json(client, port, "/v1/models", Duration::from_secs(1))
        .await
        .ok()?;
    let entry = body["data"].as_array()?.first()?;
    let mut facts = serde_json::Map::new();
    if engine == Engine::LlamaServer {
        for key in ["meta", "architecture"] {
            if let Some(value) = entry.get(key).filter(|v| v.is_object()) {
                facts.insert(key.to_string(), value.clone());
            }
        }
    }
    let window = match engine {
        Engine::Vllm | Engine::Sglang => entry["max_model_len"].as_u64().filter(|n| *n > 0),
        _ => None,
    };
    if let Some(window) = window {
        facts.insert("context_length".to_string(), window.into());
    }
    (!facts.is_empty()).then_some(facts)
}

/// Sets `repeat_penalty` to `DEFAULT_REPEAT_PENALTY` on `req` (an
/// OpenAI-shaped chat/completions request body) unless the caller already
/// supplied its own value. Every other entry point — `/api/chat`,
/// `/api/generate`, and the Anthropic Messages API — already forwards this
/// same default to llama-server via `post_chat` (see
/// `DEFAULT_REPEAT_PENALTY`'s doc comment for the value itself); a plain
/// OpenAI-compatible client has no llmman-specific reason to know it
/// should set this itself, so `proxy_openai_generation` applies it here
/// too, keeping every generation-capable API surface's behavior
/// consistent instead of leaving this one raw-passthrough path the sole
/// exception.
pub(super) fn apply_default_repeat_penalty(req: &mut serde_json::Value) {
    if req.get("repeat_penalty").is_none() {
        req["repeat_penalty"] = serde_json::json!(DEFAULT_REPEAT_PENALTY);
    }
}

/// `body` with adjacent same-role messages merged, if `reply` is `target`'s
/// chat template refusing them with a 400 ("Conversation roles must
/// alternate", as Gemma's, Llama 2's and Mistral's raise). A client may
/// legitimately send two user turns in a row, and a template that allows it
/// renders them as two, so this is only ever done after a refusal. `None`
/// when the refusal is another or there is nothing to merge.
pub(super) fn merged_after_refusal(
    target: &Target,
    status: StatusCode,
    reply: &[u8],
    body: &[u8],
) -> Option<Bytes> {
    let refused = status == StatusCode::BAD_REQUEST
        && String::from_utf8_lossy(reply)
            .to_ascii_lowercase()
            .contains("roles must alternate");
    let mut req: serde_json::Value = serde_json::from_slice(body).ok().filter(|_| refused)?;
    if !merge_adjacent_roles(&mut req) {
        return None;
    }
    eprintln!(
        "[llmman] {} refused consecutive same-role messages; retrying with them merged",
        target.describe()
    );
    serde_json::to_vec(&req).ok().map(Bytes::from)
}

/// `Some` when the model behind `target` takes [`crate::reasoning::effort_budget_tokens`]
/// (`RunningModel::effort_budget`), holding whether
/// [`crate::reasoning::EFFORT_BUDGET_MESSAGE`] goes with it.
pub(super) async fn effort_budget_for(state: &AppState, target: &Target) -> Option<bool> {
    local_model(state, target, |m| {
        m.effort_budget.then_some(m.effort_budget_message)
    })
    .await
    .flatten()
}

/// `RunningModel::thinking` of the model behind `target`.
pub(super) async fn thinking_for(
    state: &AppState,
    target: &Target,
) -> Option<crate::chat_template::Thinking> {
    local_model(state, target, |m| m.thinking.clone())
        .await
        .flatten()
}

/// Shared setup for every plain OpenAI-passthrough route: parse just
/// enough of the request to find `model`, make sure it's loaded, rewrite
/// `model` to its canonical name (see `ensure_model`), and open an
/// activity guard for it. `proxy_openai_generation` and
/// `proxy_openai_passthrough` below each finish shaping the parsed body
/// their own way (the former also defaults `repeat_penalty`, the latter
/// doesn't) before actually proxying it through.
///
/// The returned `Option<String>` is `Some(canonical_model)` only when
/// the backend actually needed a different wire name than the one the
/// client asked for (see `backend_wire_model`'s own doc comment — an
/// `Engine::Mlx` backend, or any remote provider, which knows the model
/// by its own unprefixed id) — the signal
/// `proxy_openai_generation`/`proxy_openai_passthrough` need to decide
/// whether the *response* also needs its own `"model"` field rewritten
/// back before reaching the client, via `proxy_rewriting_model`/
/// `stream_rewriting_model` instead of the plain `proxy`.
pub(super) async fn resolve_openai_request(
    state: &AppState,
    headers: &HeaderMap,
    body: Bytes,
    task: Task,
) -> Result<(serde_json::Value, Target, ActivityGuard, Option<String>), AppError> {
    let req = parse_openai_request(&body)?;
    let model = req["model"].as_str().unwrap_or("").to_string();
    // No `request_threads`: the OpenAI-compatible surface has no Ollama
    // options blob, so there is no num_thread to forward.
    let (model, target, guard) =
        ensure_model_for(state, &model, Some(headers), LoadOptions::default(), task).await?;
    prepare_openai_request(state, req, model, target, guard).await
}

fn parse_openai_request(body: &Bytes) -> Result<serde_json::Value, AppError> {
    serde_json::from_slice(body).map_err(|e| {
        AppError::status(
            StatusCode::BAD_REQUEST,
            format!("parse OpenAI request body: {e}"),
        )
    })
}

/// [`resolve_openai_request`] after `ensure_model`, for a caller that
/// ran that itself (see [`send_with_hybrid_fallback`]).
async fn prepare_openai_request(
    state: &AppState,
    mut req: serde_json::Value,
    model: String,
    target: Target,
    guard: ActivityGuard,
) -> Result<(serde_json::Value, Target, ActivityGuard, Option<String>), AppError> {
    // The OpenAI-compatible surface has no `keep_alive` field of its own
    // (real Ollama's doesn't either) — `None` leaves whatever this model
    // already has untouched (its load-time default, or an explicit value
    // pinned via `/api/chat`) rather than overwriting it, e.g. clobbering
    // a `keep_alive: -1` ("never unload") pin with the daemon default the
    // instant one OpenAI-compatible request comes in.
    let activity = begin_activity(guard, None).await;
    // See backend_wire_model's own doc comment — usually just `model`
    // itself, but a different value for an Engine::Mlx backend or a
    // remote provider.
    let wire_model = backend_wire_model(state, &target, &model).await;
    let response_model_override = (wire_model != model).then_some(model);
    req["model"] = serde_json::Value::String(wire_model);
    Ok((req, target, activity, response_model_override))
}

/// OpenAI-passthrough for the endpoints that actually generate tokens —
/// chat completions, legacy completions, and the Responses API endpoint
/// Codex uses. Always defaults `repeat_penalty` (see
/// `apply_default_repeat_penalty`) rather than taking a bool flag callers
/// could forget to set: whether a route defaults this is now a choice of
/// *which function* it calls (this one, or `proxy_openai_passthrough`
/// below for the two non-generation routes), not an easily-mis-set
/// argument at the call site.
///
/// Relays the reply through `stream_rewriting_model` or
/// `proxy_rewriting_model`, so its `"model"` is always the client's own,
/// never an MLX path, a provider's id or llama-server's `/models/<digest>`.
pub(super) async fn proxy_openai_generation(
    state: &AppState,
    headers: &HeaderMap,
    body: Bytes,
    llama_path: &str,
) -> Result<Response, AppError> {
    let req = parse_openai_request(&body)?;
    let model_ref = req["model"].as_str().unwrap_or("").to_string();
    let opts = LoadOptions {
        session: aggregation::body_session(state, headers, &req),
        completion: !matches!(llama_path, CHAT_COMPLETIONS_ROUTE | RESPONSES_ROUTE),
        ..LoadOptions::default()
    };
    let limits: &[&str] = match llama_path {
        RESPONSES_ROUTE => &["max_output_tokens"],
        CHAT_COMPLETIONS_ROUTE => &["max_completion_tokens", "max_tokens"],
        _ => &["max_tokens"],
    };
    send_with_hybrid_fallback(
        state,
        &model_ref,
        Some(headers),
        opts,
        Reply::asked(Some(&req), limits),
        |model, target, guard| {
            proxy_openai_generation_to(
                state,
                headers,
                req.clone(),
                llama_path,
                &model_ref,
                model,
                target,
                guard,
            )
        },
    )
    .await
}

/// [`proxy_openai_generation`] against one resolved target; the reply
/// names `model_ref`, the model as the client wrote it.
#[allow(clippy::too_many_arguments)]
pub(super) async fn proxy_openai_generation_to(
    state: &AppState,
    headers: &HeaderMap,
    req: serde_json::Value,
    llama_path: &str,
    model_ref: &str,
    model: String,
    target: Target,
    guard: ActivityGuard,
) -> Result<Response, AppError> {
    // llama-server ignores `suffix` on this route, so the model would never
    // see the text after the cursor. Other engines and providers may use it.
    if llama_path == "/v1/completions"
        && req["suffix"].as_str().is_some_and(|s| !s.is_empty())
        && local_engine(state, &target).await == Some(Engine::LlamaServer)
    {
        guard.release_idle();
        return Err(AppError::status(
            StatusCode::BAD_REQUEST,
            "suffix is not supported on /v1/completions for this model, so it would be ignored",
        ));
    }
    // OpenClaw reads any difference as a reroute; llama-server answers
    // with its own model path.
    let reply_model = model_ref.to_string();
    let (mut req, target, activity, _) =
        prepare_openai_request(state, req, model, target, guard).await?;
    if let Some(refusal) = unsupported_on_wire(&target, llama_path) {
        drop(activity);
        return Ok(refusal);
    }
    if llama_path == RESPONSES_ROUTE && target.is_remote() {
        strip_llama_fields(&mut req);
        return remote_responses(
            &state.0.client,
            &target,
            headers,
            req,
            websearch::available(state, headers),
            activity,
            reply_model,
        )
        .await;
    }
    if llama_path == CHAT_COMPLETIONS_ROUTE && target.is_anthropic() {
        // The translated reply names the model it is given.
        let upstream = send_chat_completion(&state.0.client, &target, &req, &reply_model).await?;
        return Ok(relay_chat_upstream(upstream, activity));
    }
    // A local engine gets a chat completion: llama-server's own Responses
    // route breaks clients that follow the API strictly, and mlx_lm.server
    // has none. A peer translates for its own engine, unless this daemon runs
    // the request's web searches.
    let searching = if llama_path == RESPONSES_ROUTE {
        Searching::of(
            websearch::available(state, headers),
            Dialect::Responses,
            &req,
        )?
    } else {
        None
    };
    if llama_path == RESPONSES_ROUTE && (searching.is_some() || matches!(target, Target::Local(_)))
    {
        let request = searching.as_ref().map_or(&req, Searching::request);
        let mut chat_req = local_chat_from_responses(state, &target, request).await?;
        apply_default_repeat_penalty(&mut chat_req);
        return relay_translated(
            &state.0.client,
            &target,
            &req,
            chat_req,
            searching,
            activity,
            reply_model,
        )
        .await;
    }
    if (llama_path == CHAT_COMPLETIONS_ROUTE || llama_path == "/v1/completions")
        && asks_for_usage(state, &target).await
    {
        super::usage::ask_for_stream_usage(&mut req);
    }
    match &target {
        Target::Remote(remote) if llama_path == CHAT_COMPLETIONS_ROUTE => {
            provider_compat(remote, &mut req)
        }
        Target::Remote(_) => strip_llama_fields(&mut req),
        _ => {
            apply_default_repeat_penalty(&mut req);
            if llama_path == CHAT_COMPLETIONS_ROUTE {
                refuse_image_links(state, &target, &req).await?;
                fit_chat_to_template(state, &target, &mut req).await;
            }
        }
    }
    let streaming = req.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let body = Bytes::from(serde_json::to_vec(&req).context("re-serialize OpenAI request body")?);
    let resp = if streaming {
        stream_rewriting_model(
            &state.0.client,
            &target,
            llama_path,
            headers,
            body,
            activity,
            reply_model,
        )
        .await
    } else {
        proxy_rewriting_model(
            &state.0.client,
            &target,
            llama_path,
            headers,
            body,
            activity,
            &reply_model,
        )
        .await
    }?;
    Ok(explain_missing_route(&target, llama_path, resp))
}

/// What llmman adds to a local chat completion: `reasoning_effort` in the
/// form the model's template reads, a thinking budget at `minimal` and `low`
/// where the template only turns thinking on or off, and one merged system
/// message.
async fn fit_chat_to_template(state: &AppState, target: &Target, req: &mut serde_json::Value) {
    let budget = if req.get("reasoning_effort").is_some() {
        effort_budget_for(state, target).await
    } else {
        None
    };
    let model = req
        .get("model")
        .and_then(|m| m.as_str())
        .unwrap_or_default()
        .to_string();
    let facts = Facts {
        budget,
        ..Facts::default()
    };
    apply_to_chat(req, &crate::reasoning::Target::local(&model), &facts);
    consolidate_chat_system_messages(req);
}

/// Refuses a chat with an image mlx-lm would fetch: it follows a link to any
/// host, this machine's own services too, and reads a reply of any size.
pub(super) async fn refuse_image_links(
    state: &AppState,
    target: &Target,
    chat_req: &serde_json::Value,
) -> Result<(), AppError> {
    if has_image_link(chat_req) && local_engine(state, target).await == Some(Engine::Mlx) {
        return Err(AppError::status(
            StatusCode::BAD_REQUEST,
            "mlx-lm takes an image only as a data: URL",
        ));
    }
    Ok(())
}

fn has_image_link(chat_req: &serde_json::Value) -> bool {
    let messages = chat_req["messages"].as_array().into_iter().flatten();
    let mut parts = messages.filter_map(|m| m["content"].as_array()).flatten();
    parts.any(|part| {
        [&part["image_url"], &part["image"]].iter().any(|image| {
            let url = image.as_str().or_else(|| image["url"].as_str());
            url.is_some_and(|url| !url.starts_with("data:"))
        })
    })
}

async fn local_chat_from_responses(
    state: &AppState,
    target: &Target,
    req: &serde_json::Value,
) -> Result<serde_json::Value, AppError> {
    let mut chat_req = translate_request(req)?;
    carry_engine_fields(req, &mut chat_req);
    refuse_image_links(state, target, &chat_req).await?;
    // A peer knows the template of the engine it runs, and fits the request.
    if matches!(target, Target::Local(_)) {
        fit_chat_to_template(state, target, &mut chat_req).await;
    }
    Ok(chat_req)
}

/// Whether a stream's usage has to be asked for. Not of llama-server
/// (a peer's too), whose `timings` report it unasked and which moves them
/// onto the usage chunk the client would then lose; nor of Cohere, which
/// refuses `stream_options`.
async fn asks_for_usage(state: &AppState, target: &Target) -> bool {
    match target {
        Target::Remote(remote) => !remote.refuses_stream_options(),
        Target::Local(_) => local_engine(state, target).await != Some(Engine::LlamaServer),
        Target::Peer(_) => false,
    }
}

/// OpenAI-passthrough for the routes that don't generate anything a
/// repeat penalty could apply to — embeddings, reranking, and the Responses
/// token-counting endpoint. Same model-loading/canonicalization as
/// `proxy_openai_generation` (see `resolve_openai_request`), minus the
/// `repeat_penalty` default. Neither route has a `stream` concept of
/// its own, so unlike that function this only ever needs `proxy` or
/// `proxy_rewriting_model` — never the streaming variant.
///
/// `/v1/embeddings` specifically gets two more checks around that:
/// `Engine::Mlx` is never started with `mlx_lm.server`'s own
/// `--embedding-model` flag (`spawn_mlx_server` has no way to know which
/// model a caller would even want for that), so its conditional
/// `/v1/embeddings` route is never registered there at all — forwarding
/// anyway would just surface its own bare, unexplained 404, so this
/// fails fast with [`mlx_embeddings_unsupported_response`] instead,
/// twice over:
///
///   1. Before `resolve_openai_request` (and so `ensure_model`) ever
///      runs, via [`would_use_mlx`]'s own cheap, spawn-free check —
///      covering the overwhelmingly common case of a model that's
///      already resolvable locally, so a repeated embeddings request
///      against it never pays for spawning `mlx_lm.server` and loading
///      however many GB of weights for a request that could never
///      succeed there anyway.
///   2. After, via `response_model_override` — the fallback for the one
///      case (1) can't cheaply rule out ahead of time: a model that
///      wasn't in the local store at all yet, so `ensure_model` above
///      just pulled and loaded it for the first (and, thanks to (1),
///      only ever) time, and it turned out to be `Engine::Mlx` after
///      all.
pub(super) async fn proxy_openai_passthrough(
    state: &AppState,
    headers: &HeaderMap,
    body: Bytes,
    llama_path: &str,
) -> Result<Response, AppError> {
    let embeddings = llama_path == "/v1/embeddings";
    if embeddings {
        if let Ok(peek) = serde_json::from_slice::<serde_json::Value>(&body) {
            if let Some(model_ref) = peek["model"].as_str() {
                // A provider-routed model is never an `Engine::Mlx` one —
                // it isn't local at all — so skip the whole check rather
                // than letting `would_use_mlx` do a pointless store lookup
                // against a reference that was never a store reference.
                if !crate::providers::is_remote_ref(model_ref) {
                    if let Some(canonical) = would_use_mlx(state, model_ref).await {
                        return Ok(mlx_embeddings_unsupported_response(&canonical));
                    }
                }
            }
        }
    }
    let task = if embeddings {
        Task::Embed
    } else {
        Task::Forward
    };
    let (req, target, activity, response_model_override) =
        resolve_openai_request(state, headers, body, task).await?;
    forward_openai_request(
        state,
        headers,
        req,
        target,
        activity,
        response_model_override,
        llama_path,
    )
    .await
}

/// [`proxy_openai_passthrough`] after the model is loaded: wire checks,
/// then the proxy. Split out for [`handle_openai_media`].
pub(super) async fn forward_openai_request(
    state: &AppState,
    headers: &HeaderMap,
    mut req: serde_json::Value,
    target: Target,
    activity: ActivityGuard,
    response_model_override: Option<String>,
    llama_path: &str,
) -> Result<Response, AppError> {
    let embeddings = llama_path == "/v1/embeddings";
    if let Some(refusal) = unsupported_on_wire(&target, llama_path) {
        drop(activity);
        return Ok(refusal);
    }
    // Count what `/v1/responses` generates from, so the count matches what
    // the request costs: with the search function offered, and on a local
    // engine as a chat completion.
    if llama_path == RESPONSES_INPUT_TOKENS_ROUTE && !target.is_remote() {
        let search = websearch::available(state, headers);
        if let Some(searching) = Searching::of(search, Dialect::Responses, &req)? {
            req = searching.request().clone();
        }
    }
    let llama_path =
        if llama_path == RESPONSES_INPUT_TOKENS_ROUTE && matches!(target, Target::Local(_)) {
            req = local_chat_from_responses(state, &target, &req).await?;
            CHAT_INPUT_TOKENS_ROUTE
        } else {
            llama_path
        };
    // `!target.is_remote()`, not just `response_model_override.is_some()`:
    // a remote target *always* sets that override (it addresses the model
    // by its own unprefixed id — see `backend_wire_model`), so without
    // this every provider-routed embeddings request would be rejected as
    // an MLX one. Only a local backend can actually be `Engine::Mlx`.
    if embeddings && !target.is_remote() {
        if let Some(canonical) = &response_model_override {
            drop(activity);
            return Ok(mlx_embeddings_unsupported_response(canonical));
        }
    }
    // A provider handles `dimensions` itself; llama-server (and maybe an
    // older peer) ignores it, so those vectors are cut here.
    let dimensions = (embeddings && !target.is_remote())
        .then(|| requested_dimensions(&req))
        .flatten();
    let body = Bytes::from(serde_json::to_vec(&req).context("re-serialize OpenAI request body")?);
    let resp = match (response_model_override, dimensions) {
        // Never remote, and a non-remote override was refused above (MLX),
        // so there is no model name to put back here.
        (_, Some(dims)) => {
            proxy_buffered(
                &state.0.client,
                &target,
                llama_path,
                headers,
                body,
                activity,
                |raw| apply_embedding_dimensions(raw, dims),
            )
            .await
        }
        (Some(canonical), None) => {
            proxy_rewriting_model(
                &state.0.client,
                &target,
                llama_path,
                headers,
                body,
                activity,
                &canonical,
            )
            .await
        }
        (None, None) => {
            proxy(
                &state.0.client,
                &target,
                llama_path,
                headers,
                body,
                activity,
            )
            .await
        }
    }?;
    // llama-server's 501 says to start it with `--reranking`. Every reranker
    // is (see `LlamaOptions::reranking`), so this model is not one.
    if llama_path == RERANK_ROUTE
        && matches!(target, Target::Local(_))
        && resp.status() == StatusCode::NOT_IMPLEMENTED
    {
        let model = req["model"].as_str().unwrap_or_default();
        let message = format!(
            "{model} is not a reranker; use one such as ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF"
        );
        return Err(AppError::status(StatusCode::BAD_REQUEST, message));
    }
    let resp = if embeddings && !target.is_remote() {
        if matches!(target, Target::Local(_)) && resp.status() == StatusCode::NOT_IMPLEMENTED {
            let model = req["model"].as_str().unwrap_or_default();
            return Ok(embedding_bad_request(not_embedding_model(model)));
        }
        explain_embedding_overflow(resp).await?
    } else {
        resp
    };
    // `/v1/responses/input_tokens` comes through here, and a provider
    // without the Responses API 404s it just the same.
    Ok(explain_missing_route(&target, llama_path, resp))
}

fn embedding_bad_request(message: String) -> Response {
    let error = serde_json::json!({
        "error": { "code": 400, "message": message, "type": "invalid_request_error" }
    });
    (StatusCode::BAD_REQUEST, Json(error)).into_response()
}

/// llama-server's 500 for an embeddings input past its batch (sized to the
/// context) as a 400, which clients do not retry. `/api/embed` truncates
/// instead; OpenAI answers a too-long input with a 400.
pub(super) async fn explain_embedding_overflow(resp: Response) -> Result<Response, AppError> {
    batch_overflow_as_400(resp, |text| {
        is_embedding_overflow(text).then(|| {
            let message = format!(
                "the input is longer than {} this model reads at once; shorten it",
                batch_size_limit(text)
            );
            embedding_bad_request(message)
        })
    })
    .await
}

/// llama-server's 500 for a prompt past its batch, as a 400 with a way out.
async fn explain_prompt_too_long(resp: Response) -> Result<Response, AppError> {
    batch_overflow_as_400(resp, |text| {
        text.contains("physical batch size").then(|| {
            let message = format!(
                "the text and questions are longer than {} this model reads at once; \
                 shorten them, or raise LLMMAN_CONTEXT_LENGTH",
                batch_size_limit(text)
            );
            AppError::status(StatusCode::BAD_REQUEST, message).into_response()
        })
    })
    .await
}

/// `resp` unless it is a 500 whose body `rewrite` turns into a 400.
async fn batch_overflow_as_400(
    resp: Response,
    rewrite: impl FnOnce(&str) -> Option<Response>,
) -> Result<Response, AppError> {
    if resp.status() != StatusCode::INTERNAL_SERVER_ERROR {
        return Ok(resp);
    }
    let (parts, body) = resp.into_parts();
    let body = axum::body::to_bytes(body, usize::MAX)
        .await
        .context("read inference backend response")?;
    Ok(rewrite(&String::from_utf8_lossy(&body))
        .unwrap_or_else(|| Response::from_parts(parts, Body::from(body))))
}

/// "the N tokens" from llama-server's "(current batch size: N)", else "what".
fn batch_size_limit(text: &str) -> String {
    let digits: String = text
        .split("current batch size: ")
        .nth(1)
        .unwrap_or_default()
        .chars()
        .take_while(char::is_ascii_digit)
        .collect();
    if digits.is_empty() {
        "what".into()
    } else {
        format!("the {digits} tokens")
    }
}

/// `dimensions` of an OpenAI embeddings request; absent, zero or not a
/// whole number is no request, as for `/api/embed`.
fn requested_dimensions(req: &serde_json::Value) -> Option<usize> {
    let dims = req.get("dimensions")?.as_u64().filter(|d| *d > 0)?;
    usize::try_from(dims).ok()
}

/// A `/v1/embeddings` response read only as far as its vectors. Typed
/// rather than `serde_json::Value` so a re-serialized `f32` keeps its
/// short form (`0.1`, not `0.10000000149011612`).
#[derive(serde::Deserialize, serde::Serialize)]
struct EmbeddingsBody {
    data: Vec<EmbeddingItem>,
    #[serde(flatten)]
    rest: serde_json::Map<String, serde_json::Value>,
}

#[derive(serde::Deserialize, serde::Serialize)]
struct EmbeddingItem {
    embedding: EmbeddingVector,
    #[serde(flatten)]
    rest: serde_json::Map<String, serde_json::Value>,
}

/// A list of numbers, or with `encoding_format: "base64"` (the OpenAI
/// SDKs' default) the same values as little-endian `f32` bytes.
#[derive(serde::Deserialize, serde::Serialize)]
#[serde(untagged)]
enum EmbeddingVector {
    Floats(Vec<f32>),
    Base64(String),
}

impl EmbeddingVector {
    /// Cuts the vector to `dims` values ([`truncate_embedding`]); whether
    /// it changed. A shorter vector, or base64 that is not whole `f32`s,
    /// is left alone.
    fn truncate(&mut self, dims: usize) -> Result<bool, AppError> {
        match self {
            EmbeddingVector::Floats(v) if v.len() > dims => {
                truncate_embedding(v, dims)?;
                Ok(true)
            }
            EmbeddingVector::Floats(_) => Ok(false),
            EmbeddingVector::Base64(encoded) => {
                let Some(mut v) = decode_f32s(encoded).filter(|v| v.len() > dims) else {
                    return Ok(false);
                };
                truncate_embedding(&mut v, dims)?;
                *encoded = encode_f32s(&v);
                Ok(true)
            }
        }
    }
}

/// `values` as base64 of their little-endian bytes.
pub(super) fn encode_f32s(values: &[f32]) -> String {
    use base64::Engine as _;
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

/// [`encode_f32s`] undone; `None` unless base64 of whole `f32`s.
pub(super) fn decode_f32s(encoded: &str) -> Option<Vec<f32>> {
    use base64::Engine as _;
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(encoded)
        .ok()?;
    let (chunks, rest) = bytes.as_chunks::<4>();
    rest.is_empty()
        .then(|| chunks.iter().map(|c| f32::from_le_bytes(*c)).collect())
}

/// `raw`, a `/v1/embeddings` response, with every vector cut to `dims`
/// and re-normalised, as `/api/embed` does. Anything that is not such a
/// response, or has no longer vector, goes back untouched; a non-finite
/// value is a 502, as there.
fn apply_embedding_dimensions(raw: &Bytes, dims: usize) -> Result<Bytes, AppError> {
    let Ok(mut body) = serde_json::from_slice::<EmbeddingsBody>(raw) else {
        return Ok(raw.clone());
    };
    let mut changed = false;
    for item in &mut body.data {
        changed |= item.embedding.truncate(dims)?;
    }
    if !changed {
        return Ok(raw.clone());
    }
    Ok(Bytes::from(
        serde_json::to_vec(&body).context("re-serialize embeddings response")?,
    ))
}

/// The clear, specific error [`proxy_openai_passthrough`] returns
/// instead of forwarding a `/v1/embeddings` request on to an
/// `Engine::Mlx` backend — see that function's own doc comment on why
/// that request could never succeed there anyway.
fn mlx_embeddings_unsupported_response(canonical_model: &str) -> Response {
    let body = serde_json::json!({
        "error": {
            "message": format!(
                "{canonical_model} is served by mlx_lm.server, which llmman never starts with \
                 --embedding-model — /v1/embeddings isn't supported for it; use a GGUF or \
                 vllm-served model for embeddings instead"
            ),
            "type": "invalid_request_error",
        }
    });
    (StatusCode::NOT_IMPLEMENTED, Json(body)).into_response()
}

pub(super) async fn handle_openai_chat(
    State(state): State<AppState>,
    headers: HeaderMap,
    Checked(body): Checked<Bytes>,
) -> Result<Response, AppError> {
    proxy_openai_generation(&state, &headers, body, "/v1/chat/completions").await
}

pub(super) async fn handle_openai_completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    Checked(body): Checked<Bytes>,
) -> Result<Response, AppError> {
    proxy_openai_generation(&state, &headers, body, "/v1/completions").await
}

pub(super) async fn handle_openai_embeddings(
    State(state): State<AppState>,
    headers: HeaderMap,
    Checked(body): Checked<Bytes>,
) -> Result<Response, AppError> {
    proxy_openai_passthrough(&state, &headers, body, "/v1/embeddings").await
}

/// llama-server's own route, for a reranker: `query`, `documents` and
/// `top_n` in, a `relevance_score` for each document out.
const RERANK_ROUTE: &str = "/v1/rerank";

pub(super) async fn handle_openai_rerank(
    State(state): State<AppState>,
    headers: HeaderMap,
    Checked(body): Checked<Bytes>,
) -> Result<Response, AppError> {
    proxy_openai_passthrough(&state, &headers, body, RERANK_ROUTE).await
}

// -- Decision models (/v1/systemone) -------------------------------------------

const SYSTEMONE_ROUTE: &str = "/v1/systemone";

/// A JSON object whose members pass through as written, in order: Clef
/// reads `questions` in the order given, and `answers` come back in it.
type Members = Ordered<Box<serde_json::value::RawValue>>;

fn member<T: serde::de::DeserializeOwned>(members: &Members, key: &str) -> Option<T> {
    serde_json::from_str(members.get(key)?.get()).ok()
}

fn raw_member(value: &impl serde::Serialize) -> Result<Box<serde_json::value::RawValue>, AppError> {
    Ok(serde_json::value::to_raw_value(value).context("encode a request member")?)
}

/// `/v1/systemone`: llama-server's route, plus what ollama's has: bare
/// base64 `images`, `keep_alive`, the client's own model name in the reply,
/// and a 400 (not a 500) for a text too long for one batch.
pub(super) async fn handle_openai_systemone(
    State(state): State<AppState>,
    headers: HeaderMap,
    Checked(body): Checked<Bytes>,
) -> Result<Response, AppError> {
    let mut req: Members = serde_json::from_slice(&body).map_err(|e| {
        AppError::status(
            StatusCode::BAD_REQUEST,
            format!("parse OpenAI request body: {e}"),
        )
    })?;
    let model_ref: String = member(&req, "model").unwrap_or_default();
    let keep_alive = resolve_keep_alive(&member(&req, "keep_alive"));
    if let Some(mut images) = member::<Vec<serde_json::Value>>(&req, "images") {
        for image in &mut images {
            if let Some(base64) = image.as_str() {
                *image = serde_json::Value::String(image_data_uri(base64));
            }
        }
        req.set("images", raw_member(&images)?);
    }

    let (model, target, guard) = ensure_model_for(
        &state,
        &model_ref,
        Some(&headers),
        LoadOptions::default(),
        Task::Forward,
    )
    .await?;
    let activity = begin_activity(guard, Some(keep_alive)).await;
    // A peer is another llmman and applies `keep_alive` itself.
    if !matches!(target, Target::Peer(_)) {
        req.remove("keep_alive");
    }
    req.set(
        "model",
        raw_member(&backend_wire_model(&state, &target, &model).await)?,
    );
    if let Some(refusal) = unsupported_on_wire(&target, SYSTEMONE_ROUTE) {
        drop(activity);
        return Ok(refusal);
    }
    let body = Bytes::from(serde_json::to_vec(&req).context("re-serialize the request")?);
    let resp = proxy_buffered(
        &state.0.client,
        &target,
        SYSTEMONE_ROUTE,
        &headers,
        body,
        activity,
        |raw| Ok(with_model(raw, &model_ref)),
    )
    .await?;
    explain_prompt_too_long(resp).await
}

/// `raw` with its `model` renamed in place; unchanged if it has none (an
/// error body) or is not an object.
fn with_model(raw: &Bytes, model: &str) -> Bytes {
    let renamed = serde_json::from_slice::<Members>(raw)
        .ok()
        .filter(|reply| reply.get("model").is_some())
        .and_then(|mut reply| {
            reply.set("model", serde_json::value::to_raw_value(model).ok()?);
            serde_json::to_vec(&reply).ok()
        });
    renamed.map_or_else(|| raw.clone(), Bytes::from)
}

// -- OpenAI media generation (/v1/images/generations, /v1/videos,
//    /v1/audio/speech) --------------------------------------------------------
//
// Pass-throughs to a diffusion model's backend (crate::mediagen::server),
// like handle_openai_embeddings — except for an `Engine::VllmOmni`
// backend; see omni_images and omni_videos.

pub(super) async fn handle_openai_images(
    State(state): State<AppState>,
    headers: HeaderMap,
    Checked(body): Checked<Bytes>,
) -> Result<Response, AppError> {
    handle_openai_media(&state, &headers, body, "/v1/images/generations").await
}

pub(super) async fn handle_openai_videos(
    State(state): State<AppState>,
    headers: HeaderMap,
    Checked(body): Checked<Bytes>,
) -> Result<Response, AppError> {
    handle_openai_media(&state, &headers, body, "/v1/videos").await
}

/// [`proxy_openai_passthrough`], but translated for a vLLM-Omni backend.
async fn handle_openai_media(
    state: &AppState,
    headers: &HeaderMap,
    body: Bytes,
    route: &str,
) -> Result<Response, AppError> {
    let (req, target, activity, override_) =
        resolve_openai_request(state, headers, body, Task::Forward).await?;
    if local_engine(state, &target).await == Some(Engine::VllmOmni) {
        return if route == "/v1/videos" {
            omni_videos(state, &target, req, activity).await
        } else {
            omni_images(state, &target, req, activity).await
        };
    }
    forward_openai_request(state, headers, req, target, activity, override_, route).await
}

/// The engine behind a [`Target::Local`]; see [`local_model`].
pub(super) async fn local_engine(state: &AppState, target: &Target) -> Option<Engine> {
    local_model(state, target, |m| m.process.engine()).await
}

/// `read` of the loaded model behind a [`Target::Local`]; `None` for
/// anything else, or a backend unloaded since `ensure_model` (the request
/// then fails on its own).
async fn local_model<T>(
    state: &AppState,
    target: &Target,
    read: impl FnOnce(&super::RunningModel) -> T,
) -> Option<T> {
    let Target::Local(port) = target else {
        return None;
    };
    let mgr = state.0.manager.lock().await;
    mgr.running.values().find(|m| m.port == *port).map(read)
}

// -- vLLM-Omni media dialect --------------------------------------------------
//
// `llmman run` and crate::mediagen speak llama-server's image API
// (`width`/`height`/`steps`/`cfg_scale`, streamed `image_generation.*`
// events, a synchronous `/v1/videos` job with a `content_url`). vLLM-Omni
// speaks OpenAI's (`size`, `num_inference_steps`, `guidance_scale`, no
// image streaming, a multipart asynchronous `/v1/videos`). Fields a
// client did not send are not invented — the model's defaults apply.

/// llama-server image fields renamed to vLLM-Omni's; `stream` removed and
/// returned (vLLM-Omni's text-to-image does not stream). `Err` names a
/// request that cannot be expressed: one dimension without the other
/// (llama-server fills in a default; vLLM-Omni's `size` needs both).
fn omni_image_request(mut req: serde_json::Value) -> Result<(serde_json::Value, bool), String> {
    let stream = req["stream"].as_bool().unwrap_or(false);
    let Some(obj) = req.as_object_mut() else {
        return Ok((req, stream));
    };
    obj.shift_remove("stream");
    let dim = |v: Option<serde_json::Value>| v.and_then(|v| v.as_u64()).filter(|n| *n > 0);
    let (width, height) = (
        dim(obj.shift_remove("width")),
        dim(obj.shift_remove("height")),
    );
    match (width, height) {
        (Some(w), Some(h)) if !obj.contains_key("size") => {
            obj.insert("size".into(), serde_json::json!(format!("{w}x{h}")));
        }
        (Some(_), None) | (None, Some(_)) => {
            return Err("vLLM-Omni needs both width and height, or neither".into());
        }
        _ => {}
    }
    for (llama, omni) in [
        ("steps", "num_inference_steps"),
        ("cfg_scale", "guidance_scale"),
    ] {
        if let Some(v) = obj.shift_remove(llama) {
            if !obj.contains_key(omni) && v.as_f64().is_some_and(|n| n > 0.0) {
                obj.insert(omni.into(), v);
            }
        }
    }
    if !obj.contains_key("response_format") {
        obj.insert("response_format".into(), "b64_json".into());
    }
    Ok((req, stream))
}

/// `POST /v1/images/generations` on a vLLM-Omni backend. A streaming
/// client gets one `image_generation.completed` event per image; a
/// non-streaming one gets vLLM-Omni's response as is.
async fn omni_images(
    state: &AppState,
    target: &Target,
    req: serde_json::Value,
    activity: ActivityGuard,
) -> Result<Response, AppError> {
    let (req, stream) = match omni_image_request(req) {
        Ok(ok) => ok,
        Err(m) => {
            drop(activity);
            return Err(AppError::status(StatusCode::BAD_REQUEST, m));
        }
    };
    let resp = state
        .0
        .client
        .post(target.url("/v1/images/generations"))
        .json(&req)
        .send()
        .await
        .with_context(|| format!("proxy request to {}", target.describe()))?;
    if !stream || !resp.status().is_success() {
        return Ok(relay(resp, activity));
    }
    let body: serde_json::Value = resp
        .json()
        .await
        .context("decode vllm-omni image response")?;
    let created = body["created"]
        .as_i64()
        .unwrap_or_else(|| chrono::Utc::now().timestamp());
    let mut events = String::new();
    for image in body["data"].as_array().into_iter().flatten() {
        let ev = serde_json::json!({
            "type": "image_generation.completed",
            "b64_json": image["b64_json"],
            "revised_prompt": image["revised_prompt"],
            "created_at": created,
        });
        events.push_str(&format!("data: {ev}\n\n"));
    }
    drop(activity);
    Ok(Response::builder()
        .status(StatusCode::OK)
        .header("content-type", "text/event-stream")
        .header("cache-control", "no-cache")
        .body(Body::from(events))
        .context("build image event stream")?)
}

/// Form fields for vLLM-Omni's `/v1/videos` from a JSON body: llama-server
/// names renamed (`steps`, `cfg_scale`, `frames`, `audio`), fractional
/// `seconds` rounded to the whole seconds it takes, everything else by
/// name (objects as JSON text, which is how it reads `extra_params`).
fn omni_video_fields(req: &serde_json::Value) -> Vec<(String, String)> {
    let Some(obj) = req.as_object() else {
        return Vec::new();
    };
    let renamed = |name: &str| match name {
        "steps" => Some("num_inference_steps"),
        "cfg_scale" => Some("guidance_scale"),
        "frames" => Some("num_frames"),
        "audio" => Some("generate_sound"),
        _ => None,
    };
    let text = |value: &serde_json::Value| match value {
        serde_json::Value::String(s) => Some(s.clone()),
        serde_json::Value::Null => None,
        other => Some(other.to_string()),
    };
    let mut fields: Vec<(String, String)> = Vec::new();
    // Native names first, so an explicit one wins over its alias.
    for (name, value) in obj {
        if matches!(name.as_str(), "stream" | "response_format") || renamed(name).is_some() {
            continue;
        }
        let value = if name == "seconds" {
            match value.as_f64().or_else(|| value.as_str()?.parse().ok()) {
                Some(s) if s > 0.0 => {
                    serde_json::Value::String((s.round().max(1.0) as u64).to_string())
                }
                _ => continue,
            }
        } else {
            value.clone()
        };
        if let Some(text) = text(&value) {
            fields.push((name.clone(), text));
        }
    }
    for (name, value) in obj {
        let Some(native) = renamed(name) else {
            continue;
        };
        if fields.iter().any(|(existing, _)| existing == native) {
            continue;
        }
        if let Some(text) = text(value) {
            fields.push((native.to_string(), text));
        }
    }
    fields
}

/// A `multipart/form-data` body of text fields and its `content-type`.
/// Both come from the caller: a name that is not a plain identifier is
/// dropped (it would be written into a header), and the boundary is
/// re-salted until no value contains it.
fn multipart_form(fields: &[(String, String)]) -> (Vec<u8>, String) {
    let fields: Vec<&(String, String)> = fields
        .iter()
        .filter(|(name, _)| {
            !name.is_empty() && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
        })
        .collect();
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let boundary = (0u32..)
        .map(|salt| format!("----llmman{}{stamp:x}{salt:x}", std::process::id()))
        .find(|b| !fields.iter().any(|(_, v)| v.contains(b.as_str())))
        .unwrap_or_default();
    let mut body = Vec::new();
    for (name, value) in fields {
        body.extend_from_slice(
            format!("--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n")
                .as_bytes(),
        );
        body.extend_from_slice(value.as_bytes());
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
    (body, format!("multipart/form-data; boundary={boundary}"))
}

/// How often [`omni_videos`] polls the job, and how long before it gives up.
const OMNI_VIDEO_POLL: Duration = Duration::from_secs(1);
const OMNI_VIDEO_MAX_WAIT: Duration = Duration::from_secs(60 * 60);

/// `POST /v1/videos` on a vLLM-Omni backend: submit the multipart job,
/// poll `GET /v1/videos/{id}` until `completed`/`failed`, answer with the
/// job plus the `content_url` [`handle_openai_video_get`] serves.
async fn omni_videos(
    state: &AppState,
    target: &Target,
    req: serde_json::Value,
    activity: ActivityGuard,
) -> Result<Response, AppError> {
    let (body, content_type) = multipart_form(&omni_video_fields(&req));
    let resp = state
        .0
        .client
        .post(target.url("/v1/videos"))
        .header("content-type", content_type)
        .body(body)
        .send()
        .await
        .with_context(|| format!("proxy request to {}", target.describe()))?;
    if !resp.status().is_success() {
        return Ok(relay(resp, activity));
    }
    let mut job: serde_json::Value = resp.json().await.context("decode vllm-omni video job")?;
    let id = job["id"]
        .as_str()
        .context("vllm-omni video job has no id")?
        .to_string();
    let poll_url = target.url(&format!("/v1/videos/{id}"));
    let deadline = Instant::now() + OMNI_VIDEO_MAX_WAIT;
    while !matches!(job["status"].as_str(), Some("completed" | "failed")) {
        if Instant::now() >= deadline {
            drop(activity);
            return Err(AppError::status(
                StatusCode::GATEWAY_TIMEOUT,
                format!("video job {id} did not finish within {OMNI_VIDEO_MAX_WAIT:?}"),
            ));
        }
        sleep(OMNI_VIDEO_POLL).await;
        let resp = state
            .0
            .client
            .get(&poll_url)
            .timeout(Duration::from_secs(30))
            .send()
            .await
            .with_context(|| format!("poll video job {id} on {}", target.describe()))?;
        // A failed job comes back as its own error status and JSON body.
        if !resp.status().is_success() {
            return Ok(relay(resp, activity));
        }
        job = resp.json().await.context("decode vllm-omni video job")?;
    }
    drop(activity);
    if job["status"] == "failed" {
        let message = job["error"]["message"]
            .as_str()
            .unwrap_or("video generation failed")
            .to_string();
        let body = serde_json::json!({
            "error": { "message": message, "type": "server_error" }
        });
        return Ok((StatusCode::INTERNAL_SERVER_ERROR, Json(body)).into_response());
    }
    job["content_url"] = serde_json::json!(format!("/v1/videos/{id}/content"));
    Ok(Json(job).into_response())
}

/// `GET /v1/videos/:id[/content]`: a completed video lives in the
/// backend that generated it, and the job id names no model — so this
/// asks every running local backend in turn and relays the first answer
/// that is not a 404, else the videos kept for workers unloaded for another
/// model (see the `media` module).
pub(super) async fn handle_openai_video_get(
    State(state): State<AppState>,
    axum::extract::OriginalUri(uri): axum::extract::OriginalUri,
) -> Result<Response, AppError> {
    // a worker handing its videos over is out of `running` before they are
    // in the stash: wait for it (the guard is dropped before the body streams)
    let _handover = state.0.video_handover.read().await;
    // the image and video workers are claimed while they answer, so none is
    // unloaded for another model mid-download
    let (ports, mut claims) = {
        let mut mgr = state.0.manager.lock().await;
        let ports: Vec<u16> = mgr.running.values().map(|m| m.port).collect();
        let claims: Vec<(u16, ActivityGuard)> = mgr
            .running
            .iter_mut()
            .filter(|(_, m)| m.media)
            .map(|(key, m)| {
                m.in_flight += 1;
                (m.port, ActivityGuard::for_runner(&state, key, m.runner_id))
            })
            .collect();
        (ports, claims)
    };
    let path = uri.path();
    // all backends at once, so one stalled backend does not delay the rest
    let probes = ports.into_iter().map(|port| {
        let send = state
            .0
            .client
            .get(format!("http://127.0.0.1:{port}{path}"))
            .timeout(Duration::from_secs(30))
            .send();
        async move { (port, send.await) }
    });
    let found = futures::future::join_all(probes)
        .await
        .into_iter()
        .find_map(|(port, r)| {
            r.ok()
                .filter(|r| r.status() != reqwest::StatusCode::NOT_FOUND)
                .map(|r| (port, r))
        });
    let claim = found.as_ref().and_then(|(port, _)| {
        let i = claims.iter().position(|(p, _)| p == port)?;
        Some(claims.swap_remove(i).1)
    });
    for (_, other) in claims {
        other.release_idle();
    }
    if let Some((_, resp)) = found {
        let status = resp.status();
        let mut builder = Response::builder().status(status);
        for name in ["content-type", "content-disposition"] {
            if let Some(v) = resp.headers().get(name) {
                builder = builder.header(name, v);
            }
        }
        let stream = resp.bytes_stream().map(move |item| {
            let _claim = &claim;
            item.map_err(|e| Box::new(e) as Box<dyn std::error::Error + Send + Sync>)
        });
        return Ok(builder
            .body(Body::from_stream(stream))
            .context("build video response")?);
    }
    // a video of a worker unloaded for another image or video model
    if let Some(resp) = super::media::stashed_response(&state, path) {
        return Ok(resp);
    }
    let body = serde_json::json!({
        "error": { "message": "video not found", "type": "not_found_error" }
    });
    Ok((StatusCode::NOT_FOUND, Json(body)).into_response())
}

pub(super) async fn handle_openai_speech(
    State(state): State<AppState>,
    headers: HeaderMap,
    Checked(body): Checked<Bytes>,
) -> Result<Response, AppError> {
    proxy_openai_passthrough(&state, &headers, body, "/v1/audio/speech").await
}

// -- OpenAI Audio Transcriptions API (/v1/audio/transcriptions) -------------
//
// llama-server has its own native implementation (requires the model to
// be loaded with mtmd audio support via a companion --mmproj — see
// ModelPath::mmproj), so this is a plain pass-through like
// handle_openai_responses. The request body is multipart/form-data, not
// JSON, so resolve_openai_request's "parse as JSON to find model" doesn't apply —
// multipart_text_field below extracts just the model field instead.

/// Axum's own default `DefaultBodyLimit` (2 MiB) is well under a typical
/// audio file's size — real recordings routinely run tens of MiB — so
/// both transcription routes below opt out of it in favor of this
/// higher cap instead of disabling it outright.
pub(super) const TRANSCRIPTION_BODY_LIMIT_BYTES: usize = 200 * 1024 * 1024;

/// A parser over a `multipart/form-data` `body`, with its boundary; `None`
/// if the request is not multipart or names no boundary.
pub(super) fn multipart_parser(
    body: &Bytes,
    headers: &HeaderMap,
) -> Option<(String, multer::Multipart<'static>)> {
    let content_type = headers.get("content-type")?.to_str().ok()?;
    let boundary = multer::parse_boundary(content_type).ok()?;
    // The body is already buffered: one chunk over a cheap `Bytes` clone.
    let chunk = body.clone();
    let stream = futures::stream::once(async { Ok::<_, std::io::Error>(chunk) });
    Some((boundary.clone(), multer::Multipart::new(stream, boundary)))
}

/// Extracts a top-level form field's text value from a
/// `multipart/form-data` body, or `None` if not multipart / no boundary /
/// field not found.
async fn multipart_text_field(
    body: &Bytes,
    headers: &HeaderMap,
    field_name: &str,
) -> Option<String> {
    let (_, mut multipart) = multipart_parser(body, headers)?;
    while let Ok(Some(field)) = multipart.next_field().await {
        if field.name() == Some(field_name) {
            return field.text().await.ok();
        }
    }
    None
}

/// What a transcription request with no `prompt` is asked. llama-server's
/// own stand-in ("Transcribe audio to text") makes Voxtral answer the
/// speech (llmmanorg/llmman#688); "...verbatim. Output only the
/// transcript." came back as `The transcript is: "..."`.
pub(super) const DEFAULT_TRANSCRIPTION_PROMPT: &str = "Transcribe the speech in this audio. Reply with only the words spoken, with no introduction, heading or quotation marks.";

/// Whether the client sent a non-blank `prompt`.
async fn has_prompt(body: &Bytes, headers: &HeaderMap) -> bool {
    multipart_text_field(body, headers, "prompt")
        .await
        .is_some_and(|p| !p.trim().is_empty())
}

/// `body` with `prompt` set, replacing any `prompt` part. `None` leaves
/// the request as it came: not multipart, or a part with headers other
/// than Content-Disposition and Content-Type. Rebuilt under the request's
/// own boundary, so its `content-type` stays right.
async fn multipart_with_prompt(body: &Bytes, headers: &HeaderMap, prompt: &str) -> Option<Bytes> {
    let (boundary, mut multipart) = multipart_parser(body, headers)?;
    let mut out = Vec::with_capacity(body.len() + prompt.len() + 256);
    while let Some(mut field) = multipart.next_field().await.ok()? {
        if field.name() == Some("prompt") {
            continue;
        }
        if (field.headers().keys()).any(|k| k != "content-disposition" && k != "content-type") {
            return None;
        }
        let disposition = field.headers().get("content-disposition")?.clone();
        let part_type = field.headers().get("content-type").cloned();
        out.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: ").as_bytes());
        out.extend_from_slice(disposition.as_bytes());
        if let Some(part_type) = part_type {
            out.extend_from_slice(b"\r\nContent-Type: ");
            out.extend_from_slice(part_type.as_bytes());
        }
        out.extend_from_slice(b"\r\n\r\n");
        // Chunk by chunk, not `bytes()`: that would hold a second copy of the audio.
        while let Some(chunk) = field.chunk().await.ok()? {
            out.extend_from_slice(&chunk);
        }
        out.extend_from_slice(b"\r\n");
    }
    out.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\n{prompt}\r\n--{boundary}--\r\n"
        )
        .as_bytes(),
    );
    Some(Bytes::from(out))
}

/// llama.cpp's own `is_lfm2_template`.
fn is_lfm2_template(template: &str) -> bool {
    template.contains("<|tool_list_start|>") && template.contains("<|tool_list_end|>")
}

/// `body` with [`DEFAULT_TRANSCRIPTION_PROMPT`] filled in if the client sent
/// no prompt. Only for a llama-server: vLLM's Whisper reads `prompt` as the
/// text before the clip, a peer applies its own, and an LFM2 model's
/// preset (system "Perform ASR.", empty user turn) would be displaced by
/// one. The body is rebuilt last, so a request that stays as it came is
/// never copied.
async fn with_default_transcription_prompt(
    state: &AppState,
    target: &Target,
    headers: &HeaderMap,
    body: Bytes,
) -> Bytes {
    let Target::Local(port) = target else {
        return body;
    };
    if local_engine(state, target).await != Some(Engine::LlamaServer)
        || has_prompt(&body, headers).await
    {
        return body;
    }
    // Short: /props is loopback, and an unreadable one leaves the request alone.
    let props = backend_json(&state.0.client, *port, "/props", Duration::from_secs(1)).await;
    let Ok(props) = props else {
        return body;
    };
    if props["chat_template"]
        .as_str()
        .is_some_and(is_lfm2_template)
    {
        return body;
    }
    multipart_with_prompt(&body, headers, DEFAULT_TRANSCRIPTION_PROMPT)
        .await
        .unwrap_or(body)
}

pub(super) async fn handle_openai_transcriptions(
    State(state): State<AppState>,
    headers: HeaderMap,
    Checked(body): Checked<Bytes>,
) -> Result<Response, AppError> {
    proxy_multipart(
        &state,
        &headers,
        body,
        &LocalRoute {
            path: "/v1/audio/transcriptions",
            what: "transcription",
            hint: "use a locally served model with audio support",
            default_prompt: true,
        },
    )
    .await
}

/// `POST /v1/audio/translations`: served only by the Nemotron Transcribe worker
/// (`target_language`, English by default); any other model gets a 404.
pub(super) async fn handle_openai_translations(
    State(state): State<AppState>,
    headers: HeaderMap,
    Checked(body): Checked<Bytes>,
) -> Result<Response, AppError> {
    const ROUTE: LocalRoute = LocalRoute {
        path: "/v1/audio/translations",
        what: "translation",
        hint: "use a locally served speech model",
        default_prompt: false,
    };
    let Some(model) = multipart_text_field(&body, &headers, "model")
        .await
        .filter(|m| !m.is_empty())
    else {
        return Err(AppError::status(
            StatusCode::BAD_REQUEST,
            "translation request is missing a required \"model\" form field".to_string(),
        ));
    };
    let model = route_model(&headers, &model, &ROUTE)?;
    let (_, target, guard) = ensure_model(&state, &model, Some(&headers), None).await?;
    // a peer validates the model itself
    let peer = matches!(target, Target::Peer(_));
    if !peer && local_engine(&state, &target).await != Some(Engine::Speech) {
        guard.release_idle();
        return Err(AppError::status(
            StatusCode::NOT_FOUND,
            format!("{model} does not translate speech"),
        ));
    }
    let activity = begin_activity(guard, None).await;
    proxy(
        &state.0.client,
        &target,
        ROUTE.path,
        &headers,
        body,
        activity,
    )
    .await
}

/// A route llama-server has and a provider does not.
pub(super) struct LocalRoute {
    /// The route on the backend, and here.
    pub(super) path: &'static str,
    /// What the request is, for messages.
    pub(super) what: &'static str,
    /// What to use instead of a provider's model.
    pub(super) hint: &'static str,
    /// Whether a request with no `prompt` gets [`DEFAULT_TRANSCRIPTION_PROMPT`].
    pub(super) default_prompt: bool,
}

/// `POST /tts`: llama-server's own text to speech. It takes more than
/// `/v1/audio/speech`: `voice`, `lang`, `n_predict`, `stream`, raw PCM and a
/// reference clip to clone a voice from (`speaker_ref_b64`, or a multipart
/// `speaker_ref`). JSON is passed through like `/v1/audio/speech`; multipart
/// is routed by its `model` field.
pub(super) async fn handle_tts(
    State(state): State<AppState>,
    headers: HeaderMap,
    Checked(body): Checked<Bytes>,
) -> Result<Response, AppError> {
    const TTS: LocalRoute = LocalRoute {
        path: "/tts",
        what: "text-to-speech",
        hint: "use a locally served text-to-speech model",
        default_prompt: false,
    };
    let multipart = headers
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.to_ascii_lowercase().starts_with("multipart/form-data"));
    if multipart {
        return proxy_multipart(&state, &headers, body, &TTS).await;
    }
    let req = parse_openai_request(&body)?;
    let model = route_model(&headers, req["model"].as_str().unwrap_or(""), &TTS)?;
    let (model, target, guard) = ensure_model_for(
        &state,
        &model,
        Some(&headers),
        LoadOptions::default(),
        Task::Forward,
    )
    .await?;
    let (req, target, activity, response_model_override) =
        prepare_openai_request(&state, req, model, target, guard).await?;
    forward_openai_request(
        &state,
        &headers,
        req,
        target,
        activity,
        response_model_override,
        TTS.path,
    )
    .await
}

/// `POST /infill`: llama-server's fill-in-the-middle completion, which editor
/// plugins such as llama.vim send the text around the cursor to. Relayed as it
/// came but for the model name, streamed or not, and so is llama-server's
/// answer, its error for a model without fill-in-the-middle tokens included.
pub(super) async fn handle_infill(
    State(state): State<AppState>,
    mut headers: HeaderMap,
    Checked(body): Checked<Bytes>,
) -> Result<Response, AppError> {
    const INFILL: LocalRoute = LocalRoute {
        path: "/infill",
        what: "infill",
        hint: INFILL_NEEDS,
        default_prompt: false,
    };
    // A replica load comes through `/api/generate`; on `/infill` the header
    // would only skip the checks below.
    headers.remove(aggregation::REPLICA);
    let req = parse_openai_request(&body)?;
    let model_ref = req["model"].as_str().unwrap_or("");
    // Before any credential is looked up.
    if crate::providers::is_remote_ref(model_ref) {
        return Err(infill_unsupported(model_ref));
    }
    // A hybrid pair pinned to its cloud half.
    if let Some(pair) = crate::hybrid::split_ref(model_ref) {
        if matches!(
            request_pin(Some(&headers))?,
            Some(crate::hybrid::Side::Cloud)
        ) {
            return Err(infill_unsupported(&pair.remote_ref()));
        }
    }
    let model = route_model(&headers, model_ref, &INFILL)?;
    let opts = LoadOptions {
        session: aggregation::body_session(&state, &headers, &req),
        ..LoadOptions::default()
    };
    // A speech model, or a cold one another engine would serve, is refused
    // there, before it is loaded.
    let (model, target, guard) =
        ensure_model_for(&state, &model, Some(&headers), opts, Task::Infill).await?;
    // A peer judges for itself.
    let peer = matches!(target, Target::Peer(_));
    // A diffusion model's mediagen worker is also a llama-server process,
    // but has no `/infill`.
    let llama_server = local_model(&state, &target, |m| {
        m.process.engine() == Engine::LlamaServer && !m.media
    })
    .await
    .unwrap_or(false);
    if !peer && !llama_server {
        guard.release_idle();
        return Err(infill_unsupported(&model));
    }
    let (req, target, activity, response_model_override) =
        prepare_openai_request(&state, req, model, target, guard).await?;
    forward_openai_request(
        &state,
        &headers,
        req,
        target,
        activity,
        response_model_override,
        INFILL.path,
    )
    .await
}

const INFILL_NEEDS: &str = "/infill needs a GGUF model served by llama-server";

/// The 501 for `/infill` to a model another engine or a provider serves.
pub(super) fn infill_unsupported(model: &str) -> AppError {
    AppError::status(
        StatusCode::NOT_IMPLEMENTED,
        format!("{model} is not served by llama-server: {INFILL_NEEDS}"),
    )
}

/// The 400 for a request to `path` that names a provider's model.
pub(super) fn provider_refusal(path: &str, hint: &str) -> AppError {
    AppError::status(
        StatusCode::BAD_REQUEST,
        format!("llmman does not route {path} to a provider: {hint}"),
    )
}

/// `model` as `route` serves it: a hybrid pair takes its local half whatever
/// the request's size, and a provider is refused in llmman's own words (these
/// bodies are relayed as they came, so it would be handed a reference it has
/// never heard of).
pub(super) fn route_model(
    headers: &HeaderMap,
    model: &str,
    route: &LocalRoute,
) -> Result<String, AppError> {
    let model = match crate::hybrid::split_ref(model) {
        Some(pair) => {
            let side = match request_pin(Some(headers))? {
                Some(crate::hybrid::Side::Cloud) => crate::hybrid::Side::Cloud,
                _ => crate::hybrid::Side::Local,
            };
            eprintln!(
                "[llmman] hybrid {:?} + {:?} -> {} ({})",
                pair.local,
                pair.remote_ref(),
                side.as_str(),
                route.what
            );
            pair.side_ref(side)
        }
        None => model.to_string(),
    };
    if crate::providers::is_remote_ref(&model) {
        return Err(provider_refusal(route.path, route.hint));
    }
    Ok(model)
}

/// A `multipart/form-data` request for `route`, relayed untouched (but for the
/// default transcription prompt) to the backend of the model its `model` field
/// names.
async fn proxy_multipart(
    state: &AppState,
    headers: &HeaderMap,
    body: Bytes,
    route: &LocalRoute,
) -> Result<Response, AppError> {
    let Some(model) = multipart_text_field(&body, headers, "model")
        .await
        .filter(|m| !m.is_empty())
    else {
        return Err(AppError::status(
            StatusCode::BAD_REQUEST,
            format!(
                "{} request is missing a required \"model\" form field",
                route.what
            ),
        ));
    };
    let model = route_model(headers, &model, route)?;
    let (_, target, guard) = ensure_model(state, &model, Some(headers), None).await?;
    // No `keep_alive` field on this API surface either — see
    // resolve_openai_request's own comment on the same choice.
    let activity = begin_activity(guard, None).await;
    let body = if route.default_prompt {
        with_default_transcription_prompt(state, &target, headers, body).await
    } else {
        body
    };
    proxy(
        &state.0.client,
        &target,
        route.path,
        headers,
        body,
        activity,
    )
    .await
}

#[cfg(test)]
mod tests {
    use super::super::test_support::{multipart_parts, multipart_upload, BOUNDARY};
    use super::*;

    fn embeddings_response(embedding: serde_json::Value) -> Bytes {
        Bytes::from(
            serde_json::to_vec(&serde_json::json!({
                "object": "list",
                "model": "/models/abc",
                "data": [{ "object": "embedding", "index": 0, "embedding": embedding }],
                "usage": { "prompt_tokens": 2, "total_tokens": 2 },
            }))
            .unwrap(),
        )
    }

    /// `[3, 4, 12]` cut to two is `[0.6, 0.8]`; the rest of the body is
    /// untouched and the floats keep their short spelling.
    #[test]
    fn dimensions_cut_each_vector_and_renormalise_it() {
        let raw = embeddings_response(serde_json::json!([3.0, 4.0, 12.0]));
        let out = apply_embedding_dimensions(&raw, 2).unwrap();
        let text = std::str::from_utf8(&out).unwrap();
        assert!(text.contains("[0.6,0.8]"), "{text}");
        let body: serde_json::Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(body["data"][0]["embedding"], serde_json::json!([0.6, 0.8]));
        assert_eq!(body["data"][0]["index"], 0);
        assert_eq!(body["data"][0]["object"], "embedding");
        assert_eq!(body["usage"]["prompt_tokens"], 2);
        assert_eq!(body["object"], "list");
        assert_eq!(body["model"], "/models/abc");
    }

    /// The OpenAI SDKs ask for base64 unless told otherwise.
    #[test]
    fn dimensions_cut_a_base64_vector_too() {
        let raw = embeddings_response(serde_json::json!(encode_f32s(&[3.0, 4.0, 12.0])));
        let out = apply_embedding_dimensions(&raw, 2).unwrap();
        let body: serde_json::Value = serde_json::from_slice(&out).unwrap();
        let encoded = body["data"][0]["embedding"].as_str().unwrap();
        assert_eq!(decode_f32s(encoded).unwrap(), [0.6, 0.8]);
    }

    /// Nothing to cut, or not an embeddings response: bytes unchanged.
    #[test]
    fn dimensions_leave_everything_else_untouched() {
        let raw = embeddings_response(serde_json::json!([3.0, 4.0, 12.0]));
        for dims in [3, 4, 768] {
            assert_eq!(apply_embedding_dimensions(&raw, dims).unwrap(), raw);
        }
        let short = embeddings_response(serde_json::json!(encode_f32s(&[3.0, 4.0])));
        assert_eq!(apply_embedding_dimensions(&short, 2).unwrap(), short);
        // Five bytes are not whole `f32`s.
        let not_f32s = embeddings_response(serde_json::json!("AAAAAAA="));
        assert_eq!(apply_embedding_dimensions(&not_f32s, 1).unwrap(), not_f32s);
        let not_base64 = embeddings_response(serde_json::json!("%%%"));
        assert_eq!(
            apply_embedding_dimensions(&not_base64, 1).unwrap(),
            not_base64
        );
        for body in [
            Bytes::from_static(br#"{"error":{"message":"input too large"}}"#),
            Bytes::from_static(b"not json"),
            Bytes::new(),
        ] {
            assert_eq!(apply_embedding_dimensions(&body, 2).unwrap(), body);
        }
    }

    /// A NaN cannot be normalised: a 502, as for `/api/embed`.
    #[test]
    fn dimensions_refuse_a_vector_that_is_not_finite() {
        let raw = embeddings_response(serde_json::json!(encode_f32s(&[f32::NAN, 4.0, 12.0])));
        let err = apply_embedding_dimensions(&raw, 2).unwrap_err();
        assert_eq!(err.1, StatusCode::BAD_GATEWAY);
    }

    #[test]
    fn dimensions_are_a_positive_whole_number() {
        let asked = |dimensions: serde_json::Value| {
            requested_dimensions(&serde_json::json!({ "model": "m", "dimensions": dimensions }))
        };
        assert_eq!(asked(serde_json::json!(256)), Some(256));
        for not_a_request in [
            serde_json::json!(0),
            serde_json::json!(-1),
            serde_json::json!(256.5),
            serde_json::json!("256"),
            serde_json::Value::Null,
        ] {
            assert_eq!(asked(not_a_request.clone()), None, "{not_a_request}");
        }
        assert_eq!(
            requested_dimensions(&serde_json::json!({ "model": "m" })),
            None
        );
    }

    /// [`multipart_upload`] of text fields only.
    fn multipart_body(fields: &[(&str, &str)]) -> (Bytes, HeaderMap) {
        let parts: Vec<_> = fields
            .iter()
            .map(|(name, value)| (*name, None, value.as_bytes()))
            .collect();
        multipart_upload(&parts)
    }

    #[tokio::test]
    async fn multipart_text_field_finds_a_named_field_among_several() {
        let (body, headers) = multipart_body(&[
            ("language", "en"),
            ("model", "docker.io/ai/whisper:latest"),
            ("response_format", "json"),
        ]);
        assert_eq!(
            multipart_text_field(&body, &headers, "model").await,
            Some("docker.io/ai/whisper:latest".to_string())
        );
        assert_eq!(
            multipart_text_field(&body, &headers, "language").await,
            Some("en".to_string())
        );
    }

    #[tokio::test]
    async fn multipart_text_field_leaves_the_original_body_untouched() {
        // Regression: multipart_text_field parses a *clone* of the body
        // for the field it wants — the original `Bytes` handed to
        // `proxy` afterward must still be the exact, complete multipart
        // payload (file bytes included), not something already partially
        // consumed by this lookup.
        let (body, headers) = multipart_body(&[("model", "m"), ("prompt", "hello")]);
        let before = body.clone();
        let _ = multipart_text_field(&body, &headers, "model").await;
        assert_eq!(body, before);
    }

    #[tokio::test]
    async fn multipart_text_field_is_none_for_a_missing_field_or_non_multipart_body() {
        let (body, headers) = multipart_body(&[("language", "en")]);
        assert_eq!(multipart_text_field(&body, &headers, "model").await, None);

        let plain_body = Bytes::from_static(b"{\"model\":\"m\"}");
        let mut json_headers = HeaderMap::new();
        json_headers.insert("content-type", "application/json".parse().unwrap());
        assert_eq!(
            multipart_text_field(&plain_body, &json_headers, "model").await,
            None
        );

        // No content-type header at all.
        assert_eq!(
            multipart_text_field(&plain_body, &HeaderMap::new(), "model").await,
            None
        );
    }

    /// Regression test for the second CodeRabbit finding in review:
    /// `/v1/embeddings` against an `Engine::Mlx` backend must
    /// fail fast with a clear reason (not a bare, unexplained 404 from
    /// forwarding to `mlx_lm.server`, which never gets a
    /// `--embedding-model` from `spawn_mlx_server` — see
    /// `proxy_openai_passthrough`'s own doc comment).
    #[tokio::test]
    async fn mlx_embeddings_unsupported_response_explains_why_and_names_the_model() {
        let resp = mlx_embeddings_unsupported_response("gemma4:latest");
        assert_eq!(resp.status(), StatusCode::NOT_IMPLEMENTED);
        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
        let message = value["error"]["message"].as_str().unwrap();
        assert!(message.contains("gemma4:latest"));
        assert!(message.contains("mlx_lm.server"));
        assert!(message.contains("/v1/embeddings"));
    }

    #[test]
    fn omni_image_request_translates_llama_server_fields() {
        // what `llmman run` (crate::imagegen) sends
        let req = serde_json::json!({
            "model": "nvidia/Cosmos3-Edge",
            "prompt": "a manatee",
            "stream": true,
            "response_format": "b64_json",
            "width": 640,
            "height": 480,
            "steps": 8,
            "seed": 42,
            "cfg_scale": 5.0,
            "negative_prompt": "blurry"
        });
        let (out, stream) = omni_image_request(req).unwrap();
        assert!(stream);
        let kept: Vec<_> = out.as_object().unwrap().keys().take(5).collect();
        assert_eq!(
            kept,
            [
                "model",
                "prompt",
                "response_format",
                "seed",
                "negative_prompt"
            ]
        );
        assert_eq!(
            out,
            serde_json::json!({
                "model": "nvidia/Cosmos3-Edge",
                "prompt": "a manatee",
                "response_format": "b64_json",
                "size": "640x480",
                "num_inference_steps": 8,
                "seed": 42,
                "guidance_scale": 5.0,
                "negative_prompt": "blurry"
            })
        );
    }

    #[test]
    fn omni_image_request_leaves_a_native_request_alone_and_invents_nothing() {
        // A vLLM-Omni-dialect client: nothing renamed, nothing added but
        // the response format, and no size when none was asked for (the
        // model's own default is the one that works for Cosmos3-Edge).
        let req = serde_json::json!({
            "model": "m", "prompt": "p", "size": "1024x1024",
            "num_inference_steps": 50, "guidance_scale": 7.0
        });
        let (out, stream) = omni_image_request(req.clone()).unwrap();
        assert!(!stream);
        let mut expected = req;
        expected["response_format"] = "b64_json".into();
        assert_eq!(out, expected);
        let (out, _) =
            omni_image_request(serde_json::json!({"model": "m", "prompt": "p"})).unwrap();
        assert!(out.get("size").is_none());
        assert!(out.get("num_inference_steps").is_none());
        // zero means "model default", as it does for llama-server
        let (out, _) = omni_image_request(
            serde_json::json!({"prompt": "p", "width": 0, "height": 0, "steps": 0}),
        )
        .unwrap();
        assert!(out.get("size").is_none());
        assert!(out.get("num_inference_steps").is_none());
        // an explicit native field wins over a translated one
        let (out, _) = omni_image_request(
            serde_json::json!({"prompt": "p", "steps": 8, "num_inference_steps": 30}),
        )
        .unwrap();
        assert_eq!(out["num_inference_steps"], 30);
        // one dimension without the other cannot be expressed as a `size`
        let err = omni_image_request(serde_json::json!({"prompt": "p", "width": 768})).unwrap_err();
        assert!(err.contains("both width and height"), "{err}");
    }

    #[test]
    fn omni_video_fields_translate_and_round_seconds() {
        let req = serde_json::json!({
            "model": "nvidia/Cosmos3-Edge",
            "prompt": "waves",
            "stream": false,
            "seconds": 2.4,
            "fps": 24,
            "steps": 20,
            "cfg_scale": 5.0,
            "audio": false,
            "seed": 7,
            "extra_params": {"guardrails": false}
        });
        let fields: std::collections::HashMap<String, String> =
            omni_video_fields(&req).into_iter().collect();
        assert_eq!(fields["model"], "nvidia/Cosmos3-Edge");
        assert_eq!(fields["prompt"], "waves");
        assert_eq!(fields["seconds"], "2", "SecondStr is a whole number");
        assert_eq!(fields["fps"], "24");
        assert_eq!(fields["num_inference_steps"], "20");
        assert_eq!(fields["guidance_scale"], "5.0");
        assert_eq!(fields["generate_sound"], "false");
        assert_eq!(fields["seed"], "7");
        assert_eq!(fields["extra_params"], r#"{"guardrails":false}"#);
        assert!(!fields.contains_key("stream"));
        assert!(!fields.contains_key("steps"));
        // sub-second clips round up to one second, not zero
        let fields: std::collections::HashMap<String, String> =
            omni_video_fields(&serde_json::json!({"prompt": "p", "seconds": 0.3}))
                .into_iter()
                .collect();
        assert_eq!(fields["seconds"], "1");
        // `frames` is llama-server's name for num_frames; a native one wins
        let fields: std::collections::HashMap<String, String> =
            omni_video_fields(&serde_json::json!({"prompt": "p", "frames": 33, "num_frames": 49}))
                .into_iter()
                .collect();
        assert_eq!(fields["num_frames"], "49");
    }

    #[test]
    fn multipart_form_is_well_formed_and_readable_back() {
        let fields = vec![
            ("model".to_string(), "m".to_string()),
            ("prompt".to_string(), "a b\r\nc".to_string()),
        ];
        let (body, content_type) = multipart_form(&fields);
        let boundary = content_type
            .strip_prefix("multipart/form-data; boundary=")
            .unwrap();
        let text = String::from_utf8(body.clone()).unwrap();
        assert!(text.starts_with(&format!("--{boundary}\r\n")));
        assert!(text.ends_with(&format!("--{boundary}--\r\n")));
        // a name that is not an identifier would land in a header: dropped
        let (filtered, _) = multipart_form(&[
            ("ok_1".to_string(), "v".to_string()),
            ("bad\"\r\nX: y".to_string(), "v".to_string()),
        ]);
        let filtered = String::from_utf8(filtered).unwrap();
        assert!(filtered.contains("name=\"ok_1\""));
        // Look for the field, not the bare word: the boundary is hex from
        // the clock and does spell "bad" now and then.
        assert!(!filtered.contains("name=\"bad\""), "{filtered}");
        assert!(!filtered.contains("X: y"), "{filtered}");
        // a value containing the would-be boundary forces a different one
        let (_, ct2) = multipart_form(&[("prompt".to_string(), format!("x{boundary}y"))]);
        assert_ne!(ct2, content_type);
        // and the same parser the daemon uses for uploads agrees
        let mut headers = HeaderMap::new();
        headers.insert("content-type", content_type.parse().unwrap());
        let body = Bytes::from(body);
        let rt = tokio::runtime::Runtime::new().unwrap();
        assert_eq!(
            rt.block_on(multipart_text_field(&body, &headers, "prompt")),
            Some("a b\r\nc".to_string())
        );
        assert_eq!(
            rt.block_on(multipart_text_field(&body, &headers, "model")),
            Some("m".to_string())
        );
    }

    /// Gemma's and Mistral's wordings of the rule are both read, and only on
    /// a 400: any other refusal, or nothing to merge, is not retried.
    #[test]
    fn merged_after_refusal_reads_the_templates_own_rule() {
        let gemma = r#"{"error":{"code":400,"message":"Unable to generate parser for this template. Automatic parser generation failed: Conversation roles must alternate user/assistant/user/assistant/...","type":"invalid_request_error"}}"#;
        let mistral = "After the optional system message, conversation roles must alternate user and assistant roles except for tool calls and results.";
        let sent = br#"{"messages":[{"role":"user","content":"a"},{"role":"user","content":"b"}]}"#;
        let target = Target::Local(1);
        let retry = |status, reply: &str, body: &[u8]| {
            merged_after_refusal(&target, status, reply.as_bytes(), body)
        };
        for reply in [gemma, mistral] {
            let merged = retry(StatusCode::BAD_REQUEST, reply, sent).expect(reply);
            let merged: serde_json::Value = serde_json::from_slice(&merged).unwrap();
            assert_eq!(
                merged["messages"],
                serde_json::json!([{"role": "user", "content": "a\n\nb"}])
            );
            assert_eq!(retry(StatusCode::INTERNAL_SERVER_ERROR, reply, sent), None);
        }
        let other = "the request exceeds the available context size";
        assert_eq!(retry(StatusCode::BAD_REQUEST, other, sent), None);
        let alternating = br#"{"messages":[{"role":"user","content":"a"}]}"#;
        assert_eq!(retry(StatusCode::BAD_REQUEST, gemma, alternating), None);
        assert_eq!(retry(StatusCode::BAD_REQUEST, gemma, b"not json"), None);
    }

    /// Binary, and holding a CRLF and boundary-like text.
    const AUDIO: &[u8] = b"RIFF\x00\xff\r\n--not-the-boundary\r\n\x00\x01WAVE";

    #[tokio::test]
    async fn a_prompt_is_added_and_every_other_part_carried_over() {
        let wav = Some(("a b.wav", "audio/wav"));
        let (body, headers) = multipart_upload(&[
            ("model", None, b"voxtral"),
            ("file", wav, AUDIO),
            ("language", None, b"en"),
        ]);
        let out = multipart_with_prompt(&body, &headers, "Transcribe it.")
            .await
            .unwrap();
        let owned = |s: &str| Some(s.to_string());
        assert_eq!(
            multipart_parts(&out, &headers).await,
            vec![
                ("model".to_string(), None, None, b"voxtral".to_vec()),
                (
                    "file".to_string(),
                    owned("a b.wav"),
                    owned("audio/wav"),
                    AUDIO.to_vec()
                ),
                ("language".to_string(), None, None, b"en".to_vec()),
                ("prompt".to_string(), None, None, b"Transcribe it.".to_vec()),
            ]
        );
    }

    /// A big part, with the start of the real delimiter inside it.
    #[tokio::test]
    async fn a_large_part_is_carried_over_byte_for_byte() {
        let mut audio: Vec<u8> = (0..300_000u32).map(|i| (i * 31 % 251) as u8).collect();
        let lookalike = format!("\r\n--{}\r\n", &BOUNDARY[..10]);
        audio.splice(65_529..65_529 + lookalike.len(), lookalike.bytes());
        let wav = Some(("long.wav", "audio/wav"));
        let (body, headers) = multipart_upload(&[("file", wav, &audio), ("model", None, b"m")]);
        let out = multipart_with_prompt(&body, &headers, "p").await.unwrap();
        let parts = multipart_parts(&out, &headers).await;
        assert_eq!(parts.len(), 3);
        assert!(parts[0].3 == audio, "the audio changed in transit");
        assert_eq!(parts[1].3, b"m");
        assert_eq!(parts[2].3, b"p");
    }

    #[tokio::test]
    async fn an_existing_prompt_part_is_replaced_not_duplicated() {
        for old in ["", "  \r\n ", "x"] {
            let (body, headers) = multipart_upload(&[
                ("prompt", None, old.as_bytes()),
                ("file", Some(("a.wav", "audio/wav")), AUDIO),
            ]);
            let out = multipart_with_prompt(&body, &headers, "Transcribe it.")
                .await
                .unwrap();
            let parts = multipart_parts(&out, &headers).await;
            let names: Vec<_> = parts.iter().map(|p| p.0.as_str()).collect();
            assert_eq!(names, ["file", "prompt"], "{old:?}");
            assert_eq!(parts[0].3, AUDIO);
            assert_eq!(parts[1].3, b"Transcribe it.");
        }
    }

    #[tokio::test]
    async fn only_a_non_blank_prompt_counts_as_one() {
        let cases = [
            (Some("Transcribe in French."), true),
            (Some(" \r\n"), false),
            (Some(""), false),
            (None, false),
        ];
        for (prompt, expected) in cases {
            let mut fields = vec![("model", "m")];
            fields.extend(prompt.map(|p| ("prompt", p)));
            let (body, headers) = multipart_body(&fields);
            assert_eq!(has_prompt(&body, &headers).await, expected, "{prompt:?}");
        }
        assert!(!has_prompt(&Bytes::from_static(b"{}"), &HeaderMap::new()).await);
    }

    #[tokio::test]
    async fn what_is_not_a_plain_multipart_upload_is_left_alone() {
        let (body, headers) = multipart_body(&[("model", "m")]);
        assert!(multipart_with_prompt(&body, &HeaderMap::new(), "x")
            .await
            .is_none());

        // A part header RFC 7578 has no use for is not ours to reshape.
        let odd = format!(
            "--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"file\"\r\nContent-Transfer-Encoding: base64\r\n\r\nAAAA\r\n--{BOUNDARY}--\r\n"
        );
        assert!(multipart_with_prompt(&Bytes::from(odd), &headers, "x")
            .await
            .is_none());
    }

    #[test]
    fn lfm2_is_told_by_its_tool_list_tokens() {
        assert!(is_lfm2_template(
            "a <|tool_list_start|>[]<|tool_list_end|> b"
        ));
        assert!(!is_lfm2_template("<|tool_list_start|> never closed"));
        assert!(!is_lfm2_template("{{ messages }}"));
    }
}
