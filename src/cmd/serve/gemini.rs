//! Gemini protocol translation: the handlers of Gemini's own route and of the
//! one that pins AGY's model. The translation itself is [`crate::wire::gemini`].

use axum::body::{Body, Bytes};
use axum::extract::{Path as UrlPath, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use base64::Engine as _;
use futures::StreamExt;

use super::apierror::{Checked, Json};
use super::hybrid::send_with_hybrid_fallback;
use super::sched::{begin_activity, ActivityGuard};
use super::stream::bytes_to_lines;
use super::types::OAIChatRequest;
use super::{
    aggregation, backend_wire_model, engine_count, post_chat, token_count, AppError, AppState,
    LoadOptions, Target,
};
use crate::hybrid::Reply;
use crate::wire::gemini::{
    gemini_method, gemini_oai_request as translate_gemini_request, GeminiMethod, GeminiRequest,
    StreamConverter,
};
use crate::wire::sse::data_payload;
use crate::wire::Dialect;

// -- Gemini /v1beta/models/<model>:<method> --------------------------------

/// The query of a Gemini call.
#[derive(serde::Deserialize)]
pub(super) struct GeminiQuery {
    /// `sse` asks for `streamGenerateContent` as server-sent events.
    alt: Option<String>,
}

/// How `streamGenerateContent` sends its events.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Framing {
    /// Server-sent events.
    Sse,
    /// One JSON array, an element at a time: Gemini's own default.
    Array,
}

/// The path a Gemini client calls. The model in it may hold `/` and `:`.
pub(super) async fn handle_gemini(
    State(state): State<AppState>,
    Checked(UrlPath(path)): Checked<UrlPath<String>>,
    Checked(Query(query)): Checked<Query<GeminiQuery>>,
    headers: HeaderMap,
    Json(body): Json<serde_json::Value>,
) -> Result<Response, AppError> {
    let (model, method) = served_method(&path)?;
    let framing = match query.alt.as_deref() {
        Some("sse") => Framing::Sse,
        _ => Framing::Array,
    };
    answer_gemini(&state, model, method, framing, &headers, body).await
}

/// The model and method of `path`, or a 404 for a method that is not served.
fn served_method(path: &str) -> Result<(&str, GeminiMethod), AppError> {
    gemini_method(path).ok_or_else(|| {
        AppError::status(
            StatusCode::NOT_FOUND,
            "supported Gemini methods are streamGenerateContent, generateContent and countTokens",
        )
    })
}

// -- AGY /gemini/<model>/v1beta/models/... ---------------------------------

/// The model a pinned request is served by: the one AGY names in the path when it is a llmman
/// reference (`llmman.provider/...`, `docker.io/ai/...`), else the pinned one. Google's own names
/// have no `/`, so hard-coded auxiliary models stay on the pinned model.
pub(super) fn routed_model(pinned: String, path_model: &str) -> String {
    match path_model.strip_prefix("v1beta/models/") {
        Some(named) if named.contains('/') => named.to_string(),
        _ => pinned,
    }
}

/// AGY appends its own model name to `GOOGLE_GEMINI_BASE_URL`, including
/// separate hard-coded models for title/planning work. The first path segment
/// instead carries the model selected by `llmman launch agy`, encoded so OCI
/// references containing `/` remain one safe URL segment. Every AGY request in
/// the session is intentionally pinned to that model.
pub(super) async fn handle_pinned_gemini(
    State(state): State<AppState>,
    Checked(UrlPath((encoded_model, gemini_path))): Checked<UrlPath<(String, String)>>,
    headers: HeaderMap,
    Json(body): Json<serde_json::Value>,
) -> Result<Response, AppError> {
    let model_bytes = base64::engine::general_purpose::URL_SAFE_NO_PAD
        .decode(encoded_model)
        .map_err(|_| AppError::status(StatusCode::BAD_REQUEST, "invalid AGY model route"))?;
    let selected_model = String::from_utf8(model_bytes)
        .map_err(|_| AppError::status(StatusCode::BAD_REQUEST, "invalid AGY model route"))?;

    let (path_model, method) = served_method(&gemini_path)?;
    let selected_model = routed_model(selected_model, path_model);
    // AGY reads events, whatever its query says.
    answer_gemini(
        &state,
        &selected_model,
        method,
        Framing::Sse,
        &headers,
        body,
    )
    .await
}

async fn answer_gemini(
    state: &AppState,
    model: &str,
    method: GeminiMethod,
    framing: Framing,
    headers: &HeaderMap,
    mut body: serde_json::Value,
) -> Result<Response, AppError> {
    // `countTokens` may wrap the request in `generateContentRequest`.
    if let Some(inner) = ["generateContentRequest", "generate_content_request"]
        .into_iter()
        .filter(|_| method == GeminiMethod::CountTokens)
        .find_map(|key| Some(body.get_mut(key)?.take()))
    {
        body = inner;
    }
    let req: GeminiRequest = serde_json::from_value(body)
        .map_err(|error| AppError::status(StatusCode::BAD_REQUEST, error.to_string()))?;
    let opening = req.contents.first().map(|c| &c.parts);
    let opts = LoadOptions {
        session: aggregation::session(state, headers, Some(Dialect::Gemini), None, opening),
        ..LoadOptions::default()
    };
    send_with_hybrid_fallback(
        state,
        model,
        Some(headers),
        opts,
        Reply::asked(req.generation_config.as_ref(), &["maxOutputTokens"]),
        |model, target, guard| {
            gemini_request_to(state, &req, model, target, guard, method, framing)
        },
    )
    .await
}

/// One backend chat completion for any Gemini method. The backend always
/// streams; `generateContent` folds that into one object. `countTokens` is
/// [`engine_count`]; a backend without that is asked for one unstreamed
/// token, and its own `prompt_tokens` is the count.
async fn gemini_request_to(
    state: &AppState,
    req: &GeminiRequest,
    canonical_model: String,
    target: Target,
    guard: ActivityGuard,
    method: GeminiMethod,
    framing: Framing,
) -> Result<Response, AppError> {
    let activity = begin_activity(guard, None).await;
    let wire_model = backend_wire_model(state, &target, &canonical_model).await;
    let mut oai = gemini_oai_request(wire_model, req)?;
    if method == GeminiMethod::CountTokens {
        oai.stream = false;
        oai.stream_options = None;
        oai.max_tokens = None;
        if let Some(total) = engine_count(state, &target, &oai).await? {
            drop(activity);
            return Ok(total_tokens(total));
        }
        oai.max_tokens = Some(1);
    }
    let resp = post_chat(&state.0.client, &target, &mut oai).await?;
    let mut converter = StreamConverter::new().provider(target.counts_as());

    match method {
        GeminiMethod::Stream => {
            let mut array = JsonArray::default();
            let end = futures::stream::once(async { None });
            let stream = bytes_to_lines(resp).map(Some).chain(end).map(move |line| {
                let _activity = &activity;
                let event = line.as_deref().map(|line| converter.line(line));
                let text = match framing {
                    Framing::Sse => event.unwrap_or_default(),
                    Framing::Array => match event {
                        Some(event) => array.push(&event),
                        None => array.finish(),
                    },
                };
                Ok::<_, std::convert::Infallible>(Bytes::from(text))
            });
            let content_type = match framing {
                Framing::Sse => "text/event-stream",
                Framing::Array => "application/json",
            };
            Ok(Response::builder()
                .header("content-type", content_type)
                .header("cache-control", "no-cache")
                .body(Body::from_stream(stream))
                .unwrap())
        }
        GeminiMethod::Generate => {
            let lines: Vec<String> = bytes_to_lines(resp).collect().await;
            drop(activity);
            let response = converter.fold(lines);
            let status = if converter.failed() {
                StatusCode::BAD_GATEWAY
            } else {
                StatusCode::OK
            };
            Ok((status, Json(response)).into_response())
        }
        GeminiMethod::CountTokens => {
            let total = token_count(&target, resp, "/usage/prompt_tokens").await?;
            drop(activity);
            Ok(total_tokens(total))
        }
    }
}

/// The answer of `countTokens`.
fn total_tokens(total: u64) -> Response {
    Json(serde_json::json!({"totalTokens": total})).into_response()
}

/// Server-sent events as the elements of one JSON array.
#[derive(Default)]
struct JsonArray {
    opened: bool,
}

impl JsonArray {
    /// The line that adds `event`, or nothing for an empty one.
    fn push(&mut self, event: &str) -> String {
        let Some(payload) = data_payload(event.trim_end()) else {
            return String::new();
        };
        let before = if std::mem::replace(&mut self.opened, true) {
            ","
        } else {
            "["
        };
        format!("{before}{payload}\n")
    }

    /// The text that closes the array.
    fn finish(&self) -> String {
        if self.opened { "]" } else { "[]" }.to_string()
    }
}

/// Builds the backend chat request for one Gemini request; a request that
/// cannot be translated is a 400.
fn gemini_oai_request(model: String, req: &GeminiRequest) -> Result<OAIChatRequest, AppError> {
    translate_gemini_request(model, req)
        .map_err(|error| AppError::status(StatusCode::BAD_REQUEST, error.to_string()))
}

#[cfg(test)]
mod tests {
    use super::super::hybrid::with_hybrid_fallback;
    use super::super::running_key;
    use super::super::test_support::{
        headers_with, ledger_of, remote_target, running_model_fixture, serve_router, test_inner,
        test_state, HOSTED, PAIR,
    };
    use super::super::{ContextOverflow, CHAT_INPUT_TOKENS_ROUTE};
    use super::*;
    use crate::wire::gemini::gemini_sse_line;
    use axum::{response::IntoResponse, routing::post, Router};
    use std::sync::Arc;

    #[tokio::test]
    async fn gemini_context_overflow_retries_hosted_unless_pinned_local() {
        let seen = Arc::new(tokio::sync::Mutex::new(Vec::new()));
        let captured = seen.clone();
        let app = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(body): Json<serde_json::Value>| {
            let captured = captured.clone();
            async move {
                captured.lock().await.push(body.clone());
                if body["model"] == "gemma4" {
                    return (
                        StatusCode::BAD_REQUEST,
                        r#"{"error":{"message":"request exceeds the available context size","type":"exceed_context_size_error"}}"#,
                    ).into_response();
                }
                (
                    [("content-type", "text/event-stream")],
                    "data: {\"choices\":[{\"delta\":{\"content\":\"hosted answer\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n",
                ).into_response()
            }
        }),
    );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let state = test_state();
        let req: GeminiRequest = serde_json::from_value(serde_json::json!({
            "contents": [{"role": "user", "parts": [{"text": "hello"}]}],
            "generationConfig": {"temperature": 0.25}
        }))
        .unwrap();

        for pinned in [false, true] {
            seen.lock().await.clear();
            let headers = if pinned {
                headers_with(&[("x-llmman-route", "local")])
            } else {
                HeaderMap::new()
            };
            let resolve = |model: String| {
                let state = &state;
                async move {
                    let model = crate::hybrid::local_half(&model).to_string();
                    let target = if model == HOSTED {
                        remote_target(&format!("http://127.0.0.1:{port}/v1"))
                    } else {
                        Target::Local(port)
                    };
                    let guard = ActivityGuard::new(state, &model);
                    Ok((model, target, guard))
                }
            };
            let result = with_hybrid_fallback(
                PAIR,
                Some(&headers),
                resolve,
                |_, _| async { true },
                |model, target, guard| {
                    gemini_request_to(
                        &state,
                        &req,
                        model,
                        target,
                        guard,
                        GeminiMethod::Stream,
                        Framing::Sse,
                    )
                },
            )
            .await;
            if pinned {
                assert!(result
                    .unwrap_err()
                    .0
                    .downcast_ref::<ContextOverflow>()
                    .is_some());
                assert_eq!(seen.lock().await.len(), 1);
            } else {
                let response = result.unwrap();
                assert_eq!(response.status(), StatusCode::OK);
                let body = axum::body::to_bytes(response.into_body(), usize::MAX)
                    .await
                    .unwrap();
                assert!(std::str::from_utf8(&body)
                    .unwrap()
                    .contains("hosted answer"));
                let requests = seen.lock().await;
                assert_eq!(requests.len(), 2);
                assert_eq!(requests[0]["model"], "gemma4");
                assert_eq!(requests[1]["model"], "mock-model");
                assert_eq!(requests[0]["messages"], requests[1]["messages"]);
                assert_eq!(requests[1]["temperature"], 0.25);
            }
        }
    }

    #[test]
    fn a_llmman_reference_in_the_path_is_routed_and_google_names_stay_pinned() {
        let pinned = || "docker.io/ai/qwen3.5:0.8b".to_string();
        assert_eq!(
            routed_model(pinned(), "v1beta/models/llmman.provider/openai/gpt-5"),
            "llmman.provider/openai/gpt-5"
        );
        assert_eq!(
            routed_model(pinned(), "v1beta/models/docker.io/ai/smollm2:135m"),
            "docker.io/ai/smollm2:135m"
        );
        for path in [
            "v1beta/models/gemini-3.1-pro-preview",
            "other/x",
            "v1beta/models/m",
        ] {
            assert_eq!(routed_model(pinned(), path), pinned(), "{path}");
        }
    }

    const PONG_SSE: &str = "data: {\"choices\":[{\"delta\":{\"content\":\"po\"}}]}\n\n\
                         data: {\"choices\":[{\"delta\":{\"content\":\"ng\"},\"finish_reason\":\"stop\"}]}\n\n\
                         data: {\"choices\":[],\"usage\":{\"prompt_tokens\":9,\"completion_tokens\":2,\"total_tokens\":11}}\n\n\
                         data: [DONE]\n\n";

    /// One mock backend for the two unstreamed methods: it answers
    /// `/v1/chat/completions` with a one-object completion when not
    /// asked to stream, and a short SSE stream otherwise.
    async fn mock_backend(seen: Arc<tokio::sync::Mutex<Vec<serde_json::Value>>>) -> u16 {
        mock_backend_streaming(seen, PONG_SSE).await
    }

    /// [`mock_backend`] answering a streamed request with `sse`.
    async fn mock_backend_streaming(
        seen: Arc<tokio::sync::Mutex<Vec<serde_json::Value>>>,
        sse: &'static str,
    ) -> u16 {
        serve_app(mock_app(seen, sse)).await
    }

    fn mock_app(
        seen: Arc<tokio::sync::Mutex<Vec<serde_json::Value>>>,
        sse: &'static str,
    ) -> Router {
        Router::new().route(
            "/v1/chat/completions",
            post(move |Json(body): Json<serde_json::Value>| {
                let seen = seen.clone();
                async move {
                    let streaming = body["stream"] == true;
                    seen.lock().await.push(body);
                    if !streaming {
                        return Json(serde_json::json!({
                            "choices": [{"message": {"role": "assistant", "content": ""}, "finish_reason": "length"}],
                            "usage": {"prompt_tokens": 42, "completion_tokens": 1, "total_tokens": 43}
                        }))
                        .into_response();
                    }
                    ([("content-type", "text/event-stream")], sse).into_response()
                }
            }),
        )
    }

    async fn serve_app(app: Router) -> u16 {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        port
    }

    #[tokio::test]
    async fn generate_content_folds_the_backend_stream_into_one_response() {
        let seen = Arc::new(tokio::sync::Mutex::new(Vec::new()));
        let port = mock_backend(seen.clone()).await;
        let state = test_state();
        let req: GeminiRequest = serde_json::from_value(serde_json::json!({
            "contents": [{"role": "user", "parts": [{"text": "ping"}]}]
        }))
        .unwrap();

        let guard = ActivityGuard::new(&state, "local-model");
        let response = gemini_request_to(
            &state,
            &req,
            "local-model".into(),
            Target::Local(port),
            guard,
            GeminiMethod::Generate,
            Framing::Sse,
        )
        .await
        .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()["content-type"], "application/json");
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(body["candidates"][0]["content"]["parts"][0]["text"], "pong");
        assert_eq!(body["candidates"][0]["finishReason"], "STOP");
        assert_eq!(body["usageMetadata"]["totalTokenCount"], 11);
        assert_eq!(seen.lock().await[0]["stream"], true);
    }

    #[tokio::test]
    async fn count_tokens_reports_the_backends_prompt_token_usage() {
        let seen = Arc::new(tokio::sync::Mutex::new(Vec::new()));
        let port = mock_backend(seen.clone()).await;
        let state = test_state();
        let req: GeminiRequest = serde_json::from_value(serde_json::json!({
            "contents": [{"role": "user", "parts": [{"text": "ping"}]}]
        }))
        .unwrap();

        let guard = ActivityGuard::new(&state, "local-model");
        let response = gemini_request_to(
            &state,
            &req,
            "local-model".into(),
            Target::Local(port),
            guard,
            GeminiMethod::CountTokens,
            Framing::Sse,
        )
        .await
        .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(body, serde_json::json!({"totalTokens": 42}));
        let requests = seen.lock().await;
        assert_eq!(requests[0]["stream"], false);
        assert_eq!(requests[0]["max_tokens"], 1);
        assert!(requests[0].get("stream_options").is_none());
    }

    /// llama-server counts on a route of its own; one without it, and only
    /// that, is asked for one token.
    #[tokio::test]
    async fn count_tokens_generates_only_where_llama_server_has_no_count_route() {
        for (status, body, answer) in [
            (StatusCode::OK, r#"{"input_tokens":23}"#, StatusCode::OK),
            (StatusCode::OK, "{}", StatusCode::BAD_GATEWAY),
            (StatusCode::BAD_REQUEST, "{}", StatusCode::BAD_REQUEST),
            (StatusCode::NOT_FOUND, "{}", StatusCode::OK),
        ] {
            let seen = Arc::new(tokio::sync::Mutex::new(Vec::new()));
            let counted = Arc::new(tokio::sync::Mutex::new(Vec::new()));
            let record = counted.clone();
            let app = mock_app(seen.clone(), PONG_SSE).route(
                CHAT_INPUT_TOKENS_ROUTE,
                post(move |Json(sent): Json<serde_json::Value>| async move {
                    record.lock().await.push(sent);
                    (status, body)
                }),
            );
            let mut loaded = running_model_fixture(None, std::time::Duration::ZERO, 0);
            loaded.port = serve_app(app).await;
            let state = test_state();
            let key = running_key(&state, "gemma4");
            state.0.manager.lock().await.running.insert(key, loaded);
            let reply = reqwest::Client::new()
                .post(format!(
                    "{}/v1beta/models/gemma4:countTokens",
                    serve_router(state).await
                ))
                .json(&serde_json::json!({
                    "systemInstruction": {"parts": [{"text": "be brief"}]},
                    "contents": [{"role": "user", "parts": [{"text": "ping"}]}],
                    "generationConfig": {"maxOutputTokens": 4096}
                }))
                .send()
                .await
                .unwrap();
            assert_eq!(reply.status(), answer, "{status} {body}");

            let counted = counted.lock().await;
            assert_eq!(counted.len(), 1, "{status} {body}");
            assert_eq!(counted[0]["messages"][0]["content"], "be brief");
            assert_eq!(counted[0]["messages"][1]["content"], "ping");
            assert!(counted[0].get("max_tokens").is_none(), "{}", counted[0]);
            let generated = usize::from(status == StatusCode::NOT_FOUND);
            assert_eq!(seen.lock().await.len(), generated, "{status} {body}");
            if answer == StatusCode::OK {
                let total = if generated == 1 { 42 } else { 23 };
                let reply: serde_json::Value = reply.json().await.unwrap();
                assert_eq!(reply, serde_json::json!({"totalTokens": total}));
            }
        }
    }

    #[tokio::test]
    async fn count_tokens_reads_a_wrapped_request_in_either_spelling() {
        let seen = Arc::new(tokio::sync::Mutex::new(Vec::new()));
        let mut loaded = running_model_fixture(None, std::time::Duration::ZERO, 0);
        loaded.port = mock_backend(seen.clone()).await;
        let state = test_state();
        let key = running_key(&state, "gemma4");
        state.0.manager.lock().await.running.insert(key, loaded);
        let encoded = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode("gemma4");
        let url = format!(
            "{}/gemini/{encoded}/v1beta/models/m:countTokens",
            serve_router(state).await
        );

        for wrapper in ["generateContentRequest", "generate_content_request"] {
            let response = reqwest::Client::new()
                .post(&url)
                .json(&serde_json::json!({
                    wrapper: {"contents": [{"role": "user", "parts": [{"text": "ping"}]}]}
                }))
                .send()
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK, "{wrapper}");
            let sent = seen.lock().await.pop().unwrap();
            assert_eq!(sent["messages"][0]["content"], "ping", "{wrapper}");
        }
    }

    #[tokio::test]
    async fn the_standard_path_names_the_model_and_the_method() {
        let model = "docker.io/ai/gemma4:e2b";
        let seen = Arc::new(tokio::sync::Mutex::new(Vec::new()));
        let mut loaded = running_model_fixture(None, std::time::Duration::ZERO, 0);
        loaded.port = mock_backend(seen.clone()).await;
        let state = test_state();
        let key = running_key(&state, model);
        state.0.manager.lock().await.running.insert(key, loaded);
        let base = serve_router(state).await;
        let ask = |method: &str| {
            reqwest::Client::new()
                .post(format!("{base}/v1beta/models/{model}:{method}"))
                .json(&serde_json::json!({
                    "contents": [{"role": "user", "parts": [{"text": "ping"}]}]
                }))
                .send()
        };

        let reply = ask("generateContent").await.unwrap();
        assert_eq!(reply.status(), StatusCode::OK);
        let reply: serde_json::Value = reply.json().await.unwrap();
        assert_eq!(
            reply["candidates"][0]["content"]["parts"][0]["text"],
            "pong"
        );
        let reply = ask("streamGenerateContent?alt=sse").await.unwrap();
        assert_eq!(reply.headers()["content-type"], "text/event-stream");
        assert!(reply.text().await.unwrap().contains(r#""text":"ng""#));
        for query in ["", "?alt=json"] {
            let reply = ask(&format!("streamGenerateContent{query}")).await.unwrap();
            assert_eq!(reply.headers()["content-type"], "application/json");
            let reply: serde_json::Value = reply.json().await.unwrap();
            let events = reply.as_array().unwrap();
            assert_eq!(events.len(), 3, "{reply}");
            for (event, text) in events.iter().zip(["po", "ng"]) {
                assert_eq!(event["candidates"][0]["content"]["parts"][0]["text"], text);
            }
            assert_eq!(events[1]["candidates"][0]["finishReason"], "STOP");
            assert_eq!(events[2]["usageMetadata"]["totalTokenCount"], 11);
        }
        let reply = ask("countTokens").await.unwrap();
        let reply: serde_json::Value = reply.json().await.unwrap();
        assert_eq!(reply, serde_json::json!({"totalTokens": 42}));
        assert_eq!(seen.lock().await.len(), 5);

        let reply = ask("embedContent").await.unwrap();
        assert_eq!(reply.status(), StatusCode::NOT_FOUND);
        let reply: serde_json::Value = reply.json().await.unwrap();
        assert_eq!(reply["error"]["status"], "NOT_FOUND");
        let message = reply["error"]["message"].as_str().unwrap();
        for method in ["streamGenerateContent", "generateContent", "countTokens"] {
            assert!(message.contains(method), "{message}");
        }
    }

    #[tokio::test]
    async fn an_array_the_client_leaves_still_counts_its_usage() {
        let app = Router::new().route(
            "/v1/chat/completions",
            post(|| async {
                let sent = futures::stream::once(async {
                    Ok::<_, std::convert::Infallible>(
                        "data: {\"choices\":[{\"delta\":{\"content\":\"po\"}}],\
                         \"usage\":{\"prompt_tokens\":9,\"completion_tokens\":1,\"total_tokens\":10}}\n\n",
                    )
                });
                let body = Body::from_stream(sent.chain(futures::stream::pending()));
                ([("content-type", "text/event-stream")], body)
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mut loaded = running_model_fixture(None, std::time::Duration::ZERO, 0);
        loaded.port = listener.local_addr().unwrap().port();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

        let usage_log = std::env::temp_dir().join(format!(
            "llmman-usage-gemini-array-{}.jsonl",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&usage_log);
        let mut inner = test_inner(std::env::temp_dir());
        inner.usage_log = Some(usage_log.clone());
        let state = AppState(Arc::new(inner));
        let model = "docker.io/ai/gemma4:e2b";
        let key = running_key(&state, model);
        state.0.manager.lock().await.running.insert(key, loaded);
        let base = serve_router(state).await;

        let mut reply = reqwest::Client::new()
            .post(format!(
                "{base}/v1beta/models/{model}:streamGenerateContent"
            ))
            .json(&serde_json::json!({
                "contents": [{"role": "user", "parts": [{"text": "ping"}]}]
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(reply.headers()["content-type"], "application/json");
        assert!(reply.chunk().await.unwrap().is_some());
        drop(reply);

        let entries = ledger_of(&usage_log, 1).await;
        let _ = std::fs::remove_file(&usage_log);
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].tokens, crate::usage::Tokens::new(9, 0, 0, 1));
    }

    #[test]
    fn a_json_array_is_whole_with_any_number_of_events() {
        for (events, want) in [
            (vec![], "[]"),
            (vec!["", "data: {\"a\":1}\n\n"], "[{\"a\":1}\n]"),
            (
                vec!["data: {\"a\":1}\n\n", "", "data: {\"b\":2}\n\n"],
                "[{\"a\":1}\n,{\"b\":2}\n]",
            ),
        ] {
            let mut array = JsonArray::default();
            let mut out: String = events.into_iter().map(|e| array.push(e)).collect();
            out += &array.finish();
            assert_eq!(out, want);
        }
    }

    #[test]
    fn gemini_invalid_or_unsupported_seeds_return_bad_request() {
        for seed in [
            serde_json::json!(-1),
            serde_json::json!(i32::MIN),
            serde_json::json!(i64::from(i32::MIN) - 1),
            serde_json::json!(i64::from(i32::MAX) + 1),
            serde_json::json!(u64::MAX),
            serde_json::json!(1.5),
            serde_json::json!("42"),
            serde_json::json!(true),
            serde_json::Value::Null,
        ] {
            let req: GeminiRequest = serde_json::from_value(serde_json::json!({
                "generationConfig": {"seed": seed}
            }))
            .unwrap();
            let error = gemini_oai_request("model".into(), &req).unwrap_err();
            assert_eq!(error.1, StatusCode::BAD_REQUEST);
            assert!(error.0.to_string().contains("seed"));
        }
    }

    #[test]
    fn gemini_stream_relays_provider_errors_after_partial_content() {
        let calls = std::cell::RefCell::new(std::collections::BTreeMap::new());
        let finished = std::cell::Cell::new(false);
        assert!(!gemini_sse_line(
            r#"{"choices":[{"delta":{"content":"partial"}}]}"#,
            &calls,
            &finished
        )
        .is_empty());
        for event in [
            serde_json::json!({"error": {"message": "upstream failed", "type": "api_error"}}),
            serde_json::json!({"error": "upstream failed"}),
        ] {
            let output = gemini_sse_line(&event.to_string(), &calls, &finished);
            let actual: serde_json::Value =
                serde_json::from_str(output.strip_prefix("data: ").unwrap().trim()).unwrap();
            assert_eq!(actual, event);
        }
    }

    #[tokio::test]
    async fn gemini_http_route_preserves_usage_metadata_on_stream_and_generate() {
        let seen = Arc::new(tokio::sync::Mutex::new(Vec::new()));
        let backend_port = mock_backend_streaming(
            seen.clone(),
            "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"},\"finish_reason\":null}],\"usage\":{\"prompt_tokens\":4,\"completion_tokens\":1,\"total_tokens\":5}}\n\n\
             data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n\
             data: {\"choices\":[{\"delta\":{},\"finish_reason\":null}],\"usage\":{\"prompt_tokens\":4,\"completion_tokens\":2,\"total_tokens\":6}}\n\n\
             data: [DONE]\n\n",
        )
        .await;

        let mut loaded = running_model_fixture(None, std::time::Duration::ZERO, 0);
        tokio::time::sleep(std::time::Duration::from_millis(250)).await;
        assert!(
            loaded.process.is_alive(),
            "the placeholder process exited as soon as it was spawned"
        );
        loaded.port = backend_port;

        let state = test_state();
        let model = "gemma4";
        let key = running_key(&state, model);
        state.0.manager.lock().await.running.insert(key, loaded);
        let base = serve_router(state).await;

        let encoded = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(model);
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(30))
            .build()
            .unwrap();
        let payload = serde_json::json!({
            "contents": [{"role": "user", "parts": [{"text": "hello"}]}]
        });

        let stream_resp = client
            .post(format!(
                "{base}/gemini/{encoded}/v1beta/models/gemini-3.1-pro-preview:streamGenerateContent"
            ))
            .json(&payload)
            .send()
            .await
            .unwrap();
        assert_eq!(stream_resp.status(), StatusCode::OK);
        assert!(stream_resp.headers()["content-type"]
            .to_str()
            .unwrap()
            .starts_with("text/event-stream"));
        let stream_body = stream_resp.text().await.unwrap();
        let events: Vec<serde_json::Value> = stream_body
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .map(|line| serde_json::from_str(line).expect("valid Gemini SSE event JSON"))
            .collect();
        assert_eq!(events.len(), 3, "{events:?}");
        assert_eq!(
            events[0]["candidates"][0]["content"]["parts"][0]["text"],
            "hi"
        );
        assert!(events[0]["candidates"][0].get("finishReason").is_none());
        assert_eq!(
            events[0]["usageMetadata"],
            serde_json::json!({
                "promptTokenCount": 4,
                "candidatesTokenCount": 1,
                "totalTokenCount": 5,
            })
        );
        assert_eq!(events[1]["candidates"][0]["finishReason"], "STOP");
        assert!(events[1].get("usageMetadata").is_none());
        assert_eq!(
            events[2],
            serde_json::json!({
                "usageMetadata": {
                    "promptTokenCount": 4,
                    "candidatesTokenCount": 2,
                    "totalTokenCount": 6,
                }
            })
        );

        let generate_resp = client
            .post(format!(
                "{base}/gemini/{encoded}/v1beta/models/gemini-3.1-pro-preview:generateContent"
            ))
            .json(&payload)
            .send()
            .await
            .unwrap();
        assert_eq!(generate_resp.status(), StatusCode::OK);
        assert!(generate_resp.headers()["content-type"]
            .to_str()
            .unwrap()
            .starts_with("application/json"));
        let generated: serde_json::Value = generate_resp.json().await.unwrap();
        assert_eq!(
            generated["candidates"][0]["content"]["parts"][0]["text"],
            "hi"
        );
        assert_eq!(generated["candidates"][0]["finishReason"], "STOP");
        assert_eq!(
            generated["usageMetadata"],
            serde_json::json!({
                "promptTokenCount": 4,
                "candidatesTokenCount": 2,
                "totalTokenCount": 6,
            })
        );

        let requests = seen.lock().await;
        assert_eq!(requests.len(), 2);
        for req in requests.iter() {
            assert_eq!(req["stream"], true);
            assert_eq!(
                req["stream_options"],
                serde_json::json!({"include_usage": true})
            );
        }
    }
}
