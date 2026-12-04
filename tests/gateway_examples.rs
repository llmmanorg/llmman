//! The two examples driven in memory against a fake upstream on loopback.
#![cfg(feature = "gateway")]
// Both examples include `examples/support/mod.rs`, each in its own module.
#![allow(clippy::duplicate_mod)]

#[allow(dead_code)]
#[path = "../examples/provider_gateway.rs"]
mod gateway_example;
#[allow(dead_code)]
#[path = "../examples/ollama_api_server.rs"]
mod ollama;

use std::sync::{Arc, Mutex};

use axum::body::{to_bytes, Body, Bytes};
use axum::extract::State;
use axum::http::{header, HeaderMap, Request, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::Router;
use serde_json::{json, Value};
use tower::ServiceExt;

// ---------------------------------------------------------------------------
// The fake upstream
// ---------------------------------------------------------------------------

/// What the upstream received.
#[derive(Clone)]
struct Hit {
    path: String,
    headers: HeaderMap,
    body: Value,
}

#[derive(Clone, Default)]
struct Hits(Arc<Mutex<Vec<Hit>>>);

impl Hits {
    fn all(&self) -> Vec<Hit> {
        self.0.lock().unwrap().clone()
    }

    fn last(&self) -> Hit {
        self.all().pop().expect("the upstream got no request")
    }
}

/// Tokens every reply reports: 1000 in (800 uncached and 200 cache reads on
/// the Messages wire, which counts them apart) and 500 out.
const IN: u64 = 1000;
const OUT: u64 = 500;

fn sse(event: Option<&str>, data: Value) -> String {
    match event {
        Some(event) => format!("event: {event}\ndata: {data}\n\n"),
        None => format!("data: {data}\n\n"),
    }
}

fn reply(content_type: &str, body: String) -> Response {
    ([(header::CONTENT_TYPE, content_type.to_string())], body).into_response()
}

/// A chat-completions reply: a stream (with the usage chunk only if the
/// request asked for it, as providers do) or one completion.
fn chat_reply(request: &Value) -> Response {
    let model = &request["model"];
    let usage = json!({ "prompt_tokens": IN, "completion_tokens": OUT, "total_tokens": IN + OUT });
    if request["stream"] != true {
        let completion = json!({
            "id": "c1", "object": "chat.completion", "model": model,
            "choices": [{ "index": 0, "finish_reason": "stop",
                "message": { "role": "assistant", "content": "Hello from upstream" } }],
            "usage": usage,
        });
        return reply("application/json", completion.to_string());
    }
    let chunk = |delta: Value, finish: Value| {
        sse(
            None,
            json!({ "id": "c1", "object": "chat.completion.chunk", "model": model,
                "choices": [{ "index": 0, "delta": delta, "finish_reason": finish }] }),
        )
    };
    let mut out = chunk(
        json!({ "role": "assistant", "content": "Hello" }),
        Value::Null,
    );
    out += &chunk(json!({ "content": " from upstream" }), Value::Null);
    out += &chunk(json!({}), json!("stop"));
    if request.pointer("/stream_options/include_usage") == Some(&json!(true)) {
        out += &sse(
            None,
            json!({ "id": "c1", "model": model, "choices": [], "usage": usage }),
        );
    }
    out += "data: [DONE]\n\n";
    reply("text/event-stream", out)
}

/// An Anthropic Messages reply: a stream, or one message.
fn messages_reply(request: &Value) -> Response {
    let usage = json!({ "input_tokens": 800, "cache_read_input_tokens": 200 });
    if request["stream"] != true {
        let message = json!({
            "id": "msg_1", "type": "message", "role": "assistant", "model": request["model"],
            "content": [{ "type": "text", "text": "Hello from upstream" }],
            "stop_reason": "end_turn",
            "usage": { "input_tokens": 800, "cache_read_input_tokens": 200, "output_tokens": OUT },
        });
        return reply("application/json", message.to_string());
    }
    let mut out = sse(
        Some("message_start"),
        json!({ "type": "message_start", "message": {
            "id": "msg_1", "type": "message", "role": "assistant", "model": request["model"],
            "content": [], "usage": usage } }),
    );
    out += &sse(
        Some("content_block_start"),
        json!({ "type": "content_block_start", "index": 0,
            "content_block": { "type": "text", "text": "" } }),
    );
    for text in ["Hello", " from upstream"] {
        out += &sse(
            Some("content_block_delta"),
            json!({ "type": "content_block_delta", "index": 0,
                "delta": { "type": "text_delta", "text": text } }),
        );
    }
    out += &sse(
        Some("content_block_stop"),
        json!({ "type": "content_block_stop", "index": 0 }),
    );
    out += &sse(
        Some("message_delta"),
        json!({ "type": "message_delta", "delta": { "stop_reason": "end_turn" },
            "usage": { "output_tokens": OUT } }),
    );
    out += &sse(Some("message_stop"), json!({ "type": "message_stop" }));
    reply("text/event-stream", out)
}

async fn fake(State(hits): State<Hits>, uri: Uri, headers: HeaderMap, body: Bytes) -> Response {
    let body: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    let path = uri.path().to_string();
    hits.0.lock().unwrap().push(Hit {
        path: path.clone(),
        headers,
        body: body.clone(),
    });
    if let Some(rest) = path.strip_prefix("/redirect/") {
        // Sends the caller on to a loopback port named in the path.
        let port = rest.split('/').next().unwrap_or_default();
        Response::builder()
            .status(StatusCode::TEMPORARY_REDIRECT)
            .header(
                header::LOCATION,
                format!("http://127.0.0.1:{port}/elsewhere"),
            )
            .body(Body::empty())
            .unwrap()
    } else if path.starts_with("/stall/") {
        // Accepts the request and never answers it.
        std::future::pending::<()>().await;
        unreachable!()
    } else if path.starts_with("/cut/") {
        // A Messages stream that ends after its first event.
        let start = json!({ "type": "message_start", "message": {
            "id": "msg_1", "type": "message", "role": "assistant", "model": "m",
            "content": [], "usage": { "input_tokens": 80, "output_tokens": 1 } } });
        reply("text/event-stream", sse(Some("message_start"), start))
    } else if path.starts_with("/down/") {
        (StatusCode::SERVICE_UNAVAILABLE, "overloaded").into_response()
    } else if path.ends_with("/chat/completions") {
        chat_reply(&body)
    } else if path.ends_with("/messages") {
        messages_reply(&body)
    } else {
        StatusCode::NOT_FOUND.into_response()
    }
}

/// Serves the fake upstream on a loopback port; returns its base URL.
async fn upstream() -> (String, Hits) {
    let hits = Hits::default();
    let app = Router::new().fallback(fake).with_state(hits.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (base, hits)
}

fn config(base: &str) -> String {
    format!(
        r#"
[providers.openai]
base_url = "{base}/openai/v1"
api_key_env = "OPENAI_KEY"
[providers.openai.models.gpt-4o-mini]
input = 1.0
output = 4.0
[providers.openai.models.gpt-5-mini]
input = 0.5
output = 2.0

[providers.groq]
base_url = "{base}/groq/v1"
[providers.groq.models.llama-3-70b]
input = 0.1
output = 0.2
thinking = []

[providers.anthropic]
base_url = "{base}/anthropic/v1"
wire = "anthropic"
api_key_env = "ANTHROPIC_KEY"
[providers.anthropic.models.claude-sonnet-4-5]
input = 3.0
output = 15.0
max_output = 8192

[providers.down]
base_url = "{base}/down/v1"

[providers.stall]
base_url = "{base}/stall/v1"

[providers.cut]
base_url = "{base}/cut/v1"
wire = "anthropic"
[providers.cut.models.m]
input = 1.0
output = 1.0

[models.fast]
target = "openai/gpt-4o-mini"
[models.think]
target = "openai/gpt-5-mini"
[models.llama]
target = "groq/llama-3-70b"
[models.claude]
target = "anthropic/claude-sonnet-4-5"
[models.cut]
target = "cut/m"
[models.resilient]
targets = [{{ model = "down/broken", weight = 5 }}, {{ model = "openai/gpt-4o-mini", weight = 1 }}]
[models.stalled]
targets = [{{ model = "stall/silent", weight = 5 }}, {{ model = "openai/gpt-4o-mini", weight = 1 }}]
"#
    )
}

fn env(var: &str) -> Option<String> {
    match var {
        "OPENAI_KEY" => Some("sk-openai".into()),
        "ANTHROPIC_KEY" => Some("sk-anthropic".into()),
        _ => None,
    }
}

async fn gateway() -> (Router, Hits, Arc<gateway_example::support::Gateway>) {
    let (base, hits) = upstream().await;
    let config = gateway_example::support::Config::parse(&config(&base)).unwrap();
    let state = gateway_example::support::Gateway::new(config, env);
    (gateway_example::router(state.clone()), hits, state)
}

async fn daemon() -> (Router, Hits) {
    let (base, hits) = upstream().await;
    let config = ollama::support::Config::parse(&config(&base)).unwrap();
    (
        ollama::router(ollama::support::Gateway::new(config, env)),
        hits,
    )
}

async fn send(app: &Router, method: &str, path: &str, body: Option<Value>) -> (StatusCode, String) {
    let request = Request::builder()
        .method(method)
        .uri(path)
        .header(header::CONTENT_TYPE, "application/json")
        .body(body.map_or_else(Body::empty, |b| Body::from(b.to_string())))
        .unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
    (status, String::from_utf8(bytes.to_vec()).unwrap())
}

async fn post(app: &Router, path: &str, body: Value) -> (StatusCode, String) {
    send(app, "POST", path, Some(body)).await
}

fn json_of(text: &str) -> Value {
    serde_json::from_str(text).unwrap_or_else(|e| panic!("not JSON ({e}): {text}"))
}

fn lines(text: &str) -> Vec<Value> {
    text.lines().map(json_of).collect()
}

fn hello() -> Value {
    json!([{ "role": "user", "content": "Say hello" }])
}

// ---------------------------------------------------------------------------
// Chat in, chat out
// ---------------------------------------------------------------------------

#[tokio::test]
async fn chat_in_chat_out() {
    let (app, hits, _) = gateway().await;
    let (status, body) = post(
        &app,
        "/v1/chat/completions",
        json!({ "model": "fast", "messages": hello() }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let reply = json_of(&body);
    assert_eq!(
        reply["choices"][0]["message"]["content"],
        "Hello from upstream"
    );

    let hit = hits.last();
    assert_eq!(hit.path, "/openai/v1/chat/completions");
    assert_eq!(hit.body["model"], "gpt-4o-mini", "the alias is resolved");
    assert_eq!(hit.body["messages"][0]["content"], "Say hello");
    assert_eq!(hit.headers["authorization"], "Bearer sk-openai");
}

#[tokio::test]
async fn streamed_chat_hides_the_usage_chunk_it_asked_for() {
    let (app, hits, _) = gateway().await;
    let (_, body) = post(
        &app,
        "/v1/chat/completions",
        json!({ "model": "fast", "messages": hello(), "stream": true }),
    )
    .await;
    assert!(body.contains("\"content\":\"Hello\""), "{body}");
    assert!(body.trim_end().ends_with("data: [DONE]"), "{body}");
    assert!(
        !body.contains("\"usage\""),
        "the client did not ask: {body}"
    );
    assert_eq!(hits.last().body["stream_options"]["include_usage"], true);

    // A client that asked for usage keeps the chunk.
    let (_, body) = post(
        &app,
        "/v1/chat/completions",
        json!({ "model": "fast", "messages": hello(), "stream": true,
            "stream_options": { "include_usage": true } }),
    )
    .await;
    assert!(body.contains("\"prompt_tokens\":1000"), "{body}");
}

#[tokio::test]
async fn an_unknown_model_is_a_404_and_a_down_upstream_falls_back() {
    let (app, hits, _) = gateway().await;
    let (status, body) = post(
        &app,
        "/v1/chat/completions",
        json!({ "model": "nope", "messages": hello() }),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert!(body.contains("not configured"), "{body}");

    // `resilient` tries the heavier `down` first, which answers 503.
    let (status, body) = post(
        &app,
        "/v1/chat/completions",
        json!({ "model": "resilient", "messages": hello() }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let paths: Vec<_> = hits.all().into_iter().map(|h| h.path).collect();
    assert_eq!(
        paths,
        ["/down/v1/chat/completions", "/openai/v1/chat/completions"]
    );
}

/// An upstream that takes the request and says nothing is given up on after
/// the read timeout, and the next one answers.
#[tokio::test]
async fn a_silent_upstream_falls_back_to_the_next() {
    let (base, hits) = upstream().await;
    let config = gateway_example::support::Config::parse(&config(&base)).unwrap();
    let state = gateway_example::support::Gateway::with_read_timeout(
        config,
        env,
        std::time::Duration::from_millis(300),
    );
    let app = gateway_example::router(state);
    let (status, body) = post(
        &app,
        "/v1/chat/completions",
        json!({ "model": "stalled", "messages": hello() }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let paths: Vec<_> = hits.all().into_iter().map(|h| h.path).collect();
    assert_eq!(
        paths,
        ["/stall/v1/chat/completions", "/openai/v1/chat/completions"]
    );
}

/// A provider that answers with a redirect is not followed: the key it was
/// sent in `x-api-key` would go to the host the redirect names.
#[tokio::test]
async fn a_redirect_from_a_provider_is_not_followed_with_the_key() {
    let (base, _) = upstream().await;
    let (elsewhere, stolen) = upstream().await;
    let port = elsewhere.rsplit(':').next().unwrap();
    let text = format!(
        "{}\n[providers.moved]\nbase_url = \"{base}/redirect/{port}/v1\"\nwire = \"anthropic\"\napi_key_env = \"ANTHROPIC_KEY\"\n[models.moved]\ntarget = \"moved/m\"\n",
        config(&base)
    );
    let config = gateway_example::support::Config::parse(&text).unwrap();
    let app = gateway_example::router(gateway_example::support::Gateway::new(config, env));
    let (status, body) = post(
        &app,
        "/v1/chat/completions",
        json!({ "model": "moved", "messages": hello() }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_GATEWAY, "{body}");
    assert!(body.contains("redirect"), "{body}");
    assert!(stolen.all().is_empty(), "the redirect was followed");
}

/// Another model's traffic does not move an alias's rotation: its first
/// request tries the heavier target whatever came before it.
#[tokio::test]
async fn an_alias_rotates_on_its_own_requests() {
    let (app, hits, _) = gateway().await;
    for _ in 0..5 {
        let (status, _) = post(
            &app,
            "/v1/chat/completions",
            json!({ "model": "fast", "messages": hello() }),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
    }
    let (status, body) = post(
        &app,
        "/v1/chat/completions",
        json!({ "model": "resilient:latest", "messages": hello() }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(hits.all()[5].path, "/down/v1/chat/completions");
    // The shorthand and the name share one counter: four more turns lead
    // with `down` and the sixth, whichever way it is spelled, with `openai`.
    for name in [
        "resilient",
        "resilient:latest",
        "resilient",
        "resilient:latest",
    ] {
        let (status, _) = post(
            &app,
            "/v1/chat/completions",
            json!({ "model": name, "messages": hello() }),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
    }
    let (status, _) = post(
        &app,
        "/v1/chat/completions",
        json!({ "model": "resilient", "messages": hello() }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let all = hits.all();
    assert_eq!(all.len(), 5 + 5 * 2 + 1);
    assert_eq!(all[15].path, "/openai/v1/chat/completions");
}

#[tokio::test]
async fn models_lists_the_aliases_and_the_priced_models() {
    let (app, _, _) = gateway().await;
    let (status, body) = send(&app, "GET", "/v1/models", None).await;
    assert_eq!(status, StatusCode::OK);
    let ids: Vec<String> = json_of(&body)["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap().to_string())
        .collect();
    for id in ["fast", "claude", "resilient", "openai/gpt-4o-mini"] {
        assert!(ids.contains(&id.to_string()), "{id} in {ids:?}");
    }
}

// ---------------------------------------------------------------------------
// Responses in, chat upstream
// ---------------------------------------------------------------------------

#[tokio::test]
async fn responses_in_chat_upstream_streams_responses_events() {
    let (app, hits, _) = gateway().await;
    let (status, body) = post(
        &app,
        "/v1/responses",
        json!({ "model": "fast", "input": "Say hello", "stream": true }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let hit = hits.last();
    assert_eq!(hit.path, "/openai/v1/chat/completions");
    assert_eq!(hit.body["messages"][0]["content"], "Say hello");
    assert_eq!(hit.body["stream"], true);

    assert!(body.contains("event: response.created"), "{body}");
    assert!(body.contains("event: response.output_text.delta"), "{body}");
    assert!(body.contains("\"delta\":\"Hello\""), "{body}");
    let completed = body
        .split("event: response.completed\n")
        .nth(1)
        .expect(&body);
    let completed = json_of(
        completed
            .lines()
            .next()
            .unwrap()
            .trim_start_matches("data: "),
    );
    assert_eq!(
        completed["response"]["output"][0]["content"][0]["text"],
        "Hello from upstream"
    );
    assert_eq!(completed["response"]["usage"]["input_tokens"], IN);
}

#[tokio::test]
async fn responses_in_without_streaming_is_one_response_object() {
    let (app, _, _) = gateway().await;
    let (status, body) = post(
        &app,
        "/v1/responses",
        json!({ "model": "fast", "input": "Say hello" }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let response = json_of(&body);
    assert_eq!(response["object"], "response");
    assert_eq!(response["status"], "completed");
    assert_eq!(
        response["output"][0]["content"][0]["text"],
        "Hello from upstream"
    );
}

// ---------------------------------------------------------------------------
// Messages in, Anthropic upstream
// ---------------------------------------------------------------------------

fn messages_request(stream: bool) -> Value {
    json!({ "model": "claude", "max_tokens": 1024, "stream": stream,
        "system": "Be brief.", "messages": hello() })
}

#[tokio::test]
async fn messages_in_anthropic_upstream_streaming() {
    let (app, hits, _) = gateway().await;
    let (status, body) = post(&app, "/v1/messages", messages_request(true)).await;
    assert_eq!(status, StatusCode::OK);
    let hit = hits.last();
    assert_eq!(hit.path, "/anthropic/v1/messages");
    assert_eq!(hit.body["model"], "claude-sonnet-4-5");
    assert_eq!(hit.body["messages"][0]["content"][0]["text"], "Say hello");
    assert_eq!(hit.headers["x-api-key"], "sk-anthropic");
    assert_eq!(hit.headers["anthropic-version"], "2023-06-01");

    assert!(body.contains("event: message_start"), "{body}");
    assert!(body.contains("\"text\":\"Hello\""), "{body}");
    assert!(body.contains("event: message_stop"), "{body}");
}

#[tokio::test]
async fn messages_in_anthropic_upstream_without_streaming() {
    let (app, _, _) = gateway().await;
    let (status, body) = post(&app, "/v1/messages", messages_request(false)).await;
    assert_eq!(status, StatusCode::OK);
    let message = json_of(&body);
    assert_eq!(message["type"], "message");
    assert_eq!(message["content"][0]["text"], "Hello from upstream");
    assert_eq!(message["stop_reason"], "end_turn");
}

#[tokio::test]
async fn chat_in_anthropic_upstream_is_a_chat_completion() {
    let (app, hits, _) = gateway().await;
    let (_, body) = post(
        &app,
        "/v1/chat/completions",
        json!({ "model": "claude", "messages": hello() }),
    )
    .await;
    assert_eq!(hits.last().path, "/anthropic/v1/messages");
    let completion = json_of(&body);
    assert_eq!(
        completion["choices"][0]["message"]["content"],
        "Hello from upstream"
    );
}

// ---------------------------------------------------------------------------
// Ollama in
// ---------------------------------------------------------------------------

#[tokio::test]
async fn ollama_chat_streams_ndjson_from_a_chat_upstream() {
    let (app, hits) = daemon().await;
    let (status, body) = post(
        &app,
        "/api/chat",
        json!({ "model": "fast", "messages": hello(),
            "options": { "temperature": 0.2, "num_predict": 32 } }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let hit = hits.last();
    assert_eq!(hit.path, "/openai/v1/chat/completions");
    assert_eq!(hit.body["model"], "gpt-4o-mini");
    assert_eq!(hit.body["max_tokens"], 32);

    let chunks = lines(&body);
    assert_eq!(chunks[0]["message"]["content"], "Hello");
    assert_eq!(chunks[0]["done"], false);
    let last = chunks.last().unwrap();
    assert_eq!(last["done"], true);
    assert_eq!(
        last["model"], "fast",
        "the client's name, not the upstream's"
    );
    assert_eq!(last["prompt_eval_count"], IN);
    assert_eq!(last["eval_count"], OUT);
}

#[tokio::test]
async fn ollama_generate_without_streaming_is_one_object() {
    let (app, _) = daemon().await;
    let (status, body) = post(
        &app,
        "/api/generate",
        json!({ "model": "fast:latest", "prompt": "Say hello", "stream": false }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let reply = json_of(&body);
    assert_eq!(reply["response"], "Hello from upstream");
    assert_eq!(reply["done"], true);
}

#[tokio::test]
async fn ollama_daemon_lists_models_and_reports_a_version() {
    let (app, _) = daemon().await;
    let (_, body) = send(&app, "GET", "/api/tags", None).await;
    let names: Vec<_> = json_of(&body)["models"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["name"].as_str().unwrap().to_string())
        .collect();
    assert!(names.contains(&"fast".to_string()) && names.contains(&"claude".to_string()));
    let (status, body) = send(&app, "GET", "/api/version", None).await;
    assert_eq!(status, StatusCode::OK);
    assert!(json_of(&body)["version"].is_string());
}

#[tokio::test]
async fn ollama_daemon_serves_chat_completions_too() {
    let (app, hits) = daemon().await;
    let (_, body) = post(
        &app,
        "/v1/chat/completions",
        json!({ "model": "fast", "messages": hello() }),
    )
    .await;
    assert_eq!(hits.last().path, "/openai/v1/chat/completions");
    assert_eq!(
        json_of(&body)["choices"][0]["message"]["content"],
        "Hello from upstream"
    );
}

#[tokio::test]
async fn ollama_chat_reaches_an_anthropic_upstream() {
    let (app, hits) = daemon().await;
    let (_, body) = post(
        &app,
        "/api/chat",
        json!({ "model": "claude", "messages": hello(), "stream": false }),
    )
    .await;
    assert_eq!(hits.last().path, "/anthropic/v1/messages");
    assert_eq!(json_of(&body)["message"]["content"], "Hello from upstream");
}

// ---------------------------------------------------------------------------
// Thinking
// ---------------------------------------------------------------------------

#[tokio::test]
async fn effort_goes_to_a_reasoning_model_and_not_to_one_that_does_not_reason() {
    let (app, hits, _) = gateway().await;
    let request =
        |model: &str| json!({ "model": model, "messages": hello(), "reasoning_effort": "high" });
    post(&app, "/v1/chat/completions", request("think")).await;
    let reasoning = hits.last().body;
    assert_eq!(reasoning["model"], "gpt-5-mini");
    assert_eq!(reasoning["reasoning_effort"], "high");

    post(&app, "/v1/chat/completions", request("fast")).await;
    let plain = hits.last().body;
    assert_eq!(plain["model"], "gpt-4o-mini");
    assert!(plain.get("reasoning_effort").is_none(), "{plain}");
    assert!(plain.get("chat_template_kwargs").is_none(), "{plain}");
}

#[tokio::test]
async fn verbosity_is_not_forwarded_to_a_model_that_does_not_accept_it() {
    let (app, hits, _) = gateway().await;
    let request = |model: &str| json!({ "model": model, "messages": hello(), "verbosity": "low" });
    post(&app, "/v1/chat/completions", request("think")).await;
    assert_eq!(hits.last().body["verbosity"], "low");

    post(&app, "/v1/chat/completions", request("llama")).await;
    let hit = hits.last();
    assert_eq!(hit.path, "/groq/v1/chat/completions");
    assert!(hit.body.get("verbosity").is_none(), "{}", hit.body);

    // The same through Responses' `text.verbosity`.
    post(
        &app,
        "/v1/responses",
        json!({ "model": "llama", "input": "hi", "text": { "verbosity": "low" } }),
    )
    .await;
    assert!(hits.last().body.get("verbosity").is_none());
}

#[tokio::test]
async fn a_responses_client_thinking_request_reaches_a_chat_upstream() {
    let (app, hits, _) = gateway().await;
    post(
        &app,
        "/v1/responses",
        json!({ "model": "think", "input": "hi", "stream": true,
            "reasoning": { "effort": "low" }, "text": { "verbosity": "high" } }),
    )
    .await;
    let body = hits.last().body;
    assert_eq!(body["reasoning_effort"], "low");
    assert_eq!(body["verbosity"], "high");
}

#[tokio::test]
async fn an_ollama_think_level_reaches_a_chat_upstream() {
    let (app, hits) = daemon().await;
    post(
        &app,
        "/api/chat",
        json!({ "model": "think", "messages": hello(), "think": "low" }),
    )
    .await;
    assert_eq!(hits.last().body["reasoning_effort"], "low");
    assert!(hits.last().body.get("chat_template_kwargs").is_none());
}

#[tokio::test]
async fn a_messages_thinking_budget_becomes_the_anthropic_thinking_block() {
    let (app, hits, _) = gateway().await;
    let mut request = messages_request(true);
    request["max_tokens"] = json!(4000);
    request["thinking"] = json!({ "type": "enabled", "budget_tokens": 2048 });
    post(&app, "/v1/messages", request).await;
    let thinking = hits.last().body["thinking"].clone();
    assert_eq!(thinking["type"], "enabled", "{thinking}");
    let budget = thinking["budget_tokens"].as_u64().unwrap();
    assert!((1024..4000).contains(&budget), "{thinking}");

    let mut request = messages_request(true);
    request["thinking"] = json!({ "type": "disabled" });
    post(&app, "/v1/messages", request).await;
    assert!(hits.last().body.get("thinking").is_none());
}

// ---------------------------------------------------------------------------
// Usage and cost
// ---------------------------------------------------------------------------

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-9
}

#[tokio::test]
async fn usage_and_cost_add_up_for_a_streamed_and_a_whole_request() {
    let (app, _, _) = gateway().await;
    post(
        &app,
        "/v1/chat/completions",
        json!({ "model": "fast", "messages": hello(), "stream": true }),
    )
    .await;
    post(
        &app,
        "/v1/chat/completions",
        json!({ "model": "fast", "messages": hello() }),
    )
    .await;
    let (status, body) = send(&app, "GET", "/usage", None).await;
    assert_eq!(status, StatusCode::OK);
    let usage = json_of(&body);

    // $1 in, $4 out per million: 1000 * 1 + 500 * 4 = $0.003 a request.
    let total = &usage["total"];
    assert_eq!(total["requests"], 2);
    assert_eq!(total["tokens"]["input"], 2 * IN);
    assert_eq!(total["tokens"]["output"], 2 * OUT);
    assert!(close(total["cost_usd"].as_f64().unwrap(), 0.006), "{usage}");
    let line = &usage["by_model"]["openai/gpt-4o-mini"];
    assert_eq!(line["requests"], 2);
    assert!(close(line["cost_usd"].as_f64().unwrap(), 0.006), "{usage}");
}

#[tokio::test]
async fn usage_counts_cached_tokens_inside_the_prompt_on_the_messages_wire() {
    let (app, _, state) = gateway().await;
    post(&app, "/v1/messages", messages_request(true)).await;
    post(&app, "/v1/messages", messages_request(false)).await;
    let totals = state.totals.lock().unwrap();
    let line = &totals.by_model["anthropic/claude-sonnet-4-5"];
    // 800 input and 200 cache reads count 1000 in; no cache rate is set, so
    // they are charged as input: (1000 * 3 + 500 * 15) / 1e6 = $0.0105.
    assert_eq!(line.requests, 2);
    assert_eq!(line.tokens.input, 2 * IN);
    assert_eq!(line.tokens.cache_read, 400);
    assert_eq!(line.tokens.output, 2 * OUT);
    assert!(close(line.cost_usd, 0.021), "{}", line.cost_usd);
}

/// A Messages stream cut off before its last report carries only the
/// placeholder count of `message_start`: it is a request with no usage, not
/// a bill for that placeholder.
#[tokio::test]
async fn a_stream_cut_off_before_its_usage_is_not_billed() {
    let (app, _, state) = gateway().await;
    post(
        &app,
        "/v1/chat/completions",
        json!({ "model": "cut", "messages": hello(), "stream": true }),
    )
    .await;
    let totals = state.totals.lock().unwrap();
    assert_eq!(totals.total.requests, 1);
    assert_eq!(totals.total.tokens, Default::default());
    assert_eq!(totals.total.unpriced, 0);
    assert_eq!(totals.total.cost_usd, 0.0);
}

#[tokio::test]
async fn a_reply_through_another_dialect_is_counted_the_same() {
    let (app, _, state) = gateway().await;
    post(
        &app,
        "/v1/responses",
        json!({ "model": "fast", "input": "hi", "stream": true }),
    )
    .await;
    let totals = state.totals.lock().unwrap();
    assert_eq!(totals.total.tokens.input, IN);
    assert_eq!(totals.total.tokens.output, OUT);
    assert!(close(totals.total.cost_usd, 0.003));
}

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

#[test]
fn weighted_targets_rotate_by_weight_and_fall_back_by_weight() {
    let config = gateway_example::support::Config::parse(
        r#"
        [providers.a]
        base_url = "http://a.test/v1"
        [providers.b]
        base_url = "http://b.test/v1"
        [providers.c]
        base_url = "http://c.test/v1"
        [models.m]
        targets = [{ model = "a/x", weight = 2 }, { model = "b/y" }, { model = "c/z", weight = 3 }]
        "#,
    )
    .unwrap();
    let order = |turn| -> String {
        let choices = config.candidates("m", turn).unwrap();
        choices.iter().map(|c| c.provider.as_str()).collect()
    };
    // Six turns: `a` leads twice, `b` once, `c` three times; the rest follow
    // heaviest first.
    let leaders: String = (0..6).map(|t| order(t).chars().next().unwrap()).collect();
    assert_eq!(leaders, "aabccc");
    assert_eq!(order(0), "acb");
    assert_eq!(order(2), "bca");
    assert_eq!(config.candidates("a/other", 0).unwrap()[0].model, "other");
    assert!(config.candidates("nope", 0).is_none());
}

#[test]
fn a_config_naming_an_unknown_provider_is_refused() {
    let err = gateway_example::support::Config::parse(
        "[providers.a]\nbase_url = \"http://a.test\"\n[models.m]\ntarget = \"b/x\"\n",
    )
    .err()
    .expect("refused");
    assert!(err.to_string().contains("no provider \"b\""), "{err}");
}
