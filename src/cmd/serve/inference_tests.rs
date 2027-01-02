//! What `/metrics` says of inference requests, through the daemon's own
//! routes against an engine that answers, breaks or hangs as it is told.
//! Each test names its own models, as the registry is the process's.

use super::test_support::*;
use super::*;
use crate::metrics::GLOBAL_COUNTER_TEST_LOCK;
use crate::usage::{Decoder, Dialect};
use serde_json::{json, Value};
use tokio::sync::Notify;

/// 10 prompt tokens, 3 of them cached, and 5 generated in 100 ms.
fn timings() -> Value {
    json!({ "prompt_n": 7, "cache_n": 3, "predicted_n": 5, "predicted_ms": 100.0 })
}

fn event(v: Value) -> Bytes {
    Bytes::from(format!("data: {v}\n\n"))
}

/// Says when a request without an answer has come in.
static ASKED: Notify = Notify::const_new();
/// Lets a reply that is to break off do so.
static BREAK: Notify = Notify::const_new();
/// The first token of every reply.
const TOKEN: &str = "river";

/// The engine: what it does is the last word of the prompt.
async fn engine(uri: axum::http::Uri, Json(request): Json<Value>) -> Response {
    let text = request.to_string();
    let told = |what: &str| text.contains(what);
    if told("SILENT") {
        ASKED.notify_one();
        std::future::pending::<()>().await;
    }
    for status in [400u16, 404, 429, 500, 503] {
        if told(&format!("STATUS{status}")) {
            let error = json!({ "error": { "message": "told to" } });
            return (StatusCode::from_u16(status).unwrap(), Json(error)).into_response();
        }
    }
    if uri.path() == "/v1/embeddings" {
        let mut reply =
            json!({ "object": "list", "data": [{ "index": 0, "embedding": [1.0, 0.0] }] });
        if !told("UNCOUNTED") {
            let tokens = if told("ZERO") { 0 } else { 10 };
            reply["usage"] = json!({ "prompt_tokens": tokens, "total_tokens": tokens });
        }
        return Json(reply).into_response();
    }
    if uri.path() == "/v1/rerank" {
        let mut reply =
            json!({ "object": "list", "results": [{ "index": 0, "relevance_score": 0.9 }] });
        if told("TIMED") {
            reply["timings"] = timings();
        } else if !told("UNCOUNTED") {
            reply["usage"] = json!({ "prompt_tokens": 10, "total_tokens": 10 });
        }
        return Json(reply).into_response();
    }
    let completions = uri.path() == "/v1/completions";
    let mut end = json!({ "id": "c", "model": "m", "choices": [] });
    if !told("UNCOUNTED") {
        end["timings"] = timings();
    }
    if request["stream"] != true {
        end["choices"] = match completions {
            true => json!([{ "index": 0, "text": TOKEN, "finish_reason": "stop" }]),
            false => json!([{ "index": 0, "finish_reason": "stop",
                              "message": { "role": "assistant", "content": TOKEN } }]),
        };
        return Json(end).into_response();
    }
    let token = |text: &str| {
        let choice = match completions {
            true => json!({ "index": 0, "text": text }),
            false => json!({ "index": 0, "delta": { "content": text } }),
        };
        event(json!({ "id": "c", "model": "m", "choices": [choice] }))
    };
    let stop = event(json!({ "id": "c", "model": "m",
        "choices": [{ "index": 0, "delta": {}, "text": "", "finish_reason": "stop" }] }));
    let opening = futures::stream::iter([token(TOKEN)].map(Ok::<_, std::io::Error>));
    let body = if told("HOLD") {
        opening.chain(futures::stream::pending()).boxed()
    } else if told("BREAK") {
        let dies = futures::stream::once(async {
            BREAK.notified().await;
            Err(std::io::Error::other("told to"))
        });
        opening.chain(dies).boxed()
    } else {
        let rest = [token("b"), stop, event(end), "data: [DONE]\n\n".into()];
        opening.chain(futures::stream::iter(rest.map(Ok))).boxed()
    };
    (
        [("content-type", "text/event-stream")],
        Body::from_stream(body),
    )
        .into_response()
}

async fn serve_engine() -> u16 {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let app = Router::new().fallback(axum::routing::post(engine));
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    port
}

/// A daemon with metrics on.
struct Daemon {
    state: AppState,
    base: String,
    engine: u16,
}

impl Daemon {
    async fn new() -> Self {
        let state = test_state();
        Self {
            base: serve_router_with(state.clone(), true).await,
            engine: serve_engine().await,
            state,
        }
    }

    /// `model`, loaded.
    async fn load(&self, model: &str) {
        let mut loaded = running_model_fixture(None, Duration::ZERO, 0);
        loaded.port = self.engine;
        let key = running_key(&self.state, model);
        let mut mgr = self.state.0.manager.lock().await;
        mgr.running.insert(key, loaded);
    }

    /// A request on a connection of its own.
    fn ask(&self, route: &str, model: &str, text: &str, stream: bool) -> reqwest::RequestBuilder {
        let (path, body) = request(route, model, text, stream);
        Client::new()
            .post(format!("{}{path}", self.base))
            .json(&body)
    }
}

/// The path and body that ask `text` of `model` on `route`.
fn request(route: &str, model: &str, text: &str, stream: bool) -> (String, Value) {
    let chat = json!([{ "role": "user", "content": text }]);
    let body = match route {
        "/v1/chat/completions" | "/api/chat" => {
            json!({ "model": model, "messages": chat, "stream": stream })
        }
        "/v1/completions" | "/api/generate" => {
            json!({ "model": model, "prompt": text, "stream": stream })
        }
        "/v1/messages" => {
            json!({ "model": model, "messages": chat, "stream": stream, "max_tokens": 9 })
        }
        "/v1/responses" | "/v1/embeddings" | "/api/embed" => {
            json!({ "model": model, "input": text, "stream": stream })
        }
        "/api/embeddings" => json!({ "model": model, "prompt": text }),
        "/v1/rerank" => json!({ "model": model, "query": text, "documents": ["a"] }),
        "/v1beta/models" | "gemini" => {
            let method = match stream {
                true => "streamGenerateContent?alt=sse",
                false => "generateContent",
            };
            let path = match route {
                "gemini" => {
                    let model = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(model);
                    format!("/gemini/{model}/v1beta/models/x:{method}")
                }
                route => format!("{route}/{model}:{method}"),
            };
            return (
                path,
                json!({ "contents": [{ "role": "user", "parts": [{ "text": text }] }] }),
            );
        }
        route => unreachable!("{route}"),
    };
    (route.to_string(), body)
}

const GENERATING: [&str; 8] = [
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/messages",
    "/v1/responses",
    "/api/chat",
    "/api/generate",
    "/v1beta/models",
    "gemini",
];

/// The value of `family{model,target}`, with `outcome` where it has one.
pub(super) fn value(model: &str, target: &str, family: &str, outcome: &str) -> f64 {
    let outcome = match outcome {
        "" => String::new(),
        outcome => format!(",outcome=\"{outcome}\""),
    };
    let series = format!("llmman_{family}{{model=\"{model}\",target=\"{target}\"{outcome}}} ");
    let rendered = rendered_registry();
    let value = rendered.lines().find_map(|l| l.strip_prefix(&series));
    value.map_or(0.0, |v| v.parse().unwrap())
}

const REQUESTS: &str = "inference_requests_total";

/// Waits for `n` requests with `outcome`: one is counted a moment after its
/// client has all of the reply, or has left.
pub(super) async fn finished(model: &str, target: &str, outcome: &str, n: f64) {
    for _ in 0..3000 {
        if value(model, target, REQUESTS, outcome) >= n {
            break;
        }
        sleep(Duration::from_millis(10)).await;
    }
    let rendered = rendered_registry();
    let about = |l: &&str| l.starts_with("llmman_inference") && l.contains(target);
    let seen: Vec<_> = rendered.lines().filter(about).collect();
    assert_eq!(
        value(model, target, REQUESTS, outcome),
        n,
        "{model} {target} {outcome}: {seen:#?}"
    );
}

/// Reads a reply up to its first token, which the daemon has then seen.
async fn first_token(reply: &mut reqwest::Response) {
    let mut read = Vec::new();
    while !String::from_utf8_lossy(&read).contains(TOKEN) {
        read.extend(reply.chunk().await.unwrap().expect("a token"));
    }
}

/// The canonical name of this test's model for a route.
fn model_for(test: &str, route: &str, stream: bool) -> String {
    let route = route.trim_start_matches('/').replace('/', "-");
    let kind = if stream { "streamed" } else { "whole" };
    format!("docker.io/ai/{test}-{route}-{kind}:latest")
}

#[tokio::test]
async fn every_route_counts_the_engines_tokens_and_times_them() {
    let daemon = Daemon::new().await;
    for route in GENERATING {
        for stream in [true, false] {
            let model = model_for("counted", route, stream);
            daemon.load(&model).await;
            let reply = daemon
                .ask(route, &model, "hi", stream)
                .send()
                .await
                .unwrap();
            assert_eq!(reply.status(), StatusCode::OK, "{model}");
            reply.bytes().await.unwrap();
            finished(&model, "local", "ok", 1.0).await;
            let of = |family| value(&model, "local", family, "");
            assert_eq!(of("prompt_tokens_total"), 10.0, "{model}");
            assert_eq!(of("cached_prompt_tokens_total"), 3.0, "{model}");
            assert_eq!(of("generated_tokens_total"), 5.0, "{model}");
            assert_eq!(of("inference_requests_without_usage_total"), 0.0, "{model}");
            // The engine's own 100 ms for 5 tokens.
            assert_eq!(of("time_per_output_token_seconds_count"), 1.0, "{model}");
            let per_token = of("time_per_output_token_seconds_sum");
            assert!((per_token - 0.02).abs() < 1e-9, "{model}: {per_token}");
            // Sent whole within the 100 ms it claims to have taken, a reply
            // cannot say when it began.
            if stream {
                assert_eq!(of("time_to_first_token_seconds_count"), 1.0, "{model}");
            }
        }
    }
}

#[tokio::test]
async fn embeddings_and_reranking_count_their_prompt_and_time_no_token() {
    let daemon = Daemon::new().await;
    for route in [
        "/v1/embeddings",
        "/v1/rerank",
        "/api/embed",
        "/api/embeddings",
    ] {
        let model = model_for("embedded", route, false);
        daemon.load(&model).await;
        let reply = daemon.ask(route, &model, "hi", false).send().await.unwrap();
        assert_eq!(reply.status(), StatusCode::OK, "{model}");
        reply.bytes().await.unwrap();
        finished(&model, "local", "ok", 1.0).await;
        let of = |family| value(&model, "local", family, "");
        assert_eq!(of("prompt_tokens_total"), 10.0, "{model}");
        assert_eq!(of("generated_tokens_total"), 0.0, "{model}");
        assert_eq!(of("time_to_first_token_seconds_count"), 0.0, "{model}");
        assert_eq!(of("time_per_output_token_seconds_count"), 0.0, "{model}");
    }
}

/// A rerank times no token even when the engine sends timings; a chat reply
/// with the same timings is timed.
#[tokio::test]
async fn a_rerank_the_engine_timed_times_no_token() {
    let daemon = Daemon::new().await;
    for (route, timed) in [("/v1/chat/completions", 1.0), ("/v1/rerank", 0.0)] {
        let model = model_for("timed", route, false);
        daemon.load(&model).await;
        let reply = daemon
            .ask(route, &model, "TIMED", false)
            .send()
            .await
            .unwrap();
        assert_eq!(reply.status(), StatusCode::OK, "{model}");
        reply.bytes().await.unwrap();
        finished(&model, "local", "ok", 1.0).await;
        let of = |family| value(&model, "local", family, "");
        assert_eq!(of("generated_tokens_total"), 5.0, "{model}");
        assert_eq!(of("time_per_output_token_seconds_count"), timed, "{model}");
    }
}

#[tokio::test]
async fn a_forwarded_legacy_embedding_preserves_prompt_usage() {
    let model = "docker.io/ai/legacy-peer-embedding:latest";
    let peer = Daemon::new().await;
    peer.load(model).await;
    let store = tempfile::tempdir().unwrap();
    let mut inner = test_inner(store.path().to_path_buf());
    inner.peers = vec![peer.base.clone()];
    let origin = serve_router_with(AppState(Arc::new(inner)), true).await;
    let client = Client::new();

    for (prompt, requests, tokens, without_usage) in [
        ("hi", 1.0, 10.0, 0.0),
        ("ZERO", 2.0, 10.0, 0.0),
        ("UNCOUNTED", 3.0, 10.0, 1.0),
        ("", 3.0, 10.0, 1.0),
    ] {
        let reply = client
            .post(format!("{origin}/api/embeddings"))
            .json(&json!({ "model": model, "prompt": prompt, "options": { "num_thread": 2 } }))
            .send()
            .await
            .unwrap();
        assert_eq!(reply.status(), StatusCode::OK);
        assert!(!reply.headers().contains_key("x-llmman-prompt-tokens"));
        let vector = if prompt.is_empty() {
            &[][..]
        } else {
            &[1.0, 0.0]
        };
        assert_eq!(
            reply.json::<Value>().await.unwrap(),
            json!({ "embedding": vector })
        );

        for target in ["peer", "local"] {
            finished(model, target, "ok", requests).await;
            assert_eq!(value(model, target, "prompt_tokens_total", ""), tokens);
            assert_eq!(
                value(model, target, "inference_requests_without_usage_total", ""),
                without_usage
            );
        }
    }
}

#[tokio::test]
async fn a_forwarded_embed_preserves_incomplete_usage() {
    let model = "docker.io/ai/peer-embed-usage:latest";
    let peer = Daemon::new().await;
    peer.load(model).await;
    let store = tempfile::tempdir().unwrap();
    let mut inner = test_inner(store.path().to_path_buf());
    inner.peers = vec![peer.base.clone()];
    let origin = serve_router_with(AppState(Arc::new(inner)), true).await;
    let client = Client::new();

    for (input, vectors, count, requests, tokens, without_usage) in [
        (json!("hi"), 1, 10, 1.0, 10.0, 0.0),
        (json!("ZERO"), 1, 0, 2.0, 10.0, 0.0),
        (json!("UNCOUNTED"), 1, 0, 3.0, 10.0, 1.0),
        (json!(["hi", "UNCOUNTED"]), 2, 10, 4.0, 20.0, 2.0),
        (json!(""), 0, 0, 4.0, 20.0, 2.0),
    ] {
        let reply = client
            .post(format!("{origin}/api/embed"))
            .json(&json!({ "model": model, "input": input, "options": { "num_thread": 2 } }))
            .send()
            .await
            .unwrap();
        assert_eq!(reply.status(), StatusCode::OK, "{input}");
        assert!(!reply
            .headers()
            .contains_key("x-llmman-embed-usage-incomplete"));
        let body = reply.json::<Value>().await.unwrap();
        assert_eq!(
            body,
            json!({
                "model": model,
                "embeddings": vec![[1.0, 0.0]; vectors],
                "total_duration": body["total_duration"].as_u64().unwrap(),
                "load_duration": body["load_duration"].as_u64().unwrap(),
                "prompt_eval_count": count,
            }),
            "{input}"
        );

        for target in ["local", "peer"] {
            finished(model, target, "ok", requests).await;
            assert_eq!(value(model, target, "prompt_tokens_total", ""), tokens);
            assert_eq!(
                value(model, target, "inference_requests_without_usage_total", ""),
                without_usage,
                "{input} via {target}"
            );
        }
    }

    let reply = peer
        .ask("/api/embed", model, "UNCOUNTED", false)
        .send()
        .await
        .unwrap();
    assert_eq!(reply.status(), StatusCode::OK);
    assert!(!reply
        .headers()
        .contains_key("x-llmman-embed-usage-incomplete"));
    reply.bytes().await.unwrap();
}

#[tokio::test]
async fn a_reply_without_usage_is_counted_as_one() {
    let daemon = Daemon::new().await;
    for (route, stream) in [
        ("/v1/chat/completions", true),
        ("/v1/chat/completions", false),
        ("/v1/embeddings", false),
        ("/v1/rerank", false),
        ("/api/embed", false),
        ("/api/embeddings", false),
    ] {
        let model = model_for("uncounted", route, stream);
        daemon.load(&model).await;
        let ask = daemon.ask(route, &model, "UNCOUNTED", stream);
        ask.send().await.unwrap().bytes().await.unwrap();
        finished(&model, "local", "ok", 1.0).await;
        let of = |family| value(&model, "local", family, "");
        assert_eq!(of("inference_requests_without_usage_total"), 1.0, "{model}");
        assert_eq!(of("prompt_tokens_total"), 0.0);
        assert_eq!(of("generated_tokens_total"), 0.0);
        assert_eq!(of("time_per_output_token_seconds_count"), 0.0);
    }
}

/// A 200 was sent, so only the end of the reply can say it failed.
#[tokio::test]
async fn an_engine_that_dies_in_mid_reply_is_a_failure_on_every_route() {
    let daemon = Daemon::new().await;
    for route in GENERATING {
        let model = model_for("broken", route, true);
        daemon.load(&model).await;
        let mut reply = daemon
            .ask(route, &model, "BREAK", true)
            .send()
            .await
            .unwrap();
        first_token(&mut reply).await;
        BREAK.notify_one();
        let _ = reply.bytes().await;
        finished(&model, "local", "failed", 1.0).await;
        assert_eq!(value(&model, "local", REQUESTS, "ok"), 0.0, "{model}");
        let of = |family| value(&model, "local", family, "");
        assert_eq!(of("time_to_first_token_seconds_count"), 1.0, "{model}");
        assert_eq!(of("time_per_output_token_seconds_count"), 0.0, "{model}");
    }
}

#[tokio::test]
async fn a_client_that_leaves_is_a_cancellation_before_and_after_the_first_token() {
    let _serialised = GLOBAL_COUNTER_TEST_LOCK.lock().await;
    let daemon = Daemon::new().await;
    for route in GENERATING {
        let model = model_for("left", route, true);
        daemon.load(&model).await;
        tokio::select! {
            _ = daemon.ask(route, &model, "SILENT", true).send() => panic!("{model} answered"),
            () = ASKED.notified() => {}
        }
        finished(&model, "local", "cancelled", 1.0).await;
        let first_tokens = || value(&model, "local", "time_to_first_token_seconds_count", "");
        assert_eq!(first_tokens(), 0.0, "{model}");

        let mut reply = daemon
            .ask(route, &model, "HOLD", true)
            .send()
            .await
            .unwrap();
        first_token(&mut reply).await;
        drop(reply);
        finished(&model, "local", "cancelled", 2.0).await;
        assert_eq!(first_tokens(), 1.0, "{model}");
        assert_eq!(value(&model, "local", REQUESTS, "ok"), 0.0, "{model}");
    }
}

#[tokio::test]
async fn an_error_status_says_the_outcome() {
    let daemon = Daemon::new().await;
    let route = "/v1/chat/completions";
    for (told, outcome) in [
        ("STATUS400", "client_error"),
        ("STATUS404", "not_found"),
        ("STATUS429", "rejected"),
        ("STATUS500", "failed"),
        ("STATUS503", "failed"),
    ] {
        for stream in [true, false] {
            let model = model_for(&told.to_lowercase(), route, stream);
            daemon.load(&model).await;
            let ask = daemon.ask(route, &model, told, stream);
            ask.send().await.unwrap().bytes().await.unwrap();
            finished(&model, "local", outcome, 1.0).await;
            let without = value(
                &model,
                "local",
                "inference_requests_without_usage_total",
                "",
            );
            assert_eq!(without, 0.0, "{model}: there was no reply to count");
        }
    }
}

/// Loading and unloading a model through a generating route is neither.
#[tokio::test]
async fn a_request_that_generates_nothing_is_not_counted() {
    let daemon = Daemon::new().await;
    let model = "docker.io/ai/only-loaded:latest";
    daemon.load(model).await;
    for body in [
        json!({ "model": model, "messages": [] }),
        json!({ "model": model, "messages": [], "keep_alive": 0 }),
    ] {
        let ask = Client::new().post(format!("{}/api/chat", daemon.base));
        let reply = ask.json(&body).send().await.unwrap();
        assert_eq!(reply.status(), StatusCode::OK);
        reply.bytes().await.unwrap();
    }
    assert!(!rendered_registry().contains(&format!("{{model=\"{model}\",target=")));
}

/// A full queue, a model nobody has, a load under way that nobody waits
/// for any more and one that fails: none was loaded, and only the stored
/// ones become a label.
#[tokio::test]
async fn requests_that_never_reach_a_model_keep_its_name_out_of_the_labels() {
    let _serialised = GLOBAL_COUNTER_TEST_LOCK.lock().await;
    let store = tempfile::tempdir().unwrap();
    let mut inner = test_inner(store.path().to_path_buf());
    inner.max_queue = 1;
    let state = AppState(Arc::new(inner));
    let base = serve_router_with(state.clone(), true).await;
    let send = |model: &str| {
        let (path, body) = request("/api/chat", model, "hi", false);
        Client::new()
            .post(format!("{base}{path}"))
            .json(&body)
            .send()
    };
    let nowhere = |outcome| value("other", "none", REQUESTS, outcome);

    // Loopback, and nothing listens there: no pull leaves this machine.
    let invented = "127.0.0.1:1/invented/by-a-client:latest";
    let before = nowhere("rejected");
    {
        let _full = try_admit(usize::MAX).unwrap();
        let reply = send(invented).await.unwrap();
        assert_eq!(reply.status(), StatusCode::SERVICE_UNAVAILABLE);
    }
    finished("other", "none", "rejected", before + 1.0).await;

    let failures = |model: &str| {
        let series = format!("llmman_model_load_failures_total{{model=\"{model}\"}} ");
        let rendered = rendered_registry();
        let value = rendered.lines().find_map(|l| l.strip_prefix(&series));
        value.map(|v| v.parse::<u64>().unwrap())
    };
    let unknown = failures("other").expect("there from the first scrape");
    let reply = send(invented).await.unwrap();
    assert!(reply.status().is_server_error(), "{}", reply.status());
    assert_eq!(failures("other"), Some(unknown + 1));
    assert!(!rendered_registry().contains("invented"));

    // Stored, and with nothing in it an engine could load.
    let stored = "docker.io/ai/unloadable:latest";
    store_unloadable(&state, stored);
    assert_eq!(failures(stored), None);
    let load_id = load_identity(&state.0.store_path, stored).unwrap();
    let before = nowhere("cancelled");
    {
        let _loading = acquire_load_lock(&load_id).await;
        tokio::select! {
            _ = send(stored) => panic!("answered"),
            () = async {
                loop {
                    // The scrape itself never waits for the load.
                    let scrape = Client::new().get(format!("{base}/metrics")).send();
                    let scrape = scrape.await.unwrap().text().await.unwrap();
                    if !scrape.contains("llmman_scheduling_requests_in_flight 0\n") {
                        break;
                    }
                    sleep(Duration::from_millis(5)).await;
                }
            } => {}
        }
        finished("other", "none", "cancelled", before + 1.0).await;
    }
    let reply = send(stored).await.unwrap();
    assert!(reply.status().is_server_error(), "{}", reply.status());
    finished(stored, "local", "failed", 1.0).await;
    assert_eq!(failures(stored), Some(1));
    // Everything an alert may ask of the model is there already.
    let rendered = rendered_registry();
    for zero in [
        "llmman_model_loads_total{model=\"docker.io/ai/unloadable:latest\"} 0\n",
        "llmman_model_unloads_total{model=\"docker.io/ai/unloadable:latest\",reason=\"crashed\"} 0\n",
        "llmman_generated_tokens_total{model=\"docker.io/ai/unloadable:latest\",target=\"local\"} 0\n",
    ] {
        assert!(rendered.contains(zero), "{zero} in:\n{rendered}");
    }
}

pub(super) fn store_unloadable(state: &AppState, reference: &str) {
    let store = OciStore::open(&state.0.store_path).unwrap();
    let layer = store.write_blob("text/plain", b"not a model").unwrap();
    let config = store
        .write_blob("application/vnd.cncf.model.config.v1+json", b"{}")
        .unwrap();
    let manifest = crate::storage::oci::Manifest {
        schema_version: 2,
        media_type: "application/vnd.oci.image.manifest.v1+json".into(),
        artifact_type: None,
        config,
        layers: vec![layer],
        annotations: None,
    };
    let manifest = serde_json::to_vec(&manifest).unwrap();
    let desc = store
        .write_blob("application/vnd.oci.image.manifest.v1+json", &manifest)
        .unwrap();
    store.tag(desc, reference).unwrap();
}

/// Peers and providers are apart from what runs here, and a provider that
/// answers for a model it does not list adds one series and no more.
#[tokio::test]
async fn the_target_label_says_who_generated() {
    use super::inference::{note_listed, Meter};
    use super::usage::{note_target, Capture};
    let peer = || {
        Target::Peer(Arc::new(PeerTarget {
            origin: "http://peer.invalid".into(),
            api_key: None,
        }))
    };
    let hosted = || remote_target("http://provider.invalid/v1");
    for (model, target, listed, status, label, route, outcome) in [
        (
            "peer/has-it",
            peer(),
            false,
            200u16,
            "peer/has-it",
            "peer",
            "ok",
        ),
        (
            "peer/lacks-it",
            peer(),
            false,
            404,
            "other",
            "peer",
            "not_found",
        ),
        (
            "llmman.provider/mockprov/listed",
            hosted(),
            true,
            200,
            "llmman.provider/mockprov/listed",
            "hosted",
            "ok",
        ),
        (
            "llmman.provider/mockprov/listed-but-down",
            hosted(),
            true,
            503,
            "llmman.provider/mockprov/listed-but-down",
            "hosted",
            "failed",
        ),
        (
            "llmman.provider/mockprov/made-up",
            hosted(),
            false,
            200,
            "llmman.provider/mockprov/other",
            "hosted",
            "ok",
        ),
    ] {
        let before = value(label, route, REQUESTS, outcome);
        let capture = Arc::new(StdMutex::new(Capture::default()));
        let mut meter = Meter::new("/v1/chat/completions", "", &capture).unwrap();
        super::usage::scoped(capture, async {
            note_listed(listed);
            note_target(model, &target);
        })
        .await;
        let status = StatusCode::from_u16(status).unwrap();
        meter.answered(status, false);
        if status.is_success() {
            meter.body_ended(true);
            let reply = Decoder::new(Dialect::OpenAi, None, false);
            meter.judge(&reply, &[]);
        }
        drop(meter);
        assert_eq!(
            value(label, route, REQUESTS, outcome),
            before + 1.0,
            "{model}"
        );
        if model != label {
            assert!(!rendered_registry().contains(model), "{model}");
        }
    }
}

/// `/metrics` where only this machine reaches it: to a scraper by any
/// loopback name, not to a page whose own name was pointed here nor to one
/// of another site.
#[tokio::test]
async fn the_default_scrape_endpoint_answers_loopback_names_only() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/metrics", listener.local_addr().unwrap());
    let app = build_router(test_state(), MetricsAccess::Local);
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let get = |host: &'static str, origin: Option<&'static str>| {
        let mut ask = Client::new().get(&url).header("host", host);
        if let Some(origin) = origin {
            ask = ask.header("origin", origin);
        }
        async move { ask.send().await.unwrap() }
    };
    for host in ["127.0.0.1:17434", "localhost", "[::1]:17434", "LOCALHOST:1"] {
        assert_eq!(get(host, None).await.status(), StatusCode::OK, "{host}");
    }
    for (host, origin) in [
        ("rebound.example:17434", None),
        ("192.0.2.1", None),
        ("localhost.rebound.example", None),
        ("127.0.0.1:17434", Some("https://site.example")),
        ("127.0.0.1:17434", Some("null")),
    ] {
        let reply = get(host, origin).await;
        assert_eq!(reply.status(), StatusCode::FORBIDDEN, "{host} {origin:?}");
        assert!(!reply.text().await.unwrap().contains("llmman_build_info"));
    }
    // One allowed to use the API still may not read a scrape.
    let page = get("localhost:17434", Some("http://localhost:3000")).await;
    assert!(!page.headers().contains_key("access-control-allow-origin"));
}

#[tokio::test]
async fn ollama_requests_without_keep_alive_preserve_the_loaded_models_keep_alive() {
    let daemon = Daemon::new().await;
    let client = Client::new();
    let model = "docker.io/ai/keep-alive-omitted:latest";
    daemon.load(model).await;
    let key = running_key(&daemon.state, model);

    let cases = [
        (
            "/api/chat",
            json!({ "model": model, "messages": [{ "role": "user", "content": "hi" }], "stream": false }),
        ),
        (
            "/api/generate",
            json!({ "model": model, "prompt": "hi", "stream": false }),
        ),
        ("/api/chat", json!({ "model": model, "messages": [] })),
        ("/api/generate", json!({ "model": model, "prompt": "" })),
        ("/api/embed", json!({ "model": model, "input": "hi" })),
    ];
    for (route, body) in cases {
        for initial in [None, Some(Duration::from_secs(3600))] {
            daemon
                .state
                .0
                .manager
                .lock()
                .await
                .running
                .get_mut(&key)
                .unwrap()
                .keep_alive = initial;
            let reply = client
                .post(format!("{}{route}", daemon.base))
                .json(&body)
                .send()
                .await
                .unwrap();
            let status = reply.status();
            let text = reply.text().await.unwrap();
            assert_eq!(status, StatusCode::OK, "{route} {body}: {text}");
            for _ in 0..100 {
                if daemon.state.0.manager.lock().await.running[&key].in_flight == 0 {
                    break;
                }
                sleep(Duration::from_millis(10)).await;
            }
            assert_eq!(
                daemon.state.0.manager.lock().await.running[&key].keep_alive,
                initial,
                "{route} {body}"
            );
        }

        for (explicit, expected) in [
            (json!(30), Some(Duration::from_secs(30))),
            (json!(-1), None),
        ] {
            let mut body = body.clone();
            body["keep_alive"] = explicit;
            let reply = client
                .post(format!("{}{route}", daemon.base))
                .json(&body)
                .send()
                .await
                .unwrap();
            assert_eq!(reply.status(), StatusCode::OK, "{route} {body}");
            reply.bytes().await.unwrap();
            for _ in 0..100 {
                if daemon.state.0.manager.lock().await.running[&key].in_flight == 0 {
                    break;
                }
                sleep(Duration::from_millis(10)).await;
            }
            assert_eq!(
                daemon.state.0.manager.lock().await.running[&key].keep_alive,
                expected,
                "{route} {body}"
            );
        }
    }
}
