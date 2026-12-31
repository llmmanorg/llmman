//! Whose error object each route answers with, that a relayed one is not
//! touched, and `"stream": false` on a pull and a push.

use super::inference_tests::{finished, store_unloadable};
use super::test_support::*;
use super::usage_tests::HeldCatalog;
use super::*;
use serde_json::{json, Value};
use tower::ServiceExt as _;

/// What [`error_text`] is to find.
#[derive(Clone, Copy, Debug)]
enum Shape {
    Text,
    OpenAi,
    Anthropic,
    Gemini,
}
use Shape::{Anthropic, Gemini, OpenAi, Text};

/// A generating route under `/gemini`, its model `docker.io/ai/m:latest`.
const GEMINI: &str = "/gemini/ZG9ja2VyLmlvL2FpL206bGF0ZXN0/v1beta/models/x:generateContent";

/// The message of `body`, which is exactly an error of `shape`.
fn error_text(shape: Shape, status: u16, body: &[u8], label: &str) -> String {
    let body: Value = serde_json::from_slice(body)
        .unwrap_or_else(|e| panic!("{label}: {e}: {}", String::from_utf8_lossy(body)));
    let (message, kind) = match shape {
        Text => (&body["error"], &Value::Null),
        OpenAi | Anthropic => (&body["error"]["message"], &body["error"]["type"]),
        Gemini => (&body["error"]["message"], &body["error"]["status"]),
    };
    let expected = match shape {
        Text => json!({ "error": message }),
        OpenAi => {
            json!({ "error": { "message": message, "type": kind, "param": null, "code": null } })
        }
        Anthropic => json!({ "type": "error", "error": { "type": kind, "message": message } }),
        Gemini => json!({ "error": { "code": status, "message": message, "status": kind } }),
    };
    assert_eq!(body, expected, "{label}");
    let named = match (shape, status) {
        (Text, _) => None,
        (OpenAi | Anthropic, 400 | 405 | 415 | 422) => Some("invalid_request_error"),
        (OpenAi, 413) => Some("invalid_request_error"),
        (Anthropic, 413) => Some("request_too_large"),
        (OpenAi | Anthropic, 401) => Some("authentication_error"),
        (OpenAi | Anthropic, 404) => Some("not_found_error"),
        (OpenAi, 500) => Some("server_error"),
        (Anthropic, 500) => Some("api_error"),
        (Gemini, 400 | 405 | 413) => Some("INVALID_ARGUMENT"),
        (Gemini, 401) => Some("UNAUTHENTICATED"),
        (Gemini, 404) => Some("NOT_FOUND"),
        (Gemini, 500) => Some("INTERNAL"),
        other => panic!("{label}: {other:?}"),
    };
    assert_eq!(kind.as_str(), named, "{label}");
    let message = message.as_str().unwrap_or_default().to_string();
    assert!(!message.is_empty(), "{label}: {body}");
    message
}

/// The reply of `state`'s own router, without a socket in between.
pub(super) async fn call(
    state: &AppState,
    method: &str,
    path: &str,
    body: impl Into<Body>,
) -> (u16, HeaderMap, Bytes) {
    let request = axum::http::Request::builder()
        .method(method)
        .uri(path)
        .header("content-type", "application/json")
        // What a provider is sent; no daemon here has it as its own key.
        .header("authorization", "Bearer sk-caller")
        .body(body.into())
        .unwrap();
    let app = build_router(state.clone(), false);
    let (parts, body) = app.oneshot(request).await.unwrap().into_parts();
    let body = axum::body::to_bytes(body, usize::MAX).await.unwrap();
    (parts.status.as_u16(), parts.headers, body)
}

const JSON_ROUTES: &[(&str, &str, Shape)] = &[
    ("POST", "/api/chat", Text),
    ("POST", "/api/generate", Text),
    ("POST", "/api/embed", Text),
    ("POST", "/api/embeddings", Text),
    ("POST", "/api/show", Text),
    ("POST", "/api/pull", Text),
    ("POST", "/api/push", Text),
    ("POST", "/api/copy", Text),
    ("POST", "/api/create", Text),
    ("DELETE", "/api/delete", Text),
    ("POST", "/api/web_search", Text),
    ("POST", "/api/web_fetch", Text),
    ("POST", "/v1/chat/completions", OpenAi),
    ("POST", "/v1/completions", OpenAi),
    ("POST", "/v1/embeddings", OpenAi),
    ("POST", "/v1/rerank", OpenAi),
    ("POST", "/v1/responses", OpenAi),
    ("POST", "/v1/responses/input_tokens", OpenAi),
    ("POST", "/v1/images/generations", OpenAi),
    ("POST", "/v1/videos", OpenAi),
    ("POST", "/v1/audio/speech", OpenAi),
    ("POST", "/v1/systemone", OpenAi),
    ("POST", "/v1/messages", Anthropic),
    ("POST", GEMINI, Gemini),
];

/// Cut short, empty, not an object, and without the fields a route needs.
#[tokio::test]
async fn a_body_a_route_cannot_use_is_a_400_in_the_shape_of_its_api() {
    let store = tempfile::tempdir().unwrap();
    let state = test_state_at(store.path().to_path_buf());
    for (method, path, shape) in JSON_ROUTES {
        for body in ["{\"model\": ", "", "[]", "{}"] {
            // Gemini's model is in the path, so `{}` is a request like any other.
            if matches!(shape, Gemini) && matches!(body, "{}" | "[]") {
                continue;
            }
            let label = format!("{method} {path} {body:?}");
            let (status, headers, reply) = call(&state, method, path, body).await;
            assert_eq!(status, 400, "{label}: {}", String::from_utf8_lossy(&reply));
            assert_eq!(headers["content-type"], "application/json", "{label}");
            error_text(*shape, status, &reply, &label);
        }
    }
}

/// A client is told when to come back, whichever API's error it reads.
#[tokio::test]
async fn only_a_503_says_when_to_try_again() {
    async fn refuse(
        UrlPath(path): UrlPath<String>,
        Query(q): Query<Vec<(String, u16)>>,
    ) -> AppError {
        AppError::status(StatusCode::from_u16(q[0].1).unwrap(), path)
    }
    let app = Router::new()
        .route("/*path", post(refuse))
        .layer(middleware::from_fn(apierror::shape));
    for path in ["/api/chat", "/v1/chat/completions", "/v1/messages"] {
        for (status, wait) in [(503, Some("5")), (400, None), (500, None)] {
            let request = axum::http::Request::post(format!("{path}?status={status}"))
                .body(Body::empty())
                .unwrap();
            let reply = app.clone().oneshot(request).await.unwrap();
            assert_eq!(reply.status().as_u16(), status, "{path}");
            let sent = reply.headers().get("retry-after");
            assert_eq!(sent.map(|v| v.to_str().unwrap()), wait, "{path} {status}");
        }
    }
}

/// What has no handler to refuse it: no such route, method or key, and a
/// body past the limit.
#[tokio::test]
async fn an_error_from_outside_a_handler_has_the_shape_of_the_api_too() {
    let state = test_state();
    for (method, path, status, shape) in [
        ("GET", "/api/nothing", 404, Text),
        ("GET", "/v1/nothing", 404, OpenAi),
        ("GET", "/audio/nothing", 404, OpenAi),
        ("POST", "/v1/messages/nothing", 404, Anthropic),
        ("POST", "/chat/completions", 404, OpenAi),
        ("POST", "/completions", 404, OpenAi),
        ("POST", "/embeddings", 404, OpenAi),
        ("POST", "/responses", 404, OpenAi),
        ("POST", "/messages", 404, Anthropic),
        ("POST", "/v1/v1/chat/completions", 404, OpenAi),
        ("POST", "/v1/v1/messages", 404, Anthropic),
        ("GET", "/gemini/nothing", 404, Gemini),
        ("GET", "/v1beta/models", 404, Gemini),
        ("GET", "/api/chat", 405, Text),
        ("GET", "/api/show", 405, Text),
        ("GET", "/v1/embeddings", 405, OpenAi),
        ("GET", "/v1/messages", 405, Anthropic),
        ("GET", GEMINI, 405, Gemini),
        ("GET", "/v1beta/models/m", 405, Gemini),
        ("GET", "/v1/realtime?model=m", 400, OpenAi),
        ("GET", "/llmman/search?q=m&limit=many", 400, Text),
        ("GET", "/props?model=a&model=b", 400, Text),
    ] {
        let label = format!("{method} {path}");
        let (got, headers, reply) = call(&state, method, path, "").await;
        assert_eq!(got, status, "{label}");
        assert_eq!(headers.contains_key("allow"), status == 405, "{label}");
        error_text(shape, status, &reply, &label);
    }
    // How a client tells an older daemon's missing route from an answer.
    let (status, _, reply) = call(&state, "GET", "/llmman/nothing", "").await;
    assert_eq!((status, reply.len()), (404, 0));

    for (path, limit, shape) in [
        ("/api/show", 2 << 20, Text),
        ("/v1/embeddings", 2 << 20, OpenAi),
        ("/v1/messages", GENERATION_BODY_LIMIT_BYTES, Anthropic),
    ] {
        let (status, _, reply) = call(&state, "POST", path, vec![b' '; limit + 1]).await;
        assert_eq!(status, 413, "{path}");
        error_text(shape, status, &reply, path);
    }

    let mut inner = test_inner(std::env::temp_dir());
    inner.auth = auth::Policy::with_keys(["key"].into_iter());
    let state = AppState(Arc::new(inner));
    for (path, shape) in [
        ("/api/tags", Text),
        ("/v1/models", OpenAi),
        ("/v1/messages", Anthropic),
        (GEMINI, Gemini),
    ] {
        let (status, headers, reply) = call(&state, "GET", path, "").await;
        assert_eq!(status, 401, "{path}");
        assert_eq!(headers["www-authenticate"], "Bearer realm=\"llmman\"");
        assert!(error_text(shape, status, &reply, path).contains("requires an API key"));
    }
}

/// Over a socket: the length is that of the body sent, and the metrics count
/// what the status says.
#[tokio::test]
async fn a_load_that_fails_is_told_in_every_shape_and_counted_as_failed() {
    let _serialised = crate::metrics::GLOBAL_COUNTER_TEST_LOCK.lock().await;
    let store = tempfile::tempdir().unwrap();
    let state = test_state_at(store.path().to_path_buf());
    let model = "docker.io/ai/unloadable-shapes:latest";
    store_unloadable(&state, model);
    let base = serve_router_with(state, true).await;
    let gemini = base64::Engine::encode(
        &base64::engine::general_purpose::URL_SAFE_NO_PAD,
        model.as_bytes(),
    );
    let gemini = format!("/gemini/{gemini}/v1beta/models/x:generateContent");
    let chat = json!([{ "role": "user", "content": "hi" }]);
    let body = json!({ "model": model, "messages": chat, "max_tokens": 9,
                       "contents": [{ "role": "user", "parts": [{ "text": "hi" }] }] });
    for (n, (path, shape)) in [
        ("/api/chat", Text),
        ("/v1/chat/completions", OpenAi),
        ("/v1/messages", Anthropic),
        (gemini.as_str(), Gemini),
    ]
    .into_iter()
    .enumerate()
    {
        let ask = Client::new().post(format!("{base}{path}")).json(&body);
        let reply = ask.send().await.unwrap();
        let status = reply.status().as_u16();
        assert_eq!(status, 500, "{path}");
        let length = reply.content_length();
        let reply = reply.bytes().await.unwrap();
        assert_eq!(length, Some(reply.len() as u64), "{path}");
        error_text(shape, status, &reply, path);
        finished(model, "local", "failed", (n + 1) as f64).await;
    }
}

/// An error no route of ours would word like this.
fn foreign() -> Value {
    json!({ "error": { "message": "no", "code": 7 }, "extra": [1] })
}

/// Answers every request 422 with [`foreign`]; its port.
async fn refuses_everything() -> u16 {
    let app = Router::new().fallback(|| async {
        let headers = [("request-id", "r1")];
        (
            StatusCode::UNPROCESSABLE_ENTITY,
            headers,
            axum::Json(foreign()),
        )
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    port
}

#[tokio::test]
async fn an_error_of_an_engine_or_a_provider_is_relayed_as_it_came() {
    let port = refuses_everything().await;
    let _held = HeldCatalog::at(&format!("http://127.0.0.1:{port}/v1"));
    let state = test_state();
    let local = "docker.io/ai/refuses:latest";
    let mut loaded = running_model_fixture(None, Duration::ZERO, 0);
    loaded.port = port;
    let key = running_key(&state, local);
    state.0.manager.lock().await.running.insert(key, loaded);

    let chat = json!([{ "role": "user", "content": "hi" }]);
    let openai = "llmman.provider/openai/gpt-6-luna";
    let anthropic = "llmman.provider/anthropic/claude-haiku-5-5";
    for (path, model) in [
        ("/v1/chat/completions", local),
        ("/v1/completions", local),
        ("/v1/embeddings", local),
        ("/v1/chat/completions", openai),
        ("/v1/embeddings", openai),
        ("/v1/messages", anthropic),
    ] {
        let body = json!({ "model": model, "messages": chat, "prompt": "hi", "input": "hi",
                           "max_tokens": 9 });
        let (status, headers, reply) = call(&state, "POST", path, body.to_string()).await;
        assert_eq!(status, 422, "{path} {model}");
        assert_eq!(headers["request-id"], "r1", "{path} {model}");
        // By value: a relay that puts the model's name right prints it anew.
        let reply: Value = serde_json::from_slice(&reply).unwrap();
        assert_eq!(reply, foreign(), "{path} {model}");
    }

    // Asked in one API and answered in another, it is told in the caller's.
    for (model, status) in [(local, 500), (openai, 422)] {
        let body = json!({ "model": model, "messages": chat, "max_tokens": 9 });
        let (got, _, reply) = call(&state, "POST", "/v1/messages", body.to_string()).await;
        assert_eq!(got, status, "{model}");
        let told = error_text(Anthropic, status, &reply, model);
        assert!(told.contains(&foreign().to_string()), "{told}");
    }
}

/// llama-server ignores `suffix` on `/v1/completions`, so a local model it
/// serves refuses one; another engine and a provider are sent it as it came.
#[tokio::test]
async fn completions_refuse_a_suffix_only_for_a_local_llama_server() {
    let seen = Arc::new(StdMutex::new(Vec::<Value>::new()));
    let app = {
        let seen = seen.clone();
        Router::new().fallback(move |axum::Json(body): axum::Json<Value>| async move {
            seen.lock().unwrap().push(body);
            axum::Json(json!({ "object": "text_completion", "choices": [] }))
        })
    };
    // Each has a port of its own, by which the daemon tells them apart.
    let mut ports = Vec::new();
    for _ in 0..3 {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        ports.push(listener.local_addr().unwrap().port());
        let app = app.clone();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    }
    let _held = HeldCatalog::at(&format!("http://127.0.0.1:{}/v1", ports[2]));
    let state = test_state();
    let llama = "docker.io/ai/llama:latest";
    let vllm = "docker.io/ai/vllm:latest";
    let provider = "llmman.provider/openai/gpt-6-luna";
    let local = [(llama, Engine::LlamaServer), (vllm, Engine::Vllm)];
    for ((model, engine), port) in local.into_iter().zip(ports) {
        let mut loaded = running_model_fixture_with_engine(engine, None);
        loaded.port = port;
        let key = running_key(&state, model);
        state.0.manager.lock().await.running.insert(key, loaded);
    }

    // When the llama-server model was last active, once no request holds it.
    let idle_since = async || loop {
        let key = running_key(&state, llama);
        let mgr = state.0.manager.lock().await;
        let loaded = &mgr.running[&key];
        if loaded.in_flight == 0 {
            break loaded.last_active;
        }
        drop(mgr);
        tokio::task::yield_now().await;
    };

    for stream in [false, true] {
        let ask = |model: &str, suffix: Value| {
            let body = json!({ "model": model, "prompt": "a", "suffix": suffix, "stream": stream });
            call(&state, "POST", "/v1/completions", body.to_string())
        };
        let before = idle_since().await;
        let (status, _, reply) = ask(llama, json!("}")).await;
        assert_eq!(status, 400);
        let told = error_text(OpenAi, status, &reply, llama);
        assert!(told.contains("suffix is not supported"), "{told}");
        assert!(seen.lock().unwrap().is_empty(), "the engine was asked");
        assert_eq!(idle_since().await, before, "a refusal is not activity");

        for (model, suffix) in [
            (llama, json!("")),
            (llama, Value::Null),
            (vllm, json!("}")),
            (provider, json!("}")),
        ] {
            let (status, _, reply) = ask(model, suffix.clone()).await;
            let label = format!("{model} {suffix}: {}", String::from_utf8_lossy(&reply));
            assert_eq!(status, 200, "{label}");
            let sent = std::mem::take(&mut *seen.lock().unwrap());
            assert_eq!(sent.len(), 1, "{label}");
            assert_eq!(sent[0]["suffix"], suffix, "{label}");
        }
    }
}

/// mlx-lm fetches the images a chat links to, this machine's own services
/// included, so a model it serves is only sent images in the request itself.
#[tokio::test]
async fn an_image_link_does_not_reach_mlx_lm() {
    let seen = Arc::new(StdMutex::new(0));
    let app = {
        let seen = seen.clone();
        let reply = json!({ "choices": [{ "message": { "role": "assistant", "content": "a" } }] });
        Router::new().fallback(move || async move {
            *seen.lock().unwrap() += 1;
            axum::Json(reply)
        })
    };
    let state = test_state();
    for engine in [Engine::Mlx, Engine::Vllm] {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mut loaded = running_model_fixture_with_engine(engine, Some("/m"));
        loaded.port = listener.local_addr().unwrap().port();
        let app = app.clone();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let key = running_key(&state, &format!("docker.io/ai/{}:latest", engine.label()));
        state.0.manager.lock().await.running.insert(key, loaded);
    }

    let link = "http://127.0.0.1:1/x.png";
    let inline = "data:image/png;base64,AAAA";
    let chat = |part: Value| json!({ "messages": [{ "role": "user", "content": [part] }] });
    let claude = |source: Value| {
        let mut body = chat(json!({ "type": "image", "source": source }));
        body["max_tokens"] = json!(9);
        body
    };
    let input = |url| {
        let part = json!({ "type": "input_image", "image_url": url });
        json!({ "input": [{ "role": "user", "content": [part] }] })
    };
    let openai = "/v1/chat/completions";
    for (route, body, is_link) in [
        (
            openai,
            chat(json!({ "type": "image_url", "image_url": { "url": link } })),
            true,
        ),
        (
            openai,
            chat(json!({ "type": "input_image", "image_url": link })),
            true,
        ),
        (
            openai,
            chat(json!({ "type": "image", "image": link })),
            true,
        ),
        (
            openai,
            chat(json!({ "type": "image_url", "image_url": { "url": inline } })),
            false,
        ),
        ("/v1/responses", input(link), true),
        ("/v1/responses", input(inline), false),
        (
            "/v1/messages",
            claude(json!({ "type": "url", "url": link })),
            true,
        ),
        (
            "/v1/messages",
            claude(json!({ "type": "base64", "media_type": "image/png", "data": "AAAA" })),
            false,
        ),
    ] {
        for engine in [Engine::Mlx, Engine::Vllm] {
            let mut body = body.clone();
            body["model"] = json!(format!("docker.io/ai/{}:latest", engine.label()));
            let label = format!("{route} {body}");
            let (status, _, reply) = call(&state, "POST", route, body.to_string()).await;
            let reply = String::from_utf8_lossy(&reply);
            let refused = is_link && engine == Engine::Mlx;
            assert_eq!(status == 400, refused, "{label}: {reply}");
            assert_eq!(
                reply.contains("only as a data: URL"),
                refused,
                "{label}: {reply}"
            );
            let asked = std::mem::take(&mut *seen.lock().unwrap());
            assert_eq!(asked, i32::from(!refused), "{label}");
        }
    }
}

/// A registry on loopback: it takes any push whose repository is `ai/kept`,
/// refuses the others, and holds no model.
async fn registry() -> String {
    let app = Router::new().fallback(|req: Request| async move {
        let (parts, body) = req.into_parts();
        let body = axum::body::to_bytes(body, usize::MAX).await.unwrap();
        let path = parts.uri.path();
        let version = ("docker-distribution-api-version", "registry/2.0");
        let kept = path.starts_with("/v2/ai/kept/");
        let is = |method: &str| parts.method.as_str() == method;
        if path == "/v2/" {
            return ([version], "{}").into_response();
        }
        if kept && is("PUT") && path.contains("/manifests/") {
            let digest = format!(
                "sha256:{}",
                crate::fsutil::sha256_of_reader(&mut &body[..]).unwrap()
            );
            let headers = [version, ("docker-content-digest", digest.as_str())];
            return (StatusCode::CREATED, headers).into_response();
        }
        // Every blob is there already.
        if kept && is("HEAD") && path.contains("/blobs/") {
            return ([version], Body::empty()).into_response();
        }
        let (status, code) = match path.starts_with("/v2/ai/refused/") && !is("GET") {
            true => (StatusCode::FORBIDDEN, "DENIED"),
            false => (StatusCode::NOT_FOUND, "MANIFEST_UNKNOWN"),
        };
        let error = json!({ "errors": [{ "code": code, "message": "told to" }] });
        (status, [version], axum::Json(error)).into_response()
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let host = listener.local_addr().unwrap().to_string();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    host
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_pull_or_push_that_is_not_streamed_is_one_object_with_its_status() {
    let host = registry().await;
    let store = tempfile::tempdir().unwrap();
    let state = test_state_at(store.path().to_path_buf());
    let [kept, refused, missing] =
        ["kept", "refused", "missing"].map(|name| format!("{host}/ai/{name}:latest"));
    for model in [&kept, &refused] {
        store_unloadable(&state, model);
    }
    for (route, model, status) in [
        ("/api/pull", &kept, 200),
        ("/api/pull", &missing, 404),
        ("/api/push", &kept, 200),
        ("/api/push", &missing, 404),
        ("/api/push", &refused, 500),
    ] {
        let label = format!("{route} {model}");
        let whole = json!({ "model": model, "stream": false });
        let (got, headers, reply) = call(&state, "POST", route, whole.to_string()).await;
        let text = String::from_utf8_lossy(&reply);
        assert_eq!(got, status, "{label}: {text}");
        assert_eq!(headers["content-type"], "application/json", "{label}");
        if status == 200 {
            let mut reply: Value = serde_json::from_slice(&reply).unwrap();
            if route == "/api/pull" {
                // Made here, and the registry has none of that name.
                assert_eq!(reply["result"], "kept", "{label}");
                assert_eq!(reply["notices"].as_array().unwrap().len(), 1, "{label}");
                reply = json!({ "status": reply["status"] });
            }
            assert_eq!(reply, json!({ "status": "success" }), "{label}");
        } else {
            let told = error_text(Text, status, &reply, &label);
            assert!(status == 500 || told.contains("not found"), "{told}");
        }
    }

    // Anything but `false` streams, a failure as its last line.
    for body in [
        json!({ "model": missing }),
        json!({ "model": missing, "stream": null }),
        json!({ "model": missing, "stream": true }),
    ] {
        let (status, headers, reply) = call(&state, "POST", "/api/pull", body.to_string()).await;
        assert_eq!(status, 200);
        assert_eq!(headers["content-type"], "application/x-ndjson");
        let text = String::from_utf8(reply.to_vec()).unwrap();
        let lines: Vec<Value> = text
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(lines[0], json!({ "status": "pulling manifest" }));
        assert!(lines.last().unwrap()["error"].is_string(), "{text}");
    }
}

#[tokio::test]
async fn show_and_delete_take_either_name_and_miss_with_a_404() {
    let store = tempfile::tempdir().unwrap();
    let state = test_state_at(store.path().to_path_buf());
    for field in ["name", "model"] {
        store_unloadable(&state, "docker.io/ai/here:latest");
        let here = json!({ field: "here" }).to_string();
        let (status, _, reply) = call(&state, "POST", "/api/show", here.clone()).await;
        assert_eq!(status, 200, "{}", String::from_utf8_lossy(&reply));
        let (status, _, _) = call(&state, "DELETE", "/api/delete", here.clone()).await;
        assert_eq!(status, 200);
        for (method, path) in [("DELETE", "/api/delete"), ("POST", "/api/show")] {
            let (status, _, reply) = call(&state, method, path, here.clone()).await;
            assert_eq!(status, 404, "{path}");
            let told = error_text(Text, status, &reply, path);
            assert!(told.contains("here"), "{told}");
        }
    }

    // Deleting is the way out of a pointer that cannot be read.
    let reference = "docker.io/ai/here:latest";
    store_unloadable(&state, reference);
    let refs = OciStore::open(store.path())
        .unwrap()
        .repo_ref_dir(reference)
        .unwrap();
    for pointer in std::fs::read_dir(refs).unwrap() {
        std::fs::write(pointer.unwrap().path(), "not json").unwrap();
    }
    let body = json!({ "model": "here" }).to_string();
    let (status, _, _) = call(&state, "DELETE", "/api/delete", body).await;
    assert_eq!(status, 200);
}
